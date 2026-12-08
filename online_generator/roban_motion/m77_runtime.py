"""用验收目录驱动在线参考、Newton 场景与原 M7.6 学习链路。"""

from contextlib import contextmanager
from dataclasses import replace
import json
from os import environ
from pathlib import Path

import torch

from .m3_11 import PROJECT, setup
from .m313_support import PhaseTiming
from .m7_3 import source
from .m7_4 import recipe, simulation
from .m7_5 import BASE
from .m73_domain import TILE_HALF_LENGTH, TILE_HALF_WIDTH
from .m74_runtime import StairRuntime
from .m75_heightmap import LocalHeightMap
from .m76_reward import ContactTerrain
from .m76_training import ContactCollection, ContactLearner
from .m77_domain import Course, Generator, deserialize
from .m77_terrain import HALF_LENGTH, HALF_WIDTH, TreadTerrain


def initialization(cfg):
    base=Path(environ.get("M77_M76_OUTPUT",PROJECT/"outputs/m7_6"))
    path=base/"checkpoints"/"best_unified_final.pt"
    state=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    progress=state["progress"]
    dims=[tuple(state[n][k].shape) for n,k in (("pi","dec.0.weight"),("wm","net.0.weight"),
                                               ("critic","net.0.weight"))]
    output=next(
        value.shape[0] for key,value in reversed(state["wm"].items()) if key.startswith("net.") and key.endswith(".weight"))
    if (state["terrain_version"],progress["adaptation"],progress["joint"],output)!=(4,200,cfg["source_joint"],54):
        raise ValueError("初始化要求 M7.6 J3000、地形契约 4、54 维 WM 增量")
    assert [v[1] for v in dims]==[754,141,970]
    for name,keys in (("pi",("obs_norm.mean","goal_norm.mean")),("wm",("in_norm.mean","out_norm.mean")),
                      ("critic",("norm.mean",))):
        fields=state[name]
        assert all(k in fields for k in keys)
        assert all(bool(x.isfinite().all()) for x in fields.values())
    return state


def components(device,cfg):
    contract=environ.get("M77_TASK_CONTRACT")
    _,pars,motion,original=source(device,cfg,checkpoint=Path(contract) if contract else None)
    return pars,motion,original


class GeneralizedTerrain(ContactTerrain):
    def collision_delta(self,centers,radius):
        ids=self.terrain_ids((len(centers),),centers.device)
        left,right,top,valid=self.terrain.stair_cells(ids)
        x,_,z=centers.unbind(-1)
        dx=torch.maximum(left[:,None]-x[...,None],x[...,None]-right[:,None])
        dz=z[...,None]-top[:,None]
        rounded=(dx.clamp_min(0).square()+dz.clamp_min(0).square()+1e-14).sqrt()
        signed=(rounded+torch.maximum(dx,dz).clamp_max(0.)).masked_fill(~valid[:,None],torch.inf)
        new=(radius-signed.amin(-1)).relu()
        old=(self.sample(centers[...,:2]).height.to(z)+radius-z).relu()
        step=self.stair_rows(len(centers),centers.device)[:,None]
        return torch.where(step,(old/.05).square()-(new/.05).square(),0.).mean(-1).to(centers)


class GeneralizedRuntime(StairRuntime):
    terrain_version=5
    terrain_batch_type=GeneralizedTerrain

    def resume_catalogue(self):
        return (super().resume_catalogue(),self.heightmap.spec,self.terrain.contact_spec,
                tuple((c.profile,c.root_margin) for c in self.surfaces),self.generator.root.height_look,
                self.generator.root.reach_scale)


def runtime(args,cfg,batch,motion,original,*,catalogue=None,generator_type=Generator,stair_source=None):
    data=json.loads((args.output/"preflight/feasible_domain.json").read_text()) if catalogue is None else catalogue
    if data["version"]!=GeneralizedRuntime.terrain_version:
        raise ValueError("联合可行域目录版本不兼容")
    terrain,groups,entries,meta=recipe(BASE if stair_source is None else stair_source)
    domains=[deserialize(item) for item in data["accepted"]]
    for item in domains:
        tid=len(terrain)
        terrain.append(item.ref)
        groups.append(7+int(item.sign<0))
        base=replace(entries[0],terrain=tid,command=(0.,0.,0.),seconds=0,dynamic=False)
        episodes=[base,*(replace(base,name="D6_"+item.ref.name,seed=seed,perturb=pert)
                          for seed,pert in ((77101,False),(77103,True)))]
        entries.extend(episodes)
        meta.extend([item]*len(episodes))

    class PlannedGenerator(generator_type):
        def __init__(self,*a,**kw):
            super().__init__(*a,height_look=data["height_look"],**kw)

    cpu=setup()[2]
    ref=GeneralizedRuntime(cpu,motion,original,batch,entries,args.device,terrain,groups,meta,
                           generator_type=PlannedGenerator,terrain_bank=TreadTerrain.from_cases(terrain))
    ref.terrain.contact_spec=cfg["contact_reward"]
    bank=ref.terrain.terrain
    p=bank.parameters
    slope=p.new_tensor((TILE_HALF_LENGTH,TILE_HALF_WIDTH))/(1+p[:,3:5].square()).sqrt()
    halves=torch.where((p[:,5]>0)[:,None],p.new_tensor((HALF_LENGTH,HALF_WIDTH)),slope)
    bounded=TreadTerrain(p,levels=bank.levels,profiles=bank.profiles,bounds=torch.stack((-halves,halves),1))
    ref.heightmap=LocalHeightMap(bounded,cfg["heightmap"])
    return cpu,ref


def qualifies(course,stage):
    if not isinstance(course,Course):
        return False
    h,d,n=stage["height_cm"],stage["depth_cm"],stage["levels"]
    return (min(course.heights)*100>=h[0]-1e-8 and max(course.heights)*100<=h[1]+1e-8
            and min(course.depths)*100>=d[0]-1e-8 and max(course.depths)*100<=d[1]+1e-8
            and n[0]<=course.levels<=n[1] and bool(course.ref.profile)==stage["variable"])


class Curriculum:
    def __init__(self,ref,cfg,smoke):
        self.ref,self.cfg,self.smoke=ref,cfg,smoke
        self.rng=torch.Generator(device=ref.commands.device).manual_seed(cfg["seed"]+77)
        self.resets=torch.zeros_like(ref.generator.envs)
        self.stage=-1
        self.set_stage(0)

    def set_stage(self,stage,*,wide=False,dynamic=False):
        if self.stage==stage:
            return
        # 适应与首阶段共享课程 0。后续仅通过独立门槛开放下一已验收目录。
        wanted=self.cfg["course_stages"][max(0,stage-1)]
        pools=[[] for _ in self.ref.groups]
        for i,(entry,course) in enumerate(zip(self.ref.entries,self.ref.courses,strict=True)):
            if entry.name or (self.smoke and entry.seconds):
                continue
            group=int(self.ref.terrain_groups[entry.terrain])
            if group>=7 and (not isinstance(course,Course) or (not self.smoke and not qualifies(course,wanted))):
                continue
            pools[group].append(i)
        if not all(pools[g] for g in (0,5,6,7,8)):
            raise ValueError("课程缺少验收通过的平地、上下单级或上下连续楼梯")
        self.pools=[self.ref.generator.fk.index(p) for p in pools]
        flat,slope,step,stairs=self.cfg["terrain_probabilities"]
        probabilities=[flat]+[slope*bool(p)/sum(bool(x) for x in pools[1:5]) for p in pools[1:5]]
        probabilities.extend((.45*step,.55*step,.5*stairs,.5*stairs))
        self.base=self.ref.commands.new_tensor(probabilities)
        self.pr=self.base.clone()
        self.stage=stage

    def rebalance(self,counts):
        ratio=counts.to(self.pr)/counts.sum().clamp_min(1)
        weighted=self.base*(self.base/ratio.clamp_min(.01)).sqrt().clamp(.75,1.65)
        self.pr=weighted/weighted.sum()

    def __call__(self,ids,old,different):
        groups=torch.multinomial(self.pr,len(ids),replacement=True,generator=self.rng)
        if self.smoke:
            order=ids.new_tensor((0,1,5,6,7,8,0,2))
            groups=order[(ids+self.resets[ids])%len(order)]
        if different:
            current=self.ref.terrain_groups[self.ref.entry_terrain[old]]
            groups=torch.where(groups==current,torch.where(current==0,7,0),groups)
        chosen=torch.zeros_like(ids)
        for gid,pool in enumerate(self.pools):
            where=(groups==gid).nonzero().flatten()
            if len(where):
                if gid==6:
                    # 下单级台阶保留右脚先跨的采集覆盖。
                    side=self.ref.generator.fk.index([self.ref.courses[i].first for i in pool.tolist()])
                    sample=torch.multinomial(1.+side.float()*.25,len(where),replacement=True,generator=self.rng)
                else:
                    sample=torch.randint(len(pool),(len(where),),device=ids.device,generator=self.rng)
                chosen[where]=pool[sample]
        self.resets[ids]+=1
        return chosen


@contextmanager
def create(args,cfg,batch,*,smoke=False,course_type=Curriculum,learner_type=ContactLearner,collection_type=ContactCollection,
           catalogue=None):
    torch.manual_seed(cfg["seed"]+int(smoke))
    pars,motion,original=components(args.device,cfg)
    saved=initialization(cfg)
    if smoke and batch==32:
        pars.wm_batch=pars.pi_batch=32
    cpu,ref=runtime(args,cfg,batch,motion,original,catalogue=catalogue)
    learner=learner_type(ref,saved,pars,cfg)
    timer=PhaseTiming(args.device)
    timer.on=False
    with simulation(args,cfg,batch,pars,motion,original,cpu,ref) as (sim,expected,geometry):
        c=collection_type(sim,ref,learner,pars,timer,course_type(ref,cfg,smoke),
                            None if smoke else args.output/"first_fault.pt")
        c.expected_geometry=expected
        yield c,saved,original,geometry
