"""M7.4 低台阶专项门禁和正式训练。"""
from argparse import ArgumentParser, Namespace
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from .m3_11 import PROJECT, setup
from .m313_support import PhaseTiming
from .m7_3 import PEER, config as previous_config, freeze_catalogue, smoke, source
from .m72_bridge import merge_results
from .m73_runtime import TerrainSim, Entry, Learner
from .m73_training import read_table, train
from .m74_domain import verify
from .m74_evaluation import evaluate, evaluation_entries
from .m74_runtime import GROUPS, VERSION, StairRuntime, StairCollection, audit_stairs, catalogue, stair_scene


OUT=PROJECT/"outputs/m7_4"


def config():
    return previous_config() | json.loads((PROJECT/"configs/roban/m7/m7_4.json").read_text())


def recipe(output):
    flats=((.17,.75,0.),(0.,1.5,.05),(0.,1.5,-.05),(.17,1.,-.15),(.17,1.,.15),(.17,1.1,0.),
           (0.,1.1,.15),(0.,1.1,-.15))
    entries=[Entry(0,c,seconds) for c in flats for seconds in (0,12)]
    entries.extend(Entry(0,c,24,True) for c in flats[3:])
    entries.extend(Entry(tid,(.16,1.,0.),d) for tid in (1,2,3,5,6,7,8,10) for d in (0,12,30))
    entries.extend(Entry(tid,(.16,1.,0.),30,True) for tid in (3,5,8,10))
    entries.extend(Entry(tid,(.12,.85,0.),12) for tid in (13,18))
    terrain,groups,entries,meta=catalogue(output/"generator.csv",entries)
    for seed,perturb in ((74101,False),(74103,True)):
        frozen=[Entry(0,c,0 if i>=3 else 12,name=f"D0_{i}",seed=seed,perturb=perturb)
                for i,c in enumerate(flats)]
        frozen.extend(Entry(t,(.16,1.,0.),30 if t in (5,10) else 0,name=f"D1_{t}",seed=seed,perturb=perturb)
                      for t in (3,5,8,10))
        frozen.extend((Entry(18,(.12,.85,0.),12,name="D1_cross",seed=seed,perturb=perturb),
                       Entry(5,(.16,1.,0.),30,True,name="D1_dynamic",seed=seed,perturb=perturb)))
        entries.extend(frozen); meta.extend([None]*len(frozen))
        for i,m in enumerate(tuple(meta)):
            if m is None or entries[i].name:
                continue
            tag=("D2" if m.cm<=3 else "D3") if m.levels==1 else ("D4" if m.levels==2 else "D5")
            entries.append(replace(entries[i],name=f"{tag}_{m.ref.name}",seed=seed,perturb=perturb))
            meta.append(m)
    return terrain,groups,entries,meta


class Curriculum:
    def __init__(self,ref,cfg,seed,smoke=False):
        self.ref,self.cfg,self.smoke=ref,cfg,smoke
        self.rng=torch.Generator(device=ref.commands.device).manual_seed(seed)
        self.resets=torch.zeros_like(ref.generator.envs)
        self.stage=-1
        self.set_stage(0)

    def set_stage(self,stage,*,wide=False,dynamic=False):
        if (stage,wide,dynamic)==getattr(self,"current",None):
            return
        self.stage,self.current=stage,(stage,wide,dynamic)
        groups=[[] for _ in GROUPS]
        for i,(e,m) in enumerate(zip(self.ref.entries,self.ref.courses,strict=True)):
            if e.name:
                continue
            gid=int(self.ref.terrain_groups[e.terrain])
            if m is not None:
                eligible=m.cm<=self.cfg.get("max_step_cm",(2,3,5,5))[stage] and (m.levels==1 or
                    m.levels==2 and stage==3 and (wide if m.sign>0 else dynamic))
                if not eligible:
                    continue
            if self.smoke and m is None and (gid>=3 or e.seconds!=0 or e.dynamic):
                continue
            groups[gid].append(i)
        self.pools=[self.ref.generator.fk.index(x) for x in groups]
        flat,slope,single,stairs=self.cfg["terrain_probabilities"][stage]
        active=[len(p)>0 for p in self.pools]
        if not any(active[7:]):
            single+=stairs
            stairs=0.
        if not all(active[g] for g in (0,5,6)):
            raise ValueError("可训练目录必须包含平地及双向低台阶")
        base=[flat]+[slope/max(1,sum(active[1:5]))*x for x in active[1:5]]+[single*.5]*2
        base += [stairs/max(1,sum(active[7:]))*x for x in active[7:]]
        self.pr=self.ref.commands.new_tensor(base)
        self.base=self.pr.clone()

    def rebalance(self,counts):
        fraction=counts.to(self.pr)/counts.sum().clamp_min(1)
        adjusted=self.base*(self.base/fraction.clamp_min(.01)).sqrt().clamp(.75,1.65)
        self.pr=adjusted/adjusted.sum()

    def __call__(self,ids,old,different):
        selected=torch.multinomial(self.pr,len(ids),replacement=True,generator=self.rng)
        if self.smoke:
            order=ids.new_tensor([0,1,5,6,0,2,5,6])
            selected=order[(ids+self.resets[ids]).remainder(len(order))]
        if different:
            old_group=self.ref.terrain_groups[self.ref.entry_terrain[old]]
            selected=torch.where(selected==old_group,torch.where(old_group==0,5,0),selected)
        result=torch.zeros_like(ids)
        for group,pool in enumerate(self.pools):
            at=(selected==group).nonzero(as_tuple=True)[0]
            if len(at):
                result[at]=pool[torch.randint(len(pool),(len(at),),device=ids.device,generator=self.rng)]
        self.resets[ids]+=1
        return result


def runtime(args,batch,motion,original):
    cpu=setup()[2]
    terrain,groups,entries,meta=recipe(args.output)
    return cpu,StairRuntime(cpu,motion,original,batch,entries,args.device,terrain,groups,meta)


@contextmanager
def simulation(args,cfg,batch,pars,motion,original,cpu,ref,*,observe_substeps=False):
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import make_m4_sim

    scene,positions,expected=stair_scene(batch,cpu.tasks.robot,ref.surfaces)
    physics=make_m4_sim(args.device,pars)
    if observe_substeps:
        # 数值观察使用相同积分调用的逐子步路径，不修改求解器或积分参数。
        physics.physics.use_cuda_graph=False
    with launch_simulation(physics,Namespace(device=args.device,visualizer=None,headless=True)):
        sim=TerrainSim(physics,batch,motion,original,seed=cfg["seed"],gamma=pars.gamma,goals=original.goals,scene_cfg=scene)
        sim.tile_origins=positions.to(args.device)
        sim.perturb_probability=0.
        yield sim,expected,audit_stairs(sim,expected,ref)


@contextmanager
def create(args,cfg,batch,*,smoke=False):
    torch.manual_seed(cfg["seed"]+int(smoke))
    _,pars,motion,original=source(args.device,cfg)
    saved=torch.load(PEER/cfg["source"],weights_only=True,map_location="cpu",mmap=True)
    p=saved["progress"]
    assert p["joint"]==6000 and p["adaptation"]==500 and saved["terrain_version"]==1
    assert saved["wm"]["net.0.weight"].shape[1]==109
    if smoke and batch<=128:
        pars.wm_batch,pars.pi_batch=min(32,pars.wm_batch),min(32,pars.pi_batch)
    cpu,ref=runtime(args,batch,motion,original)
    learner=Learner(ref,saved,pars,cfg)
    timing=PhaseTiming(args.device)
    timing.on=False
    with simulation(args,cfg,batch,pars,motion,original,cpu,ref) as (sim,expected,geometric):
        collector=StairCollection(sim,ref,learner,pars,timing,Curriculum(ref,cfg,cfg["seed"]+73,smoke),
                                  args.output/("smoke_fault.pt" if smoke else "first_fault.pt"))
        collector.expected_geometry=expected
        yield collector,saved,original,geometric


def evaluation_worker(args,cfg):
    from supermimic.networks import Policy

    torch.manual_seed(cfg["seed"])
    _,pars,motion,original=source(args.device,cfg)
    cpu,ref=runtime(args,args.batch,motion,original)
    task=ref.task
    actor=Policy(task.obs_dim,task.goals.spec.dim,hist=pars.hist,obs_adapter=pars.obs_adapter).to(args.device).eval()
    actor.load_state_dict(torch.load(args.actor,weights_only=True,map_location="cpu"))
    with simulation(args,cfg,args.batch,pars,motion,original,cpu,ref) as (sim,expected,_):
        session=Namespace(ref=ref,sim=sim,task=task,pars=pars,learner=Namespace(pi=actor),expected_geometry=expected)
        rows=evaluate(session,args.iteration,full=args.full,independent=True)
    args.result.write_text(json.dumps(rows,default=lambda value:value.item()))


def periodic_evaluation(args,c,iteration,*,full,module="roban_motion.m7_4",receive=None,entries=None,
                        worker_prefix=(),worker_options=(),batch_sizes=(32,16,8),preserve_rollout=False):
    # 释放训练缓存，让独立的小批量 Newton 进程只加载待测 Actor。
    device=c.sim.device
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    entries=evaluation_entries(c.ref,full) if entries is None else entries
    with TemporaryDirectory(prefix="m74-eval-") as scratch:
        actor,result=Path(scratch)/"actor.pt",Path(scratch)/"rows.json"
        torch.save({k:v.detach().cpu() for k,v in c.learner.pi.state_dict().items()},actor)
        command=[*worker_prefix,sys.executable,"-u","-m",module,"eval-worker","--output",str(args.output),
                 "--device",str(device),"--actor",str(actor),"--result",str(result),"--iteration",str(iteration)]
        command.extend(worker_options)
        if full:
            command.append("--full")
        for batch in batch_sizes:
            free,total=torch.cuda.mem_get_info(device)
            print(f"J{iteration} 周期评估｜{len(entries)} 项｜B{batch}｜训练卡当前空闲显存 {free//2**20}/{total//2**20} MiB",
                  flush=True)
            worker=subprocess.run([*command,"--batch",str(batch)],stderr=subprocess.PIPE,text=True,check=False)
            if worker.returncode==0:
                if worker.stderr:
                    print(worker.stderr,end="",file=sys.stderr,flush=True)
                break
            if batch==batch_sizes[-1] or "out of memory" not in worker.stderr.lower():
                print(worker.stderr,end="",file=sys.stderr,flush=True)
                worker.check_returncode()
            print(f"J{iteration} 的 B{batch} 评估显存不足，缩小批量后重跑完整评估",flush=True)
        rows=json.loads(result.read_text())
        if [(r["case"],r["seed"]) for r in rows]!=[(e.name,e.seed) for _,e in entries]:
            raise RuntimeError("周期评估未按冻结协议返回完整试次")
        if receive is not None:
            receive(result.parent,rows)
    # 历史调用沿用原行为。M7.7.1 用独立评估进程并核对训练现场连续性。
    if not preserve_rollout:
        c.reset(c.ref.generator.envs)
    print(f"J{iteration} 周期评估完成｜{len(rows)} 项｜B{batch}",flush=True)
    return rows


@torch.no_grad()
def verify_start(c,saved,original,*,weights=True):
    from supermimic.rotations import mat_to_6d, yaw_mat

    sim,ref=c.sim,c.ref
    if weights:
        for name in ("pi","wm","critic"):
            if not all(torch.equal(v,saved[name][k].to(v)) for k,v in getattr(c.learner,name).state_dict().items()):
                raise RuntimeError(f"初始化继承误差：{name}")
    assert bool(ref.generator.ensure_future().all())
    state=sim.state(); f=sim.ep_step
    ticket=ref.provider.issue(f)
    ids=ref.entry_terrain[ticket.clip]
    frame=ticket.sample(f[:,None],("root_p","root_R","q","foot_p","foot_R"))
    with ref.terrain.bind(ids):
        sole,rot,*_=ref.terrain.foot_state(state)
        gap=ref.terrain.clearance(sole,rot)
        assert not bool(ref.task.termination(state,f).any())
    errors=[float((actual-frame[k][:,0]).abs().max()) for k,actual in
            zip(("root_p","root_R","q","foot_p","foot_R"),(state[0],state[1],state[4],sole,rot),strict=True)]
    assert max(errors)<3e-5 and float(gap.min())>.0005 and float(gap.max())<.006,(errors,gap.min(),gap.max())
    goal=ref.task.goals.goal(state,f,f,ticket).unflatten(-1,(ref.task.goals.spec.frames,-1))[...,:22].unflatten(-1,(2,11))
    spec=ref.task.goals.spec
    future=ticket.sample(ticket.indices(f,spec.frames,spec.dt),("foot_p","foot_R"))
    head=yaw_mat(state[1]).mT[:,None,None]
    torch.testing.assert_close(goal[...,:3],(head@(future["foot_p"]-state[0][:,None,None])[...,None])[...,0],
                               atol=2e-6,rtol=0.)
    torch.testing.assert_close(goal[...,3:9],mat_to_6d(head@future["foot_R"]),atol=2e-6,rtol=0.)
    return dict(reset_max=max(errors),sole_gap_min_m=float(gap.min()),sole_gap_max_m=float(gap.max()))


def wm_groups(c):
    def masks(group,good,rows):
        ticks=c.replay.data["ep_step"][rows]
        stair=group>=5
        split=(((ticks>=60)&(ticks<=70))|((ticks>=101)&(ticks<=111))|
               ((ticks>=142)&(ticks<=152))|((ticks>=183)&(ticks<=193))).any(1)
        base=[("flat",group==0),("slope",(group>0)&(group<5)),("step_up",group==5),("step_down",group==6)]
        return base+[("contact_switch",stair&split)]
    return masks


def terrain_audit(c):
    g,terrain=c.ref.generator,c.ref.terrain
    idx=torch.nonzero(g.foothold.terrain.parameters[:,5]>0,as_tuple=True)[0]
    params=g.foothold.terrain.parameters[idx]
    edge=params[:,0]+params[:,5]
    low=torch.stack((edge-.005,torch.zeros_like(edge)),-1)
    high=low+low.new_tensor([.01,0.])
    s=g.foothold.terrain
    jump=s.query(high,idx).height-s.query(low,idx).height
    torch.testing.assert_close(jump,params[:,6],atol=1e-9,rtol=0.)
    q=torch.stack((edge-.14,torch.zeros_like(edge),params[:,2]+.04),-1).float()
    foot=q[:,None].repeat(1,2,1).requires_grad_()
    R=torch.eye(3,device=foot.device).expand(len(q),2,3,3)
    with terrain.bind(idx):
        def clearance(offset):
            return terrain.clearance(foot+foot.new_tensor([0.,0.,offset]),R)
        d=torch.autograd.grad(clearance(0.).sum(),foot)[0][...,2]
        fd=(clearance(.00005)-clearance(-.00005))/.0001
        feature=(s.query(low+low.new_tensor([.12,0.]),idx).height-s.query(low,idx).height)
        farther=low-low.new_tensor([.075,0.])
        other=s.query(farther+low.new_tensor([.12,0.]),idx).height-s.query(farther,idx).height
    torch.testing.assert_close(d,fd,atol=.02,rtol=.02)
    torch.testing.assert_close(feature,params[:,6],atol=1e-9,rtol=0.)
    return dict(stair_clearance_grad_max=float((d-fd).abs().max().detach()),
                stair_edge_jump_min=float(jump.abs().min()),stair_wm_dim=terrain.dim+101,
                stair_probe_5_vs_80mm_same=int(((feature-other).abs()<1e-8).sum()))


def release(output):
    tables=read_table(output/"generator.csv")
    low=[r for r in tables if int(r["cm"])<=3 and r["levels"]=="1"]
    if len(low)!=12 or not all(r["passed"]=="1" for r in low):
        raise ValueError("1–3 cm 上下台阶和两个先跨脚须全部通过参考验收")
    flat=[r for r in read_table(output/"flat_reference.csv") if r["path"]=="F"]
    if len(flat)!=8 or any(r["passed"]!="1" for r in flat):
        raise ValueError("原 F 快路径未通过八项平地长脚本")
    results={int(r["batch"]):r for r in read_table(output/"smoke.csv")}
    if set(results)!={8,32,128,256,512}:
        raise ValueError("五档混合地形短测不完整")
    for row in results.values():
        if row.get("status")=="oom" and int(row["batch"])>=256:
            continue
        assert int(row["wm_dim"])==109 and float(row["actor_update"])>0 and float(row["replay_error"])<=2e-6
        assert all(int(row[k])==0 for k in ("reference_failures","physics_failures","invalid_replay"))
    assert int(results[8]["reclaimed"])>0 and (output/"wm_validation.pt").is_file()
    trials=read_table(output/"evaluation.csv")
    assert {r["terrain"] for r in trials if r["iteration"]=="0"} >= {"flat","up","down","step_up","step_down"}
    assert all(r["termination"] not in ("physics_guard","reference") for r in trials if r["iteration"]=="0")
    allowed=[r for n,r in results.items() if n>=256 and r.get("status")!="oom" and float(r["gpu_used_mib"])<=7500]
    if not allowed:
        raise RuntimeError("没有通过工程门禁且显存合格的正式批量")
    return max(allowed,key=lambda r:float(r["transitions_per_s"]))


def effective(args,c,cfg,choice):
    from supermimic.integration.m60_training import dependencies
    data=dict(source=cfg["source"],source_joint=6000,source_total=6500,generator="M7.2 RefinedTerrainGenerator / F",
              training=cfg,replay_terrain_version=VERSION,terrain_catalogue=c.ref.resume_catalogue(),
              software=dependencies(),device=torch.cuda.get_device_name(c.sim.device),selected=choice)
    (args.output/"effective_config.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def score(rows,strict):
    from statistics import mean
    if not rows:
        return (0.,0.,0.,-1.,-180.)
    return (mean(r["survived"] for r in rows),mean(r["strict_complete" if strict else "complete"] for r in rows),
            sum(r["strict_matched" if strict else "matched"] for r in rows)/max(1,sum(r["planned"] for r in rows)),
            -mean(r["foot_rmse_m"] for r in rows),-mean(r["root_tilt_deg"] for r in rows))


def advance(rows,p,cfg):
    def valid(domain):
        if not domain or any(r["termination"] in ("physics_guard","reference") for r in domain):
            return False
        s,complete,landing,foot,tilt=score(domain,True)
        return s>=.95 and complete>=.90 and landing>=.95 and -foot<=.025 and -tilt<=3.
    if any(score([r for r in rows if r["suite"]==group],False)[0]<.95 for group in ("D0","D1")):
        return
    stage=p["stage"]
    if stage not in (1,2) or p["joint"]<cfg["stage_boundaries"][stage-1]:
        return
    for direction in ("up","down"):
        for side in ("L","R"):
            scope=[r for r in rows if r["terrain"]=="step_"+direction and r["first"]==side and
                   (r["suite"]=="D2" or stage==2 and r["suite"]=="D3")]
            if not valid(scope):
                return
    if stage==1:
        p["stage"]=2
    else:
        # 楼梯左右先跨各须有可验收参考；上下方向可独立放行。
        for direction,flag in (("up","wide"),("down","dynamic")):
            p[flag]=all(any(r["suite"]=="D4" and r["terrain"]=="stairs_"+direction and r["first"]==side
                           and r["termination"]!="reference" for r in rows) for side in ("L","R"))
        if p["wide"] or p["dynamic"]:
            p["stage"]=3


def select(rows,p):
    groups={"flat":("D0",),"slope":("D1",),"step_up":("D2","D3"),"step_down":("D2","D3"),
            "stairs":("D4","D5"),"unified":("D0","D1","D2")}
    chosen=[]
    for label,suites in groups.items():
        scope=[r for r in rows if r["suite"] in suites and (not label.startswith("step_") or r["terrain"]==label)]
        if not scope:
            continue
        if label=="unified":
            values=[score([r for r in scope if r["suite"]==s],s=="D2") for s in suites]
            value=tuple(min(x[j] for x in values) for j in range(len(values[0])))
        else:
            value=score(scope,label not in ("flat","slope"))
        if value>tuple(p["best"].get(label,(-1.,))):
            p["best"][label]=value
            chosen.append("best_"+label)
    return chosen


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("generator","flat","smoke","zero","train","eval-worker"))
    ap.add_argument("--output",type=Path,default=OUT)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--actor",type=Path)
    ap.add_argument("--result",type=Path)
    ap.add_argument("--iteration",type=int)
    ap.add_argument("--full",action="store_true")
    a=ap.parse_args()
    if a.mode=="eval-worker" and (a.actor is None or a.result is None or a.iteration is None):
        ap.error("eval-worker 需要 --actor、--result 和 --iteration")
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if a.mode=="generator":
        verify(setup()[2],a.device,a.output/"generator.csv")
    elif a.mode=="flat":
        from .m74_flat import regression
        regression(a.output,a.device)
    elif a.mode=="smoke":
        try:
            smoke(a,config(),a.batch,factory=create,verify=verify_start,wm_groups=wm_groups,terrain_audit=terrain_audit)
        except torch.cuda.OutOfMemoryError:
            if a.batch<256:
                raise
            merge_results(a.output/"smoke.csv",[dict(batch=a.batch,status="oom")],("batch",))
            print(f"B{a.batch} 实测显存不足，保留另一正式批量作为候选",flush=True)
    elif a.mode=="zero":
        with create(a,config(),a.batch,smoke=True) as (c,ck,original,_):
            verified=verify_start(c,ck,original)
            rows=evaluate(c,0,full=False)
            print(f"低台阶零样本：{len(rows)} 项，严格完整 {sum(r.get('strict_complete',0) for r in rows)}；首帧 {verified}",flush=True)
            merge_results(a.output/"evaluation.csv",rows,("iteration","case","seed"))
    elif a.mode=="eval-worker":
        evaluation_worker(a,config())
    else:
        def cycle(c,iteration,*,full):
            return periodic_evaluation(a,c,iteration,full=full)

        train(a,config(),hooks=(create,verify_start,release,effective,cycle,advance,select))


if __name__=="__main__":
    main()
