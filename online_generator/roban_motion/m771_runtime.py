"""保持独立评估期间的训练现场，记录 Reference 和真实 Replay 覆盖。"""

from contextlib import contextmanager
import json
from pathlib import Path

import torch

from .m771_audit import PHASES, phase_bounds, table
from .m74_evaluation import StairContacts
from .m76_training import ContactCollection, ContactLearner
from .m77_domain import Course
from .m77_runtime import Curriculum, create as create_m77, qualifies


RESET_REASONS = ("natural_completion","fall","time_limit","reference_fault","physics_fault",
                 "curriculum_transition","evaluation_reset","manual_reset")


class DirectionCurriculum(Curriculum):
    def __init__(self,ref,cfg,smoke):
        self.direction_stage = {"up":0,"down":0}
        super().__init__(ref,cfg,False)
        self.smoke=smoke

    def set_stage(self,stage,*,wide=False,dynamic=False):
        # 正式对照固定初始采样集合。独立推进接口只改未来自然复位的采样池。
        if self.stage<0:
            super().set_stage(0)
            assert len(self.pools[7])==17 and len(self.pools[8])==3
        self.stage=stage

    def advance_direction(self,direction,passed):
        configs=self.cfg["direction_stages"][direction]
        step=self.direction_stage[direction]+1
        if not passed or step>=len(configs):
            return False
        sign=1 if direction=="up" else -1
        ids=[i for i,(e,c) in enumerate(zip(self.ref.entries,self.ref.courses,strict=True))
             if not e.name and isinstance(c,Course) and c.sign==sign and qualifies(c,configs[step])]
        if not ids:
            return False
        slot=7+int(sign<0)
        retained=sorted(set(self.pools[slot].tolist()).union(ids))
        self.pools[slot]=self.ref.generator.fk.index(retained)
        self.direction_stage[direction]=step
        return True


class Coverage:
    def __init__(self,c):
        self.c=c
        r=c.ref
        g=r.generator
        size=len(r.entries)
        self.get_index=g.fk.index
        self.phases=self.get_index([
            phase_bounds(vars(x.ref)) if x else (0,0,0,0,int(length),int(length),int(length))
            for x,length in zip(r.courses,r.lengths.tolist(),strict=True)])
        self.max_tick=g.envs.new_zeros(size)
        self.stairs=self.get_index([i for i,x in enumerate(r.courses) if x and x.levels>1])
        self.phase_counts=g.envs.new_zeros(4,size*len(PHASES))
        self.lift=r.plan.liftoff
        self.touch=r.plan.touchdown
        self.foot=r.plan.foot
        self.foot_visits=torch.zeros_like(r.external,dtype=torch.long)
        self.foot_load=torch.zeros_like(self.foot_visits)
        self.loaded=torch.zeros((c.sim.N,r.external.shape[1]),device=g.envs.device,dtype=torch.bool)
        self.reset_counts=g.envs.new_zeros((len(RESET_REASONS),size))
        self.lifetimes=g.envs.new_zeros((len(RESET_REASONS),int(r.lengths.max())+1))
        self.sensor=None
        self.target_level=None
        self.load_enabled=True
        self.max_cap_relax=g.ring.head.new_zeros((),dtype=torch.float64)
        self.cap_relax_count=g.ring.head.new_zeros(())
        g.observe_root_cap=self.observe_cap

    def observe_cap(self,delta):
        self.max_cap_relax.copy_(torch.maximum(self.max_cap_relax,delta.max()))
        self.cap_relax_count.add_(delta.count_nonzero())

    def phase(self,clip,tick):
        return clip*len(PHASES)+(tick[...,None]>=self.phases[clip][...,1:]).sum(-1)

    def record_resets(self,clip,age,reasons):
        for name,mask in reasons.items():
            i=RESET_REASONS.index(name)
            self.reset_counts[i].scatter_add_(0,clip,mask.long())
            self.lifetimes[i].scatter_add_(0,age.clamp_max(self.lifetimes.shape[1]-1),mask.long())
            self.loaded[mask]=False

    def transition(self,ticket,tick,valid,reasons):
        clip=ticket.clip
        at=tick+1
        self.max_tick.scatter_reduce_(0,clip,torch.where(valid,at,0),reduce="amax")
        self.phase_counts[0].scatter_add_(0,self.phase(clip,tick),valid.long())
        valid_steps=self.c.ref.external[clip]&valid[:,None]
        visited=valid_steps&(at[:,None]>=self.lift[clip])&(at[:,None]<=self.touch[clip])
        self.foot_visits.index_add_(0,clip,visited.long())
        # 采集末个物理子步的真实踏面力。每个 Episode 的同一计划落脚仅计一次。
        pending=valid_steps & (at[:,None]-self.touch[clip]).abs().le(5) & ~self.loaded
        ids=pending.any(-1).nonzero().flatten()
        if self.load_enabled and len(ids):
            if self.sensor is None:
                ref=self.c.ref
                self.sensor=StairContacts(self.c.sim.ground_contacts(),self.c.expected_geometry)
                from .m77_terrain import tread_intervals
                from bisect import bisect_right

                levels=[]
                for course in ref.courses:
                    if course is None:
                        levels.append([0]*self.foot.shape[1])
                        continue
                    x=course.ref
                    edges=[b for _,b,_ in tread_intervals(x.surface,x.levels,x.profile)[:-1]]
                    dst=[bisect_right(edges,a[1]) for a in x.aims]
                    levels.append(dst+[0]*(self.foot.shape[1]-len(dst)))
                self.target_level=self.get_index(levels)
            self.sensor.read(ids)
            side=self.foot[clip[ids]].clamp(0,1)
            dst=self.target_level[clip[ids]]
            load=torch.as_tensor(self.sensor.top,device=clip.device)[ids[:,None],side,dst]
            hit=pending[ids]&(load>10.)
            self.loaded[ids]|=hit
            self.foot_load.index_add_(0,clip[ids],hit.long())
        self.record_resets(clip,at,reasons)

    def sample(self,mode,clip,index,actor):
        replay=self.c.replay
        if mode=="wm":
            origin=clip[:,0]
            tick=replay.data["ep_step"][index][:,0]
            self.phase_counts[1].scatter_add_(0,self.phase(origin,tick),torch.ones_like(origin))
        else:
            tick=replay.data["ep_step"][index[:2]]
            row=self.phase(clip,tick)
            if actor:
                self.phase_counts[2].scatter_add_(0,row,torch.ones_like(row))
            self.phase_counts[3].scatter_add_(0,row,torch.ones_like(row))

    def row(self):
        return dict(zip(RESET_REASONS,self.reset_counts.sum(1).tolist(),strict=True)) | {
            "max_reference_tick":int(self.max_tick.max()),
            "max_stair_tick":int(self.max_tick[self.stairs].max()),
            "stair_natural_completion":int(self.reset_counts[0,self.stairs].sum()),
            "root_cap_relax_mm":1000*float(self.max_cap_relax),
            "root_cap_relax_count":int(self.cap_relax_count),
            "episode_age_max":int(self.c.sim.ep_step.max())}

    def dump(self,path):
        r=self.c.ref
        phases=self.phase_counts.view(4,len(r.entries),len(PHASES)).cpu().tolist()
        footprints=self.foot_visits.cpu().tolist()
        loads=self.foot_load.cpu().tolist()
        resets=self.reset_counts.T.cpu().tolist()
        ages=self.max_tick.cpu().tolist()
        roll=[]; foot=[]; phase=[]; ends=[]
        for i,(entry,course,length) in enumerate(zip(r.entries,r.courses,r.lengths.tolist(),strict=True)):
            if entry.name or not any(phases[0][i]):
                continue
            name=course.ref.name if course else f"entry_{i}"
            roll.append(dict(clip=i,case=name,terrain=entry.terrain,total_tick=length,
                max_tick=ages[i],ratio=ages[i]/length,
                **dict(zip(RESET_REASONS,resets[i],strict=True))))
            for k,tag in enumerate(PHASES):
                phase.append(dict(clip=i,case=name,phase=tag,
                    **{n:phases[j][i][k] for j,n in enumerate(("transitions","wm_windows","actor_starts","critic_starts"))}))
            if course:
                for j,(side,_,_,_,lift,touch) in enumerate(course.ref.aims):
                    foot.append(dict(case=name,index=j,foot="L" if side==0 else "R",lift=lift,touch=touch,
                                     visit_ticks=footprints[i][j],target_load_events=loads[i][j]))
        for i,reason in enumerate(RESET_REASONS):
            values=self.lifetimes[i].tolist()
            ends.extend(dict(reason=reason,age=tick,count=count) for tick,count in enumerate(values) if count)
        for name,rows in (("rollout_coverage",roll),("footstep_coverage",foot),("phase_coverage",phase),
                          ("reset_reason_statistics",ends)):
            if rows:
                table(path/f"{name}.csv",rows)


class IntegrityLearner(ContactLearner):
    coverage=None

    def audit_sample(self,mode,clip,mask=None,index=None,actor=True):
        super().audit_sample(mode,clip,mask,index,actor)
        if self.coverage is not None:
            self.coverage.sample(mode,clip,index,actor)


class IntegrityCollection(ContactCollection):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rollout_observer=Coverage(self)
        self.learner.coverage=self.rollout_observer

    def reset(self,ids,*,different=False):
        super().reset(ids,different=different)
        # 首观测会重新填充历史，提前清零使已经结束的 lane 不保留死状态。
        self.history[ids]=0.


def load_catalogue(historical):
    return json.loads((Path(historical)/"preflight/feasible_domain.json").read_text())


@contextmanager
def create(args,cfg,batch,*,smoke=False):
    with create_m77(args,cfg,batch,smoke=smoke,course_type=DirectionCurriculum,learner_type=IntegrityLearner,
                    collection_type=IntegrityCollection,catalogue=load_catalogue(args.historical)) as session:
        yield session


def capture_training(c):
    from warp import to_torch

    sim,ref,replay=c.sim,c.ref,c.replay
    g=ref.generator
    ready=g.ensure_future()
    if not bool(ready.all()):
        raise FloatingPointError(f"评估前未来窗未通过，{g.failures()[:8]}")
    tick=sim.ep_step
    ticket=ref.provider.issue(tick)
    obs=ticket.sample(tick[:,None]+tick.new_tensor((0,16,26)),("landing_goal","phase","contact","foot_R"))
    q=sim.robot.data.joint_pos_target
    state={name:x for name,x in zip(("root","rotation","linear","angular","joints","joint_rate"),sim.state(),strict=True)}
    state.update(pd=q.torch if hasattr(q,"torch") else q,a_prev=sim.a_prev,a_prev2=sim.a_prev2,
                 actor_history=c.history,episode=ticket.episode,tick=tick,clip=ticket.clip,
                 terrain=g.terrain_ids,terrain_version=g.terrain_ids.new_full((),ref.terrain_version),
                 revision=g.ring.revision,versions=ticket.versions,head=g.ring.head,tail=g.ring.tail,
                 target_origins=sim.scene.env_origins,xi=sim.xi,torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(sim.device),sample_rng=c.sample.rng.get_state(),
                 sample_resets=c.sample.resets,**obs)
    solver=sim.physics._solver.mjw_data
    state.update(newton_qpos=to_torch(solver.qpos),newton_qvel=to_torch(solver.qvel),
                 newton_warmstart=to_torch(solver.qacc_warmstart))
    for key,value in sim.curriculum_state().items():
        if torch.is_tensor(value):
            state[f"reset_rng_{key}"]=value
    if replay.size:
        row=(replay.ptr-1)%replay.T
        saved=c.snapshots.load(torch.full_like(tick,row),g.envs)
        state["snapshot_tags"]=c.snapshots.keys[row]
        state["snapshot_versions"]=saved.versions
        state["snapshot_record"]=saved.sample(saved.first[:,None],("phase","landing_goal","foot_p"))["foot_p"]
        state["snapshot_pd"]=replay.data["pd_target"][row]
    tensors=tuple(state.values())
    ids=(replay.ptr,replay.size,c.snapshots.ptr,c.snapshots.size,c.snapshots.available,c.snapshots.data.data_ptr(),
         replay.data["s"].data_ptr(),g.ring.slot_tick.data_ptr(),id(getattr(sim.physics,"_graph",None)))
    return dict(zip(state,(x.clone() for x in tensors),strict=True)),ids


def verify_identical(before,after):
    state,pointers=before
    new,ptr=after
    if ptr!=pointers:
        raise AssertionError("评估改变 Replay、在线缓冲或 CUDA Graph 身份")
    for key,old in state.items():
        torch.testing.assert_close(new[key],old,atol=0.,rtol=0.,msg=f"评估改变现场：{key}")
    return len(state)
