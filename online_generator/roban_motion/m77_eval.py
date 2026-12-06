"""独立 Newton 闭环和全部物理子步的接触统计。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.integration.m4_evaluation import read_only_pose
from supermimic.integration.m451_perturb import apply_perturbation
from supermimic.mdp import flatten_state, unflatten_state

from .m313_training import checked_physics
from .m7_4 import simulation
from .m72_bridge import merge_results
from .m73_assessment import _cycle_batch
from .m74_evaluation import Evaluation, StairContacts
from .m75_networks import HeightPolicy
from .m77_domain import Course
from .m77_runtime import components, initialization, runtime
from .m77_terrain import tread_intervals


class SubstepCapture(Evaluation):
    strict_diagnostics=True

    def __init__(self,*a,collect=True,audit=False):
        super().__init__(*a)
        self.collect=collect
        self.audit=audit
        self.controls=0
        self.state_checks=0
        self.tracks={}
        self.events=[]

    def sensors(self,sim):
        from newton import Contacts
        from warp import zeros, spatial_vector

        original=sim.ground_contacts()
        self.primary=StairContacts(original,self.expected,positions=self.collect)
        self.sim=sim
        self.ids=self.c.ref.generator.envs[:len(self.entries)]
        c=original.contacts
        independent=sim.ground_contacts()
        independent.contacts=Contacts(c.rigid_contact_max,c.soft_contact_max,device=sim.device)
        independent.contacts.force=zeros(c.rigid_contact_max+c.soft_contact_max,dtype=spatial_vector,device=sim.device)
        self.sub_sensor=StairContacts(independent,self.expected)
        self.reset_control()
        return self.primary

    def reset_control(self):
        n=self.sim.N
        self.full_edge=np.zeros((n,2))
        self.full_tread=np.zeros((n,2))
        self.edge_impulse=np.zeros((n,2))
        self.tread_impulse=np.zeros((n,2))
        self.nonfoot=np.zeros(n,dtype=int)
        self.substeps=0

    def integrate(self,sim,state,pd,**kwargs):
        if not self.collect:
            return checked_physics(sim,state,pd,**kwargs)
        self.reset_control()
        manager=sim.physics
        if manager._cfg.use_cuda_graph:
            raise RuntimeError("全子步诊断须使用逐子步执行模式")
        step=manager._step_solver
        def observe(s0,s1,control,contacts,dt):
            step(s0,s1,control,contacts,dt)
            snapshots=()
            if self.audit and self.controls in (0,32,80,148) and self.substeps in (0,7):
                # 对同一个已完成物理子步核对状态与求解器热启动，避免用重启轨迹推断写入。
                from warp import to_torch
                data=manager._solver.mjw_data
                live=tuple(to_torch(x) for x in (s1.body_q,s1.body_qd,s1.joint_q,s1.joint_qd,data.qpos,data.qvel,
                                                  data.qacc_warmstart,data.efc.force))
                snapshots=tuple((x,x.clone()) for x in live)
            _,_,other=self.sub_sensor.read(self.ids,state=s1)
            for value,prior in snapshots:
                torch.testing.assert_close(value,prior,atol=0.,rtol=0.,equal_nan=True)
            self.state_checks+=int(bool(snapshots))
            top=self.sub_sensor.top.sum(-1)
            np.maximum(self.full_edge,self.sub_sensor.edge[...,1],out=self.full_edge)
            np.maximum(self.full_tread,top,out=self.full_tread)
            self.edge_impulse+=self.sub_sensor.edge_force_sum*dt
            self.tread_impulse+=top*dt
            self.nonfoot+=other>0
            self.substeps+=1
        manager._step_solver=observe
        try:
            result=checked_physics(sim,state,pd,**kwargs)
        finally:
            manager._step_solver=step
        if self.substeps!=8 or not np.isclose(manager._solver_dt*8,.02):
            raise RuntimeError("全子步统计须观测每个 20 ms 控制周期的八个 2.5 ms 物理子步")
        self.controls+=1
        return result

    def contact(self,batch,sensors,sole,R,ticket,f):
        super().contact(batch,sensors,sole,R,ticket,f)
        extra=dict(full_edge=self.full_edge,full_tread=self.full_tread,edge_impulse=self.edge_impulse,
                   tread_impulse=self.tread_impulse,substep_nonfoot=self.nonfoot)
        batch.update({k:torch.from_numpy(v.copy()) for k,v in extra.items()})
        if self.collect:
            batch["contact_xyz"]=torch.from_numpy(sensors.contact_xyz)

    def tread_rules(self,course):
        if not course.ref.profile:
            return super().tread_rules(course)
        regions=tread_intervals(course.ref.surface,course.ref.levels,course.ref.profile)
        edges=[r[1] for r in regions[:-1]]
        return lambda x:int(np.searchsorted(edges,x,side="right")),lambda i:regions[i][:2]

    def contact_event(self,i,t,event):
        _,entry=self.entries[i]
        self.events.append(dict(case=entry.name,seed=entry.seed,**event))

    def trial(self,i,t,row):
        super().trial(i,t,row)
        clip,entry=self.entries[i]
        m=self.c.ref.courses[clip]
        n=int(row["steps"])+1
        if m is not None:
            row["cm"]=m.cm
        row.update(terrain_id=entry.terrain,last_edge_peak_n=float(t["edges"][:n,:,1].max(initial=0)),
                   full_edge_peak_n=float(t["full_edge"][:n].max(initial=0)) if self.collect else "",
                   full_tread_peak_n=float(t["full_tread"][:n].max(initial=0)) if self.collect else "",
                   edge_impulse_ns=float(t["edge_impulse"][:n].sum()) if self.collect else "",
                   tread_impulse_ns=float(t["tread_impulse"][:n].sum()) if self.collect else "",
                   nonfoot_substeps=int(t["substep_nonfoot"][:n].sum()) if self.collect else "",
                   last_strict_complete=row.get("strict_complete",""))
        if m is not None and self.collect:
            row["strict_complete"]=int(row["strict_complete"] and row["full_edge_peak_n"]<100.
                                       and row["nonfoot_substeps"]==0)
        if self.c.keep_tracks(entry):
            self.tracks.update({f"{entry.name}:{entry.seed}:{k}":t[k] for k in (
                "p","R","q","sole_R","foot","ref_root","ref_rot","ref_q","ref_contact","ref_landing","target_R",
                "tops","edges","full_edge","full_tread","edge_impulse","tread_impulse","substep_nonfoot")})
            self.tracks[f"{entry.name}:{entry.seed}:info"]=np.array([entry.terrain,n-1])


def regression(ref,*,full):
    entries=[(i,e) for i,e in enumerate(ref.entries) if e.name]
    if full:
        return entries
    historical={"D0_0","D0_3","D0_6","D1_5","D1_10","D1_cross",
                "D2_step_up_01_1_L","D2_step_up_02_1_R","D2_step_up_03_1_L",
                "D2_step_down_01_1_R","D2_step_down_02_1_L","D2_step_down_03_1_R",
                "D3_step_up_04_1_R","D3_step_down_05_1_L"}
    chosen=set(historical)
    for direction in (1,-1):
        accepted=[ref.courses[i] for i,e in entries if e.name.startswith("D6") and ref.courses[i].sign==direction]
        for group in ([c for c in accepted if c.ref.profile],
                      [c for c in accepted if not c.ref.profile and c.levels>=4],accepted):
            if group:
                chosen.add("D6_"+max(group,key=lambda c:(c.cm,c.levels)).ref.name)
    return [(i,e) for i,e in entries if e.name in chosen]


def run(args,cfg,*,actor_path=None,output_prefix="zero_shot",iteration=3000,full=False,
        save_tracks=False,independent=False,mini=False,entries_for=None,catalogue=None,capture_type=SubstepCapture):
    pars,motion,original=components(args.device,cfg)
    saved=initialization(cfg)["pi"] if actor_path is None else torch.load(actor_path,weights_only=True,map_location="cpu")
    cpu,ref=runtime(args,cfg,args.batch,motion,original,catalogue=catalogue)
    actor=HeightPolicy(ref.task,pars,ref.heightmap).to(args.device).eval()
    actor.load_state_dict(saved)
    entries=regression(ref,full=full) if entries_for is None else entries_for(ref)
    if mini:
        historical=next((i,e) for i,e in entries if e.name=="D2_step_down_03_1_R" and e.perturb)
        staircase=min(((i,e) for i,e in enumerate(ref.entries) if e.name.startswith("D6")),
                      key=lambda item:ref.courses[item[0]].ref.end)
        entries=[historical,staircase]
    if independent:
        entries=[(i,replace(e,seed=(77203 if e.perturb else 77201))) for i,e in entries]
    if not entries or (entries_for is None and not any(e.name.startswith("D6") for _,e in entries)):
        raise RuntimeError("没有已验收的连续楼梯可用于闭环回归")
    # 级数多的楼梯和长坡集中运行，配对编号仍取协议中的原顺序。
    lengths=ref.lengths.tolist()
    picked=sorted(enumerate(entries),key=lambda r:lengths[r[1][0]],reverse=True)
    order={(e.name,e.seed):i for i,(_,e) in enumerate(entries)}
    rows=[]; tracks={}; events=[]
    observation={}
    with simulation(args,cfg,args.batch,pars,motion,original,cpu,ref,observe_substeps=True) as (sim,expected,geometry):
        ctx=SimpleNamespace(sim=sim,ref=ref,task=ref.task,pars=pars,
                            keep_tracks=lambda _:actor_path is None or save_tracks)
        ctx.eval_action=lambda state,tid,obs,goal:actor(obs,goal,ref.heightmap(*unflatten_state(flatten_state(state))[:2],tid))
        if actor_path is None and not independent:
            # 同一引擎和种子的重复闭环验证，收集开关不得改变状态轨迹。
            test=[next((i,e) for i,e in entries if e.name=="D2_step_down_03_1_R" and e.perturb)]
            values=[]
            for enabled in (False,False,True):
                capture=SubstepCapture(ctx,test,expected,[0],collect=enabled,audit=enabled)
                _cycle_batch(ctx,iteration,test,apply_perturbation,read_only_pose,capture=capture)
                values.append(capture.tracks)
            for key in values[0]:
                if key.endswith(":ref_root"):
                    np.testing.assert_allclose(values[0][key],values[2][key],atol=2e-6,rtol=0.,err_msg=key)
                if key.endswith(":p"):
                    observation["untapped_repeat_root_delta_m"]=float(np.max(np.abs(values[0][key]-values[1][key])))
                    observation["tapped_repeat_root_delta_m"]=float(np.max(np.abs(values[1][key]-values[2][key])))
            observation["substep_state_checks"]=capture.state_checks
            if capture.state_checks<4:
                raise RuntimeError("用于物理状态入侵检查的子步数量不足")
            print(f"全子步导出前后物理状态逐值一致｜{observation}｜踏面误差 {geometry:.3g} m",flush=True)
        for start in range(0,len(entries),sim.N):
            lanes,batch=zip(*picked[start:start+sim.N],strict=True)
            capture=capture_type(ctx,batch,expected,lanes)
            rows.extend(_cycle_batch(ctx,iteration,list(batch),apply_perturbation,read_only_pose,capture=capture))
            tracks.update(capture.tracks)
            events.extend(capture.events)
            print(f"Newton 闭环 {min(start+sim.N,len(entries))}/{len(entries)}",flush=True)
    rows.sort(key=lambda r:order[r["case"],r["seed"]])
    if actor_path is None or save_tracks:
        import json
        pre=args.output/"preflight"
        merge_results(pre/f"{output_prefix}.csv",rows,("case","seed"))
        merge_results(pre/f"{output_prefix}_touchdowns.csv",events,("case","seed","touch_s","foot"))
        data={f"{e.name}:{e.seed}":dict(surface=ref.surfaces[e.terrain].surface,levels=ref.surfaces[e.terrain].levels,
                                     profile=ref.surfaces[e.terrain].profile,
                                     frequency=ref.courses[i].frequency if isinstance(ref.courses[i],Course) else e.command[1],
                                     seed=e.seed,case=e.name)
              for i,e in entries}
        data["geometry_error_m"]=geometry
        data["observation_audit"]=observation
        (pre/f"{output_prefix}_scenes.json").write_text(json.dumps(data,ensure_ascii=False)+"\n")
        np.savez_compressed(pre/f"{output_prefix}_rollouts.npz",**tracks)
    return rows
