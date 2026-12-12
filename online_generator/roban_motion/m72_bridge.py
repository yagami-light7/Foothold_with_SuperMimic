"""SuperMimic 地形语义、J6000 实际 Newton 闭环及小规模学习链路验收。"""

from argparse import ArgumentParser, Namespace
from contextlib import chdir
from copy import deepcopy
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .m3_11 import PROJECT, setup
from .m311_kinematics import qrot
from .m311_replay import SnapshotValues, capture_reference
from .m313_reference import StaticBank, encode, from_legacy
from .m313_reward import make_task
from .m313_training import checked_physics
from .m3141_validation import write_csv
from .m71_experiments import cases, make_generator, terrain_model
from .m72_online import RefinedTerrainGenerator
from .m7_2 import load_bundle
from .terrain import HeightMap


class TerrainReward:
    """只读地形条件。离散踏面选择固定，几何距离保留张量梯度。"""

    dim = 8

    def __init__(self, generator, task):
        self.geom, self.fk = generator.terrain_geometry, generator.fk
        self.terrain = self.geom.terrain
        self.kin, self.feet = task.kin, task.motion.foot_indices
        local = self.geom.feet
        offset = self.geom.position[local]-self.fk.sole_offset[:, None]
        self.offset = offset.float()
        quat = self.geom.quat[local, None, :]
        self.basis = qrot(quat, self.fk.eye[None,None]).float()
        self.size, self.kind = self.geom.size[local], self.geom.kind[local]

    def terrain_ids(self, shape, device):
        return torch.zeros(shape, dtype=torch.long, device=device)

    def sample(self, xy):
        return self.terrain.query(xy, self.terrain_ids(xy.shape[:-1], xy.device))

    def surface(self, xy):
        s = self.sample(xy)
        return s.height.to(xy.dtype), s.valid, torch.zeros_like(s.height,dtype=xy.dtype)

    def contract(self):
        return dict(version=1,mode="world_ground_truth",wm_dim=self.dim,episode_terrain="fixed_scene")

    def foot_gaps(self, sole, rotation):
        offset = (rotation[:,:,None]@self.offset[...,None]).squeeze(-1)
        centers = sole[...,None,:]+offset
        axes = self.basis[None]@rotation[:,:,None].mT
        ids = self.terrain_ids(sole.shape[:2], sole.device).flatten()
        size = self.size.expand(len(sole),-1,-1,-1).flatten(0,1)
        kind = self.kind.expand(len(sole),-1,-1).flatten(0,1)
        gap = self.geom._ground(centers.double().flatten(0,1), axes.double().flatten(0,1), size, kind, ids)
        return gap.reshape(len(sole),2,-1).to(sole)

    def clearance(self, sole, rotation):
        return self.foot_gaps(sole,rotation).amin(-1)

    def foot_state(self, state):
        return self.foot_state_from_fk(self.kin.forward(*state))

    def foot_state_from_fk(self, result):
        p, r, v, w = result
        return (p[:,self.feet]+(r[:,self.feet]@self.fk.sole_offset.float()[...,None]).squeeze(-1),
                r[:,self.feet], v[:,self.feet], w[:,self.feet])

    def __call__(self,state):
        from supermimic.rotations import yaw_mat

        sole,r,_,_ = self.foot_state(state)
        h, normal, _, _ = self.sample(sole[...,:2])
        heading = yaw_mat(state[1])
        local = (heading[:,None].mT@normal.float()[...,None]).squeeze(-1)[...,:2]
        ahead = sole[...,:2]+.12*heading[:,None,:2,0]
        dh = self.sample(ahead).height-h
        return torch.cat((self.clearance(sole,r),local.flatten(1),dh.float()),-1)


def reference_bank(data, original, device):
    from supermimic.integration.m53_task import ArmKeypoints

    tensor=lambda x: torch.as_tensor(x,device=device)
    contact=data["contact"]
    states=np.where(contact[...,None],data["target_position"],0.).copy()
    since=np.full(contact.shape,-6,dtype=int)
    goal=states.copy()
    for foot in range(2):
        for t in range(len(contact)):
            if t and not contact[t,foot]:
                states[t,foot]=states[t-1,foot]
            if t and not (contact[t,foot] and not contact[t-1,foot]):
                since[t,foot]=since[t-1,foot]
            elif t:
                since[t,foot]=t
        next_touch=data["target_position"][-1,foot]
        for t in range(len(contact)-1,-1,-1):
            if contact[t,foot]:
                next_touch=data["target_position"][t,foot]
            goal[t,foot]=next_touch
    fields=(*[tensor(data[k]).float() for k in ("root_position","root_quaternion","root_velocity","root_angular_velocity",
        "joint_position","joint_velocity","sole_position","sole_quaternion")],tensor(contact),
        tensor(data["swing_progress"]).float(),tensor(states).float(),tensor(since),tensor(goal).float())
    snap=SnapshotValues(*fields)
    clock=torch.arange(len(contact),device=device)
    pack=from_legacy(snap,(clock,snap.foot_position[(clock-1).clamp_min(0)]),
                     original.kin,original.motion.foot_indices,original.hand_ids,original.cfg.landing_hold_s)
    q=snap.joint_position
    eye=torch.eye(3,device=device).expand(len(q),3,3)
    zeros=q.new_zeros((len(q),3))
    body,rot,*_=original.kin.forward(zeros,eye,zeros,zeros,q,snap.joint_velocity)
    elbows=ArmKeypoints(original.kin).elbows(body,rot)
    records=torch.cat((encode(pack),elbows.flatten(-2)),-1)
    bank=StaticBank(records,clock[:1],clock[-1:],online_semantics=True)
    initial=(snap.root_position,pack["root_R"],snap.root_velocity,snap.root_angular_velocity,q,snap.joint_velocity)
    return bank,initial


def terrain_solids(robot, case, height_map=None):
    """返回碰撞盒的顶面中心、法向和半尺寸，统一采用世界米与 WXYZ。"""
    if height_map is not None:
        if height_map.mode != "cell" or height_map.count != 1:
            raise ValueError("Newton 当前支持逐场景常高格；双线性曲面须有独立的几何实现")
        h = height_map.heights[0].cpu().numpy()
        valid = height_map.valid[0].cpu().numpy()
        origin = height_map.origin[0].cpu().numpy()
        resolution = height_map.resolution
        if not valid.any():
            raise ValueError("高程图没有有效格")
        bottom = h[valid].min()-1.
        for iy, ix in np.argwhere(valid):
            x,y = origin+resolution*(np.array([ix,iy])+.5)
            yield (f"cell_{iy}_{ix}", np.array([x,y,h[iy,ix]]), np.array([1.,0.,0.,0.]),
                   np.array([resolution/2,resolution/2,(h[iy,ix]-bottom)/2]))
        return
    model = terrain_model(robot,case.surface,case.levels,getattr(case,"profile",()))
    for i in np.flatnonzero(model.geom_bodyid==0):
        p = model.geom_pos[i].copy()
        q = model.geom_quat[i].copy()
        normal = surface_normal(q)
        if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_PLANE:
            half = np.array([6.,1.5,.25])
        else:
            half = model.geom_size[i].copy()
            p += normal*half[2]
        yield str(i),p,q,half


def surface_normal(wxyz):
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot,wxyz)
    return rot.reshape(3,3)[:,2]


def physics_scene(robot, case, count, height_map=None):
    from isaaclab.assets import AssetBaseCfg
    import isaaclab.sim as sim
    from supermimic.env import TrackingSceneCfg

    scene=TrackingSceneCfg(num_envs=count,env_spacing=0.,replicate_physics=True)
    if height_map is None and not np.any(np.asarray(case.surface)[2:]):
        return scene
    scene.ground=None
    for i,top,q,half in terrain_solids(robot,case,height_map):
        p=top-surface_normal(q)*half[2]
        asset=AssetBaseCfg(prim_path=f"/World/m72_ground_{i}",
                           spawn=sim.CuboidCfg(size=tuple(2*half),collision_props=sim.CollisionPropertiesCfg()),
                           init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(p),rot=tuple(q[[1,2,3,0]])))
        setattr(scene,f"terrain_{i}",asset)
    return scene


def _joint_report(track, case, perturb):
    from supermimic.integration.m4_evaluation import (CONTACT_FORCE_N, MIN_STANCE_S, MIN_SWING_LIFT_M,
                                                      MIN_SWING_S, TOUCHDOWN_WINDOW_S, TOUCHDOWN_XY_ERROR_M)

    p, R, sole, gap, force, q, terminated, body = (track[k] for k in
        ("p","R","foot","gap","force","q","failure","body_gap"))
    last=next((i for i,x in enumerate(terminated) if x),len(p)-1)
    details=dict(case=case, seed=64093 if perturb else 64091, perturb=int(perturb), steps=last,
                 survived=int(terminated[last]==""), termination=terminated[last] or "time_limit")
    ref=track["ref"]
    actual=(force>CONTACT_FORCE_N)
    matched=planned=0
    minimum_swing=[]
    support_spans=[]
    slip=[]
    for side in range(2):
        touchdown=np.flatnonzero(np.diff(ref["contact"][:,side].astype(int))==1)+1
        lift=np.flatnonzero(np.diff(ref["contact"][:,side].astype(int))==-1)+1
        candidates=np.flatnonzero(np.diff(actual[:last+1,side].astype(int))==1)+1
        used=set()
        for i,t in enumerate(touchdown):
            planned+=1
            nearest=sorted((j for j in candidates if j not in used), key=lambda j:abs(j-t))
            if not nearest:
                continue
            j=nearest[0]
            if abs(j-t)*.02>TOUCHDOWN_WINDOW_S:
                continue
            used.add(j)
            before=min(j,lift[min(i,len(lift)-1)]) if len(lift) else j
            clearance=float(gap[before:j+1,side].max())
            minimum_swing.append(clearance)
            length=0
            for value in actual[j:last+1,side]:
                if not value:
                    break
                length+=1
            support_spans.append(length*.02)
            if length:
                slip.append(float(np.linalg.norm(sole[j:j+length,side]-sole[j,side],axis=-1).max()))
            off=j
            while off>0 and not actual[off-1,side]:
                off-=1
            err=np.linalg.norm(sole[j,side,:2]-ref["target_position"][t,side,:2])
            matched+=int(err<=TOUCHDOWN_XY_ERROR_M and clearance>=MIN_SWING_LIFT_M and
                         length*.02>=MIN_STANCE_S and (j-off)*.02>=MIN_SWING_S)
    n=last+1
    scheduled_swing=~ref["contact"][:n]
    timed_stance=actual[:n] & ref["contact"][:n]
    rms=lambda a: float(np.sqrt(np.square(a).mean()))
    vel,acc,jerk=(np.diff(q[:n],n=i,axis=0)/.02**i for i in (1,2,3))
    err=p[:n]-ref["root_position"][:n]
    from scipy.spatial.transform import Rotation
    ref_rotation=Rotation.from_quat(ref["root_quaternion"][:n],scalar_first=True).as_matrix()
    tilt=np.rad2deg(np.arccos(np.sum(R[:n,:,2]*ref_rotation[:,:,2],axis=-1).clip(-1.,1.)))
    heading=np.arctan2(R[:n,1,0],R[:n,0,0])-np.arctan2(ref_rotation[:,1,0],ref_rotation[:,0,0])
    details.update(planned=planned,matched=matched,foot_rmse_m=rms(np.linalg.norm(sole[:n]-ref["sole_position"][:n],axis=-1)),
                   root_xy_m=rms(np.linalg.norm(err[:,:2],axis=-1)),root_z_m=rms(err[:,2]),root_tilt_deg=rms(tilt),
                   root_heading_deg=np.rad2deg(rms(np.arctan2(np.sin(heading),np.cos(heading)))),
                   swing_clearance_m=np.mean(minimum_swing) if minimum_swing else "",
                   support_seconds=np.mean(support_spans) if support_spans else "", slip_m=np.mean(slip) if slip else "",
                   swing_min_gap_mm=1e3*float(gap[:n][scheduled_swing].min()) if scheduled_swing.any() else "",
                   measured_foot_contacts=int(track["contact_count"][:n].sum()),
                   max_normal_force_n=float(force[:n].max()), planned_stance_fraction=float(timed_stance.mean()),
                   nonfoot_contacts=int(track["nonfoot_contact"][:n].sum()),
                   min_body_gap_m=float(np.min(body[:n])),joint_v=float(np.abs(vel).max(initial=0)),
                   joint_a=float(np.abs(acc).max(initial=0)),joint_jerk=float(np.abs(jerk).max(initial=0)))
    return details


def _audit_physics(sim, terrain, robot, case, height_map=None):
    import warp as wp

    newton=sim.physics.get_model()
    shapes=wp.to_torch(newton.shape_transform).cpu().numpy()
    size=wp.to_torch(newton.shape_scale).cpu().numpy()
    labels=newton.shape_label
    from scipy.spatial.transform import Rotation
    assert torch.equal(sim.scene.env_origins,torch.zeros_like(sim.scene.env_origins))
    names=[i for i,label in enumerate(labels) if "m72_ground_" in label]
    if not names:
        if height_map is not None or np.any(np.asarray(case.surface)[2:]):
            raise RuntimeError("Newton 未生成指定地形碰撞体")
        if not any("ground" in label.lower() for label in labels):
            raise RuntimeError("Newton 默认平地碰撞体缺失")
    match=[]
    for i,top,q,half in terrain_solids(robot,case,height_map) if names else ():
        source=[j for j in names if f"m72_ground_{i}/" in labels[j] or labels[j].endswith(f"m72_ground_{i}")]
        if not source:
            raise RuntimeError(f"Newton 找不到地形碰撞编号 {i}")
        j=source[0]
        pose=shapes[j]
        actual_normal=Rotation.from_quat(pose[3:]).as_matrix()[:,2]
        want_normal=surface_normal(q)
        pos=pose[:3]+actual_normal*size[j,2]
        error=np.linalg.norm(pos-top)
        normal_error=np.linalg.norm(actual_normal-want_normal)
        sample=terrain.sample(terrain.fk.tensor(pos[None,:2]))
        query_error=abs(float(sample.height[0])-pos[2])
        if not bool(sample.valid[0]) or query_error>2e-5:
            raise RuntimeError(f"Newton 顶面与 Generator 独立查询不符，误差 {query_error:.6g}")
        if not np.allclose(size[j],half,atol=2e-6):
            raise RuntimeError("Newton 踏面碰撞尺寸不符")
        if error>2e-5 or normal_error>2e-5:
            raise RuntimeError(f"Newton 地形与查询不符，位置误差 {error:.6g}，法线误差 {normal_error:.6g}")
        match.append((error,normal_error,query_error))
    sole=terrain.fk.sole_offset.float()
    offset=sim.motion.sole_offsets
    offset_error=float((sole-offset).abs().max())*1e3
    if offset_error>1e-3:
        raise RuntimeError("SuperMimic 与 Generator 足底偏移不一致")
    return dict(shapes=len(match) or 1,origin_mm=1e3*max((x[0] for x in match),default=0.),
                normal_error=max((x[1] for x in match),default=0.),sole_offset_error_mm=offset_error,
                height_query_mm=1e3*max((x[2] for x in match),default=0.))


@torch.no_grad()
def closed_rollout(sim, original, actor, terrain, bank, data, pars, *, use_terrain):
    from supermimic.integration.m60_task import EpisodeProvider
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.integration.m4_evaluation import read_only_pose
    from supermimic.rotations import mat_to_quat

    task=make_task(original,terrain=terrain if use_terrain else None)
    ids=torch.arange(2,device=sim.device)
    provider=EpisodeProvider(bank,None,torch.ones(1,dtype=torch.bool,device=sim.device),2,sim.device)
    provider.reset(ids,ids*0,ids.bool() & False)
    frames=sim.motion.clip_start[0].expand_as(ids)
    sim.reset(ids,frames)
    apply_perturbation(sim,[64091,64093],"combined",1.)
    sim.reset(ids[:1],frames[:1])
    sim.refresh_startup_pose(ids)
    sensors=sim.ground_contacts()
    hist=None
    traces={}
    failed=torch.zeros_like(ids)
    stages={0:"",1:"fall_height_or_tilt",2:"physics_guard",3:"nonfoot_terrain"}
    physical=terrain.geom
    is_foot=torch.zeros_like(physical.kind,dtype=torch.bool)
    is_foot[physical.feet]=True
    for tick in range(len(data["time"])):
        clock=ids*0+tick
        state=sim.state()
        ticket=provider.issue(clock)
        sole,rotation,_,_=terrain.foot_state(state)
        gap=terrain.clearance(sole,rotation)
        world=terrain.fk.forward(state[0].double(),mat_to_quat(state[1]).double(),state[4].double())
        centers,basis=physical.geom_pose(world)
        bodies=physical._ground(centers,basis,physical.size,physical.kind,ids*0)
        min_body=bodies[:,~is_foot].amin(-1)
        if tick:
            fallen=task.termination(state,clock)
            failed=torch.where((failed==0)&fallen,1,failed)
            failed=torch.where((failed==0)&(min_body<-.001),3,failed)
        count,force,other=sensors.read()
        normal=terrain.sample(sole[...,:2]).normal
        load=(torch.as_tensor(force,device=sole.device)*normal).sum(-1)
        sample=dict(p=state[0],R=state[1],foot=sole,gap=gap,force=load,q=state[4],body_gap=min_body,
                    contact_count=torch.as_tensor(count),nonfoot_contact=torch.as_tensor(other))
        for key,value in sample.items():
            traces.setdefault(key,[]).append(value.cpu().numpy().copy())
        traces.setdefault("failure",[]).append([stages[i] for i in failed.tolist()])
        if tick+1==len(data["time"]) or bool((failed!=0).all()):
            break
        obs=task.goals.obs(task,state,sim.a_prev,sim.xi,clock,ticket)
        hist=obs[:,None].expand(-1,pars.hist,-1) if hist is None else torch.cat((hist[:,1:],obs[:,None]),1)
        command=actor(hist,task.goals.goal(state,clock,clock,ticket))
        running=failed==0
        command=torch.where(running[:,None],command,0.)
        with read_only_pose(sim.robot):
            _,ok=checked_physics(sim,state,sim.pd_target(command),isolate_recoverable=True)
        if ok is not None:
            failed=torch.where(running & ~ok,2,failed)
        sim.ep_step=clock+1
        sim.a_prev=command.clone()
        if len(ids[failed!=0]):
            reset=ids[failed!=0]
            sim.reset(reset,frames[reset])
    return {key:np.asarray(value) for key,value in traces.items()}


def _conditioned_wm(saved, terrain, device):
    from supermimic.networks import WorldModel

    expanded=WorldModel(terrain_provider=terrain).to(device)
    old=saved["wm"]
    state=expanded.state_dict()
    for key,value in old.items():
        if key=="net.0.weight":
            state[key].zero_()
            state[key][:,:value.shape[1]].copy_(value)
        elif key in ("in_norm.mean","in_norm.var"):
            state[key][:value.numel()].copy_(value)
        else:
            state[key].copy_(value)
    expanded.load_state_dict(state)
    return expanded


def smoke(sim, original, pars, config, saved, terrain, bank, case):
    from tempfile import TemporaryDirectory
    from supermimic.integration.m60_task import OnlineReference
    from supermimic.integration.m60_training import Collector, OnlineLearner
    from roban_motion.m313_support import PhaseTiming

    pars=deepcopy(pars)
    pars.buffer_steps=72
    pars.wm_windows=1
    pars.wm_batches=1
    pars.wm_batch=4
    pars.wm_window=8
    pars.pi_batch=4
    pars.critic_epochs=1
    pars.critic_minibatches=1
    pars.no_compile=True
    pars.action_noise=0.
    cfg=config | dict(wm_lr=1e-5,critic_lr=1e-5,actor_lr=1e-5)
    runtime=OnlineReference(original,sim.motion,None,sim.N,sim.device,[case.command],
                            [int(bank.last[0])],[True],bank=bank)
    runtime.task=make_task(original,terrain=terrain)
    expanded=_conditioned_wm(saved,terrain,sim.device)
    learner=OnlineLearner(runtime.task,saved | {"wm":expanded.state_dict()},pars,cfg)
    del expanded

    class LocalCollector(Collector):
        def reset(self, ids):
            sim.reset(ids,sim.motion.clip_start[0].expand_as(ids))
            runtime.reset(ids,ids*0,sim.state())

    with TemporaryDirectory(prefix="m72-smoke-") as tmp:
        timing=PhaseTiming(sim.device)
        timing.on=False
        collector=LocalCollector(sim,runtime,original,learner,pars,timing,Path(tmp),solver_torque=False)
        for i in range(42):
            collector.step(actor=False,audit=True,force_reset=i==24)
        before={name:next(getattr(learner,name).parameters()).detach().clone() for name in ("wm","critic","pi")}
        result=learner.update(collector.replay,collector.snapshots,timing,actor=True,gradient_audit=True)
        changed={f"{name}_updated":int(not torch.equal(value,next(getattr(learner,name).parameters())))
                 for name,value in before.items()}
        audits=collector.audits.tolist()
    return dict(case=case.name,transitions=collector.valid_total,goal_replay_err=audits[0],
                reward_replay_err=audits[1],critic_replay_err=audits[2],wm_input_dim=learner.wm.in_dim,
                **changed, **{k:float(result[k]) for k in ("wm_loss","pi_loss","v_loss","pi_gradnorm","actor_update_norm")})


def run(args):
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import M4TrackingSim, make_m4_sim
    from supermimic.integration.m50_reference import MANIFEST
    from supermimic.integration.m50_task import build_m50_task
    from supermimic.integration.m631_unified import evaluation_config
    from supermimic.kinematics import RobotKinematics
    from supermimic.networks import Policy

    cfg=evaluation_config()
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=False,mmap=True)
    if saved["progress"]["joint"]!=6000:
        raise ValueError("零样本与训练短测固定选择 J6000")
    pars=Namespace(**saved["args"])
    pars.m50_reference_root, pars.m50_library = str(PROJECT/"outputs"), str(MANIFEST)
    motion,goals,original,_=build_m50_task(pars,RobotKinematics(args.device),args.device)
    actual=original.physics_contract(pars)
    history=saved["physical_contract"]
    # 宿主机诊断允许后端软件版本差异，仍要求模型、执行器、时间步和政策维度相同。
    if (saved["task_contract"]!=original.contract() or saved["goal_contract"]!=goals.spec.contract()
            or {k:v for k,v in actual.items() if k!="backend_versions"}
            != {k:v for k,v in history.items() if k!="backend_versions"}):
        raise ValueError("冻结 J6000 的任务、目标或物理参数不匹配")
    print(f"J6000 后端 {history['backend_versions']}，本次宿主机 {actual['backend_versions']}",flush=True)
    actor=Policy(original.obs_dim,original.goals.spec.dim,hist=pars.hist,obs_adapter=pars.obs_adapter).to(args.device)
    actor.load_state_dict(saved["pi"])
    actor.eval().requires_grad_(False)
    bundle=load_bundle(args.output/"references.npz")
    cpu=setup()[2]
    robot=cpu.tasks.robot
    catalog={c.name:c for c in cases()}
    names=args.case or {"evaluate":("flat","uphill_5","downhill_5","cross_slope","step_up_03","step_down_03"),
                        "smoke":("uphill_5",), "geometry":("heightmap_cell",)}[args.task]
    reports,checks=[],[]
    for name in names:
        height_map=None
        if name=="heightmap_cell" and args.task=="geometry":
            # 固定栅格用于实测 Y/X、分辨率、负原点、缺失格及非零台阶高度。
            height_map=HeightMap([[float("nan"),0.,0.,.03,.03], [0.,0.,0.,.03,.03],
                                  [0.,0.,0.,.03,.03], [0.,0.,0.,0.,0.]], .5, (-1.,-1.), mode="cell")
        base="flat" if height_map is not None else name
        if base not in bundle:
            raise ValueError(f"{name} 没有通过独立验收的 M7.2 Reference")
        case,track=catalog[base],bundle[base]
        bank,start=reference_bank(track,original,args.device)
        source=make_generator(cpu,[case],args.device,terrain=height_map,generator_type=RefinedTerrainGenerator)
        terrain=TerrainReward(source,original)

        class TerrainSim(M4TrackingSim):
            def prepare_motion_reset(self,state,frames):
                return tuple(x[:1].expand(len(frames),*x.shape[1:]) for x in start)

        physics=make_m4_sim(args.device,pars)
        with launch_simulation(physics,Namespace(device=args.device,visualizer=None,headless=True)):
            sim=TerrainSim(physics,2,motion,original,eval_mode=True,goals=original.goals,
                           scene_cfg=physics_scene(robot,case,2,height_map))
            checks.append(dict(case=name,**_audit_physics(sim,terrain,robot,case,height_map),
                               **actual["backend_versions"]))
            if args.task=="evaluate":
                data=closed_rollout(sim,original,actor,terrain,bank,track,pars,
                                    use_terrain=bool(np.any(track["surface"][2:])))
                for i in range(2):
                    trial={k:v[:,i] for k,v in data.items()}
                    trial["ref"]=track
                    reports.append(_joint_report(trial,name,bool(i)))
            elif args.task=="smoke":
                reports.append(smoke(sim,original,pars,cfg,saved,terrain,bank,case))
        if reports:
            file="j6000.csv" if args.task=="evaluate" else "smoke.csv"
            merge_results(args.output/file,reports,("case","seed") if args.task=="evaluate" else ("case",))
        if args.task in ("evaluate","geometry"):
            merge_results(args.output/"newton_geometry.csv",checks,("case",))
        print(name,reports[-1] if reports else checks[-1],flush=True)


def merge_results(path, rows, fields):
    def key(row):
        return tuple(str(row[k]) for k in fields)

    previous={}
    if path.is_file():
        with path.open() as stream:
            previous={key(row):row for row in csv.DictReader(stream)}
    previous.update((key(row),row) for row in rows)
    write_csv(path,list(previous.values()))


def flat_regression(args):
    from supermimic.integration.m60_task import solver
    from supermimic.integration.m631_unified import paired_batch, read_rows
    from supermimic.integration.m64_domain import ExpansionGenerator
    from supermimic.integration.m64_evaluation import unpack

    # 复用 M6.4 留出的完整短组、初态和评分协议，保留对历史指标的逐试次对照。
    frozen=args.checkpoint.parents[2]/"final_evaluation"
    panel=json.loads((frozen/"selection.json").read_text())["cases"]
    entries=list(unpack([row for row in panel if row["suite"]=="D0" and row["finite"]]))
    previous={(row["case"],int(row["seed"])):row for row in read_rows(frozen/"trials.csv") if row["group"]=="J6000"}
    payload,_=paired_batch(entries,{"J6000":args.checkpoint},PROJECT/"outputs",solver(),capture=False,
                           generator_type=ExpansionGenerator)
    fields=("survived","planned","matched","foot_rmse_m","root_xy_rmse_m","root_z_rmse_m","termination")
    rows=[]
    for row in payload["trials"]:
        old=previous[row["case"],row["seed"]]
        rows.append(dict(case=row["case"],seed=row["seed"],**{k:row[k] for k in fields},
                         **{f"m64_{k}":old[k] for k in fields}))
    write_csv(args.output/"j6000_flat_regression.csv",rows)
    print(f"D0 平地 {sum(row['survived'] for row in rows)}/{len(rows)} 存活",flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("geometry","evaluate","smoke","flat-regression"))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--checkpoint",type=Path,default=PROJECT.parent/"MySupermimic/outputs/m6_4/online_multidirectional/checkpoints/last.pt")
    parser.add_argument("--output",type=Path,default=PROJECT/"outputs/m7_2")
    parser.add_argument("--case",nargs="+")
    torch.set_num_threads(1)
    with chdir(PROJECT):
        args=parser.parse_args()
        (flat_regression if args.task=="flat-regression" else run)(args)


if __name__=="__main__":
    main()
