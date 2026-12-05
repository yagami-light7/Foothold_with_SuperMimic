"""严格接触事件、独立配对真闭环及可复用的 WM 窗口。"""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from supermimic.integration.m4_evaluation import read_only_pose
from supermimic.integration.m451_perturb import apply_perturbation
from supermimic.integration.m60_task import OnlineTicket
from supermimic.mdp import flatten_state, unflatten_state

from .m7_3 import source
from .m7_4 import simulation
from .m7_5 import OUT as M75, height_runtime
from .m72_bridge import merge_results
from .m73_assessment import _cycle_batch
from .m74_evaluation import StairContacts, evaluation_entries, platform_fraction
from .m75_diagnostics import WindowCapture
from .m75_networks import HeightPolicy


CANDIDATES={4000:"iter_04500.pt",5500:"best_unified.pt",6000:"last.pt"}
BASE_SEEDS=(76101,76103,76107)
FINAL_SEEDS=(76201,76203,76207)


def historical(joint):
    path=M75/"checkpoints"/CANDIDATES[joint]
    state=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    p=state["progress"]
    if (p["joint"],p["adaptation"],state["terrain_version"])!=(joint,500,3):
        raise ValueError(f"M7.5 权重轮次或地形契约不正确：{path}")
    return state


def protocol(ref, *, final=False):
    frozen=evaluation_entries(ref,True)
    fixed=[(i,e) for i,e in frozen if not e.perturb]
    short={"D0_3","D0_5","D0_6","D1_3","D1_8","D1_cross"}
    seeds=FINAL_SEEDS if final else BASE_SEEDS
    entries=[(i,replace(e,seed=seed,perturb=seed!=seeds[0]))
             for i,e in fixed if final or e.name.startswith("D2") or e.name in short
             for seed in seeds]
    if not final:
        entries.extend((i,e) for i,e in frozen if e.name.startswith("D2"))
    return entries


@torch.no_grad()
def reward_trace(task,terrain,tid,states,records,ticks,controls,*,terms=True):
    # 逐行使用该触地帧自己的历史参考。动作与 PD 来自上一步实际控制。
    device=terrain.active.device if terrain.active is not None else terrain.terrain.parameters.device
    states,records,ticks=(x.to(device) for x in (states,records,ticks))
    ids=torch.arange(len(ticks),device=device)
    yes=torch.ones_like(ids,dtype=torch.bool)
    ticket=OnlineTicket(ids,ticks,ids,ids,yes,ticks,None,lambda *_:records[:,None],yes)
    kwargs={k:x.to(device) for k,x in controls.items()}
    with terrain.bind(torch.full_like(ids,tid)):
        return task.reward(unflatten_state(states),ticks,kwargs["a"],kwargs["a_prev"],terms=terms,
                           command=ticket,ep_step=ticks,a_prev2=kwargs["a_prev2"],pd_target=kwargs["pd_target"])


class ContactCapture(WindowCapture):
    probe_suites=("D2","D3","D4","D5")
    labels=("current_edge","current_switch","current_wrong_tread","current_scrape","current_pre_fall",
            "current_late_swing","current_touchdown","current_orientation")
    term_names=("swing_position","swing_orientation","stance_position","stance_yaw_huber","stance_angular_slip",
                "swing_clearance","contact_schedule","touchdown","collision","slip","root_tilt","root_xy",
                "root_heading","action_rate","upper_action_smoothness","contact_tilt","contact_heading","contact_height")

    def __init__(self,*args,diagnose=True):
        super().__init__(*args)
        self.diagnose=diagnose
        self.events=[]
        self.tracks={}
        self.pending=[]

    def sensors(self,sim):
        return StairContacts(sim.ground_contacts(),self.expected,positions=self.diagnose)

    def contact(self,batch,sensors,sole,R,ticket,f):
        super().contact(batch,sensors,sole,R,ticket,f)
        if self.diagnose:
            td=self.c.ref.entry_terrain[ticket.clip]
            with self.c.ref.terrain.bind(td):
                batch["geom_gap"]=self.c.ref.terrain.foot_gaps(sole,R)
            batch["contact_xyz"]=torch.from_numpy(sensors.contact_xyz)

    def contact_event(self,i,t,event):
        clip,entry=self.entries[i]
        event=dict(event,case=entry.name,seed=entry.seed,terrain_id=entry.terrain,
                   event=len(self.events),first="L" if self.c.ref.courses[clip].first==0 else "R")
        self.events.append(event)
        self.pending.append(event)

    def window_candidates(self,i,t,row,wrong_frames):
        super().window_candidates(i,t,row,wrong_frames)
        if i not in self.indices:
            return
        last=int(row["steps"])
        events=[(e,int(round(e["actual_s"]/.02))) for e in self.pending if "actual_s" in e]
        if events:
            # 优先选用跨到目标踏面的触地，保留接近步作为后备。
            _,frame=next(((e,f) for e,f in events if e["expected_tread"]>0),events[0])
            self.add_window(i,5,max(0,frame-6),last)
            self.add_window(i,6,frame,last)
        for event,frame in events:
            if "tilt" in event["reasons"].split("|"):
                self.add_window(i,7,frame,last)

    def trial(self,i,t,row):
        clip,entry=self.entries[i]
        self.pending=[]
        super().trial(i,t,row)
        row["terrain_id"]=entry.terrain
        if not self.diagnose:
            return
        last=int(row["steps"])
        if self.c.keep_tracks(entry):
            # 视频保留完整参考画面，提前终止后保持最后有效的实际构型。
            keys=("p","R","q","qd","foot","sole_R","force","gap","tops","edges","target_R","ref_root",
                  "ref_rot","ref_q","ref_foot","ref_contact","ref_landing","active","geom_gap","contact_xyz")
            self.tracks.update({f"{entry.name}:{entry.seed}:{k}":t[k] for k in keys})
            self.tracks[f"{entry.name}:{entry.seed}:info"]=np.array([entry.terrain,last])
        if i not in self.indices or not self.pending:
            return
        j=self.indices[i]
        frames=[max(1,min(last,int(round(e.get("actual_s",e["touch_s"])/.02)))) for e in self.pending]
        selected=sorted({k for f in frames for k in range(max(1,f-10),min(last,f+10)+1)
                         if k in self.frames and k-1 in self.controls})
        if not selected:
            return
        f={k:n for n,k in enumerate(selected)}
        stack=lambda store,key,lag=0:torch.stack([store[k-lag][key][j] for k in selected])
        ref=stack(self.frames,"record")
        state=stack(self.frames,"s")
        clocks=stack(self.frames,"f")
        controls={k:stack(self.controls,k,1) for k in ("a","a_prev","a_prev2","pd_target")}
        reward,detail=reward_trace(self.c.task,self.c.ref.terrain,entry.terrain,state,ref,clocks,controls)
        detail={key:(detail[key].cpu().numpy(),detail[key+"_contribution"].cpu().numpy())
                for key in self.term_names if key in detail and key+"_contribution" in detail}
        course=self.c.ref.courses[clip]
        lo,_,z0,_,_,width,rise=course.ref.surface
        for event,center in zip(self.pending,frames,strict=True):
            ix=np.array([k for k in selected if abs(k-center)<=10])
            if not len(ix):
                continue
            positions=np.array([f[k] for k in ix])
            side=int(event["foot"]=="right")
            p=t["foot"][ix,side]
            actual=t["sole_R"][ix,side]
            planned=int(round(event["touch_s"]/.02))
            desired=np.broadcast_to(t["target_R"][planned,side],actual.shape)
            dst=np.floor((t["ref_landing"][ix,side,0]-lo)/width).astype(int).clip(0,course.levels)
            poly=self.c.ref.terrain.corners[side].cpu().numpy()@actual.transpose(0,2,1)+p[:,None]
            area=np.array([platform_fraction(corners[:,:2],lo+d*width if d else -np.inf,
                           lo+(d+1)*width if d<course.levels else np.inf) for corners,d in zip(poly,dst,strict=True)])
            motion=Rotation.from_matrix(t["sole_R"][:last+1,side])
            angular=(motion[1:]*motion[:-1].inv()).as_rotvec()/.02
            velocity=np.diff(t["foot"][:last+1,side],axis=0)/.02
            ns=f"{entry.name}:{entry.seed}:event{event['event']}"
            metrics=dict(frame=ix,sole=p,target=t["ref_landing"][ix,side],sole_rotation=actual,reference_rotation=desired,
                         rpy_deg=Rotation.from_matrix(actual).as_euler("xyz",degrees=True),
                         orientation_deg=(Rotation.from_matrix(desired).inv()*Rotation.from_matrix(actual)).magnitude()*180/np.pi,
                         normal_error_deg=np.degrees(np.arccos(actual[:,2,2].clip(-1,1))),
                         height_mm=(p[:,2]-z0-dst*rise)*1000,area=area,geometry_gap=t["geom_gap"][ix,side],
                         touch_xyz=t["contact_xyz"][ix,side],tread_force=t["tops"][ix,side],
                         edge_force=t["edges"][ix,side,1],linear_velocity=velocity[ix-1],angular_velocity=angular[ix-1],
                         a=controls["a"][positions].numpy(),pd=controls["pd_target"][positions].numpy(),
                         q=t["q"][ix],qd=t["qd"][ix],scheduled_contact=t["ref_contact"][ix,side],
                         reward=reward[positions].cpu().numpy())
            for key,(raw,weighted) in detail.items():
                metrics[key]=raw[positions]
                metrics[key+"_contribution"]=weighted[positions]
            self.tracks.update({f"{ns}:{key}":value for key,value in metrics.items()})


def baseline(args,cfg):
    _,pars,motion,original=source(args.device,cfg)
    cpu,ref=height_runtime(args,cfg,args.batch,motion,original)
    actor=HeightPolicy(ref.task,pars,ref.heightmap).to(args.device).eval()
    entries=protocol(ref)
    trials=[]; events=[]; traces={}
    with simulation(args,cfg,args.batch,pars,motion,original,cpu,ref) as (sim,expected,_):
        session=SimpleNamespace(sim=sim,ref=ref,task=ref.task,pars=pars,keep_tracks=lambda _:False)
        session.eval_action=lambda state,td,obs,goal:actor(obs,goal,ref.heightmap(*unflatten_state(flatten_state(state))[:2],td))
        for joint in CANDIDATES:
            actor.load_state_dict(historical(joint)["pi"])
            for start in range(0,len(entries),sim.N):
                segment=entries[start:start+sim.N]
                cap=ContactCapture(session,segment,expected,list(range(start,start+len(segment))))
                batch=_cycle_batch(session,joint,segment,apply_perturbation,read_only_pose,capture=cap)
                if any(r["termination"]=="reference" for r in batch):
                    raise RuntimeError("基线配对出现参考中断，须先核对试次契约")
                trials.extend(batch)
                events.extend(dict(e,iteration=joint) for e in cap.events)
                traces.update({f"J{joint}:{key}":value for key,value in cap.tracks.items()})
            fresh=[r for r in trials if r["iteration"]==joint and r["suite"]=="D2" and r["seed"] in BASE_SEEDS]
            print(f"M7.5 J{joint} 新种子 D2｜严格完整 {sum(r['strict_complete'] for r in fresh)}/{len(fresh)}",flush=True)
    merge_results(args.output/"baseline.csv",trials,("iteration","case","seed"))
    merge_results(args.output/"baseline_touchdowns.csv",events,("iteration","case","seed","event"))
    np.savez_compressed(args.output/"baseline_contact_frames.npz",**traces)


def actor_session(sim,ref,pars,actor,expected,keep_tracks=lambda _:False):
    session=SimpleNamespace(sim=sim,ref=ref,task=ref.task,pars=pars,expected_geometry=expected,keep_tracks=keep_tracks)
    session.eval_action=lambda state,td,obs,goal:actor(
        obs,goal,ref.heightmap(*unflatten_state(flatten_state(state))[:2],td))
    return session


def evaluation_worker(args,cfg):
    from .m74_evaluation import evaluate
    from .m76_training import runtime

    _,pars,motion,original=source(args.device,cfg)
    cpu,ref=runtime(args,cfg,args.batch,motion,original)
    actor=HeightPolicy(ref.task,pars,ref.heightmap).to(args.device,memory_format=torch.channels_last).eval()
    actor.load_state_dict(torch.load(args.actor,weights_only=True,map_location="cpu"))
    windows=[]
    with simulation(args,cfg,args.batch,pars,motion,original,cpu,ref) as (sim,expected,_):
        session=actor_session(sim,ref,pars,actor,expected)
        rows=evaluate(session,args.iteration,full=args.full,independent=True,
                      capture_type=lambda *a:ContactCapture(*a,diagnose=False),
                      after_batch=lambda capture:windows.extend(capture.windows))
    if windows:
        data=ContactCapture.dataset(windows)
        data.update(joint=args.iteration,terrain_version=ref.terrain_version)
        torch.save(data,args.result.parent/"wm_current.pt")
    args.result.write_text(json.dumps(rows,default=lambda value:value.item()))


def keep_final_track(entry, extra_names):
    if entry.name.startswith("D2"):
        return entry.seed==FINAL_SEEDS[0] or entry.name in HIGH_IMPACT
    return entry.seed==FINAL_SEEDS[0] and entry.name in extra_names


HIGH_IMPACT=("D2_step_up_02_1_R","D2_step_down_03_1_R")


def final(args,cfg):
    from supermimic.integration.m60_training import link_checkpoint, save_checkpoint
    from .m7_5 import BASE
    from .m73_assessment import wm_panel
    from .m73_runtime import TerrainNorm
    from .m75_networks import HeightWorldModel
    from .m76_training import rank, runtime

    dest=args.output
    ckdir=dest/"checkpoints"
    paths={"periodic_best":ckdir/"best_unified.pt","last":ckdir/"last.pt"}
    same_weight=paths["periodic_best"].samefile(paths["last"])
    checkpoints={"m75_j5500":historical(5500)} | {
        key:torch.load(path,weights_only=True,map_location="cpu",mmap=True) for key,path in paths.items()}
    for key in paths:
        chk=checkpoints[key]
        if chk["terrain_version"]!=4 or chk["progress"]["adaptation"]!=200:
            raise ValueError(f"候选权重的接触版本或适应轮次不符：{key}")
    if checkpoints["last"]["progress"]["joint"] < cfg["joint_iterations"] and not checkpoints["last"]["progress"].get("stop_training"):
        raise ValueError("训练尚未完成")

    _,pars,motion,original=source(args.device,cfg)
    cpu,ref=runtime(args,cfg,args.batch,motion,original)
    entries=protocol(ref,final=True)
    # 冻结高冲击工况仅用于视频复现，从独立排名和公共 WM 验证中排除。
    fresh_count=len(entries)
    entries.extend((i,e) for i,e in evaluation_entries(ref,True) if e.seed==74103 and e.name in HIGH_IMPACT)
    keep={"D0_0","D0_3","D0_6","D1_5","D1_10"}
    for suite in ("D3","D4","D5"):
        for direction in ("up","down"):
            representatives=[(i,e) for i,e in entries if e.seed==FINAL_SEEDS[0] and e.name.startswith(suite)
                             and f"_{direction}_" in e.name]
            if suite=="D3":
                for cm in (4,5):
                    a=next((e for i,e in representatives if ref.courses[i].cm==cm),None)
                    if a is not None:
                        keep.add(a.name)
            elif representatives:
                keep.add(representatives[0][1].name)
    actor=HeightPolicy(ref.task,pars,ref.heightmap).to(args.device,memory_format=torch.channels_last).eval()
    trials=[]; events=[]; windows=[]; tracks={}
    with simulation(args,cfg,args.batch,pars,motion,original,cpu,ref) as (sim,expected,_):
        session=actor_session(sim,ref,pars,actor,expected,lambda e:keep_final_track(e,keep))
        # 同时长的试次同批，固定指令种子和原配对编号，减少已结束环境的空转。
        fresh=sorted(enumerate(entries[:fresh_count]),key=lambda item:item[1][1].seconds,reverse=True)
        repeats=list(enumerate(entries[fresh_count:],start=fresh_count))
        batches=[group[k:k+sim.N] for group in (fresh,repeats) for k in range(0,len(group),sim.N)]
        for label,chk in checkpoints.items():
            joint=chk["progress"]["joint"]
            if label=="last" and same_weight:
                # 同一保存点共用闭环结果，保持两个候选身份和相同试次。
                trials.extend([dict(r,policy="last") for r in trials if r["policy"]=="periodic_best"])
                events.extend([dict(e,policy="last") for e in events if e["policy"]=="periodic_best"])
                tracks.update({key.replace("periodic_best:","last:",1):a for key,a in tracks.items()
                               if key.startswith("periodic_best:")})
                print(f"终点与周期最优均为 J{joint}，共用同一批闭环轨迹",flush=True)
                continue
            actor.load_state_dict(chk["pi"])
            done=0
            for batch in batches:
                lanes,segment=zip(*batch,strict=True)
                cap=ContactCapture(session,segment,expected,lanes)
                rows=_cycle_batch(session,joint,list(segment),apply_perturbation,read_only_pose,capture=cap)
                trials.extend(dict(r,policy=label,independent=int(r["seed"] in FINAL_SEEDS)) for r in rows)
                events.extend(dict(e,policy=label,iteration=joint,independent=int(e["seed"] in FINAL_SEEDS)) for e in cap.events)
                if lanes[0]<fresh_count:
                    windows.extend(cap.windows)
                tracks.update({f"{label}:{key}":value for key,value in cap.tracks.items()})
                done+=len(segment)
                print(f"独立评估 {label} J{joint}｜{done}/{len(entries)}",flush=True)
    # 参考失效试次保留供复核，配对排名共同排除对应试次。
    invalid={(r["case"],r["seed"]) for r in trials if r["independent"] and r["termination"]=="reference"}
    eligible={key:[r for r in trials if r["policy"]==key and r["independent"] and (r["case"],r["seed"]) not in invalid]
              for key in checkpoints}
    if any(not [r for r in by_policy if r["suite"]=="D2"] for by_policy in eligible.values()):
        raise RuntimeError("独立评估缺少有效低台阶试次")
    winner=max(paths,key=lambda tag:rank(eligible[tag]))
    for case,seed in {(e.name,e.seed) for _,e in entries if keep_final_track(e,keep)}:
        prefix=f"{case}:{seed}"
        for name in ("p","R","q","ref_root","ref_rot","ref_q","ref_foot","ref_contact","active"):
            left=tracks[f"m75_j5500:{prefix}:{name}"]; right=tracks[f"{winner}:{prefix}:{name}"]
            if name in ("p","R","q"):
                left,right=left[0],right[0]
            np.testing.assert_allclose(left,right,atol=2e-6,rtol=0.,err_msg=prefix+":"+name)
    merge_results(dest/"final.csv",trials,("policy","case","seed"))
    merge_results(dest/"final_touchdowns.csv",events,("policy","case","seed","event"))
    # 录屏只保留实际参与对比的两个候选，未入选候选留逐试次和接触评分。
    video_tracks={key:v for key,v in tracks.items() if key.split(":",1)[0] in ("m75_j5500",winner)}
    np.savez_compressed(dest/"final_rollouts.npz",**video_tracks)

    if not windows:
        raise RuntimeError("未采集公共真实 WM 窗口")
    common=ContactCapture.dataset(windows)
    common.update(seeds=list(FINAL_SEEDS),terrain_version=ref.terrain_version)
    save_checkpoint(dest/"wm_common.pt",common)
    fixture=torch.load(BASE/"wm_validation.pt",map_location="cpu",weights_only=True)
    fixture.pop("r",None)
    wm=HeightWorldModel(ref.terrain,ref.heightmap).to(args.device,memory_format=torch.channels_last)
    wm.in_norm=TerrainNorm(wm.in_norm)
    session=SimpleNamespace(learner=SimpleNamespace(wm=wm),ref=ref,sim=SimpleNamespace(device=args.device))
    wm_metrics=[]
    for label,state in checkpoints.items():
        if label=="last" and same_weight:
            wm_metrics.extend([dict(row,policy="last") for row in wm_metrics if row["policy"]=="periodic_best"])
            continue
        wm.load_state_dict(state["wm"])
        for name,data in (("historical",fixture),("common",common)):
            wm_metrics.extend(dict(row,dataset=name,policy=label) for row in
                              wm_panel(session,data,state["progress"]["joint"],extended=True))
    merge_results(dest/"wm_final.csv",wm_metrics,("policy","dataset","terrain","horizon"))
    link_checkpoint(paths[winner],ckdir/"best_unified_final.pt")
    selected=dict(policy=winner,joint=checkpoints[winner]["progress"]["joint"],seeds=FINAL_SEEDS,
                  periodic_best_is_last=same_weight,
                  candidates={key:{"joint":checkpoints[key]["progress"]["joint"],"rank":rank(rows)}
                              for key,rows in eligible.items()},
                  video_cases=[{"case":e.name,"seed":e.seed,"terrain_id":e.terrain,"command":e.command,
                                "surface":ref.surfaces[e.terrain].surface,"levels":ref.surfaces[e.terrain].levels}
                               for _,e in entries if keep_final_track(e,keep)],
                  excluded_pairs=sorted(invalid),decision=checkpoints["last"]["progress"].get("decision"))
    (dest/"selection.json").write_text(json.dumps(selected,ensure_ascii=False,indent=2)+"\n")
    print(f"独立评估完成｜推荐 {winner} J{selected['joint']}｜公共 WM {len(windows)} 窗",flush=True)
