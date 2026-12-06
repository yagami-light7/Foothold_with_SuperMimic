"""有限接触诊断、独立选模和覆盖可视化。"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from supermimic.integration.m60_training import link_checkpoint

from .m771_audit import matches,read,table,write
from .m771_evaluation import course_gate,history_gate,panel,scores,summarize
from .m771_runtime import load_catalogue
from .m77_eval import SubstepCapture,run
from .m77_runtime import components,runtime
from .m77_terrain import tread_intervals


def edge_gradient(args,cfg):
    _,motion,original=components(args.device,cfg)
    _,ref=runtime(args,cfg,1,motion,original,catalogue=load_catalogue(args.historical))
    terrain=ref.terrain
    from math import cos,radians,sin
    from supermimic.roban_task import long_tail_position
    from supermimic.roban import FOOT_BODY_NAMES

    ids=[i for i,x in enumerate(ref.surfaces) if x.surface[6]>0 and x.levels==(0,2)]
    regular=next(i for i in ids if not ref.surfaces[i].profile)
    variable=next(i for i,x in enumerate(ref.surfaces) if x.profile and x.surface[6]>0)
    task=ref.task
    has_foot_collision=any(task.kin.tracked_names[i] in FOOT_BODY_NAMES for i in task.collision_ids)
    radius=task.collision_radii.detach().median()[None]
    rows=[]
    for tid in (regular,variable):
        case=ref.surfaces[tid]
        indices=ref.entry_terrain.new_tensor([tid])
        cells=tread_intervals(case.surface,case.levels,case.profile)
        edge=cells[0][1]
        low,high=cells[0][2],cells[1][2]
        for offset in (-.05,-.025,-.005,.005,.025,.05):
            for label,angle in (("heel_low",-12.),("level",0.),("toe_low",12.)):
                t=radians(angle)
                x=torch.tensor(edge+offset,device=args.device,requires_grad=True)
                zero=x.new_zeros(())
                point=torch.stack((x,zero,zero+(low+high)/2))[None,None]
                sole=torch.cat((point,point+point.new_tensor([0.,-.20,0.])),1)
                rotation=x.new_tensor(((cos(t),0.,sin(t)),(0.,1.,0.),(-sin(t),0.,cos(t)))).expand(1,2,3,3)
                goal=sole.detach().clone()
                goal[...,0]=edge+.14
                goal[...,2]=high+.003
                ones=sole.new_ones((1,1,2))
                record=dict(landing_goal=goal[:,None],foot_p=goal[:,None],foot_R=rotation[:,None],
                            contact=ones.bool(),contact_valid=ones.bool(),phase=ones,
                            landing_mix=ones,landing_window=ones)
                with terrain.bind(indices):
                    ground=terrain.sample(point[...,:2]).height
                    old=(ground+radius-point[...,2]).relu()
                    collision=-(old/.05).square().mean()+terrain.collision_delta(point,radius).sum()
                    clearance=terrain.clearance(sole,rotation)
                    target=terrain.clearance(goal,rotation)
                    swing=long_tail_position((clearance-target).square(),task.cfg.swing_clearance_std).mean()
                    contact=terrain.contact_reward(sole,rotation,record)[1]["contact_height"]
                def gx(value):
                    if not value.requires_grad:
                        return 0.
                    v=torch.autograd.grad(value.sum(),x,retain_graph=True,allow_unused=True)[0]
                    return 0. if v is None else float(v)

                rows.append(dict(case=case.name,sole_pose=label,x_from_edge_m=offset,
                    height_m=float(ground.detach()),height_dx=gx(ground),clearance_m=float(clearance.detach().min()),
                    clearance_dx=gx(clearance.mean()),swing_clearance_score_dx=gx(swing),
                    contact_height_weighted_dx=gx(contact),nonfoot_collision_dx=gx(collision),
                    foot_spheres_in_collision=has_foot_collision))
    table(args.output/"diagnostics/reward_edge_gradient.csv",rows)
    return rows


def contact_history(args):
    rows=[]; edge=[]
    for label in ("source_policy","best_unified","last"):
        hist=args.historical/"preflight"
        events=read(hist/f"{label}_touchdowns.csv")
        for e in events:
            rows.append(dict(policy=label,case=e["case"],seed=e["seed"],foot=e["foot"],planned_s=e["touch_s"],
                actual_tread_load_s=e["actual_s"],delay_s=e["delay_s"],unload_s=e["unload_s"],
                continuous_load_s=e["load_s"],peak_clearance_m=e["lift_m"],sole_angle_deg=e["orientation_error_deg"],
                support_fraction=e["support_fraction"],reasons=e["reasons"],strict=e["strict_matched"]))
        for r in read(hist/f"{label}.csv"):
            if r["suite"] in ("D2","D3","D6"):
                duration=int(r["steps"])*.02
                impulse=float(r["edge_impulse_ns"])
                edge.append(dict(policy=label,case=r["case"],seed=r["seed"],duration_s=duration,
                    last_peak_n=r["last_edge_peak_n"],all_substep_peak_n=r["full_edge_peak_n"],impulse_ns=impulse,
                    impulse_per_s=impulse/max(.02,duration),nonfoot_substeps=r["nonfoot_substeps"],
                    loaded_scuff=r["swing_scrape"],termination=r["termination"]))
    table(args.output/"diagnostics/unloading_diagnostics.csv",rows)
    table(args.output/"diagnostics/riser_contact_diagnostics.csv",edge)


def checkpoint_actors(args):
    home=Path(os.getenv("M77_M76_OUTPUT",Path(__file__).resolve().parents[1]/"outputs/m7_6"))
    return {"m76_j3000":home/"checkpoints/best_unified_final.pt",
            "m77_j3500":args.historical/"checkpoints/best_unified_final.pt"} | {
            name:args.historical/"checkpoints"/filename for name,filename in
            (("m77_j5500","joint_05500.pt"),) if (args.historical/"checkpoints"/filename).is_file()}


def summary_for(rows,cfg,args):
    first={"D6_"+x["ref"]["name"] for x in load_catalogue(args.historical)["accepted"] if matches(x,cfg["course_stages"][0])}
    return summarize(rows,first)


def candidates(args):
    train={}
    for group in ("a_rollout_fixed","b_history_balanced","c_history_balanced_low_lr"):
        root=args.output/group/"checkpoints"
        if not (root/"j1500.pt").is_file():
            continue
        seen=set()
        for label in ("best_unified","best_historical","best_stair","j1500"):
            path=root/f"{label}.pt"
            if not path.is_file():
                continue
            progress=torch.load(path,weights_only=True,map_location="cpu",mmap=True)["progress"]
            if progress["joint"] in seen:
                continue
            seen.add(progress["joint"])
            train[f"{group[0]}_j{progress['joint']}"]=path
    return train


def final(args,cfg):
    from .m771_media import policy_videos

    trained=candidates(args)
    if not trained:
        raise RuntimeError("终评需要实际完成的 A/B/C 检查点")
    outs=args.output/"final_evaluation"
    outs.mkdir(parents=True,exist_ok=True)
    sources=checkpoint_actors(args)
    catalogue=load_catalogue(args.historical)
    selection={}
    holdout={}
    with TemporaryDirectory() as temp:
        actor=Path(temp)/"actor.pt"

        def test(name,weights,level):
            saved=torch.load(weights,weights_only=True,map_location="cpu",mmap=True)
            torch.save(saved["pi"],actor)
            j=saved["progress"]["joint"]
            test_args=type(args)(**(vars(args)|{"output":outs}))
            return run(test_args,cfg,actor_path=actor,output_prefix=f"{level}_{name}",iteration=j,
                       entries_for=lambda ref:panel(ref,cfg,level),catalogue=catalogue,
                       save_tracks=level=="holdout",capture_type=DiagnosticTrack)

        for name,weights in (sources|trained).items():
            rows=test(name,weights,"select")
            selection[name]=summary_for(rows,cfg,args)
        passed=[k for k in trained if history_gate(selection[k]) and course_gate(selection[k]) and
                all(selection[k][t]["jerk"]<selection["m77_j3500"][t]["jerk"]
                    and selection[k][t]["scuff_per_s"]<selection["m77_j3500"][t]["scuff_per_s"] for t in ("H1","H2"))]
        stair=max(trained,key=lambda k:scores(selection[k])["stair"])
        unified=max(passed,key=lambda k:scores(selection[k])["unified"]) if passed else None
        best_by_group={g:max((k for k in trained if k.startswith(g+"_")),
                            key=lambda k:scores(selection[k])["unified"])
                       for g in sorted({k[0] for k in trained})}
        visual=dict.fromkeys(("m76_j3000","m77_j3500",*best_by_group.values(),stair,*([] if unified is None else [unified])))
        for name in visual:
            rows=test(name,(sources|trained)[name],"holdout")
            holdout[name]=summary_for(rows,cfg,args)
    if unified is not None:
        confirmed=history_gate(holdout[unified]) and course_gate(holdout[unified]) and all(
            holdout[unified][k]["jerk"]<holdout["m77_j3500"][k]["jerk"]
            and holdout[unified][k]["scuff_per_s"]<holdout["m77_j3500"][k]["scuff_per_s"] for k in ("H1","H2"))
        if not confirmed:
            unified=None
    write(args.output/"selection.json",dict(selected_unified=unified,best_stair=stair,historical_baseline="m76_j3000",
           selection=selection,holdout=holdout,checkpoints={k:str(v) for k,v in (sources|trained).items()}))
    link_checkpoint(trained[stair],outs/"best_stair.pt")
    if unified is not None:
        link_checkpoint(trained[unified],outs/"best_unified_final.pt")
    policy_videos(args,list(visual))


class DiagnosticTrack(SubstepCapture):
    def contact(self,batch,sensors,sole,R,ticket,f):
        super().contact(batch,sensors,sole,R,ticket,f)
        batch["footstep_phase"]=ticket.sample(f[:,None],("phase",))["phase"][:,0]

    def trial(self,i,t,row):
        super().trial(i,t,row)
        prefix=f"{row['case']}:{row['seed']}:"
        if prefix+"info" in self.tracks:
            self.tracks.update({prefix+k:t[k] for k in ("gap","force","contact_xyz","qd","ref_foot","footstep_phase")})


def dispatch(args,cfg):
    if args.mode=="final":
        final(args,cfg)
    elif args.mode=="render":
        from .m771_media import coverage_figures,lifecycle_video

        coverage_figures(args)
        lifecycle_video(args)
    else:
        contact_history(args)
        rows=edge_gradient(args,cfg)
        print(f"阶沿局部诊断共 {len(rows)} 点",flush=True)
        if args.wm_contact:
            from .m771_wm import diagnose

            print(f"真实连续楼梯 WM 窗口共 {diagnose(args,cfg)} 条",flush=True)
