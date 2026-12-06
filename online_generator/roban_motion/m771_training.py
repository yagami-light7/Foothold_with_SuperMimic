"""使用冻结课程、原优化目标和隔离周期评估运行 A/B/C。"""

import json
import os
from time import perf_counter

import torch

from supermimic.integration.m60_training import dependencies,link_checkpoint

from .m7_4 import verify_start
from .m73_training import append,git_revision,metrics,restore,rewind,snapshot
from .m73_assessment import wm_panel
from .m72_bridge import merge_results
from .m7_5 import BASE
from .m771_audit import write
from .m771_evaluation import evaluate_live,scores,summarize
from .m771_runtime import RESET_REASONS,create,load_catalogue
from .m7_3 import memory_mib
from .m771_audit import matches


@torch.no_grad()
def fixed_actor_input(c):
    sim,ref=c.sim,c.ref
    f=sim.ep_step
    state=sim.state()
    ticket=ref.provider.issue(f)
    terrain=ref.entry_terrain[ticket.clip]
    obs=c.task.goals.obs(c.task,state,sim.a_prev,sim.xi,f,ticket)
    goal=c.task.goals.goal(state,f,f,ticket)
    image=ref.heightmap(*state[:2],terrain)
    return obs[:8,None].expand(-1,c.pars.hist,-1),goal[:8],image[:8]


def load_coverage(c,p):
    monitor=c.rollout_observer
    data=p.pop("coverage",{})
    for name,value in data.items():
        if name in ("clip","age"):
            continue
        getattr(monitor,name).copy_(value)
    if "clip" in data:
        clip=data["clip"].to(c.sim.device)
        age=data["age"].to(c.sim.device)
        monitor.record_resets(clip,age,{"manual_reset":age>0})


def checkpoint(c,p,path):
    monitor=c.rollout_observer
    keep=("max_tick","phase_counts","foot_visits","foot_load","reset_counts","lifetimes","max_cap_relax","cap_relax_count")
    state={n:getattr(monitor,n).cpu() for n in keep}
    state.update(clip=c.ref.provider.clips.cpu(),age=c.sim.ep_step.cpu())
    snapshot(c,p | {"coverage":state,"probabilities":c.sample.pr.tolist()},path)


def train(args,cfg):
    if os.getenv("M771_SERVER_TRAINING")!="1" or args.batch!=512:
        raise RuntimeError("正式 A/B/C 从服务器 B512 入口启动")
    gate=args.output/"preflight/b512_evaluation_state_integrity.json"
    smoke=args.output/"preflight/b512_smoke.json"
    lifecycle=args.output/"rollout_integrity/lifecycle.json"
    if not all(x.is_file() for x in (gate,smoke,lifecycle)):
        raise RuntimeError("服务器须先完成 B512 连续性、真实更新和长 Reference 验收")
    audit,update,coverage=(json.loads(x.read_text()) for x in (gate,smoke,lifecycle))
    if (not audit["comparison"][0]["state_fields_equal"] or audit["comparison"][0]["evaluation_reset"]!=0
            or update["valid"]<=0 or not update["pre_reset_successor_preserved"]
            or coverage["durations"]!=[320,548,699,866,1699] or coverage["growths"]):
        raise RuntimeError("服务器工程验收未通过")
    out=args.output/cfg["name"]
    checkpoints=out/"checkpoints"
    checkpoints.mkdir(parents=True,exist_ok=True)
    last=checkpoints/"last.pt"
    if args.resume!=last.exists():
        raise RuntimeError("已有 last.pt 时应使用 --resume")
    commit=git_revision(BASE.parents[1])
    initial={c["ref"]["name"] for c in load_catalogue(args.historical)["accepted"] if matches(c,cfg["course_stages"][0])}
    initial={"D6_"+name for name in initial}
    p=dict(adaptation=0,joint=0,stage=0,wide=False,dynamic=False,rollback=0,best={},
           git_commit=os.getenv("M771_GIT_COMMIT",commit),experiment=cfg["experiment"])
    fixture=torch.load(BASE/"wm_validation.pt",map_location="cpu",weights_only=True)
    fixture.pop("r",None)
    with create(replace_namespace(args,output=out),cfg,args.batch) as (c,saved,original,geometry):
        monitor=c.rollout_observer
        verify_start(c,saved,original)
        actor=c.learner.pi
        probe=fixed_actor_input(c)
        actor.eval()
        with torch.no_grad():
            source_action=actor(*probe).clone()
        if args.resume:
            p=restore(c,last)
            if p["experiment"]!=cfg["experiment"]:
                raise ValueError("断点所属实验与请求不一致")
            load_coverage(c,p)
            rewind(out/"train.csv","iteration",p["adaptation"]+p["joint"])
            rewind(out/"evaluation.csv","iteration",p["joint"])
            rewind(out/"wm_validation.csv","iteration",p["adaptation"]+p["joint"])
        else:
            checkpoint(c,p,checkpoints/"initial.pt")
        if p["adaptation"]<cfg["adaptation_iterations"]:
            actor.requires_grad_(False).eval()
        else:
            actor.requires_grad_(True).train()
        c.sim.perturb_probability=.5
        count_before=c.valid_total
        for k in range(cfg["warmup_steps"]):
            c.step(actor=False,audit=k in (0,127))
        if c.reference_failures or c.physics_failures:
            raise RuntimeError("训练预填期间出现无效 Reference 或物理过渡")
        data=cfg | dict(actual_batch=c.sim.N,git_commit=p["git_commit"],software=dependencies(),
                        geometry_error_m=geometry,prefill_transitions=c.valid_total-count_before)
        write(out/"effective_config.json",data)
        c.recover_single_nonfinite=True
        prev_balance=c.counts[1].clone()
        unit=cfg["utd_reference_envs"]/cfg["utd"]/args.batch
        eval_args=replace_namespace(args,output=out)
        fault_streak=0

        def evaluate_and_save(panel_kind,adapt):
            nonlocal prev_balance
            j=p["joint"]
            step=p["adaptation"]+j
            if adapt:
                actor.eval()
                same=all(torch.equal(saved["pi"][k].to(v),v) for k,v in actor.state_dict().items())
                with torch.no_grad():
                    gap=float((actor(*probe)-source_action).abs().max())
                if not same or gap!=0.:
                    raise RuntimeError("适应期 Actor 参数、统计或动作发生变化")
                write(out/"adaptation_integrity.json",dict(parameters_and_buffers_equal=same,
                    deterministic_max_abs_action=gap,adaptation=p["adaptation"],actor_eval_mode=not actor.training))
                p["stage"]=1
                c.sample.set_stage(1)
            rows,verified=evaluate_live(eval_args,c,cfg,j,panel_kind)
            for row in rows:
                row.update(git_commit=p["git_commit"],train_iteration=step,source_joint=j)
            merge_results(out/"evaluation.csv",rows,("iteration","case","seed"))
            wm=wm_panel(c,fixture,step,extended=True)
            merge_results(out/"wm_validation.csv",wm,("iteration","terrain","horizon"))
            if not all(r["root_position_rmse"]<.20 and r["foot_position_rmse"]<.20 and r["root_rotation_rmse"]<.5
                       for r in wm if r["horizon"]==16):
                raise FloatingPointError("固定 16 步 WM 面板未达到历史工程门槛")
            selected=[]
            if panel_kind in ("medium","full"):
                for name,value in scores(summarize(rows,initial)).items():
                    if value>tuple(p["best"].get(name,(-1.,))):
                        p["best"][name]=value
                        selected.append(name)
            if j and j%250==0:
                counts=c.counts[1]-prev_balance
                if "balance_counts" in p:
                    counts=counts.new_tensor(p.pop("balance_counts"))
                c.sample.rebalance(counts)
                prev_balance=c.counts[1].clone()
            p.pop("pending_panel",None)
            checkpoint(c,p,last)
            for name in selected:
                link_checkpoint(last,checkpoints/f"best_{name}.pt")
            print(f"M7.7.1 {cfg['experiment']} J{j}｜{panel_kind}｜训练现场 {verified} 项一致",flush=True)
            if adapt:
                link_checkpoint(last,checkpoints/"adapt400.pt")
                actor.requires_grad_(True).train()

        if "pending_panel" in p:
            evaluate_and_save(*p["pending_panel"])
        while p["joint"]<cfg["joint_iterations"]:
            k=p["adaptation"]+p["joint"]
            adapt=p["adaptation"]<cfg["adaptation_iterations"]
            t=perf_counter()
            before=c.steps,c.counts.clone(),c.learner.sample_counts.clone(),c.metric_sums.clone()
            contact=c.contact_totals()
            c.learner.learning_rate(p["joint"])
            for _ in range(round((k+1)*unit)-round(k*unit)):
                c.step(actor=not adapt,audit=k%250==0)
            result=c.learner.update(c.replay,c.snapshots,c.timing,actor=not adapt)
            p["adaptation" if adapt else "joint"]+=1
            joint=p["joint"]
            row=metrics(c,p,result,before,perf_counter()-t)
            row.update(c.contact_metrics(contact,row["transitions"]),**monitor.row(),
                       gpu_vram_mib=memory_mib() if (k+1)%25==0 else "",git_commit=p["git_commit"])
            append(out/"train.csv",row)
            fault_streak=fault_streak+1 if row["invalid_replay"] else 0
            if fault_streak>=3 or row["invalid_replay"]>max(4,row["transitions"]*.02):
                raise FloatingPointError("无效过渡成批或连续出现，保留上个健康断点")
            panel_kind=("short" if adapt and p["adaptation"]==cfg["adaptation_iterations"] else
                        "short" if not adapt and joint in (100,250) else
                        "medium" if not adapt and joint in (500,1000) else
                        "full" if not adapt and joint==1500 else None)
            pin=(not adapt and joint in cfg["pinned_joint"])
            if panel_kind:
                p["pending_panel"]=(panel_kind,adapt)
                if joint and joint%250==0:
                    p["balance_counts"]=(c.counts[1]-prev_balance).tolist()
                checkpoint(c,p,last)
                evaluate_and_save(panel_kind,adapt)
            elif pin or k==0 or (k+1)%100==0:
                checkpoint(c,p,last)
                if not adapt and joint%250==0:
                    c.sample.rebalance(c.counts[1]-prev_balance)
                    prev_balance=c.counts[1].clone()
                    checkpoint(c,p,last)
            if pin:
                link_checkpoint(last,checkpoints/f"j{joint:04d}.pt")
            if pin or panel_kind:
                monitor.dump(out)
            if k==0 or (k+1)%25==0:
                print(f"总轮次 {k+1}｜J{joint}｜有效过渡 {row['transitions']}｜"
                      f"最大 Tick {row['max_reference_tick']}｜评估 Reset {row['evaluation_reset']}",flush=True)
        checkpoint(c,p,last)
        monitor.dump(out)


def replace_namespace(args,**changes):
    from argparse import Namespace

    return Namespace(**(vars(args)|changes))
