"""服务器训练门槛、持久断点和自动终评。"""

from functools import partial
import json
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from supermimic.integration.m60_training import dependencies, link_checkpoint

from .m7_4 import periodic_evaluation,verify_start
from .m7_5 import BASE
from .m73_training import read_table,train
from .m76_training import average,rate
from .m77_eval import regression,run
from .m77_runtime import create,initialization


def preflight(args,cfg):
    """只读取工程验收与初始化状态；服务器是否可训练由实际结果决定。"""
    state=initialization(cfg)
    root=args.output/"preflight"
    domain=json.loads((root/"feasible_domain.json").read_text())
    courses=domain["accepted"]
    if {r["sign"] for r in courses}!={-1,1}:
        raise ValueError("联合域缺少已验收的上下楼方向")
    from .m77_domain import deserialize
    from .m77_runtime import qualifies
    signs={row["sign"] for row in courses if qualifies(deserialize(row),cfg["course_stages"][0])}
    if signs!={-1,1}:
        raise ValueError("初始课程缺少已验收的上下楼方向")
    stress=read_table(root/"stress.csv")
    passed={int(r["batch"]) for r in stress if r["status"]=="ok"}
    if not {1,32,128,256}.issubset(passed) or not any(
            int(r["batch"])==256 and int(r["steps"])>512 and int(r["pool_reclaimed"])>0 for r in stress):
        raise ValueError("Generator 并行或长程环回复位验收不完整")
    smoke=read_table(root/"smoke.csv")
    if not {32,128,256}.issubset(int(r["batch"]) for r in smoke if r["status"]=="ok"):
        raise ValueError("真实 RL 短测未通过全部要求档位")
    regression=read_table(root/"zero_shot.csv")
    if not regression or any(r["termination"] in ("reference","physics_guard") for r in regression):
        raise ValueError("Newton 预检出现参考协议或物理守卫失败")
    print(f"M7.7 初始化 J{state['progress']['joint']}｜连续楼梯可行条目 {len(courses)}",flush=True)
    return {"batch":args.batch}


def rank(rows):
    new=[r for r in rows if r["suite"]=="D6"]
    legacy=[r for r in rows if r["suite"] in ("D0","D1","D2")]
    groups=[[r for r in new if r["terrain"]==kind and r["first"]==foot]
            for kind in ("stairs_up","stairs_down") for foot in ("L","R")]
    groups=[r for r in groups if r]
    return (min((average(g,"survived") for g in groups),default=0.),
            min((average(g,"strict_complete") for g in groups),default=0.),
            average(new,"strict_complete"),rate(new,"strict_matched"),average(new,"both_transferred"),
            -sum(float(r.get("full_edge_peak_n") or 0)>=100. for r in new),
            average(legacy,"survived"),rate(legacy,"matched"),-average(new,"foot_rmse_m"))


def select(rows,p):
    scores=rank(rows)
    if scores>tuple(p["best"].get("unified",(-1.,))):
        p["best"]["unified"]=scores
        return ["unified"]
    return []


def cycle(args,c,joint,*,full):
    # 完整接触采集使用独立评估进程，结束后释放缓存并恢复训练批次。
    launcher=environ.get("M77_SERVER_SCRIPT")
    prefix=("bash",launcher,"on-gpu","eval") if launcher else ()
    return periodic_evaluation(args,c,joint,full=full,module="roban_motion.m7_7",
                               entries=regression(c.ref,full=full),worker_prefix=prefix)


def advance(courses,rows,p,cfg):
    stage=p["stage"]
    if stage>=len(cfg["course_stages"]) or p["joint"]%cfg["long_evaluation_every"]:
        return
    from .m77_runtime import qualifies

    current=cfg["course_stages"][max(0,stage-1)]
    future=cfg["course_stages"][stage]
    options={c["ref"]["name"]:c for c in courses}
    from .m77_domain import deserialize

    now=[r for r in rows if r["suite"]=="D6" and
         qualifies(deserialize(options[r["case"][3:]]),current)]
    choices=[deserialize(row) for row in courses]
    if {c.sign for c in choices if qualifies(c,future)}!={-1,1}:
        return
    legacy=[r for r in rows if r["suite"] in ("D0","D1")]
    if average(legacy,"survived")<.95:
        return
    gates=cfg["release"]
    for kind in ("stairs_up","stairs_down"):
        part=[r for r in now if r["terrain"]==kind]
        if (not part or average(part,"survived")<gates["survival"] or average(part,"strict_complete")<gates["completion"]
            or rate(part,"strict_matched")<gates["strict_landing"] or
            average(part,"foot_rmse_m")>gates["foot_rmse_m"] or average(part,"root_tilt_deg")>gates["tilt_deg"] or
            any(float(r["full_edge_peak_n"])>=gates["max_edge_n"] for r in part)):
            return
    p["stage"]+=1
    print(f"J{p['joint']} 独立门槛通过，打开课程 {p['stage']-1}",flush=True)


def effective(args,c,cfg,choice):
    # 记录实际预算与模型接口，资产版本另外由部署清单核对。
    keys=("seed","num_envs","wm_lr","critic_lr","actor_lr","buffer_steps","warmup_steps","wm_batch",
          "wm_window","pi_batch","horizon","utd","utd_reference_envs","actor_bootstrap_beta",
          "adaptation_iterations","joint_iterations","course_stages","terrain_probabilities","release")
    data={k:cfg[k] for k in keys}
    data.update(actual_batch=c.sim.N,training_budget_transitions=int(cfg["utd_reference_envs"]/cfg["utd"]*
                (cfg["adaptation_iterations"]+cfg["joint_iterations"])),optimizer_updates=cfg["adaptation_iterations"]+
                cfg["joint_iterations"],initial_joint=3000,terrain_version=5,software=dependencies())
    (args.output/"effective_config.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def final(args,cfg):
    from .m77_media import finish_videos

    root=args.output/"checkpoints"
    paths={k:root/f"{k}.pt" for k in ("best_unified","last")}
    candidates={}
    with TemporaryDirectory() as directory:
        for role,path in paths.items():
            checkpoint=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
            joint=checkpoint["progress"]["joint"]
            actor=Path(directory)/"actor.pt"
            torch.save(checkpoint["pi"],actor)
            rows=run(args,cfg,actor_path=actor,output_prefix=role,iteration=joint,save_tracks=True,independent=True)
            candidates[role]=dict(iteration=joint,rank=rank(rows))
    run(args,cfg,output_prefix="source_policy",independent=True)
    winner=max(candidates,key=lambda name:candidates[name]["rank"])
    link_checkpoint(paths[winner],root/"best_unified_final.pt")
    finish_videos(args,winner)
    report=args.output/"final_report.md"
    report.write_text("# M7.7 服务器终评\n\n独立种子为 77201 和 77203。\n\n"
                      f"最终统一权重来自 {winner} J{candidates[winner]['iteration']}。\n\n"
                      "逐试次和全子步接触指标位于 preflight，三条 Newton 视频位于 videos。\n")


def dispatch(args,cfg):
    if args.mode=="preflight":
        preflight(args,cfg)
    elif args.mode=="finish":
        final(args,cfg)
    elif args.mode=="train":
        if environ.get("M77_SERVER_TRAINING")!="1":
            raise RuntimeError("正式长训入口仅用于服务器。请先完成部署预检和单卡 Benchmark。")
        benchmark=read_table(args.output/"preflight/benchmark.csv")
        if not any(int(r["batch"])==args.batch and int(r["steps"])==32 and
                   r["status"]=="ok" and r["affinity"]==environ.get("M77_BENCH_TAG","default") for r in benchmark):
            raise RuntimeError("所选批量还没有通过对应 CPU 配置的 32 轮单卡 Benchmark")
        args.adaptation_iterations=cfg["adaptation_iterations"]
        data=json.loads((args.output/"preflight/feasible_domain.json").read_text())
        hooks=(create,verify_start,lambda _:preflight(args,cfg),effective,partial(cycle,args),
               partial(advance,data["accepted"]),select)
        train(args,cfg,hooks=hooks,milestone="M7.7",fixture_path=BASE/"wm_validation.pt")
    else:
        raise ValueError(args.mode)
