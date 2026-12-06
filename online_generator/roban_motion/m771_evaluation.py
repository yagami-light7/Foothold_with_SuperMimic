"""M7.7.1 配对面板与独立评估状态检查。"""

from dataclasses import replace
import os
from pathlib import Path

from .m7_4 import periodic_evaluation
from .m771_audit import write
from .m771_runtime import capture_training,load_catalogue,verify_identical
from .m77_eval import regression,run
from .m77_runtime import qualifies

HISTORICAL=("D0","D1","D2","D3")


def panel(ref,cfg,level):
    original=regression(ref,full=False)
    if level=="mini":
        names=("D2_step_down_03_1_R",)
        return [(i,e) for i,e in original if e.name in names and not e.perturb]
    legacy=[(i,e) for i,e in original if e.name[:2] in HISTORICAL]
    initial=[(i,e) for i,e in enumerate(ref.entries) if e.name.startswith("D6_")
             and qualifies(ref.courses[i],cfg["course_stages"][0])]
    if level=="short":
        representative=("D6_grid_up_02_35_1_2_L","D6_grid_down_02_25_0.8_2_L")
        return legacy+[(i,e) for i,e in initial if e.name in representative]
    if level=="medium":
        return legacy+initial
    if level=="select":
        return [(i,replace(e,seed=77313 if e.perturb else 77311)) for i,e in legacy+initial]
    covered={e.name for _,e in initial}
    generalization=[(i,e) for i,e in (regression(ref,full=True) if level=="full" else original)
                    if e.name.startswith("D6_") and e.name not in covered]
    if level=="holdout":
        # 除原短面板的困难长段外，保留两个中等未训练规则组合。
        for sign in (1,-1):
            options=[(i,e) for i,e in enumerate(ref.entries) if e.name.startswith("D6_") and e.name not in covered
                     and ref.courses[i].sign==sign and not ref.courses[i].ref.profile
                     and 3<=ref.courses[i].levels<=4 and ref.courses[i].cm<7]
            if options:
                name=options[0][1].name
                generalization.extend((i,e) for i,e in options if e.name==name)
    selected=legacy+initial+generalization
    if level=="holdout":
        selected=[(i,replace(e,seed=77303 if e.perturb else 77301)) for i,e in selected]
    return selected


def suite(row,initial):
    code=row["suite"]
    if code in ("D0","D1"):
        return "H0"
    if code in ("D2","D3"):
        return "H1" if code=="D2" else "H2"
    if row["case"] in initial:
        return "S1" if row["terrain"]=="stairs_up" else "S2"
    return "G2" if row["levels"]>=6 or row["cm"]>=7 or "variable" in row["case"] else "G1"


def summarize(rows,initial):
    groups={}
    for row in rows:
        groups.setdefault(suite(row,initial),[]).append(row)
    output={}
    for k,group in groups.items():
        planned=sum(r["planned"] for r in group)
        field="matched" if k=="H0" else "strict_matched"
        n=len(group)
        elapsed=sum(r["steps"]*.02 for r in group)
        output[k]=dict(trials=n,survival=sum(r["survived"] for r in group)/n,
             completion=sum(r["complete" if k=="H0" else "strict_complete"] for r in group)/n,
             match=sum(r[field] for r in group)/max(planned,1),
             transfer=sum(r.get("both_transferred",0) for r in group)/n,
             unload=sum(r.get("strict_fail_unload",0) for r in group)/max(planned,1),
             edge=sum(r.get("full_edge_peak_n",0)>=100 for r in group)/n,
             edge_peak=max(r.get("full_edge_peak_n",0) for r in group),
             scuff_per_s=sum(r.get("swing_scrape",0) for r in group)/max(elapsed,.02),
             edge_impulse_per_s=sum(r.get("edge_impulse_ns",0) for r in group)/max(elapsed,.02),
             foot=sum(r["foot_rmse_m"] for r in group)/n,tilt=sum(r["root_tilt_deg"] for r in group)/n,
             jerk=sum(r["joint_jerk"] for r in group)/n)
    return output


def history_gate(summary):
    required=("H0","H1","H2")
    return all(k in summary for k in required) and (
        summary["H0"]["survival"]==1 and summary["H0"]["completion"]>=.95
        and all(summary[k]["match"]>=.95 and summary[k]["completion"]>=.90
                and summary[k]["foot"]<=.025 and summary[k]["tilt"]<=3 for k in ("H1","H2")))


def course_gate(summary):
    return all(k in summary and summary[k]["survival"]>=.95 and summary[k]["completion"]>=.90
               and summary[k]["match"]>=.95 and summary[k]["foot"]<=.025 and summary[k]["tilt"]<=3
               and summary[k]["edge_peak"]<100 for k in ("S1","S2"))


def scores(summary):
    stairs=[summary[k] for k in ("S1","S2") if k in summary]
    legacy=[summary[k] for k in ("H0","H1","H2") if k in summary]
    hist=(int(history_gate(summary)),min((x["completion"] for x in legacy),default=0.),
          min((x["match"] for x in legacy),default=0.))
    if len(stairs)!=2:
        return {"historical":hist}
    stair=(min(x["completion"] for x in stairs),sum(x["match"] for x in stairs),sum(x["transfer"] for x in stairs),
           -sum(x["unload"]+x["edge"] for x in stairs),-sum(x["foot"] for x in stairs),
           sum(x["survival"] for x in stairs),-sum(x["jerk"] for x in stairs))
    return dict(historical=hist,stair=stair,unified=(hist[0],*stair))


def evaluate_live(args,c,cfg,joint,level):
    before=capture_training(c)
    expected=panel(c.ref,cfg,level)
    launcher=os.getenv("M77_SERVER_SCRIPT")
    wrapper=os.getenv("M771_EVAL_WRAPPER")
    prefix=(("bash",wrapper,"eval-worker",cfg["experiment"]) if wrapper else
            ("bash",launcher,"on-gpu","eval") if launcher else ())
    sizes=(8,) if level=="mini" else (32,16,8)
    rows=periodic_evaluation(args,c,joint,full=False,module="roban_motion.m7_7_1",entries=expected,
        worker_prefix=prefix,worker_options=("--panel",level,"--experiment",cfg["experiment"],
        "--historical",str(args.historical)),batch_sizes=sizes,preserve_rollout=True)
    verified=verify_identical(before,capture_training(c))
    if any(r["termination"] in ("reference","physics_guard") for r in rows):
        raise RuntimeError("独立评估出现协议或物理守卫失败")
    return rows,verified


def eval_worker(args,cfg):
    rows=run(args,cfg,actor_path=args.actor,iteration=args.iteration,
        entries_for=lambda ref:panel(ref,cfg,args.panel),catalogue=load_catalogue(args.historical))
    write(args.result,rows)
