"""M8.0 运动生成消融入口，不含训练命令。"""

from argparse import ArgumentParser
import csv
import gc
import json
from pathlib import Path
import os

import numpy as np
import torch

from .m3_11 import PROJECT, check_cuda
from .m3141_validation import write_csv
from .m80_ik import MODES
from .m80_single import compare, numerical, tuning
from .m80_trials import VIDEO, panel, robot_solver, run_reference, write_summary


def load(path):
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def choose_result(args, cfg):
    data = load(args.output/"feasible_domain_comparison.csv")
    base = {row["case"] for row in data if row["solver"] == MODES[0] and row["passed"] == "1"}
    bench = load(args.output/"online_benchmark.csv")
    result = {}
    for mode in MODES:
        subset = [r for r in data if r["solver"] == mode]
        wins = {r["case"] for r in subset if r["passed"] == "1"}
        result[mode] = dict(passed=len(wins), trials=len(subset), baseline_pass_preserved=len(wins & base),
                            recovered_smooth=sum(r["passed"]=="1" and r["historical"]=="SMOOTHNESS" for r in subset),
                            missing_baseline=len(base-wins))
    floor = cfg["selection"]["min_preserved_fraction"]
    candidates = [m for m in MODES[1:] if base and result[m]["baseline_pass_preserved"]/len(base) >= floor]
    ranked = sorted(MODES[1:], key=lambda m: (result[m]["baseline_pass_preserved"],result[m]["passed"]), reverse=True)
    endurance, newton=load(args.output/"endurance.csv"),load(args.output/"newton_smoke.csv")
    clean = ("failures","window_missing","invalid","prefix_errors","snapshot_errors","version_errors",
             "submission_errors","phase_errors")
    def endorsed(m):
        stable = any(r["solver"]==m and int(r["steps"])>=10000 and not any(int(r.get(k) or 0) for k in clean)
                     and r.get("consumed")==r.get("expected") for r in endurance)
        connected = [r for r in newton if r["solver"]==m]
        return stable and bool(connected) and all(
            r["status"]=="EXECUTED" and r.get("termination","") not in ("reference","physics_guard") for r in connected)
    winner=next((m for m in ranked if m in candidates and endorsed(m)),MODES[0])
    if winner==MODES[0]:
        reason=("纯 Jacobian 候选均未达到历史通过集保留率门槛" if not candidates
                else "候选尚未同时通过耐久和 Newton 接入")
    else:
        reason="通过历史覆盖、耐久及 Newton 接入门槛"
    obj = dict(default=winner, best_pure_candidate=ranked[0] if data else None,
               eligible_for_endurance=candidates, coverage_floor=floor, wdls_foot_weight=cfg["floating"]["foot_weight"],
               speed_target_ratio=cfg["selection"]["speed_target_ratio"], reason=reason,
               result=result, online_rows=len(bench), endurance_rows=len(endurance), newton_rows=len(newton))
    (args.output/"selection.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")
    return obj


def reference(args, cpu, trials, cfg):
    csv_path=args.output/"feasible_domain_comparison.csv"
    archive=args.output/"reference_video_tracks.npz"
    tab,tracks=load(csv_path),{}
    if archive.is_file():
        with np.load(archive) as previous:
            tracks={k:previous[k] for k in previous.files}
    for mode in (args.solver or MODES):
        tab=[r for r in tab if r["solver"]!=mode]
        tracks={k:v for k,v in tracks.items() if not k.startswith(mode+"/")}
        for k in range(0, len(trials), args.batch):
            chunk = trials[k:k+args.batch]
            rows, data, _ = run_reference(cpu, chunk, args.device, mode, cfg, wanted=VIDEO)
            tab.extend(rows)
            tracks.update({f"{mode}/{name}/{key}": v for name,d in data.items() for key,v in d.items()})
            write_summary(args.output, tab)
            print(f"{mode}：{min(k+len(chunk), len(trials))}/{len(trials)}，本批通过 {sum(r['passed'] for r in rows)}/{len(rows)}", flush=True)
            gc.collect()
        tmp=archive.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **tracks)
        tmp.replace(archive)
    choose_result(args, cfg)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("single","reference","benchmark","endurance","newton","render","figures"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, default=PROJECT/"outputs/m8_0")
    p.add_argument("--asset-root", type=Path, default=os.getenv("M80_ROBAN_ASSETS"))
    p.add_argument("--m64", type=Path, default=PROJECT.parent.parent/"MySupermimic/outputs/m6_4/preflight.json")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int)
    p.add_argument("--batches", type=int, nargs="+", default=[1,32,128,256,512])
    p.add_argument("--case", nargs="+")
    p.add_argument("--solver", choices=MODES, nargs="+")
    p.add_argument("--config", type=Path, default=PROJECT/"configs/roban/m8_0.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    if cfg.get("solver") not in MODES:
        p.error("配置中的 solver 不是 M8.0 支持的名称")
    if args.stage not in ("render","figures"):
        check_cuda(args.device)
    cpu = robot_solver(args.asset_root)
    if args.stage == "newton":
        from .m80_newton import smoke
        out=args.output/"selection.json"
        if out.is_file():
            cfg["floating"]["foot_weight"]=json.loads(out.read_text()).get("wdls_foot_weight",cfg["floating"]["foot_weight"])
        smoke(args, cfg)
        return choose_result(args,cfg)
    if args.stage == "figures":
        from .m80_media import figures
        return figures(args.output)
    trials = panel(cpu, args.m64)
    if args.case:
        trials = [t for t in trials if t.case.name in args.case]
        if {t.case.name for t in trials} != set(args.case):
            p.error("存在不在冻结目录中的场景")
    if args.stage == "single":
        numerical(cpu,args.device,args.output)
        chosen, rows = tuning(cpu,args.device,cfg)
        desired = {"standing","flat_short","flat_long_stride","flat_turn_left","flat_spin_right","uphill_5",
                   "downhill_5","low_up_03","low_down_03","long_up_10_35_0.6_8_L","long_down_03_35_0.6_8_L",
                   "variable_up_02_31_0.84_6_R_17811","grid_down_05_35_0.8_2_R"}
        selected = [t for t in trials if t.case.name in desired]
        rows += compare(cpu,selected,args.device,[(m,chosen) for m in MODES],group="final",legacy=True)
        write_csv(args.output/"solver_comparison.csv",rows)
        (args.output/"selection.json").write_text(json.dumps(
            dict(default=MODES[0],wdls_foot_weight=chosen["floating"]["foot_weight"]),indent=2)+"\n")
        return
    selection = args.output/"selection.json"
    if selection.is_file():
        chosen = json.loads(selection.read_text())
        cfg["floating"]["foot_weight"] = chosen.get("wdls_foot_weight",cfg["floating"]["foot_weight"])
    if args.stage == "reference":
        return reference(args,cpu,trials,cfg)
    if args.stage == "render":
        from .m80_media import video
        return video(args,cpu,trials)
    from .m80_benchmark import execute
    execute(args,cpu,trials,cfg,choose_result)


if __name__ == "__main__":
    main()
