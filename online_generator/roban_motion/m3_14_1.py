"""Roban M3.14.1 分阶段诊断、回归与视频入口。"""
from argparse import ArgumentParser
from pathlib import Path

import torch

from .m3_11 import PROJECT, check_cuda, setup
from .m3141_validation import (diagnose, endurance, fault_episodes, grouped, prior_failures, profile_gpu,
                                replay_endurance, representative, write_csv)
from .m314_experiments import dynamic_cases, fixed_cases, historical, regression_cases


def run(cpu, args, phase):
    out = args.output/"validation"
    capture = not args.eager
    rev = args.revision or "E"

    def profile_if_missing():
        if args.device.startswith("cuda") and args.steps is None and not args.exclude_backward and not (out/"gpu_profile.csv").exists():
            try:
                profile_gpu(cpu, args, out)
            except (RuntimeError, AttributeError) as error:
                # 分析工具不可用时保留真实压力结果；不让 profiler 阻断长测。
                print(f"CUDA 算子采样未完成：{error}", flush=True)
    if phase == "diagnose" or phase == "branch":
        versions = args.versions or ("A", "B", "C", "D", "E")
        selected = None
        reps = representative(exclude_backward=args.exclude_backward)
        if args.case:
            by_name = {c.name: c for c in [*reps, *fixed_cases(args.seed),
                         *dynamic_cases(args.seed, exclude_backward=args.exclude_backward)]}
            selected = [by_name[n] for n in args.case]
            if args.exclude_backward and any(c.command[0] < 0 or any(cmd[0] < 0 for _, cmd in c.switches) for c in selected):
                raise ValueError("限定训练候选集不能包含负平移步长")
        elif args.exclude_backward:
            selected = reps if phase == "branch" else reps[:1]
        diagnose(cpu, args.device, versions, args.output/"diagnosis", capture, all_modes=phase == "branch",
                 resume=args.resume, selected=selected)
        if selected is None or any(c.name == "F0" for c in selected):
            from .m3141_media import plot_branch
            plot_branch(args.output)
    if phase in ("numerical", "root"):
        if phase == "root" and args.from_endurance:
            replay_endurance(cpu, args.device, out, capture, names=args.case)
            return
        stress = list(fault_episodes())
        if phase == "root":
            selected = [c for c, r in stress if (int(r["batch"]), int(r["env"])) in ((256, 158), (512, 403), (512, 148))]
            versions = args.versions or ("A", "C", "D")
        else:
            versions = args.versions or ("A", "B")
            selected = [c for c in regression_cases(args.seed) if not args.quick or c.name in
                        ("fault_plus_12", "fault_minus_12", "near_+1_00", "near_+1_03", "near_+1_25")]
            selected += [c for c, r in stress if r["code"] in ("5", "6") and not args.quick]
        for version in versions:
            grouped(cpu, args.device, selected, version, out/f"{phase}_{version}.csv", capture, resume=args.resume)
    if phase == "benchmark":
        endurance(cpu, args, args.versions or ("A", "B", "C", "D", "E"), out)
        profile_if_missing()
    if phase == "validate":
        suites = args.suite or ("r0", "r1", "r2", "r3", "r4")
        for suite in suites:
            dest = out/f"{suite}.csv"
            if suite == "r4":
                profile_if_missing()
                endurance(cpu, args, (rev,), out, long=True)
            elif suite == "r0":
                if not (args.resume and dest.exists()):
                    write_csv(dest, historical(cpu, args.device, baseline_revision="A", revision=rev, capture=capture))
            else:
                if suite == "r1":
                    unique = {c.name: c for c in [*prior_failures(), *regression_cases(args.seed),
                                                 *(c for c, _ in fault_episodes())]}
                    cases = list(unique.values())
                    if args.exclude_backward:
                        cases = [c for c in cases if c.mode != "backward" and c.command[0] >= 0
                                 and all(command[0] >= 0 for _, command in c.switches)]
                elif suite == "r2":
                    cases = list(fixed_cases(args.seed))
                    if args.exclude_backward:
                        cases = [c for c in cases if c.domain == "actual" and c.command[0] >= 0]
                else:
                    cases = list(dynamic_cases(args.seed, exclude_backward=args.exclude_backward))
                grouped(cpu, args.device, cases, rev, dest, capture, resume=args.resume, trace_changes=suite=="r3")
    if phase == "render":
        from .m3141_media import media
        media(cpu, args.device, rev, args.output, capture, exclude_backward=args.exclude_backward)


def main():
    p = ArgumentParser(description=__doc__)
    phases = ("diagnose", "numerical", "branch", "root", "benchmark", "validate", "render")
    p.add_argument("phase", choices=(*phases, "all"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=PROJECT/"outputs/m3_14_1")
    p.add_argument("--revision", choices=tuple("ABCDEF"))
    p.add_argument("--versions", choices=tuple("ABCDEF"), nargs="+")
    p.add_argument("--case", nargs="+", help="诊断时指定代表性或固定、动态回归案例名称")
    p.add_argument("--from-endurance", action="store_true", help="root 阶段复验现有长测的 VALIDATION 记录")
    p.add_argument("--suite", choices=("r0", "r1", "r2", "r3", "r4"), nargs="+")
    p.add_argument("--batch", type=int, nargs="+", default=(256, 512))
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int, default=314)
    p.add_argument("--resume", action="store_true", help="保留已完成的阶段；存在长测状态时从该控制步续跑")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--only-mixed", action="store_true")
    p.add_argument("--exclude-backward", action="store_true", help="在输入端排除后退，保留双向转弯和旋转")
    p.add_argument("--quick", action="store_true", help="仅缩减 numerical 的专项样本")
    args = p.parse_args()
    frozen = (PROJECT/"outputs/m3_14").resolve()
    if args.output.resolve().is_relative_to(frozen):
        p.error("不能覆盖 M3.14 冻结证据")
    if args.exclude_backward and args.output.resolve() == (PROJECT/"outputs/m3_14_1").resolve():
        args.output /= "no_backward"
    check_cuda(args.device)
    torch.set_num_threads(1)
    cpu = setup()[2]
    for phase in phases if args.phase == "all" else (args.phase,):
        run(cpu, args, phase)


if __name__ == "__main__":
    main()
