"""M3.13 同源性能比较、真实 Newton 采集、等价性验证与混合采样入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .m3_11 import PROJECT, setup
from .m313_support import configuration, guard


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("cache", "snapshot", "temporal", "benchmark", "quality", "rollout",
                                       "hybrid", "closed", "pilot", "figures"))
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--envs", type=int)
    cli.add_argument("--batches", nargs="+", type=int)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--trace-steps", type=int, default=0)
    cli.add_argument("--seconds", type=float)
    cli.add_argument("--repetitions", type=int)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--groups", nargs="+", default=("R0", "R1", "R2"), choices=("R0", "R1", "RC", "R2"))
    cli.add_argument("--mode", choices=("debug", "training"), default="training")
    cli.add_argument("--capacity", type=int)
    cli.add_argument("--audit-stride", type=int)
    cli.add_argument("--update-stride", type=int)
    cli.add_argument("--learning-batch", type=int)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--save", type=Path)
    cli.add_argument("--warm-learner", type=Path)
    cli.add_argument("--probability", type=float)
    cli.add_argument("--ratios", nargs="+", type=float, default=(0., .25, .50, .75, 1.))
    for flag in ("profile", "stress", "dynamic", "disable-graph", "raw-reward", "adapt", "verify-save"):
        cli.add_argument("--"+flag, action="store_true")
    cli.set_defaults(visualizer=None, headless=True)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    cfg = configuration()
    output = args.output or PROJECT/cfg["output"]
    args.device = str(torch.device(args.device))
    args.mixed = args.stage in ("hybrid", "pilot")
    if args.envs is None:
        args.envs = 8 if args.stage in ("cache", "snapshot") else 256
    if args.probability is None:
        args.probability = cfg["reference"]["online_probability"]
    args.steps = args.steps or cfg["benchmark"]["short_steps" if args.stage == "benchmark" else "standard_steps"]
    args.capacity = args.capacity or cfg["reference"]["replay_steps"]
    args.audit_stride = args.audit_stride or cfg["benchmark"]["audit_stride"]
    if args.steps < 4 or args.envs < 1 or args.capacity < 4 or args.audit_stride < 1:
        cli.error("至少需要 4 个控制步、4 个 Replay 槽和 1 个环境")
    if any(not 0. <= p <= 1. for p in (args.probability, *args.ratios)):
        cli.error("混合概率必须在 0 到 1 之间")
    guard(args.device)
    torch.set_num_threads(1)
    if args.stage == "figures":
        from .m313_validation import figures
        figures(output)
        return
    _, old, cpu = setup()
    if args.stage == "closed":
        from .m313_closed import run
        run(cfg, cpu, args, output)
        return
    if args.stage in ("rollout", "hybrid", "pilot"):
        from .m313_training import run
        if args.stage == "rollout":
            tag = f"rollout_{args.device.split(':')[0]}_B{args.envs}_{args.steps}_{args.mode}"
            if args.dynamic:
                tag += "_dynamic"
            if args.disable_graph:
                tag += "_eager"
            run(cfg, cpu, args, output/"training"/(tag+".csv"))
        elif args.stage == "hybrid":
            args.groups = ("R2",)
            for p in args.ratios:
                args.probability = p
                tag = f"B{args.envs}_{args.steps}_online{p*100:03.0f}"
                if args.dynamic:
                    tag += "_dynamic"
                run(cfg, cpu, args, output/"hybrid"/(tag+".csv"))
        else:
            from .m313_validation import pilot
            pilot(cfg, cpu, args, output)
    else:
        from . import m313_validation as validate
        getattr(validate, args.stage)(cfg, old, cpu, args, output)


if __name__ == "__main__":
    main()
