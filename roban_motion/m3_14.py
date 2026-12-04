"""M3.14 单独复现与多方向验收入口。"""

from argparse import ArgumentParser
from pathlib import Path

import torch

from .m3_11 import PROJECT, check_cuda, setup
from .m3_7 import _write_table
from .m314_experiments import coverage, pressure


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("historical", "regress", "fixed", "dynamic", "pressure", "fault", "media", "figures", "all"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=PROJECT/"outputs/m3_14")
    p.add_argument("--seed", type=int, default=314)
    p.add_argument("--batch", type=int, nargs="+", default=(256, 512))
    p.add_argument("--steps", type=int)
    p.add_argument("--duration", type=float, nargs="+", help="只重跑指定秒数，保留其余同批次验收结果")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-baseline", action="store_true")
    args = p.parse_args()
    check_cuda(args.device)
    torch.set_num_threads(1)
    _, _, cpu = setup()
    phases = ("fault", "historical", "regress", "fixed", "dynamic", "pressure", "media", "figures") if args.phase == "all" else (args.phase,)
    for phase in phases:
        out = args.output/"validation"
        if phase in ("historical", "regress", "fixed", "dynamic"):
            coverage(cpu, args.device, args, out, phase)
        elif phase == "pressure":
            rows, failures = [], []
            variants = ((True, True),) if args.no_baseline else ((False, False), (True, False), (True, True))
            for n in args.batch:
                for robust, mixed in variants:
                    default = 10000 if n == 512 and mixed else 420
                    def persist(row, faults):
                        _write_table(out/"pressure.csv", [*rows, row])
                        fault_rows = [*failures, *(dict(batch=n, variant=row["variant"], **r) for r in faults)]
                        if fault_rows:
                            _write_table(out/"pressure_failures.csv", fault_rows)
                    data, faults = pressure(cpu, args.device, n, args.steps or (40 if args.quick else default),
                                            args.seed, robust=robust, mixed=mixed, capture=not args.eager,
                                            on_progress=persist)
                    persist(data, faults)
                    rows.append(data)
                    failures.extend(dict(batch=n, variant=data["variant"], **r) for r in faults)
                    print(data, flush=True)
        elif phase == "fault":
            from .m314_diagnostics import fault
            fault(cpu, args.device, args.output)
        elif phase in ("media", "figures"):
            from .m314_diagnostics import figures, media
            (media(cpu, args.device, args.output) if phase == "media" else figures(args.output))


if __name__ == "__main__":
    main()
