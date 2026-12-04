"""M7.1 统一足部、Root、运动学诊断、压测与渲染入口。"""

import argparse
from pathlib import Path
import os

import numpy as np
import torch

from .m3_11 import PROJECT, check_cuda, setup
from .m3_4 import _atomic_npz
from .m3141_validation import write_csv
from .m71_experiments import benchmark, cases, foot_samples, generate, root_failure_kind, validate_reference


DEMO = ("flat", "uphill_5", "downhill_5", "step_up_03", "step_down_03")
VIDEO = (*DEMO, "stairs_up_05", "stairs_down_05")


def validate(cpu, selected, args, *, root_only=False):
    generator, bundle, rejected = generate(cpu, selected, args.device)
    failures = {x.environment: x for x in generator.failures()}
    rows, eligible = [], {}
    for i, c in enumerate(selected):
        geometry = {}
        d = bundle.get(c.name)
        extent = min(c.end+1, len(d["time"])) if d else 0
        if d:
            d = {k: (v[:extent] if k not in ("surface", "limits") else v) for k, v in d.items()}
        complete = extent == c.end+1 and i not in rejected
        fault = failures.get(i)
        rows.append(dict(case=c.name, planned=c.end+1, generated=extent, consumed=int(generator.ring.head[i]),
                         failed_tick=fault.tick if fault else "", failure=(fault.reason.name if fault else ""),
                         detail=fault.detail if fault else "", submit_issue=rejected.get(i, ""),
                         height_diagnostic=root_failure_kind(generator, i) if fault and fault.reason.name == "ROOT_HEIGHT" else "",
                         complete=int(complete)))
        if not root_only and extent > 1:
            geometry = validate_reference(cpu.tasks.robot, d, c, dynamics=complete and c.name in DEMO[1:])
            rows[-1].update(geometry)
            if complete and geometry["kinematics"]:
                eligible[c.name] = d
        elif root_only and extent > 2:
            z = d["root_guide"][:, 2]
            rows[-1].update(max_z_speed=float(np.abs(np.diff(z)).max()/.02),
                            max_z_accel=float(np.abs(np.diff(z, n=2)).max()/.02**2),
                            nominal_to_qp_mm=float(1e3*np.abs(z-d["root_nominal"]).max()))
        print(rows[-1], flush=True)
    if root_only:
        return
    write_csv(args.output/"validation.csv", rows)
    if eligible:
        _atomic_npz(args.output/"references.npz", lambda path: np.savez_compressed(
            path, names=np.asarray(tuple(eligible)), joint_names=np.asarray(cpu.tasks.robot.joint_names),
            frame="world_Z_up_m", quaternion_order="wxyz", sample_rate_hz=50.,
            **{f"{name}/{k}": v for name, d in eligible.items() for k, v in d.items()}))
    control = tuple(c for c in selected if c.name in ("uphill_5", "step_up_03"))
    if control:
        _, block, _ = generate(cpu, control, args.device, chunked=True)
        for c in control:
            if c.name in eligible and c.name in block:
                count = len(eligible[c.name]["time"])
                for key in ("root_position", "root_quaternion", "joint_position", "target_position", "contact", "version"):
                    # 同一滚动入口额外查询快照不得引起任何求解改变。追加行统一写入现有 CSV。
                    a, b = eligible[c.name][key], block[c.name][key][:count]
                    delta = np.max(np.abs(a.astype(float)-b.astype(float))) if a.shape == b.shape else np.inf
                    rows.append(dict(case=c.name, comparison=f"offline_vs_online_{key}",
                                     identical=int(np.array_equal(a, b)), compared=count, max_delta=delta))
        write_csv(args.output/"validation.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("test", "foot", "root", "validate", "benchmark", "newton", "render", "all"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=PROJECT/"outputs/m7_1")
    p.add_argument("--case", nargs="+")
    p.add_argument("--steps", type=int, default=108)
    args = p.parse_args()
    if args.steps < 8:
        p.error("压测至少需要八步")
    if torch.device(args.device).type == "cuda":
        check_cuda(args.device)
    torch.set_num_threads(1)
    if args.task in ("test", "all"):
        import pytest
        os.environ["ROBAN_M71_TEST_DEVICE"] = args.device
        result = pytest.main([str(PROJECT/"tests/test_m71.py")])
        if result:
            raise SystemExit(result)
    if args.task == "test":
        return
    cpu = setup()[2]
    names = tuple(cases())
    selected = tuple(c for c in names if args.case is None or c.name in args.case)
    if not selected or args.case is not None and set(args.case) != {c.name for c in selected}:
        p.error("无效场景编号")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task in ("all", "foot"):
        rows = foot_samples(cpu, selected, args.device)
        write_csv(args.output/"foot.csv", rows)
        print(f"足部专项 {len(rows)} 步，几何通过 {sum(r['swing'] and r['foothold'] for r in rows)} 步", flush=True)
    if args.task in ("validate", "all", "root"):
        validate(cpu, selected, args, root_only=args.task == "root")
    if args.task in ("all", "benchmark"):
        write_csv(args.output/"benchmark.csv", benchmark(cpu, args.device, args.steps))
    if args.task == "newton" or args.task == "all" and torch.device(args.device).type == "cuda":
        from .m71_newton import contact_probe
        if torch.device(args.device).type != "cuda":
            p.error("Newton 接触抽查要求 CUDA")
        probe = tuple(c for c in selected if c.name in ("uphill_5", "step_up_03"))
        result = contact_probe(cpu.tasks.robot, probe, args.output/"references.npz", args.device)
        write_csv(args.output/"newton.csv", result)
        for row in result:
            print(row, flush=True)
    if args.task in ("render", "all"):
        from .m71_media import render
        render(cpu.tasks.robot, args.output, VIDEO)


if __name__ == "__main__":
    main()
