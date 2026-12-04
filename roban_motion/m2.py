"""M2 递进实验、独立复核与必要产物导出。"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .collision import CollisionDiagnostics
from .evaluation import evaluate
from .gait import GaitConfig, GaitParameters
from .reference import MotionReference
from .robot import RobanModel
from .root import NominalReference
from .trajectory import plan_motion

SCENARIOS = {
    "S0": (GaitParameters(0.0, 0.0, 0.35, 0.0), GaitConfig()),
    "S1": (
        GaitParameters(0.015, 1.0, 0.35, 0.0),
        GaitConfig(duration=2.0, start_delay=0.5, end_delay=0.5),
    ),
    "S1_right": (
        GaitParameters(0.015, 1.0, 0.35, 0.0),
        GaitConfig(duration=2.0, start_delay=0.5, end_delay=0.5, first_swing="right"),
    ),
    "S2": (GaitParameters(0.015, 1.0, 0.35, 0.0), GaitConfig()),
    "S3": (GaitParameters(0.035, 1.0, 0.35, 0.0), GaitConfig()),
    "S4": (GaitParameters(-0.015, 1.0, 0.35, 0.0), GaitConfig()),
    "S5": (GaitParameters(0.0, 1.0, 0.35, 0.06), GaitConfig()),
    "S6": (GaitParameters(0.0, 1.0, 0.35, -0.06), GaitConfig()),
    "S7": (GaitParameters(0.015, 1.0, 0.35, 0.06), GaitConfig()),
}


def initial_state(model, raw=None) -> tuple:
    """以原模型名义站姿的 sole frame 建立世界初始状态。"""
    raw = raw or NominalReference.from_model(model)
    return (
        raw.root_position,
        raw.root_quaternion,
        raw.foot_position,
        raw.foot_quaternion,
    )


def print_result(name, reference, result) -> None:
    """终端保留可读的一行摘要；完整逐帧信息只存入 NPZ。"""
    m = result.metrics
    status = (
        "PASS"
        if result.passed
        else "FAIL:" + ",".join(k for k, v in result.checks.items() if not v)
    )
    print(
        f"{name} {status} | {len(reference.time)}帧 {int(m['steps'])}步 | IK={100 * m['ik_success_rate']:.1f}% "
        f"脚={1000 * m['foot_error_max_m']:.5g}mm Δq={m['joint_delta_max_rad']:.4g}rad "
        f"速度={m['joint_velocity_max_rad_s']:.4g}rad/s 加速度={m['joint_acceleration_max_rad_s2']:.4g}rad/s² "
        f"支撑漂移={1000 * m['stance_displacement_m']:.4g}mm 碰撞={1000 * m['body_penetration_m']:.4g}mm "
        f"IK中位={m['ik_latency_median_ms']:.3f}ms",
        flush=True,
    )


def validate_root_targets(model, raw, output):
    """先独立验证平地重建，再允许进入 GPU 全身求解；只导出一张汇总图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .reference import derivative

    fig, axes = plt.subplots(
        len(SCENARIOS), 3, figsize=(14, 2 * len(SCENARIOS)), constrained_layout=True
    )
    for row, (name, (parameters, config)) in enumerate(SCENARIOS.items()):
        targets = plan_motion(
            parameters, config, *initial_state(model, raw), raw_reference=raw
        )
        height = targets.root_position[:, 2]
        velocity = derivative(height, targets.time)
        acceleration = derivative(velocity, targets.time)
        if np.max(abs(height - model.standing_height)) > 1e-9:
            raise RuntimeError(name + " 保守平地场景的根高度未复现名义参考")
        ax = axes[row, 0]
        ax.plot(
            targets.time,
            1000 * (height - model.standing_height),
            label="reconstruction - nominal",
        )
        ax.axhline(0, color="black", ls="--", lw=0.7)
        ax.set_ylim(-0.001, 0.001)
        ax.set_title(
            f"{name}: root delta (mm); |Vz|<{np.max(abs(velocity)):.1e}, |Az|<{np.max(abs(acceleration)):.1e}",
            fontsize=8,
        )
        axes[row, 1].plot(
            targets.time,
            np.column_stack(
                (targets.left_support_weight, targets.right_support_weight)
            ),
        )
        axes[row, 1].set_title("C2 support weights L / R", fontsize=8)
        axes[row, 2].plot(
            targets.time,
            1000
            * np.column_stack(
                (targets.left_foot_position[:, 2], targets.right_foot_position[:, 2])
            ),
        )
        axes[row, 2].set_title("Sole target height L / R (mm)", fontsize=8)
        axes[row, 2].set_ylim(-0.5, max(1.0, config.swing_height * 1000 + 0.5))
        for ax in axes[row]:
            ax.grid(alpha=0.25)
            ax.set_xlabel("Time (s)")
    path = Path(output) / "root_validation.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(
        f"平地根重建独立验证: {len(SCENARIOS)}场景，名义高度={model.standing_height:.8f}m，图={path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Roban M2 连续运动生成与原模型验收")
    parser.add_argument(
        "--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS)
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/m2"))
    parser.add_argument(
        "--verify", nargs="+", type=Path, help="独立读回 NPZ 后逐帧原模型验证，无需 GPU"
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="附加 S2 相同正则条件下的独立初始化种子对照",
    )
    parser.add_argument(
        "--profile-kernels",
        action="store_true",
        help="额外使用三次预热调用统计 CUDA 内核总时间",
    )
    parser.add_argument(
        "--no-visuals",
        action="store_true",
        help="开发验证时只保存 NPZ；正式套件默认生成综合图与动画",
    )
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--validate-root-only",
        action="store_true",
        help="只运行 CPU 平地根重建与汇总图",
    )
    args = parser.parse_args()
    setup_start = perf_counter()
    model = RobanModel(asset_root=args.asset_root)
    collision = CollisionDiagnostics(model)
    if args.verify:
        failed = False
        for path in args.verify:
            reference = MotionReference.load(path, allow_failures=True)
            result = evaluate(reference, model, collision)
            print_result(path.stem, reference, result)
            failed |= not result.passed
        if failed:
            raise SystemExit(1)
        return
    raw = NominalReference.from_model(model, collision)
    if args.validate_root_only:
        validate_root_targets(model, raw, args.output)
        return
    if not args.no_visuals:
        validate_root_targets(model, raw, args.output)
    model_setup_s = perf_counter() - setup_start
    from .backend import CuroboBackend
    from .whole_body import ContinuousIK

    backend_start = perf_counter()
    backend = CuroboBackend(model, True)
    backend_setup_s = perf_counter() - backend_start
    try:
        solver = ContinuousIK(backend)
        initial = initial_state(model, raw)
        first_command, first_config = SCENARIOS[args.scenarios[0]]
        first_targets = plan_motion(
            first_command, first_config, *initial, raw_reference=raw
        )
        if args.profile_kernels:
            print(
                f"代表性IK内核总时间={solver.profile_kernels(solver.goals(first_targets)[0]):.4f}ms",
                flush=True,
            )
        cases = [(name, *SCENARIOS[name], "warm") for name in args.scenarios]
        if args.baseline:
            cases.append(("S2_independent", *SCENARIOS["S2"], "independent"))
        failed = False
        for name, command, config, strategy in cases:
            start = perf_counter()
            targets = plan_motion(command, config, *initial, raw_reference=raw)
            reference = solver.solve(targets, command, config, name, strategy)
            generation_s = perf_counter() - start
            # 首次预热为单列开销，稳态端到端吞吐不包含它。
            if name == cases[0][0] and not args.profile_kernels:
                generation_s -= solver.warmup_s
            reference.metadata.update(
                {
                    "model_setup_s": model_setup_s,
                    "backend_setup_s": backend_setup_s,
                    "generation_s": generation_s,
                    "generation_frames_s": len(reference.time) / generation_s,
                }
            )
            if solver.kernel_profile_ms is not None:
                reference.metadata["representative_ik_kernel_ms"] = (
                    solver.kernel_profile_ms
                )
                reference.metadata["representative_profile_wall_ms"] = (
                    solver.kernel_profile_wall_ms
                )
                reference.metadata["profile_kernel_event_count"] = (
                    solver.kernel_event_count
                )
            result = evaluate(reference, model, collision)
            result.attach(reference)
            prefix = args.output / name
            path = prefix.with_suffix(".npz")
            reference.save(path, allow_failures=not result.passed)
            # 实际从磁盘读回，且再用原模型验证；不只验证内存中的导出前对象。
            loaded = MotionReference.load(path, allow_failures=not result.passed)
            reread = evaluate(loaded, model, collision)
            if reread.checks != result.checks:
                raise RuntimeError("NPZ 读回后的独立验收结果不一致")
            if not args.no_visuals:
                from .visualization import visualize

                visualize(loaded, model, prefix)
            print_result(name, reference, result)
            failed |= not result.passed
        if failed:
            raise SystemExit(1)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
