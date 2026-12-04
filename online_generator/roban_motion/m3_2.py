"""复现 M3.2 的 Jacobian、终点权衡、完整准备段与单步全身优化实验。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from .reference import MotionReference
from .root import NominalReference
from .optimization.whole_body_optimizer import (
    FrameTarget, ObjectiveWeights, OptimizerSettings, WholeBodyOptimizer,
)

EXPERIMENTS = dict(E0="S0", E1="S1", E2="S1_right")


def load_case(name, config, backend):
    """只使用实际 NPZ 数值和具名原生 IK 解，不重新生成目标或覆盖基线。"""
    loading_started = perf_counter()
    source_path = Path(config["reference_directory"])/f"{EXPERIMENTS[name]}.npz"
    source = MotionReference.load(source_path)
    with np.load(Path(config["com_directory"])/f"{name}.npz", allow_pickle=False) as data:
        m31 = {key: data[key].copy() for key in data.files}
    if str(m31["schema_version"]) != "roban_com_plan_m3_1" or not m31["feasible"].all():
        raise ValueError("M3.2 只接受已通过 M3.1 独立规划的 E0/E1/E2")
    names = list(source.metadata["solver_joint_names"])
    if set(names) != set(backend.joint_names):
        raise ValueError("原生 IK 与当前模型的 27 DoF 名称不一致")
    order = [names.index(name) for name in backend.joint_names]
    index = m31["baseline_source_index"].astype(int)
    native_q = source.diagnostics["solver_joint_position"][:, order][index].astype(float)
    np.testing.assert_array_equal(m31["contacts"], np.column_stack((source.left_contact, source.right_contact))[index])
    np.testing.assert_allclose(m31["time"], np.arange(len(index))/50, atol=1e-10, rtol=0)
    raw = NominalReference.from_model(backend.model)
    link_position = np.stack([raw.link_positions(m31["foot_position"][:, foot],
                             m31["foot_quaternion"][:, foot], foot) for foot in range(2)], axis=1)
    root_quaternion = source.diagnostics["root_prior_quaternion"][index]
    targets = tuple(FrameTarget(link_position[i], m31["foot_quaternion"][i], m31["root_position"][i],
                               root_quaternion[i], m31["position"][i], native_q[i]) for i in range(len(index)))
    return dict(name=name, source=source, source_path=source_path, m31=m31,
                native_q=native_q, targets=targets, load_alignment_s=perf_counter()-loading_started)


def _history_arrays(histories, frame_name="frame"):
    """变长迭代历史展平存储，不引入对象数组或逐帧文件。"""
    records = [(frame, row) for frame, history in enumerate(histories) for row in history]
    if not records:
        return {"history_"+frame_name: np.empty(0, dtype=int)}
    keys = list(dict.fromkeys(key for _, row in records for key in row))
    output = {"history_"+frame_name: np.array([frame for frame, _ in records])}
    for key in keys:
        default = "" if key == "qp_status" else np.nan
        output["history_"+key] = np.asarray([row.get(key, default) for _, row in records])
    # 图形与下游分析使用明确的原始等式、零空间、QP 不等式残差名称。
    for source, destination in (("particular_residual", "linear_constraint_residual"),
                                ("nullspace_residual", "jz_residual")):
        output["history_"+destination] = output["history_"+source]
    return output


def _optimizer(tasks, backend, settings, weights):
    return WholeBodyOptimizer(tasks, backend.joint_names, backend.model.joint_names,
                              backend.lower.cpu().numpy(), backend.upper.cpu().numpy(),
                              backend.model.velocity_limits, settings, weights)


def jacobian_checks(tasks, backend, case, config):
    """三组真实 GPU 27 列 Jacobian 检查集中保存在 A 的同一数值文件中。"""
    initial = case["native_q"][0]
    bent = initial.copy()
    for side in ("l", "r"):
        bent[backend.joint_names.index(f"leg_{side}4_joint")] = 0.8
    target = case["targets"][0]
    outputs = {}
    for name, q in (("nominal", backend.nominal.cpu().numpy()), ("native_ik", initial), ("bent_knee", bent)):
        check = tasks.validate_jacobians(q, target.foot_position, target.foot_quaternion,
                                        target.root_position, target.root_quaternion,
                                        eps=config["jacobian_difference_step"])
        for key, value in check.items():
            if isinstance(value, dict):
                outputs.update({f"jacobian__{name}__{key}__{k}": np.asarray(v) for k, v in value.items()})
            else:
                outputs[f"jacobian__{name}__{key}"] = np.asarray(value)
        print("JACOBIAN", name, "maximum_error", check["maximum_error"], flush=True)
        if check["maximum_error"] > config["jacobian_absolute_tolerance"]:
            raise RuntimeError(f"{name} GPU Jacobian 未通过预定中心差分容差")
    return outputs


def endpoint_experiments(tasks, backend, cases, config, output, settings, weights, initialization):
    """A1/A2 和三组相同足约束下的 A3，不以加权损失代替独立误差。"""
    from .collision import CollisionDiagnostics
    from .optimization.diagnostics import inspect_configuration

    arrays = jacobian_checks(tasks, backend, cases["E1"], config)
    collision = CollisionDiagnostics(backend.model)
    rows, histories, states, achieved, initial_com, desired, roots = [], [], [], [], [], [], []
    root_quaternions = []
    initial_states, root_targets, root_quaternion_targets, foot_targets = [], [], [], []
    diagnostics = []
    for name in ("E1", "E2"):
        case = cases[name]
        prep = float(case["m31"]["meta__pre_shift_duration_s"])
        index = int(np.flatnonzero(np.isclose(case["m31"]["time"], prep, atol=1e-10))[0])
        target = case["targets"][index]
        for scale in config["root_weight_scales"]:
            changed = replace(weights, root_xy=weights.root_xy*scale, root_z=weights.root_z*scale,
                              root_orientation=weights.root_orientation*scale)
            optimizer = _optimizer(tasks, backend, replace(settings, maximum_iterations=config["endpoint_iterations"]), changed)
            result = optimizer.solve(case["native_q"][0], target)
            ev = result.evaluation
            check = inspect_configuration(result.q, backend.joint_names, ev.root_position, ev.root_quaternion,
                                          case["m31"]["foot_position"][index], target.foot_quaternion,
                                          backend.model, com_target=target.com, root_target=target.root_position,
                                          root_quaternion_target=target.root_quaternion, collision=collision)
            error = np.linalg.norm(check["com_error_xyz"])
            collision_ok = bool(np.max(check["collision_depth"]) <= collision.penetration_tolerance)
            passed = bool(result.optimization_success and error <= settings.com_tolerance_m
                          and np.linalg.norm(check["root_error_xyz"]) <= config["validation"]["root_position_tolerance_m"]
                          and check["root_orientation_error"] <= config["validation"]["root_orientation_tolerance_rad"]
                          and check["foot_position_error"].max() <= 0.001
                          and check["foot_orientation_error"].max() <= 0.01
                          and check["joint_limit_margin"].min() >= -1e-6
                          and collision_ok and check["foot_ground_min_z"].min() >= -0.001)
            row = dict(stage="A", experiment=name, root_weight_scale=scale,
                       outcome="tracking_valid" if passed else "best_candidate",
                       status=result.status, converged=result.converged, sqp_iterations=result.iterations,
                       com_error_m=float(error), com_xy_error_m=float(np.linalg.norm(check["com_error_xyz"][:2])),
                       com_z_error_m=float(check["com_error_xyz"][2]),
                       root_xy_error_m=float(np.linalg.norm(check["root_error_xyz"][:2])),
                       root_z_error_m=float(check["root_error_xyz"][2]),
                       root_orientation_error_rad=float(check["root_orientation_error"]),
                       foot_position_error_max_m=float(check["foot_position_error"].max()),
                       foot_orientation_error_max_rad=float(check["foot_orientation_error"].max()),
                       joint_change_max_rad=float(abs(result.q[optimizer.motor]-case["native_q"][0, optimizer.motor]).max()),
                       joint_limit_margin_min_rad=float(check["joint_limit_margin"].min()),
                       collision_depth_max_m=float(check["collision_depth"].max()),
                       root_xy_displacement_m=float(np.linalg.norm(ev.root_position[:2]-case["source"].root_position[0, :2])),
                       root_z_displacement_m=float(ev.root_position[2]-case["source"].root_position[0, 2]),
                       **result.timings)
            rows.append(row)
            histories.append(result.history)
            states.append(result.q)
            achieved.append(ev.com)
            initial_com.append(case["m31"]["position"][0])
            desired.append(target.com)
            roots.append(ev.root_position)
            root_quaternions.append(ev.root_quaternion)
            initial_states.append(case["native_q"][0])
            root_targets.append(target.root_position)
            root_quaternion_targets.append(target.root_quaternion)
            foot_targets.append(case["m31"]["foot_position"][index])
            diagnostics.append(check)
            print("ENDPOINT", row, flush=True)
    for key in rows[0]:
        arrays["summary__"+key] = np.asarray([row[key] for row in rows])
    arrays.update(q=np.array(states), joint_names=np.array(backend.joint_names),
                  com_achieved=np.array(achieved), com_target=np.array(desired), initial_com=np.array(initial_com),
                  root_achieved=np.array(roots), root_quaternion_achieved=np.array(root_quaternions),
                  initial_generalized_position=np.array(initial_states), root_target=np.array(root_targets),
                  root_quaternion_target=np.array(root_quaternion_targets), foot_target=np.array(foot_targets),
                  schema_version=np.array("roban_m3_2_endpoint"))
    for key in diagnostics[0]:
        values = [np.asarray(row[key]) for row in diagnostics]
        if key == "support_hull":
            counts = np.array([len(value) for value in values])
            packed = np.full((len(values), counts.max(), 2), np.nan)
            for i, value in enumerate(values):
                packed[i, :len(value)] = value
            arrays["independent__support_hull_counts"] = counts
            arrays["independent__support_hull"] = packed
        else:
            arrays["independent__"+key] = np.asarray(values)
    arrays.update({"weight__"+key: np.asarray(value) for key, value in asdict(weights).items()})
    endpoint_settings = replace(settings, maximum_iterations=config["endpoint_iterations"])
    arrays.update({"setting__"+key: np.asarray(value) for key, value in asdict(endpoint_settings).items()})
    arrays.update({"initialization__"+key: np.asarray(value) for key, value in initialization.items()})
    arrays.update(_history_arrays(histories, "case"))
    np.savez_compressed(output/"A.npz", **arrays)
    _plot_tradeoff(rows, output/"A.png")


def _plot_tradeoff(rows, path):
    """单张图显示权重和真实长度误差的权衡，不比较不同权重的总损失。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for name in ("E1", "E2"):
        selected = [row for row in rows if row["experiment"] == name]
        axes[0].plot([row["root_xy_error_m"]*1000 for row in selected],
                     [row["com_error_m"]*1000 for row in selected], "o-", label=name)
        if name == "E1":
            for index, row in enumerate(selected):
                offset = ((-65, 10), (-90, 15), (15, -25))[index % 3]
                axes[0].annotate(f"Root scale {row['root_weight_scale']:g}",
                                 (row["root_xy_error_m"]*1000, row["com_error_m"]*1000),
                                 xytext=offset, textcoords="offset points", fontsize=8,
                                 arrowprops=dict(arrowstyle="-", color="grey", lw=.6))
        axes[1].plot([row["root_weight_scale"] for row in selected],
                     [row["joint_change_max_rad"] for row in selected], "o-", label=name)
    axes[0].set(xlabel="Root XY error (mm)", ylabel="CoM error (mm)", title="Same foot constraints; independent errors")
    axes[0].set_yscale("log")
    axes[1].set(xscale="log", xlabel="Root objective coefficient scale", ylabel="Maximum joint change (rad)", title="Posture trade-off")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("M3.2 A: actual whole-body endpoint optimization; no physics")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sequence_experiment(tasks, backend, case, config, output, settings, weights, initialization):
    """B 为 C 的完整准备前缀；顺序处理所有帧，保存失败的最佳候选及原因。"""
    from .optimization.diagnostics import build_reference, plot_optimization
    from .visualization import kinematic_animation

    pipeline_started = perf_counter()
    optimizer = _optimizer(tasks, backend, settings, weights)
    results, history = [], []
    previous, previous_previous = None, None
    start = perf_counter()
    for frame, target in enumerate(case["targets"]):
        q = case["native_q"][0] if previous is None else previous[0]
        result = optimizer.solve(q, target, previous=previous, previous_previous=previous_previous,
                                 dt=.02, preserve_initial=frame == 0,
                                 numerical_robustness=config.get("numerical_robustness", False))
        results.append(result)
        history.append(result.history)
        previous_previous, previous = previous, (result.q.copy(), result.evaluation)
        if frame % 25 == 0 or frame == len(case["targets"])-1:
            print("FRAME", case["name"], frame, result.status, "CoM_error_m",
                  float(np.linalg.norm(result.evaluation.com-target.com)), "feet", result.foot_feasible, flush=True)
    generation_s = perf_counter()-start
    assembly_started = perf_counter()
    q27 = np.array([result.q for result in results])
    raw = NominalReference.from_model(backend.model)
    achieved = {"root_position": np.array([r.evaluation.root_position for r in results]),
                "root_quaternion": np.array([r.evaluation.root_quaternion for r in results]),
                "com_position": np.array([r.evaluation.com for r in results]),
                "foot_quaternion": np.array([r.evaluation.foot_quaternion for r in results])}
    link_position = np.array([r.evaluation.foot_position for r in results])
    achieved["foot_position"] = np.stack([raw.sole_positions(link_position[:, foot],
                                            achieved["foot_quaternion"][:, foot], foot) for foot in range(2)], axis=1)
    diag = {key: np.asarray([getattr(r, key) for r in results]) for key in
            ("optimization_success", "converged", "foot_feasible", "bounds_feasible", "tracking_success", "status", "iterations")}
    for key in dict.fromkeys(k for r in results for k in r.timings):
        diag[key] = np.array([r.timings.get(key, 0.0) for r in results])
    diag.update(_history_arrays(history))
    reference = build_reference(case["source"], case["m31"], q27, achieved, diag,
                                backend.joint_names, backend.model, **config["validation"])
    # 原生 IK 历史计时保留来源前缀，避免与本次 QP 或后端初始化计时混淆。
    for key in tuple(reference.metadata):
        if (key in case["source"].metadata and not key.startswith("metric_")
                and (key.endswith("_s") or key in ("initial_seed", "initialization_strategy"))):
            reference.metadata["native_m2_"+key] = reference.metadata.pop(key)
    reference.metadata.update(scenario=case["name"], native_ik_source=str(case["source_path"]),
                              com_reference_path=str(Path(config["com_directory"])/f"{case['name']}.npz"),
                              native_ik_initialization="saved_validated_curobo_M2_IK", generation_s=generation_s,
                              backend_initialization_s=initialization["initialization_s"],
                              task_warmup_s=initialization["warmup_s"], qp_backend="daqp_0.8.5",
                              numerical_robustness=config.get("numerical_robustness", False),
                              input_loading_alignment_s=case["load_alignment_s"],
                              assembly_and_validation_s=perf_counter()-assembly_started,
                              pipeline_without_initialization_export_s=perf_counter()-pipeline_started+case["load_alignment_s"],
                              temporal_regularization="positive_squared_velocity_and_acceleration; actual_dt_0.02_s")
    reference.metadata.update({"optimization_weight_"+key: value for key, value in asdict(weights).items()})
    reference.metadata.update({"optimization_setting_"+key: value for key, value in asdict(settings).items()})
    reference.metadata["initial_generalized_position_error"] = float(abs(q27[0]-case["native_q"][0]).max())
    reference.save(output/f"{case['name']}.npz", allow_failures=True)
    plot_optimization(reference, output/f"{case['name']}.png")
    if config.get("kinematic_animation", True):
        kinematic_animation(reference, backend.model, output/f"{case['name']}.gif",
                             validation_mask=reference.diagnostics["reference_success"],
                             title=f"M3.2 {case['name']}: optimized kinematic candidates")
    print("SEQUENCE", case["name"], "validation", reference.metadata["validation_passed"],
          "generation_s", generation_s, "CoM_RMSE_m", reference.metadata["metric_com_error_rmse_m"], flush=True)


def write_comparison(output):
    """统一汇总 A/B/C，同一轨迹的准备段只做统计，不复制出第二套参考文件。"""
    rows = []
    if (output/"A.npz").exists():
        with np.load(output/"A.npz", allow_pickle=False) as data:
            keys = [key for key in data.files if key.startswith("summary__")]
            for i in range(len(data[keys[0]])):
                row = {key[9:]: data[key][i].item() for key in keys}
                for original, common in (("com_error_m", "com_error_max_m"), ("root_xy_error_m", "root_xy_max_m"),
                                         ("root_z_error_m", "root_z_max_m"), ("root_orientation_error_rad", "root_orientation_max_rad"),
                                         ("foot_position_error_max_m", "foot_position_max_m"),
                                         ("foot_orientation_error_max_rad", "foot_orientation_max_rad"),
                                         ("frame_total_s", "generation_s")):
                    row[common] = row.get(original, np.nan)
                row.update(frames=1, com_error_rmse_m=row["com_error_max_m"],
                           reference_success_rate=float(row["outcome"] == "tracking_valid"),
                           first_failed_frame=-1 if row["outcome"] == "tracking_valid" else 0)
                rows.append(row)
    for path in sorted(output.glob("E*.npz")):
        reference = MotionReference.load(path, allow_failures=True)
        meta = reference.metadata
        for stage, prefix in (("C", ""), ("B", "pre_shift_")):
            if stage == "B" and not meta["pre_shift_duration_s"]:
                continue
            row = dict(stage=stage, experiment=path.stem,
                       outcome="tracking_valid" if meta["metric_"+prefix+"reference_success_rate"] == 1 else "diagnostic_failure")
            for key, value in meta.items():
                if key.startswith("metric_"+prefix) and (prefix or not key.startswith("metric_pre_shift_")):
                    row[key[len("metric_"+prefix):]] = value
            mask = reference.time <= meta["pre_shift_duration_s"]+1e-10 if stage == "B" else np.ones(len(reference.time), bool)
            row.update(sqp_iterations=int(reference.diagnostics["iterations"][mask].sum()),
                       generation_s=float(reference.diagnostics["frame_total_s"][mask].sum()),
                       first_failed_frame=int(np.flatnonzero(~reference.diagnostics["reference_success"][mask])[0])
                       if not reference.diagnostics["reference_success"][mask].all() else -1)
            rows.append(row)
    if rows:
        # CSV 仅保留便于比较的必要指标，完整数值及性能分解仍在同一 NPZ 内。
        fields = ["stage", "experiment", "root_weight_scale", "outcome", "status", "frames",
                  "com_error_rmse_m", "com_error_max_m", "root_xy_max_m", "root_z_max_m",
                  "root_orientation_max_rad", "foot_position_max_m", "foot_orientation_max_rad",
                  "joint_limit_margin_min_rad", "collision_depth_max_m", "sqp_iterations",
                  "generation_s", "reference_success_rate", "first_failed_frame"]
        with (output/"comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m3_2.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("A", "full", "all"), default="all")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config["qp_backend"] != "daqp":
        parser.error("当前适配器明确使用 DAQP，不允许静默替换为无约束优化")
    output = args.output or Path(config["output_directory"])
    if output.resolve() in {Path(config[name]).resolve() for name in ("reference_directory", "com_directory")}:
        parser.error("M3.2 不得写入原 M2/M3.1 目录")
    expected = (["A.npz", "A.png"] if args.stage in ("A", "all") else [])
    expected += [f"{name}.{suffix}" for name in args.experiments for suffix in ("npz", "png", "gif")] if args.stage != "A" else []
    if any((output/name).exists() for name in expected):
        parser.error("保留已有 M3.2 结果，复现请指定新的 --output")
    output.mkdir(parents=True, exist_ok=True)
    from .backend import CuroboBackend
    from .robot import RobanModel
    from .optimization.task_jacobians import GPUKinematicsTasks

    started = perf_counter()
    backend = CuroboBackend(RobanModel(), floating=True)
    try:
        tasks = GPUKinematicsTasks(backend, reuse_inputs=config.get("numerical_robustness", False))
        initialization = dict(initialization_s=perf_counter()-started)
        cases = {name: load_case(name, config, backend) for name in set(args.experiments)|{"E1", "E2"}}
        target = cases["E1"]["targets"][0]
        warm = perf_counter()
        for _ in range(3):
            tasks.evaluate(cases["E1"]["native_q"][0], target.foot_position, target.foot_quaternion,
                           target.root_position, target.root_quaternion)
        initialization["warmup_s"] = perf_counter()-warm
        print("INITIALIZATION", initialization, flush=True)
        settings, weights = OptimizerSettings(**config["settings"]), ObjectiveWeights(**config["weights"])
        if args.stage in ("A", "all"):
            endpoint_experiments(tasks, backend, cases, config, output, settings, weights, initialization)
            write_comparison(output)
        if args.stage in ("full", "all"):
            for name in args.experiments:
                sequence_experiment(tasks, backend, cases[name], config, output, settings, weights, initialization)
                write_comparison(output)
        write_comparison(output)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
