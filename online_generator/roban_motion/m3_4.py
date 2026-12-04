"""以同一足轨迹和原生 IK 首状态运行 Root–CoM 消融。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import yaml

from .m3_2 import EXPERIMENTS, _history_arrays, _optimizer, load_case
from .optimization.diagnostics import build_reference
from .optimization.whole_body_optimizer import ObjectiveWeights, OptimizerSettings
from .reference import MotionReference
from .root import NominalReference


VARIANTS = {
    "A": None, "B": None, "C05": .0005, "C1": .001, "C2": .002, "C5": .005, "C10": .010,
}


def objective_for(variant, weights):
    """保留原姿态先验与时间正则，仅按消融组切换跟踪代价。"""
    if variant == "B":
        return replace(weights, root_xy=0., root_z=0., root_orientation=0.)
    return replace(weights, com=0.)


def apply_ablation_masks(reference, variant):
    """消融任务掩码和继承的正式准入掩码各有明确语义。"""
    meta, diag = reference.metadata, reference.diagnostics
    limit = VARIANTS[variant]
    root_valid = ((diag["root_error_norm"] <= meta["root_position_tolerance_m"])
                  & (diag["root_orientation_error"] <= meta["root_orientation_tolerance_rad"]))
    com_limit = meta["tracking_tolerance_m"] if limit is None else limit
    com_valid = diag["com_error_norm"] <= com_limit
    if limit is not None:
        # C 同时要求求解器真实前向与独立原模型复算不超过给定球半径。
        com_valid &= diag["ablation_solver_com_feasible"]
    goals = root_valid if variant == "A" else com_valid if variant == "B" else root_valid & com_valid
    diag.update(ablation_task_feasible=diag["full_validation_success"] & goals,
                ablation_root_feasible=root_valid, ablation_com_feasible=com_valid)
    if limit is not None:
        diag["reference_success"] &= com_valid
        diag["ik_success"] = diag["reference_success"].copy()
        meta["validation_passed"] = bool(diag["reference_success"].all())
        meta["metric_reference_success_rate"] = float(diag["reference_success"].mean())
        prep = reference.time <= reference.time[0] + meta["pre_shift_duration_s"] + 1e-10
        if "metric_pre_shift_reference_success_rate" in meta:
            meta["metric_pre_shift_reference_success_rate"] = float(diag["reference_success"][prep].mean())
    meta.update(ablation_variant=variant,
                ablation_com_limit_m=np.nan if limit is None else limit,
                ablation_root_applied=variant != "B",
                ablation_formal_gate="m3_3_formal_and_variant_constraint")


def _pose_arrays(results, raw):
    achieved = {name: np.stack([getattr(row.evaluation, name) for row in results])
                for name in ("root_position", "root_quaternion", "foot_quaternion")}
    achieved["com_position"] = np.stack([row.evaluation.com for row in results])
    links = np.stack([row.evaluation.foot_position for row in results])
    achieved["foot_position"] = np.stack([
        raw.sole_positions(links[:, foot], achieved["foot_quaternion"][:, foot], foot)
        for foot in range(2)
    ], axis=1)
    return achieved


def _atomic_npz(path, write):
    """先完整写入同目录的临时文件，打断后不会把半个归档当成已完成。"""
    with NamedTemporaryFile(suffix=".npz", prefix=".m3_4_", dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        write(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def run_sequence(tasks, backend, case, config, settings, weights, variant):
    optimizer = _optimizer(tasks, backend, settings, objective_for(variant, weights))
    limit = VARIANTS[variant]
    previous = older = None
    results = []
    times = case["m31"]["time"]
    started = perf_counter()
    for frame, target in enumerate(case["targets"]):
        initial = case["native_q"][0] if previous is None else previous[0]
        dt = float(times[frame]-times[frame-1]) if frame else float(times[1]-times[0])
        result = optimizer.solve(
            initial, target, previous=previous, previous_previous=older, dt=dt,
            preserve_initial=frame == 0, numerical_robustness=config["numerical_robustness"],
            com_tolerance_m=limit, ablation_diagnostics=True,
        )
        results.append(result)
        older, previous = previous, (result.q.copy(), result.evaluation)
    generation = perf_counter()-started
    q27 = np.stack([row.q for row in results])
    np.testing.assert_array_equal(q27[0], case["native_q"][0])
    diag = {name: np.asarray([getattr(row, name) for row in results]) for name in
            ("status", "iterations", "converged", "optimization_success", "foot_feasible", "bounds_feasible")}
    diag["ablation_solver_com_feasible"] = np.array([row.com_constraint_feasible for row in results])
    diag.update({name: np.array([row.timings.get(name, 0.) for row in results])
                 for name in dict.fromkeys(key for row in results for key in row.timings)})
    diag.update(_history_arrays([row.history for row in results]))
    reference = build_reference(case["source"], case["m31"], q27,
                                _pose_arrays(results, NominalReference.from_model(backend.model)),
                                diag, backend.joint_names, backend.model, **config["validation"])
    reference.metadata.update(scenario=case["name"], generation_s=generation,
                              ablation_version="m3_4",
                              source_m2=str(case["source_path"]),
                              source_m31=str(Path(config["com_directory"])/f'{case["name"]}.npz'))
    reference.metadata.update({"optimization_weight_"+name: value
                               for name, value in asdict(optimizer.weights).items()})
    reference.metadata.update({"optimization_setting_"+name: value for name, value in asdict(settings).items()})
    apply_ablation_masks(reference, variant)
    return reference


def solve_experiments(args, config):
    from .backend import CuroboBackend
    from .optimization.ablation_analysis import AblationDynamics
    from .optimization.task_jacobians import GPUKinematicsTasks
    from .robot import RobanModel

    settings = OptimizerSettings(**config["settings"])
    weights = ObjectiveWeights(**config["weights"])
    robot = RobanModel()
    audit = AblationDynamics(robot)
    backend = CuroboBackend(robot, floating=True)
    try:
        tasks = GPUKinematicsTasks(backend, reuse_inputs=True)
        cases = [load_case(name, config, backend) for name in args.experiments]
        warm_target = cases[0]["targets"][0]
        for _ in range(3):
            tasks.evaluate(cases[0]["native_q"][0], warm_target.foot_position,
                           warm_target.foot_quaternion, warm_target.root_position, warm_target.root_quaternion)
        for variant in args.variants:
            for case in cases:
                path = args.output/f'{case["name"]}_{variant}.npz'
                if path.exists():
                    continue
                reference = run_sequence(tasks, backend, case, config, settings, weights, variant)
                audit.attach(reference)
                _atomic_npz(path, lambda staged: reference.save(staged, allow_failures=True))
                print(path.stem, dict(Counter(reference.diagnostics["status"])),
                      f'{reference.metadata["generation_s"]:.2f} s', flush=True)
    finally:
        backend.close()


def summarize_experiments(args):
    from .optimization.ablation_analysis import load_baseline, plot_case, plot_tradeoff, summarize, write_comparison

    rows = []
    for case in args.experiments:
        original = load_baseline(case, args.baseline)
        variants = {variant: MotionReference.load(args.output/f"{case}_{variant}.npz", allow_failures=True)
                    for variant in args.variants}
        rows.append(summarize(original))
        rows.extend(summarize(reference) for reference in variants.values())
        plot_case(args.output, case, variants, original)
    write_comparison(args.output, rows)
    plot_tradeoff(args.output, rows)


def _representative_frames(case, reference, variant):
    """覆盖初段数值失败及单步的准备终点、接触切换和最大 Root 偏差。"""
    time, diag = reference.time, reference.diagnostics
    failures = np.flatnonzero(~diag["optimization_success"] & (time > time[0]))
    frames = set(map(int, failures[:1]))
    physical_failures = np.flatnonzero(~diag["full_validation_success"] | ~diag["ablation_task_feasible"])
    frames.update(map(int, physical_failures[:1]))
    if case != "E0":
        lift, touch = (float(diag[key][0]) for key in ("step_lift_off_time", "step_touchdown_time"))
        prep = float(reference.metadata["pre_shift_duration_s"])
        anchors = [prep, (lift+touch)/2]
        if variant in ("A", "B", "C05", "C2", "C10"):
            anchors.extend([lift, touch])
            frames.add(int(np.argmax(diag["root_error_norm"])))
        frames.update(int(np.argmin(abs(time-value))) for value in anchors)
    elif not frames:
        frames.add(len(time)//2)
    return sorted(frames - {0})


def _geometric_bounds(experiments, config, robot):
    """在原节点评估紧跟踪时的全局保守横向界，正式参考仍使用原验收。"""
    from .optimization.ablation_bound import root_com_lateral_bound

    rows = []
    for name in experiments:
        source = MotionReference.load(Path(config["reference_directory"])/f"{EXPERIMENTS[name]}.npz")
        with np.load(Path(config["com_directory"])/f"{name}.npz", allow_pickle=False) as data:
            time = data["time"]
            prep = float(data["meta__pre_shift_duration_s"])
            swing_center = .5*(data["lift_off_time"][0]+data["touchdown_time"][0])
            for phase, requested_time in (("pre_shift_end", prep), ("single_support", swing_center)):
                frame = int(np.argmin(abs(time-requested_time)))
                original = int(data["baseline_source_index"][frame])
                for angle in (.01, config["validation"]["root_orientation_tolerance_rad"]):
                    bound = root_com_lateral_bound(
                        robot, data["root_position"][frame],
                        source.diagnostics["root_prior_quaternion"][original],
                        data["foot_position"][frame], data["foot_quaternion"][frame],
                        data["position"][frame], root_orientation_tolerance_rad=angle,
                        foot_position_tolerance_m=config["settings"]["foot_position_tolerance_m"],
                        foot_orientation_tolerance_rad=config["settings"]["foot_orientation_tolerance_rad"],
                    )
                    rows.append(dict(scenario=name, phase=phase, frame=frame, time_s=time[frame], **bound))
    return {"bound__"+key: np.asarray([row[key] for row in rows]) for key in rows[0]} if rows else {}


def precision_experiments(args, config):
    from .robot import RobanModel

    path = args.output/"numerics.npz"
    saved = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            saved = {key: data[key] for key in data.files}
    complete = set(zip(saved.get("frame__scenario", ()), saved.get("frame__variant", ())))
    bounded = set(saved.get("bound__scenario", ()))
    pending = {name: [variant for variant in args.variants if (name, variant) not in complete]
               for name in args.experiments}
    pending_bounds = [name for name in args.experiments if name != "E0" and name not in bounded]
    if not (pending_bounds or any(pending.values())):
        return
    bounds = _geometric_bounds(pending_bounds, config, RobanModel()) if pending_bounds else {}
    for key, rows in bounds.items():
        saved[key] = np.concatenate((saved[key], rows)) if key in saved else rows
    if any(pending.values()):
        _replay_precision(args, config, pending, saved)
    _atomic_npz(path, lambda staged: np.savez_compressed(staged, **saved))


def _replay_precision(args, config, pending, saved):
    """仅复算缺失的组别，并保持先前保存的帧索引。"""
    from .backend import CuroboBackend
    from .optimization.ablation_precision import (
        MJCFKinematicsTasks, compare_precision, diagnose_multistart, evaluate_history,
    )
    from .optimization.task_jacobians import GPUKinematicsTasks
    from .robot import RobanModel

    settings = OptimizerSettings(**config["settings"])
    weights = ObjectiveWeights(**config["weights"])
    backend = CuroboBackend(RobanModel(), floating=True)
    rows, seeds, seed_frames = [], [], []
    offset = len(saved.get("frame__scenario", ()))
    try:
        device = GPUKinematicsTasks(backend, reuse_inputs=True)
        precise = MJCFKinematicsTasks(backend.model, backend.joint_names)
        for name, variants in pending.items():
            if not variants:
                continue
            case = load_case(name, config, backend)
            references = {
                variant: MotionReference.load(args.output/f"{name}_{variant}.npz", allow_failures=True)
                for variant in set(variants) | {"A", "B"}
                if variant in variants or (args.output/f"{name}_{variant}.npz").exists()
            }
            for variant in variants:
                reference = references[variant]
                d = reference.diagnostics
                q = d["solver_joint_position"]
                selected = _representative_frames(name, reference, variant)
                weight = objective_for(variant, weights)
                cpu = _optimizer(precise, backend, settings, weight)
                gpu = _optimizer(device, backend, settings, weight)
                limit = VARIANTS[variant]
                other_variant = "A" if variant == "B" else "B"
                counterpart = (references[other_variant].diagnostics["solver_joint_position"]
                               if other_variant in references else None)
                for frame in selected:
                    target = case["targets"][frame]
                    prior_q = q[frame-1]
                    older_q = q[frame-2] if frame > 1 else None
                    dt = float(reference.time[frame]-reference.time[frame-1])
                    check = compare_precision(gpu, cpu, q[frame], target, prior_q=prior_q,
                                              older_q=older_q, dt=dt, com_limit_m=limit)
                    rows.append(dict(scenario=name, variant=variant, frame=frame,
                                     time_s=reference.time[frame], trajectory_status=d["status"][frame], **check))
                    previous, older = evaluate_history(cpu, prior_q, older_q, target)
                    contacts = (reference.left_contact[frame], reference.right_contact[frame])
                    multistart = diagnose_multistart(
                        cpu, q[frame], case["native_q"][frame], target,
                        previous=previous, previous_previous=older,
                        dt=dt, com_limit_m=limit, seed=frame, contacts=contacts,
                        counterpart=None if counterpart is None else counterpart[frame],
                    )
                    seeds.append(multistart)
                    seed_frames.extend([offset+len(rows)-1]*len(multistart["seed_kind"]))
                print("复算", name, variant, len(selected), "帧", flush=True)
    finally:
        backend.close()
    arrays = {"frame__"+key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    arrays.update({"seed__"+key: np.concatenate([row[key] for row in seeds]) for key in seeds[0]})
    arrays["seed__frame_row"] = np.asarray(seed_frames)
    for key, values in arrays.items():
        saved[key] = np.concatenate((saved[key], values)) if key in saved else values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m3_3.yaml"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/m3_3"))
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_4/ablation"))
    parser.add_argument("--experiments", nargs="+", choices=tuple(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--stage", choices=("solve", "summarize", "precision", "all"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = args.output.resolve()
    protected = [Path(config[key]).resolve() for key in ("reference_directory", "com_directory", "output_directory")]
    protected.append(args.baseline.resolve())
    if any(source in (output, *output.parents) for source in protected):
        parser.error("消融必须写入独立结果目录")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("solve", "all"):
        solve_experiments(args, config)
    if args.stage in ("summarize", "all"):
        summarize_experiments(args)
    if args.stage in ("precision", "all"):
        precision_experiments(args, config)


if __name__ == "__main__":
    main()
