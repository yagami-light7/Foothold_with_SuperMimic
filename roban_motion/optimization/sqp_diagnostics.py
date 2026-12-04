"""在固定的 M3.2 失败帧上重放旧版和改进版，保留逐次试步的数值证据。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from ..m3_2 import _history_arrays, _optimizer, load_case
from ..reference import MotionReference
from .whole_body_optimizer import ObjectiveWeights, OptimizerSettings


def _evaluate(tasks, q, target):
    return tasks.evaluate(q, target.foot_position, target.foot_quaternion,
                          target.root_position, target.root_quaternion, jacobians=False)


def _trial_arrays(histories):
    """缺失的数值保留 NaN，原因保留独立字符串数组。"""
    records = [(case, trial) for case, history in enumerate(histories) for trial in history]
    result = {"trial_case": np.array([case for case, _ in records])}
    for key in dict.fromkeys(key for _, trial in records for key in trial):
        result["trial_"+key] = np.asarray([trial.get(key, np.nan) for _, trial in records])
    return result


def _baseline_benchmark(config, backend, settings, weights):
    """在同一环境顺序重放旧实现，按整段统计 FK 和回溯调用。"""
    from .task_jacobians import GPUKinematicsTasks

    tasks = GPUKinematicsTasks(backend)
    optimizer = _optimizer(tasks, backend, settings, weights)
    summaries = []
    for name in ("E0", "E1", "E2"):
        case = load_case(name, config, backend)
        previous = older = None
        rows, statuses = [], []
        for frame, target in enumerate(case["targets"]):
            q = case["native_q"][0] if previous is None else previous[0]
            result = optimizer.solve(q, target, previous=previous, previous_previous=older,
                                     preserve_initial=frame == 0)
            older, previous = previous, (result.q, result.evaluation)
            rows.append(result.timings)
            statuses.append(result.status)
        aggregate = {key: sum(row[key] for row in rows) for key in
                     ("fk_calls", "line_search_trials", "frame_total_s")}
        aggregate.update(experiment=name, statuses=np.asarray(statuses))
        summaries.append(aggregate)
        print("旧版整段复跑", name, aggregate["frame_total_s"], dict(Counter(statuses)), flush=True)
    return {"legacy_full_"+key: np.array([row[key] for row in summaries])
            for key in summaries[0] if key != "statuses"} | {
                "legacy_full_status_"+row["experiment"]: row["statuses"] for row in summaries}


def run(config, output, baseline, backend, *, benchmark_baseline=False):
    from .task_jacobians import GPUKinematicsTasks

    settings = OptimizerSettings(**config["settings"])
    weights = ObjectiveWeights(**config["weights"])
    case_rows, histories, trials = [], [], []
    for robust in (False, True):
        tasks = GPUKinematicsTasks(backend, reuse_inputs=robust)
        optimizer = _optimizer(tasks, backend, settings, weights)
        for name in ("E0", "E1", "E2"):
            case = load_case(name, config, backend)
            old = MotionReference.load(baseline/f"{name}.npz", allow_failures=True)
            q = old.diagnostics["solver_joint_position"]
            failures = np.flatnonzero(old.diagnostics["status"] == "line_search_failed")
            anchors = (.04,) if name == "E0" else (old.time[failures[0]], .24, .82, 1.64, 2.78)
            selected = sorted({int(failures[np.argmin(abs(old.time[failures]-time))]) for time in anchors})

            def state(frame):
                return q[frame], _evaluate(tasks, q[frame], case["targets"][frame])

            for frame in selected:
                target = case["targets"][frame]
                previous = state(frame-1)
                older = state(frame-2) if frame > 1 else None
                trace = []
                result = optimizer.solve(previous[0], target, previous=previous,
                                         previous_previous=older, trial_trace=trace,
                                         numerical_robustness=robust)
                repeated = [_evaluate(tasks, result.q, target) for _ in range(3)]
                nominal_cost = optimizer._cost(repeated[0], result.q, target, previous, older, .02)[0]
                repeat_cost_delta = max(abs(optimizer._cost(item, result.q, target, previous, older, .02)[0]
                                            - nominal_cost) for item in repeated[1:])
                # 每次只移动根高度一个 float32 可表示单位，测量目标比较的离散尺度。
                adjacent = result.q.copy()
                z = optimizer.translation[2]
                adjacent[z] = np.nextafter(np.float32(adjacent[z]), np.float32(np.inf))
                neighbor = _evaluate(tasks, adjacent, target)
                adjacent_cost = optimizer._cost(neighbor, adjacent, target, previous, older, .02)[0]
                case_rows.append(dict(variant="improved" if robust else "legacy", experiment=name,
                                      frame=frame, time_s=old.time[frame], status=result.status,
                                      repeat_cost_delta=repeat_cost_delta, adjacent_z_cost_delta=adjacent_cost-nominal_cost,
                                      **result.timings))
                histories.append(result.history)
                trials.append(trace)
                print(name, frame, result.status, dict(Counter(row["reason"] for row in trace)), flush=True)
    arrays = {"case_"+key: np.array([row.get(key, np.nan) for row in case_rows]) for key in case_rows[0]}
    arrays.update(_history_arrays(histories, "case"))
    arrays.update(_trial_arrays(trials))
    if benchmark_baseline:
        arrays.update(_baseline_benchmark(config, backend, settings, weights))
    np.savez_compressed(output, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m3_3.yaml"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/m3_2"))
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_3/sqp/numerics.npz"))
    parser.add_argument("--benchmark-baseline", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.parent.resolve() == args.baseline.resolve():
        parser.error("诊断必须写入新的独立文件")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from ..backend import CuroboBackend
    from ..robot import RobanModel

    backend = CuroboBackend(RobanModel(), floating=True)
    try:
        run(yaml.safe_load(args.config.read_text()), args.output, args.baseline, backend,
            benchmark_baseline=args.benchmark_baseline)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
