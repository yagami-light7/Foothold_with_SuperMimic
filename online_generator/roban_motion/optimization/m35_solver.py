"""用原模型双精度求解 Foot、CoM 和躯干任务，并独立检查返回点。"""

from dataclasses import replace
from time import perf_counter

import numpy as np

from ..root import NominalReference
from .ablation_precision import MJCFKinematicsTasks, _position_bounds, precision_diagnostics
from .whole_body_optimizer import ObjectiveWeights, OptimizerSettings, WholeBodyOptimizer


class M35Solver:
    """Root XY 自由的全身 SQP。重试沿用同一时序历史及验收阈值。"""

    def __init__(self, model, settings=None, weights=None, joint_names=None, restart_count=2):
        if not isinstance(restart_count, (int, np.integer)) or restart_count < 0:
            raise ValueError("每帧重试次数须为非负整数")
        settings = settings or OptimizerSettings()
        weights = weights or ObjectiveWeights(root_xy=0.)
        if joint_names is None:
            joint_names = [f"root_{axis}" for axis in ("x", "y", "z", "yaw", "pitch", "roll")]
            joint_names.extend(model.joint_names)
        self.names = tuple(joint_names)
        self.tasks = MJCFKinematicsTasks(model, self.names)
        self.raw = NominalReference.from_model(model)
        self.restart_count = restart_count
        lower, upper = np.full(27, -np.inf), np.full(27, np.inf)
        lower[self.tasks.motor], upper[self.tasks.motor] = model.limits.T
        # 双精度恢复收紧内部等式，保持外部足、CoM、姿态和驻点阈值不变。
        precise = replace(settings,
                          foot_restoration_position_m=min(2e-12, settings.foot_restoration_position_m),
                          foot_restoration_orientation_rad=min(2e-11, settings.foot_restoration_orientation_rad))
        self.optimizer = self._make_optimizer(model, lower, upper, precise, weights)

    def _make_optimizer(self, model, lower, upper, settings, weights):
        if weights.root_xy != 0:
            raise ValueError("M3.5 不允许设置 Root XY 跟踪权重")
        return WholeBodyOptimizer(self.tasks, self.names, model.joint_names,
                                  lower, upper, model.velocity_limits, settings, weights,
                                  free_root_xy=True, precise_descent=True)

    def _tracking_accepted(self, frame, target, check, orientation_tolerance_rad):
        return frame.tracking_success and check["root_orientation_error_rad"] <= orientation_tolerance_rad

    def _infeasible_bounds_status(self, target, lower, upper):
        raise ValueError("关节位置与速度约束的交集为空")

    def _terminal_check(self, frame, target, previous, previous_previous, dt):
        return precision_diagnostics(self.optimizer, frame.q, target, previous=previous,
                                     previous_previous=previous_previous, dt=dt)

    def solve(self, initial, target, *, previous=None, previous_previous=None, dt=.02,
              contacts=(True, True), preserve_initial=False, alternate=None,
              orientation_tolerance_rad=.10):
        """由首状态或同一历史热启动，复算后选择一个实际求出的候选。"""
        started = perf_counter()
        optimizer = self.optimizer
        initial = np.asarray(initial, dtype=float)
        if (initial.shape != (27,) or not np.isfinite(initial).all() or not np.isfinite(dt)
                or dt <= 0):
            raise ValueError("全身优化需要有限的 27 维初态和正时间步")
        lower, upper = _position_bounds(optimizer, target, previous, dt, previous_previous)
        infeasible = self._infeasible_bounds_status(target, lower, upper) if np.any(lower > upper) else None
        target_soles = np.array([
            self.raw.sole_positions(target.foot_position[i], target.foot_quaternion[i], i) for i in range(2)
        ])

        def compute(seed, label):
            bounded = seed if preserve_initial or infeasible else np.clip(seed, lower, upper)
            frame = optimizer.solve(bounded, target, previous=previous,
                                    previous_previous=previous_previous, dt=dt,
                                    preserve_initial=preserve_initial or bool(infeasible), numerical_robustness=True,
                                    ablation_diagnostics=True)
            start_check = perf_counter()
            check = self._terminal_check(frame, target, previous, previous_previous, dt)
            frame.timings["terminal_check_s"] = perf_counter()-start_check
            start_geometry = perf_counter()
            depth, ground, geometry_ok = self.tasks.clearance(frame.q, contacts)
            frame.timings["terminal_geometry_s"] = perf_counter()-start_geometry
            soles = np.array([self.raw.sole_positions(check["foot_position"][i],
                                                      check["foot_quaternion"][i], i) for i in range(2)])
            foot_ok = check["foot_constraint"] and (np.linalg.norm(soles-target_soles, axis=1).max()
                                                     <= optimizer.settings.foot_position_tolerance_m)
            if infeasible:
                frame.converged = False
                frame.status = infeasible
            task = (foot_ok and check["box_constraint"] and geometry_ok
                    and self._tracking_accepted(frame, target, check, orientation_tolerance_rad))
            raw_status = frame.status
            # 固定首状态是边界条件，其余帧须由求解器和独立投影同时验证驻点。
            if frame.converged and not preserve_initial and not check["stationary"]:
                frame.converged = False
                frame.status = "terminal_projection_failed"
            frame.foot_feasible = bool(foot_ok)
            frame.bounds_feasible = check["box_constraint"]
            frame.geometry_feasible = geometry_ok
            frame.terminal_projected_gradient = check["projected_gradient"]
            return frame, dict(start=label, raw_status=raw_status, strict_stationary=bool(check["stationary"]),
                               projected_gradient=check["projected_gradient"], cost=check["cost"],
                               projection_status=check["projected_qp_status"],
                               box_margin=check["box_min_margin"], geometry_feasible=geometry_ok,
                               collision_depth_m=depth, minimum_sole_z_m=ground, task_feasible=bool(task),
                               com_error_m=check["com_error_m"],
                               orientation_error_rad=check["root_orientation_error_rad"])

        attempts = [compute(initial, "warm_start")]
        first, first_check = attempts[0]
        if not (preserve_initial or infeasible) and self.restart_count and not (first.optimization_success and first_check["task_feasible"]):
            seeds = []
            if first.status == "iteration_limit":
                seeds.append((first.q, "continue_iterate"))
            if previous is not None and previous_previous is not None:
                seeds.append((2*previous[0]-previous_previous[0], "extrapolated"))
            if alternate is not None:
                seeds.append((np.asarray(alternate, dtype=float), "alternate"))
            nominal = first.q.copy()
            nominal[optimizer.motor] = target.posture[optimizer.motor]
            seeds.append((nominal, "posture_seed"))
            tried = [np.clip(initial, lower, upper)]
            for seed, label in seeds:
                seed = np.clip(seed, lower, upper)
                if any(np.array_equal(seed, done) for done in tried):
                    continue
                tried.append(seed)
                attempts.append(compute(seed, label))
                candidate, check = attempts[-1]
                if len(attempts) > self.restart_count or (candidate.optimization_success and check["task_feasible"]):
                    break

        def key(candidate):
            frame, check = candidate
            physical = frame.foot_feasible and frame.bounds_feasible and frame.geometry_feasible
            return (not physical, not check["task_feasible"], not frame.optimization_success, check["cost"])

        frame, diagnostic = min(attempts, key=key)
        diagnostic.update(first_status=first_check["raw_status"], attempt_count=len(attempts),
                          total_iterations=sum(result.iterations for result, _ in attempts),
                          total_qp_iterations=sum(result.timings["qp_iterations"] for result, _ in attempts),
                          frame_total_s=perf_counter()-started)
        return frame, diagnostic


def replay_m34_b(config_path, baseline_dir, experiments):
    """使用相同初值与固定时序历史，比较旧、新迭代过程的浮点行为。"""
    from collections import Counter
    from types import SimpleNamespace

    import yaml

    from ..m3_2 import load_case
    from ..reference import MotionReference
    from ..robot import RobanModel
    from .ablation_precision import evaluate_history

    config = yaml.safe_load(config_path.read_text())
    settings = OptimizerSettings(**config["settings"])
    weights = ObjectiveWeights(**(config["weights"] | dict(root_xy=0., root_z=0., root_orientation=0.)))
    model = RobanModel()
    improved = M35Solver(model, settings, weights)
    legacy = WholeBodyOptimizer(improved.tasks, improved.names, model.joint_names,
                                improved.optimizer.lower, improved.optimizer.upper,
                                model.velocity_limits, settings, weights, free_root_xy=True)
    dt = .02
    print(f"M3.4 B 同任务回放 | 50 Hz | 原投影阈值 {settings.projected_gradient_tolerance:.0e}"
          f" | 每初值 {settings.maximum_iterations} 次迭代 | 最多 {improved.restart_count} 次重试")
    print("旧策略与新策略均使用原 MJCF float64、无 Root 跟踪代价，Root XY 自由。"
          "各帧共享归档上一帧初值及前两帧时序历史，首帧固定。")
    print("严格数值由真实终止与独立末点投影联合判定；物理任务另核足、关节、几何及 2 mm CoM。"
          "归档 GPU 状态按 M3.4 原口径列出。")

    def summarize(label, statuses, strict, task, ms):
        counts = "，".join(f"{status}={count}" for status, count in sorted(Counter(statuses).items()))
        kinematic = f"，物理任务 {task}/{len(statuses)}" if task is not None else ""
        print(f"  {label} | 严格数值 {strict}/{len(statuses)}{kinematic} | {counts}")
        print(f"    耗时平均/P95/最大 {np.mean(ms):.2f}/{np.percentile(ms, 95):.2f}/{np.max(ms):.2f} ms")

    backend = SimpleNamespace(model=model, joint_names=improved.names)
    for name in experiments:
        case = load_case(name, config, backend)
        historical = MotionReference.load(baseline_dir/f"{name}_B.npz", allow_failures=True)
        past = historical.diagnostics
        order = list(historical.metadata["solver_joint_names"])
        states = past["solver_joint_position"][:, [order.index(name) for name in improved.names]]
        np.testing.assert_array_equal(historical.time, case["m31"]["time"])
        np.testing.assert_array_equal(past["com_target"], case["m31"]["position"])
        np.testing.assert_array_equal(states[0], case["native_q"][0])
        old_statuses, new_statuses, first_statuses, old_ms, new_ms = [], [], [], [], []
        old_strict = new_strict = old_task = new_task = retried = 0
        for index, target in enumerate(case["targets"]):
            initial = states[max(0, index-1)]
            previous, older = evaluate_history(legacy, states[index-1] if index else None,
                                                states[index-2] if index > 1 else None, target)
            contacts = case["m31"]["contacts"][index]
            kwargs = dict(previous=previous, previous_previous=older, dt=dt)
            timer = perf_counter()
            old = legacy.solve(initial, target, preserve_initial=index == 0, numerical_robustness=True,
                               **kwargs)
            check = precision_diagnostics(legacy, old.q, target, **kwargs)
            _, _, geometry = improved.tasks.clearance(old.q, contacts)
            old_ms.append((perf_counter()-timer)*1000)
            old_stationary = old.converged and (index == 0 or check["stationary"])
            old_strict += old_stationary and old.optimization_success and geometry
            old_task += check["foot_constraint"] and check["box_constraint"] and geometry and old.tracking_success
            old_statuses.append("terminal_projection_failed" if old.converged and not old_stationary else old.status)

            new, diagnostic = improved.solve(initial, target, contacts=contacts, preserve_initial=index == 0,
                                             alternate=case["native_q"][index],
                                             orientation_tolerance_rad=np.inf, **kwargs)
            new_strict += new.optimization_success
            new_task += diagnostic["task_feasible"]
            retried += diagnostic["attempt_count"] > 1
            new_statuses.append(new.status)
            first_statuses.append(diagnostic["first_status"])
            new_ms.append(diagnostic["frame_total_s"]*1000)

        print(name, flush=True)
        summarize("归档 GPU", past["status"], int(past["optimization_success"].sum()),
                  None, past["frame_total_s"]*1000)
        summarize("旧 SQP · float64", old_statuses, old_strict, old_task, old_ms)
        summarize("新 SQP · float64", new_statuses, new_strict, new_task, new_ms)
        print(f"    新策略首次终止 {dict(sorted(Counter(first_statuses).items()))}，重试 {retried} 帧", flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    from ..m3_2 import EXPERIMENTS

    parser = ArgumentParser(description="在相同 M3.4 B 成本、初值与时序历史下回放旧、新 SQP，仅输出终端统计。")
    parser.add_argument("--config", type=Path, default=Path("configs/m3_3.yaml"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/m3_4/ablation"))
    parser.add_argument("--experiments", nargs="+", choices=tuple(EXPERIMENTS), default=list(EXPERIMENTS))
    arguments = parser.parse_args()
    replay_m34_b(arguments.config, arguments.baseline, arguments.experiments)
