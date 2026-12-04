"""在 M3.5 严格足零空间 SQP 中加入逐帧动作先验。"""

from dataclasses import dataclass

import numpy as np

from .m35_solver import M35Solver
from .whole_body_optimizer import FrameTarget, ObjectiveWeights, WholeBodyOptimizer


@dataclass(frozen=True)
class MotionPriorTarget(FrameTarget):
    """沿用具名 27 维配置，并按相同时间格给出后向速度及加速度。"""

    prior_velocity: np.ndarray
    prior_acceleration: np.ndarray


@dataclass(frozen=True)
class UpperBodySettings:
    """软模式约束相对源动作的位移、速度及加速度修正。"""

    mode: str = "preserve"
    posture_weight: float = 8.0
    velocity_weight: float = .01
    acceleration_weight: float = .00002
    maximum_deviation_rad: float = .12
    maximum_correction_velocity_rad_s: float = 1.5
    maximum_correction_acceleration_rad_s2: float = 12.

    def __post_init__(self):
        if self.mode not in ("preserve", "soft"):
            raise ValueError("上半身模式必须为 preserve 或 soft")
        weights = (self.posture_weight, self.velocity_weight, self.acceleration_weight)
        limits = (self.maximum_deviation_rad, self.maximum_correction_velocity_rad_s,
                  self.maximum_correction_acceleration_rad_s2)
        if not np.isfinite((*weights, *limits)).all() or min(weights) < 0 or min(limits) <= 0:
            raise ValueError("上半身惩罚必须有限且非负，修正上限必须有限且为正")


class _MotionPriorOptimizer(WholeBodyOptimizer):
    def __init__(self, *args, upper, upper_mask):
        super().__init__(*args, free_root_xy=True, precise_descent=True)
        self.upper_settings = upper
        self.upper_mask = np.asarray(upper_mask, dtype=bool)
        self.upper_indices = self.motor[self.upper_mask]

    def bounds(self, target):
        """Root 导向各维为软目标，硬盒只包含原关节与上半身约束。"""
        lower, upper = self.lower.copy(), self.upper.copy()
        joints = self.upper_indices
        width = self.upper_settings.maximum_deviation_rad if self.upper_settings.mode == "soft" else 0.
        lower[joints] = np.maximum(lower[joints], target.posture[joints]-width)
        upper[joints] = np.minimum(upper[joints], target.posture[joints]+width)
        return lower, upper

    def _time_bounds(self, lower, upper, target, previous, previous_previous, dt):
        lower, upper = super()._time_bounds(lower, upper, target, previous, previous_previous, dt)
        if self.upper_settings.mode == "preserve" or previous is None:
            return lower, upper
        joints = self.upper_indices
        config = self.upper_settings
        current = previous[0][joints]
        center = current + dt*target.prior_velocity[joints]
        radius = dt*config.maximum_correction_velocity_rad_s
        lower[joints] = np.maximum(lower[joints], center-radius)
        upper[joints] = np.minimum(upper[joints], center+radius)
        if previous_previous is not None:
            center = 2*current - previous_previous[0][joints] + dt**2*target.prior_acceleration[joints]
            radius = dt**2*config.maximum_correction_acceleration_rad_s2
            lower[joints] = np.maximum(lower[joints], center-radius)
            upper[joints] = np.minimum(upper[joints], center+radius)
        return lower, upper

    def _canonical_configuration(self, q, target):
        q = super()._canonical_configuration(q, target)
        if self.upper_settings.mode == "preserve":
            # 等式在 DAQP 中已经生效，只回写其求解舍入误差，使先验可以逐位比较。
            joints = self.upper_indices
            q[joints] = target.posture[joints]
        return q

    def _tracking_success(self, evaluation, target):
        # Root 为软目标，实际 CoM 仍由 FK 计算，但没有跟踪要求。
        return True

    def _cost(self, evaluation, q, target, previous, previous_previous, dt):
        _, residual, jacobian, weight = super()._cost(evaluation, q, target, previous, previous_previous, dt)
        config = self.upper_settings
        upper_weights = (config.posture_weight, config.velocity_weight, config.acceleration_weight)
        if config.mode == "preserve":
            upper_weights = (0., 0., 0.)
        weight[9:30][self.upper_mask] = upper_weights[0]
        # 按同一 dt 惩罚偏离原动作的时序修正，避免把原动作自身的速度降至零。
        for start, active, prior, coefficient in (
            (30, previous is not None, target.prior_velocity, upper_weights[1]),
            (54, previous_previous is not None and previous is not None, target.prior_acceleration, upper_weights[2]),
        ):
            if active:
                residual[start:start+21] -= prior[self.motor]
                residual[start+21:start+24] -= prior[self.translation]
                weight[start:start+21][self.upper_mask] = coefficient
        return float(0.5*np.sum(weight*residual**2)), residual, jacobian, weight


class M36Solver(M35Solver):
    """复用双精度恢复及末点复核，保留 Root 与时变动作先验。"""

    def __init__(self, model, settings=None, weights=None, joint_names=None, restart_count=2, *, upper=None):
        self.upper_settings = upper or UpperBodySettings()
        weights = weights or ObjectiveWeights(com=0.)
        if weights.com != 0.:
            raise ValueError("M3.6 的 CoM 跟踪权重必须为零")
        super().__init__(model, settings, weights, joint_names, restart_count)

    def _make_optimizer(self, model, lower, upper, settings, weights):
        upper_mask = np.array([not name.startswith("leg_") for name in model.joint_names], dtype=bool)
        self.upper_names = tuple(name for name, keep in zip(model.joint_names, upper_mask) if keep)
        self.upper_indices = np.array(self.tasks.motor)[upper_mask]
        return _MotionPriorOptimizer(self.tasks, self.names, model.joint_names, lower, upper, model.velocity_limits,
                                     settings, weights, upper=self.upper_settings, upper_mask=upper_mask)

    def _tracking_accepted(self, frame, target, check, orientation_tolerance_rad):
        if self.upper_settings.mode == "preserve":
            return np.array_equal(frame.q[self.upper_indices], target.posture[self.upper_indices])
        return True

    def _infeasible_bounds_status(self, target, lower, upper):
        if np.any(lower[self.upper_indices] > upper[self.upper_indices]):
            return "upper_prior_bounds_infeasible"
        return "trajectory_bounds_infeasible"

    def solve(self, initial, target, *, previous=None, previous_previous=None, dt=.02,
              contacts=(True, True), preserve_initial=False, alternate=None,
              orientation_tolerance_rad=.10, position_tolerance_m=.25):
        for values in (target.posture, target.prior_velocity, target.prior_acceleration):
            if np.shape(values) != (27,) or not np.isfinite(values).all():
                raise ValueError("动作先验的位置、速度及加速度必须是有限的具名 27 维向量")
        result, report = super().solve(initial, target, previous=previous, previous_previous=previous_previous,
                                       dt=dt, contacts=contacts, preserve_initial=preserve_initial,
                                       alternate=alternate, orientation_tolerance_rad=orientation_tolerance_rad)
        deviation = result.q[self.upper_indices]-target.posture[self.upper_indices]
        root_error = result.evaluation.root_residual
        exact = not np.any(deviation)
        if self.upper_settings.mode == "preserve" and not exact:
            result.bounds_feasible = False
            if preserve_initial and result.status in ("initial_state_preserved", "initial_state_invalid"):
                result.status = "upper_prior_initial_mismatch"
                report["raw_status"] = result.status
                report["first_status"] = result.status
                result.converged = False
            report["task_feasible"] = False
            report["strict_stationary"] = False
        velocity_error = acceleration_error = np.nan
        if previous is not None:
            joints = self.upper_indices
            velocity_error = float(np.max(abs((result.q[joints]-previous[0][joints])/dt-target.prior_velocity[joints])))
            if previous_previous is not None:
                acceleration_error = float(np.max(abs((result.q[joints]-2*previous[0][joints]+previous_previous[0][joints])/dt**2
                                                      -target.prior_acceleration[joints])))
        report.update(upper_prior_exact=exact, upper_deviation_max_rad=float(abs(deviation).max()),
                      upper_velocity_deviation_max_rad_s=velocity_error,
                      upper_acceleration_deviation_max_rad_s2=acceleration_error,
                      root_xy_error_m=float(np.linalg.norm(root_error[:2])),
                      root_z_error_m=abs(float(root_error[2])),
                      root_guide_feasible=bool(np.linalg.norm(root_error[:3]) <= position_tolerance_m
                                               and report["orientation_error_rad"] <= orientation_tolerance_rad))
        return result, report
