"""双足高优先级等式下的零空间 Sequential QP；运动学与 QP 后端可替换。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .nullspace import decompose
from .qp_solver import solve_qp


@dataclass(frozen=True)
class ObjectiveWeights:
    """系数直接乘残差平方；长度用 m、角度用 rad、时间用 s。"""

    com: float = 100000.0
    root_xy: float = 100.0
    root_z: float = 2000.0
    root_orientation: float = 200.0
    posture: float = 0.1
    velocity: float = 0.002
    acceleration: float = 0.000002
    root_velocity: float = 0.02
    root_acceleration: float = 0.00002

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or min(vars(self).values()) < 0:
            raise ValueError("优化权重必须为非负有限数")


@dataclass(frozen=True)
class OptimizerSettings:
    """机器人真实限位由模型提供；此处单独列出数值及浮根工作域限制。"""

    maximum_iterations: int = 35
    trust_translation_m: float = 0.02
    trust_rotation_rad: float = 0.10
    trust_joint_rad: float = 0.12
    root_xy_bound_m: float = 0.20
    root_z_lower_m: float = -0.12
    root_z_upper_m: float = 0.01
    root_angle_bound_rad: float = 0.35
    foot_position_tolerance_m: float = 0.001
    foot_orientation_tolerance_rad: float = 0.01
    foot_restoration_position_m: float = 0.0000002
    foot_restoration_orientation_rad: float = 0.000002
    com_tolerance_m: float = 0.002
    damping: float = 0.00001
    rank_relative_tolerance: float = 0.000001
    rank_absolute_tolerance: float = 0.00000001
    step_tolerance: float = 0.00002
    line_search_steps: int = 9
    restoration_steps: int = 3
    damping_retries: int = 6
    maximum_damping: float = 1000.0
    projected_gradient_tolerance: float = 0.0001

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("优化设置必须有限")
        if min(self.maximum_iterations, self.line_search_steps) < 1 or self.damping <= 0:
            raise ValueError("迭代预算及正则必须为正")
        if min(self.trust_translation_m, self.trust_rotation_rad, self.trust_joint_rad) <= 0:
            raise ValueError("信赖域必须为正")


@dataclass(frozen=True)
class FrameTarget:
    foot_position: np.ndarray
    foot_quaternion: np.ndarray
    root_position: np.ndarray
    root_quaternion: np.ndarray
    com: np.ndarray
    posture: np.ndarray


@dataclass
class FrameResult:
    q: np.ndarray
    evaluation: object
    converged: bool
    foot_feasible: bool
    bounds_feasible: bool
    tracking_success: bool
    status: str
    iterations: int
    history: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    com_constraint_feasible: bool = True
    com_constraint_limit_m: float | None = None
    terminal_projected_gradient: float = np.nan
    geometry_feasible: bool = True

    @property
    def optimization_success(self):
        return (self.converged and self.foot_feasible and self.bounds_feasible
                and self.com_constraint_feasible and self.geometry_feasible)


class WholeBodyOptimizer:
    """在数值零空间中解真实约束 QP，每个候选都经非线性足任务复核。"""

    def __init__(self, tasks, joint_names, motor_names, lower, upper, velocity_limits,
                 settings=None, weights=None, *, free_root_xy=False, precise_descent=False):
        self.tasks = tasks
        self.names = list(joint_names)
        self.motor = np.array([self.names.index(name) for name in motor_names])
        self.translation = np.array([self.names.index("root_"+axis) for axis in "xyz"])
        self.rotation = np.array([self.names.index("root_"+axis) for axis in ("yaw", "pitch", "roll")])
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.velocity_limits = np.asarray(velocity_limits, float)
        self.settings = settings or OptimizerSettings()
        self.weights = weights or ObjectiveWeights()
        self.state_dtype = np.dtype(getattr(tasks, "state_dtype",
                                            getattr(tasks, "configuration_dtype", np.float32)))
        if self.state_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("FK 配置类型必须为 float32 或 float64")
        if precise_descent and self.state_dtype != np.float64:
            raise ValueError("精细下降判定要求双精度运动学")
        self.free_root_xy = free_root_xy
        self.precise_descent = precise_descent
        if len(self.names) != 27 or len(self.motor) != 21:
            raise ValueError("零空间优化要求具名 6 浮根 + 21 驱动关节")

    def bounds(self, target):
        """真实驱动限位和明确的浮根参考相对工作域分别构造，不伪装成硬件限制。"""
        lower, upper = self.lower.copy(), self.upper.copy()
        settings = self.settings
        if not self.free_root_xy:
            lower[self.translation[:2]] = target.root_position[:2]-settings.root_xy_bound_m
            upper[self.translation[:2]] = target.root_position[:2]+settings.root_xy_bound_m
        lower[self.translation[2]] = target.root_position[2]+settings.root_z_lower_m
        upper[self.translation[2]] = target.root_position[2]+settings.root_z_upper_m
        # 原转换 URDF 的虚拟旋转链是 yaw→pitch→roll；仅工作域使用其坐标。
        # 姿态目标及误差仍由 SO(3) 定义，不将 Euler 差当作旋转残差。
        angles = Rotation.from_quat(np.asarray(target.root_quaternion)[[1, 2, 3, 0]]).as_euler("ZYX")
        if self.free_root_xy:
            # 将步态连续偏航所在的等价角作为工作域中心，跨越 ±π 时保持相邻盒连续。
            angles[0] += 2*np.pi*np.round((target.posture[self.rotation[0]]-angles[0])/(2*np.pi))
        lower[self.rotation] = np.maximum(lower[self.rotation], angles-settings.root_angle_bound_rad)
        upper[self.rotation] = np.minimum(upper[self.rotation], angles+settings.root_angle_bound_rad)
        return lower, upper

    def _time_bounds(self, lower, upper, target, previous, previous_previous, dt):
        """将实际一阶速度界并入本帧位置盒。"""
        if previous is not None:
            anchor = previous[0][self.motor]
            lower[self.motor] = np.maximum(lower[self.motor], anchor-self.velocity_limits*dt)
            upper[self.motor] = np.minimum(upper[self.motor], anchor+self.velocity_limits*dt)
        return lower, upper

    def trajectory_bounds(self, target, previous, previous_previous, dt):
        """求解与末点投影共用的逐帧边界。"""
        return self._time_bounds(*self.bounds(target), target, previous, previous_previous, dt)

    def _canonical_configuration(self, q, target):
        """候选与 FK 使用相同的配置精度。"""
        return q.astype(self.state_dtype).astype(float)

    def _tracking_success(self, evaluation, target):
        return bool(np.linalg.norm(evaluation.com-target.com) <= self.settings.com_tolerance_m)

    def foot_feasible(self, evaluation):
        error = evaluation.foot_residual.reshape(2, 6)
        return bool(np.linalg.norm(error[:, :3], axis=1).max() <= self.settings.foot_position_tolerance_m
                    and np.linalg.norm(error[:, 3:], axis=1).max() <= self.settings.foot_orientation_tolerance_rad)

    def _foot_restored(self, evaluation):
        """内部恢复比验收容差更严，避免残留足误差使下一次等式修正与代价下降冲突。"""
        error = evaluation.foot_residual.reshape(2, 6)
        return bool(np.linalg.norm(error[:, :3], axis=1).max() <= self.settings.foot_restoration_position_m
                    and np.linalg.norm(error[:, 3:], axis=1).max() <= self.settings.foot_restoration_orientation_rad)

    def _evaluate(self, q, target, jacobians, timings, cache=None):
        key = (np.asarray(q, dtype=self.state_dtype).tobytes(), jacobians)
        if cache is not None:
            cached = cache.get(key)
            if cached is None and not jacobians:
                cached = cache.get((key[0], True))
            if cached is not None:
                timings["fk_cache_hits"] += 1
                return cached
        evaluation = self.tasks.evaluate(q, target.foot_position, target.foot_quaternion,
                                        target.root_position, target.root_quaternion,
                                        jacobians=jacobians)
        for name, value in evaluation.timings.items():
            timings[name] = timings.get(name, 0.0) + float(value)
        timings["fk_calls"] += 1
        if cache is not None:
            cache[key] = evaluation
        return evaluation

    def _cost(self, evaluation, q, target, previous, previous_previous, dt):
        """统一残差、Jacobian、平方系数；时序项使用实际 dt，全部为非负惩罚。"""
        w = self.weights
        residuals = [evaluation.com-target.com, evaluation.root_residual, q[self.motor]-target.posture[self.motor]]
        jacobians = [evaluation.com_jacobian, evaluation.root_jacobian, np.eye(27)[self.motor]]
        coefficients = [np.full(3, w.com), np.array([w.root_xy, w.root_xy, w.root_z,
                                                   w.root_orientation, w.root_orientation, w.root_orientation]),
                        np.full(len(self.motor), w.posture)]
        if previous is not None:
            pq, pe = previous
            residuals.extend([(q[self.motor]-pq[self.motor])/dt,
                              (evaluation.root_position-pe.root_position)/dt])
            root_jacobian = evaluation.root_jacobian
            jacobians.extend([np.eye(27)[self.motor]/dt, None if root_jacobian is None else root_jacobian[:3]/dt])
            coefficients.extend([np.full(21, w.velocity), np.full(3, w.root_velocity)])
            if previous_previous is not None:
                ppq, ppe = previous_previous
                residuals.extend([(q[self.motor]-2*pq[self.motor]+ppq[self.motor])/dt**2,
                                  (evaluation.root_position-2*pe.root_position+ppe.root_position)/dt**2])
                jacobians.extend([np.eye(27)[self.motor]/dt**2,
                                  None if root_jacobian is None else root_jacobian[:3]/dt**2])
                coefficients.extend([np.full(21, w.acceleration), np.full(3, w.root_acceleration)])
        residual, weight = np.concatenate(residuals), np.concatenate(coefficients)
        # 仅评估代价时，Jacobian 可为空；候选必须仍由真实 FK 计算残差。
        jacobian = None if any(j is None for j in jacobians) else np.vstack(jacobians)
        return float(0.5*np.sum(weight*residual**2)), residual, jacobian, weight

    def _reduced_qp(self, hessian, gradient, space, lower, upper, timings, com_linearization=None):
        """以球面的支撑半空间逐次收紧 QP，并检查最终的线性化范数。"""
        matrix = space.Z
        lo = lower-space.particular
        hi = upper-space.particular
        cut_count = 0
        linear_violation = 0.0
        if com_linearization is not None:
            start = perf_counter()
            residual, jacobian, radius = com_linearization
            intercept = residual+jacobian @ space.particular
            slope = jacobian @ space.Z
            norm = np.linalg.norm(intercept)
            if norm > 0.0:
                normal = intercept/norm
                matrix = np.vstack((matrix, normal @ slope))
                lo = np.r_[lo, -np.inf]
                hi = np.r_[hi, radius-normal @ intercept]
                cut_count = 1
            timings["qp_construction_s"] += perf_counter()-start
        while True:
            result = solve_qp(hessian, gradient, matrix, lo, hi)
            timings["qp_solve_s"] += result.solve_time_s
            timings["qp_iterations"] += result.iterations
            if not result.success or com_linearization is None:
                return result, cut_count, linear_violation
            linearized = intercept+slope @ result.solution
            norm = np.linalg.norm(linearized)
            linear_violation = max(0.0, float(norm-radius))
            # 线性子问题用 QP 原可行性公差，最终实际 CoM 范数另做无松弛验收。
            if linear_violation <= 1e-8:
                return result, cut_count, linear_violation
            if cut_count >= 24:
                result = replace(result, solution=None, success=False, status="com_cut_iteration_limit")
                return result, cut_count, linear_violation
            start = perf_counter()
            normal = linearized/norm
            matrix = np.vstack((matrix, normal @ slope))
            lo = np.r_[lo, -np.inf]
            hi = np.r_[hi, radius-normal @ intercept]
            cut_count += 1
            timings["qp_construction_s"] += perf_counter()-start

    def solve(self, initial, target, *, previous=None, previous_previous=None, dt=0.02,
              preserve_initial=False, trial_trace=None, numerical_robustness=False,
              com_tolerance_m=None, ablation_diagnostics=False):
        """保留最佳已接受结果；失败状态与候选配置共同返回，绝不伪造成功。"""
        started = perf_counter()
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("时序优化步长必须为正")
        if com_tolerance_m is not None:
            if not np.isfinite(com_tolerance_m) or com_tolerance_m <= 0:
                raise ValueError("CoM 硬约束半径必须为有限正数")
            if self.weights.com != 0.0:
                raise ValueError("CoM 硬约束模式要求显式移除 CoM 跟踪代价")
        working_radius = com_tolerance_m
        if working_radius is not None:
            # GPU 与独立原模型有亚微米 FK 差异，线搜索留出保守余量。
            margin = 5e-7 if self.state_dtype == np.float32 else 1e-9
            working_radius -= min(margin, working_radius/4)
        q = np.asarray(initial, float).copy()
        if q.shape != (27,) or not np.isfinite(q).all():
            raise ValueError("优化初态必须是有限的 27 DoF 配置")
        settings = self.settings
        lower, upper = self.bounds(target)
        original_lower, original_upper = lower.copy(), upper.copy()
        lower, upper = self._time_bounds(lower, upper, target, previous, previous_previous, dt)
        trust = np.full(27, settings.trust_joint_rad)
        trust[self.translation], trust[self.rotation] = settings.trust_translation_m, settings.trust_rotation_rad
        timings = dict(nullspace_s=0.0, qp_construction_s=0.0, qp_solve_s=0.0,
                       nonlinear_validation_s=0.0, qp_iterations=0.0,
                       fk_calls=0, fk_cache_hits=0, line_search_trials=0)
        history = []
        cache = {} if numerical_robustness else None

        def evaluate(candidate, jacobians):
            return self._evaluate(candidate, target, jacobians, timings, cache)

        def com_feasible(state):
            return (com_tolerance_m is None
                    or np.linalg.norm(state.com-target.com) <= com_tolerance_m)

        def com_work_feasible(state):
            return (working_radius is None
                    or np.linalg.norm(state.com-target.com) <= working_radius)

        def objective(state, position, restoring_com):
            value, residual, jacobian, weight = self._cost(
                state, position, target, previous, previous_previous, dt)
            if restoring_com:
                # 不可行初值先在足零空间内减小 CoM 误差，达到球内后才优化 Root。
                weight.fill(0.0)
                weight[:3] = ObjectiveWeights.com
                value = float(0.5*np.sum(weight*residual**2))
            return value, residual, jacobian, weight

        evaluation = evaluate(q, not preserve_initial or not numerical_robustness)
        initial_bounds = bool(np.all(q >= lower-1e-7) and np.all(q <= upper+1e-7))
        if preserve_initial:
            # 实际第一帧是边界条件；不能为了降低 Root 代价偷偷重置机器人的姿态。
            feasible = self.foot_feasible(evaluation)
            timings["frame_total_s"] = perf_counter()-started
            hard_feasible = com_feasible(evaluation)
            return FrameResult(q, evaluation, feasible and initial_bounds and hard_feasible, feasible, initial_bounds,
                               self._tracking_success(evaluation, target),
                               "initial_state_preserved" if feasible and initial_bounds and hard_feasible
                               else "initial_state_invalid", 0, history, timings, hard_feasible, com_tolerance_m)
        status, converged = "iteration_limit", False
        damping, rejected_in_row = settings.damping, 0
        force_com_restoration = False
        feasible_incumbent = None
        for iteration in range(settings.maximum_iterations):
            iteration_origin = q.copy()
            before_restoration = self._cost(evaluation, q, target, previous, previous_previous, dt)[0]
            if (com_tolerance_m is not None and com_feasible(evaluation)
                    and self.foot_feasible(evaluation)
                    and np.all(q >= lower-1e-7) and np.all(q <= upper+1e-7)):
                feasible_incumbent = q.copy(), evaluation
            restoration_norm = 0.0
            restoration_started = perf_counter()
            for _ in range(settings.restoration_steps):
                if self._foot_restored(evaluation):
                    break
                primary = decompose(evaluation.foot_jacobian, evaluation.foot_residual,
                                    rtol=settings.rank_relative_tolerance, atol=settings.rank_absolute_tolerance)
                if not primary.consistent:
                    break
                primary_lower = np.maximum(lower-q, iteration_origin-trust-q)
                primary_upper = np.minimum(upper-q, iteration_origin+trust-q)
                restore_qp = solve_qp(np.eye(primary.Z.shape[1]), primary.Z.T @ primary.particular,
                                      primary.Z, primary_lower-primary.particular, primary_upper-primary.particular)
                timings["qp_solve_s"] += restore_qp.solve_time_s
                timings["qp_iterations"] += restore_qp.iterations
                if not restore_qp.success:
                    break
                proposed = self._canonical_configuration(q+primary.particular+primary.Z @ restore_qp.solution, target)
                if np.any(proposed < lower-1e-7) or np.any(proposed > upper+1e-7):
                    break
                restored = evaluate(proposed, True)
                if np.linalg.norm(restored.foot_residual) >= np.linalg.norm(evaluation.foot_residual):
                    break
                # 足任务优先于次级损失：显式恢复接触/摆脚目标，不因次级代价上升而拒绝。
                restoration_norm += float(np.linalg.norm(proposed-q))
                q, evaluation = proposed, restored
            timings["nonlinear_validation_s"] += perf_counter()-restoration_started
            # 上一帧在球内仍可能偏离新的足目标，允许主任务修复后再进入球内。
            restoring_com = force_com_restoration or not com_work_feasible(evaluation)
            force_com_restoration = False
            cost, residual, jacobian, weight = objective(evaluation, q, restoring_com)
            restored_secondary_cost = (
                self._cost(evaluation, q, target, previous, previous_previous, dt)[0]
                if restoring_com else cost
            )
            mark = perf_counter()
            space = decompose(evaluation.foot_jacobian, evaluation.foot_residual,
                              rtol=settings.rank_relative_tolerance, atol=settings.rank_absolute_tolerance)
            timings["nullspace_s"] += perf_counter()-mark
            record = dict(iteration=iteration, objective=cost, com_error_m=float(np.linalg.norm(evaluation.com-target.com)),
                          foot_position_error_m=float(np.linalg.norm(evaluation.foot_residual.reshape(2, 6)[:, :3], axis=1).max()),
                          rank=space.rank, nullspace_dimension=space.Z.shape[1], condition=space.condition_number,
                          singular_values=space.singular_values.copy(), particular_residual=space.particular_residual,
                          nullspace_residual=space.nullspace_residual, accepted=restoration_norm > 0, alpha=0.0, step_norm=0.0,
                          qp_objective=np.nan, qp_residual=np.nan, qp_iterations=0,
                          damping=damping, predicted_decrease=np.nan, actual_decrease=np.nan,
                          model_ratio=np.nan, projected_gradient=np.nan,
                          primary_restoration_accepted=restoration_norm > 0,
                          primary_restoration_norm=restoration_norm,
                          primary_secondary_cost_change=restored_secondary_cost-before_restoration)
            history.append(record)
            if ablation_diagnostics or trial_trace is not None:
                record.update(cost_com=float(0.5*np.sum(weight[:3]*residual[:3]**2)),
                              cost_root=float(0.5*np.sum(weight[3:9]*residual[3:9]**2)),
                              cost_posture=float(0.5*np.sum(weight[9:30]*residual[9:30]**2)),
                              cost_temporal=float(0.5*np.sum(weight[30:]*residual[30:]**2)),
                              foot_residual_norm=float(np.linalg.norm(evaluation.foot_residual)),
                              active_original_lower=np.isclose(q, original_lower, rtol=0, atol=1e-7),
                              active_original_upper=np.isclose(q, original_upper, rtol=0, atol=1e-7),
                              active_lower=np.isclose(q, lower, rtol=0, atol=1e-7),
                              active_upper=np.isclose(q, upper, rtol=0, atol=1e-7),
                              armijo_required_decrease=np.nan)
            if not space.consistent:
                status = "linearized_feet_infeasible"
                break
            mark = perf_counter()
            gauss_newton = jacobian.T @ (weight[:, None]*jacobian)
            hessian = gauss_newton + damping*np.eye(27)
            gradient = jacobian.T @ (weight*residual)
            reduced_hessian = space.Z.T @ hessian @ space.Z
            # 数学 Hessian 对称，显式去掉矩阵乘法的舍入反对称部分。
            reduced_hessian = 0.5*(reduced_hessian+reduced_hessian.T)
            reduced_gradient = space.Z.T @ (hessian @ space.particular + gradient)
            step_lower = np.maximum(lower-q, iteration_origin-trust-q)
            step_upper = np.minimum(upper-q, iteration_origin+trust-q)
            timings["qp_construction_s"] += perf_counter()-mark
            com_linearization = None
            com_step_model = None
            if com_tolerance_m is not None:
                record["com_feasibility_phase"] = restoring_com
                record["com_work_radius_m"] = working_radius
                if not restoring_com:
                    com_linearization = (residual[:3], jacobian[:3], com_tolerance_m)
                    # 线性化再内缩少量，补偿回到足约束后的二阶变化。
                    inward = min(2.5e-7 if self.state_dtype == np.float32 else 1e-9, working_radius/4)
                    com_step_model = (*com_linearization[:2], working_radius-inward)
            result, cuts, violation = self._reduced_qp(
                reduced_hessian, reduced_gradient, space, step_lower, step_upper, timings, com_step_model)
            if com_step_model is not None and result.status.startswith("infeasible"):
                # 原物理球边界可能只剩一个点，不能把附加的数值余量当作不可行证据。
                result, retry_cuts, violation = self._reduced_qp(
                    reduced_hessian, reduced_gradient, space, step_lower, step_upper, timings, com_linearization)
                cuts += retry_cuts
            record.update(qp_objective=result.objective, qp_residual=result.primal_residual,
                          qp_iterations=result.iterations, qp_status=result.status)
            if com_tolerance_m is not None:
                record.update(com_cut_count=cuts, com_linear_violation_m=violation)
            if ablation_diagnostics or trial_trace is not None:
                record["hessian_condition"] = float(np.linalg.cond(reduced_hessian))
            if not result.success:
                status = "qp_"+result.status
                if com_linearization is not None and result.status.startswith("infeasible"):
                    force_com_restoration = True
                    continue
                break
            null_step = space.Z @ result.solution
            delta = space.particular+null_step
            record["step_norm"] = float(np.linalg.norm(delta))
            if (not restoring_com and np.max(np.abs(delta)) < settings.step_tolerance
                    and self.foot_feasible(evaluation)):
                # 大阻尼可能人为压小步长；用原目标的约束投影梯度另行判定驻点。
                stationarity, _, _ = self._reduced_qp(
                    np.eye(space.nullity), space.Z.T @ gradient, space, step_lower, step_upper,
                    timings, com_linearization)
                if stationarity.success:
                    record["projected_gradient"] = float(np.linalg.norm(space.Z @ stationarity.solution))
                    if record["projected_gradient"] <= settings.projected_gradient_tolerance:
                        converged, status = True, "converged_projected_gradient"
                        break
            accepted = False
            validation_started = perf_counter()
            probe_predictions = []
            precision_floor = (self._precision_floor(evaluation, q, residual, weight, dt,
                                                    previous is not None, previous_previous is not None)
                               if numerical_robustness else 0.0)
            minimum_decrease = (16*np.spacing(max(cost, np.finfo(float).tiny))
                                if self.precise_descent else 1e-10)
            for line in range(settings.line_search_steps):
                timings["line_search_trials"] += 1
                alpha = 0.5**line
                # 整步回溯保留盒约束的凸组合，且 alpha→0 时确实回到当前配置。
                candidate = q + (alpha*delta if numerical_robustness else space.particular+alpha*null_step)
                # 保存与 FK 后端评价相同的配置，防止亚量化步伪造下降。
                candidate = self._canonical_configuration(candidate, target)
                anchor = iteration_origin if numerical_robustness else q
                if (np.any(candidate < lower-1e-7) or np.any(candidate > upper+1e-7)
                        or (numerical_robustness and np.any(abs(candidate-anchor) > trust+1e-7))):
                    if trial_trace is not None:
                        trial_trace.append(dict(iteration=iteration, alpha=alpha, reason="bounds"))
                    continue
                candidate_evaluation = evaluate(candidate, False)
                trial_cost = (objective(candidate_evaluation, candidate, restoring_com)[0]
                              if trial_trace is not None else np.nan)
                # 大步的线性零空间不保证非线性足约束，必要时用最小范数足恢复。
                for _ in range(settings.restoration_steps):
                    if self._foot_restored(candidate_evaluation):
                        break
                    restore = evaluate(candidate, True)
                    restoration = decompose(restore.foot_jacobian, restore.foot_residual,
                                            rtol=settings.rank_relative_tolerance, atol=settings.rank_absolute_tolerance)
                    if not restoration.consistent:
                        break
                    correction = restoration.particular
                    if numerical_robustness:
                        # 活跃关节处使用受盒约束的最小范数恢复，避免特解单独越界。
                        lo = np.maximum(lower-candidate, anchor-trust-candidate)
                        hi = np.minimum(upper-candidate, anchor+trust-candidate)
                        restore_qp = solve_qp(np.eye(restoration.nullity), restoration.Z.T @ correction,
                                              restoration.Z, lo-correction, hi-correction)
                        timings["qp_solve_s"] += restore_qp.solve_time_s
                        timings["qp_iterations"] += restore_qp.iterations
                        if not restore_qp.success:
                            break
                        correction = correction+restoration.Z @ restore_qp.solution
                    proposed = self._canonical_configuration(candidate+correction, target)
                    if (np.any(proposed < lower-1e-7) or np.any(proposed > upper+1e-7)
                            or np.any(abs(proposed-anchor) > trust+1e-7)):
                        break
                    candidate = proposed
                    candidate_evaluation = evaluate(candidate, False)
                restored_ok = self._foot_restored(candidate_evaluation)
                trust_ok = bool(np.all(abs(candidate-anchor) <= trust+1e-7))
                com_ok = restoring_com or com_work_feasible(candidate_evaluation)
                if trial_trace is None and (not restored_ok or not trust_ok or not com_ok):
                    continue
                new_cost, new_residual, _, _ = objective(candidate_evaluation, candidate, restoring_com)
                # 对残差平方差作因式分解，避免两个接近的总代价相减掩盖末端下降。
                decrease = (float(0.5*np.dot(weight*(residual-new_residual), residual+new_residual))
                            if self.precise_descent else cost-new_cost)
                actual_step = candidate-q
                predicted = -float(gradient @ actual_step+0.5*actual_step @ gauss_newton @ actual_step)
                if numerical_robustness and restored_ok and trust_ok and com_ok:
                    probe_predictions.append((predicted, decrease))
                armijo = 1e-4*max(0.0, -float(gradient @ actual_step)) if numerical_robustness else 0.
                decreased = (decrease > max(minimum_decrease, armijo) if self.precise_descent
                             else new_cost < cost-max(minimum_decrease, armijo))
                improves = (decreased or not self.foot_feasible(evaluation)
                            or (restoring_com and not com_work_feasible(evaluation)
                                and com_work_feasible(candidate_evaluation)))
                if trial_trace is not None:
                    reason = ("foot_restore" if not restored_ok else "trust_region" if not trust_ok else
                              "com_constraint" if not com_ok else
                              "accepted" if improves else "no_decrease")
                    trial_trace.append(dict(iteration=iteration, alpha=alpha, reason=reason,
                                            predicted_decrease=predicted, actual_decrease=decrease,
                                            ratio=decrease/predicted if predicted > 0 else np.nan,
                                            pre_restoration_decrease=cost-trial_cost,
                                            foot_residual_norm=float(np.linalg.norm(candidate_evaluation.foot_residual)),
                                            float32_same_configuration=bool(np.array_equal(q, candidate))))
                if restored_ok and trust_ok and com_ok and improves:
                    q, evaluation = candidate, candidate_evaluation
                    record.update(accepted=True, alpha=alpha, objective_after=new_cost,
                                  predicted_decrease=predicted, actual_decrease=decrease,
                                  model_ratio=decrease/predicted if predicted > 0 else np.nan)
                    if ablation_diagnostics or trial_trace is not None:
                        record["armijo_required_decrease"] = max(minimum_decrease, armijo)
                    accepted = True
                    break
            timings["nonlinear_validation_s"] += perf_counter()-validation_started
            if not accepted:
                stationarity, _, _ = self._reduced_qp(
                    np.eye(space.nullity), space.Z.T @ gradient, space, step_lower, step_upper,
                    timings, com_linearization)
                if stationarity.success:
                    record["projected_gradient"] = float(np.linalg.norm(space.Z @ stationarity.solution))
                if (not restoring_com and self.foot_feasible(evaluation) and stationarity.success
                        and record["projected_gradient"] <= settings.projected_gradient_tolerance):
                    converged, status = True, "converged_projected_gradient"
                    break
                rejected_in_row += 1
                if numerical_robustness and probe_predictions:
                    record["precision_floor"] = precision_floor
                    record["maximum_probed_decrease"] = max(pair[1] for pair in probe_predictions)
                    record["maximum_probed_prediction"] = max(pair[0] for pair in probe_predictions)
                    indistinguishable = all(max(abs(actual), max(0., predicted)) <= precision_floor
                                            for predicted, actual in probe_predictions)
                    # 既试过原方向又试过一轮不同阻尼。停滞仍不通过严格收敛。
                    if (not restoring_com and rejected_in_row >= 2 and indistinguishable and self.foot_feasible(evaluation)
                            and np.all(q >= lower-1e-7) and np.all(q <= upper+1e-7)):
                        status = "feasible_stalled_numeric"
                        break
                if rejected_in_row > settings.damping_retries:
                    if restoring_com:
                        status = "com_tolerance_not_reached"
                    else:
                        status = ("feasible_nonstationary" if numerical_robustness and self.foot_feasible(evaluation)
                                  else "line_search_failed")
                    break
                # 不改变原目标或约束，仅令同一点的下一次局部 QP 更保守。
                damping = min(settings.maximum_damping, max(0.01, damping*10))
                status = "damping_retry"
                continue
            rejected_in_row = 0
            if record["alpha"] >= 0.5 and record["model_ratio"] > 0.5:
                damping = max(settings.damping, damping/3)
            evaluation = evaluate(q, True)
        if feasible_incumbent is not None and not (self.foot_feasible(evaluation) and com_feasible(evaluation)):
            # 若恢复在预算内失败，保留已知联合可行配置及原失败原因。
            q, evaluation = feasible_incumbent
            converged = False
            history[-1]["com_fallback_incumbent"] = True
        feasible = self.foot_feasible(evaluation)
        if not converged and len(history) >= settings.maximum_iterations:
            status = "iteration_limit"
        bounds_ok = bool(np.all(q >= lower-1e-7) and np.all(q <= upper+1e-7))
        terminal_projected_gradient = np.nan
        if ablation_diagnostics:
            # 即使达到迭代上限，也在实际返回点记录驻点残差。独立诊断不改终止状态。
            mark = perf_counter()
            terminal_space = decompose(evaluation.foot_jacobian, evaluation.foot_residual,
                                       rtol=settings.rank_relative_tolerance,
                                       atol=settings.rank_absolute_tolerance)
            timings["nullspace_s"] += perf_counter()-mark
            if terminal_space.consistent:
                restoring_com = not com_feasible(evaluation)
                _, residual, jacobian, weight = objective(evaluation, q, restoring_com)
                terminal_model = None
                if com_tolerance_m is not None and not restoring_com:
                    terminal_model = (residual[:3], jacobian[:3], com_tolerance_m)
                gradient = jacobian.T @ (weight*residual)
                projected, _, _ = self._reduced_qp(
                    np.eye(terminal_space.nullity), terminal_space.Z.T @ gradient, terminal_space,
                    np.maximum(lower-q, -trust), np.minimum(upper-q, trust), timings, terminal_model)
                if projected.success:
                    terminal_projected_gradient = float(np.linalg.norm(terminal_space.Z @ projected.solution))
            history[-1]["terminal_projected_gradient"] = terminal_projected_gradient
        timings["frame_total_s"] = perf_counter()-started
        return FrameResult(q, evaluation, converged, feasible, bounds_ok,
                           self._tracking_success(evaluation, target),
                           status, len(history), history, timings, com_feasible(evaluation), com_tolerance_m,
                           terminal_projected_gradient)

    def _precision_floor(self, evaluation, q, residual, weight, dt, has_previous, has_acceleration):
        """估计一个 ULP 对当前目标的量级，包含差分对位置舍入的放大。"""
        def ulp(value):
            return np.abs(np.spacing(np.asarray(value, dtype=self.state_dtype))).astype(float)

        q_ulp = ulp(q[self.motor])
        root_ulp = ulp(evaluation.root_position)
        angle_ulp = 2*float(ulp(evaluation.root_quaternion).max())
        error = [ulp(evaluation.com), root_ulp, np.full(3, angle_ulp), q_ulp]
        if has_previous:
            error += [q_ulp/dt, root_ulp/dt]
        if has_acceleration:
            error += [q_ulp/dt**2, root_ulp/dt**2]
        uncertainty = np.concatenate(error)
        resolution = float(np.sum(weight*(np.abs(residual)*uncertainty + 0.5*uncertainty**2)))
        return resolution if self.precise_descent else max(1e-10, resolution)
