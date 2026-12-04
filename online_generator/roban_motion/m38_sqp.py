"""M3.8-A 的逐帧足零空间 CoM 软代价与基线修正诊断。"""

from dataclasses import dataclass, replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .m3_4 import _pose_arrays
from .m3_6 import _q27, _world_diagnostics
from .optimization.ablation_precision import _log_left_jacobian_inverse, _rotation
from .optimization.diagnostics import independent_diagnostics
from .optimization.m36_solver import M36Solver, MotionPriorTarget, _MotionPriorOptimizer
from .reference import continuous_quaternions, joint_derivatives


def cost_contract(variant, weights):
    """返回无量纲权重和原单位残差尺度；代价为 0.5*w*(r/s)^2。"""
    com_weight = {"A": 0., "B": .10, "C": .30}[variant]
    refine = variant != "A"
    terms = {
        "com_xy": (com_weight, .05, "m"),
        "root_guide_xy": (weights.root_xy*.10**2, .10, "m"),
        "root_guide_z": (weights.root_z*.05**2, .05, "m"),
        "root_guide_rotation": (weights.root_orientation*.20**2, .20, "rad"),
        "leg_prior": (weights.posture*.20**2, .20, "rad"),
        "reference_root_xyz": (.12 if refine else 0., .10, "m"),
        "reference_root_rotation": (.32 if refine else 0., .20, "rad"),
        "reference_leg": (.02 if refine else 0., .20, "rad"),
        "temporal_root_velocity": (weights.root_velocity*.25**2, .25, "m/s"),
        "temporal_rotation_velocity": (.001 if refine else 0., 1., "rad/s"),
        "temporal_leg_velocity": (weights.velocity, 1., "rad/s"),
        "temporal_root_acceleration": (weights.root_acceleration*2.**2, 2., "m/s^2"),
        "temporal_rotation_acceleration": (.000016 if refine else 0., 4., "rad/s^2"),
        "temporal_leg_acceleration": (weights.acceleration*4.**2, 4., "rad/s^2"),
    }
    return {name: dict(weight=weight, scale=scale, unit=unit) for name, (weight, scale, unit) in terms.items()}


@dataclass(frozen=True)
class _Target(MotionPriorTarget):
    baseline_root: np.ndarray
    baseline_orientation_inverse: object
    baseline_q: np.ndarray
    previous_correction: np.ndarray | None
    older_correction: np.ndarray | None


class _RefinementOptimizer(_MotionPriorOptimizer):
    """复用足恢复、零空间和限位，仅替换次级任务。"""

    def __init__(self, *args, contract, **kwargs):
        super().__init__(*args, **kwargs)
        self.contract = contract
        self.raw_weights = {
            key: value["weight"]/value["scale"]**2 for key, value in contract.items()
        }
        self.legs = self.motor[~self.upper_mask]
        self.leg_selector = np.eye(27)[self.legs]
        self.prior_selector = np.eye(27)[self.motor]
        self.prior_selector[self.upper_mask] = 0.

    def _correction(self, evaluation, q, target):
        orientation = (_rotation(evaluation.root_quaternion)*target.baseline_orientation_inverse).as_rotvec()
        return np.r_[evaluation.root_position-target.baseline_root, orientation,
                     q[self.legs]-target.baseline_q[self.legs]]

    def _terms(self, evaluation, q, target, dt):
        root_jac = evaluation.root_jacobian
        prior = q[self.motor]-target.posture[self.motor]
        prior[self.upper_mask] = 0.
        correction = self._correction(evaluation, q, target)
        correction_jac = None
        if root_jac is not None:
            # 从原 Root 导向残差的 Jacobian 恢复世界角速度映射，再构造对基线的 SO(3) 导数。
            angular = np.linalg.solve(_log_left_jacobian_inverse(evaluation.root_residual[3:]), root_jac[3:])
            correction_jac = np.vstack((root_jac[:3], _log_left_jacobian_inverse(correction[3:6]) @ angular,
                                        self.leg_selector))
        # 前 30 行沿用 SQP 内置监控的 CoM/Root/姿态块，CoM Z 行保留零权重。
        terms = [
            ("com_xy", (evaluation.com-target.com)[:2], None if root_jac is None else evaluation.com_jacobian[:2]),
            ("", (evaluation.com-target.com)[2:], None if root_jac is None else evaluation.com_jacobian[2:]),
            ("root_guide_xy", evaluation.root_residual[:2], None if root_jac is None else root_jac[:2]),
            ("root_guide_z", evaluation.root_residual[2:3], None if root_jac is None else root_jac[2:3]),
            ("root_guide_rotation", evaluation.root_residual[3:], None if root_jac is None else root_jac[3:]),
            ("leg_prior", prior, self.prior_selector),
        ]
        slices = (slice(3), slice(3, 6), slice(6, None))

        def extend(names, residual, jac):
            terms.extend((name, residual[group], None if jac is None else jac[group])
                         for name, group in zip(names, slices, strict=True))

        extend(("reference_root_xyz", "reference_root_rotation", "reference_leg"), correction, correction_jac)
        previous, older = target.previous_correction, target.older_correction
        if previous is not None:
            # 只正则化新修正的后向差分；前两帧求解结果固定，本帧没有跨帧联合变量。
            extend(("temporal_root_velocity", "temporal_rotation_velocity", "temporal_leg_velocity"),
                   (correction-previous)/dt, None if correction_jac is None else correction_jac/dt)
        if older is not None:
            extend(("temporal_root_acceleration", "temporal_rotation_acceleration", "temporal_leg_acceleration"),
                   (correction-2*previous+older)/dt**2, None if correction_jac is None else correction_jac/dt**2)
        return terms

    def _cost(self, evaluation, q, target, previous, previous_previous, dt):
        terms = self._terms(evaluation, q, target, dt)
        residual = np.concatenate([value for _, value, _ in terms])
        weight = np.concatenate([np.full(len(value), self.raw_weights.get(name, 0.))
                                 for name, value, _ in terms])
        jacobian = np.vstack([jac for _, _, jac in terms]) if evaluation.root_jacobian is not None else None
        return float(0.5*np.sum(weight*residual**2)), residual, jacobian, weight

    def _precision_floor(self, evaluation, q, residual, weight, dt, has_previous, has_acceleration):
        base = super()._precision_floor(evaluation, q, residual[:30], weight[:30], dt, False, False)
        # 新分块的舍入误差按物理量分开估计，并显式计入差分对舍入的放大。
        shift = np.r_[abs(np.spacing(evaluation.root_position)),
                      np.full(3, 2*abs(np.spacing(evaluation.root_quaternion)).max()),
                      abs(np.spacing(q[self.legs]))]
        errors = [shift]
        if has_previous:
            errors.append(shift/dt)
        if has_acceleration:
            errors.append(shift/dt**2)
        uncertainty = np.concatenate(errors)
        extra = np.sum(weight[30:]*(abs(residual[30:])*uncertainty + .5*uncertainty**2))
        return float(base+extra)


class _RefinementSolver(M36Solver):
    def __init__(self, model, settings, weights, upper, contract):
        if upper.mode != "preserve":
            raise ValueError("M3.8 要求精确保留上半身先验")
        self.contract = contract
        super().__init__(model, settings, weights, upper=upper)

    def _make_optimizer(self, model, lower, upper, settings, weights):
        upper_mask = np.array([not name.startswith("leg_") for name in model.joint_names], dtype=bool)
        self.upper_names = tuple(name for name, keep in zip(model.joint_names, upper_mask) if keep)
        self.upper_indices = np.asarray(self.tasks.motor)[upper_mask]
        return _RefinementOptimizer(self.tasks, self.names, model.joint_names, lower, upper, model.velocity_limits,
                                    settings, weights, upper=self.upper_settings, upper_mask=upper_mask,
                                    contract=self.contract)


def _guide(baseline, com_position):
    guide = np.asarray(com_position, dtype=float)
    if guide.ndim != 2 or guide.shape[0] != len(baseline.time) or guide.shape[1] not in (2, 3):
        raise ValueError("CoM 导向须是原 50 Hz 时间格上的完整 XY 或 XYZ 轨迹")
    if not np.isfinite(guide).all():
        raise ValueError("CoM 导向包含不可用节点")
    # CoM Z 不进入代价；保留实际基线高度避免把 LIPM 假定高度误当成全身跟踪目标。
    return np.column_stack((guide[:, :2], baseline.com_position[:, 2]))


def _store_costs(reference, contract, residuals):
    diagnostics = reference.diagnostics
    reference.metadata.update(
        cost_names=np.asarray(list(contract)),
        cost_weights=np.asarray([entry["weight"] for entry in contract.values()]),
        cost_scales=np.asarray([entry["scale"] for entry in contract.values()]),
        cost_units=np.asarray([entry["unit"] for entry in contract.values()]),
    )
    total = np.zeros(len(reference.time))
    for name, entry in contract.items():
        residual = np.asarray(residuals[name])
        weighted = .5*entry["weight"]*np.nansum((residual/entry["scale"])**2, axis=1)
        diagnostics[f"cost_{name}_residual"] = residual
        diagnostics[f"cost_{name}_weighted"] = weighted
        total += weighted
    diagnostics["cost_total"] = total


def record_baseline_costs(baseline, com_position, weights):
    """记录原 A 的目标口径；零权重项同时给出导向与基线修正残差。"""
    result = replace(baseline, metadata=dict(baseline.metadata), diagnostics=dict(baseline.diagnostics))
    diag = result.diagnostics
    guide = _guide(baseline, com_position)
    legs = np.char.startswith(np.asarray(baseline.metadata["joint_names"], dtype=str), "leg_")
    root_delta = result.root_position-diag["root_prior_position"]
    rotation_delta = (_rotation(result.root_quaternion)*_rotation(diag["root_prior_quaternion"]).inv()).as_rotvec()
    legs_delta = result.joint_position[:, legs]-diag["posture_prior"][:, legs]
    zeros_xyz, zeros_legs = np.zeros_like(root_delta), np.zeros_like(legs_delta)
    dt = float(result.time[1]-result.time[0])

    def backward(values, order):
        return np.vstack((np.full((order, values.shape[1]), np.nan), np.diff(values, n=order, axis=0)/dt**order))

    residuals = dict(
        com_xy=(result.com_position-guide)[:, :2],
        root_guide_xy=root_delta[:, :2], root_guide_z=root_delta[:, 2:3], root_guide_rotation=rotation_delta,
        leg_prior=legs_delta, reference_root_xyz=zeros_xyz, reference_root_rotation=zeros_xyz, reference_leg=zeros_legs,
        temporal_root_velocity=backward(root_delta, 1), temporal_rotation_velocity=backward(zeros_xyz, 1),
        temporal_leg_velocity=backward(legs_delta, 1), temporal_root_acceleration=backward(root_delta, 2),
        temporal_rotation_acceleration=backward(zeros_xyz, 2), temporal_leg_acceleration=backward(legs_delta, 2),
    )
    _store_costs(result, cost_contract("A", weights), residuals)
    result.metadata.update(m38_variant="A", m38_temporal_anchor="source_and_root_guide")
    return result


def refine_reference(baseline, com_position, model, *, variant, settings, weights, upper):
    """从完整 A 逐帧求解 B 或 C，重建基线原足目标上的运动参考。"""
    if variant not in ("B", "C"):
        raise ValueError("CoM 软代价实验只接受 B/C")
    guide = _guide(baseline, com_position)
    contract = cost_contract(variant, weights)
    solver = _RefinementSolver(model, settings, weights, upper, contract)
    optimizer = solver.optimizer
    diag = baseline.diagnostics
    time = baseline.time
    dt = float(time[1]-time[0])
    if not np.allclose(np.diff(time), dt, atol=1e-10, rtol=0):
        raise ValueError("M3.8 要求原等步长 50 Hz 网格")
    root, root_q, posture_prior = diag["root_prior_position"], diag["root_prior_quaternion"], diag["posture_prior"]
    posture = _q27(solver, root, root_q, posture_prior)
    prior_velocity = np.vstack((np.zeros(27), np.diff(posture, axis=0)/dt))
    prior_accel = np.vstack((np.zeros((2, 27)), np.diff(posture, n=2, axis=0)/dt**2))
    source_angles = np.asarray(list(baseline.metadata["solver_joint_names"]))
    index = [list(source_angles).index(name) for name in solver.names]
    baseline_q = diag["solver_joint_position"][:, index]
    baseline_orientations = _rotation(baseline.root_quaternion).inv()
    np.testing.assert_array_equal(posture[:, solver.upper_indices], baseline_q[:, solver.upper_indices])
    feet = np.stack((diag["left_target_position"], diag["right_target_position"]), axis=1)
    foot_quat = np.stack((diag["left_target_quaternion"], diag["right_target_quaternion"]), axis=1)
    links = np.stack([solver.raw.link_positions(feet[:, i], foot_quat[:, i], i) for i in range(2)], axis=1)
    contacts = np.column_stack((baseline.left_contact, baseline.right_contact))
    results, decisions, costs = [], [], []
    previous = older = previous_correction = older_correction = None
    started = perf_counter()
    for i in range(len(time)):
        target = _Target(links[i], foot_quat[i], root[i], root_q[i], guide[i],
                         posture[i], prior_velocity[i], prior_accel[i],
                         baseline.root_position[i], baseline_orientations[i], baseline_q[i],
                         previous_correction, older_correction)
        solution, decision = solver.solve(
            baseline_q[i], target, previous=previous, previous_previous=older, dt=dt,
            contacts=contacts[i], preserve_initial=i == 0, alternate=None if previous is None else previous[0],
        )
        terms = optimizer._terms(solution.evaluation, solution.q, target, dt)
        costs.append({name: value[~optimizer.upper_mask] if name == "leg_prior" else value
                      for name, value, _ in terms if name})
        results.append(solution)
        decisions.append(decision)
        older, previous = previous, (solution.q.copy(), solution.evaluation)
        older_correction, previous_correction = previous_correction, optimizer._correction(
            solution.evaluation, solution.q, target)
    elapsed = perf_counter()-started
    q27 = np.stack([solution.q for solution in results])
    np.testing.assert_array_equal(q27[0], baseline_q[0])
    pose = _pose_arrays(results, solver.raw)
    joints = q27[:, solver.tasks.motor]
    speed, _ = joint_derivatives(joints, time)
    diagnostics = {key: value for key, value in diag.items()
                   if not key.startswith(("history_", "solver_", "sqp_", "dy_", "cost_"))}
    diagnostics.pop("dynamics_feasible", None)
    diagnostics.update(solver_joint_position=q27, com_target=guide)
    diagnostics.update({key: np.asarray([getattr(row, key) for row in results]) for key in
                        ("status", "converged", "optimization_success", "iterations")})
    diagnostics.update({"sqp_"+key: np.asarray([row[key] for row in decisions]) for key in decisions[0]})
    metadata = {key: value for key, value in baseline.metadata.items() if not key.startswith(("dy_", "cost_"))}
    metadata.update(m38_variant=variant, m38_temporal_anchor="local_baseline_correction",
                    ablation_variant=variant, weight_com=optimizer.raw_weights["com_xy"], timing_sqp_s=elapsed,
                    solver_joint_names=solver.names, extended_schema_version="roban_com_refinement_m3_8")
    reference = replace(
        baseline, root_position=pose["root_position"], root_quaternion=continuous_quaternions(pose["root_quaternion"]),
        joint_position=joints, joint_velocity=speed, com_position=pose["com_position"],
        left_foot_position=pose["foot_position"][:, 0], right_foot_position=pose["foot_position"][:, 1],
        left_foot_quaternion=continuous_quaternions(pose["foot_quaternion"][:, 0]),
        right_foot_quaternion=continuous_quaternions(pose["foot_quaternion"][:, 1]),
        metadata=metadata, diagnostics=diagnostics,
    )
    independent_diagnostics(reference, model, motion_prior=True)
    started = perf_counter()
    source = SimpleNamespace(hand_position=diag["source_hand_position"], root_position=diag["source_root_position"],
                             root_quaternion=diag["source_root_quaternion"])
    _world_diagnostics(reference, source, model)
    metadata["timing_style_fk_s"] = perf_counter()-started
    diagnostics.update(kinematic_valid=diagnostics["full_validation_success"] & diagnostics["initial_alignment_ok"],
                       optimization_converged=diagnostics["converged"])
    residuals = {}
    for name in contract:
        sample = next(row[name] for row in costs if name in row)
        residuals[name] = np.stack([row.get(name, np.full_like(sample, np.nan)) for row in costs])
    _store_costs(reference, contract, residuals)
    np.testing.assert_allclose(diagnostics["cost_total"], diagnostics["sqp_cost"], atol=1e-10, rtol=1e-9)
    return reference
