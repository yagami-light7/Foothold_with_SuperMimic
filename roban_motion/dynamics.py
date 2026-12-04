"""在固定参考加速度下检查 Roban 的浮动基逆动力学与接触约束。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from .optimization.qp_solver import solve_qp
from .reference import MotionReference, joint_derivatives
from .support_geometry import convex_polygon, signed_polygon_margin


@dataclass(frozen=True)
class DynamicsSettings:
    """接触内近似、数值误差和运动学残差的独立验收设置。"""

    friction: float = 0.5
    sensitivity_friction: float = 1.0
    support_directions: int = 12
    dynamics_tolerance: float = 1e-5
    support_linear_speed_m_s: float = 0.005
    support_angular_speed_rad_s: float = 0.02
    support_linear_acceleration_m_s2: float = 0.2
    support_angular_acceleration_rad_s2: float = 1.0
    touchdown_speed_m_s: float = 0.005
    unloading_threshold_fraction: float = 0.05

    def __post_init__(self):
        if (
            not np.isfinite(list(vars(self).values())).all()
            or self.friction <= 0
            or self.sensitivity_friction < self.friction
            or self.support_directions < 4
            or min(value for name, value in vars(self).items() if name != "support_directions") <= 0
            or self.unloading_threshold_fraction >= 1
        ):
            raise ValueError("动力学设置的摩擦、触点数和残差阈值无效")


def support_samples(polygons, count):
    """从原凸包按等角方向选极值顶点，保持几何内近似及左右一致规则。"""
    angles = np.linspace(0.0, 2*np.pi, count, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    return tuple(np.asarray(polygon)[np.unique(np.argmax(polygon[:, :2] @ directions.T, axis=0))]
                 for polygon in polygons)


@dataclass(frozen=True)
class _ForceProblem:
    basis: np.ndarray
    contact_loading: np.ndarray
    wrenches: np.ndarray
    owner: np.ndarray
    points: tuple[np.ndarray, np.ndarray]
    polygons: tuple[np.ndarray, np.ndarray]
    origins: np.ndarray
    drive: np.ndarray
    root: np.ndarray
    effort: np.ndarray
    body_weight: float
    friction: float


def _force_problem(frame, polygons, samples, contact, drive, root, effort, body_weight, friction,
                   terrain_planes=None):
    """把平面触点摩擦金字塔映射到足原点扳手和全部广义坐标。"""
    rays = np.array([[friction, 0, 1], [-friction, 0, 1],
                     [0, friction, 1], [0, -friction, 1]], dtype=float)
    blocks, owners, point_sets, original, contributions = [], [], [], [], []
    for foot in range(2):
        origin = frame.sole_position[foot]
        rotation = frame.sole_rotation[foot]
        footprint = polygons[foot] @ rotation.T + origin
        points = samples[foot] @ rotation.T + origin
        # 支撑面在世界 z=0，保留实际足 XY 和点到实际 sole 原点的力臂。
        directions = rays
        if terrain_planes is None:
            points[:, 2] = 0.0
        else:
            height, normal = terrain_planes[foot]
            points[:, 2] = height-((points[:, :2]-origin[:2]) @ normal[:2])/normal[2]
            tangent = rotation[:, 0]-normal*(normal @ rotation[:, 0])
            tangent /= np.linalg.norm(tangent)
            directions = rays @ np.stack((tangent, np.cross(normal, tangent), normal))
        point_sets.append(points)
        original.append(footprint[:, :2])
        if not contact[foot]:
            continue
        count = len(points)
        moments = np.cross((points-origin)[:, None, :], directions[None])
        vectors = np.concatenate((np.tile(directions[None], (count, 1, 1)), moments), axis=-1).reshape(-1, 6).T
        vectors *= body_weight
        blocks.append(frame.jacobian[foot].T @ vectors)
        contributions.append(vectors)
        owners.extend([foot]*vectors.shape[1])
    if not blocks:
        raise ValueError("参考不允许双脚同时飞行")
    owners = np.asarray(owners, dtype=int)
    loading = np.array([owners == foot for foot in range(2)], dtype=float)
    return _ForceProblem(np.concatenate(blocks, axis=1), loading, np.concatenate(contributions, axis=1), owners,
                         tuple(point_sets), tuple(original), frame.sole_position, drive, root, effort, body_weight,
                         friction)


def _strict(problem, rhs, *, target_fraction=None, enforce_effort=True):
    """用驱动行消去力矩，保留六个浮根等式并约束每个实际驱动力矩。"""
    build = perf_counter()
    count = problem.basis.shape[1]
    scales = problem.body_weight * np.array([1.0]*3+[0.25]*3)
    base = problem.basis[problem.root] / scales[:, None]
    required = rhs[problem.root] / scales
    motor = problem.basis[problem.drive] / problem.effort[:, None]
    demand = rhs[problem.drive] / problem.effort
    identity = np.eye(count)
    if enforce_effort:
        matrix = np.vstack((base, motor, identity))
        lower = np.r_[required, demand-1, np.zeros(count)]
        upper = np.r_[required, demand+1, np.full(count, np.inf)]
    else:
        matrix = np.vstack((base, identity))
        lower = np.r_[required, np.zeros(count)]
        upper = np.r_[required, np.full(count, np.inf)]
    # 归一化驱动力矩和接触射线的正平方和保证严格凸性。
    hessian = motor.T @ motor / len(problem.drive) + identity*0.001
    gradient = -motor.T @ demand / len(problem.drive)
    if target_fraction is not None:
        loading = problem.contact_loading
        desired = target_fraction * required[2]
        hessian += 30*(loading.T @ loading)
        gradient -= 30*(loading.T @ desired)
    build_s = perf_counter()-build
    result = solve_qp((hessian+hessian.T)*0.5, gradient, matrix, lower, upper, primal_tolerance=1e-9)
    return result, build_s


def _minimum_loading(problem, rhs, foot):
    """保留同一可行域，用线性规划精确最小化未来摆动脚法向载荷。"""
    started = perf_counter()
    scales = problem.body_weight * np.array([1.0]*3+[0.25]*3)
    base = problem.basis[problem.root] / scales[:, None]
    required = rhs[problem.root] / scales
    motor = problem.basis[problem.drive] / problem.effort[:, None]
    demand = rhs[problem.drive] / problem.effort
    result = linprog(problem.contact_loading[foot], A_ub=np.vstack((motor, -motor)),
                     b_ub=np.r_[demand+1, 1-demand], A_eq=base, b_eq=required, method="highs-ds",
                     options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    elapsed = perf_counter()-started
    if result.success and np.all(result.x >= -1e-9):
        return result.x, "optimal", elapsed
    return None, f"highs_status_{result.status}", elapsed


def _slack_diagnostic(problem, rhs):
    """只在硬等式未求解时最小化归一化平衡残差，仍严格满足力矩和射线约束。"""
    build = perf_counter()
    count = problem.basis.shape[1]
    # 令电机变量为实际力矩除以各自限幅，射线变量为力除以体重。
    motor = np.zeros((len(rhs), len(problem.drive)))
    motor[problem.drive, np.arange(len(problem.drive))] = problem.effort
    basis = np.column_stack((problem.basis, motor))
    scale = np.empty_like(rhs)
    scale[problem.root] = problem.body_weight*np.array([1.0]*3+[0.25]*3)
    scale[problem.drive] = problem.effort
    mapping, demand = basis/scale[:, None], rhs/scale
    identity = np.eye(basis.shape[1])
    # 微小二次正则只消除退化。残差不能用于正式可行性掩码。
    hessian = mapping.T @ mapping + 1e-8*identity
    gradient = -mapping.T @ demand
    lower = np.r_[np.zeros(count), -np.ones(len(problem.drive))]
    upper = np.r_[np.full(count, np.inf), np.ones(len(problem.drive))]
    build_s = perf_counter()-build
    result = solve_qp((hessian+hessian.T)*0.5, gradient, identity, lower, upper, primal_tolerance=1e-9)
    if result.success:
        residual = basis @ result.solution-rhs
        return result, residual, float(np.linalg.norm(residual/scale)), build_s
    return result, np.full_like(rhs, np.nan), np.nan, build_s


def required_floor_wrench(frame, root_indices, first):
    """从浮动基平衡求所需净扳手，力矩参考点取支撑脚原点正下方的地面。"""
    origin = frame.sole_position[first]
    wrench = np.linalg.solve(frame.jacobian[first].T[root_indices], frame.rhs[root_indices])
    ground_origin = np.array([origin[0], origin[1], 0.])
    moment = wrench[3:] + np.cross(origin-ground_origin, wrench[:3])
    return ground_origin, wrench[:3], moment


def _failure_reason(problem, frame, strict):
    """先检查可证必要条件，再用无力矩上限的根平衡分辨驱动限制。"""
    if not strict.status.startswith("infeasible"):
        return "strict_solver_"+strict.status, 0.0, 0.0, 0
    rhs = frame.rhs
    first = int(problem.owner[0])
    origin, force, torque = required_floor_wrench(frame, problem.root, first)
    load = force[2]
    if load < -1e-5:
        return "negative_normal_force", 0.0, 0.0, 0
    if abs(force[0])+abs(force[1]) > problem.friction*load+1e-5:
        return "aggregate_friction_limit", 0.0, 0.0, 0
    if load > 1e-5:
        cop = origin[:2]+np.array([-torque[1], torque[0]])/load
        active_points = np.concatenate([problem.points[i][:, :2] for i in np.unique(problem.owner)])
        if signed_polygon_margin(active_points, cop) < -1e-7:
            return "aggregate_cop_outside", 0.0, 0.0, 0
    result, construction = _strict(problem, rhs, enforce_effort=False)
    if result.success:
        reason = "actuator_effort_limit"
    elif result.status == "infeasible":
        reason = "coupled_contact_wrench_limit"
    else:
        reason = "root_cone_solver_"+result.status
    return reason, construction, result.solve_time_s, result.iterations


def _force_metrics(problem, rays, rhs):
    """重算原 27 行等式、力矩裕度以及每只脚 CoP 和摩擦比。"""
    generalized_contact = problem.basis @ rays
    torque = rhs[problem.drive]-generalized_contact[problem.drive]
    residual = generalized_contact-rhs
    residual[problem.drive] += torque
    wrench = np.zeros((2, 6))
    cop, margin = np.full((2, 2), np.nan), np.full(2, np.nan)
    inner_margin = np.full(2, np.nan)
    friction = np.full(2, np.nan)
    for foot in range(2):
        selected = problem.owner == foot
        if not np.any(selected):
            continue
        wrench[foot] = problem.wrenches[:, selected] @ rays[selected]
        # 按单点切向合力计算实际金字塔利用率，避免双脚间抵消掩盖摩擦消耗。
        point_forces = (problem.wrenches[:3, selected]*rays[selected]).reshape(3, -1, 4).sum(axis=2)
        normal = point_forces[2]
        loaded = normal > 1e-6
        if not np.any(loaded):
            continue
        friction[foot] = np.max(np.sum(abs(point_forces[:2, loaded]), axis=0)/(problem.friction*normal[loaded]))
        cop[foot] = (normal @ problem.points[foot][:, :2]) / normal.sum()
        margin[foot] = signed_polygon_margin(problem.polygons[foot], cop[foot])
        inner_margin[foot] = signed_polygon_margin(problem.points[foot][:, :2], cop[foot])
    return dict(torque_nm=torque, torque_margin_nm=problem.effort-abs(torque), contact_wrench=wrench,
                normal_force_n=wrench[:, 2], cop_xy_m=cop, cop_margin_m=margin, inner_cop_margin_m=inner_margin,
                friction_utilization=friction, dynamics_residual=residual,
                root_force_residual_n=np.linalg.norm(residual[problem.root[:3]]),
                root_moment_residual_nm=np.linalg.norm(residual[problem.root[3:]]))


def _satisfies_dynamics(metrics, tolerance):
    return bool(np.max(abs(metrics["dynamics_residual"])) <= tolerance
                and np.min(metrics["torque_margin_nm"]) >= -tolerance)


def solve_frame(frame, polygons, samples, contact, drive, root, effort, body_weight,
                settings, *, target_fraction=None, future_swing=None, sensitivity_frame=None,
                acceleration=None):
    """先求严格力解，再独立检查可选卸载目标、导数/摩擦敏感性和失败残差。"""
    start = perf_counter()
    problem = _force_problem(frame, polygons, samples, contact, drive, root, effort, body_weight, settings.friction)
    build_s = perf_counter()-start
    strict, duration = _strict(problem, frame.rhs)
    build_s += duration
    solve_s, iterations = strict.solve_time_s, strict.iterations
    metrics = dict(torque_nm=np.full(len(effort), np.nan), torque_margin_nm=np.full(len(effort), np.nan),
                   contact_wrench=np.full((2, 6), np.nan), normal_force_n=np.full(2, np.nan),
                   cop_xy_m=np.full((2, 2), np.nan), cop_margin_m=np.full(2, np.nan),
                   inner_cop_margin_m=np.full(2, np.nan), friction_utilization=np.full(2, np.nan),
                   dynamics_residual=np.full(len(frame.rhs), np.nan), root_force_residual_n=np.nan,
                   root_moment_residual_nm=np.nan)
    if strict.success:
        metrics = _force_metrics(problem, strict.solution, frame.rhs)
    feasible = strict.success and _satisfies_dynamics(metrics, settings.dynamics_tolerance)
    reason = "feasible"
    slack_status = "not_required"
    slack_residual = np.full_like(frame.rhs, np.nan)
    slack_scaled_norm = np.nan
    friction_recovered = False
    root_acceleration_recovered = False
    joint_acceleration_recovered = False
    if not feasible:
        reason, setup, elapsed, count = _failure_reason(problem, frame, strict)
        build_s += setup
        solve_s += elapsed
        iterations += count
        result, slack_residual, slack_scaled_norm, setup = _slack_diagnostic(problem, frame.rhs)
        build_s += setup
        solve_s += result.solve_time_s
        iterations += result.iterations
        slack_status = result.status
        if settings.sensitivity_friction > settings.friction:
            start = perf_counter()
            wider = _force_problem(frame, polygons, samples, contact, drive, root, effort,
                                   body_weight, settings.sensitivity_friction)
            build_s += perf_counter()-start
            result, setup = _strict(wider, frame.rhs)
            build_s += setup
            solve_s += result.solve_time_s
            iterations += result.iterations
            friction_recovered = result.success and _satisfies_dynamics(
                _force_metrics(wider, result.solution, frame.rhs), settings.dynamics_tolerance)
        if acceleration is not None:
            # 反事实分解仅定位需求来源，去掉的加速度不会写入原参考或正式判据。
            recovered = []
            for indices in (root, drive):
                counterfactual = frame.rhs - frame.mass_matrix[:, indices] @ acceleration[indices]
                result, setup = _strict(problem, counterfactual)
                build_s += setup
                solve_s += result.solve_time_s
                iterations += result.iterations
                recovered.append(result.success and _satisfies_dynamics(
                    _force_metrics(problem, result.solution, counterfactual), settings.dynamics_tolerance))
            root_acceleration_recovered, joint_acceleration_recovered = recovered

    preferred_force = np.full(2, np.nan)
    minimum_swing_load = np.nan
    minimum_loading_status = "not_required"
    lp_solve_s = 0.0
    if feasible and target_fraction is not None:
        result, setup = _strict(problem, frame.rhs, target_fraction=target_fraction)
        build_s += setup
        solve_s += result.solve_time_s
        iterations += result.iterations
        if result.success:
            chosen = _force_metrics(problem, result.solution, frame.rhs)
            if _satisfies_dynamics(chosen, settings.dynamics_tolerance):
                preferred_force = chosen["normal_force_n"]
        if future_swing is not None:
            rays, minimum_loading_status, lp_solve_s = _minimum_loading(problem, frame.rhs, future_swing)
            if rays is not None:
                chosen = _force_metrics(problem, rays, frame.rhs)
                if _satisfies_dynamics(chosen, settings.dynamics_tolerance):
                    minimum_swing_load = max(0.0, float(chosen["normal_force_n"][future_swing]))
                else:
                    minimum_loading_status = "mass_balance_verification_failed"

    sensitivity_feasible = False
    sensitivity_delta = np.nan
    if sensitivity_frame is not None:
        sensitivity_delta = np.linalg.norm(sensitivity_frame.rhs-frame.rhs)
        result, setup = _strict(problem, sensitivity_frame.rhs)
        build_s += setup
        solve_s += result.solve_time_s
        iterations += result.iterations
        sensitivity_feasible = result.success and _satisfies_dynamics(
            _force_metrics(problem, result.solution, sensitivity_frame.rhs), settings.dynamics_tolerance)
    return dict(**metrics, qp_feasible=feasible, strict_status=strict.status, failure_reason=reason,
                slack_status=slack_status, slack_residual=slack_residual, slack_scaled_norm=slack_scaled_norm,
                friction_sensitivity_recovered=friction_recovered,
                omit_root_acceleration_recovered=root_acceleration_recovered,
                omit_joint_acceleration_recovered=joint_acceleration_recovered,
                preferred_normal_force_n=preferred_force,
                minimum_swing_load_n=minimum_swing_load, minimum_loading_status=minimum_loading_status,
                loading_lp_s=lp_solve_s, sensitivity_feasible=sensitivity_feasible,
                sensitivity_available=sensitivity_frame is not None, sensitivity_rhs_difference=sensitivity_delta,
                qp_construction_s=build_s, qp_solve_s=solve_s, qp_iterations=iterations)


def aligned_baseline(source, plan):
    """原 M2 只在等时准备前缀保持首帧，之后沿原源索引读取。"""
    index = np.asarray(plan["baseline_source_index"], dtype=int)
    if (np.any(index < 0) or np.any(index >= len(source.time))
            or not np.array_equal(source.time[index], plan["baseline_source_time"])):
        raise ValueError("M2 索引和 M3.1 等时映射不一致")
    arrays = {item.name: np.asarray(getattr(source, item.name))[index].copy()
              for item in fields(source) if item.name not in ("time", "metadata", "diagnostics")}
    arrays["joint_velocity"], _ = joint_derivatives(arrays["joint_position"], plan["time"])
    reference = replace(source, time=plan["time"].copy(), **arrays, metadata=dict(source.metadata), diagnostics={
        "step_lift_off_time": plan["lift_off_time"].copy(),
        "step_touchdown_time": plan["touchdown_time"].copy(),
        "step_foot_id": plan["swing_foot"].copy(),
        "ik_success": np.asarray(source.diagnostics["ik_success"])[index].copy(),
    })
    _check_alignment(reference, plan)
    return reference


def _check_alignment(reference, plan):
    """动力学比较使用同一原计划时间和双足接触/权重，不重建事件。"""
    contact = np.column_stack((reference.left_contact, reference.right_contact))
    weights = np.column_stack((reference.left_support_weight, reference.right_support_weight))
    pairs = [(reference.time, plan["time"]), (contact, plan["contacts"]), (weights, plan["support_weight"])]
    for source, target in (("step_lift_off_time", "lift_off_time"), ("step_touchdown_time", "touchdown_time"),
                           ("step_foot_id", "swing_foot")):
        pairs.append((reference.diagnostics[source], plan[target]))
    if not all(np.array_equal(left, right) for left, right in pairs):
        raise ValueError("参考未严格对齐原 M3.1 时间、接触、权重或事件")


def audit_newton_model(dynamics, newton_config, measured_baseline):
    """读取实际旧 Newton 配置/800 Hz 结果，核对同源资产、重力与驱动限幅。"""
    from roban_newton_validation.contract import RobanContract

    started = perf_counter()
    contract = RobanContract(newton_config)
    if contract.mjcf != dynamics.robot.mjcf or contract.urdf != dynamics.robot.urdf:
        raise ValueError("逆动力学和 Newton 不是同一原 MJCF/URDF")
    effort = np.array([contract.parameters[name]["effort"] for name in dynamics.joint_names])
    with np.load(measured_baseline, allow_pickle=False) as data:
        names = list(data["joint_names"].astype(str))
        if set(names) != set(dynamics.joint_names) or data["mode"].item() != "B2":
            raise ValueError("力矩审计须使用同配置的原 800 Hz 自由浮动验证样本")
        order = [names.index(name) for name in dynamics.joint_names]
        reference_effort = data["torque_limit"][order]
        gravity = data["gravity"].copy()
        if (not np.allclose(reference_effort, effort, atol=1e-6, rtol=0)
                or not np.allclose(gravity, dynamics.model.opt.gravity, atol=1e-6, rtol=0)
                or not np.allclose([data["control_dt"].item(), data["physics_dt"].item()], 0.00125, atol=1e-9, rtol=0)
                or Path(data["asset_mjcf"].item()).resolve() != contract.mjcf
                or Path(data["asset_usd"].item()).resolve() != contract.usd
                or Path(data["asset_urdf"].item()).resolve() != contract.urdf
                or Path(data["ground_usd"].item()).resolve() != contract.ground
                or not np.allclose(data["sole_offset_local"], dynamics.sole_offsets, atol=1e-8, rtol=0)):
            raise ValueError("Newton 历史结果的模型、重力、脚底、频率或原力矩限幅不一致")
    return effort, dict(newton_config=str(newton_config), newton_reference=str(measured_baseline),
                        newton_usd=str(contract.usd), newton_ground=str(contract.ground), newton_gravity=gravity,
                        effort_newton_max_difference_nm=float(abs(reference_effort-effort).max()),
                        effort_limit_nm=effort, newton_source_audit_s=perf_counter()-started)


def _loading_preferences(time, contacts, support_weight, prep, lift, swing):
    """研究用卸载曲线在准备段平滑过渡至零，独立于硬接触时序。"""
    weights = np.where(contacts, support_weight, 0.0)
    total = weights.sum(axis=1, keepdims=True)
    fractions = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
    empty = total[:, 0] <= 0
    fractions[empty] = contacts[empty] / contacts[empty].sum(axis=1, keepdims=True)
    if swing is not None and prep > 0:
        prepare = time <= lift+1e-9
        progress = np.clip(time[prepare]/prep, 0, 1)
        quintic = progress**3*(10+progress*(-15+6*progress))
        fractions[prepare, swing] = fractions[0, swing]*(1-quintic)
        fractions[prepare, 1-swing] = 1-fractions[prepare, swing]
    return fractions


def _jump_at_events(frame, opposite, kind, contacts, swing):
    """保存事件两侧 6D 足速度，不将接触节点的差分当作冲击力。"""
    before = np.full((2, 6), np.nan)
    after = before.copy()
    normal = np.nan
    if opposite is not None:
        first, second = (frame, opposite) if kind == "lift_off" else (opposite, frame)
        before, after = first.contact_velocity, second.contact_velocity
        if kind in ("touchdown", "coincident_event") and swing is not None:
            normal = float(before[swing, 2])
    return dict(event_foot_velocity_before=before, event_foot_velocity_after=after,
                touchdown_normal_velocity_m_s=normal)


def _valid_frame(reference, dynamics, states, row, polygons, samples, contacts, settings, effort,
                 body_weight, fraction, future_swing, touchdown_foot):
    """为同一位置节点求主结果和宽间隔敏感性，保留相内接触残差。"""
    frame = dynamics.frame(states.qpos[row], states.velocity[row], states.acceleration[row])
    sensitivity = None
    if states.sensitivity_available[row]:
        sensitivity = dynamics.frame(states.qpos[row], states.sensitivity_velocity[row], states.sensitivity_acceleration[row])
    opposite = None
    if np.isfinite(states.alternate_velocity[row]).all() and np.isfinite(states.alternate_acceleration[row]).all():
        opposite = dynamics.frame(states.qpos[row], states.alternate_velocity[row], states.alternate_acceleration[row])
    active = contacts[row]
    velocity = frame.contact_velocity[active]
    acceleration = frame.contact_acceleration[active]
    lin_v, ang_v = np.linalg.norm(velocity[:, :3], axis=1).max(), np.linalg.norm(velocity[:, 3:], axis=1).max()
    lin_a, ang_a = np.linalg.norm(acceleration[:, :3], axis=1).max(), np.linalg.norm(acceleration[:, 3:], axis=1).max()
    contact_ok = (lin_v <= settings.support_linear_speed_m_s and ang_v <= settings.support_angular_speed_rad_s
                  and lin_a <= settings.support_linear_acceleration_m_s2 and ang_a <= settings.support_angular_acceleration_rad_s2)
    result = solve_frame(frame, polygons, samples, active, dynamics.drive_dof_indices, dynamics.root_dof_indices,
                         effort, body_weight, settings, target_fraction=fraction,
                         future_swing=future_swing, sensitivity_frame=sensitivity,
                         acceleration=states.acceleration[row])
    kind = states.boundary_kind[row]
    event = _jump_at_events(frame, opposite, kind, active, touchdown_foot)
    impact_unknown = kind in ("touchdown", "coincident_event") and not np.isfinite(event["touchdown_normal_velocity_m_s"])
    impact_risk = event["touchdown_normal_velocity_m_s"] < -settings.touchdown_speed_m_s
    # 接触运动学和触地速度检查不会覆盖物理力解，只在单独掩码内组合。
    result.update(**event, touchdown_foot_index=-1 if touchdown_foot is None else touchdown_foot,
                  contact_kinematics_valid=contact_ok,
                  touchdown_impact_risk=impact_risk, touchdown_impact_unknown=impact_unknown,
                  contact_and_dynamics_valid=bool(result["qp_feasible"] and contact_ok and not impact_risk and not impact_unknown),
                  foot_velocity=frame.contact_velocity, foot_acceleration=frame.contact_acceleration,
                  sole_position=frame.sole_position,
                  support_linear_speed_m_s=lin_v, support_angular_speed_rad_s=ang_v,
                  support_linear_acceleration_m_s2=lin_a, support_angular_acceleration_rad_s2=ang_a,
                  required_generalized_force=frame.rhs, bias_force=frame.bias, passive_force=frame.passive,
                  independent_inverse_error=frame.inverse_error)
    evaluations = (item for item in (frame, sensitivity, opposite) if item is not None)
    for evaluation in evaluations:
        for name, amount in evaluation.timings.items():
            result[name] = result.get(name, 0.0)+amount
    return result


def analyze_reference(reference, dynamics, settings, effort, prep):
    """对完整输入逐帧检查。原节点位置和时序保持不变，失败帧留在数组中。"""
    from .dynamics_model import reconstruct_reference

    started = perf_counter()
    time = reference.time
    states = reconstruct_reference(reference, dynamics, breakpoints=(prep,) if prep > 0 else ())
    contacts = np.column_stack((reference.left_contact, reference.right_contact)).astype(bool)
    weights = np.column_stack((reference.left_support_weight, reference.right_support_weight))
    event_names = reference.diagnostics["step_foot_id"]
    swing = int(event_names[0] == "right") if len(event_names) else None
    lift = float(reference.diagnostics["step_lift_off_time"][0]) if swing is not None else np.nan
    # 交替摆动时须使用本次实际触地脚，首摆脚仅用于第一段卸载偏好。
    touchdown_feet = {int(rows[0]): int(side == "right")
                      for event_time, side in zip(reference.diagnostics["step_touchdown_time"], event_names)
                      if (rows := np.flatnonzero(abs(time-event_time) <= 1e-9)).size == 1}
    fractions = _loading_preferences(time, contacts, weights, prep, lift, swing)
    polygons = dynamics.support_polygons_local
    samples = support_samples(polygons, settings.support_directions)
    weight = float(dynamics.mass_kg * -dynamics.model.opt.gravity[2])
    if weight <= 0 or not np.allclose(dynamics.model.opt.gravity[:2], 0.0):
        raise ValueError("平地接触近似要求重力沿世界 Z 负方向")
    results = [None for _ in time]
    for row in np.flatnonzero(states.valid):
        begin = perf_counter()
        target = fractions[row] if swing is not None and time[row] <= lift+1e-9 else None
        result = _valid_frame(reference, dynamics, states, row, polygons, samples, contacts, settings,
                              effort, weight, target, swing if target is not None else None, touchdown_feet.get(row))
        results[row] = dict(**result, frame_wall_s=perf_counter()-begin)
    valid_example = next((row for row in results if row is not None), None)
    if valid_example is None:
        raise ValueError("参考没有可用于求导的完整相内采样")
    for index, row in enumerate(results):
        if row is not None:
            continue
        # 短相内缺少样本时保留原时间轴及明确状态，不跨相拼装假导数。
        row = {}
        for name, value in valid_example.items():
            array = np.asarray(value)
            if array.dtype.kind in "US":
                row[name] = "invalid_derivatives"
            elif array.dtype.kind == "b":
                row[name] = False
            else:
                row[name] = np.full(array.shape, np.nan)
        results[index] = row
    record = {name: np.asarray([row[name] for row in results]) for name in valid_example}
    record.update(time=time, contacts=contacts, support_weight=weights, root_position=reference.root_position,
                  com_position=reference.com_position, qpos=states.qpos, velocity=states.velocity,
                  acceleration=states.acceleration, boundary_kind=states.boundary_kind,
                  event_boundary=states.event_boundary, derivative_valid=states.valid,
                  derivative_spacing_s=states.derivative_spacing_s, coarse_spacing_s=states.sensitivity_spacing_s,
                  source_reference_success=np.asarray(reference.diagnostics["ik_success"], dtype=bool),
                  phase=np.where(time < prep-1e-9, "pre_shift", np.where(contacts.all(axis=1), "double_support", "single_support")),
                  target_normal_fraction=fractions,
                  pre_shift_duration_s=prep,
                  future_swing_index=-1 if swing is None else swing,
                  lift_off_time=reference.diagnostics["step_lift_off_time"],
                  touchdown_time=reference.diagnostics["step_touchdown_time"],
                  contact_points_count=np.array([len(points) for points in samples]))
    for label, velocity, acceleration in (
        ("coarse", states.sensitivity_velocity, states.sensitivity_acceleration),
        ("cubic", states.cubic_velocity, states.cubic_acceleration),
        ("event_other_side", states.alternate_velocity, states.alternate_acceleration),
    ):
        for dimension, indices in (("root_translation", dynamics.root_dof_indices[:3]),
                                   ("root_rotation", dynamics.root_dof_indices[3:]),
                                   ("drives", dynamics.drive_dof_indices)):
            record[f"{label}_{dimension}_velocity_delta"] = np.linalg.norm((velocity-states.velocity)[:, indices], axis=1)
            record[f"{label}_{dimension}_acceleration_delta"] = np.linalg.norm((acceleration-states.acceleration)[:, indices], axis=1)
    record.update(states.timings, total_analysis_s=perf_counter()-started)
    return record


def _finite_stat(values, operation):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(operation(finite)) if finite.size else np.nan


def summarize(record, case, group, settings):
    """汇总全段、准备和单支撑的分开掩码，并保留失效类别。"""
    from collections import Counter

    time, feasible = record["time"], record["qp_feasible"]
    prep = float(record["pre_shift_duration_s"])
    pre = time <= prep+1e-9 if prep else np.zeros(len(time), dtype=bool)
    single = ~record["contacts"].all(axis=1)
    available = record["sensitivity_available"]
    bad = np.flatnonzero(~feasible)
    swing = int(record["future_swing_index"])
    lift = record["lift_off_time"]
    transition = int(np.argmin(abs(time-lift[0]))) if len(lift) else 0
    slack = record["slack_residual"]
    root = record["root_indices"]
    def load(name, at):
        if swing < 0:
            return np.nan
        value = record[name][at]
        return float(value if np.ndim(value) == 0 else value[swing])

    force = record["normal_force_n"]
    unload = record["minimum_swing_load_n"]
    unload_ok = np.isfinite(unload) & (unload <= np.nansum(force, axis=1)*settings.unloading_threshold_fraction)
    return dict(experiment=case, group=group, frames=len(time), reference_success_frames=int(record["source_reference_success"].sum()),
                feasible_frames=int(feasible.sum()), feasible_ratio=float(feasible.mean()),
                contact_kinematics_valid_frames=int(record["contact_kinematics_valid"].sum()),
                force_and_contact_valid_frames=int(record["contact_and_dynamics_valid"].sum()),
                preparation_frames=int(pre.sum()), preparation_feasible=int(feasible[pre].sum()),
                single_support_frames=int(single.sum()), single_support_feasible=int(feasible[single].sum()),
                first_infeasible_s=float(time[bad[0]]) if len(bad) else np.nan,
                failure_reasons=" | ".join(f"{reason}: {count}" for reason, count in Counter(record["failure_reason"][~feasible]).items()),
                root_force_residual_max_n=_finite_stat(record["root_force_residual_n"], np.max),
                root_moment_residual_max_nm=_finite_stat(record["root_moment_residual_nm"], np.max),
                failed_slack_norm_min=_finite_stat(record["slack_scaled_norm"], np.min),
                failed_slack_norm_max=_finite_stat(record["slack_scaled_norm"], np.max),
                failed_slack_root_force_max_n=_finite_stat(np.linalg.norm(slack[:, root[:3]], axis=1), np.max),
                failed_slack_root_moment_max_nm=_finite_stat(np.linalg.norm(slack[:, root[3:]], axis=1), np.max),
                min_torque_margin_nm=_finite_stat(record["torque_margin_nm"], np.min),
                friction_utilization_max=_finite_stat(record["friction_utilization"], np.max),
                cop_margin_min_m=_finite_stat(record["cop_margin_m"], np.min),
                support_speed_max_m_s=_finite_stat(record["support_linear_speed_m_s"], np.max),
                support_acceleration_max_m_s2=_finite_stat(record["support_linear_acceleration_m_s2"], np.max),
                preimpact_normal_speed_m_s=_finite_stat(record["touchdown_normal_velocity_m_s"], np.min),
                touchdown_impact_risk=bool(record["touchdown_impact_risk"].any()),
                unloading_achievable_frames=int(unload_ok.sum()),
                lift_off_swing_base_n=load("normal_force_n", transition),
                lift_off_swing_preferred_n=load("preferred_normal_force_n", transition),
                lift_off_swing_minimum_n=load("minimum_swing_load_n", transition),
                friction_recovered_frames=int(record["friction_sensitivity_recovered"].sum()),
                omit_root_acceleration_recovered_frames=int(record["omit_root_acceleration_recovered"].sum()),
                omit_joint_acceleration_recovered_frames=int(record["omit_joint_acceleration_recovered"].sum()),
                coarse_derivative_compared_frames=int(available.sum()),
                coarse_derivative_feasibility_changes=int(np.sum((record["sensitivity_feasible"] != feasible) & available)),
                total_analysis_s=float(record["total_analysis_s"]))


def plot_case(path, records, effort, settings, case):
    """一张图比较等时 M2 和 CoM-aware，力学缺解位置不填补。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(4, 2, figsize=(16, 12), constrained_layout=True)
    axes = grid.ravel()
    for group, result in records.items():
        time = result["time"]
        aware = group == "com_aware"
        offset = 0 if aware else -0.13
        style = "-" if aware else "--"
        label = "CoM-aware" if aware else "Aligned M2"
        axes[0].step(time, result["qp_feasible"].astype(float)+offset, where="mid", ls=style, label=f"{label} inverse dynamics")
        axes[0].step(time, result["contact_kinematics_valid"].astype(float)+1.4+offset, where="mid", ls=style, label=f"{label} contact motion")
        for joint in range(len(effort)):
            if aware:
                axes[1].plot(time, result["torque_nm"][:, joint]/effort[joint], alpha=0.40, lw=.65)
        torque = np.max(abs(result["torque_nm"])/effort, axis=1)
        axes[1].plot(time, torque, ls=style, color="black", alpha=0.9 if aware else 0.5, label=label)
        for foot, (side, color) in enumerate((("L", "tab:blue"), ("R", "tab:orange"))):
            axes[2].plot(time, result["normal_force_n"][:, foot], color=color, ls=style, label=f"{label} {side}")
            axes[4].plot(*result["cop_xy_m"][:, foot].T, color=color, ls=style, lw=1.0, label=f"{label} {side}")
            if aware:
                axes[2].plot(time, result["preferred_normal_force_n"][:, foot], color=color, ls=":", lw=2, label=f"Preferred {side}")
        axes[3].plot(time, np.fmax(*result["friction_utilization"].T), ls=style, label=label)
        axes[5].plot(time, result["support_linear_speed_m_s"]/settings.support_linear_speed_m_s,
                     ls=style, label=f"{label} speed")
        axes[5].plot(time, result["support_linear_acceleration_m_s2"]/settings.support_linear_acceleration_m_s2,
                     ls=style, label=f"{label} acceleration")
        axes[6].plot(time, result["root_position"][:, 1]*1000, ls=style, label=f"{label} Root Y")
        axes[6].plot(time, result["com_position"][:, 1]*1000, ls=style, label=f"{label} CoM Y")
        axes[7].plot(time, result["slack_scaled_norm"], ".", label=f"{label} failed balance slack")
        axes[7].step(time, result["contacts"][:, 0].astype(float)*0.05+offset/10, where="mid", ls=style, alpha=.65)
        axes[7].step(time, result["contacts"][:, 1].astype(float)*0.05+0.07+offset/10, where="mid", ls=style, alpha=.65)
        if aware:
            for value in np.r_[[result["pre_shift_duration_s"]], result["lift_off_time"], result["touchdown_time"]]:
                if value > 0:
                    for index, ax in enumerate(axes):
                        if index != 4:
                            ax.axvline(value, color="grey", ls=":", alpha=.6)
    labels = (
        ("Strict force solution and support kinematics", "Validity (offset)"),
        ("Required torque and effort margin", "Torque / limit"),
        ("Normal load and preferred unloading", "Normal force (N)"),
        ("Maximum contact-point friction utilization", "Friction fraction"),
        ("Pressure center on the ground plane", "Y (m)"),
        ("Support linear velocity and acceleration", "Residual / threshold"),
        ("Lateral shift in original world frame", "Y (mm)"),
        ("Failed balance slack and planned L/R contact", "Normalized residual"),
    )
    for index, (ax, (title, ylabel)) in enumerate(zip(axes, labels)):
        ax.set(title=title, ylabel=ylabel, xlabel="X (m)" if index == 4 else "Time (s)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, ncol=2)
    for index in (1, 3, 5):
        axes[index].axhline(1.0, color="grey", lw=1, ls=":")
    fig.suptitle(f"{case}: fixed-reference floating-base inverse dynamics under an inner contact cone", fontsize=15)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-directory", type=Path, default=Path("outputs/m3_3/sqp"))
    parser.add_argument("--m2-directory", type=Path, default=Path("outputs/m2"))
    parser.add_argument("--m31-directory", type=Path, default=Path("outputs/m3_1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_3/dynamics"))
    parser.add_argument("--newton-config", type=Path, default=Path("configs/newton_validation.yaml"))
    parser.add_argument("--newton-measured-baseline", type=Path, default=Path("outputs/newton_validation/pd_800hz/B2_S1.npz"))
    parser.add_argument("--allow-diagnostic-reference", action="store_true")
    parser.add_argument("--experiments", nargs="+", choices=("E0", "E1", "E2"), default=("E0", "E1", "E2"))
    args = parser.parse_args()
    output = args.output.resolve()
    sources = (args.reference_directory, args.m2_directory, args.m31_directory, args.newton_measured_baseline.parent)
    if any(source.resolve() in (output, *output.parents) for source in sources):
        parser.error("动力学结果目录不得位于既有参考或 Newton 结果中")
    if any((output/name).exists() for name in ["comparison.csv", *[f"{case}.{ext}" for case in args.experiments for ext in ("npz", "png")]]):
        parser.error("保留已存在的动力学结果，请指定新的独立输出目录")

    from .dynamics_model import RobanDynamics

    dynamics = RobanDynamics()
    settings = DynamicsSettings()
    effort, newton_audit = audit_newton_model(dynamics, args.newton_config, args.newton_measured_baseline)
    output.mkdir(parents=True, exist_ok=True)
    scenarios = {"E0": "S0", "E1": "S1", "E2": "S1_right"}
    rows = []
    for case in args.experiments:
        aware_path = args.reference_directory/f"{case}.npz"
        baseline_path = args.m2_directory/f"{scenarios[case]}.npz"
        plan_path = args.m31_directory/f"{case}.npz"
        aware = MotionReference.load(aware_path, allow_failures=args.allow_diagnostic_reference)
        native = MotionReference.load(baseline_path)
        with np.load(plan_path, allow_pickle=False) as data:
            plan = {name: data[name] for name in ("time", "contacts", "support_weight", "lift_off_time", "touchdown_time",
                                                 "swing_foot", "baseline_source_index", "baseline_source_time", "meta__pre_shift_duration_s")}
        _check_alignment(aware, plan)
        base = aligned_baseline(native, plan)
        prep = float(plan["meta__pre_shift_duration_s"])
        archive = dict(schema_version="roban_inverse_dynamics_m3_3", source_com_aware=str(aware_path),
                       source_baseline=str(baseline_path), source_plan=str(plan_path), model_build_s=dynamics.build_time_s,
                       contact_model="inscribed sole points; world diamond friction; forces at z=0",
                       derivative_model="phase_local_tangent_quadratic; 2x sampling and four-point cubic sensitivity",
                       force_objective="positive square motor and ray regularization",
                       dynamical_stability_established=False)
        archive.update({"model__"+name: value for name, value in (dynamics.audit | newton_audit).items()})
        archive.update({"setting__"+name: value for name, value in vars(settings).items()})
        for index, points in enumerate(support_samples(dynamics.support_polygons_local, settings.support_directions)):
            archive[f"support_points_local_{index}"] = points
        records = {}
        for label, reference in (("com_aware", aware), ("aligned_m2", base)):
            record = analyze_reference(reference, dynamics, settings, effort, prep)
            record["root_indices"] = dynamics.root_dof_indices
            records[label] = record
            summary = summarize(record, case, label, settings)
            rows.append(summary)
            archive.update({f"{label}__{name}": value for name, value in record.items()})
            archive.update({f"{label}__summary__{name}": value for name, value in summary.items()})
            print(f"{case} {label}: {summary['feasible_frames']}/{summary['frames']} 严格动力学可行，"
                  f"{summary['force_and_contact_valid_frames']} 帧同时满足接触检查，"
                  f"{summary['total_analysis_s']:.3f} s", flush=True)
        np.savez_compressed(output/f"{case}.npz", **archive)
        plot_case(output/f"{case}.png", records, effort, settings, case)
    with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
