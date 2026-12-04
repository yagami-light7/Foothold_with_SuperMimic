"""用原足底支撑域和分段常 jerk 生成平地 LIPM 参考。"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .optimization.qp_solver import solve_qp
from .support_geometry import GeometryError, _halfplanes, erode_polygon, polygon_centroid, signed_polygon_margin


@dataclass(frozen=True)
class LIPMSettings:
    """位置使用 m，速度与加速度的额外上限用于显式敏感性对照。"""

    safety_margin_m: float = 0.010
    friction_coefficient: float = 0.5
    maximum_velocity_m_s: float | None = None
    maximum_acceleration_m_s2: float | None = None
    zmp_weight: float = 1.0
    velocity_weight: float = 0.02
    acceleration_weight: float = 0.0005
    jerk_weight: float = 0.000005
    terminal_position_weight: float = 20.0
    qp_iteration_limit: int = 6000
    position_weight: float = 0.0

    def __post_init__(self):
        weights = [self.zmp_weight, self.velocity_weight, self.acceleration_weight,
                   self.jerk_weight, self.terminal_position_weight, self.position_weight]
        if not np.isfinite(weights).all() or min(weights) < 0 or self.jerk_weight <= 0:
            raise ValueError("LIPM 权重须有限且非负，jerk 权重须大于零")
        if not np.isfinite(self.safety_margin_m) or self.safety_margin_m < 0:
            raise ValueError("LIPM 安全边距须有限且非负")
        for value in (self.friction_coefficient, self.maximum_velocity_m_s, self.maximum_acceleration_m_s2):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("LIPM 摩擦与可选速度、加速度上限须有限且大于零")
        if self.friction_coefficient is None:
            raise ValueError("LIPM 需要明确的正摩擦系数")
        if (isinstance(self.qp_iteration_limit, (bool, np.bool_))
                or not isinstance(self.qp_iteration_limit, (int, np.integer))
                or self.qp_iteration_limit <= 0):
            raise ValueError("LIPM QP 迭代预算须为正整数")


def _integrated_jerk(time, initial):
    """将每段 jerk 的积分贡献直接写成二维状态的仿射映射。"""
    lag = np.maximum(time[:, None] - time[None, :], 0)
    elapsed = time - time[0]
    position, velocity, acceleration = initial[:, :2]
    offsets = (position + elapsed[:, None]*velocity + 0.5*elapsed[:, None]**2*acceleration,
               velocity + elapsed[:, None]*acceleration,
               np.broadcast_to(acceleration, (len(time), 2)))
    maps = []
    for power, divisor in ((3, 6), (2, 2), (1, 1)):
        kernel = (lag[:, :-1]**power - lag[:, 1:]**power) / divisor
        maps.append(np.kron(kernel, np.eye(2)).reshape(len(time), 2, -1))
    return tuple(zip(offsets, maps))


def _support_reference(time, contact, polygons, initial_zmp):
    """按固定接触段在支撑域形心间生成软参考。"""
    center = np.array([polygon_centroid(polygon) for polygon in polygons])
    both = contact.all(axis=1)
    if both.all():
        return np.broadcast_to(initial_zmp, center.shape).copy()
    edges = np.flatnonzero(np.diff(both.astype(int), prepend=0, append=0))
    ref = center.copy()
    for first, end in edges.reshape(-1, 2):
        previous = center[first-1] if first else initial_zmp
        following = center[end] if end < len(time) else center[-1]
        last = min(end, len(time)-1)
        fraction = ((time[first:end] - time[first]) / (time[last] - time[first])
                    if last > first else np.ones(end-first))
        stretch = fraction**2*(3-2*fraction)
        ref[first:end] = previous + stretch[:, None]*(following-previous)
    return ref


def _support_rows(offset, matrix, polygons, switches):
    system, lower = [], []
    for i, polygon in enumerate(polygons):
        bounds = (polygon, polygons[i-1]) if switches[i] else (polygon,)
        for shape in bounds:
            normals, intercept = _halfplanes(shape)
            system.append(normals @ matrix[i])
            lower.append(intercept - normals @ offset[i])
    bound = np.concatenate(lower)
    return np.vstack(system), bound, np.full_like(bound, np.inf)


def _norm_rows(offset, matrix, radius):
    """使用内接正十六边形约束欧氏范数。"""
    faces = 16
    angles = np.arange(faces)*(2*np.pi/faces)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    upper = (radius*np.cos(np.pi/faces) - offset @ normals.T).ravel()
    system = np.einsum("fa,tan->tfn", normals, matrix).reshape(len(upper), -1)
    return system, np.full_like(upper, -np.inf), upper


def _joined_rows(blocks):
    columns, lower, upper = zip(*blocks)
    return np.vstack(columns), np.concatenate(lower), np.concatenate(upper)


def _fit_controls(model, zmp_map, target, polygons, switches, friction_limit, settings, position_reference=None):
    (p_offset, p_map), (v_offset, v_map), (a_offset, a_map) = model
    z_offset, z_map = zmp_map
    terms = ((settings.zmp_weight, z_map, z_offset-target),
             (settings.velocity_weight, v_map, v_offset),
             (settings.acceleration_weight, a_map, a_offset),
             (settings.terminal_position_weight, p_map[-1:], p_offset[-1:]-target[-1:]))
    if settings.position_weight:
        # 加入全时域 CoM 跟踪，保留原 ZMP、换支撑和终点约束。
        terms += ((settings.position_weight, p_map, p_offset-position_reference),)
    n = z_map.shape[-1]
    hessian = settings.jerk_weight * np.eye(n)
    gradient = np.zeros(n)
    for weight, matrix, offset in terms:
        matrix = matrix.reshape(-1, n)
        hessian += weight * (matrix.T @ matrix)
        gradient += weight * (matrix.T @ offset.ravel())
    hessian *= 2
    gradient *= 2

    support = _support_rows(z_offset, z_map, polygons, switches)
    terminal_value = -np.r_[v_offset[-1], a_offset[-1]]
    terminal = np.vstack((v_map[-1], a_map[-1])), terminal_value, terminal_value
    friction = _norm_rows(a_offset, a_map, friction_limit)
    blocks = [support, terminal, friction]
    if settings.maximum_velocity_m_s is not None:
        blocks.append(_norm_rows(v_offset, v_map, settings.maximum_velocity_m_s))
    if settings.maximum_acceleration_m_s2 is not None:
        blocks.append(_norm_rows(a_offset, a_map, settings.maximum_acceleration_m_s2))

    def solve(constraints):
        return solve_qp(hessian, gradient, *_joined_rows(constraints),
                        iteration_limit=settings.qp_iteration_limit)

    result = solve(blocks)
    if result.success:
        control = result.solution
        objective = settings.jerk_weight * float(control @ control)
        objective += sum(weight * np.square(matrix @ control + offset).sum()
                         for weight, matrix, offset in terms)
        return result, "", objective
    if result.status != "infeasible":
        return result, "qp_"+result.status, np.nan
    # 逐层去掉约束仅用于定位冲突，任何放宽的解均不作为规划结果。
    checks = [(blocks[:1], "support_timing_infeasible"), (blocks[:2], "terminal_infeasible"),
              (blocks[:3], "friction_infeasible")]
    for subset, reason in checks[:min(len(blocks)-1, len(checks))]:
        diagnostic = solve(subset)
        if diagnostic.status == "infeasible":
            return result, reason, np.nan
        if not diagnostic.success:
            return result, "qp_infeasible_diagnosis_"+diagnostic.status, np.nan
    return result, "speed_acceleration_infeasible" if len(blocks) > 3 else "friction_infeasible", np.nan


def lipm_consistency(time, position, velocity, acceleration, zmp, height, gravity):
    """从状态端点重新积分速度、位置，并复核 LIPM 的 ZMP 方程。"""
    dt = np.diff(time)[:, None]
    a0, a1 = acceleration[:-1], acceleration[1:]
    speed_residual = np.diff(velocity, axis=0) - dt*(a0+a1)/2
    position_residual = (np.diff(position, axis=0) - dt*velocity[:-1]
                         - dt**2*(2*a0+a1)/6)
    zmp_residual = zmp - position[:, :2] + height/gravity*acceleration[:, :2]
    return dict(position_step_residual_m=np.r_[0., np.linalg.norm(position_residual, axis=1)],
                velocity_step_residual_m_s=np.r_[0., np.linalg.norm(speed_residual, axis=1)],
                zmp_dynamics_residual_m=np.linalg.norm(zmp_residual, axis=1))


def switch_travel_deficit(time, contacts, polygons, height, gravity,
                          maximum_velocity_m_s, maximum_acceleration_m_s2):
    """在连续 ZMP 与欧氏速度、加速度上限下计算换脚位移缺额下界。"""
    single = np.flatnonzero(contacts.sum(axis=1) == 1)
    gaps = np.flatnonzero((np.diff(single) > 1)
                          | np.any(contacts[single[1:]] != contacts[single[:-1]], axis=1))
    starts, ends, distances = [], [], []
    for gap in gaps:
        previous, following = single[gap], single[gap+1]
        if np.array_equal(contacts[previous], contacts[following]):
            continue
        before, after = polygons[previous], polygons[following]
        direction = polygon_centroid(after) - polygon_centroid(before)
        length = np.linalg.norm(direction)
        if length <= 1e-12:
            continue
        direction /= length
        # 采用前相最后一个单支撑节点到后相首节点的完整跨度，给运动更宽的时间上界。
        starts.append(previous)
        ends.append(following)
        distances.append(np.min(after @ direction)-np.max(before @ direction))
    start = np.asarray(starts, dtype=int)
    end = np.asarray(ends, dtype=int)
    required = np.asarray(distances)
    # 节点速度只约束梯形积分项，分段常 jerk 的位置积分还包含 dt²(a_k−a_{k+1})/12。
    squared_steps = np.diff(time)**2
    integration_allowance = np.array([squared_steps[i:j].sum() for i, j in zip(start, end)])
    available = (maximum_velocity_m_s*(time[end]-time[start])
                 + maximum_acceleration_m_s2*integration_allowance/6
                 + 2*height/gravity*maximum_acceleration_m_s2)
    return dict(transfer_from_frame=start, transfer_to_frame=end, transfer_zmp_required_m=required,
                transfer_zmp_upper_m=available, transfer_zmp_deficit_m=required-available)


def plan_lipm(time, foot_position, foot_quaternion, contacts, geometry, initial_position, initial_velocity,
              *, gravity, initial_acceleration=None, settings=LIPMSettings(), position_reference=None):
    """在给定完整接触时域内求解 CoM，返回可直接保存至 NPZ 的字段。"""
    started = perf_counter()
    time = np.asarray(time, dtype=float)
    positions = np.asarray(foot_position, dtype=float)
    quaternions = np.asarray(foot_quaternion, dtype=float)
    contacts = np.asarray(contacts)
    initial = np.asarray([initial_position, initial_velocity, np.zeros(3) if initial_acceleration is None
                          else initial_acceleration], dtype=float)
    if time.ndim != 1 or time.size < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("LIPM 需要至少两个有限递增的时间节点")
    n = len(time)
    if (positions.shape != (n, 2, 3) or quaternions.shape != (n, 2, 4)
            or contacts.shape != (n, 2) or not np.isin(contacts, (0, 1)).all()):
        raise ValueError("LIPM 需要与时间对齐的双足 sole 位姿及二值接触")
    if initial.shape != (3, 3) or not np.isfinite(initial).all():
        raise ValueError("LIPM 需要有限的三维 CoM 初始状态")
    if position_reference is not None or settings.position_weight:
        position_reference = np.asarray(position_reference, dtype=float)
        if position_reference.shape != (n, 2) or not np.isfinite(position_reference).all():
            raise ValueError("LIPM 的 CoM 位置参考须为逐帧有限的世界 XY 坐标")
    contacts = contacts.astype(bool)
    switches = np.r_[False, np.any(contacts[1:] != contacts[:-1], axis=1)]
    height = initial[0, 2]
    data = dict(schema_version="roban_lipm_plan_m3_5", time=time, initial_state=initial,
                position=np.full((n, 3), np.nan), velocity=np.full((n, 3), np.nan),
                acceleration=np.full((n, 3), np.nan), zmp=np.full((n, 2), np.nan),
                support_mode=np.array(["none", "left", "right", "double"])[contacts @ np.array([1, 2])],
                zmp_support_margin_m=np.full(n, np.nan), feasible=np.zeros(n, dtype=bool),
                height_m=height, gravity_m_s2=gravity, safety_margin_m=settings.safety_margin_m,
                preview_duration_s=time[-1]-time[0], preview_contact_switches=int(switches.sum()),
                friction_coefficient=settings.friction_coefficient,
                maximum_velocity_m_s=(settings.maximum_velocity_m_s if settings.maximum_velocity_m_s is not None
                                     else np.nan),
                maximum_acceleration_m_s2=(settings.maximum_acceleration_m_s2
                                           if settings.maximum_acceleration_m_s2 is not None else np.nan),
                solver_status="not_run",
                qp_primal_residual=np.nan, objective=np.nan, qp_iterations=0, qp_solve_time_s=0.,
                failure_reason="", failure_frame=-1)

    def finish(reason="", frame=-1):
        data.update(failure_reason=reason, failure_frame=frame, solve_time_s=perf_counter()-started)
        return data

    if height <= 0 or not np.isfinite(gravity) or gravity <= 0:
        return finish("invalid_height_or_gravity", 0)
    if np.max(np.abs(initial[1:, 2])) > 1e-10:
        return finish("nonzero_initial_vertical_motion", 0)
    polygons = []
    cached_polygons = {}
    for i in range(n):
        if not contacts[i].any():
            return finish("no_support_contact", i)
        try:
            active = contacts[i]
            key = (tuple(active), tuple(positions[i, active].ravel()), tuple(quaternions[i, active].ravel()))
            if key not in cached_polygons:
                original = geometry.support_polygon(positions[i], quaternions[i], active)
                cached_polygons[key] = erode_polygon(original, settings.safety_margin_m)
            polygons.append(cached_polygons[key])
        except GeometryError as error:
            data["geometry_error"] = str(error)
            return finish("invalid_support_geometry", i)

    zmp_at_start = initial[0, :2]-height/gravity*initial[2, :2]
    if signed_polygon_margin(polygons[0], zmp_at_start) < -1e-8:
        return finish("initial_zmp_outside_support", 0)
    friction_limit = settings.friction_coefficient*gravity/np.sqrt(2)
    if (np.linalg.norm(initial[2, :2]) > friction_limit
            or settings.maximum_velocity_m_s is not None and np.linalg.norm(initial[1, :2]) > settings.maximum_velocity_m_s
            or settings.maximum_acceleration_m_s2 is not None and np.linalg.norm(initial[2, :2]) > settings.maximum_acceleration_m_s2):
        return finish("initial_speed_acceleration_limit", 0)
    reference = _support_reference(time, contacts, polygons, zmp_at_start)
    data["zmp_reference"] = reference
    transfer_deficit = False
    if settings.maximum_velocity_m_s is not None and settings.maximum_acceleration_m_s2 is not None:
        transfer = switch_travel_deficit(time, contacts, polygons, height, gravity,
                                        settings.maximum_velocity_m_s, settings.maximum_acceleration_m_s2)
        data.update(transfer)
        transfer_deficit = np.any(transfer["transfer_zmp_deficit_m"] > 1e-8)
    model = _integrated_jerk(time, initial)
    zmp_map = tuple(p-height/gravity*a for p, a in zip(model[0], model[2]))
    result, reason, objective = _fit_controls(model, zmp_map, reference, polygons, switches,
                                               friction_limit, settings, position_reference)
    data.update(solver_status=result.status, qp_primal_residual=result.primal_residual,
                qp_exit_flag=result.exit_flag if result.exit_flag is not None else 0,
                objective=objective, qp_iterations=result.iterations, qp_solve_time_s=result.solve_time_s)
    if not result.success:
        return finish("speed_acceleration_infeasible" if transfer_deficit else reason)

    control = result.solution
    horizontal = [offset + matrix @ control for offset, matrix in model]
    position, velocity, acceleration = (np.column_stack((value, np.full(n, z)))
                                        for value, z in zip(horizontal, (height, 0., 0.)))
    zmp = zmp_map[0] + zmp_map[1] @ control
    margins = np.array([signed_polygon_margin(polygon, point) for polygon, point in zip(polygons, zmp)])
    transition_margin = np.full(n, np.nan)
    for i in np.flatnonzero(switches):
        transition_margin[i] = signed_polygon_margin(polygons[i-1], zmp[i])
    residuals = lipm_consistency(time, position, velocity, acceleration, zmp, height, gravity)
    terminal_residual = max(np.linalg.norm(velocity[-1]), np.linalg.norm(acceleration[-1]))
    initial_residual = np.max(np.abs(np.stack((position[0], velocity[0], acceleration[0])) - initial))
    data.update(position=position, velocity=velocity, acceleration=acceleration, zmp=zmp,
                jerk=control.reshape(n-1, 2), zmp_support_margin_m=margins,
                zmp_transition_margin_m=transition_margin, support_switch=switches,
                terminal_residual=terminal_residual, initial_residual=initial_residual, **residuals)
    acceptable = (min(margins) >= -1e-8 and np.all(transition_margin[switches] >= -1e-8)
                  and max(terminal_residual, initial_residual) <= 1e-8
                  and all(np.max(row) <= 1e-8 for row in residuals.values())
                  and np.max(np.linalg.norm(acceleration[:, :2], axis=1)) <= friction_limit+1e-8
                  and not transfer_deficit)
    if settings.maximum_velocity_m_s is not None:
        acceptable &= np.max(np.linalg.norm(velocity[:, :2], axis=1)) <= settings.maximum_velocity_m_s+1e-8
    if settings.maximum_acceleration_m_s2 is not None:
        acceptable &= np.max(np.linalg.norm(acceleration[:, :2], axis=1)) <= settings.maximum_acceleration_m_s2+1e-8
    data["feasible"][:] = acceptable
    return finish("" if acceptable else "independent_check_failed")
