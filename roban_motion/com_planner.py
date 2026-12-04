"""独立的支撑感知期望 CoM；不调用 IK，也不把候选曲线当作全身运动。"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from .support_geometry import erode_polygon, polygon_centroid, signed_polygon_margin

QUINTIC_VELOCITY_FACTOR = 15 / 8
QUINTIC_ACCELERATION_FACTOR = 10 / np.sqrt(3)


@dataclass(frozen=True)
class CoMPlanningLimits:
    """速度/加速度限制约束米制 CoM 向量；安全边距由调用方配置。"""

    maximum_velocity: float = .15
    maximum_acceleration: float = .5
    safety_margin: float = .01
    maximum_preparation_duration: float | None = 3.

    def __post_init__(self):
        if not np.isfinite([self.maximum_velocity, self.maximum_acceleration, self.safety_margin]).all():
            raise ValueError("CoM 规划限制必须有限")
        if min(self.maximum_velocity, self.maximum_acceleration) <= 0 or self.safety_margin < 0:
            raise ValueError("速度与加速度上限须为正，安全边距须非负")
        if self.maximum_preparation_duration is not None and (
            not np.isfinite(self.maximum_preparation_duration) or self.maximum_preparation_duration <= 0
        ):
            raise ValueError("准备时间上限必须为正或 None")


def quintic_state(u):
    """返回归一化五次曲线及一阶、二阶解析导数。"""
    u = np.clip(np.asarray(u, dtype=float), 0., 1.)
    return (10*u**3 - 15*u**4 + 6*u**5,
            30*u**2 * (1-u)**2,
            60*u*(1-u)*(1-2*u))


def minimum_transfer_duration(displacement, limits):
    """按五次曲线向量范数的解析峰值计算最短时间，不以离散采样低估。"""
    distance = float(np.linalg.norm(displacement))
    if not np.isfinite(distance):
        raise ValueError("CoM 位移必须有限")
    return max(QUINTIC_VELOCITY_FACTOR * distance / limits.maximum_velocity,
               np.sqrt(QUINTIC_ACCELERATION_FACTOR * distance / limits.maximum_acceleration))


def preparation_duration(initial_com, target_xy, nominal_height, dt, limits):
    """准备段单独向上对齐网格；超出可选上限时报告失败而非裁剪目标。"""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("准备时间网格必须为正")
    target = np.r_[target_xy, nominal_height]
    required = minimum_transfer_duration(target - initial_com, limits)
    rounded = np.ceil(max(0., required / dt - 1e-10)) * dt
    if limits.maximum_preparation_duration is not None and rounded > limits.maximum_preparation_duration + 1e-10:
        raise ValueError(f"准备转移不可行：需 {rounded:.6g}s，超过上限 {limits.maximum_preparation_duration:.6g}s")
    return float(rounded)


@dataclass(frozen=True)
class CoMTransfer:
    kind: str
    start_time: float
    end_time: float
    support_foot: int
    start_position: np.ndarray
    requested_target: np.ndarray
    planned_endpoint: np.ndarray
    displacement_m: float
    required_duration_s: float
    velocity_bound_m_s: float
    acceleration_bound_m_s2: float
    feasible: bool
    reason: str


@dataclass
class CoMTrajectory:
    """供未来 M3.2 消费的独立契约；feasible=False 的候选不能作为有效目标执行。"""

    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    target_position: np.ndarray
    support_mode: np.ndarray
    feasible: np.ndarray
    support_foot: np.ndarray
    transfers: tuple[CoMTransfer, ...]
    metadata: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


def _spline_derivative_bound(spline, start, end, order):
    """在每个三次样条片段的端点和导数极值精确取竖直导数界。"""
    points = [start, end]
    points.extend(spline.x[(spline.x > start) & (spline.x < end)])
    critical = spline.derivative(order+1).roots(extrapolate=False)
    points.extend(critical[(critical > start) & (critical < end) & np.isfinite(critical)])
    return float(np.max(np.abs(spline(np.asarray(points), order))))


def _validate_contact_events(schedule, time):
    """拒绝反向、重叠或与接触掩码矛盾的事件，避免异常分段被当作连续目标。"""
    tolerance = 1e-10
    if (time.ndim != 1 or len(time) < 3 or not np.isfinite(time).all()
            or abs(time[0]) > tolerance or np.any(np.diff(time) <= 0)):
        raise ValueError("CoM 接触时序必须从零开始且严格递增，至少含三个有限样本")
    contacts = np.asarray(schedule.contacts)
    if contacts.shape != (len(time), 2) or not np.isin(contacts, (0, 1)).all():
        raise ValueError("CoM 接触掩码必须是与时间帧一致的左右足二值数组")
    prep = float(schedule.pre_shift_duration)
    if not np.isfinite(prep) or prep < 0 or prep > time[-1] + tolerance:
        raise ValueError("CoM 准备段必须位于有效时间区间内且时长非负")
    expected = np.ones((len(time), 2), dtype=bool)
    previous = None
    for step in schedule.steps:
        if step.foot_id not in ("left", "right"):
            raise ValueError("CoM 摆动事件必须明确指定 left 或 right 足")
        lift, touchdown = float(step.lift_off_time), float(step.touchdown_time)
        if (not np.isfinite([lift, touchdown]).all() or lift < -tolerance
                or touchdown > time[-1] + tolerance or touchdown <= lift):
            raise ValueError("CoM 摆动事件必须满足 0≤离地时间<触地时间≤轨迹结束时间")
        if previous is None:
            if prep > lift + tolerance:
                raise ValueError("CoM 准备段结束时间不得晚于首次离地事件")
        else:
            if lift < previous.touchdown_time - tolerance:
                raise ValueError("CoM 相邻摆动事件重叠或次序错误，双支撑段时长不得为负")
            if step.foot_id == previous.foot_id:
                raise ValueError("CoM 相邻摆动事件必须左右交替")
        foot = int(step.foot_id == "right")
        # 保留 M2 开区间语义：离地/触地恰落节点时，该节点仍为双支撑。
        mask = (time > lift + tolerance) & (time < touchdown - tolerance)
        expected[mask, foot] = False
        previous = step
    if not np.array_equal(contacts.astype(bool), expected):
        raise ValueError("CoM 接触掩码与摆动事件不一致：摆动内部应仅对侧支撑，事件边界保持双支撑")


def plan_com(schedule, root_position, foot_position, foot_quaternion, initial_com,
             nominal_com_root_offset, geometry, limits, *, vertical_convention="root_plus_signed_offset"):
    """用真实接触事件定义转移；短双支撑仍保存明确不可行的完整候选。"""
    begin = perf_counter()
    time = np.asarray(schedule.time, dtype=float)
    _validate_contact_events(schedule, time)
    root = np.asarray(root_position, dtype=float)
    feet, quaternions = np.asarray(foot_position), np.asarray(foot_quaternion)
    initial = np.asarray(initial_com, dtype=float)
    if root.shape != (len(time), 3) or feet.shape != (len(time), 2, 3) or quaternions.shape != (len(time), 2, 4):
        raise ValueError("Root/双足数组必须与扩展时间轴一致")
    if initial.shape != (3,) or not np.isfinite(initial).all() or not np.isfinite(root).all():
        raise ValueError("初始 CoM 与 Root 必须有限")
    if vertical_convention not in ("root_plus_signed_offset", "literal_root_minus_signed_offset"):
        raise ValueError("须明确选择竖直偏移符号约定")
    sign = 1 if vertical_convention == "root_plus_signed_offset" else -1
    height = root[:, 2] + sign * float(nominal_com_root_offset)
    # clamped 三次样条为 C2，保留全部 TCRS 高度节点；不另做 Root 平滑优化。
    z_spline = CubicSpline(time, height, bc_type=((1, 0.), (1, 0.)))
    position = np.repeat(initial[None], len(time), axis=0)
    velocity, acceleration = np.zeros_like(position), np.zeros_like(position)
    position[:, 2] = z_spline(time)
    velocity[:, 2], acceleration[:, 2] = z_spline(time, 1), z_spline(time, 2)
    prep = float(schedule.pre_shift_duration)
    residual = float(initial[2] - height[0])
    # 优先保持实际初态；站立保留校准残差，行走只在明确准备段内 C2 消除。
    if not schedule.steps:
        position[:, 2] += residual
    elif prep > 0:
        mask = time <= prep + 1e-10
        s, ds, dds = quintic_state(time[mask] / prep)
        position[mask, 2] += residual * (1-s)
        velocity[mask, 2] -= residual * ds / prep
        acceleration[mask, 2] -= residual * dds / prep**2
    target = position.copy()
    feasible = np.ones(len(time), dtype=bool)
    support_foot = np.full(len(time), -1, dtype=int)
    polygons = np.empty((len(time), 2), dtype=object)
    safe_polygons = np.empty_like(polygons)
    centroids = np.empty((len(time), 2, 2))
    geometry_started = perf_counter()
    # 支撑脚位姿完全一致时复用多边形；摆动脚仍记录几何以便独立检查。
    cache = {}
    for frame in range(len(time)):
        for foot in range(2):
            key = (foot, *feet[frame, foot], *quaternions[frame, foot])
            if key not in cache:
                polygon = geometry.foot_polygon(feet[frame, foot], quaternions[frame, foot], foot)
                safe = erode_polygon(polygon, limits.safety_margin)
                cache[key] = polygon, safe
            polygons[frame, foot], safe_polygons[frame, foot] = cache[key]
    geometry_s = perf_counter() - geometry_started
    targets_started = perf_counter()
    centroid_cache = {}
    for frame in range(len(time)):
        for foot in range(2):
            key = id(safe_polygons[frame, foot])
            if key not in centroid_cache:
                centroid_cache[key] = polygon_centroid(safe_polygons[frame, foot])
            centroids[frame, foot] = centroid_cache[key]
    target_s = perf_counter() - targets_started

    def at(timestamp):
        # M2 事件可位于采样之间；支撑脚当时的世界位姿固定，以邻近节点取同一支撑姿态。
        return int(np.clip(np.searchsorted(time, timestamp - 1e-10), 0, len(time)-1))

    transfers = []
    segments = []
    if schedule.steps:
        first_support = int(schedule.steps[0].foot_id == "left")
        if prep > 0:
            segments.append(("pre_shift", 0., prep, first_support, centroids[0, first_support]))
        else:
            # 禁用扩展不等于悄悄移到单支撑目标；原起步 DS 可用但仍须独立检查限值。
            segments.append(("initial_double_support", 0., schedule.steps[0].lift_off_time,
                             first_support, centroids[0, first_support]))
        for current, upcoming in zip(schedule.steps[:-1], schedule.steps[1:]):
            next_support = int(upcoming.foot_id == "left")
            segments.append(("double_support", current.touchdown_time, upcoming.lift_off_time,
                             next_support, centroids[at(current.touchdown_time), next_support]))
        final_start = schedule.steps[-1].touchdown_time
        final_index = at(final_start)
        # 末段没有下一次单支撑任务，保持最后有效支撑足形心进行站立稳定。
        # 不额外强迫回到双足中点，否则会引入未请求且可能来不及完成的转移。
        final_support = int(schedule.steps[-1].foot_id == "left")
        final_target = centroids[final_index, final_support].copy()
        segments.append(("final_standing", final_start, float(time[-1]), -1, final_target))
    current_xy = initial[:2].copy()
    interpolation_started = perf_counter()
    for kind, start, end, foot, desired in segments:
        duration = end-start
        delta = desired-current_xy
        distance = float(np.linalg.norm(delta))
        start_xyz = np.r_[current_xy, float(z_spline(start))]
        desired_xyz = np.r_[desired, float(z_spline(end))]
        if kind == "pre_shift":
            start_xyz[2] = initial[2]
        displacement = desired_xyz-start_xyz
        required = minimum_transfer_duration(displacement, limits)
        if duration > 1e-12:
            # 水平解析峰值与竖直样条峰值相加为保守向量界，避免只检查网格样本。
            vb = QUINTIC_VELOCITY_FACTOR*distance/duration + _spline_derivative_bound(z_spline, start, end, 1)
            ab = QUINTIC_ACCELERATION_FACTOR*distance/duration**2 + _spline_derivative_bound(z_spline, start, end, 2)
            if kind == "pre_shift":
                # 实际 z 为样条加 residual*(1-s)，其五次校正幅度是 -residual。
                # 不能改用端点高度差：变化的 Root 高度可能抵消残差并低估导数界。
                correction_distance = np.linalg.norm(np.r_[delta, -residual])
                vb = QUINTIC_VELOCITY_FACTOR*correction_distance/duration + _spline_derivative_bound(z_spline, start, end, 1)
                ab = QUINTIC_ACCELERATION_FACTOR*correction_distance/duration**2 + _spline_derivative_bound(z_spline, start, end, 2)
        else:
            vb, ab = (0., 0.) if distance < 1e-12 else (np.inf, np.inf)
        reasons = []
        if kind == "pre_shift" and limits.maximum_preparation_duration is not None and duration > limits.maximum_preparation_duration + 1e-10:
            reasons.append("preparation_duration_limit")
        if duration <= 1e-12 and distance > 1e-12:
            reasons.append("zero_duration_transfer")
        if vb > limits.maximum_velocity + 1e-9:
            reasons.append("velocity_limit")
        if ab > limits.maximum_acceleration + 1e-9:
            reasons.append("acceleration_limit")
        if foot >= 0 and signed_polygon_margin(safe_polygons[at(end), foot], desired) < -1e-9:
            reasons.append("target_outside_future_safe_polygon")
        mask = (time >= start-1e-10) & (time <= end+1e-10)
        after = time >= end-1e-10
        if duration > 1e-12:
            s, ds, dds = quintic_state((time[mask]-start)/duration)
            position[mask, :2] = current_xy+s[:, None]*delta
            velocity[mask, :2] = ds[:, None]*delta/duration
            acceleration[mask, :2] = dds[:, None]*delta/duration**2
        else:
            position[mask, :2] = desired
        position[after, :2] = desired
        target[time >= start-1e-10, :2] = desired
        support_foot[time >= start-1e-10] = foot
        if reasons:
            feasible[mask] = False
        transfers.append(CoMTransfer(kind, float(start), float(end), foot, start_xyz,
                                     desired_xyz, desired_xyz.copy(), float(np.linalg.norm(displacement)),
                                     required, float(vb), float(ab), not reasons, ";".join(reasons)))
        current_xy = desired.copy()
    interpolation_s = perf_counter()-interpolation_started
    target[:, 2] = position[:, 2]
    # 节点跳变不是平滑性的证明；零时长非零转移及独立端点审计会显式标错。
    discontinuities = sum(t.end_time <= t.start_time and t.displacement_m > 1e-10 for t in transfers)
    initial_error = float(np.linalg.norm(position[0]-initial))
    if initial_error > 1e-8:
        feasible[0] = False
    sampled_v = np.linalg.norm(velocity, axis=1)
    sampled_a = np.linalg.norm(acceleration, axis=1)
    feasible &= (sampled_v <= limits.maximum_velocity+1e-9) & (sampled_a <= limits.maximum_acceleration+1e-9)
    margins = np.empty(len(time))
    support_cache = {}
    for frame in range(len(time)):
        contacts = schedule.contacts[frame]
        # 摆动脚不构成支撑域，不让其每帧变化破坏固定支撑域的复用。
        key = tuple((foot, id(polygons[frame, foot])) for foot in range(2) if contacts[foot])
        if key not in support_cache:
            region = geometry.support_polygon(feet[frame], quaternions[frame], contacts)
            support_cache[key] = erode_polygon(region, limits.safety_margin)
        margins[frame] = signed_polygon_margin(support_cache[key], position[frame, :2])
    feasible &= margins >= -1e-8
    metadata = dict(initial_com=initial, nominal_com_root_offset=float(nominal_com_root_offset),
                    vertical_convention=vertical_convention, initial_height_residual_m=residual,
                    standing_height_calibration=not bool(schedule.steps), pre_shift_duration_s=prep,
                    safety_margin_m=limits.safety_margin, maximum_velocity_m_s=limits.maximum_velocity,
                    maximum_acceleration_m_s2=limits.maximum_acceleration,
                    maximum_preparation_duration_s=limits.maximum_preparation_duration or np.nan,
                    initial_position_error_m=initial_error, discontinuity_count=discontinuities,
                    desired_only=True, whole_body_feasibility_established=False, dynamic_stability_established=False)
    return CoMTrajectory(time.copy(), position, velocity, acceleration, target,
                         schedule.support_mode.copy(), feasible, support_foot, tuple(transfers), metadata,
                         dict(foot_polygons=polygons, safe_foot_polygons=safe_polygons, foot_safe_centroids=centroids,
                              safe_support_margin_m=margins, nominal_height=height,
                              com_root_displacement=position-root,
                              com_root_distance_m=np.linalg.norm(position-root, axis=1)),
                         dict(support_polygon_s=geometry_s, com_target_s=target_s,
                              interpolation_s=interpolation_s, planner_total_s=perf_counter()-begin))
