"""从固定足底锚和时序预瞄重建 Roban 的浮根导向。"""

from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .footstep import quaternion_multiply, quaternion_yaw, rotate_xy, yaw_quaternion
from .gait import smooth
from .optimization.qp_solver import solve_qp
from .reference import angular_velocity, continuous_quaternions, derivative, quaternion_error
from .root import rotate_vector


def wrap(angle):
    """将角差换到最短旋转分支。"""
    return np.arctan2(np.sin(angle), np.cos(angle))


def se2_compose(left, right):
    """用 [x, y, yaw] 表示平面刚体变换，组合运算保留偏航展开。"""
    left, right = np.asarray(left), np.asarray(right)
    xy = left[..., :2] + rotate_xy(right[..., :2], left[..., 2])
    return np.concatenate((xy, (left[..., 2] + right[..., 2])[..., None]), axis=-1)


def se2_inverse(pose):
    """按刚体逆变换旋转平移分量。"""
    pose = np.asarray(pose)
    angle = -pose[..., 2]
    return np.concatenate((rotate_xy(-pose[..., :2], angle), angle[..., None]), axis=-1)


def _left_jacobian_terms(angle):
    # sinc 形式在零角附近避免消减误差。
    return np.sinc(angle / np.pi), (angle / 2) * np.sinc(angle / (2 * np.pi))**2


def se2_exp(twist):
    """从单位时段二维刚体速度积分位姿，含旋转和平移耦合。"""
    x, y, angle = np.moveaxis(np.asarray(twist, dtype=float), -1, 0)
    a, b = _left_jacobian_terms(angle)
    return np.stack((a*x - b*y, b*x + a*y, angle), axis=-1)


def se2_log(pose):
    """在最短旋转分支求与刚体位姿等价的李代数切向量。"""
    x, y, angle = np.moveaxis(np.asarray(pose, dtype=float), -1, 0)
    angle = wrap(angle)
    a, b = _left_jacobian_terms(angle)
    divisor = a*a + b*b
    return np.stack(((a*x + b*y)/divisor, (a*y - b*x)/divisor, angle), axis=-1)


def anchor_trajectory(time, transforms, windows):
    """用五次时间律平滑各段 SE(2) 刚体变换，零宽窗口表示瞬切。"""
    time, transforms, windows = map(np.asarray, (time, transforms, windows))
    if (transforms.ndim != 2 or transforms.shape[1] != 3 or len(transforms) == 0
            or windows.shape != (len(transforms)-1, 2)):
        raise ValueError("锚点变换与过渡窗口维度不一致")
    if (np.any(windows[:, 1] < windows[:, 0])
            or np.any(windows[1:, 0] < windows[:-1, 1]-1e-10)):
        raise ValueError("锚点过渡窗口重叠或倒序")
    transforms = transforms.astype(float, copy=True)
    transforms[:, 2] = np.unwrap(transforms[:, 2])
    path = np.broadcast_to(transforms[0], (len(time), 3)).copy()
    for previous, following, (begin, finish) in zip(transforms[:-1], transforms[1:], windows):
        if finish > begin:
            changing = (time >= begin) & (time < finish)
            twist = se2_log(se2_compose(se2_inverse(previous), following))
            blend = smooth((time[changing]-begin)/(finish-begin))
            path[changing] = se2_compose(previous, se2_exp(blend[:, None]*twist))
        path[time >= finish] = following
    return path


def _pose_inputs(position, quaternion, shape):
    position, quaternion = np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float)
    if (position.shape != (*shape, 3) or quaternion.shape != (*shape, 4)
            or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
            or np.any(np.linalg.norm(quaternion, axis=-1) < 1e-12)):
        raise ValueError("根与足底位姿须使用对齐的有限米制位置和 wxyz 四元数")
    quaternion = quaternion.reshape(-1, 4)
    quaternion = quaternion/np.linalg.norm(quaternion, axis=1, keepdims=True)
    return position, quaternion.reshape(*shape, 4)


def _foot_at_events(time, feet, orientation, times, sides):
    poses = np.empty((len(times), 3))
    for side in range(2):
        mask = sides == side
        query = times[mask]
        if len(query):
            poses[mask, :2] = np.column_stack([np.interp(query, time, feet[:, side, axis])
                                               for axis in range(2)])
            interpolated = Slerp(time, Rotation.from_quat(orientation[:, side], scalar_first=True))(query)
            poses[mask, 2] = quaternion_yaw(interpolated.as_quat(scalar_first=True))
    return poses


def _smooth_support_weights(time, lift, touchdown, swing, width):
    weights = np.ones((len(time), 2))
    for begin, end, side in zip(lift, touchdown, swing):
        influence = np.maximum(begin-time, time-end)
        weights[:, side] = np.minimum(weights[:, side], smooth(influence/width))
    return weights


def _height_guide(time, requested, initial_height, cap, z_speed_limit, z_acceleration_limit):
    """仅在必要时投影高度，恢复腿链上界并限制离散速度和加速度。"""
    dt = np.diff(time)
    midpoint_dt = .5*(dt[1:]+dt[:-1])
    rate = np.diff(requested)/dt
    if (abs(requested[0]-initial_height) <= 1e-10 and np.all(requested <= cap+1e-10)
            and np.max(np.abs(rate)) <= z_speed_limit+1e-10
            and np.max(np.abs(np.diff(rate)/midpoint_dt)) <= z_acceleration_limit+1e-9):
        return requested.copy(), "unmodified"
    dz = initial_height-requested[0]
    # 对相邻步长缩放，避免 50 Hz 二阶导数行的系数挤占 QP 数值精度。
    identity = np.eye(len(time))
    difference = np.diff(identity, axis=0)
    ddifference = difference[1:] - (dt[1:]/dt[:-1])[:, None]*difference[:-1]
    scaled_limit = z_acceleration_limit*midpoint_dt*dt[1:]
    matrix = np.vstack((identity, difference, ddifference, identity[:1]))
    lower = np.r_[np.full(len(time), -np.inf), -z_speed_limit*dt, -scaled_limit, initial_height]
    upper = np.r_[cap, z_speed_limit*dt, scaled_limit, initial_height]
    shift = matrix @ requested
    result = solve_qp(identity, np.zeros(len(time)), matrix, lower-shift, upper-shift)
    if result.success:
        return requested+result.solution, result.status
    # 失败候选仍为连续原始高度，并明确保留原真实状态与不可行诊断。
    return requested+dz, result.status


def reconstruct_root_guide(
    time, source_root_position, source_root_quaternion, source_feet, source_feet_q,
    target_feet, target_feet_q, contacts, lift_off, touchdown, swing, nominal, *,
    strategy="preview", preview_fraction=.5, double_support_fraction=1.,
    support_weights=None, support_height=0., initial_root=None, source_waist_yaw=None,
    z_speed_limit=.6, z_acceleration_limit=12., support_ramp_s=.08,
    initial_position_tolerance_m=.001, initial_orientation_tolerance_rad=.01,
):
    """在对齐到目标时间格的源片段上，生成平面和高度根导向与逐帧诊断。"""
    started = perf_counter()
    time = np.asarray(time, dtype=float)
    n = time.size
    if time.shape != (n,) or n < 3 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("重建需要至少三个严格递增的时间节点")
    source_root, source_root_q = _pose_inputs(source_root_position, source_root_quaternion, (n,))
    source_feet, source_feet_q = _pose_inputs(source_feet, source_feet_q, (n, 2))
    target_feet, target_feet_q = _pose_inputs(target_feet, target_feet_q, (n, 2))
    contacts = np.asarray(contacts)
    if contacts.shape != (n, 2) or not np.isin(contacts, [0, 1]).all():
        raise ValueError("接触数组需与时间节点对齐并包含左右二值接触")
    contacts = contacts.astype(bool)
    lift, touch = np.asarray(lift_off, dtype=float), np.asarray(touchdown, dtype=float)
    swing = np.asarray(swing)
    if (lift.ndim != 1 or lift.shape != touch.shape or swing.shape != touch.shape
            or not np.isfinite(lift).all() or not np.isfinite(touch).all()
            or np.any(lift < time[0]-1e-10) or np.any(touch > time[-1]+1e-10)
            or np.any(touch <= lift) or np.any(lift[1:] < touch[:-1]-1e-10)):
        raise ValueError("phase_alignment_failed: 摆动事件未对齐、越界或相互重叠")
    if swing.dtype.kind in ("U", "S"):
        swing = swing.astype(str)
        if not np.isin(swing, ("left", "right")).all():
            raise ValueError("phase_alignment_failed: 摆动脚必须为 left/right 或 0/1")
        swing = (swing == "right").astype(int)
    elif np.isin(swing, (0, 1)).all():
        swing = swing.astype(int)
    else:
        raise ValueError("phase_alignment_failed: 摆动脚必须为 left/right 或 0/1")
    for begin, end, side in zip(lift, touch, swing):
        in_swing = (time > begin+1e-9) & (time < end-1e-9)
        if contacts[in_swing, side].any():
            raise ValueError("phase_alignment_failed: 摆动区间内目标脚仍标记为支撑")
    if strategy not in ("none", "direct", "double", "preview"):
        raise ValueError("平面重建策略必须为 none、direct、double 或 preview")
    limits = np.array([z_speed_limit, z_acceleration_limit, support_ramp_s,
                       initial_position_tolerance_m, initial_orientation_tolerance_rad])
    if (not 0 <= preview_fraction <= 1 or not 0 <= double_support_fraction <= 1
            or not np.isfinite(limits).all() or np.any(limits <= 0)):
        raise ValueError("预瞄比例与运动边界无效")

    # 初态双脚应当共享同一个 SE(2) 变换，偏差必须独立按两只脚保存。
    angles = wrap(quaternion_yaw(target_feet_q[0])-quaternion_yaw(source_feet_q[0]))
    angle = angles[0] + .5*wrap(angles[1]-angles[0])
    translation = (target_feet[0, :, :2]-rotate_xy(source_feet[0, :, :2], angle)).mean(axis=0)
    initial_transform = np.r_[translation, angle]
    touch = np.clip(touch, time[0], time[-1])
    source_anchor = _foot_at_events(time, source_feet, source_feet_q, touch, swing) if len(touch) else np.empty((0, 3))
    target_anchor = _foot_at_events(time, target_feet, target_feet_q, touch, swing) if len(touch) else np.empty((0, 3))
    transforms = np.vstack((initial_transform, se2_compose(target_anchor, se2_inverse(source_anchor))))
    transforms[:, 2] = np.unwrap(transforms[:, 2])
    starts = touch.copy()
    ends = touch.copy()
    if strategy in ("double", "preview") and len(touch):
        ends += double_support_fraction*(np.r_[lift[1:], time[-1]]-touch)
        if strategy == "preview":
            starts -= preview_fraction*(touch-lift)
    windows = np.column_stack((starts, ends))
    path = anchor_trajectory(time, transforms, windows)
    root_planar = np.column_stack((source_root[:, :2], np.unwrap(quaternion_yaw(source_root_q))))
    aligned = se2_compose(path, root_planar)
    pos = np.column_stack((aligned[:, :2], source_root[:, 2]))
    orientation = continuous_quaternions(quaternion_multiply(yaw_quaternion(path[:, 2]), source_root_q))
    if initial_root is None:
        initial_position, initial_quaternion = pos[0].copy(), orientation[0]
    else:
        initial_position, initial_quaternion = _pose_inputs(*initial_root, ())
    initial_delta = (Rotation.from_quat(initial_quaternion, scalar_first=True)
                     * Rotation.from_quat(source_root_q[0], scalar_first=True).inv())
    adapted_initial_feet = initial_position + initial_delta.apply(source_feet[0]-source_root[0])
    adapted_initial_orientation = (initial_delta * Rotation.from_quat(source_feet_q[0], scalar_first=True)).as_quat(scalar_first=True)
    initial_foot_error = np.linalg.norm(adapted_initial_feet-target_feet[0], axis=1)
    initial_foot_angle = quaternion_error(adapted_initial_orientation, target_feet_q[0])
    initial_root_error = np.linalg.norm(initial_position[:2]-pos[0, :2])
    initial_root_angle = float(quaternion_error(initial_quaternion, orientation[0]))
    initial_ok = (np.max(initial_foot_error) <= initial_position_tolerance_m
                  and np.max(initial_foot_angle) <= initial_orientation_tolerance_rad
                  and initial_root_error <= initial_position_tolerance_m
                  and initial_root_angle <= initial_orientation_tolerance_rad)
    xy_finished = perf_counter()

    weights = (_smooth_support_weights(time, lift, touch, swing, support_ramp_s)
               if support_weights is None else np.asarray(support_weights, dtype=float))
    if weights.shape != (n, 2) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
        raise ValueError("支撑权重须为逐帧左右脚在 [0,1] 内的有限值")
    weights = np.where(contacts, weights, 0.)
    total = weights.sum(axis=1, keepdims=True)
    fallback = total[:, 0] <= 1e-8
    normalized = np.divide(weights, total, out=np.zeros_like(weights), where=~fallback[:, None])
    ground = np.broadcast_to(np.asarray(support_height, dtype=float), (n, 2))
    if not np.isfinite(ground).all():
        raise ValueError("足底支撑面高度须为有限值")
    offset = initial_position[2]-source_root[0, 2]
    # 式（10）只使用支撑足的地面高度和源胸根至源 sole 的高度差。
    requested = source_root[:, 2]+np.sum(normalized*(ground-source_feet[:, :, 2]), axis=1)
    requested[fallback] += offset

    hip_local = np.broadcast_to(nominal.hip_offset, (n, 2, 3)).copy()
    if source_waist_yaw is not None:
        waist = np.asarray(source_waist_yaw, dtype=float)
        if waist.shape != (n,) or not np.isfinite(waist).all():
            raise ValueError("腰偏航须与时间同长且有限")
        hip_local[:, :, :2] = rotate_xy(hip_local[:, :, :2], waist[:, None])
    hip_offset = np.stack([rotate_vector(orientation, hip_local[:, f]) for f in range(2)], axis=1)
    ankles = np.stack([nominal.link_positions(target_feet[:, f], target_feet_q[:, f], f) for f in range(2)], axis=1)
    horizontal = np.linalg.norm(ankles[:, :, :2]-pos[:, None, :2]-hip_offset[:, :, :2], axis=2)
    reach = np.asarray(nominal.hip_ankle_reach)
    radius = reach*reach-horizontal*horizontal
    distance_z = np.sqrt(np.maximum(radius, 0.))
    cap_by_foot = ankles[:, :, 2]+distance_z-hip_offset[:, :, 2]
    cap = cap_by_foot.min(axis=1)
    if not initial_ok:
        pos[:, 2], height_status = requested, "initial_alignment_failed"
    else:
        pos[:, 2], height_status = _height_guide(time, requested, initial_position[2], cap,
                                                z_speed_limit, z_acceleration_limit)
    velocity = derivative(pos, time)
    acceleration = derivative(velocity, time)
    angular = angular_velocity(orientation, time)
    hip_world = pos[:, None]+hip_offset
    reach_margin = reach-np.linalg.norm(ankles-hip_world, axis=2)
    speed_margin = z_speed_limit-np.abs(np.diff(pos[:, 2])/np.diff(time))
    accel_margin = z_acceleration_limit-np.abs(np.diff(np.diff(pos[:, 2])/np.diff(time)) /
                                               (.5*(np.diff(time)[1:]+np.diff(time)[:-1])))
    reachable = np.min(reach_margin, axis=1) >= -1e-8
    feasible = reachable & initial_ok & (height_status in ("optimal", "unmodified"))
    relative_xy = rotate_xy(pos[:, None, :2]-target_feet[:, :, :2], -quaternion_yaw(target_feet_q))
    return dict(
        root_position=pos, root_quaternion=orientation, root_yaw=aligned[:, 2],
        root_velocity=velocity, root_acceleration=acceleration, root_angular_velocity=angular,
        anchor_time=np.r_[time[0], touch], anchor_foot=np.r_[-1, swing],
        source_anchor_pose=source_anchor, target_anchor_pose=target_anchor,
        initial_anchor_transform=initial_transform, anchor_transforms=transforms, anchor_trajectory=path,
        transfer_windows=windows, transfer_strategy=strategy, preview_fraction=preview_fraction,
        root_relative_target_sole=np.dstack((relative_xy, pos[:, None, 2]-target_feet[:, :, 2])),
        root_z_raw=requested, root_z_reach_cap=cap, root_z_reach_cap_by_foot=cap_by_foot,
        root_z_projected=pos[:, 2].copy(), root_z_projection_status=height_status,
        root_z_speed_margin=speed_margin, root_z_acceleration_margin=accel_margin,
        root_z_fallback=fallback, root_z_support_height=ground, support_weights=normalized,
        root_guide_reach_margin=reach_margin, root_guide_reachable=reachable, root_guide_feasible=feasible,
        initial_foot_position_error=initial_foot_error, initial_foot_orientation_error=initial_foot_angle,
        initial_root_position_error=initial_root_error, initial_root_orientation_error=initial_root_angle,
        initial_alignment_ok=bool(initial_ok), root_xy_s=xy_finished-started, root_z_s=perf_counter()-xy_finished,
    )
