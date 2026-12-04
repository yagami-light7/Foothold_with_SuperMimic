"""A、B1、B2 共用的离线评估；缺失测量保持 NaN，不补造物理结果。"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def _rms(value: np.ndarray) -> float:
    """只在已有有限测量上计算均方根；完全缺失时返回 NaN。"""
    finite = np.asarray(value, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan")


def _maximum(value: np.ndarray) -> float:
    """忽略缺失测量，但不把空集合的最大值写成零。"""
    finite = np.asarray(value, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(finite)) if finite.size else float("nan")


def _mean(value: np.ndarray) -> float:
    """只对已有测量求均值。"""
    finite = np.asarray(value, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _norm(value: np.ndarray) -> np.ndarray:
    """向量任一分量缺失时，整个向量的模长也缺失。"""
    return np.linalg.norm(value, axis=-1)


def quaternion_angle(actual: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """求 wxyz 四元数的最短角误差，兼容符号等价和缺失样本。"""
    actual, desired = np.broadcast_arrays(
        np.asarray(actual, dtype=float), np.asarray(desired, dtype=float)
    )
    result = np.full(actual.shape[:-1], np.nan)
    an, dn = _norm(actual), _norm(desired)
    valid = (
        np.isfinite(actual).all(-1)
        & np.isfinite(desired).all(-1)
        & (an > 1e-12)
        & (dn > 1e-12)
    )
    a, d = actual[valid] / an[valid, None], desired[valid] / dn[valid, None]
    difference = np.minimum(_norm(a - d), _norm(a + d))
    result[valid] = 4 * np.arcsin(np.clip(difference / 2, 0, 1))
    return result


def _rotate(quaternion: np.ndarray, points: np.ndarray) -> np.ndarray:
    """归一化 wxyz 四元数并旋转局部几何点。"""
    q = quaternion / np.linalg.norm(quaternion)
    vector = np.broadcast_to(q[1:], points.shape)
    cross = 2 * np.cross(vector, points)
    return points + q[0] * cross + np.cross(vector, cross)


def signed_polygon_margin(points: np.ndarray, point: np.ndarray) -> float:
    """点到二维凸包边界的有符号欧氏距离，包内为正、包外为负。"""
    points = np.asarray(points, dtype=float)
    point = np.asarray(point, dtype=float)
    if len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(point).all():
        return float("nan")
    try:
        hull = ConvexHull(points)
    except QhullError:
        return float("nan")
    polygon = points[hull.vertices]
    following = np.roll(polygon, -1, axis=0)
    edges = following - polygon
    fraction = np.clip(
        np.sum((point - polygon) * edges, axis=1) / np.sum(edges**2, axis=1),
        0,
        1,
    )
    distance = np.min(_norm(point - polygon - fraction[:, None] * edges))
    inside = np.all(hull.equations[:, :2] @ point + hull.equations[:, 2] <= 1e-12)
    return float(distance if inside else -distance)


def support_margin(
    foot_position: np.ndarray,
    foot_quaternion: np.ndarray,
    contact: np.ndarray,
    com_position: np.ndarray,
) -> np.ndarray:
    """用指定接触足矩形的世界凸包评估 CoM 投影；这是几何代理，不是 ZMP。"""
    count = len(com_position)
    result = np.full(count, np.nan)
    # 矩形按实验约定定义于足底坐标；不是从净接触力反推的真实压力分布。
    corners = np.array(
        [[-0.055, -0.04, 0], [0.15, -0.04, 0], [0.15, 0.04, 0], [-0.055, 0.04, 0]]
    )
    for index in range(count):
        if not np.isfinite(contact[index]).all():
            continue
        active = np.flatnonzero(contact[index] > 0.5)
        if not len(active) or not np.isfinite(com_position[index]).all():
            continue
        polygons = []
        for foot in active:
            p, q = foot_position[index, foot], foot_quaternion[index, foot]
            if not np.isfinite(p).all() or not np.isfinite(q).all() or _norm(q) < 1e-12:
                break
            polygons.append((_rotate(q, corners) + p)[:, :2])
        else:
            result[index] = signed_polygon_margin(
                np.concatenate(polygons), com_position[index, :2]
            )
    return result


def stance_displacement(foot_position: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """每段接触期间相对该段首个足底原点的水平位移，不跨摆动段累积。"""
    result = np.full(contact.shape, np.nan)
    for foot in range(2):
        anchor = None
        for index in range(len(contact)):
            p = foot_position[index, foot, :2]
            if (
                not np.isfinite(contact[index, foot])
                or contact[index, foot] < 0.5
                or not np.isfinite(p).all()
            ):
                anchor = None
                continue
            if anchor is None:
                anchor = p.copy()
            result[index, foot] = _norm(p - anchor)
    return result


def first_sustained_fall(
    time: np.ndarray,
    height: np.ndarray,
    tilt: np.ndarray,
    *,
    minimum_height: float = 0.45,
    maximum_tilt: float = np.pi / 3,
    sustain_seconds: float = 0.1,
) -> float:
    """高度或倾斜连续越限达到指定时长后，返回该连续片段的起始时间。"""
    start = None
    for index, timestamp in enumerate(time):
        valid = np.isfinite(height[index]) and np.isfinite(tilt[index])
        violated = valid and (
            height[index] < minimum_height or tilt[index] > maximum_tilt
        )
        if not violated:
            start = None
        elif start is None:
            start = float(timestamp)
        if start is not None and timestamp - start >= sustain_seconds - 1e-12:
            return start
    return float("nan")


def evaluate_trajectory(
    trajectory: Mapping[str, np.ndarray],
    mode: str,
    *,
    scenario: str = "",
    contact_threshold: float = 1.0,
    minimum_root_height: float = 0.45,
    maximum_root_tilt: float = np.pi / 3,
    fall_sustain_seconds: float = 0.1,
) -> tuple[dict, dict[str, np.ndarray]]:
    """返回摘要与逐帧诊断；A 的力和跌倒读数不作为动力学可行性证据。"""
    mode = mode.upper()
    if mode not in {"A", "B1", "B2"}:
        raise ValueError("实验模式必须为 A、B1 或 B2")
    time = np.asarray(trajectory["time"], dtype=float)
    if (
        time.ndim != 1
        or not len(time)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("评估时间必须是一维有限严格递增数组")
    if not np.isfinite(contact_threshold) or contact_threshold < 0:
        raise ValueError("接触阈值必须为有限非负力值")
    if (
        not np.isfinite(
            [minimum_root_height, maximum_root_tilt, fall_sustain_seconds]
        ).all()
        or minimum_root_height <= 0
        or not 0 < maximum_root_tilt <= np.pi
        or fall_sustain_seconds < 0
    ):
        raise ValueError("跌倒阈值和持续时长无效")
    count = len(time)
    missing = []

    def read(name: str, tail: tuple = ()) -> np.ndarray:
        """仅在缺少整项测量时创建明确缺失的 NaN 数组。"""
        shape = (count, *tail)
        if name not in trajectory:
            missing.append(name)
            return np.full(shape, np.nan)
        array = np.asarray(trajectory[name], dtype=float)
        if array.shape != shape:
            raise ValueError(f"{name} 的形状应为 {shape}，实际为 {array.shape}")
        return array

    q, qd = read("joint_position", (21,)), read("joint_velocity", (21,))
    qref, qdref = (
        read("reference_joint_position", (21,)),
        read("reference_joint_velocity", (21,)),
    )
    root, rootq = read("root_position", (3,)), read("root_quaternion", (4,))
    rootref, rootqref = (
        read("reference_root_position", (3,)),
        read("reference_root_quaternion", (4,)),
    )
    rootv, rootvref = read("root_velocity", (6,)), read("reference_root_velocity", (6,))
    feet, feetq = read("foot_position", (2, 3)), read("foot_quaternion", (2, 4))
    feetref, feetqref = (
        read("reference_foot_position", (2, 3)),
        read("reference_foot_quaternion", (2, 4)),
    )
    feetv = read("foot_velocity", (2, 3))
    planned, force = read("planned_contact", (2,)), read("contact_force", (2, 3))
    planned_finite = np.isfinite(planned)
    if not np.isin(planned[planned_finite], [0, 1]).all():
        raise ValueError("计划接触必须为 0、1 或缺失值 NaN")
    com, comv = read("com_position", (3,)), read("com_velocity", (3,))
    comref = read("reference_com_position", (3,))
    torque, command = read("torque", (21,)), read("torque_command", (21,))
    unexpected = read("unexpected_contact_force")
    minimum_z = read("foot_min_z", (2,))
    # 高度与倾斜可由真实根位姿精确重算；不需要依赖额外传感器。
    height = read("root_height") if "root_height" in trajectory else root[:, 2].copy()
    if "root_tilt" in trajectory:
        tilt = read("root_tilt")
    else:
        tilt = np.full(count, np.nan)
        norms = _norm(rootq)
        valid = np.isfinite(rootq).all(-1) & (norms > 1e-12)
        unit = rootq[valid] / norms[valid, None]
        tilt[valid] = np.arccos(
            np.clip(1 - 2 * (unit[:, 1] ** 2 + unit[:, 2] ** 2), -1, 1)
        )

    actual = np.full((count, 2), np.nan)
    force_valid = np.isfinite(force).all(-1)
    actual[force_valid] = (_norm(force)[force_valid] > contact_threshold).astype(float)
    mismatch = np.full((count, 2), np.nan)
    comparison_valid = np.isfinite(actual) & np.isfinite(planned)
    mismatch[comparison_valid] = (
        actual[comparison_valid] != planned[comparison_valid]
    ).astype(float)
    planned_displacement = stance_displacement(feet, planned)
    actual_displacement = stance_displacement(feet, actual)
    tangential_speed = _norm(feetv[..., :2])
    planned_slip = np.where(planned == 1, tangential_speed, np.nan)
    actual_slip = np.where(actual == 1, tangential_speed, np.nan)
    foot_position_error = _norm(feet - feetref)
    foot_angle_error = quaternion_angle(feetq, feetqref)
    root_position_error = _norm(root - rootref)
    root_angle_error = quaternion_angle(rootq, rootqref)
    planned_margin = support_margin(feet, feetq, planned, com)
    actual_margin = support_margin(feet, feetq, actual, com)
    reference_margin = support_margin(feetref, feetqref, planned, comref)

    if "torque_limit" in trajectory:
        limits = np.asarray(trajectory["torque_limit"], dtype=float)
        if (
            limits.shape != (21,)
            or not np.isfinite(limits).all()
            or np.any(limits <= 0)
        ):
            raise ValueError("力矩上限必须为 21 个有限正数")
    else:
        missing.append("torque_limit")
        limits = np.full(21, np.nan)
    normalized_torque = np.abs(torque) / limits
    normalized_command = np.abs(command) / limits
    saturation = np.where(
        np.isfinite(normalized_command), normalized_command >= 1 - 1e-6, np.nan
    )
    applied_saturation = np.where(
        np.isfinite(normalized_torque), normalized_torque >= 1 - 1e-6, np.nan
    )
    acceleration = np.full_like(comv, np.nan)
    if count >= 3:
        acceleration = np.gradient(comv, time, axis=0, edge_order=2)
    fall_time = (
        first_sustained_fall(
            time,
            height,
            tilt,
            minimum_height=minimum_root_height,
            maximum_tilt=maximum_root_tilt,
            sustain_seconds=fall_sustain_seconds,
        )
        if mode != "A"
        else float("nan")
    )
    diagnostics = {
        "actual_contact": actual,
        "contact_mismatch": mismatch,
        "joint_position_error": q - qref,
        "joint_velocity_error": qd - qdref,
        "root_position_error": root_position_error,
        "root_orientation_error": root_angle_error,
        "foot_position_error": foot_position_error,
        "foot_orientation_error": foot_angle_error,
        "planned_stance_displacement": planned_displacement,
        "actual_stance_displacement": actual_displacement,
        "planned_stance_slip_speed": planned_slip,
        "actual_stance_slip_speed": actual_slip,
        "support_margin_planned_contact": planned_margin,
        "support_margin_actual_contact": actual_margin,
        "support_margin_reference_planned_contact": reference_margin,
        "torque_fraction": normalized_torque,
        "torque_command_fraction": normalized_command,
        "torque_saturated": saturation,
        "applied_torque_at_limit": applied_saturation,
        "com_acceleration": acceleration,
        "root_height": height,
        "root_tilt": tilt,
    }
    summary = {
        "mode": mode,
        "scenario": scenario,
        "reference_group": str(np.asarray(trajectory.get("variant", "unspecified")).item()),
        "frames": count,
        "duration_s": float(time[-1] - time[0]),
        "sample_interval_s": float(np.median(np.diff(time)))
        if count > 1
        else float("nan"),
        "joint_position_rmse_rad": _rms(q - qref),
        "joint_position_max_error_rad": _maximum(np.abs(q - qref)),
        "joint_velocity_rmse_rad_s": _rms(qd - qdref),
        "joint_velocity_max_rad_s": _maximum(np.abs(qd)),
        "root_position_rmse_m": _rms(root_position_error),
        "root_position_max_error_m": _maximum(root_position_error),
        "root_orientation_rmse_rad": _rms(root_angle_error),
        "root_orientation_max_error_rad": _maximum(root_angle_error),
        "root_linear_velocity_rmse_m_s": _rms(rootv[:, :3] - rootvref[:, :3]),
        "root_angular_velocity_rmse_rad_s": _rms(rootv[:, 3:] - rootvref[:, 3:]),
        "root_linear_speed_max_m_s": _maximum(_norm(rootv[:, :3])),
        "root_angular_speed_max_rad_s": _maximum(_norm(rootv[:, 3:])),
        "foot_position_rmse_m": _rms(foot_position_error),
        "foot_position_max_error_m": _maximum(foot_position_error),
        "foot_orientation_rmse_rad": _rms(foot_angle_error),
        "foot_orientation_max_error_rad": _maximum(foot_angle_error),
        "planned_stance_displacement_max_m": _maximum(planned_displacement),
        "actual_stance_displacement_max_m": _maximum(actual_displacement),
        "planned_stance_slip_speed_rmse_m_s": _rms(planned_slip),
        "actual_stance_slip_speed_rmse_m_s": _rms(actual_slip),
        "contact_mismatch_ratio": _mean(mismatch),
        "actual_contact_ratio": _mean(actual),
        "ground_penetration_max_m": _maximum(np.maximum(-minimum_z, 0)),
        "contact_force_max_n": _maximum(_norm(force)),
        "unexpected_contact_force_max_n": _maximum(unexpected),
        "unexpected_contact_ratio": _mean(
            np.where(np.isfinite(unexpected), unexpected > contact_threshold, np.nan)
        ),
        "torque_rmse_nm": _rms(torque),
        "torque_peak_nm": _maximum(np.abs(torque)),
        "torque_saturation_ratio": _mean(saturation),
        "applied_torque_at_limit_ratio": _mean(applied_saturation),
        "applied_torque_limit_violation_nm": _maximum(
            np.maximum(np.abs(torque) - limits, 0)
        ),
        "com_position_rmse_m": _rms(_norm(com - comref)),
        "com_speed_max_m_s": _maximum(_norm(comv)),
        "com_acceleration_max_m_s2": _maximum(_norm(acceleration)),
        "support_margin_planned_min_m": -_maximum(-planned_margin),
        "support_margin_actual_min_m": -_maximum(-actual_margin),
        "support_margin_reference_min_m": -_maximum(-reference_margin),
        "root_height_min_m": -_maximum(-height),
        "root_tilt_max_rad": _maximum(tilt),
        "fall_time_s": fall_time,
        "fall_observed": bool(np.isfinite(fall_time)),
        "fall_evaluation_applicable": mode != "A",
        "fall_minimum_root_height_m": float(minimum_root_height),
        "fall_maximum_root_tilt_rad": float(maximum_root_tilt),
        "fall_sustain_seconds": float(fall_sustain_seconds),
        "dynamic_feasibility_established": False,
        "contact_force_threshold_n": float(contact_threshold),
        "support_geometry": "足底矩形 x=[-0.055,0.15]、y=[-0.04,0.04] m 的世界水平凸包；CoM 投影几何诊断，不是 ZMP",
        "root_constraint": {
            "A": "逐帧写入全状态，接触力无动力学证明作用",
            "B1": "外部规定 Root，每步只对关节施加 PD",
            "B2": "初始化后 Root 自由，仅关节 PD",
        }[mode],
        "missing_arrays": missing,
    }
    # MJWarp 不保证硬执行速度上限，因此必须用实测状态单独检查，不能只检查配置。
    if "joint_velocity_limit" in trajectory:
        speed_limit = np.asarray(trajectory["joint_velocity_limit"], dtype=float)
        excess = np.maximum(np.abs(qd) - speed_limit, 0.)
        summary["joint_velocity_limit_excess_max_rad_s"] = _maximum(excess)
        summary["joint_velocity_limit_violation_ratio"] = _mean(excess > 1e-5)
    if "joint_position_limit" in trajectory:
        position_limit = np.asarray(trajectory["joint_position_limit"], dtype=float)
        excess = np.maximum(np.maximum(position_limit[:, 0] - q, q - position_limit[:, 1]), 0.)
        summary["joint_position_limit_excess_max_rad"] = _maximum(excess)
        summary["joint_position_limit_violation_ratio"] = _mean(excess > 1e-5)
    summary["joint_position_rmse_per_joint_rad"] = np.sqrt(np.nanmean((q - qref) ** 2, axis=0)).tolist()
    summary["joint_velocity_rmse_per_joint_rad_s"] = np.sqrt(np.nanmean((qd - qdref) ** 2, axis=0)).tolist()
    # 跌倒后仍保存全长结果，同时给出跌倒前诊断，避免只展示成功片段。
    before_fall = time < fall_time if np.isfinite(fall_time) else np.ones(count, dtype=bool)
    summary["before_fall_joint_position_rmse_rad"] = _rms((q - qref)[before_fall])
    summary["before_fall_foot_position_rmse_m"] = _rms(foot_position_error[before_fall])
    double_support = np.all(planned == 1, axis=1)
    phase_masks = {
        "swing": planned == 0,
        "stance": planned == 1,
        "double_support": np.broadcast_to(double_support[:, None], (count, 2)),
    }
    for name, mask in phase_masks.items():
        prefix = "phase_" + name + "_"
        summary.update(
            {
                prefix + "foot_samples": int(np.count_nonzero(mask)),
                prefix + "foot_position_rmse_m": _rms(foot_position_error[mask]),
                prefix + "foot_orientation_rmse_rad": _rms(foot_angle_error[mask]),
                prefix + "sole_clearance_min_m": -_maximum(-minimum_z[mask]),
                prefix + "sole_clearance_max_m": _maximum(minimum_z[mask]),
                prefix + "contact_mismatch_ratio": _mean(mismatch[mask]),
                prefix + "foot_tangential_speed_rmse_m_s": _rms(tangential_speed[mask]),
                prefix + "stance_slip_speed_rmse_m_s": _rms(planned_slip[mask]),
                prefix + "stance_displacement_max_m": _maximum(
                    planned_displacement[mask]
                ),
            }
        )
        frame_mask = np.any(mask, axis=1)
        summary[prefix + "joint_position_rmse_rad"] = _rms((q - qref)[frame_mask])
        summary[prefix + "joint_velocity_rmse_rad_s"] = _rms((qd - qdref)[frame_mask])
        summary[prefix + "root_position_rmse_m"] = _rms(root_position_error[frame_mask])
    for foot, label in enumerate(("left", "right")):
        summary[label + "_foot_position_rmse_m"] = _rms(foot_position_error[:, foot])
        summary[label + "_foot_orientation_rmse_rad"] = _rms(foot_angle_error[:, foot])
        summary[label + "_contact_mismatch_ratio"] = _mean(mismatch[:, foot])
    return summary, diagnostics
