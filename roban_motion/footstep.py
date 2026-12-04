"""依据带符号步长、交替步频和双脚几何生成 SE(2) 落脚点。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gait import GaitConfig, Schedule


def unit_quaternion(q: np.ndarray) -> np.ndarray:
    """校验并归一化 wxyz 四元数。"""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("四元数须为有限非零 wxyz 四维向量")
    return q / np.linalg.norm(q)


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(np.asarray(a), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quaternion_yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quaternion(yaw: np.ndarray) -> np.ndarray:
    yaw = np.asarray(yaw)
    return np.stack(
        (np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)),
        axis=-1,
    )


def rotate_xy(vector: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack(
        (
            c * vector[..., 0] - s * vector[..., 1],
            s * vector[..., 0] + c * vector[..., 1],
        ),
        axis=-1,
    )


def validate_initial_state(
    root_position, root_quaternion, foot_positions, foot_quaternions
) -> tuple:
    root_position, foot_positions = (
        np.asarray(root_position, dtype=float),
        np.asarray(foot_positions, dtype=float),
    )
    foot_quaternions = np.asarray(foot_quaternions, dtype=float)
    if (
        root_position.shape != (3,)
        or foot_positions.shape != (2, 3)
        or foot_quaternions.shape != (2, 4)
    ):
        raise ValueError("初始状态应为 root[3]、双脚[2,3]/[2,4]")
    if not np.isfinite(root_position).all() or not np.isfinite(foot_positions).all():
        raise ValueError("初始位置不能含非有限值")
    return (
        root_position.copy(),
        unit_quaternion(root_quaternion),
        foot_positions.copy(),
        np.stack([unit_quaternion(q) for q in foot_quaternions]),
    )


@dataclass(frozen=True)
class Footstep:
    foot_id: str
    target_position: np.ndarray
    target_quaternion: np.ndarray
    lift_off_time: float
    touchdown_time: float


def integrated_motion_time(time: np.ndarray, schedule: Schedule) -> np.ndarray:
    """只在完整交替步区间积分；起止站立段冻结名义前进与偏航。"""
    return np.clip(
        time - schedule.motion_start, 0, schedule.motion_end - schedule.motion_start
    )


def body_pose_at(
    time, schedule: Schedule, root_position, root_quaternion
) -> tuple[np.ndarray, np.ndarray]:
    """用 SE(2) 指数映射积分体速度，保持初始根倾斜和世界位置锚点。"""
    scalar = np.ndim(time) == 0
    time = np.atleast_1d(np.asarray(time, dtype=float))
    quaternion = unit_quaternion(root_quaternion)
    yaw0 = float(quaternion_yaw(quaternion))
    command = schedule.actual_command
    travel = integrated_motion_time(time, schedule)
    speed = command.step_length * command.step_frequency
    angle = command.wz * travel
    if abs(command.wz) < 1e-10:
        displacement = np.column_stack((speed * travel, np.zeros_like(travel)))
    else:
        displacement = np.column_stack(
            (
                speed * np.sin(angle) / command.wz,
                speed * (1 - np.cos(angle)) / command.wz,
            )
        )
    position = np.repeat(
        np.asarray(root_position, dtype=float)[None], len(time), axis=0
    )
    position[:, :2] += rotate_xy(displacement, yaw0)
    orientation = quaternion_multiply(yaw_quaternion(angle), quaternion)
    return (position[0], orientation[0]) if scalar else (position, orientation)


def plan_footsteps(
    schedule: Schedule,
    config: GaitConfig,
    initial_root_position,
    initial_root_quaternion,
    initial_foot_positions,
    initial_foot_quaternions,
    *,
    step_width_m: float | None = None,
    stance_centered: bool = False,
) -> tuple[Footstep, ...]:
    root, root_q, feet, feet_q = validate_initial_state(
        initial_root_position,
        initial_root_quaternion,
        initial_foot_positions,
        initial_foot_quaternions,
    )
    yaw0 = float(quaternion_yaw(root_q))
    offsets = rotate_xy(feet[:, :2] - root[:2], -yaw0)
    width = float(offsets[0, 1] - offsets[1, 1])
    if width <= 1e-8:
        raise ValueError("初始脚顺序应为左/右，且左脚位于体坐标左侧")
    if step_width_m is not None:
        if not np.isfinite(step_width_m) or step_width_m <= 0:
            raise ValueError("目标落脚宽度须为有限正数")
        # 共用实际起始中线，只替换新落脚的横向间距。实际初始双脚仍按各自输入位置。
        offsets[:, 1] = offsets[:, 1].mean() + np.array([.5, -.5])*step_width_m
        width = float(step_width_m)
    positions, orientations = feet.copy(), feet_q.copy()
    initial_stagger = abs(offsets[0, 0] - offsets[1, 0])
    path_origin = root.copy()
    if stance_centered:
        # 真首态保持不动；新落点以站姿中点为弧线原点，两脚只保留横向偏置。
        path_origin[:2] = feet[:, :2].mean(axis=0)
        offsets[:, 0] = 0.
        offsets[:, 1] = np.array([.5, -.5]) * width
    command = schedule.actual_command
    if not schedule.steps:
        return ()
    forward_bound = (
        2 * abs(command.step_length)
        + width * abs(np.sin(command.wz * command.step_period))
        + initial_stagger
    )
    result = []
    for event in schedule.steps:
        foot = int(event.foot_id == "right")
        support = 1 - foot
        target_time = event.touchdown_time
        body, body_q = body_pose_at(target_time, schedule, path_origin, root_q)
        yaw = float(quaternion_yaw(body_q))
        target = feet[foot].copy()
        target[:2] = body[:2] + rotate_xy(offsets[foot], yaw)
        support_yaw = float(quaternion_yaw(orientations[support]))
        relative = rotate_xy(target[:2] - positions[support, :2], -support_yaw)
        side = 1 if foot == 0 else -1
        if (
            abs(relative[0]) > forward_bound + 1e-9
            or not 0.5 * width <= side * relative[1] <= 1.75 * width
        ):
            raise ValueError("落脚目标超出由名义站宽和交替步长定义的保守包络")
        orientation = quaternion_multiply(yaw_quaternion(yaw - yaw0), feet_q[foot])
        result.append(
            Footstep(
                event.foot_id,
                target,
                orientation,
                event.lift_off_time,
                event.touchdown_time,
            )
        )
        positions[foot], orientations[foot] = target, orientation
    return tuple(result)
