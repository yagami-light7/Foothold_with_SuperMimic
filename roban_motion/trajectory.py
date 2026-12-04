"""将离散脚步变为五次连续摆动和 TCRS 根重建。"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .footstep import (
    Footstep,
    body_pose_at,
    plan_footsteps,
    unit_quaternion,
    validate_initial_state,
)
from .gait import GaitConfig, GaitParameters, build_schedule
from .root import reconstruct_root


def quintic(value: np.ndarray) -> np.ndarray:
    u = np.clip(np.asarray(value, dtype=float), 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def quaternion_slerp(start, finish, fraction) -> np.ndarray:
    """最短路径四元数插值；不逐轴插值 Euler 角。"""
    start, finish = unit_quaternion(start), unit_quaternion(finish)
    u = np.asarray(fraction)[..., None]
    dot = float(start @ finish)
    if dot < 0:
        finish, dot = -finish, -dot
    if dot > 0.9995:
        result = (1 - u) * start + u * finish
    else:
        angle = np.arccos(np.clip(dot, -1, 1))
        result = (
            np.sin((1 - u) * angle) * start + np.sin(u * angle) * finish
        ) / np.sin(angle)
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


@dataclass(frozen=True)
class PlanningTargets:
    time: np.ndarray
    left_foot_position: np.ndarray
    left_foot_quaternion: np.ndarray
    right_foot_position: np.ndarray
    right_foot_quaternion: np.ndarray
    root_position: np.ndarray
    root_quaternion: np.ndarray
    left_contact: np.ndarray
    right_contact: np.ndarray
    left_support_weight: np.ndarray
    right_support_weight: np.ndarray
    right_phase: np.ndarray
    gait_phase: np.ndarray
    swing_id: np.ndarray
    steps: tuple[Footstep, ...]
    actual_command: GaitParameters
    timings: dict[str, float]
    root_diagnostics: dict[str, np.ndarray]
    raw_reference: object

    @property
    def contacts(self) -> np.ndarray:
        return np.column_stack((self.left_contact, self.right_contact))


def foot_trajectory(
    time, initial_position, initial_quaternion, steps, height
) -> tuple[np.ndarray, np.ndarray]:
    """支撑段保持落脚位姿；摆动在起点、顶点和终点处具有零竖直速度。"""
    positions = np.repeat(initial_position[None], len(time), axis=0)
    quaternions = np.repeat(initial_quaternion[None], len(time), axis=0)
    previous, previous_q = initial_position.copy(), initial_quaternion.copy()
    for step in steps:
        target, target_q = step.target_position, step.target_quaternion.copy()
        if previous_q @ target_q < 0:
            target_q *= -1
        after = time >= step.touchdown_time
        positions[after], quaternions[after] = target, target_q
        mask = (time >= step.lift_off_time) & (time <= step.touchdown_time)
        u = (time[mask] - step.lift_off_time) / (
            step.touchdown_time - step.lift_off_time
        )
        s = quintic(u)
        positions[mask] = previous + s[:, None] * (target - previous)
        apex = max(previous[2], target[2]) + height
        rising = u <= 0.5
        z = np.empty_like(u)
        z[rising] = previous[2] + (apex - previous[2]) * quintic(2 * u[rising])
        z[~rising] = apex + (target[2] - apex) * quintic(2 * u[~rising] - 1)
        positions[mask, 2] = z
        quaternions[mask] = quaternion_slerp(previous_q, target_q, s)
        previous, previous_q = target.copy(), target_q
    return positions, quaternions


def plan_motion(
    command: GaitParameters,
    config: GaitConfig,
    initial_root_position,
    initial_root_quaternion,
    initial_foot_positions,
    initial_foot_quaternions,
    *,
    raw_reference,
    terrain=None,
) -> PlanningTargets:
    root, root_q, feet, feet_q = validate_initial_state(
        initial_root_position,
        initial_root_quaternion,
        initial_foot_positions,
        initial_foot_quaternions,
    )
    start = perf_counter()
    schedule = build_schedule(command, config)
    timings = {"phase_manager_s": perf_counter() - start}
    start = perf_counter()
    steps = plan_footsteps(schedule, config, root, root_q, feet, feet_q)
    timings["footstep_planning_s"] = perf_counter() - start
    start = perf_counter()
    left, left_q = foot_trajectory(
        schedule.time,
        feet[0],
        feet_q[0],
        [s for s in steps if s.foot_id == "left"],
        config.swing_height,
    )
    right, right_q = foot_trajectory(
        schedule.time,
        feet[1],
        feet_q[1],
        [s for s in steps if s.foot_id == "right"],
        config.swing_height,
    )
    timings["foot_trajectory_s"] = perf_counter() - start
    start = perf_counter()
    root_position, root_quaternion = body_pose_at(schedule.time, schedule, root, root_q)
    root_position, root_diagnostics = reconstruct_root(
        root_position,
        root_quaternion,
        np.stack((left, right), axis=1),
        np.stack((left_q, right_q), axis=1),
        np.column_stack((schedule.left_support_weight, schedule.right_support_weight)),
        raw_reference,
        terrain,
    )
    timings["root_reconstruction_s"] = perf_counter() - start
    return PlanningTargets(
        schedule.time,
        left,
        left_q,
        right,
        right_q,
        root_position,
        root_quaternion,
        schedule.left_contact,
        schedule.right_contact,
        schedule.left_support_weight,
        schedule.right_support_weight,
        schedule.right_phase,
        schedule.gait_phase,
        schedule.swing_id,
        steps,
        schedule.actual_command,
        timings,
        root_diagnostics,
        raw_reference,
    )
