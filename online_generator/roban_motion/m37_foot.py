"""从步态指令和真实初始脚独立生成正时相的平地目标。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .collision import CollisionDiagnostics
from .footstep import body_pose_at, plan_footsteps, quaternion_multiply, quaternion_yaw, validate_initial_state, yaw_quaternion
from .gait import build_schedule
from .reference import quaternion_error
from .root import NominalReference
from .support_geometry import SupportGeometry


def swing_kinematics(u, duration, start, goal, start_quaternion, goal_quaternion, clearance):
    """解析计算摆动位姿及一二阶时间导数，角速度和角加速度采用世界坐标。"""
    u = np.asarray(u, dtype=float)
    v = 1-u
    s = u**3*(10 + u*(-15 + 6*u))
    ds = 30*u**2*v**2
    dds = 60*u*v*(1-2*u)
    bump = 64*u**3*v**3
    dbump = 192*u**2*v**2*(1-2*u)
    ddbump = 384*u*v*((1-2*u)**2-u*v)
    distance = goal-start
    position = start + s[:, None]*distance
    velocity = ds[:, None]*distance/duration
    acceleration = dds[:, None]*distance/duration**2
    position[:, 2] += clearance*bump
    velocity[:, 2] += clearance*dbump/duration
    acceleration[:, 2] += clearance*ddbump/duration**2

    # 使用世界系相对旋转同一转轴的指数映射，避免跨 ±π 时绕远路。
    start_rotation = Rotation.from_quat(start_quaternion, scalar_first=True)
    goal_rotation = Rotation.from_quat(goal_quaternion, scalar_first=True)
    delta = (goal_rotation*start_rotation.inv()).as_rotvec()
    increment = Rotation.from_rotvec(s[:, None]*delta).as_quat(scalar_first=True)
    quaternion = quaternion_multiply(increment, start_quaternion)
    angular_velocity = ds[:, None]*delta/duration
    angular_acceleration = dds[:, None]*delta/duration**2
    return position, quaternion, velocity, acceleration, angular_velocity, angular_acceleration


def _frame_nodes(time, values):
    """事件必须位于采样节点，保证目标、相位与逆动力学使用同一边界。"""
    values = np.asarray(values, dtype=float)
    nodes = np.rint(values*50).astype(int)
    if np.any((nodes < 0) | (nodes >= len(time))) or not np.allclose(time[nodes], values, atol=1e-10, rtol=0):
        raise ValueError("目标离地、触地须对齐 50 Hz 采样点，请调整时序配置")
    return nodes


def plan_feet(model, command, gait, initial_root_position, initial_root_quaternion,
              initial_feet, initial_foot_quaternion, *, step_width_m, landing_clearance_m=.003,
              stance_centered=False):
    """从首态几何生成落脚与摆动，不访问源动作的后续足轨迹。"""
    if not np.isfinite(landing_clearance_m) or landing_clearance_m < 0:
        raise ValueError("落脚净空须为非负有限值")
    root, root_q, feet, foot_q = validate_initial_state(initial_root_position, initial_root_quaternion,
                                                           initial_feet, initial_foot_quaternion)
    schedule = build_schedule(command, gait)
    time, contacts = schedule.time, schedule.contacts
    lo = _frame_nodes(time, [event.lift_off_time for event in schedule.steps])
    td = _frame_nodes(time, [event.touchdown_time for event in schedule.steps])
    if len(lo) and (lo[0] == 0 or td[-1] == len(time)-1 or np.any(td-lo < 2) or np.any(lo[1:] <= td[:-1])):
        raise ValueError("独立足规划要求每次摆动有内部节点，且每段双支撑具有正时长")
    events = tuple(replace(event, lift_off_time=float(time[start]), touchdown_time=float(time[stop]))
                   for event, start, stop in zip(schedule.steps, lo, td))
    planned = plan_footsteps(schedule, gait, root, root_q, feet, foot_q, step_width_m=step_width_m,
                             stance_centered=stance_centered)
    steps = []
    for step, event in zip(planned, events):
        # 平地新落脚只保留水平航向，实给初始支撑脚仍保留原位姿。
        point = step.target_position.copy()
        point[2] = landing_clearance_m
        steps.append(replace(step, target_position=point,
                             target_quaternion=yaw_quaternion(quaternion_yaw(step.target_quaternion)),
                             lift_off_time=event.lift_off_time, touchdown_time=event.touchdown_time))
    position = np.broadcast_to(feet, (len(time), 2, 3)).copy()
    quaternion = np.broadcast_to(foot_q, (len(time), 2, 4)).copy()
    velocity, acceleration, angular_velocity, angular_acceleration = (
        np.zeros_like(position) for _ in range(4)
    )
    arrays = (position, quaternion, velocity, acceleration, angular_velocity, angular_acceleration)
    stance_position, stance_orientation = feet.copy(), foot_q.copy()
    expected_contacts = np.ones_like(contacts)
    for step, start, end in zip(steps, lo, td):
        side = int(step.foot_id == "right")
        expected_contacts[start+1:end, side] = False
        duration = time[end]-time[start]
        indices = slice(start, end+1)
        u = (time[indices]-time[start])/duration
        state = swing_kinematics(u, duration, stance_position[side], step.target_position,
                                 stance_orientation[side], step.target_quaternion, gait.swing_height)
        for target, values in zip(arrays, state):
            target[indices, side] = values
        stance_position[side] = step.target_position
        stance_orientation[side] = state[1][-1]
        position[end:, side] = stance_position[side]
        quaternion[end:, side] = stance_orientation[side]

    collision = CollisionDiagnostics(model)
    raw = NominalReference.from_model(model, collision)
    geometry = SupportGeometry.from_collision(collision, raw.sole_offset)
    sole_clearance = np.empty(contacts.shape)
    for side, vertices in enumerate(geometry.local_polygons):
        matrices = Rotation.from_quat(quaternion[:, side], scalar_first=True).as_matrix()
        sole_clearance[:, side] = position[:, side, 2]+(matrices[:, 2] @ vertices.T).min(axis=1)

    event_position_error = np.empty(len(steps))
    event_orientation_error = np.empty(len(steps))
    event_clearance_peak = np.empty(len(steps))
    for i, (step, start, end) in enumerate(zip(steps, lo, td)):
        side = int(step.foot_id == "right")
        event_position_error[i] = np.linalg.norm(position[end, side]-step.target_position)
        event_orientation_error[i] = quaternion_error(quaternion[end, side], step.target_quaternion)
        event_clearance_peak[i] = sole_clearance[start:end+1, side].max()

    # 连续接触的相邻帧必须同姿，解析导数在所有接触节点和摆动两端为零。
    still = contacts[:-1] & contacts[1:]
    drift = np.linalg.norm(np.diff(position, axis=0), axis=-1)
    angle_step = quaternion_error(quaternion[1:], quaternion[:-1])
    support_moving = np.r_[False, np.any(still & ((drift > 1e-10) | (angle_step > 1e-10)), axis=1)]
    derivative_nonzero = np.logical_or.reduce(tuple(np.linalg.norm(a, axis=-1) > 1e-9 for a in arrays[2:]))
    discontinuity = ((np.sum(quaternion[:-1]*quaternion[1:], axis=2) < 0).any(axis=1))
    reason = np.full(len(time), "", dtype="U40")
    reason[np.any(expected_contacts != contacts, axis=1)] = "contact_schedule_mismatch"
    reason[support_moving] = "support_pose_drift"
    reason[np.any(contacts & derivative_nonzero, axis=1)] = "nonzero_contact_derivative"
    reason[1:][discontinuity] = "foot_quaternion_discontinuous"
    reason[np.any(sole_clearance < -1e-6, axis=1)] = "sole_ground_penetration"
    for i, end in enumerate(td):
        if event_position_error[i] > 1e-10 or event_orientation_error[i] > 1e-10:
            reason[end] = "touchdown_pose_mismatch"
        elif event_clearance_peak[i] <= max(sole_clearance[lo[i], int(steps[i].foot_id == "right")], landing_clearance_m):
            reason[lo[i]+1:end] = "swing_clearance_missing"

    _, heading_quat = body_pose_at(time, schedule, root, root_q)
    return dict(time=time, events=events, footsteps=tuple(steps), contacts=contacts,
                support_weight=np.column_stack((schedule.left_support_weight, schedule.right_support_weight)),
                phase=schedule.gait_phase, position=position, quaternion=quaternion, velocity=velocity,
                acceleration=acceleration, angular_velocity=angular_velocity, angular_acceleration=angular_acceleration,
                sole_clearance_m=sole_clearance, support_height=np.where(contacts, position[..., 2], landing_clearance_m),
                valid_frames=reason == "", failure_reason=reason, lift_frame=lo, touchdown_frame=td,
                touchdown_position_error_m=event_position_error, touchdown_orientation_error_rad=event_orientation_error,
                swing_peak_clearance_m=event_clearance_peak, support_drift_m=np.where(still, drift, 0.),
                support_orientation_drift_rad=np.where(still, angle_step, 0.),
                foot_yaw_rad=np.unwrap(quaternion_yaw(quaternion), axis=0),
                heading_yaw_rad=np.unwrap(quaternion_yaw(heading_quat)))
