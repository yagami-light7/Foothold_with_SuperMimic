"""在连续整数时钟上管理可变步态，并生成锁定支撑足的目标。"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .collision import CollisionDiagnostics
from .footstep import Footstep, quaternion_yaw, rotate_xy, validate_initial_state, yaw_quaternion
from .gait import GaitParameters, SwingEvent
from .m36_library import SIDES, schedule_arrays
from .m36_root import se2_compose, se2_exp
from .m37_foot import swing_kinematics
from .reference import quaternion_error
from .root import NominalReference
from .support_geometry import SupportGeometry


SAMPLE_RATE = 50


def _tick(seconds):
    value = float(seconds) * SAMPLE_RATE
    if not np.isfinite(value) or abs(value-round(value)) > 1e-7:
        raise ValueError("时刻必须对齐 50 Hz 整数网格")
    return round(value)


def _command_array(command):
    return command.step_length, command.step_frequency, command.swing_ratio, command.wz


@dataclass(frozen=True)
class ActiveStep:
    """一步一经登记就保存足、指令和三个完整采样边界。"""

    side: int
    start: int
    lift: int
    touchdown: int
    command: GaitParameters
    kind: str


@dataclass(frozen=True)
class GaitState:
    frame: int
    phase_unwrapped_rad: float
    foot_phase: tuple[float, float]
    contacts: tuple[bool, bool]
    swing_foot: str | None
    next_swing_foot: str
    active_step: ActiveStep | None
    active_command: GaitParameters
    pending_command: GaitParameters
    mode: str


class GaitManager:
    """每调用一次推进一个 50 Hz 节点，在新交替步边界接受最新请求。"""

    def __init__(self, first_swing="left", initial_prepare_s=0.):
        if first_swing not in SIDES or initial_prepare_s < 0.:
            raise ValueError("首摆脚或准备时间无效")
        self.first = SIDES.index(first_swing)
        self.prepare = _tick(initial_prepare_s)
        self.events: list[ActiveStep] = []
        self.state = None
        self._executing = None
        self._was_moving = False
        self._period_remainder = 0.
        self._completed = 0
        self._last_move = None

    def _activate(self, frame, command, kind, end_frame):
        # 累计量化余数，使非整数周期的长期触地频率跟随请求。
        ideal = SAMPLE_RATE / command.step_frequency + self._period_remainder
        period = round(ideal)
        if period < 4:
            raise ValueError("当前步频无法在 50 Hz 上容纳足够的接触和摆动节点")
        if abs(command.wz)*period/SAMPLE_RATE > .25 + 1e-8:
            raise ValueError("实测单步偏航超过 M3.7.1 的 0.25 rad 限制")
        if end_frame is not None and frame + period > end_frame:
            return
        self._period_remainder = ideal - period
        # 双支撑至少经过一条有效采样区间；两个端点保持接触。
        swing = int(np.clip(round(2*command.swing_ratio*period), 2, period-1))
        side = (self.first + self._completed) % 2
        # 外部指令对象可能重复使用，活动步保存生效时的参数快照。
        step = ActiveStep(side, frame, frame+period-swing, frame+period,
                          GaitParameters(*_command_array(command)), kind)
        self.events.append(step)
        self._executing = step

    def advance(self, requested, *, end_frame=None):
        """站立时保持相位，停止先完成已登记步，再原地合拢另一只脚。"""
        frame = 0 if self.state is None else self.state.frame+1
        ready = self._executing
        if ready is not None and frame == ready.touchdown:
            self._completed += 1
            self._was_moving = ready.kind != "close"
            if not self._was_moving:
                self._period_remainder = 0.
            self._executing = None
        if self._executing is None and frame >= self.prepare:
            if requested.step_frequency > 0.:
                kind = "walk" if self._was_moving else "start"
                self._activate(frame, requested, kind, end_frame)
                if self._executing is not None:
                    self._last_move = self._executing.command
            elif self._was_moving:
                last = self._last_move
                closing = GaitParameters(0., last.step_frequency, last.swing_ratio, 0.)
                self._activate(frame, closing, "close", end_frame)
        step = self._executing
        active = GaitParameters(0., 0., requested.swing_ratio, 0.) if step is None else step.command
        swing = step.side if step is not None and step.lift < frame < step.touchdown else -1
        fraction = 0. if step is None else (frame-step.start)/(step.touchdown-step.start)
        phase = pi*(self._completed+fraction)
        left = ((self._completed+fraction+self.first)/2.) % 1.
        if step is None:
            mode = "STANDING"
        elif step.kind == "close" or requested.step_frequency == 0.:
            mode = "STOPPING"
        else:
            mode = "STARTING" if step.kind == "start" else "WALKING"
        next_side = (self.first + self._completed + int(step is not None)) % 2
        self.state = GaitState(frame, phase, (left, (left+.5) % 1.), (swing != 0, swing != 1),
                               SIDES[swing] if swing >= 0 else None, SIDES[next_side],
                               step, active, requested, mode)
        return self.state


def _schedule(time, command_segments, first_swing, initial_prepare_s):
    rows = np.asarray(command_segments, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 5 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("步态指令行应为 [t, 步长, 步频, 摆动比例, 偏航率]")
    start_frames = np.array([_tick(value) for value in rows[:, 0]])
    if start_frames[0] != 0 or np.any(np.diff(start_frames) <= 0) or start_frames[-1] >= len(time):
        raise ValueError("指令应从零开始严格递增，且不得超出参考时长")
    commands = tuple(GaitParameters(*row) for row in rows[:, 1:])
    ids = np.searchsorted(start_frames, np.arange(len(time)), side="right")-1
    manager = GaitManager(first_swing, initial_prepare_s)
    states = tuple(manager.advance(commands[i], end_frame=len(time)-1) for i in ids)
    steps = tuple(manager.events)
    phase = np.array([state.phase_unwrapped_rad for state in states])
    period = np.array([state.active_step.touchdown-state.active_step.start if state.active_step else 0
                       for state in states])
    events = tuple(SwingEvent(SIDES[step.side], float(time[step.lift]), float(time[step.touchdown]), i)
                   for i, step in enumerate(steps))
    return steps, dict(
        time=time, events=events, lift_frame=np.array([step.lift for step in steps], dtype=int),
        touchdown_frame=np.array([step.touchdown for step in steps], dtype=int),
        lift_off_time=np.array([event.lift_off_time for event in events]),
        touchdown_time=np.array([event.touchdown_time for event in events]),
        swing_foot=np.array([event.foot_id for event in events], dtype="U5"),
        step_start_frame=np.array([step.start for step in steps], dtype=int),
        step_kind=np.array([step.kind for step in steps], dtype="U5"),
        step_effective_swing_ratio=np.array([.5*(step.touchdown-step.lift)/(step.touchdown-step.start)
                                             for step in steps]),
        command_change_frame=start_frames,
        requested_command=rows[ids, 1:].copy(),
        active_command=np.array([_command_array(state.active_command) for state in states]),
        effective_frequency_hz=np.divide(SAMPLE_RATE, period, where=period>0, out=np.zeros(len(period))),
        gait_state=np.array([state.mode for state in states]),
        phase=np.array([state.foot_phase for state in states]), phase_unwrapped_rad=phase,
        contacts=np.array([state.contacts for state in states], dtype=bool),
    )


def _plan_steps(time, steps, root_q, feet, foot_q, width, clearance):
    yaw0 = float(quaternion_yaw(root_q))
    local = rotate_xy(feet[:, :2]-feet[:, :2].mean(axis=0), -yaw0)
    if local[0, 1] <= local[1, 1]:
        raise ValueError("左脚须位于首态身体航向的左侧")
    toe_heading = quaternion_yaw(foot_q) - yaw0
    center = np.r_[feet[:, :2].mean(axis=0), yaw0]
    course = np.broadcast_to(center, (len(time), 3)).copy()
    footsteps, land_centers = [], []
    for step in steps:
        duration = (step.touchdown-step.start)/SAMPLE_RATE
        twist = np.array([step.command.step_length, 0., step.command.wz*duration])
        nodes = slice(step.start, step.touchdown+1)
        progress = np.linspace(0., 1., step.touchdown-step.start+1)
        course[nodes] = se2_compose(center, se2_exp(progress[:, None]*twist))
        center = course[step.touchdown].copy()
        course[step.touchdown+1:] = center
        # 复用 stance-centered 的横向双轨，进入新指令时沿上一触地中心接续。
        lane = np.array([0., (0.5-step.side)*width])
        point = np.r_[center[:2]+rotate_xy(lane, center[2]), clearance]
        quat = yaw_quaternion(center[2]+toe_heading[step.side])
        footsteps.append(Footstep(SIDES[step.side], point, quat,
                                  float(time[step.lift]), float(time[step.touchdown])))
        land_centers.append(center)
    return tuple(footsteps), course, np.asarray(land_centers).reshape(-1, 3)


def _sample_feet(model, data, steps, footsteps, feet, foot_q, height, clearance):
    time = data["time"]
    position = np.broadcast_to(feet, (len(time), 2, 3)).copy()
    quaternion = np.broadcast_to(foot_q, (len(time), 2, 4)).copy()
    arrays = (position, quaternion, *(np.zeros_like(position) for _ in range(4)))
    swing_progress = np.zeros((len(time), 2))
    contacts, weights = schedule_arrays(time, data["events"])
    for step, goal in zip(steps, footsteps, strict=True):
        side, lift, touch = step.side, step.lift, step.touchdown
        nodes = slice(lift, touch+1)
        progress = np.linspace(0, 1, touch-lift+1)
        samples = swing_kinematics(progress, time[touch]-time[lift], position[lift, side], goal.target_position,
                                   quaternion[lift, side], goal.target_quaternion, height)
        for out, sample in zip(arrays, samples, strict=True):
            out[nodes, side] = sample
        position[touch:, side] = goal.target_position
        quaternion[touch:, side] = samples[1][-1]
        swing_progress[nodes, side] = progress

    collision = CollisionDiagnostics(model)
    raw = NominalReference.from_model(model, collision)
    geometry = SupportGeometry.from_collision(collision, raw.sole_offset)
    sole_clearance = np.empty(contacts.shape)
    for side, vertices in enumerate(geometry.local_polygons):
        matrix = Rotation.from_quat(quaternion[:, side], scalar_first=True).as_matrix()
        sole_clearance[:, side] = position[:, side, 2]+(matrix[:, 2] @ vertices.T).min(axis=1)

    still = contacts[:-1] & contacts[1:]
    drift = np.where(still, np.linalg.norm(np.diff(position, axis=0), axis=-1), 0.)
    angle_drift = np.where(still, quaternion_error(quaternion[1:], quaternion[:-1]), 0.)
    nonzero = np.logical_or.reduce([np.linalg.norm(array, axis=-1) > 1e-9 for array in arrays[2:]])
    reason = np.full(len(time), "", dtype="U40")
    reason[(data["contacts"] != contacts).any(axis=1)] = "contact_schedule_mismatch"
    reason[1:][np.any((drift>1e-10) | (angle_drift>1e-10), axis=1)] = "support_pose_drift"
    reason[(contacts & nonzero).any(axis=1)] = "nonzero_contact_derivative"
    reason[1:][(np.sum(quaternion[1:]*quaternion[:-1], axis=2) < 0).any(axis=1)] = "foot_quaternion_discontinuous"
    reason[(sole_clearance < -1e-6).any(axis=1)] = "sole_ground_penetration"
    touchdown_errors, angle_errors, clearance_peaks = [], [], []
    for step, goal in zip(steps, footsteps, strict=True):
        side, lift, touch = step.side, step.lift, step.touchdown
        error = float(np.linalg.norm(position[touch, side]-goal.target_position))
        angle = float(quaternion_error(quaternion[touch, side], goal.target_quaternion))
        peak = float(np.max(sole_clearance[lift:touch+1, side]))
        touchdown_errors.append(error)
        angle_errors.append(angle)
        clearance_peaks.append(peak)
        if error > 1e-10 or angle > 1e-10:
            reason[touch] = "touchdown_pose_mismatch"
        if peak <= max(sole_clearance[lift, side], clearance):
            reason[lift+1:touch] = "swing_clearance_missing"

    return dict(position=position, quaternion=quaternion, velocity=arrays[2], acceleration=arrays[3],
                angular_velocity=arrays[4], angular_acceleration=arrays[5], support_weight=weights,
                support_height=np.where(contacts, position[..., 2], clearance),
                sole_clearance_m=sole_clearance, valid_frames=reason == "", failure_reason=reason,
                support_drift_m=drift, support_orientation_drift_rad=angle_drift,
                touchdown_position_error_m=np.array(touchdown_errors), touchdown_orientation_error_rad=np.array(angle_errors),
                swing_peak_clearance_m=np.array(clearance_peaks), swing_progress=swing_progress,
                foot_yaw_rad=np.unwrap(quaternion_yaw(quaternion), axis=0))


def plan_continuous_feet(model, duration, command_segments, initial_root_position,
                        initial_root_quaternion, initial_feet, initial_foot_quaternion,
                        *, step_width_m=.24, swing_height=.05, landing_clearance_m=.003,
                        first_swing="left", initial_prepare_s=0.):
    """在整段全局时钟上一次给出相位、接触、SE(2) 落脚与 C2 足轨迹。"""
    tick_count = _tick(duration)
    if tick_count < 2 or initial_prepare_s > duration:
        raise ValueError("轨迹时长或准备时长无效")
    if (not np.isfinite([step_width_m, swing_height, landing_clearance_m]).all()
            or min(step_width_m, swing_height) <= 0. or landing_clearance_m < 0.):
        raise ValueError("步宽、摆动高度或落脚净空无效")
    _, root_q, feet, foot_q = validate_initial_state(initial_root_position, initial_root_quaternion,
                                                     initial_feet, initial_foot_quaternion)
    time = np.arange(tick_count+1)/SAMPLE_RATE
    started = perf_counter()
    steps, data = _schedule(time, command_segments, first_swing, initial_prepare_s)
    gait_s = perf_counter()-started
    started = perf_counter()
    footsteps, center, land_centers = _plan_steps(time, steps, root_q, feet, foot_q, step_width_m, landing_clearance_m)
    footstep_s = perf_counter()-started
    started = perf_counter()
    feet_data = _sample_feet(model, data, steps, footsteps, feet, foot_q, swing_height, landing_clearance_m)
    trajectory_s = perf_counter()-started
    return data | feet_data | dict(footsteps=footsteps, center_pose=center, step_center_pose=land_centers,
                                   heading_yaw_rad=center[:, 2], timing_gait_s=gait_s,
                                   timing_footstep_s=footstep_s, timing_foot_trajectory_s=trajectory_s)
