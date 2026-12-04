"""只读载入 PMT 的 Roban 平地动作库，并按完整接触事件对齐动作。"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline

from .collision import CollisionDiagnostics
from .footstep import quaternion_yaw, rotate_xy
from .gait import SwingEvent, smooth
from .reference import continuous_quaternions, quaternion_error
from .root import NominalReference


DEFAULT_LIBRARY = Path(__file__).resolve().parents[2] / "PMT/TCRS/outputs/roban_motion_dataset"
SIDES = ("left", "right")


class PhaseAlignmentError(ValueError):
    """源与目标事件无法在各自的时间区间内逐一对应。"""

    def __init__(self, reason):
        super().__init__(f"phase_alignment_failed: {reason}")


@dataclass(frozen=True)
class MotionClip:
    """世界 Z 向上、WXYZ、具名驱动关节和原 Roban 足底投影坐标。"""

    prior_id: str
    time: np.ndarray
    source_time: np.ndarray
    root_position: np.ndarray
    root_quaternion: np.ndarray
    joint_position: np.ndarray
    foot_position: np.ndarray
    foot_quaternion: np.ndarray
    contacts: np.ndarray
    events: tuple[SwingEvent, ...]
    phase: np.ndarray
    support_weight: np.ndarray
    com_position: np.ndarray
    hand_position: np.ndarray
    foot_ground_min_z: np.ndarray
    collision_depth: np.ndarray
    metadata: dict


def contact_events(time, contacts):
    """库标签为双接触边界，离地记最后一个接触点，触地记首个恢复接触点。"""
    contacts = np.asarray(contacts)
    if contacts.shape != (len(time), 2) or not np.isin(contacts, (0, 1)).all():
        raise PhaseAlignmentError("接触标签必须与原时间对齐且为二值")
    contacts = contacts.astype(bool)
    if not contacts.any(axis=1).all():
        raise PhaseAlignmentError("出现无可靠支撑的节点")
    if not (contacts[0].all() and contacts[-1].all()):
        raise PhaseAlignmentError("源片段需保留起止双支撑和完整摆动事件")
    swings = []
    for index, side in enumerate(SIDES):
        edges = np.flatnonzero(contacts[1:, index] != contacts[:-1, index])
        for lift, touchdown in edges.reshape(-1, 2):
            swings.append((float(time[lift]), float(time[touchdown+1]), side))
    swings.sort()
    if any(first[2] == second[2] or first[1] >= second[0]
           for first, second in zip(swings, swings[1:])):
        raise PhaseAlignmentError("平地片段须按左右交替并包含明确的双支撑")
    return tuple(SwingEvent(side, lo, td, index) for index, (lo, td, side) in enumerate(swings))


def schedule_arrays(time, events, fade_s=.12):
    """沿用开区间摆动标签，支撑权重在真实离地和触地边界作 C2 渐入渐出。"""
    if not np.isfinite(fade_s) or fade_s <= 0:
        raise ValueError("支撑权重的过渡时间须为正")
    time = np.asarray(time, dtype=float)
    contacts, support = np.ones((len(time), 2), dtype=bool), np.ones((len(time), 2))
    for event in events:
        foot = SIDES.index(event.foot_id)
        lo, td = event.lift_off_time, event.touchdown_time
        contacts[(time > lo+1e-9) & (time < td-1e-9), foot] = False
        ramp = np.where(time < lo, smooth((lo-time)/fade_s), smooth((time-td)/fade_s))
        support[:, foot] = np.minimum(support[:, foot], ramp)
    return contacts, support


def _kinematics(robot, position, orientation, joints, contacts, collision=None):
    """用具名关节和原 MJCF 计算真实足、手和全身质心，避免复用目标足。"""
    model = robot.mj
    data = mujoco.MjData(model)
    collision = collision or CollisionDiagnostics(robot)
    sole = NominalReference.from_model(robot, collision)
    feet = [model.body(name).id for name in robot.feet]
    hands = [model.body(name).id for name in ("l_handball", "r_handball")]
    base = model.body(robot.base).id
    n = len(position)
    foot_position, foot_quaternion = np.empty((n, 2, 3)), np.empty((n, 2, 4))
    com, hand = np.empty((n, 3)), np.empty((n, 2, 3))
    ground, depth = np.empty((n, 2)), np.empty((n, len(collision.categories)))
    for i in range(n):
        data.qpos[:3] = position[i]
        data.qpos[3:7] = orientation[i]
        data.qpos[robot.qpos_indices] = joints[i]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        foot_quaternion[i] = data.xquat[feet]
        hand[i], com[i] = data.xpos[hands], data.subtree_com[base]
        checks = collision.inspect_data(data, *contacts[i], com[i])
        ground[i], depth[i] = checks["foot_ground_min_z"], checks["collision_depth"]
        foot_position[i] = data.xpos[feet]
    for foot in range(2):
        foot_quaternion[:, foot] = continuous_quaternions(foot_quaternion[:, foot])
        foot_position[:, foot] = sole.sole_positions(foot_position[:, foot], foot_quaternion[:, foot], foot)
    return dict(foot_position=foot_position, foot_quaternion=foot_quaternion, com_position=com,
                hand_position=hand, foot_ground_min_z=ground, collision_depth=depth)


def _stance_drift(feet, contacts):
    """量化文件中已有计划接触与关节 FK 的几何一致性。"""
    peak = np.zeros(2)
    for foot in range(2):
        edges = np.flatnonzero(np.diff(contacts[:, foot], prepend=False, append=False))
        for begin, end in edges.reshape(-1, 2):
            distance = np.linalg.norm(feet[begin:end, foot]-feet[begin, foot], axis=1)
            peak[foot] = max(peak[foot], float(distance.max()))
    return peak


def _features(time, position, orientation, feet, foot_orientation, contacts, events):
    yaw = np.unwrap(quaternion_yaw(orientation))
    heading = (yaw[1:]+yaw[:-1])/2
    distance = rotate_xy(np.diff(position[:, :2], axis=0), -heading).sum(axis=0)
    count = len(events)
    if count > 1:
        cadence = 1/np.median(np.diff([event.touchdown_time for event in events]))
    elif count == 1:
        cadence = 1/(events[0].touchdown_time-events[0].lift_off_time)
    else:
        cadence = 0.
    widths = rotate_xy(feet[:, 0, :2]-feet[:, 1, :2], -yaw)[:, 1]
    start = events[0].lift_off_time if events else time[0]
    end = events[-1].touchdown_time if events else time[-1]
    turn = float(np.interp(end, time, yaw)-np.interp(start, time, yaw))
    # 选择转向类别时取落脚航向，避免源胸根转回原姿态的动作干扰转向判定。
    foot_yaw = quaternion_yaw(foot_orientation)
    foot_indices = [SIDES.index(event.foot_id) for event in events]
    touchdown_indices = np.searchsorted(time, [event.touchdown_time for event in events])
    anchor_yaw = np.arctan2(np.sin(foot_yaw[0]).mean(), np.cos(foot_yaw[0]).mean())
    sequence = np.unwrap(np.r_[anchor_yaw, foot_yaw[touchdown_indices, foot_indices]])
    target_turn = float(sequence[-1]-sequence[0])
    return dict(sample_rate_hz=float(1/np.median(np.diff(time))), duration_s=float(time[-1]-time[0]),
                step_frequency=float(cadence), step_length=float(distance[0]/count) if count else 0.,
                lateral_displacement_m=float(distance[1]), yaw_rate=target_turn/(end-start),
                yaw_change_rad=target_turn, root_yaw_change_rad=turn, root_yaw_rate=turn/(end-start),
                step_width_m=float(np.median(widths[contacts.all(axis=1)])),
                first_swing=events[0].foot_id if count else "", event_count=count)


class MotionLibrary:
    """从清单索引已接收的平地样本，使用源标签和原模型核查数据契约。"""

    def __init__(self, robot, path=DEFAULT_LIBRARY):
        self.robot = robot
        self.path = Path(path).resolve()
        manifest = self.path / "dataset_manifest.json"
        self.rows = list(json.loads(manifest.read_text(encoding="utf-8"))["samples"])
        self.flat = [row for row in self.rows if row["mode"] == "flat" and row["accepted"]]
        self._basic = {}
        self._collision = None

    def _safe_path(self, name):
        destination = (self.path / name).resolve()
        if self.path not in destination.parents:
            raise ValueError("动作库文件超出数据目录")
        return destination

    def _row(self, clip_id):
        text = str(clip_id)
        matched = [row for row in self.flat if text in
                   (row["scene_id"], row["path"], row["loader_alias"], Path(row["path"]).name,
                    str(self.path / row["path"]), str(self.path / row["loader_alias"]))]
        if len(matched) != 1:
            raise ValueError(f"找不到唯一的已接收平地动作 {clip_id}")
        return matched[0]

    def _read_body(self, row):
        path = self._safe_path(row["loader_alias"])
        with np.load(path, allow_pickle=False) as data:
            if (data["quaternion_order"].item() != "wxyz" or data["root_body_name"].item() != self.robot.base
                    or data["coordinate_frame"].item() != "world_Z_up_metres"
                    or data["fps"].item() != 50.):
                raise ValueError(f"动作库时间、根节点或空间坐标不符合 Roban 契约 {path}")
            time = data["time_s"]
            names = tuple(map(str, data["joint_names"]))
            if (len(names) != len(self.robot.joint_names) or set(names) != set(self.robot.joint_names)
                    or time.ndim != 1 or len(time) < 3 or not np.all(np.isfinite(time))
                    or abs(time[0]) > 1e-9 or not np.allclose(np.diff(time), .02, rtol=0, atol=1e-9)):
                raise ValueError(f"动作库采样或具名关节不符合 Roban 契约 {path}")
            order = [names.index(name) for name in self.robot.joint_names]
            joint = data["joint_pos"][:, order]
            position = data["root_pos"]
            orientation = continuous_quaternions(data["root_quat"])
            contacts = data["contact"]
            if (position.shape != (len(time), 3) or orientation.shape != (len(time), 4)
                    or joint.shape != (len(time), len(names)) or not np.isfinite(position).all()
                    or not np.isfinite(joint).all()):
                raise ValueError(f"动作库位姿数组不完整 {path}")
            events = contact_events(time, contacts)
            contacts = contacts.astype(bool)
            body_names = list(data["body_names"])
            foot_ids = [body_names.index(name) for name in self.robot.feet]
            archived_ankles = data["body_pos_w"][:, foot_ids].copy()
            archived_foot_q = data["body_quat_w"][:, foot_ids].copy()
            provenance = dict(body_path=str(path), source_path=str(data["source_path"].item()),
                              source_category=row["source_category"], category=row["generated_motion_type"],
                              source_frame_range=tuple(row["source_range"]), scene_id=row["scene_id"], split=row["split"],
                              contact_semantics=str(data["contact_semantics"].item()),
                              contact_confidence=np.asarray(data["contact_confidence"], dtype=float),
                              contact_valid=np.asarray(data["contact_valid"], dtype=bool),
                              original_source_time=data["source_times_s"])
        return time, position, orientation, joint, contacts, events, archived_ankles, archived_foot_q, provenance

    def _description(self, row):
        identity = row["scene_id"]
        if identity not in self._basic:
            time, position, orientation, _, contacts, events, feet, feet_q, _ = self._read_body(row)
            metrics = _features(time, position, orientation, feet, feet_q, contacts, events)
            self._basic[identity] = metrics
        return self._basic[identity]

    def inventory(self):
        """扫描全部已接收平地片段，明确保存无法用完整摆动描述的条目。"""
        for row in self.flat:
            group = dict(clip_id=Path(row["path"]).name, category=row["generated_motion_type"],
                         source_category=row["source_category"], split=row["split"])
            try:
                yield group | self._description(row)
            except PhaseAlignmentError as error:
                yield group | {"phase_error": str(error)}

    def select(self, category, *, step_length=None, step_frequency=None, yaw_rate=None, first_swing=None,
               event_count=None, step_width=None):
        """先精确匹配运动类别、摆脚顺序和方向，再比较目标的尺度与相位频率。"""
        started = perf_counter()
        fields = ((step_length, "step_length", .10), (step_frequency, "step_frequency", .25),
                  (yaw_rate, "yaw_rate", .12), (step_width, "step_width_m", .04))
        if any(value is not None and not np.isfinite(value) for value, _, _ in fields):
            raise ValueError("动作选择的比较参数必须有限")
        candidates = []
        for row in self.flat:
            if row["generated_motion_type"] != category:
                continue
            try:
                values = self._description(row)
            except PhaseAlignmentError:
                continue
            if first_swing is not None and values["first_swing"] != first_swing:
                continue
            if event_count is not None and values["event_count"] != event_count:
                continue
            if (yaw_rate is not None and yaw_rate != 0 and category in ("in_place_turning", "turning_walking")
                    and yaw_rate*values["yaw_rate"] <= 0):
                continue
            distance = sum(((value-values[key])/scale)**2 for value, key, scale in fields if value is not None)
            candidates.append((distance, row["path"], row))
        if not candidates:
            raise ValueError(f"no_matching_motion_prior: {category} 没有符合事件、摆脚或航向的片段")
        score, _, row = min(candidates)
        selection_s = perf_counter()-started
        clip = self.load(row["scene_id"])
        clip.metadata.update(selection_s=selection_s, selection_score=score, matching_clips=len(candidates))
        return clip

    def load(self, clip_id):
        started = perf_counter()
        row = self._row(clip_id)
        time, position, orientation, joint, contacts, events, ankles, ankle_q, metadata = self._read_body(row)
        folder = self._safe_path(row["path"])
        schedule_path = self._safe_path(folder / row.get("file_paths", {}).get("contact_schedule.npz", "contact_schedule.npz"))
        with np.load(schedule_path, allow_pickle=False) as schedule:
            if (not np.array_equal(schedule["time_s"], time) or not np.array_equal(schedule["contact_mask"], contacts)
                    or schedule["fps"].item() != 50.):
                raise ValueError(f"动作库接触标签与全身参考不一致 {folder}")
            phase = schedule["phase"]
        if phase.shape != contacts.shape or not np.isfinite(phase).all() or not np.all((phase >= 0) & (phase <= 1)):
            raise ValueError(f"动作库相位无效 {folder}")
        if self._collision is None:
            self._collision = CollisionDiagnostics(self.robot)
        fk = _kinematics(self.robot, position, orientation, joint, contacts, self._collision)
        sole = NominalReference.from_model(self.robot, self._collision)
        original_sole = np.stack([sole.sole_positions(ankles[:, foot], ankle_q[:, foot], foot)
                                  for foot in range(2)], axis=1)
        position_error = float(np.linalg.norm(fk["foot_position"]-original_sole, axis=2).max())
        rotation_error = float(quaternion_error(fk["foot_quaternion"], ankle_q).max())
        if position_error > 2e-5 or rotation_error > 2e-4:
            raise ValueError(f"库足姿态与本项目原模型 FK 不一致 {folder}")
        reconstructed_contacts, weights = schedule_arrays(time, events)
        if not np.array_equal(reconstructed_contacts, contacts):
            raise PhaseAlignmentError("事件无法逐帧重建源支持序列")
        metadata.update(_features(time, position, orientation, fk["foot_position"], fk["foot_quaternion"], contacts, events))
        metadata.update(clip_id=folder.name, load_s=perf_counter()-started, selection_s=0.,
                        contact_origin="library_planned_labels", source_fk_foot_error_m=position_error,
                        source_fk_foot_error_rad=rotation_error, stance_drift_m=_stance_drift(fk["foot_position"], contacts),
                        joint_margin_min_rad=float(np.min(np.minimum(joint-self.robot.limits[:,0], self.robot.limits[:,1]-joint))),
                        velocity_margin_min_rad_s=float(np.min(self.robot.velocity_limits-abs(np.diff(joint, axis=0)/.02))))
        return MotionClip(folder.name, time, time.copy(), position, orientation, joint, contacts=contacts,
                          events=events, phase=phase % 1., support_weight=weights, metadata=metadata, **fk)


def phase_time_map(source_time, source_events, target_time, target_events):
    """每个事件严格命中，公共正首尾斜率及五次余量使映射单调且 C2。"""
    source_time, target_time = (np.asarray(time, dtype=float) for time in (source_time, target_time))
    for time in (source_time, target_time):
        if (time.ndim != 1 or len(time) < 3 or not np.isfinite(time).all()
                or np.any(np.diff(time) <= 0)):
            raise PhaseAlignmentError("采样时间必须有限且严格递增")
    if tuple(e.foot_id for e in source_events) != tuple(e.foot_id for e in target_events):
        raise PhaseAlignmentError("左右脚事件数量或顺序不同")

    def knots(time, events):
        return np.r_[time[0], [stamp for e in events for stamp in (e.lift_off_time, e.touchdown_time)], time[-1]]

    x, y = knots(target_time, target_events), knots(source_time, source_events)
    dx, dy = np.diff(x), np.diff(y)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or min(dx.min(), dy.min()) <= 1e-9:
        raise PhaseAlignmentError("离地、触地与首尾需存在明确顺序和正相位区间")
    rate = (dy/dx).min()
    interval = np.clip(np.searchsorted(x, target_time, side="right")-1, 0, len(dx)-1)
    elapsed = target_time-x[interval]
    fraction = elapsed/dx[interval]
    return y[interval] + rate*elapsed + (dy[interval]-rate*dx[interval])*smooth(fraction)


def align_motion(clip, target_time, target_events, robot):
    """同一连续映射应用于根和所有关节，按复算 FK 得到对齐后的来源足。"""
    start = perf_counter()
    time = np.asarray(target_time, dtype=float)
    target_events = tuple(target_events)
    mapped = phase_time_map(clip.time, clip.events, time, target_events)
    if not np.allclose(np.diff(time), .02, rtol=0, atol=1e-9):
        raise PhaseAlignmentError("目标全身参考必须使用 50 Hz 时间轴")
    contacts, weights = schedule_arrays(time, target_events)
    meta = dict(clip.metadata)
    if np.array_equal(time, clip.time) and target_events == clip.events:
        meta.update(alignment_s=perf_counter()-start, alignment_identity=True)
        return replace(clip, metadata=meta)
    position = PchipInterpolator(clip.time, clip.root_position, axis=0)(mapped)
    joints = PchipInterpolator(clip.time, clip.joint_position, axis=0)(mapped)
    rotation = RotationSpline(clip.time, Rotation.from_quat(clip.root_quaternion[:, [1, 2, 3, 0]]))
    quaternion = continuous_quaternions(rotation(mapped).as_quat()[:, [3, 0, 1, 2]])
    source_time = PchipInterpolator(clip.time, clip.source_time)(mapped)
    phase = PchipInterpolator(clip.time, np.unwrap(2*np.pi*clip.phase, axis=0), axis=0)(mapped)/(2*np.pi)
    fk = _kinematics(robot, position, quaternion, joints, contacts)
    meta.update(alignment_s=perf_counter()-start, alignment_identity=False)
    return replace(clip, time=time, source_time=source_time, root_position=position, root_quaternion=quaternion,
                   joint_position=joints, contacts=contacts, events=target_events, phase=phase % 1.,
                   support_weight=weights, metadata=meta, **fk)
