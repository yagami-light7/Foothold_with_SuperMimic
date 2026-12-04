"""从合格直行样本选取稳定周期，按实际接触事件查询动作先验。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from .footstep import quaternion_yaw, rotate_xy, yaw_quaternion
from .gait import smooth
from .m36_library import DEFAULT_LIBRARY, MotionLibrary, PhaseAlignmentError
from .reference import continuous_quaternions, derivative


TAU = 2*np.pi


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _local_rotation(quaternion, heading):
    orient = Rotation.from_quat(quaternion, scalar_first=True)
    frame = Rotation.from_quat(yaw_quaternion(heading), scalar_first=True)
    return (frame.inv()*orient).as_rotvec()


def _cycle_candidates(library):
    candidates = []
    for row in library.flat:
        if row["generated_motion_type"] != "forward_walking":
            continue
        try:
            time, root, quat, joint, _, events, _, _, _ = library._read_body(row)
        except PhaseAlignmentError:
            continue
        velocity = derivative(joint, time)
        for i in range(len(events)-2):
            cycle = events[i:i+3]
            if tuple(e.foot_id for e in cycle) != ("left", "right", "left"):
                continue
            touchdown = [e.touchdown_time for e in cycle]
            half = np.diff(touchdown)
            duration = half.sum()
            a, b = np.searchsorted(time, [touchdown[0], touchdown[-1]])
            yaw = np.unwrap(quaternion_yaw(quat[a:b+1]))
            delta = rotate_xy(root[b, :2]-root[a, :2], yaw[0])
            # 保留完整左右摆动，排除短小挪步、明显转向或跨入收步的周期。
            if not (1.4 <= duration <= 2.8 and .20 <= delta[0] <= .65
                    and abs(delta[1]) < .08 and abs(yaw[-1]-yaw[0]) < .18):
                continue
            pos_diff, vel_diff = joint[b]-joint[a], velocity[b]-velocity[a]
            score = (_rms(pos_diff) + .10*_rms(vel_diff) + .15*abs(half[0]-half[1])
                     + .12*abs(2-duration))
            candidates.append((score, Path(row["path"]).name, i, a, b, pos_diff, vel_diff))
    return sorted(candidates, key=lambda row: row[:5])


def _periodic_spline(phase, values, seam_width):
    """在首尾小窗口对齐位姿及斜率；周期三次样条严格闭合至二阶。"""
    corrected = values.copy()
    midpoint = (values[0]+values[-1])/2
    velocity = derivative(values, phase)
    slope = (velocity[0]+velocity[-1])/2
    for i in (0, -1):
        delta_phase = (phase-phase[i])[:, None]
        blend = smooth(1-abs(delta_phase)/seam_width)
        correction = midpoint-values[i] + delta_phase*(slope-velocity[i])
        corrected += blend*correction
    corrected[0] = corrected[-1] = midpoint
    return CubicSpline(phase, corrected, axis=0, bc_type="periodic", extrapolate="periodic")


@dataclass(frozen=True)
class PeriodicPrior:
    source_clip: str
    standing_clip: str
    joint_names: tuple[str, ...]
    standing: dict
    source_time: np.ndarray
    phase_grid: np.ndarray
    event_phase: np.ndarray
    raw: np.ndarray
    spline: CubicSpline
    seam_width_rad: float
    seam_joint_velocity_raw_rad_s: np.ndarray
    selection: dict

    @property
    def _standing_vector(self):
        return np.r_[self.standing["joint_position"], self.standing["root_local_xy"],
                     self.standing["root_height"], self.standing["root_local_rotvec"]]

    def sample(self, time, events, *, step_kind, step_start_frame):
        """全局相位按实际离地／触地重定时，站立间隔保持相位与站姿。"""
        time = np.asarray(time, dtype=float)
        starts = np.asarray(step_start_frame, dtype=int)
        if time.ndim != 1 or len(time) < 3 or np.any(np.diff(time) <= 0) or not np.isfinite(time).all():
            raise ValueError("动作先验要求有限且严格递增的全局时间")
        if len(starts) != len(events) or len(step_kind) != len(events):
            raise ValueError("动作先验的步态事件、启动节点和步类型不一致")
        weight = np.zeros(len(time))
        first_left = bool(events) and events[0].foot_id == "left"
        # 周期从左脚触地开始；第一步若摆左脚，先查询从右脚触地开始的后半周期。
        phase_right = self.event_phase[2]
        before = phase_right if first_left else 0.
        knots_time, knots_phase = [float(time[0])], [before]
        cycle = 0

        def add(stamp, phase):
            if stamp <= knots_time[-1]+1e-10:
                if abs(stamp-knots_time[-1]) <= 1e-10 and abs(phase-knots_phase[-1]) <= 1e-10:
                    return
                raise ValueError("动作先验相位锚点重叠或倒序")
            knots_time.append(stamp)
            knots_phase.append(phase)

        previous = None
        for event, kind, start in zip(events, step_kind, starts, strict=True):
            if event.foot_id not in ("left", "right") or event.foot_id == previous:
                raise ValueError("动作先验要求左右脚严格交替")
            previous = event.foot_id
            lift, touchdown = event.lift_off_time, event.touchdown_time
            if not 0 <= start < len(time) or not time[start] < lift < touchdown <= time[-1]+1e-10:
                raise ValueError("动作先验的步态事件与时间节点不一致")
            left = event.foot_id == "left"
            offset = TAU*cycle
            add(float(time[start]), before)
            add(lift, offset+self.event_phase[3 if left else 1])
            before = offset+(TAU if left else phase_right)
            add(touchdown, before)
            cycle += int(left)
            stop = int(np.searchsorted(time, touchdown+1e-10))
            nodes = slice(start, stop)
            progress = (time[nodes]-time[start])/(touchdown-time[start])
            if kind == "start":
                weight[nodes] = smooth(progress)
            elif kind == "walk":
                weight[nodes] = 1.
            elif kind == "close":
                weight[nodes] = 1.-smooth(progress)
            else:
                raise ValueError(f"动作先验的未知步类型：{kind}")

        if events and step_kind[-1] != "close":
            # 有限截取可结束在一整步之后；截点延续该姿态，真实站立由收步渐出进入。
            weight[time > events[-1].touchdown_time+1e-10] = 1.
        add(float(time[-1]), before)
        phase = PchipInterpolator(knots_time, knots_phase)(time)
        packed = self._standing_vector + weight[:, None]*(self.spline(phase)-self._standing_vector)
        return _split(packed) | dict(phase=phase, weight=weight)

    def archive(self):
        """仅保存可核对的源数据、周期曲线、站姿、首尾误差与候选评分。"""
        fixed = _split(self.spline(self.phase_grid))
        raw = _split(self.raw)
        return fixed | {"raw_"+key: value for key, value in raw.items()} | self.selection | dict(
            phase=self.phase_grid, source_time=self.source_time, event_phase=self.event_phase,
            joint_names=np.asarray(self.joint_names), source_clip=self.source_clip, standing_clip=self.standing_clip,
            standing_joint_position=self.standing["joint_position"], standing_root_position=self.standing["root_position"],
            standing_root_quaternion=self.standing["root_quaternion"], standing_foot_position=self.standing["foot_position"],
            standing_foot_quaternion=self.standing["foot_quaternion"], seam_width_rad=self.seam_width_rad,
            seam_joint_position_raw_rad=raw["joint_position"][-1]-raw["joint_position"][0],
            seam_joint_velocity_raw_rad_s=self.seam_joint_velocity_raw_rad_s,
            seam_joint_position_periodic_rad=self.spline(TAU)[:21]-self.spline(0.)[:21],
            seam_joint_dphase_rad=self.spline(TAU, 1)[:21]-self.spline(0., 1)[:21],
        )


def _split(packed):
    return dict(joint_position=packed[:, :21], root_local_xy=packed[:, 21:23],
                root_height=packed[:, 23],
                root_local_quaternion=continuous_quaternions(
                    Rotation.from_rotvec(packed[:, 24:]).as_quat(scalar_first=True)))


def _standing(clip):
    if clip.events or not clip.contacts.all() or np.any(clip.collision_depth[0] > 1e-9):
        raise ValueError("站立先验须来自无摆腿、无碰撞的可靠双支撑")
    root, quaternion, feet = clip.root_position[0], clip.root_quaternion[0], clip.foot_position[0]
    heading = float(quaternion_yaw(quaternion))
    return dict(joint_position=clip.joint_position[0].copy(), root_position=root.copy(),
                root_quaternion=quaternion.copy(), foot_position=feet.copy(),
                foot_quaternion=clip.foot_quaternion[0].copy(), heading_yaw_rad=heading,
                root_local_xy=rotate_xy(root[:2]-feet[:, :2].mean(axis=0), -heading),
                root_height=float(root[2]-feet[:, 2].mean()), root_local_rotvec=_local_rotation(quaternion, heading))


def build_prior(robot, library_dir=DEFAULT_LIBRARY, *, standing_clip="standing_011", preferred_clip=None):
    """从合格平地库选择完整 L−R−L 触地周期，并提取局部姿态和相对支撑高度。"""
    library = MotionLibrary(robot, library_dir)
    candidates = _cycle_candidates(library)
    if preferred_clip is not None:
        # 只在初始化比较候选，合格时优先选固定源；原 M3.9 无此偏好。
        candidates.sort(key=lambda row: (row[1] != preferred_clip, row[0]))
    source = None
    for score, clip_id, i, a, b, _, seam_velocity in candidates:
        try:
            clip = library.load(clip_id)
        except (ValueError, FileNotFoundError):
            continue
        window = slice(a, b+1)
        contact = clip.contacts[window]
        if (np.min(clip.foot_ground_min_z[window][contact]) >= -.001
                and np.max(clip.collision_depth[window]) <= 1e-9
                and np.max(clip.metadata["stance_drift_m"]) < .002
                and clip.metadata["joint_margin_min_rad"] >= 0.
                and clip.metadata["velocity_margin_min_rad_s"] >= 0.):
            source = clip
            break
    if source is None:
        raise ValueError("没有完整、几何验收合格的直行周期")
    standing = _standing(library.load(standing_clip))
    time = source.time[window]
    interval = time[-1]-time[0]
    phase = TAU*(time-time[0])/interval
    first, middle, last = source.events[i:i+3]
    event_phase = TAU*(np.array([first.touchdown_time, middle.lift_off_time,
                                middle.touchdown_time, last.lift_off_time, last.touchdown_time])-time[0])/interval
    # 用同侧连续触地间的直线迁移剥离世界位置；保留相对脚步中线的前后和左右摆动。
    feet = source.foot_position[window]
    travel = feet[-1, 0, :2]-feet[0, 0, :2]
    yaw = float(np.arctan2(travel[1], travel[0]))
    standing_center = feet[0, :, :2].mean(axis=0)
    foot_offset = rotate_xy(feet[0, 0, :2]-standing_center, -yaw)
    center = feet[0, 0, :2]-rotate_xy(np.array([0., foot_offset[1]]), yaw)
    center_path = center+(phase/TAU)[:, None]*travel
    root = source.root_position[window]
    root_xy = rotate_xy(root[:, :2]-center_path, -yaw)
    weights = np.where(contact, source.support_weight[window], 0.)
    support_z = np.sum(weights*feet[:, :, 2], axis=1)/weights.sum(axis=1)
    root_rotation = _local_rotation(source.root_quaternion[window], yaw)
    raw = np.column_stack((source.joint_position[window], root_xy, root[:, 2]-support_z, root_rotation))
    seam_width_rad = TAU*.24/interval
    spline = _periodic_spline(phase, raw, seam_width_rad)
    selection = dict(candidate_count=len(candidates), selection_score=score, root_style_heading_rad=yaw,
                     source_travel_xy_m=travel, source_stance_drift_peak_m=np.max(source.metadata["stance_drift_m"]),
                     source_foot_clearance_min_m=np.min(source.foot_ground_min_z[window][contact]),
                     candidate_clip=np.array([row[1] for row in candidates[:8]]),
                     candidate_score=np.array([row[0] for row in candidates[:8]]))
    return PeriodicPrior(clip_id, standing_clip, tuple(robot.joint_names), standing, time, phase, event_phase,
                         raw, spline, seam_width_rad, seam_velocity, selection)
