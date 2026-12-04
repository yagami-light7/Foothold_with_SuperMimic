"""有界足步预测、接触对齐的周期先验和局部 Root 高度投影。"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.interpolate import BPoly, CubicHermiteSpline
from scipy.spatial.transform import Rotation

from .footstep import quaternion_multiply, quaternion_yaw, rotate_xy, yaw_quaternion
from .gait import GaitParameters, smooth
from .m36_root import se2_compose, se2_exp, se2_inverse, se2_log
from .m37_foot import swing_kinematics
from .m39_gait import ActiveStep, GaitManager, GaitState
from .m39_prior import TAU
from .optimization.qp_solver import solve_qp


DT = .02
STAND = GaitParameters(0., 0., .4, 0.)


@dataclass(frozen=True, slots=True)
class PlannedStep:
    timing: ActiveStep
    centers: np.ndarray
    position: np.ndarray
    quaternion: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    phase: np.ndarray
    phase_rate: np.ndarray
    style_weight: np.ndarray
    style_weight_rate: np.ndarray


@dataclass(frozen=True, slots=True)
class FootNode:
    tick: int
    gait: GaitManager
    state: GaitState
    center: np.ndarray
    stance_pos: np.ndarray
    stance_quat: np.ndarray
    stance_since: tuple
    step: PlannedStep | None
    landed: PlannedStep | None
    position: np.ndarray
    quaternion: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    weight: np.ndarray
    progress: np.ndarray
    phase: float
    phase_rate: float
    style_weight: float
    style_weight_rate: float
    reverse: bool


class RollingFeet:
    """按节点推进 M3.9 时钟，每个状态快照仅保留当前步及两个固定站位。"""

    def __init__(self, prior, *, width_m, swing_height_m, clearance_m, swing_ratio=.4, prepare_s=.4):
        self.prior = prior
        self.width, self.height, self.clearance = width_m, swing_height_m, clearance_m
        self.prepare = prepare_s
        self.rest_command = GaitParameters(0., 0., swing_ratio, 0.)
        self.metrics = np.zeros(3)
        s = prior.standing
        self.heading = float(quaternion_yaw(s["root_quaternion"]))
        self.toe_yaw = quaternion_yaw(s["foot_quaternion"])-self.heading
        cuts = np.diff(prior.event_phase)
        # 用固定接缝相位速率，在变频点也保持相位导数连续。
        double_seconds = 1.2*(1-2*swing_ratio)+DT
        single_seconds = 1.2*2*swing_ratio+DT
        self.touch_rate = min(np.pi, 1.8*float((cuts/np.tile([double_seconds, single_seconds], 2)).min()))
        self.ramp_frames = 6

    def initial(self):
        gait = GaitManager(initial_prepare_s=self.prepare)
        state = gait.advance(self.rest_command)
        s = self.prior.standing
        feet, quat = s["foot_position"], s["foot_quaternion"]
        center = np.r_[feet[:, :2].mean(axis=0), self.heading]
        zeros = np.zeros((2, 3))
        return FootNode(0, gait, state, center, feet, quat, (-6, -6), None, None,
                        feet, quat, zeros, zeros, np.ones(2), np.zeros(2),
                        float(self.prior.event_phase[2]), 0., 0., 0., False)

    def _new_step(self, step, center, feet, quats, phase_start):
        start = perf_counter()
        elapsed = np.arange(step.touchdown-step.start+1)*DT
        look = (step.lift-step.start)*DT
        duration = elapsed[-1]
        twists = (elapsed/duration)[:, None]*np.array(
            [step.command.step_length, 0., step.command.wz*duration])
        centers = se2_compose(center, se2_exp(twists))
        end = centers[-1]
        offset = np.array([0., (.5-step.side)*self.width])
        goal = np.r_[end[:2]+rotate_xy(offset, end[2]), self.clearance]
        target = yaw_quaternion(end[2]+self.toe_yaw[step.side])
        self.metrics[1] += perf_counter()-start
        start = perf_counter()
        position, quaternion, velocity, acceleration, _, _ = swing_kinematics(
            (elapsed[step.lift-step.start:]-look)/(duration-look), duration-look,
            feet[step.side], goal, quats[step.side], target, self.height,
        )
        self.metrics[2] += perf_counter()-start
        cut = self.prior.event_phase
        first, mid, last = cut[2:] if step.side == 0 else cut[:3]
        slopes = np.array([(mid-first)/look, (last-mid)/(duration-look)])
        rate_at_lift = 2/np.sum(1/slopes)
        law = CubicHermiteSpline([0., look, duration], [0., mid-first, last-first],
                                 [self.touch_rate, rate_at_lift, self.touch_rate])
        u = elapsed/duration
        blend = smooth(u)
        blend_rate = 30*u**2*(1-u)**2/duration
        if step.kind == "start":
            weight, weight_rate = blend, blend_rate
        elif step.kind == "close":
            weight, weight_rate = 1-blend, -blend_rate
        else:
            weight, weight_rate = np.ones_like(u), np.zeros_like(u)
        return PlannedStep(step, centers, position, quaternion, velocity, acceleration, phase_start+law(elapsed),
                           law(elapsed, 1), weight, weight_rate)

    def advance(self, previous, requested):
        start = perf_counter()
        gait = copy(previous.gait)
        # 每个快照只拥有待发布的一次事件，M3.9 的离线 events 历史在此不累计。
        gait.events = []
        state = gait.advance(requested)
        self.metrics[0] += perf_counter()-start
        tick = state.frame
        current, step = previous.step, previous.step
        feet, quats, touchdown = previous.stance_pos, previous.stance_quat, previous.stance_since
        landed = current if current is not None and current.timing.touchdown == tick else None
        center, phase, reverse = previous.center, previous.phase, previous.reverse
        if landed is not None:
            side = landed.timing.side
            feet, quats, touchdown = feet.copy(), quats.copy(), list(touchdown)
            feet[side], quats[side], touchdown[side] = landed.position[-1], landed.quaternion[-1], tick
            touchdown = tuple(touchdown)
            center, phase, step = landed.centers[-1], float(landed.phase[-1]), None
        active = state.active_step
        if active is not None and (step is None or step.timing is not active):
            step = self._new_step(active, center, feet, quats, phase)
            if active.command.step_length:
                reverse = active.command.step_length < 0.
        position, quaternion = feet, quats
        velocity, acceleration, progress = np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(2)
        weights = smooth((tick-np.asarray(touchdown))/self.ramp_frames)
        phase_rate = weight = weight_rate = 0.
        if active is not None:
            index = tick-active.start
            center = step.centers[index]
            phase, phase_rate = float(step.phase[index]), float(step.phase_rate[index])
            weight, weight_rate = float(step.style_weight[index]), float(step.style_weight_rate[index])
            side = active.side
            if tick >= active.lift:
                sample = tick-active.lift
                position, quaternion = feet.copy(), quats.copy()
                position[side], quaternion[side] = step.position[sample], step.quaternion[sample]
                velocity[side], acceleration[side] = step.velocity[sample], step.acceleration[sample]
                progress[side] = sample/(active.touchdown-active.lift)
                weights[side] = 0.
            else:
                weights[side] = min(weights[side], float(smooth((active.lift-tick)/self.ramp_frames)))
        if landed is not None:
            progress[landed.timing.side] = 1.
        return FootNode(tick, gait, state, center, feet, quats, touchdown, step, landed,
                        position, quaternion, velocity, acceleration, weights, progress,
                        phase, phase_rate, weight, weight_rate, reverse)


@dataclass(frozen=True, slots=True)
class RootNode:
    position: np.ndarray
    quaternion: np.ndarray
    joint_prior: np.ndarray
    prior_velocity: np.ndarray
    feasible: bool
    margin_m: float
    projection: str


class LocalRootPlanner:
    """有限中心线预瞄，锁定两帧高度边界并继承重规划时的位姿修正。"""

    def __init__(self, prior, solver, lookahead=10, refill_frames=10):
        self.solver = solver
        self.prior = prior
        self.standing = prior.standing
        self.baseline = prior._standing_vector
        self.phase_derivative = prior.spline.derivative()
        self.look = lookahead
        self.history = 2*lookahead+3
        self.kernel = .5+.5*np.cos(np.pi*np.arange(-lookahead, lookahead+1)/lookahead)
        self.kernel /= self.kernel.sum()
        self.waist = solver.tasks.robot.joint_names.index("waist_yaw_joint")
        self.z_limit, self.accel_limit = .6*DT, 12.*DT**2
        self.matrices = {}
        for length in range(1, refill_frames+1):
            identity = np.eye(length+lookahead+2)
            self.matrices[length] = identity, np.vstack((identity, np.diff(identity, axis=0), np.diff(identity, n=2, axis=0)))
        self.query_s = 0.

    def initial(self):
        s = self.standing
        return RootNode(s["root_position"], s["root_quaternion"], s["joint_position"],
                        np.zeros(len(s["joint_position"])), True, 0., "initial")

    def _ideal(self, course):
        values = np.array([np.r_[node.center, node.reverse] for node in course])
        padded = np.pad(values, ((self.look, self.look), (0, 0)), mode="edge")
        filtered = np.column_stack([np.convolve(axis, self.kernel, mode="valid") for axis in padded.T])
        corrected = filtered[:, :3].copy()
        # 原 SE(2) 足锚误差在触地点完整校正，边界采用原五次律。
        for j, node in enumerate(course):
            if node.landed is None:
                continue
            indices = np.arange(max(0, j-self.look), min(len(course), j+self.look+1))
            delta = se2_log(se2_compose(node.center, se2_inverse(filtered[j, :3])))
            weights = smooth(1-abs(indices-j)/self.look)
            corrected[indices] = se2_compose(se2_exp(weights[:, None]*delta), corrected[indices])
        begin = perf_counter()
        phase = np.array([node.phase for node in course])
        phase_rate = np.array([node.phase_rate for node in course])
        weight = np.array([node.style_weight for node in course])
        weight_rate = np.array([node.style_weight_rate for node in course])
        walking = self.prior.spline(phase)
        velocity = (self.phase_derivative(phase)[:, :21]*phase_rate[:, None]*weight[:, None]
                    +(walking[:, :21]-self.baseline[:21])*weight_rate[:, None])
        target = self.baseline+weight[:, None]*(walking-self.baseline)
        local_q = Rotation.from_rotvec(target[:, 24:]).as_quat(scalar_first=True)
        self.query_s += perf_counter()-begin
        local_xy = target[:, 21:23].copy()
        local_xy[:, 0] += 2*filtered[:, 3]*(self.baseline[21]-local_xy[:, 0])
        weight = np.stack([node.weight for node in course])
        foot_z = np.stack([node.position[:, 2] for node in course])
        height = target[:, 23]+(weight*foot_z).sum(axis=1)/weight.sum(axis=1)
        xy = corrected[:, :2]+rotate_xy(local_xy, corrected[:, 2])
        quaternion = quaternion_multiply(yaw_quaternion(corrected[:, 2]), local_q)
        return np.column_stack((xy, height)), quaternion, target[:, :21], velocity

    def _cap(self, feet, position, quaternion, posture):
        raw = self.solver.raw
        local = np.broadcast_to(raw.hip_offset, (len(feet), 2, 3)).copy()
        local[:, :, :2] = rotate_xy(local[:, :, :2], posture[:, self.waist, None])
        rotation = Rotation.from_quat(quaternion, scalar_first=True)
        hips = np.stack([rotation.apply(local[:, side]) for side in range(2)], axis=1)
        soles = np.stack([node.position for node in feet])
        foot_q = np.stack([node.quaternion for node in feet])
        ankles = np.stack([raw.link_positions(soles[:, side], foot_q[:, side], side) for side in range(2)], axis=1)
        reach = np.asarray(raw.hip_ankle_reach)
        horizontal = np.linalg.norm(ankles[:, :, :2]-position[:, None, :2]-hips[:, :, :2], axis=-1)
        cap = ankles[:, :, 2]-hips[:, :, 2]+np.sqrt(np.maximum(0., reach**2-horizontal**2))
        return cap.min(axis=1), ankles, hips, reach

    def _height(self, roots, cap, previous, count):
        # 固定窗口前两帧的高度，第一条新边同时约束速度和离散加速度。
        target = np.r_[previous, roots[:, 2]]
        n = len(target)
        identity, matrix = self.matrices[count]
        if (np.all(roots[:, 2] <= cap+1e-10) and max(abs(np.diff(target))) <= self.z_limit+1e-10
                and max(abs(np.diff(target, n=2))) <= self.accel_limit+1e-10):
            return target[2:], "unmodified"
        lower = np.r_[previous, np.full(n-2, -np.inf), np.full(n-1, -self.z_limit),
                      np.full(n-2, -self.accel_limit)]
        upper = np.r_[previous, cap, np.full(n-1, self.z_limit), np.full(n-2, self.accel_limit)]
        shift = matrix @ target
        answer = solve_qp(identity, np.zeros(n), matrix, lower-shift, upper-shift)
        return (target+answer.solution)[2:] if answer.success else target[2:], answer.status

    def plan(self, history, future, count, stitch=None, *, replan=False):
        """history 只含不可修改前缀；future 只来自当前预测的有限足规划。"""
        before = len(history)
        course = [frame.foot for frame in history]+future
        roots, quat, posture, velocity = self._ideal(course)
        if replan and before >= 3:
            past = history[-3:]
            correction = np.empty((3, 5))
            correction[:, :2] = np.stack([frame.root.position[:2] for frame in past])-roots[before-3:before, :2]
            actual = Rotation.from_quat([frame.root.quaternion for frame in past], scalar_first=True)
            model = Rotation.from_quat(quat[before-3:before], scalar_first=True)
            correction[:, 2:] = (actual*model.inv()).as_rotvec()
            start = past[-1].foot.tick
            polynomial = BPoly.from_derivatives(
                [0., .30], [[correction[-1], np.diff(correction, axis=0)[-1]/DT,
                              np.diff(correction, n=2, axis=0)[0]/DT**2], [np.zeros(5)]*3],
            )
            stitch = (start, polynomial)
        indices = slice(before, before+count+self.look)
        roots, quat, posture, velocity = roots[indices], quat[indices], posture[indices], velocity[indices]
        if stitch is not None:
            start, polynomial = stitch
            t = (np.arange(len(roots))+future[0].tick-start)*DT
            if t[0] <= .30:
                adjustment = polynomial(np.minimum(t, .30))
                roots[:, :2] += adjustment[:, :2]
                quat = quaternion_multiply(Rotation.from_rotvec(adjustment[:, 2:]).as_quat(scalar_first=True), quat)
            else:
                stitch = None
        cap, ankles, hips, reach = self._cap(future[:count+self.look], roots, quat, posture)
        previous = [frame.root.position[2] for frame in history[-2:]]
        previous = np.asarray(([previous[0]] if len(previous) == 1 else [])+previous)
        roots[:, 2], projection = self._height(roots, cap, previous, count)
        margins = reach-np.linalg.norm(ankles-roots[:, None]-hips, axis=-1)
        return [RootNode(roots[i], quat[i], posture[i], velocity[i],
                         bool(margins[i].min() >= -1e-8 and projection in ("optimal", "unmodified")),
                         float(margins[i].min()), projection)
                for i in range(count)], stitch
