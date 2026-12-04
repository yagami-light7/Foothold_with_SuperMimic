"""CPU 滚动生成器、只读参考查询和有界发布缓冲区。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Event, Lock, RLock, Thread
from time import perf_counter, process_time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .collision import CollisionDiagnostics
from .gait import GaitParameters
from .m310_planning import DT, FootNode, LocalRootPlanner, RollingFeet, RootNode
from .optimization.m36_solver import MotionPriorTarget
from .reference import quaternion_error


class ReferenceUnavailable(RuntimeError):
    """未来尚未生成、已过期或消费者追上了发布尾部。"""


@dataclass(frozen=True, slots=True)
class BufferConfig:
    horizon_frames: int = 86
    refill_frames: int = 10
    committed_frames: int = 26
    root_lookahead_frames: int = 10

    def __post_init__(self):
        if (self.root_lookahead_frames < 2 or self.refill_frames < 1
                or self.committed_frames < self.root_lookahead_frames+2
                or self.horizon_frames < max(50+self.refill_frames, self.committed_frames+self.refill_frames)):
            raise ValueError("缓冲容量须覆盖不可修改前缀、补帧余量和 1 s 目标查询")


@dataclass(frozen=True, slots=True)
class CommandRequest:
    sequence: int
    gait: GaitParameters
    receive_tick: int
    wall_s: float
    earliest_tick: int


@dataclass(frozen=True, slots=True)
class OnlineFrame:
    foot: FootNode
    root: RootNode
    posture: np.ndarray
    q: np.ndarray
    evaluated: object
    warm: np.ndarray
    foot_position: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    root_velocity: np.ndarray
    root_acceleration: np.ndarray
    root_angular_velocity: np.ndarray
    root_angular_acceleration: np.ndarray
    quality: bool
    kinematic: bool
    converged: bool
    status: str
    timing: dict
    request_sequence: int
    stitch: tuple | None

    @property
    def tick(self):
        return self.foot.tick


class RollingReferenceBuffer:
    """只持有固定数量的当前、未来和短历史节点，锁内仅移动引用。"""

    def __init__(self, initial, horizon, history):
        self.capacity = horizon
        self._frames = deque([initial])
        self._history = deque(maxlen=history)
        self._lock = RLock()
        self.peak_future = 0

    def bounds(self):
        with self._lock:
            return self._frames[0].tick, self._frames[-1].tick

    @property
    def available(self):
        with self._lock:
            return len(self._frames)-1

    def history_through(self, tick, count):
        with self._lock:
            rows = [*self._history, *self._frames]
            rows = [frame for frame in rows if frame.tick <= tick]
            if not rows or rows[-1].tick != tick:
                raise ReferenceUnavailable(f"无法恢复发布边界 {tick}")
            return rows[-count:]

    def read(self, ticks):
        with self._lock:
            rows = self._frames
            lower, upper = rows[0].tick, rows[-1].tick
            if any(t < lower or t > upper for t in ticks):
                raise ReferenceUnavailable(f"请求参考超出当前发布区间 [{lower}, {upper}]")
            return tuple(rows[t-lower] for t in ticks)

    def current(self):
        with self._lock:
            return self._frames[0]

    def consume(self):
        with self._lock:
            if len(self._frames) <= 1:
                raise ReferenceUnavailable("参考缓冲区已耗尽")
            self._history.append(self._frames.popleft())
            return self._frames[0]

    def publish(self, rows, *, after=None):
        with self._lock:
            head, tail = self._frames[0].tick, self._frames[-1].tick
            mark = tail if after is None else after
            if not head <= mark <= tail or (after is not None and mark <= head):
                return False
            if (not rows or any(row.tick != mark+i for i, row in enumerate(rows, 1))
                    or rows[-1].tick-head > self.capacity):
                raise ValueError("参考发布必须是连续且有界的后缀")
            while self._frames[-1].tick > mark:
                self._frames.pop()
            self._frames.extend(rows)
            self.peak_future = max(self.peak_future, len(self._frames)-1)
            return True


@dataclass(frozen=True, slots=True)
class ReferenceBatch:
    """具名站姿、接触、相位与姿态数据，可在外部再叠加环境批次维度。"""

    time: np.ndarray
    root_position: np.ndarray
    root_quaternion: np.ndarray
    root_velocity: np.ndarray
    root_angular_velocity: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    foot_position: np.ndarray
    foot_quaternion: np.ndarray
    contacts: np.ndarray
    swing_progress: np.ndarray
    quality: np.ndarray
    gait_phase: np.ndarray
    active_command: np.ndarray

    @classmethod
    def from_frames(cls, frames):
        def collect(get):
            return np.asarray([get(frame) for frame in frames])

        return cls(collect(lambda f: f.tick*DT), collect(lambda f: f.evaluated.root_position),
                   collect(lambda f: f.evaluated.root_quaternion), collect(lambda f: f.root_velocity),
                   collect(lambda f: f.root_angular_velocity), collect(lambda f: f.joint_position),
                   collect(lambda f: f.joint_velocity), collect(lambda f: f.foot_position),
                   collect(lambda f: f.evaluated.foot_quaternion), collect(lambda f: f.foot.state.contacts),
                   collect(lambda f: f.foot.progress), collect(lambda f: f.quality),
                   collect(lambda f: f.foot.state.foot_phase), collect(lambda f: _command_values(f.foot.state.active_command)))


class OnlineReferenceProvider:
    """沿用 50 Hz 世界系、wxyz 与具名关节约定；实时未来预览可以随后更新。"""

    def __init__(self, buffer, joint_names):
        self.buffer = buffer
        self.joint_names = tuple(joint_names)
        self.sole_frame = "sole_projection_of_link_origin"

    def get_current(self):
        return ReferenceBatch.from_frames((self.buffer.current(),))

    def get_future(self, count=10, spacing_s=.1):
        ticks = round(spacing_s/DT)
        if not isinstance(count, int) or count < 1 or ticks < 1 or abs(ticks*DT-spacing_s) > 1e-9:
            raise ValueError("目标数量须为正整数，间隔须为正的 50 Hz 刻度倍数")
        # 固定起点并取一批一致版本，允许刚切换的可修改未来进行原子替换。
        with self.buffer._lock:
            start = self.buffer.current().tick
            frames = self.buffer.read([start+ticks*i for i in range(1, count+1)])
        return ReferenceBatch.from_frames(frames)


def _command_values(command):
    return command.step_length, command.step_frequency, command.wz


class _IndependentFrameCheck:
    """用独立 MjData 和与 M3.9 一致的限位、足 FK 及碰撞口径验收。"""

    def __init__(self, solver):
        self.robot = robot = solver.tasks.robot
        model = robot.mj
        self.raw, self.data = solver.raw, mujoco.MjData(model)
        self.foot_ids = [model.body(name).id for name in robot.feet]
        self.base = model.body(robot.base).id
        self.collision = CollisionDiagnostics(robot)

    def check(self, joints, velocity, pose, planned, feet):
        robot, data = self.robot, self.data
        data.qpos[:3], data.qpos[3:7] = pose.root_position, pose.root_quaternion
        data.qpos[robot.qpos_indices] = joints
        mujoco.mj_kinematics(robot.mj, data)
        mujoco.mj_comPos(robot.mj, data)
        quaternions = data.xquat[self.foot_ids]
        observed = np.stack([self.raw.sole_positions(data.xpos[body], quaternions[i], i)
                             for i, body in enumerate(self.foot_ids)])
        com = data.subtree_com[self.base]
        geometry = self.collision.inspect_data(data, *planned.state.contacts, com)
        return bool(
            np.max(np.linalg.norm(observed-planned.position, axis=1)) <= .001
            and np.max(quaternion_error(quaternions, planned.quaternion)) <= .01
            and np.max(np.linalg.norm(observed-feet, axis=1)) <= 2e-5
            and np.max(quaternion_error(quaternions, pose.foot_quaternion)) <= 2e-4
            and np.linalg.norm(com-pose.com) <= 2e-5
            and np.min(geometry["foot_ground_min_z"]) >= -.001
            and np.max(geometry["collision_depth"]) <= self.collision.penetration_tolerance
            and np.all(joints >= robot.limits[:, 0]-1e-6) and np.all(joints <= robot.limits[:, 1]+1e-6)
            and np.all(abs(velocity) <= robot.velocity_limits+1e-3)
        )


class OnlineMotionGenerator:
    """一个工作线程生成，消费者访问已发布参考。未知命令通过最新请求邮箱输入。"""

    def __init__(self, solver, prior, configuration=BufferConfig(), *, steps=None, on_refill=None):
        self.solver = solver
        self.prior = prior
        self.config = configuration
        self.feet = RollingFeet(prior, **(steps or dict(width_m=.24, swing_height_m=.05, clearance_m=.003)))
        self.root = LocalRootPlanner(prior, solver, configuration.root_lookahead_frames, configuration.refill_frames)
        self.independent = _IndependentFrameCheck(solver)
        self.on_refill = on_refill
        self._mail_lock = Lock()
        self.wake = Event()
        self._request = CommandRequest(0, self.feet.rest_command, 0, perf_counter(), 0)
        self._planned = self._request
        self.solved = 0
        self.replanned = 0
        self.late_replans = 0
        self.failed_solves = 0
        self.max_staged = 0
        self.failure = None
        self._thread = None
        self._running = False

    def initialize(self):
        if hasattr(self, "buffer"):
            raise RuntimeError("生成器已初始化，只能继续推进已有状态")
        initial = self._solve(self.feet.initial(), self.root.initial(), (), self._request, None)
        self.buffer = RollingReferenceBuffer(initial, self.config.horizon_frames, self.root.history)
        self.provider = OnlineReferenceProvider(self.buffer, self.solver.tasks.robot.joint_names)
        return initial

    @property
    def request(self):
        with self._mail_lock:
            return self._request

    def set_command(self, step_length, step_frequency, yaw_rate):
        """只设置最新请求，世界足位姿和相位不在调用线程中更改。"""
        command = GaitParameters(step_length, step_frequency, self.feet.rest_command.swing_ratio, yaw_rate)
        if (not -.14-1e-9 <= step_length <= .20+1e-9 or abs(yaw_rate) > .24+1e-9
                or (step_frequency and not 5/6-1e-9 <= step_frequency <= 10/9+1e-9)
                or (step_frequency and abs(yaw_rate)*np.ceil(50./step_frequency)*DT > .25+1e-8)):
            raise ValueError("指令超出实测范围，或该组合的单步偏航大于 0.25 rad")
        current = self.buffer.current()
        active = current.foot.state.active_step
        earliest = max(current.tick+1, current.foot.gait.prepare) if active is None else active.touchdown
        with self._mail_lock:
            self._request = request = CommandRequest(
                self._request.sequence+1, command, current.tick, perf_counter(), earliest,
            )
        self.wake.set()
        return request

    def _solve(self, foot, root, history, request, stitch):
        solver = self.solver
        mark = perf_counter()
        previous = history[-1] if history else None
        older = history[-2] if len(history) > 1 else None
        posture = np.empty(27)
        posture[solver.tasks.translation] = root.position
        angles = Rotation.from_quat(root.quaternion, scalar_first=True).as_euler("ZYX")
        if previous is not None:
            yaw_index = solver.tasks.angles[0]
            angles[0] += 2*np.pi*np.round((previous.posture[yaw_index]-angles[0])/(2*np.pi))
        posture[solver.tasks.angles] = angles
        posture[solver.tasks.motor] = root.joint_prior
        pv = (posture-previous.posture)/DT if previous else np.zeros(27)
        pa = (posture-2*previous.posture+older.posture)/DT**2 if older else np.zeros(27)
        feet = np.stack([solver.raw.link_positions(foot.position[i], foot.quaternion[i], i) for i in range(2)])
        target = MotionPriorTarget(feet, foot.quaternion, root.position, root.quaternion, root.position, posture, pv, pa)
        previous_state = None if previous is None else (previous.q, previous.evaluated)
        older_state = None if older is None else (older.q, older.evaluated)
        prepared = perf_counter()
        result, decision = solver.solve(posture if previous is None else previous.warm, target,
                                        previous=previous_state, previous_previous=older_state, dt=DT,
                                        contacts=foot.state.contacts, preserve_initial=not history,
                                        alternate=posture if history else None)
        validation = perf_counter()
        pose = result.evaluation
        joint = result.q[solver.tasks.motor]
        sole = np.stack([solver.raw.sole_positions(pose.foot_position[i], pose.foot_quaternion[i], i) for i in range(2)])
        joint_velocity = (joint-previous.joint_position)/DT if previous else np.zeros(21)
        vel = (pose.root_position-previous.evaluated.root_position)/DT if previous else np.zeros(3)
        acc = (vel-previous.root_velocity)/DT if previous else np.zeros(3)
        if previous:
            old = Rotation.from_quat(previous.evaluated.root_quaternion, scalar_first=True)
            new = Rotation.from_quat(pose.root_quaternion, scalar_first=True)
            omega = (new*old.inv()).as_rotvec()/DT
            alpha = (omega-previous.root_angular_velocity)/DT
        else:
            omega, alpha = np.zeros(3), np.zeros(3)
        kinematic = self.independent.check(joint, joint_velocity, pose, foot, sole)
        quality = bool(result.optimization_success and decision["upper_prior_exact"] and kinematic)
        self.solved += 1
        self.failed_solves += int(not quality)
        timing = dict(result.timings, sqp_s=decision["frame_total_s"],
                      attempts=decision["attempt_count"], iterations=decision["total_iterations"],
                      projected_gradient=decision["projected_gradient"],
                      processing_s=prepared-mark, independent_fk_s=perf_counter()-validation)
        # 本帧失败仍返回实际候选和失败标志，下帧继续从最近的有效配置热启动。
        return OnlineFrame(foot, root, posture, result.q, pose,
                           result.q if quality or previous is None else previous.warm, sole, joint, joint_velocity,
                           vel, acc, omega, alpha, quality, kinematic, result.converged, result.status,
                           timing, request.sequence, stitch)

    def _generate(self, history, request, count, *, replan=False):
        start = perf_counter()
        profile = self.feet.metrics.copy()
        foot = history[-1].foot
        future = []
        for _ in range(count+2*self.root.look):
            foot = self.feet.advance(foot, request.gait)
            future.append(foot)
        root_start = perf_counter()
        query = self.root.query_s
        roots, stitch = self.root.plan(history, future, count, stitch=history[-1].stitch, replan=replan)
        solve_start = perf_counter()
        rows = []
        for foot, root in zip(future, roots):
            frame = self._solve(foot, root, history, request, stitch)
            history.append(frame)
            if len(history) > self.root.history:
                del history[0]
            rows.append(frame)
        phase, footstep, trajectory = self.feet.metrics-profile
        query = self.root.query_s-query
        return rows, dict(phase_s=phase, footstep_s=footstep, foot_trajectory_s=trajectory, prior_query_s=query,
                          root_s=solve_start-root_start-query,
                          foot_data_s=root_start-start-phase-footstep-trajectory)

    def _refill_to(self, tail, count, *, kind):
        begin, cpu = perf_counter(), process_time()
        history = self.buffer.history_through(tail, self.root.history)
        rows, profile = self._generate(history, self._planned, count)
        if not self.buffer.publish(rows):
            raise RuntimeError("常规补帧发布失败")
        self._report(kind, begin, cpu, rows, profile, self._planned)

    def _report(self, kind, begin, cpu, rows, profile, request, *, status="published", cut=None):
        if self.on_refill is None:
            return
        front, tail = self.buffer.bounds()
        self.on_refill(dict(kind=kind, status=status, first_tick=rows[0].tick if rows else tail+1,
                            frames=len(rows), front_tick=front, tail_tick=tail, available=tail-front,
                            wall_s=perf_counter()-begin, cpu_s=process_time()-cpu, request=request.sequence,
                            request_to_publication_s=perf_counter()-request.wall_s if kind == "replan" else None,
                            immutable_until_tick=cut, **profile))

    def prime(self):
        """初次发布固定上限的前视帧。知道当前请求，不读取未来指令。"""
        if self.buffer.bounds() != (0, 0):
            raise RuntimeError("只允许在首帧预热缓冲区")
        self._planned = self.request
        while self.buffer.available < self.config.horizon_frames:
            head, tail = self.buffer.bounds()
            self._refill_to(tail, min(self.config.refill_frames, self.config.horizon_frames-tail+head), kind="prime")

    def work_once(self):
        """生产线程的单个工作单元，也供无墙钟限速的吞吐量测试使用。"""
        self.wake.clear()
        head, tail = self.buffer.bounds()
        request = self.request
        if request.sequence != self._planned.sequence:
            if request.gait == self._planned.gait:
                self._planned = request
                return True
            # 旧轨迹先补满，事务求解期间消费者仍拥有一整秒的已发布前视。
            while tail-head < self.config.horizon_frames-2:
                self._refill_to(tail, min(self.config.refill_frames, self.config.horizon_frames-tail+head), kind="refill")
                head, tail = self.buffer.bounds()
            return self._replan(head, tail, request)
        if tail-head <= self.config.horizon_frames-self.config.refill_frames:
            self._refill_to(tail, self.config.refill_frames, kind="refill")
            return True
        return False

    def _replan(self, head, tail, request):
        begin, cpu = perf_counter(), process_time()
        guard = min(tail, head+self.config.committed_frames)
        prefix = self.buffer.read((guard,))[0]
        active = prefix.foot.state.active_step
        available_event = guard+1 if active is None else active.touchdown
        # 若保护前缀已跨入下一个旧步，直到该步完成仍沿用原目标。
        # 保留中间已解的不受影响帧，只在事件前用局部位姿拼接接入新计划。
        cut = min(tail-1, max(guard, available_event-3))
        count = tail-cut
        if count == 0:
            # 最近受影响的接触在现有引用之外，后续正常追加直接使用新命令。
            self._planned = request
            self._report("replan", begin, cpu, [], {}, request, cut=cut)
            return True
        history = self.buffer.history_through(cut, self.root.history)
        staged, profile = [], {}
        for offset in range(0, count, self.config.refill_frames):
            size = min(self.config.refill_frames, count-offset)
            rows, times = self._generate(history, request, size, replan=offset == 0)
            staged.extend(rows)
            for key, value in times.items():
                profile[key] = profile.get(key, 0.)+value
        self.max_staged = max(self.max_staged, len(staged))
        self.replanned += len(staged)
        with self._mail_lock:
            if request.sequence != self._request.sequence:
                status = "superseded"
            elif self.buffer.publish(staged, after=cut):
                self._planned = request
                status = "published"
            else:
                self.late_replans += 1
                status = "missed_commit_window"
        self._report("replan", begin, cpu, staged, profile, request, status=status, cut=cut)
        return True

    def start_worker(self):
        """消费者时钟独立推进，线程只发布实际生成的参考。"""
        if self._thread is not None:
            raise RuntimeError("生成线程已经启动")
        self._running = True

        def run():
            try:
                while self._running:
                    if not self.work_once():
                        self.wake.wait(.01)
            except Exception as exc:
                self.failure = exc

        self._thread = Thread(target=run, name="roban-reference", daemon=True)
        self._thread.start()

    def consume(self):
        if self.failure is not None:
            raise RuntimeError("生成线程退出") from self.failure
        frame = self.buffer.consume()
        self.wake.set()
        return frame

    def close(self):
        self._running = False
        self.wake.set()
        if self._thread is not None:
            self._thread.join()
