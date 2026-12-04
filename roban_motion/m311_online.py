"""批量滚动参考，按环境维护有界历史、发布后缀及 Episode。"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch

from .m311_kinematics import BatchedKinematics, choose, euler, from_euler, qinv, qlog, qmul
from .m311_planning import BatchedGait, BatchedRoot, FixedPrior, stack_nodes
from .m311_solver import BatchTarget, BatchedSQP, DT, Failure


class ReferenceFrame(NamedTuple):
    root_position: torch.Tensor
    root_orientation: torch.Tensor
    root_velocity: torch.Tensor
    root_angular_velocity: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    foot_position: torch.Tensor
    foot_orientation: torch.Tensor
    contacts: torch.Tensor
    swing_progress: torch.Tensor
    gait_phase: torch.Tensor
    phase_unwrapped: torch.Tensor
    active_command: torch.Tensor
    quality: torch.Tensor
    com: torch.Tensor


class ReferenceSelection(NamedTuple):
    frame: ReferenceFrame
    tick: torch.Tensor
    episode: torch.Tensor
    version: torch.Tensor
    valid: torch.Tensor


class _History(NamedTuple):
    solution: torch.Tensor
    guide: torch.Tensor
    guide_quaternion: torch.Tensor
    posture: torch.Tensor


class _Slots:
    """各字段按环境和环回槽储存，查询的高级索引返回独立切片。"""

    def __init__(self, initial, capacity):
        self.kind = type(initial)
        self.data = tuple(x.new_zeros((len(x), capacity)+x.shape[1:]) for x in initial)
        self.capacity = capacity

    def write(self, ids, ticks, value):
        slots = ticks.remainder(self.capacity)
        for dst, src in zip(self.data, value, strict=True):
            dst[ids, slots] = src

    def read(self, ids, ticks):
        slots = ticks.remainder(self.capacity)
        index = ids.reshape(ids.shape+(1,)*(ticks.ndim-ids.ndim))
        return self.kind(*(x[index, slots] for x in self.data))


class BatchedReferenceBuffer:
    def __init__(self, initial, future, history):
        self.future, self.history = future, history
        self.capacity = future+history+1
        b, dev = len(initial.root_position), initial.root_position.device
        self.head = torch.zeros(b, dtype=torch.long, device=dev)
        self.tail = self.head.clone()
        self.episode = self.head.clone()
        self.revision = self.head.clone()
        shape = (b, self.capacity)
        self.slot_tick = self.head.new_full(shape, -1)
        self.slot_version = self.head.new_full(shape, -1)
        self.frames = _Slots(initial, self.capacity)

    def reset(self, ids, initial):
        self.head[ids] = self.tail[ids] = 0
        self.episode[ids] += 1
        self.revision[ids] += 1
        self.slot_tick[ids] = -1
        self.slot_version[ids] = -1
        self.write(ids, self.head[ids], initial)

    def write(self, ids, ticks, frame):
        slots = ticks.remainder(self.capacity)
        self.frames.write(ids, ticks, frame)
        self.slot_tick[ids, slots] = ticks
        self.slot_version[ids, slots] = self.revision[ids]

    def get(self, ids, ticks, episode_id=None):
        slots = ticks.remainder(self.capacity)
        env = ids.reshape(ids.shape+(1,)*(ticks.ndim-ids.ndim))
        current_episode = self.episode[env].expand_as(ticks)
        valid = ((ticks >= (self.head[env]-self.history).clamp_min(0)) & (ticks <= self.tail[env])
                 & (self.slot_tick[env, slots] == ticks))
        if episode_id is not None:
            shape = episode_id.shape+(1,)*(ticks.ndim-episode_id.ndim)
            valid &= current_episode == episode_id.reshape(shape)
        frame = self.frames.read(ids, ticks)
        valid &= frame.quality
        frame = ReferenceFrame(*(choose(valid, x, torch.zeros_like(x)) for x in frame))
        return ReferenceSelection(frame, ticks, current_episode,
                                  torch.where(valid, self.slot_version[env, slots], -1), valid)

    @property
    def nbytes(self):
        arrays = (*self.frames.data, self.slot_tick, self.slot_version, self.head, self.tail,
                  self.episode, self.revision)
        return sum(x.numel()*x.element_size() for x in arrays)


class BatchedReferenceProvider:
    """索引单位为每 Episode 的 50 Hz 节点，越界或失效通过 valid 表示。"""

    def __init__(self, buffer, joint_names):
        self.buffer = buffer
        self.joint_names = joint_names

    def get_current(self, env_ids, reference_indices=None, *, episode_id=None):
        index = self.buffer.head[env_ids] if reference_indices is None else reference_indices
        return self.buffer.get(env_ids, index, episode_id)

    def get_future(self, env_ids, reference_indices, future_offsets, *, episode_id=None):
        index = self.buffer.head[env_ids] if reference_indices is None else reference_indices
        return self.buffer.get(env_ids, index[:, None]+future_offsets, episode_id)


class BatchedOnlineGenerator:
    """单流调用。空间跨环境并行，时间方向继承各自已通过的热启动。"""

    def __init__(self, cpu_solver, prior_path: Path, batch, *, device="cpu", future=86, protect=26,
                 refill=10, lookahead=10, compact=False):
        if batch < 1 or refill < 1 or lookahead < 2 or protect < 2*lookahead+3 or future < max(66+refill, protect+refill):
            raise ValueError("容量须覆盖 66 个训练前视节点、滚动补帧及局部边界")
        self.fk = fk = BatchedKinematics(cpu_solver, device)
        prior = FixedPrior(fk, prior_path)
        self.gait = BatchedGait(fk, prior)
        self.root = BatchedRoot(fk, cpu_solver, prior, lookahead=lookahead, refill=refill)
        self.solver = BatchedSQP(fk, cpu_solver)
        self.batch, self.future, self.protect, self.refill = batch, future, protect, refill
        self.compact = compact
        self.envs = torch.arange(batch, device=fk.device)
        self.history_offsets = torch.arange(1-self.root.history, 1, device=fk.device)
        self.neutral = fk.pack(prior.standing_p[None], euler(prior.standing_q)[None], prior.standing_j[None])
        initial = self.neutral.expand(batch, -1)
        self.request = initial.new_zeros((batch, 3))
        self.planned = self.request.clone()
        self.failure = self.envs.new_full((batch,), Failure.OK)
        self.failure_tick = self.envs.new_full((batch,), -1)
        self.failure_commands = self.request.clone()
        self.failure_phase = initial.new_zeros(batch)
        self.stitch_tick = self.envs.new_full((batch,), -100)
        self.stitch = initial.new_zeros((batch, 6, 5))
        self.metrics = torch.zeros((batch, 6), dtype=torch.long, device=initial.device)
        state, foot, standing, toes, frames, history, result = self._initial(initial)
        self.standing, self.toes = standing, toes
        self.ring = BatchedReferenceBuffer(frames, future, self.root.history)
        self.provider = BatchedReferenceProvider(self.ring, fk.joint_names)
        self.gait_history = _Slots(state, self.ring.capacity)
        self.feet_history = _Slots(foot, self.ring.capacity)
        self.trajectory = _Slots(history, self.ring.capacity)
        self._reset(self.envs, state, foot, frames, history, result)

    @property
    def storage_bytes(self):
        arrays = (*self.gait_history.data, *self.feet_history.data, *self.trajectory.data)
        return self.ring.nbytes+sum(x.numel()*x.element_size() for x in arrays)

    def _initial(self, q):
        zero = torch.zeros_like(q)
        pose = self.fk.configuration(q)
        state, foot, standing, toes = self.gait.initial(pose, q)
        root, quat = pose.link_position[:, self.fk.base], pose.link_orientation[:, self.fk.base]
        target = BatchTarget(foot.sole, foot.sole_q, root, quat, q, zero, zero, foot.contacts, foot.contacts.all(1))
        result = self.solver.solve_batch(q, target, q, q, state.tick, foot.contacts.all(1))
        return state, foot, standing, toes, self._frame(result, foot, state.command, q), _History(q, root, quat, q), result

    def _frame(self, result, foot, command, previous):
        fk = self.fk
        q, pose = result.q, result.pose
        root = pose.link_position[:, fk.base]
        quaternion = pose.link_orientation[:, fk.base]
        previous_quat = from_euler(previous[:, fk.angles])
        quaternion = choose((quaternion*previous_quat).sum(-1) < 0., -quaternion, quaternion)
        omega = qlog(qmul(quaternion, qinv(previous_quat)))/DT
        return ReferenceFrame(root, quaternion, (root-previous[:, fk.translate])/DT, omega, q[:, fk.motor],
                              (q[:, fk.motor]-previous[:, fk.motor])/DT, pose.foot_position,
                              pose.foot_orientation, foot.contacts, foot.progress, foot.phase,
                              foot.clock, command, result.success, pose.com)

    def _reset(self, ids, state, foot, frames, history, result):
        self.ring.reset(ids, frames)
        tick = self.ring.head[ids]
        self.gait_history.write(ids, tick, state)
        self.feet_history.write(ids, tick, foot)
        self.trajectory.write(ids, tick, history)
        self.stitch_tick[ids] = -100
        self.stitch[ids] = 0.
        self.failure[ids] = result.failure
        self.failure_tick[ids] = torch.where(result.success, -1, tick)
        self.failure_commands[ids] = self.request[ids]
        self.failure_phase[ids] = 0.

    @staticmethod
    def check_commands(command):
        l, f, wz = command.unbind(-1)
        stopped = (l == 0.) & (f == 0.) & (wz == 0.)
        move = ((l >= -.14-1e-9) & (l <= .20+1e-9) & (f >= 5/6-1e-9) & (f <= 10/9+1e-9)
                & (wz.abs() <= .24+1e-9) & (wz.abs()*(50./f.clamp_min(.01)).ceil()*DT <= .25+1e-8))
        if not bool((stopped | move).all()):
            raise ValueError("步态命令超出 M3.10 允许范围")

    @torch.no_grad()
    def reset(self, env_ids, initial_states=None, gait_commands=None):
        """任一环境独立复位。initial_states 为原求解器顺序的 27 坐标。"""
        if len(env_ids) == 0:
            return
        q = self.neutral.expand(len(env_ids), -1) if initial_states is None else initial_states
        command = self.request[env_ids].new_zeros((len(env_ids), 3)) if gait_commands is None else gait_commands
        if q.shape != (len(env_ids), 27) or command.shape != (len(env_ids), 3):
            raise ValueError("复位配置和命令须与环境索引一一对应")
        if not bool(torch.isfinite(q).all()):
            raise ValueError("初始状态必须为有限数值")
        self.check_commands(command)
        state, foot, standing, toes, frame, history, result = self._initial(q)
        self.request[env_ids] = self.planned[env_ids] = command
        self.standing[env_ids], self.toes[env_ids] = standing, toes
        self._reset(env_ids, state, foot, frame, history, result)

    @torch.no_grad()
    def set_commands(self, env_ids, commands):
        if commands.shape != (len(env_ids), 3):
            raise ValueError("在线命令必须按环境提供步长、步频和偏航率")
        self.check_commands(commands)
        self.request[env_ids] = commands

    def _predict(self, scope, tail, count):
        s = self.gait_history.read(scope, tail)
        states, nodes = [], []
        planned, toes = self.planned[scope], self.toes[scope]
        for _ in range(count+2*self.root.look):
            s, foot = self.gait.advance(s, planned, toes)
            states.append(s)
            nodes.append(foot)
        return states, nodes

    def _append(self, remaining, renew):
        count = min(self.refill, int(remaining.max()))
        if count == 0:
            return
        mask = (remaining > 0) & (self.failure == Failure.OK)
        if not bool(mask.any()):
            return
        # 消融组只压缩真正需要续算的环境，内部 SQP 仍对各行独立收敛。
        scope = self.envs[mask] if self.compact else self.envs
        mask, remaining = mask[scope], remaining[scope]
        tail = self.ring.tail[scope]
        indices = (tail[:, None]+self.history_offsets).clamp_min(0)
        history = self.trajectory.read(scope, indices)
        past_feet = self.feet_history.read(scope, indices)
        states, nodes = self._predict(scope, tail, count)
        course = stack_nodes(nodes)
        plan = self.root.plan(past_feet, course, history.guide, history.guide_quaternion,
                              self.standing[scope], count, self.stitch_tick[scope], self.stitch[scope],
                              renew[scope] & mask, tail, mask)
        self._append_plan(scope, tail, remaining, mask, history, states, nodes, plan)

    def _append_plan(self, scope, tail, remaining, mask, history, states, nodes, plan, *, prefix=None):
        """用已定案的同一份 Root/足部目标完成逐节点三级求解。"""
        self.stitch_tick[scope], self.stitch[scope] = plan.stitch_tick, plan.stitch
        count = plan.position.shape[1]
        start = 0
        if prefix is not None:
            # 每行从已写入的合法前缀末尾独立暖启，原计划的时间索引保持不变。
            start = int(prefix.min())
            final = tail+prefix
            history = self.trajectory.read(scope, (final[:, None]+self.history_offsets[-2:]).clamp_min(0))
        else:
            final = tail
        previous, older = history.solution[:, -1], history.solution[:, -2]
        old_target, older_target = history.posture[:, -1], history.posture[:, -2]
        previous_frame = self.ring.frames.read(scope, final)
        for i in range(start, count):
            requested = mask & (remaining > i)
            if not bool(requested.any()):
                break
            if prefix is not None:
                requested &= prefix <= i
                if not bool(requested.any()):
                    continue
            s, foot = states[i], nodes[i]
            tick = tail+i+1
            p, rot = plan.position[:, i], plan.orientation[:, i]
            ang = euler(rot)
            ang[:, 0] += 2*torch.pi*((old_target[:, self.fk.angles[0]]-ang[:, 0])/(2*torch.pi)).round()
            posture = self.fk.pack(p, ang, plan.posture[:, i])
            v = (posture-old_target)/DT
            a = (posture-2*old_target+older_target)/DT**2
            target = BatchTarget(foot.sole, foot.sole_q, p, rot, posture, v, a, foot.contacts, plan.reachable[:, i])
            result = self.solver.solve_batch(previous, target, previous, older, tick, requested,
                                              previous_sole=previous_frame.foot_position,
                                              previous_contacts=previous_frame.contacts)
            ok, failed = result.success, requested & ~result.success
            self.failure[scope] = torch.where(failed, result.failure, self.failure[scope])
            self.failure_tick[scope] = torch.where(failed, tick, self.failure_tick[scope])
            self.failure_commands[scope] = choose(failed, s.command, self.failure_commands[scope])
            self.failure_phase[scope] = torch.where(failed, foot.clock, self.failure_phase[scope])
            self.metrics[scope, :4] += torch.stack((requested, ok, result.iterations, failed), dim=1)
            mask &= ~failed
            frame = self._frame(result, foot, s.command, previous)
            local = ok.nonzero(as_tuple=True)[0]
            ids = scope[local]
            if len(ids):
                t = tick[local]
                self.ring.write(ids, t, ReferenceFrame(*(x[local] for x in frame)))
                self.gait_history.write(ids, t, type(s)(*(x[local] for x in s)))
                self.feet_history.write(ids, t, type(foot)(*(x[local] for x in foot)))
                self.trajectory.write(ids, t, _History(result.q[local], p[local], rot[local], posture[local]))
                self.ring.tail[ids] = t
            previous, older = choose(ok, result.q, previous), choose(ok, previous, older)
            old_target, older_target = choose(ok, posture, old_target), choose(ok, old_target, older_target)
            previous_frame = ReferenceFrame(*(choose(ok, new, old)
                                             for new, old in zip(frame, previous_frame, strict=True)))

    @torch.no_grad()
    def ensure_future(self, minimum=66):
        """保护已消费和承诺的前缀，按有限块补充；失败后对应环境保持显式不可用。"""
        if not 0 <= minimum <= self.future:
            raise ValueError("请求前视超出环形参考容量")
        head, tail = self.ring.head, self.ring.tail
        changed = (self.request != self.planned).any(-1) & (self.failure == Failure.OK)
        window = tail-head
        wanted = torch.where((window <= self.future-self.refill) | changed, self.future, minimum)
        renew = torch.zeros_like(changed)
        if bool(changed.any()):
            guard = torch.minimum(tail, head+self.protect)
            state = self.gait_history.read(self.envs, guard)
            event = torch.where(state.kind > 0, state.end, guard+1)
            cut = torch.minimum(tail, torch.maximum(guard, event-3))
            overwritten = tail-cut
            renew = changed & (cut >= 2) & (overwritten > 0)
            self.ring.revision += changed
            self.metrics[:, 4] += torch.where(changed, overwritten, 0)
            self.metrics[:, 5] += changed
            self.ring.tail = torch.where(changed, cut, tail)
            self.planned = choose(changed, self.request, self.planned)
        for _ in range((self.future+self.refill-1)//self.refill):
            missing = (head+wanted-self.ring.tail).clamp_min(0)
            missing = torch.where(self.failure == Failure.OK, missing, 0)
            if not bool((missing > 0).any()):
                break
            self._append(missing, renew)
            renew = torch.zeros_like(renew)
        return (self.ring.tail-head >= minimum) & (self.failure == Failure.OK)

    @torch.no_grad()
    def advance(self, mask=None, *, refill=True):
        """只消费实际有效节点。无可用节点时保留索引并返回无效标记。"""
        envs = self.envs
        if mask is None:
            mask = torch.ones_like(envs, dtype=torch.bool)
        chosen = self.ring.head+mask
        result = self.ring.get(envs, chosen)
        self.ring.head = torch.where(mask & result.valid, chosen, self.ring.head)
        if refill:
            self.ensure_future()
        return result
