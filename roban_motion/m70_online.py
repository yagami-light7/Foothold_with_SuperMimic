"""将三维足步接入 TemporalGenerator 的时钟、足步状态和有界缓存。"""

from enum import IntFlag
from typing import NamedTuple

import torch

from .foothold import Footstep, Foothold, FootholdResult
from .m311_kinematics import choose
from .m311_online import _Slots
from .m313_reference import FUTURE
from .m313_temporal import TemporalGenerator


class FootstepWindow(NamedTuple):
    foothold: FootholdResult
    tick: torch.Tensor
    episode: torch.Tensor
    version: torch.Tensor
    available: torch.Tensor
    present: torch.Tensor

    @property
    def valid(self):
        return self.present & self.foothold.valid


class SubmissionIssue(IntFlag):
    OK = 0
    STALE = 1
    PROTECTED = 2
    TIMING = 4
    HORIZON = 8
    FOOTHOLD = 16


class Submission(NamedTuple):
    issue: torch.Tensor
    foothold_issue: torch.Tensor
    version: torch.Tensor

    @property
    def accepted(self):
        return self.issue == SubmissionIssue.OK


class FootstepToken(NamedTuple):
    episode: torch.Tensor
    version: torch.Tensor
    earliest_liftoff: torch.Tensor
    latest_touchdown: torch.Tensor


class _Scheduled(NamedTuple):
    foot: torch.Tensor
    position: torch.Tensor
    orientation: torch.Tensor
    liftoff: torch.Tensor
    touchdown: torch.Tensor
    version: torch.Tensor


class TerrainFootstepMixin:
    """预览使用原 GaitState 环，只有无限零高平地可选择原全身发布。"""

    def __init__(self, *args, terrain, terrain_ids=None, preview_only=True, **kwargs):
        if not preview_only and not terrain.legacy_flat:
            raise ValueError("只有无边界的零高平地可启用原全身 Reference")
        super().__init__(*args, **kwargs)
        if (self.revision, self.future, self.protect) != ("F", 86, 26):
            raise ValueError("三维足步接口使用 F 版及原 86/26 节点契约")
        self.preview_only = preview_only
        self.foothold = Foothold.from_generator(self, terrain)
        self.terrain_ids = torch.zeros_like(self.envs)
        if terrain_ids is not None:
            self._validate_terrain_ids(self.envs, terrain_ids)
            self.terrain_ids.copy_(terrain_ids)
        if preview_only:
            self.ring.slot_tick.fill_(-1)
            self.preview_versions = self.ring.slot_version.clone()
            self.preview_tail = torch.zeros_like(self.envs)
            self.external_after = self.envs.new_full((self.batch,), -1)
            state = self.gait_history.read(self.envs, self.ring.head)
            initial = _Scheduled(state.completed, state.goal, state.goal_q, state.lift, state.end, state.tick)
            self.schedule = _Slots(initial, self.ring.capacity)
            self.schedule.data[-1].fill_(-1)

    def _validate_terrain_ids(self, env_ids, terrain_ids):
        if (terrain_ids.shape != env_ids.shape or terrain_ids.dtype != torch.long
                or terrain_ids.device != env_ids.device):
            raise ValueError("地形编号须为与环境同设备、同形状的 long 张量")
        torch._assert_async(((terrain_ids >= 0) & (terrain_ids < self.foothold.terrain.count)).all(),
                            "地形编号越界")

    @torch.no_grad()
    def reset(self, env_ids, initial_states=None, gait_commands=None, *, terrain_ids=None):
        if len(env_ids) == 0:
            return
        if terrain_ids is not None:
            self._validate_terrain_ids(env_ids, terrain_ids)
        if not self.preview_only:
            super().reset(env_ids, initial_states, gait_commands)
        else:
            q = self.neutral.expand(len(env_ids), -1) if initial_states is None else initial_states
            command = self.request[env_ids].new_zeros((len(env_ids), 3)) if gait_commands is None else gait_commands
            if q.shape != (len(env_ids), 27) or command.shape != (len(env_ids), 3):
                raise ValueError("复位配置和命令须与环境索引一一对应")
            torch._assert_async(q.isfinite().all(), "初始配置含非有限数据")
            self.check_commands(command)
            state, foot, _, toes = self.gait.initial(self.fk.configuration(q), q)
            ring = self.ring
            ring.head[env_ids] = self.preview_tail[env_ids] = 0
            ring.episode[env_ids] += 1
            ring.revision[env_ids] += 1
            self.preview_versions[env_ids] = -1
            self.preview_versions[env_ids, 0] = ring.revision[env_ids]
            self.gait_history.write(env_ids, state.tick, state)
            self.feet_history.write(env_ids, state.tick, foot)
            self.toes[env_ids] = toes
            self.request[env_ids] = self.planned[env_ids] = command
            self.external_after[env_ids] = -1
            self.schedule.data[-1][env_ids] = -1
        if terrain_ids is not None:
            self.terrain_ids[env_ids] = terrain_ids

    @torch.no_grad()
    def set_commands(self, env_ids, commands):
        if self.preview_only and bool((self.external_after[env_ids] >= 0).any()):
            raise ValueError("外部足步模式使用 submit_footsteps，复位后可切回参数步态")
        super().set_commands(env_ids, commands)

    def ensure_future(self, minimum=FUTURE):
        if self.preview_only:
            return torch.zeros_like(self.envs, dtype=torch.bool)
        return super().ensure_future(minimum)

    def step_training(self, active, *, refill=True):
        if self.preview_only:
            raise RuntimeError("地形预览仅生成 Footstep")
        return super().step_training(active, refill=refill)

    def _advance_preview(self, state, command, toes):
        return self.gait.advance(state, command, toes)[0]

    @torch.no_grad()
    def ensure_footsteps(self):
        if not self.preview_only:
            return self.ensure_future(self.future)
        ring, ids = self.ring, self.envs
        changed = (self.request != self.planned).any(-1)
        # 在保护点继承原 GaitState，进行中的摆腿目标继续到触地。
        guard = torch.minimum(self.preview_tail, ring.head+self.protect)
        tail = torch.where(changed, guard, self.preview_tail)
        ring.revision += changed
        self.planned = choose(changed, self.request, self.planned)
        target = ring.head+self.future
        remaining = target-tail
        count = int(remaining.max())
        if count:
            state = self.gait_history.read(ids, tail)
            version = self.preview_versions[ids, tail.remainder(ring.capacity)]
            for i in range(count):
                needed = i < remaining
                next_state = self._advance_preview(state, self.planned, self.toes)
                state = type(state)(*(choose(needed, new, old) for new, old in zip(next_state, state, strict=True)))
                slots = state.tick.remainder(ring.capacity)
                version = torch.where(needed & ((state.kind == 0) | (state.start == state.tick)), ring.revision, version)
                self.gait_history.write(ids, state.tick, state)
                # 只写足步状态，发布环的有效节点标识保持空。
                self.preview_versions[ids, slots] = version
            self.preview_tail.copy_(target)
        return torch.ones_like(ids, dtype=torch.bool)

    @torch.no_grad()
    def advance_footsteps(self, mask):
        if not self.preview_only:
            raise RuntimeError("平地全身模式使用原 advance 或 step_training")
        if mask.shape != self.envs.shape or mask.dtype != torch.bool or mask.device != self.envs.device:
            raise ValueError("预览推进须提供按环境排列的布尔掩码")
        self.ensure_footsteps()
        self.ring.head += mask

    @torch.no_grad()
    def footstep_window(self, env_ids, offsets=None):
        """按规划节点读取已启动或已排定的足步，返回独立于缓存的张量。"""
        ring = self.ring
        offsets = torch.arange(FUTURE+1, device=env_ids.device) if offsets is None else offsets
        if offsets.ndim != 1 or offsets.dtype != torch.long or offsets.device != env_ids.device:
            raise ValueError("足步偏移须为同设备的一维 long 张量")
        ticks = ring.head[env_ids, None]+offsets
        ids = env_ids[:, None]
        slots = ticks.remainder(ring.capacity)
        tail = (self.preview_tail if self.preview_only else ring.tail)[ids]
        available = (offsets >= 0) & (offsets <= self.future) & (ticks <= tail)
        state = self.gait_history.read(env_ids, ticks)
        if self.preview_only:
            return self._preview_window(env_ids, ticks, state, self.preview_versions[ids, slots], available)
        step = Footstep(state.completed.remainder(2), state.goal, state.goal_q, state.lift, state.end)
        available &= ring.slot_tick[ids, slots] == ticks
        present = available & (state.kind > 0)
        normal = torch.zeros_like(step.position)
        normal[..., 2] = 1.
        gap = step.position[..., 2]
        foothold = FootholdResult(step, normal, torch.zeros_like(ticks), gap, gap)
        return self._mask_window(env_ids, ticks, foothold, ring.slot_version[ids, slots], available, present)

    def _preview_window(self, env_ids, ticks, state, version, available):
        ids = env_ids[:, None]
        boundary = self.external_after[ids]
        running = (state.kind > 0) & ((boundary < 0) | (state.start <= boundary) & (state.end <= boundary))
        schedule = _Scheduled(*(x[env_ids] for x in self.schedule.data))
        matches = ((schedule.version[:, None, :] >= 0) & (schedule.liftoff[:, None, :] <= ticks[..., None])
                   & (ticks[..., None] < schedule.touchdown[:, None, :]))
        ext = matches.any(-1)
        member = matches.long().argmax(-1)
        row = torch.arange(len(env_ids), device=env_ids.device)[:, None]
        requested = _Scheduled(*(x[row, member] for x in schedule))
        step = Footstep(state.completed.remainder(2), state.goal, state.goal_q, state.lift, state.end)
        step = Footstep(*(choose(ext, x, y) for x, y in zip(requested[:5], step, strict=True)))
        version = torch.where(ext, requested.version, version)
        foothold = self.foothold.adapt(step, self.terrain_ids[ids], preserve=ext)
        return self._mask_window(env_ids, ticks, foothold, version, available, available & (running | ext))

    def _mask_window(self, env_ids, ticks, foothold, version, available, present):
        masked_step = Footstep(*(choose(present, x, torch.zeros_like(x)) for x in foothold.step))
        foothold = FootholdResult(masked_step, *(choose(present, x, torch.zeros_like(x)) for x in foothold[1:]))
        return FootstepWindow(foothold, ticks, self.ring.episode[env_ids], torch.where(present, version, -1),
                              available, present)

    def footstep_snapshot(self, env_ids):
        snapshot = self.footstep_window(env_ids)
        torch._assert_async(snapshot.available.all(), "足步快照需要 67 个已规划节点")
        return snapshot

    def _submission_guard(self, env_ids, old):
        head = self.ring.head[env_ids]
        guard = head+self.protect
        state = self.gait_history.read(env_ids, guard)
        prior_boundary = self.external_after[env_ids]
        internal = (state.kind > 0) & ((prior_boundary < 0) | (state.end <= prior_boundary))
        boundary = torch.where(internal, torch.maximum(guard, state.end), guard)
        protected = (old.version >= 0) & (old.liftoff <= guard[:, None]) & (old.touchdown > head[:, None])
        boundary = torch.maximum(boundary, old.touchdown.masked_fill(~protected, 0).amax(-1))
        return boundary, protected

    @torch.no_grad()
    def footstep_token(self, env_ids):
        if not self.preview_only:
            raise RuntimeError("平地全身模式没有外部足步提交令牌")
        self.ensure_footsteps()
        old = _Scheduled(*(x[env_ids] for x in self.schedule.data))
        boundary, _ = self._submission_guard(env_ids, old)
        head = self.ring.head[env_ids]
        return FootstepToken(self.ring.episode[env_ids], self.ring.revision[env_ids],
                             torch.maximum(head+self.protect+1, boundary), head+self.future)

    @torch.no_grad()
    def submit_footsteps(self, env_ids, steps, present, *, episode, version):
        """每环境整条后缀原子替换，逐步提供地形失败位，保留原始位姿和时序。"""
        if not self.preview_only:
            raise RuntimeError("外部足步必须提交给预览模式")
        if env_ids.ndim != 1 or env_ids.dtype != torch.long or env_ids.device != self.envs.device:
            raise ValueError("环境编号须为生成器设备上的一维 long 张量")
        if present.ndim != 2:
            raise ValueError("有效位须为 [环境,步数]")
        n, width = present.shape
        if n != len(env_ids) or not 1 <= width <= self.future or present.dtype != torch.bool:
            raise ValueError("有效位须为 [环境,步数]，步数介于 1 与未来容量之间")
        for value, shape, dtype in zip(steps, ((n, width), (n, width, 3), (n, width, 4), (n, width), (n, width)),
                                       (torch.long, self.fk.dtype, self.fk.dtype, torch.long, torch.long), strict=True):
            if value.shape != shape or value.dtype != dtype or value.device != env_ids.device:
                raise ValueError("Footstep 张量形状、类型或设备不符")
        if (present.device != env_ids.device or episode.shape != env_ids.shape or version.shape != env_ids.shape
                or any(x.device != env_ids.device or x.dtype != torch.long for x in (episode, version))):
            raise ValueError("有效位、Episode 和版本须与环境索引匹配")
        torch._assert_async(((env_ids >= 0) & (env_ids < self.batch)).all(), "环境编号越界")
        torch._assert_async((env_ids.sort().values.diff() > 0).all(), "环境编号必须唯一")
        self.ensure_footsteps()
        ring = self.ring
        ids = env_ids[:, None]
        head = ring.head[env_ids]
        guard = head+self.protect
        prior_boundary = self.external_after[env_ids]
        old = _Scheduled(*(data[env_ids] for data in self.schedule.data))
        boundary, protected = self._submission_guard(env_ids, old)
        lift, land = steps.liftoff, steps.touchdown
        invalid_timing = (present & (land <= lift)).any(-1)
        invalid_timing |= (present[:, 1:] & (~present[:, :-1] | (lift[:, 1:] < land[:, :-1]))).any(-1)
        terrain_issue = self.foothold.check(steps, self.terrain_ids[ids]).issue.masked_fill(~present, 0)
        stale = (episode != ring.episode[env_ids]) | (version != ring.revision[env_ids])
        issue = stale.long()*SubmissionIssue.STALE
        issue |= (present & ((lift <= guard[:, None]) | (lift < boundary[:, None]))).any(-1).long()*SubmissionIssue.PROTECTED
        issue |= invalid_timing.long()*SubmissionIssue.TIMING
        issue |= (present & (land > head[:, None]+self.future)).any(-1).long()*SubmissionIssue.HORIZON
        issue |= (terrain_issue != 0).any(-1).long()*SubmissionIssue.FOOTHOLD
        accepted = issue == 0
        current = ring.revision[env_ids]+accepted
        effective = torch.where(accepted & (prior_boundary < 0), boundary, prior_boundary)
        # 大小固定的 scatter 保持 GPU 常驻，不为稀疏更新逐环境回读。
        source = torch.arange(width, device=env_ids.device).expand_as(present)
        member = old.version.new_full(old.version.shape, -1)
        member.scatter_reduce_(1, lift.remainder(self.schedule.capacity), source.masked_fill(~present, -1),
                               reduce="amax")
        added = accepted[:, None] & (member >= 0)
        keep = ~accepted[:, None] | protected
        row = torch.arange(n, device=env_ids.device)[:, None]
        incoming = _Scheduled(*(x[row, member.clamp_min(0)] for x in steps), current[:, None].expand_as(member))
        values = [choose(added, value, previous) for value, previous in zip(incoming[:-1], old[:-1], strict=True)]
        values.append(torch.where(added, incoming.version, old.version.masked_fill(~keep, -1)))
        for dst, value in zip(self.schedule.data, values, strict=True):
            dst[env_ids] = value
        self.external_after[env_ids] = effective
        ring.revision[env_ids] = current
        return Submission(issue, terrain_issue, current)


class TerrainTemporalGenerator(TerrainFootstepMixin, TemporalGenerator):
    """在原 TemporalGenerator 构造参数上默认采用 M3.14.1-F。"""

    def __init__(self, *args, revision="F", **kwargs):
        super().__init__(*args, revision=revision, **kwargs)
