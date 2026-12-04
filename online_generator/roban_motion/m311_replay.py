"""采集时冻结的 67 节点参考，按环境、Episode、时间及版本共享存储。"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .m311_online import ReferenceFrame
from .m311_solver import DT


class SnapshotValues(NamedTuple):
    root_position: torch.Tensor
    root_orientation: torch.Tensor
    root_velocity: torch.Tensor
    root_angular_velocity: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    foot_position: torch.Tensor
    foot_orientation: torch.Tensor
    contact: torch.Tensor
    progress: torch.Tensor
    stance: torch.Tensor
    stance_since: torch.Tensor
    landing_goal: torch.Tensor


class ReferenceSnapshot(NamedTuple):
    first: torch.Tensor
    episode: torch.Tensor
    versions: torch.Tensor
    values: SnapshotValues

    @property
    def start_frame(self):
        # SuperMimic F2 时钟为 start_frame + ep_step；在线 Episode 从零计时。
        return torch.zeros_like(self.first)

    def index(self, ids):
        return ReferenceSnapshot(self.first[ids], self.episode[ids], self.versions[ids],
                                 SnapshotValues(*(x[ids] for x in self.values)))

    def lookup(self, indices):
        offset = indices-self.first[:, None]
        torch._assert_async(((offset >= 0) & (offset < self.versions.shape[1])).all(),
                            "快照索引超出采集时的参考跨度")
        rows = torch.arange(len(self.first), device=indices.device)[:, None]
        return SnapshotValues(*(x[rows, offset] for x in self.values))


def snapshot_values(frame: ReferenceFrame, stance, since, goal):
    """训练使用原网络 FP32，规划和可行性仍用 FP64。"""
    return SnapshotValues(frame.root_position.float(), frame.root_orientation.float(), frame.root_velocity.float(),
                          frame.root_angular_velocity.float(), frame.joint_position.float(), frame.joint_velocity.float(),
                          frame.foot_position.float(), frame.foot_orientation.float(), frame.contacts,
                          torch.where(frame.contacts, 0., frame.swing_progress).float(), stance.float(), since, goal.float())


@torch.no_grad()
def capture_reference(generator, lookahead=66):
    start = generator.ring.head
    offsets = torch.arange(lookahead+1, device=start.device)
    ids = generator.envs
    selection = generator.provider.get_future(ids, start, offsets, episode_id=generator.ring.episode)
    if not bool(selection.valid.all()):
        raise RuntimeError("本轮无法冻结完整的 Actor/Critic 目标，参考查询无效")
    route = getattr(generator, "snapshot_foot_data", None)
    foot = None if route is None else route(ids, selection.tick)
    if foot is None:
        planned = generator.gait_history.read(ids, selection.tick)
        side = planned.completed.remainder(2)[..., None]
        chose = torch.arange(2, device=start.device) == side
        target = torch.where(chose[..., None], planned.goal[..., None, :], planned.stance)
        foot = (planned.stance, planned.stance_since, target)
    values = snapshot_values(selection.frame, *foot)
    return ReferenceSnapshot(start.clone(), generator.ring.episode.clone(), selection.version, values)


class VersionedSnapshotReplay:
    """固定容量共享帧池。每条转移只持有索引，淘汰时归还引用计数。"""

    def __init__(self, sample, replay_steps, live_capacity, *, pool_frames=None):
        batch, look = sample.versions.shape
        self.steps, self.live_capacity = replay_steps, live_capacity
        self.capacity = pool_frames or 2*(replay_steps+look)
        self.rows = torch.arange(batch, device=sample.first.device)
        base = sample.first
        self.offset = torch.arange(look, device=base.device)
        self.pointer = torch.zeros_like(base)
        self.tags = base.new_full((batch, self.capacity, 3), -1)
        self.owner = base.new_zeros((batch, self.capacity))
        self.map = base.new_full((batch, live_capacity), -1)
        self.data = SnapshotValues(*(x.new_zeros((batch, self.capacity)+x.shape[2:]) for x in sample.values))
        self.links = torch.zeros((replay_steps, batch, look), dtype=torch.int32, device=base.device)
        self.ptr = self.size = 0
        self.copied = base.new_zeros(())
        self.requested = base.new_zeros(())

    @torch.no_grad()
    def add(self, sample):
        ticks = sample.first[:, None]+self.offset
        tag = torch.stack((sample.episode[:, None].expand_as(ticks), ticks, sample.versions), -1)
        key = ticks.remainder(self.live_capacity)
        candidate = self.map[self.rows[:, None], key]
        matches = (candidate >= 0) & (self.tags[self.rows[:, None], candidate.clamp_min(0)] == tag).all(-1)
        misses = ~matches
        rank = misses.cumsum(1)-1
        slot = (self.pointer[:, None]+rank).remainder(self.capacity)
        refs = torch.where(matches, candidate, slot)
        r, k = misses.nonzero(as_tuple=True)
        new_slot = slot[r, k]
        # 先模拟淘汰及本次已命中引用，再决定是否可以覆盖槽位。
        remaining = self.owner.clone()
        if self.size == self.steps:
            old = self.links[self.ptr].long()
            remaining.scatter_add_(1, old, -torch.ones_like(old))
        remaining.scatter_add_(1, candidate.clamp_min(0), matches.to(remaining.dtype))
        if (not bool((remaining[r, new_slot] == 0).all())
                or bool((misses.sum(1) > self.capacity).any())):
            raise RuntimeError("共享参考池不足，采集快照保持原状")
        self.tags[r, new_slot] = tag[r, k]
        for dst, src in zip(self.data, sample.values, strict=True):
            dst[r, new_slot] = src[r, k]
        self.pointer += misses.sum(1)
        self.map[self.rows[:, None], key] = refs
        self.owner = remaining
        self.owner.scatter_add_(1, slot, misses.to(self.owner.dtype))
        self.links[self.ptr] = refs.to(self.links.dtype)
        self.ptr = (self.ptr+1) % self.steps
        self.size = min(self.size+1, self.steps)
        self.copied += misses.sum()
        self.requested += misses.numel()

    def load(self, replay_rows, env_ids):
        valid_row = ((replay_rows-self.ptr) % self.steps) >= self.steps-self.size
        torch._assert_async(valid_row.all(), "回放指针未持有参考快照")
        slots = self.links[replay_rows, env_ids].long()
        index = env_ids[:, None], slots
        tags = self.tags[index]
        first = tags[:, 0, 1]
        episode = tags[:, 0, 0]
        consistent = (tags[..., 1] == first[:, None]+self.offset) & (tags[..., 0] == episode[:, None])
        torch._assert_async(consistent.all(), "回放参考跨 Episode 或存在断点")
        return ReferenceSnapshot(first, episode, tags[..., 2], SnapshotValues(*(x[index] for x in self.data)))

    @property
    def nbytes(self):
        arrays = (*self.data, self.tags, self.owner, self.map, self.links, self.pointer)
        return sum(x.numel()*x.element_size() for x in arrays)
