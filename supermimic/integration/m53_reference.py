"""M3.13 参考记录附加双肘位置，复用原版本标签与快照引用计数。"""

import torch

from roban_motion.m311_online import ReferenceFrame
from roban_motion.m311_replay import snapshot_values
from roban_motion.m313_reference import (WIDTH, HybridReference, LiveCache, SnapshotPool, StaticBank,
                                         Ticket, decode, encode, from_legacy)
from roban_motion.m313_reward import ActualFK, LayeredKinematics


class ElbowTicket(Ticket):
    def sample(self, ticks, fields):
        # 仅奖励查询附带派生肘位置；Actor 和 Critic 沿用原字段及形状。
        include_elbows = 'elbow_local' in fields or ('quality' in fields and 'hand' in fields)
        if not include_elbows:
            return super().sample(ticks, fields)
        offset = self.offsets(ticks)
        record = self.reader(self, ticks, offset)
        result = decode(record, tuple(key for key in fields if key != 'elbow_local'))
        if 'foot_v' in result:
            zero = (offset == 0) & self.velocity_at_start_zero[:, None]
            result['foot_v'] = torch.where(zero[..., None, None], 0., result['foot_v'])
        result['elbow_local'] = record[..., WIDTH:].unflatten(-1, (2, 3))
        return result


class ElbowLiveCache(LiveCache):
    def __init__(self, generator, task):
        super().__init__(generator, LayeredKinematics(task.kin), task.motion, task)
        self.elbows = task.arm_keypoints
        self.data.resize_(*self.data.shape[:-1], WIDTH+6)

    @torch.no_grad()
    def prepare(self, envs):
        g, ring = self.g, self.g.ring
        ticks = ring.head[envs, None]+self.offsets
        slots = ticks.remainder(ring.capacity)
        versions = ring.slot_version[envs[:, None], slots]
        episode = ring.episode[envs, None].expand_as(ticks)
        valid = ((ring.slot_tick[envs[:, None], slots] == ticks) & (ticks <= ring.tail[envs, None])
                 & ring.frames.data[ReferenceFrame._fields.index('quality')][envs[:, None], slots])
        torch._assert_async(valid.all(), '训练查询跨入未发布或失效参考')
        tags = torch.stack((episode, ticks, versions), -1)
        rows, offsets = (self.tags[envs[:, None], slots] != tags).any(-1).nonzero(as_tuple=True)
        if len(rows):
            ids, local = envs[rows], ticks[rows, offsets]
            frame = ring.frames.read(ids, local)
            plan = g.gait_history.read(ids, local)
            swing = torch.arange(2, device=ids.device) == plan.completed.remainder(2)[:, None]
            goal = torch.where(swing[..., None], plan.goal[:, None], plan.stance)
            previous = (local-1).clamp_min(0).remainder(ring.capacity)
            old_foot = ring.frames.data[ReferenceFrame._fields.index('foot_position')][ids, previous].float()
            values = snapshot_values(frame, plan.stance, plan.stance_since, goal)
            # 原参考 FK 已在根部单位位姿下计算手与足，直接读取同次 FK 的肘锚点。
            kin = ActualFK(self.kin)
            payload = from_legacy(values, (local, old_foot), kin, self.feet, self.hands, self.landing_seconds)
            elbows = self.elbows.elbows(*kin.results[:2]).flatten(-2)
            self.data[ids, slots[rows, offsets]] = torch.cat((encode(payload), elbows), -1)
            self.tags[ids, slots[rows, offsets]] = tags[rows, offsets]
        self.computed += len(rows)
        self.requested += ticks.numel()
        return versions


class ElbowReference(HybridReference):
    @classmethod
    def from_task(cls, task, generator, batch):
        bank = StaticBank.from_motion(task.motion, task)
        bank.records = torch.cat((bank.records, task.elbow_reference.flatten(-2)), -1)
        return cls(bank, ElbowLiveCache(generator, task) if generator is not None else None,
                   batch, task.default_q.device)

    def ticket(self, ids, first, episode, clip, online, versions, reader):
        limit = torch.where(online, first+versions.shape[-1]-1, self.bank.final_tick(clip))
        return ElbowTicket(ids, first, episode, clip, online, limit, versions, reader,
                           online | self.bank.online_semantics)

    def merge_records(self, active, on, off, clips, ticks):
        if active is None:
            return self.bank.read(clips, ticks)
        if not len(off):
            return active
        # 读取已有缓存的最后一维，兼容混合来源的六个扩展列。
        value = active.new_empty((*ticks.shape, active.shape[-1]))
        value[on], value[off] = active, self.bank.read(clips[off], ticks[off])
        return value

    def _read(self, ticket, ticks, offset):
        on, off = self.online_envs, self.offline_envs
        torch._assert_async((self.episode == ticket.episode).all(), '现场票据已经跨 Episode')
        if not len(on):
            return self.bank.read(ticket.clip, ticks)
        versions = ticket.versions[on[:, None], offset[on]]
        active = self.cache.read(ticket.envs[on], ticks[on], self.cache.g.ring.episode[on], versions)
        return self.merge_records(active, on, off, ticket.clip, ticks)


class ElbowSnapshotPool(SnapshotPool):
    def __init__(self, provider, replay_steps, *, capacity=None):
        super().__init__(provider, replay_steps, capacity=capacity)
        self.data.resize_(*self.data.shape[:-1], provider.bank.records.shape[-1])

    def load(self, replay_rows, envs):
        # 写入、去重和回收沿用 SnapshotPool。这里只改变混合读取时的记录宽度。
        torch._assert_async((((replay_rows-self.ptr) % self.steps) >= self.steps-self.size).all(),
                            '回放索引没有有效的训练样本')
        first, episode, clip, source = self.keys[replay_rows, envs].unbind(-1)
        slot = self.links[replay_rows, envs].long()
        on = source.nonzero(as_tuple=True)[0]
        off = (~source.bool()).nonzero(as_tuple=True)[0]
        versions = torch.zeros_like(slot)
        active = None
        if len(on):
            indices = (envs[on, None], slot[on].clamp_min(0))
            tags = self.tags[indices]
            valid = ((slot[on] >= 0) & (self.owner[indices] > 0)
                     & (tags[..., 0] == episode[on, None]) & (tags[..., 1] == first[on, None]+self.offsets))
            torch._assert_async(valid.all(), '快照已回收或发生跨 Episode 访问')
            active = self.data[indices]
            versions[on] = tags[..., 2]

        def read(ticket, ticks, offsets):
            live = None if active is None else active[torch.arange(len(on), device=envs.device)[:, None], offsets[on]]
            return self.provider.merge_records(live, on, off, ticket.clip, ticks)

        return self.provider.ticket(envs, first, episode, clip, source.bool(), versions, read)
