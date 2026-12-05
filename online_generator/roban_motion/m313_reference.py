"""按 Episode、来源、节点和发布版本共享参考与不可变派生量。"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch

from .m311_solver import DT


FUTURE = 66

SHAPES = {
    "root_p": (3,), "root_R": (3, 3), "root_v": (3,), "root_w": (3,), "q": (21,), "qd": (21,),
    "foot_p": (2, 3), "foot_R": (2, 3, 3), "foot_v": (2, 3), "foot_w": (2, 3),
    "contact": (2,), "contact_valid": (2,), "phase": (2,), "stance_p": (2, 3),
    "quality": (), "hand": (2, 3), "swing_envelope": (2,), "landing_window": (2,),
    "landing_mix": (2,), "landing_goal": (2, 3),
}
BOOLEAN = {"contact", "contact_valid"}
ACTOR_FIELDS = ("foot_p", "foot_R", "contact", "phase", "root_p", "root_R")
CRITIC_FIELDS = ("root_p", "root_R", "root_v", "root_w", "q", "qd")
REWARD_FIELDS = ("q", "root_R", "root_p", "quality", "foot_p", "foot_R", "foot_v", "contact",
                 "contact_valid", "stance_p", "hand", "swing_envelope", "landing_window", "landing_mix",
                 "landing_goal", "foot_w", "phase")


def _columns():
    offset = 0
    for key, shape in SHAPES.items():
        width = prod(shape)
        yield key, slice(offset, offset+width)
        offset += width


COLUMNS = dict(_columns())
WIDTH = sum(prod(shape) for shape in SHAPES.values())


def encode(values):
    shape = values["root_p"].shape[:-1]
    return torch.cat([values[key].reshape(*shape, prod(size)).float() for key, size in SHAPES.items()], -1)


def decode(record, fields=REWARD_FIELDS):
    result = {}
    for name in fields:
        value = record[..., COLUMNS[name]].reshape(record.shape[:-1]+SHAPES[name])
        result[name] = value.bool() if name in BOOLEAN else value
    return result


def from_legacy(values, previous, kin, feet, hands, landing_seconds):
    from supermimic.roban_task import smoothstep
    from supermimic.rotations import quat_to_mat

    q, qd = values.joint_position, values.joint_velocity
    shape = q.shape[:-1]
    root_R, foot_R = quat_to_mat(values.root_orientation), quat_to_mat(values.foot_orientation)
    zero = q.new_zeros((*shape, 3))
    identity = torch.eye(3, device=q.device, dtype=q.dtype).expand(*shape, 3, 3)
    with torch.profiler.record_function("m313.reference_fk"):
        bp, _, _, bw = kin.forward(zero, identity, zero, zero, q, qd)
    world_w = values.root_angular_velocity[..., None, :]+(root_R[..., None, :, :] @ bw[..., feet, :, None]).squeeze(-1)
    contact = values.contact
    progress = values.progress
    after = (previous[0][..., None]-values.stance_since).to(q.dtype)*DT
    support = (1-smoothstep(after/landing_seconds))*contact
    support *= values.stance_since >= 0
    swing = smoothstep((progress-.5)*2)*(~contact)
    # 在线的足位使用已验收的实际 FK。支撑锚和计划落脚目标单独保存。
    return dict(root_p=values.root_position, root_R=root_R, root_v=values.root_velocity,
                root_w=values.root_angular_velocity, q=q, qd=qd, foot_p=values.foot_position,
                foot_R=foot_R, foot_v=(values.foot_position-previous[1])/DT, foot_w=world_w,
                contact=contact, contact_valid=torch.ones_like(contact), phase=progress, stance_p=values.stance,
                quality=torch.ones_like(progress[..., 0]), hand=bp[..., hands, :],
                swing_envelope=smoothstep(progress/.15)*smoothstep((1-progress)/.15)*(~contact),
                landing_window=support+swing,
                landing_mix=smoothstep(after/(landing_seconds*.5))*(support > 0.),
                landing_goal=torch.where(contact[..., None], values.stance, values.landing_goal))


class StaticBank:
    """静态库按已有片段的首、末帧寻址，回放只持有片段身份。"""

    def __init__(self, records, first, last, *, online_semantics=False):
        self.records, self.first, self.last = records, first, last
        self.online_semantics = online_semantics

    @classmethod
    @torch.no_grad()
    def from_motion(cls, motion, task):
        from supermimic.integration.m411_hand import torso_local_points

        hands = task.hand_ids
        local = torso_local_points(motion.root_p, motion.root_R, motion.body_p[:, hands])
        data = dict(root_p=motion.root_p, root_R=motion.root_R, root_v=motion.root_v, root_w=motion.root_w,
                    q=motion.q, qd=motion.qd, foot_p=motion.target_foot_p, foot_R=motion.foot_R,
                    foot_v=motion.foot_v, foot_w=motion.body_w[:, motion.foot_indices], contact=motion.contact,
                    contact_valid=motion.contact_valid, phase=motion.phase, stance_p=motion.stance_p,
                    quality=motion.quality, hand=local, swing_envelope=task.swing_envelope,
                    landing_window=task.landing_window, landing_mix=task.landing_contact_blend,
                    landing_goal=task.landing_foot_target)
        return cls(encode(data), motion.clip_start, motion.clip_end)

    def read(self, clips, ticks):
        return self.records[torch.minimum(self.first[clips, None]+ticks, self.last[clips, None])]

    def final_tick(self, clips):
        return self.last[clips]-self.first[clips]

    @property
    def nbytes(self):
        return self.records.numel()*self.records.element_size()


class LiveCache:
    """派生量在对应已发布版本被首次查询时计算，后续仅索引同一节点。"""

    def __init__(self, generator, kin, motion, task):
        self.g = generator
        self.kin, self.feet, self.hands = kin, motion.foot_indices, task.hand_ids
        self.landing_seconds = task.cfg.landing_hold_s
        ring = generator.ring
        self.data = torch.empty((generator.batch, ring.capacity, WIDTH), device=ring.head.device, dtype=torch.float32)
        self.tags = ring.slot_tick.new_full((*ring.slot_tick.shape, 3), -1)
        self.offsets = torch.arange(FUTURE+1, device=ring.head.device)
        self.computed = ring.head.new_zeros(())
        self.requested = 0

    @torch.no_grad()
    def prepare(self, envs):
        from .m311_online import ReferenceFrame
        from .m311_replay import snapshot_values

        g, ring = self.g, self.g.ring
        ticks = ring.head[envs, None]+self.offsets
        slots = ticks.remainder(ring.capacity)
        versions = ring.slot_version[envs[:, None], slots]
        episode = ring.episode[envs, None].expand_as(ticks)
        valid = ((ring.slot_tick[envs[:, None], slots] == ticks) & (ticks <= ring.tail[envs, None]) &
                 ring.frames.data[ReferenceFrame._fields.index("quality")][envs[:, None], slots])
        torch._assert_async(valid.all(), "训练查询跨入未发布或失效参考")
        tags = torch.stack((episode, ticks, versions), -1)
        misses = (self.tags[envs[:, None], slots] != tags).any(-1)
        r, k = misses.nonzero(as_tuple=True)
        if len(r):
            ids, local = envs[r], ticks[r, k]
            frame = ring.frames.read(ids, local)
            planned = g.gait_history.read(ids, local)
            side = planned.completed.remainder(2)[:, None]
            choose = torch.arange(2, device=side.device) == side
            goal = torch.where(choose[..., None], planned.goal[:, None], planned.stance)
            prev_slots = (local-1).clamp_min(0).remainder(ring.capacity)
            old = ring.frames.data[ReferenceFrame._fields.index("foot_position")][ids, prev_slots].float()
            values = snapshot_values(frame, planned.stance, planned.stance_since, goal)
            packed = encode(from_legacy(values, (local, old), self.kin, self.feet, self.hands, self.landing_seconds))
            self.data[ids, slots[r, k]] = packed
            self.tags[ids, slots[r, k]] = tags[r, k]
        self.computed += len(r)
        self.requested += ticks.numel()
        return versions

    def read(self, envs, ticks, episode, versions):
        ring = self.g.ring
        positions = ticks.remainder(ring.capacity)
        ids = envs[:, None]
        expected = torch.stack((episode[:, None].expand_as(ticks), ticks, versions), -1)
        current = ((ring.slot_tick[ids, positions] == ticks) & (ring.slot_version[ids, positions] == versions)
                   & (ticks <= ring.tail[ids]))
        torch._assert_async(current.all() & (self.tags[ids, positions] == expected).all(),
                            "现场参考已重规划或已复位，请使用采集快照")
        return self.data[ids, positions]

    @property
    def nbytes(self):
        return self.data.numel()*self.data.element_size()+self.tags.numel()*self.tags.element_size()


@dataclass(slots=True)
class Ticket:
    """记录采集时的来源、Episode 与整段参考版本，由读函数限定有效期。"""

    envs: torch.Tensor
    first: torch.Tensor
    episode: torch.Tensor
    clip: torch.Tensor
    online: torch.Tensor
    limit: torch.Tensor
    versions: torch.Tensor
    reader: object
    velocity_at_start_zero: torch.Tensor

    @property
    def start_frame(self):
        return torch.zeros_like(self.first)

    @property
    def reference_id(self):
        return torch.where(self.online, -1-((self.episode << 32) | self.envs), self.clip)

    def offsets(self, ticks):
        offset = ticks-self.first[:, None]
        torch._assert_async(((offset >= 0) & (offset <= FUTURE)).all(), "查询超出采集时的 67 节点")
        return offset

    def indices(self, f, frames, dt):
        stride = round(dt/DT)
        if stride < 1 or abs(dt-stride*DT) > 1e-8:
            raise ValueError("未来查询必须对齐原 50 Hz 控制时钟")
        return torch.minimum(f[:, None]+stride*torch.arange(1, frames+1, device=f.device), self.limit[:, None])

    def sample(self, ticks, fields):
        offset = self.offsets(ticks)
        result = decode(self.reader(self, ticks, offset), fields)
        if "foot_v" in result:
            zero = (offset == 0) & self.velocity_at_start_zero[:, None]
            result["foot_v"] = torch.where(zero[..., None, None], 0., result["foot_v"])
        return result


class HybridReference:
    """统一同批不同来源的查询，来源只随对应环境的 Episode 更新。"""

    def __init__(self, bank, cache, batch, device):
        self.bank, self.cache = bank, cache
        self.envs = torch.arange(batch, device=device)
        self.episode = torch.zeros_like(self.envs)
        self.clips = torch.zeros_like(self.envs)
        self.online = torch.zeros_like(self.envs, dtype=torch.bool)
        self.online_envs, self.offline_envs = self.envs[:0], self.envs

    @torch.no_grad()
    def reset(self, ids, clips, online):
        if len(ids) != len(clips) or len(ids) != len(online):
            raise ValueError("每个复位环境须有对应来源和参考片段")
        self.episode[ids] += 1
        self.clips[ids], self.online[ids] = clips, online
        self.online_envs, self.offline_envs = self.envs[self.online], self.envs[~self.online]

    def issue(self, f):
        on = self.online_envs
        versions = self.episode.new_zeros((len(f), FUTURE+1))
        if len(on):
            torch._assert_async((f[on] == self.cache.g.ring.head[on]).all(), "参考节点和 Episode 时钟不一致")
            versions[on] = self.cache.prepare(on)
        return self.ticket(self.envs, f, self.episode.clone(), self.clips.clone(), self.online.clone(),
                           versions, self._read)

    def ticket(self, ids, first, episode, clip, online, versions, reader):
        limit = torch.where(online, first+FUTURE, self.bank.final_tick(clip))
        return Ticket(ids, first, episode, clip, online, limit, versions, reader,
                      online | self.bank.online_semantics)

    def _read(self, ticket, ticks, offset):
        on, off = self.online_envs, self.offline_envs
        torch._assert_async((self.episode == ticket.episode).all(), "现场票据已经跨 Episode")
        if not len(on):
            return self.bank.read(ticket.clip, ticks)
        versions = ticket.versions[on[:, None], offset[on]]
        active = self.cache.read(ticket.envs[on], ticks[on], self.cache.g.ring.episode[on], versions)
        if not len(off):
            return active
        value = active.new_empty((*ticks.shape, WIDTH))
        value[on], value[off] = active, self.bank.read(ticket.clip[off], ticks[off])
        return value

    def misses(self, ticket, rows, offsets):
        ticks = ticket.first[rows]+offsets
        envs = ticket.envs[rows]
        ring, versions = self.cache.g.ring, ticket.versions[rows, offsets]
        slots = ticks.remainder(ring.capacity)
        expected = torch.stack((ring.episode[envs], ticks, versions), -1)
        current = ((ring.slot_tick[envs, slots] == ticks) & (ring.slot_version[envs, slots] == versions)
                   & (ticks <= ring.tail[envs]))
        torch._assert_async(current.all() & (self.cache.tags[envs, slots] == expected).all()
                            & (self.episode[envs] == ticket.episode[rows]).all(),
                            "采集快照遇到被覆盖的参考")
        return self.cache.data[envs, slots]


class SnapshotPool:
    """环形 Replay 的在线节点池，引用归零后归还每环境空槽。

    采集、发布和训练读取在同一设备流有序发生。训练侧拿到独立张量，
    因此下一次覆盖 Replay 时不会改写当前训练批次。
    """

    def __init__(self, provider, replay_steps, *, capacity=None):
        self.provider, self.steps = provider, replay_steps
        self.capacity = capacity or 2*(replay_steps+FUTURE+1)
        self.ptr = self.size = 0
        envs = provider.envs
        b, device = len(envs), envs.device
        live_capacity = provider.cache.g.ring.capacity
        self.map = envs.new_full((b, live_capacity), -1)
        self.tags = envs.new_full((b, self.capacity, 3), -1)
        self.owner = torch.zeros((b, self.capacity), dtype=torch.int32, device=device)
        self.free = torch.arange(self.capacity, device=device).expand(b, -1).clone()
        self.available = envs.new_full((b,), self.capacity)
        self.data = torch.empty((b, self.capacity, WIDTH), device=device, dtype=torch.float32)
        self.links = torch.full((replay_steps, b, FUTURE+1), -1, dtype=torch.int32, device=device)
        self.keys = envs.new_zeros((replay_steps, b, 4))
        self.offsets = torch.arange(FUTURE+1, device=device)
        self.copied, self.reclaimed = envs.new_zeros(()), envs.new_zeros(())
        self.low_water = self.available.clone()
        self.requested = envs.new_zeros(())

    @torch.no_grad()
    def add(self, ticket):
        envs = self.provider.envs
        ticks = ticket.first[:, None]+self.offsets
        keys = ticks.remainder(self.map.shape[1])
        tag = torch.stack((ticket.episode[:, None].expand_as(ticks), ticks, ticket.versions), -1)
        prior = self.map[envs[:, None], keys]
        present = ((prior >= 0) & (self.tags[envs[:, None], prior.clamp_min(0)] == tag).all(-1)
                   & (self.owner[envs[:, None], prior.clamp_min(0)] > 0))
        misses = ticket.online[:, None] & ~present
        rank = misses.cumsum(1)
        needed = rank[:, -1]
        torch._assert_async((needed <= self.available).all(), "快照空槽不足，扩大容量后重试")
        r, col = misses.nonzero(as_tuple=True)
        slots = self.free[r, (self.available[r]-rank[r, col]).clamp_min(0)]
        payload = self.provider.misses(ticket, r, col) if len(r) else None
        refs = torch.where(present & ticket.online[:, None], prior, -1)
        if len(r):
            self.tags[r, slots] = tag[r, col]
            self.data[r, slots] = payload
            refs[r, col] = slots
        # 先为本批增加引用，旧转移退役时才能识别真正可回收的节点。
        self.owner.scatter_add_(1, refs.clamp_min(0), (refs >= 0).to(self.owner.dtype))
        self.available -= needed
        if self.size == self.steps:
            previous = self.links[self.ptr].long()
            index = previous.clamp_min(0)
            self.owner.scatter_add_(1, index, -(previous >= 0).to(self.owner.dtype))
            released = (previous >= 0) & (self.owner[envs[:, None], index] == 0)
            scan = released.cumsum(1)
            a, d = released.nonzero(as_tuple=True)
            self.free[a, self.available[a]+scan[a, d]-1] = previous[a, d]
            self.available += scan[:, -1]
            self.reclaimed += len(a)
        self.map[envs[:, None], keys] = refs
        self.links[self.ptr] = refs
        self.keys[self.ptr] = torch.stack((ticket.first, ticket.episode, ticket.clip, ticket.online.long()), -1)
        self.ptr = (self.ptr+1) % self.steps
        self.size = min(self.size+1, self.steps)
        self.copied += len(r)
        self.requested += ticket.online.sum()*(FUTURE+1)
        self.low_water = torch.minimum(self.low_water, self.available)

    def load(self, replay_rows, envs):
        torch._assert_async((((replay_rows-self.ptr) % self.steps) >= self.steps-self.size).all(),
                            "回放索引没有有效的训练样本")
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
            torch._assert_async(valid.all(), "快照已回收或发生跨 Episode 访问")
            active = self.data[indices]
            versions[on] = tags[..., 2]

        def read(ticket, ticks, offsets):
            if active is None:
                return self.provider.bank.read(ticket.clip, ticks)
            live = active[torch.arange(len(on), device=envs.device)[:, None], offsets[on]]
            if not len(off):
                return live
            records = live.new_empty((*ticks.shape, WIDTH))
            records[on], records[off] = live, self.provider.bank.read(ticket.clip[off], ticks[off])
            return records

        return self.provider.ticket(envs, first, episode, clip, source.bool(), versions, read)

    @property
    def nbytes(self):
        arrays = (self.map, self.tags, self.owner, self.free, self.available, self.data, self.links, self.keys)
        return sum(x.numel()*x.element_size() for x in arrays)

    def counts(self):
        live = (self.owner > 0).sum()
        free = self.available.sum()
        torch._assert_async(live+free == self.owner.numel(), "快照活动引用和空槽计数不闭合")
        return dict(live_nodes=int(live), free_nodes=int(free), referenced_nodes=int(self.owner.sum()),
                    reclaimed_nodes=int(self.reclaimed), copied_nodes=int(self.copied),
                    requested_nodes=int(self.requested), per_env_peak_nodes=int((self.capacity-self.low_water).max()),
                    snapshot_bytes=self.nbytes)


class SharedSnapshotPool(SnapshotPool):
    """全批共享空槽。某一环境频繁复位或重规划时可借用其它环境空槽。"""

    def __init__(self, provider, replay_steps, *, width=WIDTH, capacity=None):
        self.provider, self.steps = provider, replay_steps
        self.ptr = self.size = self.growths = 0
        envs = provider.envs
        batch, device = len(envs), envs.device
        self.capacity = capacity if capacity is not None else batch*2*(replay_steps+FUTURE+1)
        self.available = self.low_water = self.capacity
        self.peak = 0
        self.map = envs.new_full((batch, provider.cache.g.ring.capacity), -1)
        # 标签带环境编号；不同环境即使 Episode、时钟、版本相同也不能共享节点。
        self.tags = envs.new_full((self.capacity, 4), -1)
        self.owner = torch.zeros(self.capacity, dtype=torch.int32, device=device)
        self.free = torch.arange(self.capacity, device=device)
        self.data = torch.empty((self.capacity, width), device=device, dtype=torch.float32)
        self.links = torch.full((replay_steps, batch, FUTURE+1), -1, dtype=torch.int32, device=device)
        self.keys = envs.new_zeros((replay_steps, batch, 4))
        self.offsets = torch.arange(FUTURE+1, device=device)
        self.copied = self.reclaimed = self.requested = 0

    def _grow(self, needed):
        if needed <= self.available:
            return
        # 全批用完才按需增容，保持槽编号；增长时旧数组和新数组会短时共存。
        n = max(self.capacity//8, needed-self.available)
        end = self.capacity+n
        device = self.data.device
        width = self.data.shape[1]
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            estimated = end*(width*4+4*8+4+8)+n*(width*4+4*8+4+8)
            if free < estimated+256*2**20:
                raise RuntimeError(f"Replay 快照共享池显存不足：需 {needed} 个新槽，当前仅 {self.available} 个空槽")

        def extend(old, empty):
            new = old.new_empty((end,*old.shape[1:]))
            new[:self.capacity].copy_(old)
            empty(new[self.capacity:])
            return new

        self.data = extend(self.data, lambda _: None)
        self.tags = extend(self.tags, lambda x: x.fill_(-1))
        self.owner = extend(self.owner, lambda x: x.zero_())
        self.free = extend(self.free, lambda x: x.copy_(torch.arange(self.capacity,end,device=device)))
        # 新分配的槽放到当前空栈顶部，已使用的旧槽保持原位。
        self.free[self.available:self.available+n] = self.free[self.capacity:end].clone()
        self.available += n
        self.capacity = end
        self.growths += 1

    @torch.no_grad()
    def add(self, ticket):
        envs = self.provider.envs
        ticks = ticket.first[:, None]+self.offsets
        keys = ticks.remainder(self.map.shape[1])
        tag = torch.stack((envs[:, None].expand_as(ticks), ticket.episode[:, None].expand_as(ticks),
                           ticks, ticket.versions), -1)
        prior = self.map[envs[:, None], keys]
        safe = prior.clamp_min(0)
        present = ((prior >= 0) & (self.tags[safe] == tag).all(-1) & (self.owner[safe] > 0))
        r, col = (ticket.online[:, None] & ~present).nonzero(as_tuple=True)
        refs = torch.where(present & ticket.online[:, None], prior, -1)
        needed = len(r)
        if needed:
            self._grow(needed)
            slots = self.free[self.available-needed:self.available]
            self.tags[slots] = tag[r,col]
            self.data[slots] = self.provider.misses(ticket,r,col)
            refs[r,col] = slots
            self.available -= needed
        # 先登记新引用再退役旧行，保留两个窗口重合的节点。
        self.owner.scatter_add_(0,refs.clamp_min(0).flatten(),(refs>=0).to(self.owner.dtype).flatten())
        if self.size == self.steps:
            previous = self.links[self.ptr].long()
            valid = previous >= 0
            index = previous.clamp_min(0)
            self.owner.scatter_add_(0,index.flatten(),-valid.to(self.owner.dtype).flatten())
            released = previous[valid & (self.owner[index]==0)]
            self.free[self.available:self.available+len(released)] = released
            self.available += len(released)
            self.reclaimed += len(released)
        self.map[envs[:, None], keys] = refs
        self.links[self.ptr] = refs
        self.keys[self.ptr] = torch.stack((ticket.first,ticket.episode,ticket.clip,ticket.online.long()),-1)
        self.ptr = (self.ptr+1)%self.steps
        self.size = min(self.size+1,self.steps)
        self.copied += needed
        self.requested += ticket.online.sum()*(FUTURE+1)
        self.low_water = min(self.available,self.low_water)
        self.peak = max(self.capacity-self.available,self.peak)

    def load(self,replay_rows,envs):
        torch._assert_async((((replay_rows-self.ptr)%self.steps)>=self.steps-self.size).all(),
                            "回放索引没有有效的训练样本")
        first,episode,clip,source = self.keys[replay_rows,envs].unbind(-1)
        slot = self.links[replay_rows,envs].long()
        on = source.nonzero(as_tuple=True)[0]
        off = (~source.bool()).nonzero(as_tuple=True)[0]
        versions = torch.zeros_like(slot)
        active = None
        if len(on):
            index = slot[on].clamp_min(0)
            tags = self.tags[index]
            valid = ((slot[on]>=0) & (self.owner[index]>0) & (tags[...,0]==envs[on,None])
                     & (tags[...,1]==episode[on,None]) & (tags[...,2]==first[on,None]+self.offsets))
            torch._assert_async(valid.all(),"共享快照已经回收或发生跨环境、跨 Episode 访问")
            active = self.data[index]
            versions[on] = tags[...,3]

        def read(ticket,ticks,offsets):
            if active is None:
                return self.provider.bank.read(ticket.clip,ticks)
            live = active[torch.arange(len(on),device=envs.device)[:,None],offsets[on]]
            if not len(off):
                return live
            records = live.new_empty((*ticks.shape,self.data.shape[-1]))
            records[on],records[off] = live,self.provider.bank.read(ticket.clip[off],ticks[off])
            return records

        return self.provider.ticket(envs,first,episode,clip,source.bool(),versions,read)

    def counts(self):
        live = int((self.owner>0).sum())
        if live+self.available!=self.capacity:
            raise RuntimeError("共享快照活动引用和空槽计数不闭合")
        return dict(live_nodes=live,free_nodes=self.available,referenced_nodes=int(self.owner.sum()),
                    reclaimed_nodes=self.reclaimed,copied_nodes=self.copied,requested_nodes=int(self.requested),
                    peak_nodes=self.peak,snapshot_bytes=self.nbytes,growths=self.growths)

    @property
    def nbytes(self):
        arrays = (self.map,self.tags,self.owner,self.free,self.data,self.links,self.keys)
        return sum(x.numel()*x.element_size() for x in arrays)
