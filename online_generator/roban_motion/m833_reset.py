"""M8.3.3 双柱起点的异步复位。模板和求解图仅在当前生成器实例内复用。"""

from copy import copy
from types import SimpleNamespace

import torch

from .m311_kinematics import euler
from .m311_online import _History, ReferenceFrame
from .m311_planning import FootNode
from .m313_reference import FUTURE
from .m313_temporal import BlockGraph
from .m71_foot import Anchors, planning_gait
from .m71_online import TerrainMotionGenerator, _SupportHistory


class CylinderReset:
    @classmethod
    def from_initial_batch(cls, pmg):
        """仅从启动时已验收、未提交足步的标准双柱站姿取样。"""
        g = pmg.generator
        ring = g.ring
        length = min(g.future, FUTURE + g.refill - 1)
        valid = (g.initialized & (g.motion_failure == 0) & (g.external_after < 0)
                 & (ring.head == 0) & (ring.tail == length) & (g.preview_tail == g.future)
                 & (pmg.pool.active.sum(1) == 2) & (g.request == 0).all(1))
        rows = valid.nonzero().flatten()
        if not len(rows) or g.fk.device.type != "cuda" or g.refill != 10:
            return None
        return cls(pmg, int(rows[0]), length + 1)

    def __init__(self, pmg, row, frames):
        g = self.g = pmg.generator
        self.pool = pmg.pool
        self.geometry = g.terrain_geometry
        self.root, self.graph = g.root, self._solve
        if g.fk.device.type == "cuda":
            from .m771_perf_ops import _patch_root_plan_fast

            self.graph = BlockGraph(self._solve, g.fk.device, limit=3)
            # 小批量沿用已验证的 FP64 高度 QP。只在复位专用副本上修改调度。
            self.root = copy(g.root)
            _patch_root_plan_fast(self.root)
            self.root.ideal = BlockGraph(g.root.ideal, g.fk.device, limit=6)
        self.ticks = torch.arange(frames, device=g.envs.device)
        self.pose = g.standing[row].clone(), g.toes[row].clone()
        self.preview, _, self.legacy = planning_gait(g, g.envs[row:row+1])
        slots = (g.ring.frames, g.feet_history, g.anchors, g.support_history, g.trajectory)
        self.values = [(x, x[row, :frames].clone()) for s in slots for x in s.data]

    def available(self, pmg):
        g = self.g
        return (g is pmg.generator and pmg.pool is self.pool and g.terrain_geometry is self.geometry
                and g.debug is None and not getattr(g, "diagnose_height", False)
                and getattr(g, "observe_root_cap", None) is None)

    def restore(self, ids, sequences):
        """复用相同的零命令预览。新回合的序号、版本、地形和队列独立维护。"""
        g = self.g
        ring = g.ring
        ring.head[ids] = 0
        ring.episode[ids] += 1
        ring.revision[ids] += 1
        version = ring.revision[ids]
        g.terrain_ids[ids] = ids
        g.standing[ids], g.toes[ids] = self.pose
        g.request[ids] = g.planned[ids] = 0.
        g.external_after[ids] = -1
        g.schedule.data[-1][ids] = -1
        g.preview_tail[ids] = g.future
        g.preview_versions[ids] = -1
        g.preview_versions[ids, :g.future+1] = version[:, None]
        for dst, src in zip(g.gait_history.data, self.preview, strict=True):
            dst[ids, :g.future+1] = src[:, :g.future+1]
        g.initialized[ids] = True
        g.motion_failure[ids] = g.failure_detail[ids] = 0
        g.failure_tick[ids] = g.failure_version[ids] = -1
        g.motion_version[ids] = version
        g.stitch_tick[ids], g.stitch[ids] = -100, 0.

        # 有足步时只复用第零帧。尚未进入视界的命令保留在原队列中。
        due = [i for i, seq in enumerate(sequences) if seq and seq[0].touchdown <= g.future]
        self.due = ids[due].sort().values
        ring.slot_tick[ids] = ring.slot_version[ids] = -1
        for rows, length in self._groups(ids, due):
            for dst, src in self.values:
                dst[rows, :length] = src[:length]
            ring.slot_tick[rows, :length] = self.ticks[:length]
            ring.slot_version[rows, :length] = ring.revision[rows, None]
            ring.tail[rows] = length - 1
        if not due:
            # 有提交时令牌申请会做这一步。全站立时仍需推进其他环境未补齐的预览。
            g.ensure_footsteps()

    def matches(self, ids, head, tail):
        return (len(ids) <= 4 and len(ids) == len(self.due)
                and bool(((head == 0) & (tail == 0) & (ids == self.due)).all()))

    def window(self, ids):
        # 内部零命令相同，外部提交、版本、摆动净空与地形检查必须逐次重算。
        g = self.g

        def expand(node):
            return type(node)(*(x.expand(len(ids), *x.shape[1:]) for x in node))

        state = expand(self.preview)
        versions = g.ring.revision[ids, None].expand_as(state.tick)
        window = g._preview_window(ids, state.tick, state, versions, torch.ones_like(state.tick, dtype=torch.bool))
        return window, expand(self.legacy), state.command

    def _groups(self, ids, due):
        if not due:
            yield ids, len(self.ticks)
        elif len(due) == len(ids):
            yield ids, 1
        else:
            mask = torch.zeros_like(ids, dtype=torch.bool)
            mask[due] = True
            yield ids[mask], 1
            yield ids[~mask], len(self.ticks)

    def _solve(self, ticks, terrain, previous, older, old_target, older_target, sole, contacts,
               foot, command, position, rotation, joints, reachable, cap):
        """顺序保持每帧暖启，整块并行执行原固定级验收及扫掠碰撞检查。"""
        g = self.g
        shape = ticks.shape
        solutions, targets, postures, iterations = [], [], [], []
        first, second = previous, older
        for j in range(shape[1]):
            f = FootNode(*(x[:, j] for x in foot))
            p, r = position[:, j], rotation[:, j]
            angle = euler(r)
            angle[:, 0] += 2*torch.pi*((old_target[:, g.yaw_column]-angle[:, 0])/(2*torch.pi)).round()
            posture = g.fk.pack(p, angle, joints[:, j])
            target = g._motion_target(f, p, r, posture, previous, older, old_target, older_target,
                                      ticks[:, j], reachable[:, j], terrain, root_cap=cap[:, j])
            low, high = g.solver.original._bounds(previous, ticks[:, j], target)
            q, it = g.solver.fixed(target, previous, older, low, high)
            solutions.append(q)
            iterations.append(it)
            postures.append(posture)
            targets.append(target)
            older, previous = previous, q
            older_target, old_target = old_target, posture

        # 每一项都使用试算链中的真实前驱。整块通过才能发布，失败帧的后继不会泄漏。
        target = type(target)(*(torch.stack([getattr(t, k) for t in targets], 1).flatten(0, 1)
                                for k in target.__dataclass_fields__))
        seq = torch.stack([second, first, *solutions], 1)
        prev, old = seq[:, 1:-1].flatten(0, 1), seq[:, :-2].flatten(0, 1)
        prev_contact = torch.cat((contacts[:, None], foot.contacts[:, :-1]), 1)
        q, _, (pose, ok, *_), *_ = g.solver._fixed_stage(
            prev, target, prev, old, ticks.flatten(), reachable.flatten(),
            sole, prev_contact.flatten(0, 1),
            trial=(seq[:, 2:].flatten(0, 1), torch.stack(iterations, 1).flatten()))
        ok &= TerrainMotionGenerator._swept(g, prev, q, target.terrain_id)
        frame = g._frame(SimpleNamespace(q=q, pose=pose, success=ok),
                         FootNode(*(x.flatten(0, 1) for x in foot)), command.flatten(0, 1), prev)
        return (ReferenceFrame(*(x.unflatten(0, shape) for x in frame)),
                _History(q.unflatten(0, shape), position, rotation, torch.stack(postures, 1)))

    def publish(self, ids, ticks, missing, offsets, course, post, plan, cap, history, previous):
        """小批量按十帧捕获。末块填充只用于固定图形状，不写入参考环。"""
        g = self.g
        n, count = ticks.shape
        if not bool((missing >= count).all()):
            return False
        rows = torch.arange(n, device=ids.device)[:, None]

        def pad(x):
            x = x[:, :count]
            if count == g.refill:
                return x
            return torch.cat((x, x[:, -1:].expand(-1, g.refill-count, *x.shape[2:])), 1)

        foot = FootNode(*(pad(x) for x in post))
        frame, trajectory = self.graph(
            pad(ticks), g.terrain_ids[ids], history.solution[:, -1], history.solution[:, -2],
            history.posture[:, -1], history.posture[:, -2], previous.foot_position, previous.contacts,
            foot, pad(course.command[rows, offsets]), *map(pad, plan[:4]), pad(cap))
        if not bool((frame.quality[:, :count] & (course.issue[rows, offsets] == 0)).all()):
            return False
        anchor = Anchors(*(x[rows, offsets] for x in course.anchors))
        support = _SupportHistory(course.stance_since[rows, offsets], course.landing_goal[rows, offsets])
        for sink, value in ((g.ring, frame), (g.feet_history, foot), (g.anchors, anchor),
                            (g.support_history, support), (g.trajectory, trajectory)):
            sink.write(ids[:, None], ticks, type(value)(*(x[:, :count] for x in value)))
        g.ring.tail[ids] += count
        if g.solver.level_counts is not None:
            g.solver.level_counts[:2] += n * count
            g.solver.level_counts[4] += n * count
        return True
