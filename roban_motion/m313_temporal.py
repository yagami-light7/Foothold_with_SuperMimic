"""保持因果暖启的参考块求解、CUDA Graph 和一次发布。"""

from __future__ import annotations

from collections import OrderedDict
from os import getenv
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple
from weakref import WeakMethod

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from .m311_kinematics import choose, euler
from .m311_online import _History, ReferenceFrame
from .m311_planning import stack_nodes
from .m311_solver import BatchTarget, DT, Failure
from .m312_online import FastOnlineGenerator
from .m313_reference import FUTURE


class BlockGraph:
    """捕获固定形状的同流调用，输入复制到常驻工作区。"""

    def __init__(self, fn, device, *, limit=4):
        self.fn, self.device = WeakMethod(fn), device
        self.limit = limit
        self.cache = OrderedDict()
        self.capture_count = 0
        self.capture_s = 0.

    @staticmethod
    def _copy(storage, values):
        n = len(values[0])
        for dst, src in zip(storage, values, strict=True):
            dst[:n].copy_(src)
            if len(dst) != n:
                dst[n:].copy_(src[:1].expand_as(dst[n:]))

    def __call__(self, *args):
        leaves, spec = tree_flatten(args)
        n = len(leaves[0])
        bucket = 1 << (n-1).bit_length()
        key = bucket, tuple(x.shape[1:] for x in leaves)
        if key not in self.cache:
            start = perf_counter()
            if len(self.cache) == self.limit:
                self.cache.popitem(last=False)
            storage = [x.new_empty((bucket, *x.shape[1:])) for x in leaves]
            fn = self.fn()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._copy(storage, leaves)
                new = tree_unflatten(storage, spec)
                for _ in range(2):
                    fn(*new)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = fn(*new)
            self.cache[key] = (storage, graph, *tree_flatten(result))
            self.capture_count += 1
            self.capture_s += perf_counter()-start
        self.cache.move_to_end(key)
        storage, graph, output, schema = self.cache[key]
        self._copy(storage, leaves)
        graph.replay()
        # 调用方立即写入环形表，同流上的下一次重放在写入之后。
        return tree_unflatten([x[:n] for x in output], schema)


class ReferenceFailure(NamedTuple):
    """拒绝发布的节点身份和实际生效步态。"""

    environment: int
    episode: int
    tick: int
    phase: float
    command: tuple[float, float, float]
    code: Failure


class TemporalGenerator(FastOnlineGenerator):
    """在临时空间执行一个因果块，完整通过后再发布。"""

    def __init__(self, *args, capture=True, robust=True, revision=None, **kwargs):
        revision = (revision or (getenv("ROBAN_REFERENCE_REVISION", "A") if robust else "A")).upper()
        if revision not in ("A", "B", "C", "D", "E", "F") or (not robust and revision != "A"):
            raise ValueError("参考版本须为 A/B/C/D/E/F；旧版模式不启用 M3.14.1 修复")
        super().__init__(*args, **kwargs)
        self.robust = robust
        self.revision = revision
        self.solver.original.set_version("legacy" if not robust else "A" if revision == "A" else "B")
        self.solver.branch_consistent = revision in ("C", "D", "E", "F")
        self.solver.smooth_local = revision == "F"
        if revision in ("D", "E", "F"):
            self.anticipate_replans = True
            self.root.set_height_lookahead(28, self.refill)
            if self.cache_goals:
                # 仅扩大内部足步预测缓存，发布环及 67 节点快照保持原尺寸。
                self._init_forecast_cache(self.refill+self.root.look+self.root.height_look+1)
        self.yaw_column = self.fk.solver_names.index("root_yaw")
        self.block_graph = BlockGraph(self._solve_block, self.fk.device) if capture and self.fk.device.type == "cuda" else None
        self.duplicates = self.envs.new_zeros(())

    def failures(self, env_ids=None):
        """按需读回失败诊断，不改变正常取窗及单环境复位的行为。"""
        ids = self.envs if env_ids is None else env_ids
        bad = ids[self.failure[ids] != Failure.OK]
        data = zip(bad.tolist(), self.ring.episode[bad].tolist(), self.failure_tick[bad].tolist(),
                   self.failure_phase[bad].tolist(), self.failure_commands[bad].tolist(), self.failure[bad].tolist(),
                   strict=True)
        return tuple(ReferenceFailure(env, episode, tick, phase, tuple(command), Failure(code))
                     for env, episode, tick, phase, command, code in data)

    def _solve_block(self, ticks, remaining, previous, older, older_target, old_target, previous_sole,
                     previous_contact, foot_block, commands, root_p, root_q, posture_joints, reachable):
        frames, solutions, postures, steps = [], [], [], []
        active = remaining > 0
        for i in range(ticks.shape[1]):
            foot = type(foot_block)(*(x[:, i] for x in foot_block))
            p, quat = root_p[:, i], root_q[:, i]
            ang = euler(quat)
            ang[:, 0] += 2*torch.pi*((old_target[:, self.yaw_column]-ang[:, 0])/(2*torch.pi)).round()
            posture = self.fk.pack(p, ang, posture_joints[:, i])
            target = BatchTarget(foot.sole, foot.sole_q, p, quat, posture, (posture-old_target)/DT,
                                 (posture-2*old_target+older_target)/DT**2, foot.contacts, reachable[:, i])
            requested = active & (remaining > i)
            q, iterations, validation, *_ = self.solver._fixed_stage(
                previous, target, previous, older, ticks[:, i], requested, previous_sole, previous_contact)
            pose, success, *_ = validation
            frame = self._frame(SimpleNamespace(q=q, pose=pose, success=success), foot, commands[:, i], previous)
            active &= ~requested | success
            previous, older = choose(success, q, previous), choose(success, previous, older)
            old_target, older_target = choose(success, posture, old_target), choose(success, old_target, older_target)
            previous_sole = choose(success, frame.foot_position, previous_sole)
            previous_contact = choose(success, frame.contacts, previous_contact)
            frames.append(frame)
            solutions.append(q)
            postures.append(posture)
            steps.append(iterations)
        result = ReferenceFrame(*(torch.stack(items, dim=1) for items in zip(*frames, strict=True)))
        history = _History(torch.stack(solutions, 1), root_p, root_q, torch.stack(postures, 1))
        return result, history, torch.stack(steps, 1)

    def _trial(self, tick, remaining, history, previous, foot, command, plan):
        count = tick.shape[1]
        solve = self.block_graph or self._solve_block
        p, q, posture, reach = (x[:, :count] for x in plan[:4])
        if self.robust and self.block_graph is not None:
            # 合并异步复位产生的时间块形状。占位尾部不参与验收或发布。
            span = next(n for n in (2, 5, self.refill) if count <= n)
            def pad(x):
                if span == count:
                    return x
                return torch.cat((x, x[:, -1:].expand(-1, span-count, *x.shape[2:])), 1)
            tick, command, p, q, posture, reach = map(pad, (tick, command, p, q, posture, reach))
            foot = type(foot)(*(pad(x) for x in foot))
            remaining = remaining.clamp_max(count)
        frames, accepted, iterations = solve(
            tick, remaining, history.solution[:, -1], history.solution[:, -2], history.posture[:, -2],
            history.posture[:, -1], previous.foot_position, previous.contacts, foot, command, p, q, posture, reach)
        return (type(frames)(*(x[:, :count] for x in frames)), type(accepted)(*(x[:, :count] for x in accepted)),
                iterations[:, :count])

    def _append(self, remaining, renew):
        count = min(self.refill, int(remaining.max()))
        if count <= 0:
            return
        mask = (remaining > 0) & (self.failure == Failure.OK)
        scope = self.envs[mask]
        if not len(scope):
            return
        scoped = remaining[scope]
        tail = self.ring.tail[scope]
        old_ticks = (tail[:, None]+self.history_offsets).clamp_min(0)
        history = self.trajectory.read(scope, old_ticks)
        past_feet = self.feet_history.read(scope, old_ticks)
        with torch.profiler.record_function("m313.plan"):
            states, nodes = self._predict(scope, tail, count+self.root.height_look-self.root.look)
            course = stack_nodes(nodes)
            plan = self.root.plan(past_feet, course, history.guide, history.guide_quaternion,
                                  self.standing[scope], count, self.stitch_tick[scope], self.stitch[scope],
                                  renew[scope], tail, mask[scope])
        ft = type(course)(*(x[:, :count] for x in course))
        gait = type(states[0])(*(torch.stack(items, 1) for items in zip(*states[:count], strict=True)))
        step = torch.arange(count, device=tail.device)
        tick = tail[:, None]+step+1
        previous = self.ring.frames.read(scope, tail)
        with torch.profiler.record_function("m313.temporal"):
            frames, accepted, iterations = self._trial(tick, scoped, history, previous, ft, gait.command, plan)
        requested = scoped[:, None] > step
        mixed = (requested & ~frames.quality).any(-1)
        if bool(mixed.any()):
            if not self.robust:
                self.duplicates += requested.sum()
                return super()._append(remaining, renew)
            if self.revision not in ("E", "F"):
                self._repair_rows(mixed, scope, tail, scoped, mask, history, states, nodes, plan)
                requested &= ~mixed[:, None]
            else:
                # 首个拒绝后的质量一律为假，因此这里只能发布已验收的连续前缀。
                requested &= frames.quality
        with torch.profiler.record_function("m313.publish"):
            row, col = requested.nonzero(as_tuple=True)
            ids, times = scope[row], tick[row, col]
            for sink, values in ((self.ring, frames), (self.gait_history, gait),
                                 (self.feet_history, ft), (self.trajectory, accepted)):
                sink.write(ids, times, type(values)(*(x[row, col] for x in values)))
            valid = requested.sum(-1)
            self.ring.tail[scope] += valid
            self.stitch_tick[scope], self.stitch[scope] = plan.stitch_tick, plan.stitch
            self.metrics[scope, :3] += torch.stack((valid, valid, (iterations*requested).sum(-1)), 1)
            counts = self.solver.level_counts
            counts[0] += valid.sum()
            counts[1] += valid.sum()
            counts[4] += valid.sum()
        if self.revision in ("E", "F") and bool(mixed.any()):
            self._repair_rows(mixed, scope, tail, scoped, mask, history, states, nodes, plan, prefix=valid)

    def _repair_rows(self, mixed, scope, tail, scoped, mask, history, states, nodes, plan, *, prefix=None):
        ids = mixed.nonzero(as_tuple=True)[0]
        take = lambda record: type(record)(*(value[ids] for value in record))
        accepted = None if prefix is None else prefix[ids]
        self.duplicates += (scoped[ids].clamp_max(plan.position.shape[1])-(accepted if accepted is not None else 0)).sum()
        with torch.profiler.record_function("m314.mixed"):
            self._append_plan(scope[ids], tail[ids], scoped[ids], mask[scope[ids]], take(history),
                              [take(x) for x in states], [take(x) for x in nodes], take(plan), prefix=accepted)

    @torch.no_grad()
    def step_training(self, active, *, refill=True):
        """只跟进已可用节点；特征查询统一由缓存完成一次。"""
        ring = self.ring
        ticks = ring.head+active
        slots = ticks.remainder(ring.capacity)
        valid = ((ticks <= ring.tail) & (ring.slot_tick[self.envs, slots] == ticks)
                 & ring.frames.data[ReferenceFrame._fields.index("quality")][self.envs, slots])
        torch._assert_async((~active | valid).all(), "训练消费了无效参考")
        ring.head = torch.where(active & valid, ticks, ring.head)
        if refill:
            served = self.ensure_future(FUTURE)
            torch._assert_async((~active | served).all(), "训练未来窗口不足")
        return valid
