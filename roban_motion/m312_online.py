"""复用原步态和参考契约，按需求解失效的环境及后缀。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields
from time import perf_counter
from weakref import WeakMethod

import torch

from .m311_kinematics import WorldPose, choose
from .m311_online import BatchedOnlineGenerator, _Slots
from .m311_solver import BatchTarget, Failure
from .m312_ik import HybridIK, IKSettings


class FixedIKGraph:
    """固定形状的腿 IK 和真实 FK 验收捕获，输出跨调用保持独立。"""

    def __init__(self, backend, *, cache_size=4):
        self.fk = backend.fk
        self.run = WeakMethod(backend._fixed_stage)
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.capture_s = 0.
        self.captures = 0
        self.replays = 0

    def __call__(self, guess, target, previous, older, age, mask, sole, contacts):
        if sole is None:
            # Reset 有空的先前接触掩码，继续使用相同的设备接口。
            sole, contacts = target.sole, torch.zeros_like(target.contacts)
        kind = type(target)
        inputs = (guess, *(getattr(target, f.name) for f in fields(kind)),
                  previous, older, age, mask, sole, contacts)
        n = len(guess)
        # 并集只使用有限种形状，少量稀疏环境落入最近的二次幂桶。
        size = 1 << (n-1).bit_length()
        key = kind, size
        if key not in self.cache:
            start = perf_counter()
            if len(self.cache) == self.cache_size:
                self.cache.popitem(last=False)
            storage = tuple(x.new_empty((size,)+x.shape[1:]) for x in inputs)
            stream = torch.cuda.Stream(device=self.fk.device)
            stream.wait_stream(torch.cuda.current_stream(self.fk.device))
            with torch.cuda.stream(stream):
                self._copy(storage, inputs, n)
                self._run(storage, kind)
                self._run(storage, kind)
            torch.cuda.current_stream(self.fk.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self._run(storage, kind)
            self.cache[key] = graph, storage, result
            self.capture_s += perf_counter()-start
            self.captures += 1
        self.cache.move_to_end(key)
        graph, storage, result = self.cache[key]
        self._copy(storage, inputs, n)
        graph.replay()
        self.replays += 1
        q, it, (pose, *state), *rest = result
        return q[:n].clone(), it[:n].clone(), (
            WorldPose(*(getattr(pose, f.name)[:n].clone() for f in fields(WorldPose))),
            *(v[:n].clone() for v in state)), *(v[:n].clone() for v in rest)

    @staticmethod
    def _copy(storage, inputs, n):
        for out, value in zip(storage, inputs, strict=True):
            out[:n].copy_(value)
            if n < len(out):
                out[n:].copy_(value[:1].expand_as(out[n:]))

    def _run(self, inputs, kind):
        return self.run()(inputs[0], kind(*inputs[1:-6]), *inputs[-6:])


def install_backend(solver, mode, *, capture=True):
    if mode.startswith("warp"):
        from .m312_warp import WarpGeometry, WarpLegIK
        solver.leg_solve = WarpLegIK(solver.chains)
        if mode == "warp_fused":
            solver.geometry = WarpGeometry(solver.original.geometry)
    if capture and mode in ("graph", "warp_graph", "warp_fused"):
        solver.fast_stage = FixedIKGraph(solver)
        return solver.fast_stage
    return None


class FastOnlineGenerator(BatchedOnlineGenerator):
    """固定输出频率和保护规则，压缩异步环境并按服务跨度补帧。"""

    def __init__(self, cpu_solver, prior, batch, *, device="cpu", future=86, protect=26, refill=10,
                 lookahead=10, settings=IKSettings(), local_limits=(), backend="torch", sparse=True, lazy=True,
                 cache_goals=True):
        self.settings, self.local_limits = settings, local_limits
        self.anticipate_replans = False
        self.backend_mode, self.cpu_solver = backend, cpu_solver
        self.lazy = lazy
        self.accounting = torch.zeros(6, dtype=torch.long, device=device)
        self.neutral_state = None
        super().__init__(cpu_solver, prior, batch, device=device, future=future,
                         protect=protect, refill=refill, lookahead=lookahead, compact=sparse)
        self.graph = None
        if backend in ("graph", "warp_graph", "warp_fused"):
            self.graph = FixedIKGraph(self.solver)
            self.solver.fast_stage = self.graph
        # 复位默认构型用独立的单行静态状态，写槽时按目标环境广播。
        old = self.solver.fast_stage
        self.solver.fast_stage = self.solver._fixed_stage
        self.neutral_state = super()._initial(self.neutral)
        self.solver.fast_stage = old
        self.solver.level_counts = self.accounting.new_zeros(5)
        self.cache_goals = cache_goals
        if cache_goals:
            self._init_forecast_cache(2*lookahead+refill+1)

    def _init_forecast_cache(self, span):
        state, foot = self.neutral_state[:2]
        batch = len(self.envs)
        self.plan_gait = _Slots(type(state)(*(x.expand((batch,)+x.shape[1:]) for x in state)), span)
        self.plan_feet = _Slots(type(foot)(*(x.expand((batch,)+x.shape[1:]) for x in foot)), span)
        self.plan_start = self.envs.new_zeros(batch)
        self.plan_end = self.envs.new_zeros(batch)
        self.plan_revision = self.envs.new_full((batch,), -1)

    @property
    def storage_bytes(self):
        base = super().storage_bytes
        if not self.cache_goals:
            return base
        arrays = (*self.plan_gait.data, *self.plan_feet.data, self.plan_start, self.plan_end, self.plan_revision)
        return base+sum(x.numel()*x.element_size() for x in arrays)

    def _initial(self, q):
        if not isinstance(self.solver, HybridIK):
            self.solver = HybridIK(self.fk, self.cpu_solver, settings=self.settings,
                                   local_limits=self.local_limits, original=self.solver)
            install_backend(self.solver, self.backend_mode, capture=False)
        return super()._initial(q)

    @torch.no_grad()
    def reset(self, env_ids, initial_states=None, gait_commands=None):
        if len(env_ids) == 0:
            return
        discarded = (self.ring.tail[env_ids]-self.ring.head[env_ids]).sum()
        if initial_states is not None:
            super().reset(env_ids, initial_states, gait_commands)
        else:
            command = self.request[env_ids].new_zeros((len(env_ids), 3)) if gait_commands is None else gait_commands
            if command.shape != (len(env_ids), 3):
                raise ValueError("复位命令须与环境索引一一对应")
            self.check_commands(command)
            state, foot, standing, toes, frame, history, result = self.neutral_state
            self.request[env_ids] = self.planned[env_ids] = command
            self.standing[env_ids], self.toes[env_ids] = standing, toes
            self._reset(env_ids, state, foot, frame, history, result)
        self.accounting[0] += discarded
        self.accounting[1] += len(env_ids)

    def _append(self, remaining, renew):
        with torch.profiler.record_function("m312.append"):
            super()._append(remaining, renew)

    def _predict(self, scope, tail, count):
        total = count+2*self.root.look
        self.accounting[2] += len(scope)*(total-count)
        self.accounting[3] += len(scope)*count
        if not self.cache_goals:
            self.accounting[4] += len(scope)*total
            return super()._predict(scope, tail, count)
        revision = self.ring.revision[scope]
        same = (revision == self.plan_revision[scope]) & (tail >= self.plan_start[scope])
        cached = (self.plan_end[scope]-tail).clamp(0, total)
        shared = int(torch.where(same, cached, 0).amin())
        states, nodes = [], []
        if shared:
            ticks = tail[:, None]+torch.arange(1, shared+1, device=tail.device)
            state = self.plan_gait.read(scope, ticks)
            foot = self.plan_feet.read(scope, ticks)
            states = [type(state)(*items) for items in zip(*(x.unbind(1) for x in state), strict=True)]
            nodes = [type(foot)(*items) for items in zip(*(x.unbind(1) for x in foot), strict=True)]
        s = states[-1] if shared else self.gait_history.read(scope, tail)
        planned, toes = self.planned[scope], self.toes[scope]
        for _ in range(shared, total):
            s, foot = self.gait.advance(s, planned, toes)
            states.append(s)
            nodes.append(foot)
        if shared < total:
            n = total-shared
            ticks = tail[:, None]+torch.arange(shared+1, total+1, device=tail.device)
            ids = scope[:, None].expand(-1, n)
            self.plan_gait.write(ids, ticks, type(s)(*(torch.stack(x, 1) for x in zip(*states[shared:], strict=True))))
            self.plan_feet.write(ids, ticks, type(foot)(*(torch.stack(x, 1) for x in zip(*nodes[shared:], strict=True))))
        self.plan_start[scope], self.plan_end[scope], self.plan_revision[scope] = tail, tail+total, revision
        self.accounting[4] += len(scope)*(total-shared)
        self.accounting[5] += len(scope)*shared
        return states, nodes

    @torch.no_grad()
    def ensure_future(self, minimum=66):
        if not self.lazy:
            return super().ensure_future(minimum)
        if not 0 <= minimum <= self.future:
            raise ValueError("请求前视超出环形参考容量")
        head, old_tail = self.ring.head, self.ring.tail
        window = old_tail-head
        changed = (self.request != self.planned).any(-1) & (self.failure == Failure.OK)
        renew = torch.zeros_like(changed)
        if bool(changed.any()):
            guard = torch.minimum(old_tail, head+self.protect)
            state = self.gait_history.read(self.envs, guard)
            event = torch.where(state.kind > 0, state.end, guard+1)
            cut = torch.minimum(old_tail, torch.maximum(guard, event-3))
            if self.anticipate_replans:
                # 前后进切换会改变髋踝可达上界。保留承诺前缀和 guard 中冻结的摆腿目标，
                # 从可改写的首帧启动高度前瞻，避免等到摆腿末端才发现冻结高度不再可行。
                reverse_change = (self.request[:, 0] < 0) != (self.planned[:, 0] < 0)
                cut = torch.where(changed & reverse_change, guard, cut)
            overwritten = old_tail-cut
            renew = changed & (cut >= 2) & (overwritten > 0)
            self.ring.revision += changed
            self.metrics[:, 4] += torch.where(changed, overwritten, 0)
            self.metrics[:, 5] += changed
            self.ring.tail = torch.where(changed, cut, old_tail)
            self.planned = choose(changed, self.request, self.planned)
        # 复位只立即补足完整查询窗口，稳态每次补一个物理块。
        service = min(self.future, minimum+self.refill-1)
        normal = (window < minimum) & (window > 0) & ~changed
        wanted = torch.where(normal, service, minimum)
        # 即使保留的旧后缀已超过最低跨度，也要为新指令发布至少一个节点。
        wanted = torch.where(changed, torch.maximum(wanted, self.ring.tail-head+1).clamp_max(self.future), wanted)
        for _ in range((self.future+self.refill-1)//self.refill):
            missing = (head+wanted-self.ring.tail).clamp_min(0)
            missing = torch.where(self.failure == Failure.OK, missing, 0)
            if not bool((missing > 0).any()):
                break
            self._append(missing, renew)
            renew = torch.zeros_like(renew)
        return (self.ring.tail-head >= minimum) & (self.failure == Failure.OK)
