"""用原生成器执行锁定的改令序列并核对发布、保护和生效。"""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch

from roban_motion.m312_bench import configuration
from roban_motion.m313_training import pack_initial

from ..motion import CONTROL_DT as DT
from ..rotations import mat_to_quat
from .m60_evaluation import Case
from .m60_task import FUTURE, ReferenceGenerationError, load_source
from .m60_training import DEVICE, update_info
from .m61_generator import _geometry, _sample
from .m61_sampling import GRID, uniform
from .m61_task import CountedGenerator, solver_stats
from .m622_task import CHANGES, changed_parameters, config_for, intervals


@dataclass(frozen=True)
class ScriptedCase(Case):
    switches: tuple = ()


def scripted_case(name, seconds, sequence_seed, reset_seed, perturb, *, initial=None, first_kind=None):
    cfg = config_for()
    rng = torch.Generator().manual_seed(sequence_seed)
    command = uniform(torch.rand((1, 2), generator=rng, dtype=torch.float64))
    if initial is not None:
        command = command.new_tensor([initial])
    start = tuple(command[0].tolist())
    tick = 0
    changes = []
    steps = round(seconds/DT)
    while True:
        tick += int(intervals(1, rng, cfg)[0])
        if tick > steps-round(cfg['command_tail_s']/DT):
            break
        kind = torch.tensor([first_kind]) if not changes and first_kind is not None else None
        command, chosen = changed_parameters(command, rng, cfg['command_min_delta'], kind)
        changes.append((tick, CHANGES[int(chosen[0])], tuple(command[0].tolist())))
    return ScriptedCase(name, start, steps, reset_seed, 0, perturb, switches=tuple(changes))


def serialized(case):
    value = asdict(case) | dict(command=list(case.command))
    if isinstance(case, ScriptedCase):
        value['switches'] = [[t, k, list(x)] for t, k, x in case.switches]
    return value


def synchronize(g):
    if g.fk.device.type == 'cuda':
        torch.cuda.synchronize(g.fk.device)


def quality_window(g, ids):
    good = g.ensure_future()
    if not bool(good[ids].all()):
        bad = ids[~good[ids]]
        raise ReferenceGenerationError(f'改令参考无效：环境 {bad.tolist()}，指令 {g.request[bad].tolist()}，'
                                       f'失败节点 {g.failure_tick[bad].tolist()}，原因 {g.failure[bad].tolist()}')


class ScriptTrace:
    def __init__(self, cases):
        self.schedule = {}
        self.records = [[] for _ in cases]
        self.pending = {}
        self.protected_nodes = 0
        self.protected_swings = 0
        for env, case in enumerate(cases):
            for tick, kind, command in getattr(case, 'switches', ()):
                self.schedule.setdefault(tick, []).append((env, kind, command))

    def __call__(self, tick, ref):
        self.step(tick, ref.generator, ref.check_window)

    @torch.no_grad()
    def step(self, tick, g, publish):
        self.consume(tick, g)
        due = self.schedule.get(tick, ())
        if not due:
            return
        envs, kinds, commands = zip(*due, strict=True)
        if any(env in self.pending for env in envs):
            raise ReferenceGenerationError('锁定序列发生尚未生效的命令重叠')
        ids = g.envs.new_tensor(envs)
        command = g.request.new_tensor(commands)
        prior = g.request[ids].tolist()
        head = g.ring.head[ids]
        old_tail = g.ring.tail[ids]
        old_revision = g.ring.revision[ids].clone()
        guard = torch.minimum(head+g.protect, old_tail)
        protected = g.gait_history.read(ids, guard)
        event = torch.where(protected.kind > 0, protected.end, guard+1)
        cut = torch.minimum(old_tail, torch.maximum(guard, event-3))
        offsets = torch.arange(g.future+1, device=ids.device)
        kept = torch.minimum(head[:, None]+offsets, cut[:, None])
        prefix = g.ring.get(ids, kept)
        # 当下运动步的落脚位置、姿态和事件时刻必须在重规划后保持。
        current = g.gait_history.read(ids, head)
        check_swing = (current.kind > 0) & (current.end <= old_tail)
        active_envs = ids[check_swing]
        landing = current.end[check_swing]
        before_land = g.feet_history.read(active_envs, landing)

        plan_times, publish_times = [], []
        planner, append = g.root.plan, g._append

        def plan(*args, **kwargs):
            result = planner(*args, **kwargs)
            if not plan_times:
                synchronize(g)
                plan_times.append(perf_counter())
            return result

        def append_block(*args, **kwargs):
            result = append(*args, **kwargs)
            if not publish_times:
                synchronize(g)
                publish_times.append(perf_counter())
            return result

        synchronize(g)
        start = perf_counter()
        g.set_commands(ids, command)
        synchronize(g)
        accept = perf_counter()
        g.root.plan, g._append = plan, append_block
        try:
            publish(ids)
        finally:
            g.root.plan, g._append = planner, append
        after = g.ring.get(ids, kept)
        if not bool(prefix.valid.all() & after.valid.all()) or not torch.equal(prefix.version, after.version):
            raise ReferenceGenerationError('承诺前缀版本在改令后发生变化')
        later = g.feet_history.read(active_envs, landing)
        try:
            for a, b in zip(prefix.frame, after.frame, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            for field in ('sole','sole_q','contacts'):
                torch.testing.assert_close(getattr(before_land,field), getattr(later,field), atol=1e-11, rtol=0)
        except AssertionError as exc:
            raise ReferenceGenerationError(f'承诺参考或在途落脚发生变化，环境 {list(envs)} 帧 {tick}') from exc
        self.protected_swings += len(active_envs)
        self.protected_nodes += int((cut-head+1).sum())
        revision = g.ring.revision[ids]
        first = g.ring.get(ids, cut+1)
        if not (bool((revision == old_revision+1).all() & first.valid.all() & (revision == first.version).all()) and
                plan_times and publish_times):
            raise ReferenceGenerationError(f'帧 {tick} 未发布新版本的有效参考节点，环境 {list(envs)}，'
                                           f'原指令 {prior}，请求 {commands}')
        # 预计生效点只用于缩小检查窗口，以消费节点的真实版本和指令盖章。
        ticks = head[:, None]+offsets
        select = g.ring.get(ids, ticks)
        matches = select.valid & (select.version == revision[:, None]) & (
            select.frame.active_command == command[:, None]).all(-1)
        known = torch.where(matches, ticks, torch.iinfo(ticks.dtype).max).amin(1)
        earliest = torch.where(matches.any(1), known, g.ring.tail[ids]+1)
        for i, env in enumerate(envs):
            record = dict(kind=kinds[i], old=prior[i], request=list(commands[i]), requested_tick=tick,
                          accepted_tick=tick, planned_tick=tick, published_tick=tick,
                          published_first_frame=int(cut[i]+1),
                          version=int(revision[i]), accept_ms=(accept-start)*1000,
                          plan_ms=(plan_times[0]-start)*1000, publish_ms=(publish_times[0]-start)*1000,
                          earliest=int(earliest[i]))
            self.records[env].append(record)
            self.pending[env] = record

    def consume(self, tick, g):
        due = [e for e, v in self.pending.items() if tick >= v['earliest']]
        if not due:
            return
        ids = g.envs.new_tensor(due)
        frame = g.ring.get(ids, g.ring.head[ids])
        versions = ids.new_tensor([self.pending[e]['version'] for e in due])
        command = g.request.new_tensor([self.pending[e]['request'] for e in due])
        valid = (frame.valid & (frame.version == versions) & (frame.frame.active_command == command).all(-1))
        for env, ok in zip(due, valid.tolist(), strict=True):
            if ok:
                entry = self.pending.pop(env)
                entry['effective_tick'] = tick
                entry['effective_ms'] = (tick-entry['requested_tick'])*DT*1000
            elif tick-self.pending[env]['requested_tick'] > g.future+g.protect+g.refill:
                raise ReferenceGenerationError('已发布的指令超过生效时限')

    def verify_finished(self):
        if self.pending:
            raise ReferenceGenerationError(f'预留尾窗后仍有指令未生效：{list(self.pending)}')


def aggregate_latency(rows):
    def stats(values):
        values = np.asarray(values, dtype=float)
        return dict(mean=float(values.mean()), p95=float(np.percentile(values,95)), max=float(values.max())) if len(values) else {}
    return {key: stats([r[key] for r in rows if r.get(key) is not None])
            for key in ('accept_ms','plan_ms','publish_ms','effective_ms','settling_ms')}


@torch.no_grad()
def generator_check(out, root, cpu):
    cases = [scripted_case(f'Q{i:02d}', 20.+10.*i/31, 62307+i, i, False,
                           initial=(GRID[6] if i % 4 == 0 else GRID[-7] if i % 4 == 1 else None), first_kind=i%3)
             for i in range(32)]
    _, _, motion, _ = load_source('online', config_for(), DEVICE, root)
    g = CountedGenerator(cpu, len(cases), DEVICE)
    if (g.protect, g.future) != (26,86):
        raise ValueError('R2 承诺前缀或前视容量不符')
    start = motion.ref_state(motion.clip_start[0].expand_as(g.envs))
    cmd = g.fk.tensor([c.command for c in cases])
    limit = g.envs.new_tensor([c.steps for c in cases])
    began = perf_counter()
    g.reset(g.envs, pack_initial(g, start, g.envs, mat_to_quat), cmd)
    quality_window(g, g.envs)
    trace = ScriptTrace(cases)
    collected = {}
    last = max(c.steps for c in cases)
    for tick in range(last+1):
        trace.step(tick, g, lambda ids: quality_window(g, ids))
        head = g.ring.head
        for key, value in _sample(g, g.envs, head).items():
            collected.setdefault(key, []).append(value)
        if tick < last:
            moving = head < limit
            g.step_training(moving, refill=False)
            quality_window(g, g.envs[moving])
    trace.verify_finished()
    data = {key: torch.stack(seq) for key, seq in collected.items()}
    valid = torch.arange(last+1, device=DEVICE)[:, None] <= limit
    _geometry(g, data, valid)
    active = valid[1:]
    contact = data['contact']
    arrivals = (~contact[:-1] & contact[1:]).sum(-1)
    count = data['completed'][1:]-data['completed'][:-1]
    stance = contact[:-1] & contact[1:] & active[...,None]
    drift = data['foot'].diff(dim=0).norm(dim=-1)
    phase = data['phase'].diff(dim=0)[active]
    limits = g.solver.original
    lo, hi = limits.lower[g.fk.motor], limits.upper[g.fk.motor]
    thresholds = configuration()
    checks = dict(valid=bool(data['quality'][valid].all()), clock=bool((count[active] == arrivals[active]).all()),
                  phase=bool((phase >= -1e-8).all() & (phase < np.pi).all()),
                  contact=bool((data['actual_contact'][valid] == contact[valid]).all()),
                  orientation=bool((data['er'][valid] <= thresholds['orientation_limit_rad']).all()),
                  position=bool((data['ep'][valid] <= thresholds['position_limit_m']).all()),
                  stance=bool((drift[stance] <= thresholds['stance_drift_limit_m']).all()),
                  geom=bool((data['ground'][valid] >= -.001).all() &
                            (data['collision'][valid] <= g.solver.geometry.depth_tolerance).all()),
                  joints=bool(((data['q'][valid] >= lo-1e-7) & (data['q'][valid] <= hi+1e-7)).all() &
                              (data['qd'][valid].abs() <= g.fk.speed_limit+1e-5).all()))
    switch_rows = [r for env in trace.records for r in env]
    result = dict(cases=len(cases), switches=len(switch_rows), checks=checks,
                  request_types={kind:sum(r['kind']==kind for r in switch_rows) for kind in CHANGES},
                  protected_nodes=trace.protected_nodes, protected_swings=trace.protected_swings,
                  future=g.future, protect=g.protect, replay_nodes=FUTURE+1,
                  seconds=perf_counter()-began, phase_step_max=float(phase.max()), stance_drift_m=float(drift[stance].max()),
                  root_step_m=float(data['p'].diff(dim=0)[active].norm(dim=-1).max()),
                  joint_step_rad=float(data['q'].diff(dim=0)[active].abs().max()),
                  sole_error_m=float(data['ep'][valid].max()), latency=aggregate_latency(switch_rows),
                  **solver_stats(g, int(valid.sum())))
    update_info(out/'preflight.json', 'generator', result)
    print(f'Generator {len(cases)} 条动态参考，{len(switch_rows)} 次实际生效，验收 {checks}', flush=True)
    if not all(checks.values()) or result['invalid_reference_nodes']:
        raise ReferenceGenerationError('动态 Generator 验收失败')
    return result
