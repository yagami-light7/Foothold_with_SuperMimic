"""验证多方向参考及安全改令，锁定训练与复评使用的指令。"""

from itertools import product
import math
from time import perf_counter

import numpy as np
import torch

from roban_motion.m311_kinematics import qinv, qlog, qmul, yaw
from roban_motion.m312_bench import configuration
from roban_motion.m313_training import pack_initial

from ..motion import CONTROL_DT as DT
from ..rotations import mat_to_quat
from .m60_evaluation import Case
from .m60_task import ReferenceGenerationError, load_source
from .m61_generator import _geometry, _sample
from .m61_sampling import schedule
from .m61_task import CountedGenerator
from .m622_dynamic import ScriptTrace, ScriptedCase, aggregate_latency, quality_window

MODES = ('forward', 'turning', 'spin', 'backward', 'dynamic')


def command(mode, length, frequency, magnitude, sign):
    return (length if mode in (0, 1, 3) else 0., frequency,
            sign*magnitude if mode in (1, 2) else 0.)


def course(mode, cfg, length=.5, frequency=.5, yaw_fraction=.5, sign=1):
    bounds = cfg['command_range']
    lo, hi = bounds['backward_length' if mode == 3 else 'forward_length']
    f0, f1 = bounds[{1: 'turning_frequency', 2: 'spin_frequency'}.get(mode, 'frequency')]
    w0, w1 = bounds['yaw_magnitude']
    if mode == 1:
        w1 = bounds['turning_yaw_max']
    hz = f0+(f1-f0)*frequency
    w1 = min(w1, cfg['yaw_per_step_rad']/(math.ceil(50./hz)*DT))
    return command(mode, lo+(hi-lo)*length, hz, w0+(w1-w0)*yaw_fraction, sign)


def finite_case(name, cmd, seed, perturb=False):
    end = int(schedule(torch.tensor([cmd[1]], dtype=torch.float64))[-1][0])
    return Case(name, cmd, end, seed, 0, perturb, finite=True)


def switch_cases(cfg, seeds, seconds=26):
    # 每条序列覆盖五次请求，合起来含四种模式之间的全部有向切换。
    orders = ((0, 1, 1, 2, 3, 0), (1, 0, 2, 0, 3, 1), (2, 1, 3, 2, 0, 1), (3, 0, 3, 2, 3, 0))
    fractions = (.30, .70, .05, .85, .45, .95)
    return [
        ScriptedCase(f'dynamic_{i}', cmds[0], round(seconds/DT), seed, 0, perturb,
                     switches=tuple((round((4.25*j)/DT), f'{MODES[modes[j-1]]}_to_{MODES[modes[j]]}', x)
                                    for j, x in enumerate(cmds[1:], 1)))
        for seed, perturb in seeds
        for i, modes in enumerate(orders)
        for cmds in [tuple(course(mode, cfg, p, 1-p, p, (-1)**(i+j))
                           for j, (mode, p) in enumerate(zip(modes, fractions, strict=True)))]
    ]


def reference_cases(cfg):
    cases = []
    rng = np.random.default_rng(63007)
    for mode, name in enumerate(MODES[:4]):
        grid = product((0., .5, 1.) if mode != 2 else (.5,), (0., .5, 1.),
                       (0., .5, 1.) if mode in (1, 2) else (.5,),
                       (-1, 1) if mode in (1, 2) else (1,))
        for i, (a, b, c, sign) in enumerate(grid):
            cases.append((name, finite_case(f'{name}_grid_{i}', course(mode, cfg, a, b, c, sign), 0)))
        for i, (a, b, c) in enumerate(rng.random((24, 3))):
            cases.append((name, finite_case(f'{name}_random_{i}', course(mode, cfg, a, b, c, (-1)**i), 0)))
    return cases


@torch.no_grad()
def check_batch(cases, motion, cpu, device, *, generator_type=CountedGenerator, detailed=False):
    g = generator_type(cpu, len(cases), device)
    ids = g.envs
    cmd = g.fk.tensor([c.command for c in cases])
    end = ids.new_tensor([c.steps for c in cases])
    initial = motion.clip_start[ids.new_tensor([c.initial_clip for c in cases])]
    g.finite.copy_(torch.as_tensor([c.finite for c in cases], device=device))
    g.reset(ids, pack_initial(g, motion.ref_state(initial), ids, mat_to_quat), cmd)
    g.ensure_future()
    trace, samples = ScriptTrace(cases), {}
    began = perf_counter()
    for tick in range(max(c.steps for c in cases)+1):
        trace.step(tick, g, lambda e: quality_window(g, e))
        head = g.ring.head.clone()
        row = _sample(g, ids, head)
        row['quat'] = g.ring.frames.read(ids, head).root_orientation
        row['kind'] = g.gait_history.read(ids, head).kind
        for key, value in row.items():
            samples.setdefault(key, []).append(value)
        g.step_training((head < end) & (g.failure_tick < 0), refill=False)
        g.ensure_future()
    trace.verify_finished()
    data = {k: torch.stack(v) for k, v in samples.items()}
    head = g.ring.head
    valid = torch.arange(len(data['p']), device=device)[:, None] <= head
    _geometry(g, data, valid)
    limits = g.solver.original
    lo, hi = limits.lower[g.fk.motor], limits.upper[g.fk.motor]
    tol = configuration()
    phase = data['phase'].diff(dim=0)
    quat_step = qlog(qmul(data['quat'][1:], qinv(data['quat'][:-1]))).norm(dim=-1)
    stance = data['contact'][1:] & data['contact'][:-1] & valid[1:, :, None]
    delta = (data['foot'].diff(dim=0).norm(dim=-1)*stance).amax(dim=(0, 2))
    velocity = data['q'].diff(dim=0).abs()/DT
    contact_edges = (~data['contact'][:-1] & data['contact'][1:]) & valid[1:, :, None]
    conditions = dict(
        future=(head == end) & (g.failure_tick < 0),
        finite=(~valid | data['quality']).all(0),
        contact=(~valid[..., None] | (data['actual_contact'] == data['contact'])).all(dim=(0, 2)),
        phase=(~valid[1:] | ((phase >= -1e-8) & (phase < np.pi))).all(0),
        position=(~valid[..., None] | (data['ep'] <= tol['position_limit_m'])).all(dim=(0, 2)),
        orientation=(~valid[..., None] | (data['er'] <= tol['orientation_limit_rad'])).all(dim=(0, 2)),
        geometry=(~valid | ((data['ground'] >= -.001) &
                            (data['collision'] <= g.solver.geometry.depth_tolerance))).all(0),
        stance=delta <= tol['stance_drift_limit_m'],
        joint=(~valid[..., None] | ((data['q'] >= lo-1e-7) & (data['q'] <= hi+1e-7) &
                                   (data['qd'].abs() <= g.fk.speed_limit+1e-5))).all(dim=(0, 2)),
        continuity=(~valid[1:] | ((velocity <= g.fk.speed_limit+1e-5).all(-1) &
                                  (quat_step < .20) & (data['p'].diff(dim=0).norm(dim=-1) < .05))).all(0),
    )
    headings = np.unwrap(yaw(data['quat']).cpu().numpy(), axis=0)
    planned = data['center'].cpu().numpy()
    actual = data['p'].cpu().numpy()
    effective = data['effective'].cpu().numpy()
    kind = data['kind'].cpu().numpy()
    condition_rows = {k: v.tolist() for k, v in conditions.items()}
    final, fail_tick, fail_code = head.tolist(), g.failure_tick.tolist(), g.failure.tolist()
    lift_counts = contact_edges.sum(0).tolist()
    for m, value in (('yaw', quat_step), ('root', data['p'].diff(dim=0).norm(dim=-1)),
                     ('joint', velocity.amax(-1)*DT), ('foot', data['foot'].diff(dim=0).norm(dim=-1).amax(-1))):
        conditions[m+'_step_max'] = torch.where(valid[1:], value, 0).amax(0).tolist()
    rows = []
    for i, case in enumerate(cases):
        last = final[i]
        checks = {k: v[i] for k, v in condition_rows.items()}
        y0 = planned[0, i, 2]
        xy = planned[last, i, :2]-planned[0, i, :2]
        l, f, w = case.command
        counts = lift_counts[i]
        if case.finite:
            planned_lift, planned_land, _ = schedule(cmd[i:i+1, 1])
            mask = data['contact'][:last+1, i].cpu().numpy()
            events = np.argwhere(~mask[:-1] & mask[1:])
            checks['four_steps'] = (counts == [2, 2] and mask[-1].all() and
                                    np.array_equal(events[:, 0]+1, planned_land[0].cpu().numpy()) and
                                    np.array_equal(np.argwhere(mask[:-1] & ~mask[1:])[:, 0],
                                                   planned_lift[0].cpu().numpy()) and
                                    np.array_equal(events[:, 1], [0, 1, 0, 1]))
        if not getattr(case, 'switches', ()):
            move = np.isin(kind[:last+1, i], (1, 2))
            checks['signed_command'] = bool(move.any() and np.max(
                np.abs(effective[:last+1, i][move]-case.command)) <= 1e-9)
            if l == 0 and w:
                checks['spin_center'] = bool(np.linalg.norm(xy) < 1e-6 and min(counts) >= 2)
            if l < 0:
                checks['backward_guidance'] = bool(xy @ [np.cos(y0), np.sin(y0)] < 0 and
                                                   (actual[last, i, :2]-actual[0, i, :2]) @
                                                   [np.cos(y0), np.sin(y0)] < 0)
            if w:
                checks['yaw_direction'] = bool((headings[last, i]-headings[0, i])*w > 0)
        steps = {key: values[i] for key, values in conditions.items() if key.endswith('_max')}
        failed = [k for k, passed in checks.items() if not passed]
        rows.append(dict(case=case.name, command=list(case.command), end_tick=last, expected_tick=case.steps,
                         failed=failed, failure_tick=fail_tick[i], failure_code=fail_code[i],
                         yaw_deg=float(np.rad2deg(headings[last, i]-headings[0, i])),
                         planned_yaw_deg=float(np.rad2deg(planned[last, i, 2]-y0)), touches=counts,
                         stance_drift_m=float(delta[i]), **steps))
    switches = [r for env in trace.records for r in env]
    extra = {}
    if detailed:
        from roban_motion.m311_solver import Failure
        from .m61_task import solver_stats

        for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
            stop = final[i]+1
            count = stop if fail_tick[i] != 0 else 0
            qd = data['qd'][:count, i]
            height = data['p'][:count, i, 2]
            ticks = np.flatnonzero(contact_edges[:max(0, count-1), i].any(-1).cpu().numpy())+1
            periods = np.diff(ticks)*DT
            planned_run = planned[ticks, i]
            # 拍间中心弧长用航向变化做弦长修正。
            angles = np.diff(planned_run[:, 2])
            lengths = np.linalg.norm(np.diff(planned_run[:, :2], axis=0), axis=-1)
            moving = kind[:count, i]
            row.update(failure_name=Failure(fail_code[i]).name if fail_code[i] else '',
                       effective_hz=float(1/periods.mean()) if len(periods) else None,
                       effective_length_m=float(np.mean(lengths/np.sinc(angles/(2*np.pi)))) if len(periods) else None,
                       effective_yaw_rad_s=float(angles.sum()/periods.sum()) if len(periods) else None,
                       measured_yaw_rad_s=float(np.diff(headings[ticks, i]).sum()/periods.sum()) if len(periods) else None,
                       swing_fraction=float((~data['contact'][:count, i][np.isin(moving, (1, 2))]).any(-1).float().mean())
                       if np.isin(moving, (1, 2)).any() else None,
                       root_height_min_m=float(height.min()) if count else None,
                       root_height_max_m=float(height.max()) if count else None,
                       foot_position_error_m=float(data['ep'][:count, i].max()) if count else None,
                       foot_orientation_error_rad=float(data['er'][:count, i].max()) if count else None,
                       acceleration_max_rad_s2=float(qd.diff(dim=0).abs().max()/DT) if count>1 else None,
                       jerk_max_rad_s3=float(qd.diff(n=2, dim=0).abs().max()/DT**2) if count>2 else None)
        extra = solver_stats(g, sum(final))
        extra['consumed'] = sum(final)
    return rows, dict(seconds=perf_counter()-began, switches=len(switches),
                      protected_nodes=trace.protected_nodes, protected_swings=trace.protected_swings,
                      latency=aggregate_latency(switches), switch_types=sorted({r['kind'] for r in switches}), **extra)


def validate(cfg, root, cpu, device):
    _, _, motion, _ = load_source('online', cfg, device, root)
    entries = reference_cases(cfg)
    rows, timing = check_batch([c for _, c in entries], motion, cpu, device)
    names = {c.name: kind for kind, c in entries}
    failures = [r for r in rows if r['failed']]
    counts = {k: sum(names[r['case']] == k for r in rows) for k in MODES[:4]}
    mirrors = {}
    for r in rows:
        l, f, w = r['command']
        if w and 'grid' in r['case']:
            mirrors.setdefault((l, f, abs(w)), []).append(r)
    yaw_diff = max(abs(x['planned_yaw_deg']+y['planned_yaw_deg']) for x, y in mirrors.values())
    measured_diff = max(abs(x['yaw_deg']+y['yaw_deg']) for x, y in mirrors.values())
    if not failures and yaw_diff > 1e-8:
        raise ReferenceGenerationError(f'左右规划航向不对称 {yaw_diff:.6f}°')
    magnitude = cfg['command_range']['yaw_magnitude'][1]
    spins = [Case(f'spin_continuous_{s}', course(2, cfg, yaw_fraction=1., sign=s),
                  round(max(32., 6.9/magnitude+1.)/DT), 0, 0) for s in (1, -1)]
    rng = np.random.default_rng(63009)
    continuous = [Case(f'{name}_sustain_{i}', course(mode, cfg, a, b, c, (-1)**i),
                       round(16./DT), 0, 0)
                  for mode, name in enumerate(MODES[:4])
                  for i, (a, b, c) in enumerate(rng.random((12, 3)))]
    sustained, sustained_timing = check_batch(continuous, motion, cpu, device)
    failures.extend(r for r in sustained if r['failed'])
    long, long_timing = check_batch(spins, motion, cpu, device)
    failures.extend(r for r in long if r['failed'] or abs(r['yaw_deg']) <= 360)
    mixed, dynamic_timing = check_batch(switch_cases(cfg, [(0, False)]), motion, cpu, device)
    failures.extend(r for r in mixed if r['failed'])
    return dict(counts=counts, failures=failures, max_planned_yaw_asymmetry_deg=yaw_diff,
                max_root_yaw_asymmetry_deg=measured_diff, finite=timing, spin=long, spin_timing=long_timing,
                sustained=dict(cases=len(sustained), **sustained_timing), dynamic=mixed, dynamic_timing=dynamic_timing,
                maxima={k: max(r[k] for r in rows+long+mixed+sustained) for k in rows[0]
                        if k.endswith(('_max', '_drift_m'))})
