"""用真实发布节点复核连续指令的质量门、量化时钟及启停。"""

from time import perf_counter

import numpy as np
import torch

from roban_motion.m311_kinematics import qinv, qlog, qmul
from roban_motion.m311_solver import Failure
from roban_motion.m312_bench import configuration
from roban_motion.m313_training import pack_initial

from ..motion import CONTROL_DT as DT
from ..rotations import mat_to_quat
from .m50_reference import read_manifest
from .m52_online import write_results
from .m60_task import clip_parameters, load_source, solver
from .m60_training import DEVICE, update_info
from .m61_sampling import GRID, PREPARE, TAIL, continuous, schedule
from .m61_task import CountedGenerator, config_for, solver_stats


RANDOM_SEED = 61007


def quality_cases():
    manifest = read_manifest()
    marked = [(f'G{i:02d}', 'grid', command, 0) for i, command in enumerate(GRID)]
    for split in ('train', 'heldout'):
        entries = manifest[split]
        settings, _ = clip_parameters(entries)
        marked.extend((item['clip_id'], 'historical', command, i if split == 'train' else 0)
                      for i, (item, command) in enumerate(zip(entries, settings, strict=True)))
    marked.extend((f'R{i:03d}', 'random', command, 0)
                  for i, command in enumerate(continuous(256, RANDOM_SEED).tolist()))
    return marked


def _sample(generator, ids, tick):
    frame = generator.ring.frames.read(ids, tick)
    plan = generator.feet_history.read(ids, tick)
    gait = generator.gait_history.read(ids, tick)
    solution = generator.trajectory.read(ids, tick).solution
    pos_error = (frame.foot_position-plan.sole).norm(dim=-1)
    rot_error = qlog(qmul(frame.foot_orientation, qinv(plan.sole_q))).norm(dim=-1)
    finite = torch.isfinite(torch.cat((frame.root_position, frame.root_orientation, frame.root_velocity,
                                       frame.root_angular_velocity, frame.joint_position, frame.joint_velocity), -1)).all(-1)
    return dict(quality=frame.quality & finite, p=frame.root_position, root_v=frame.root_velocity,
                root_w=frame.root_angular_velocity, q=frame.joint_position, qd=frame.joint_velocity,
                foot=frame.foot_position, contact=plan.contacts, actual_contact=frame.contacts,
                phase=frame.phase_unwrapped, center=plan.center, completed=gait.completed,
                effective=frame.active_command, ep=pos_error, er=rot_error, solution=solution)


def _geometry(generator, data, indices):
    clearance = data['p'].new_full(indices.shape, float('nan'))
    penetration = clearance.clone()
    row, env = indices.nonzero(as_tuple=True)
    for a, b in zip(row.split(1024), env.split(1024), strict=True):
        pose = generator.fk.configuration(data['solution'][a, b])
        ground, depth = generator.solver.geometry.clearance(pose)
        clearance[a, b], penetration[a, b] = ground.amin(-1), depth
    data['ground'], data['collision'] = clearance, penetration


def _quality_row(case, data, schedule_ticks, last, reason, failure_tick, thresholds):
    name, kind, requested, _ = case
    lifts, touchdown, end = schedule_ticks
    want_lift, want_step = lifts.tolist(), touchdown.tolist()
    target_end = int(end)
    result = dict(case=name, distribution=kind, request_length_m=float(requested[0]),
                  request_frequency_hz=float(requested[1]), scheduled_end_s=target_end*DT,
                  failure_tick=failure_tick if reason else None, failure_stage=Failure(reason).name if reason else '',
                  valid_nodes=last+1, complete=False)
    if last < 0:
        return result
    x = {name: array[:last+1] for name, array in data.items()}
    contact = x['contact']
    lift, step, sides = [], [], []
    for foot in range(2):
        lift.extend((np.flatnonzero(contact[:-1, foot] & ~contact[1:, foot])).tolist())
        arrivals = (np.flatnonzero(~contact[:-1, foot] & contact[1:, foot])+1).tolist()
        step.extend(arrivals)
        sides.extend((tick, foot) for tick in arrivals)
    lift.sort()
    step.sort()
    lock = contact[1:] & contact[:-1]
    drift = np.linalg.norm(np.diff(x['foot'], axis=0), axis=-1)
    support_drift = float(drift[lock].max(initial=0.))
    commands = x['effective'][x['effective'][:, 0] > 0.]
    end_good = last == target_end and len(step) == 4 and last-step[-1] == TAIL and contact[step[-1]:].all()
    plan_ok = (lift == want_lift and step == want_step and sorted(sides) == [(t, i % 2) for i, t in enumerate(step)]
               and (x['actual_contact'] == contact).all() and x['completed'][-1] == 4)
    limits = thresholds['limits']
    gap = np.minimum(x['q']-limits[:, 0], limits[:, 1]-x['q'])
    speed_gap = thresholds['speed']-np.abs(x['qd'])
    root_step = np.linalg.norm(np.diff(x['p'], axis=0), axis=-1)
    accel = np.abs(np.diff(x['qd'], axis=0))/DT
    clearance = [x['foot'][a:b+1, side, 2].max()-x['foot'][a, side, 2]
                 for a, (b, side) in zip(lift, sorted(sides))]
    rp, rr = float(x['ep'].max()), float(x['er'].max())
    min_ground, max_collision = float(x['ground'].min()), float(x['collision'].max())
    phase_diff = np.diff(x['phase'])
    period, applied = [], None
    if len(step) == 4:
        # 基准站姿到第一次推进的起点由实际相位记录给出。
        period = np.diff([PREPARE, *step]).tolist()
        applied = float(np.diff(x['center'][[PREPARE, *step[:3]], 0]).mean())
    result.update(lift_ticks=lift, touchdown_ticks=step, period_ticks=list(period), terminal_double_support=bool(end_good),
                  effective_length_m=applied,
                  effective_frequency_hz=4/(sum(period)*DT) if len(period) == 4 else None,
                  command_error_max=float(np.abs(commands-np.asarray(requested)).max()) if len(commands) else None,
                  sole_position_error_m=rp, sole_rotation_error_rad=rr, stance_drift_m=support_drift,
                  min_swing_clearance_m=min(clearance) if clearance else None,
                  root_step_max_m=float(root_step.max(initial=0.)),
                  root_angular_speed_max_rad_s=float(np.linalg.norm(x['root_w'], axis=-1).max()),
                  root_velocity_jump_max_m_s=float(np.linalg.norm(np.diff(x['root_v'], axis=0), axis=-1).max(initial=0.)),
                  joint_position_margin_rad=float(gap.min()), joint_speed_margin_rad_s=float(speed_gap.min()),
                  joint_acceleration_max_rad_s2=float(accel.max(initial=0.)),
                  phase_backward_max_rad=float(-phase_diff.min(initial=0.)),
                  self_collision_depth_m=max_collision, ground_clearance_min_m=min_ground)
    checks = {'clock': end_good and plan_ok and (phase_diff >= -1e-8).all(),
              'reference_quality': x['quality'].all(),
              'foot_position': rp <= thresholds['position_limit_m'],
              'foot_orientation': rr <= thresholds['orientation_limit_rad'],
              'stance_drift': support_drift <= thresholds['stance_drift_limit_m'],
              'joint_box': gap.min() >= -1e-7 and speed_gap.min() >= -1e-5,
              'geometry': min_ground >= -.001 and max_collision <= thresholds['collision'],
              'command': len(commands) and result['command_error_max'] <= 1e-9 and
              applied is not None and abs(applied-requested[0]) <= 1e-8}
    failures = [key for key, state in checks.items() if not state]
    result['failed_checks'] = failures
    result['complete'] = not failures and reason == 0
    return result


@torch.no_grad()
def generator_check(out, root, cpu=None):
    cases = quality_cases()
    _, _, motion, _ = load_source('online', config_for(), DEVICE, root)
    generator = CountedGenerator(cpu or solver(), len(cases), DEVICE)
    ids = generator.envs
    inputs = generator.fk.tensor([entry[2] for entry in cases])
    expected = schedule(inputs[:, 1])
    max_tick = int(expected[-1].max())
    initial = motion.clip_start[ids.new_tensor([entry[3] for entry in cases])]
    x0 = pack_initial(generator, motion.ref_state(initial), ids, mat_to_quat)
    at = perf_counter()
    generator.finite.fill_(True)
    generator.reset(ids, x0, inputs)
    ready = generator.ensure_future()
    data = {}
    for tick in range(max_tick+1):
        head = generator.ring.head.clone()
        sample = _sample(generator, ids, head)
        for label, value in sample.items():
            data.setdefault(label, []).append(value)
        if tick < max_tick:
            generator.step_training(ready & (head < expected[-1]), refill=False)
            ready = generator.ensure_future()
    last_ready = generator.ring.head
    mask = torch.arange(len(data['q']), device=DEVICE)[:, None] <= last_ready
    data = {key: torch.stack(values, 0) for key, values in data.items()}
    _geometry(generator, data, mask)
    torch.cuda.synchronize()
    elapsed = perf_counter()-at
    final = last_ready.tolist()
    limits = generator.solver.original
    motor = generator.fk.motor
    thresholds = configuration() | dict(
        limits=torch.stack((limits.lower[motor], limits.upper[motor]), -1).cpu().numpy(),
        speed=generator.fk.speed_limit.cpu().numpy(), collision=generator.solver.geometry.depth_tolerance)
    ready_np = np.asarray(final)
    observed = {key: value.cpu().numpy() for key, value in data.items() if key != 'solution'}
    expected = [x.cpu().numpy() for x in expected]
    failures, failed_ticks = generator.failure.tolist(), generator.failure_tick.tolist()
    rows = [_quality_row(case, {key: value[:, i] for key, value in observed.items()}, [x[i] for x in expected],
                         int(ready_np[i]) if failed_ticks[i] != 0 else -1, failures[i], failed_ticks[i], thresholds)
            for i, case in enumerate(cases)]
    out.mkdir(parents=True, exist_ok=True)
    write_results(out/'generator.csv', rows)
    summary = dict(cases=len(rows), grid=sum(r['distribution']=='grid' for r in rows),
                   random=sum(r['distribution']=='random' for r in rows),
                   failures=[r['case'] for r in rows if not r['complete']], seconds=elapsed, seed=RANDOM_SEED,
                   **solver_stats(generator, sum(n+1 for n, ft in zip(final, failed_ticks) if ft != 0)))
    update_info(out/'preflight.json', 'generator', summary)
    print(f'Generator 可行 {len(rows)-len(summary["failures"])}/{len(rows)}，SQP 回退 '
          f'{summary["sqp_attempt"]}/{summary["sqp_success"]}/{summary["sqp_failure"]}，耗时 {elapsed:.1f} s', flush=True)
    return summary
