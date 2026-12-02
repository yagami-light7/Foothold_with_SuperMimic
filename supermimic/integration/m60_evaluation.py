"""独立在线评估、逐次落脚诊断、周期选模和最终回归。"""

from argparse import ArgumentParser, Namespace
import ast
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import sys
import traceback
import warnings

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch

from roban_motion.m313_closed import _angle, _stance_metrics
from roban_motion.m313_reference import REWARD_FIELDS
from roban_motion.m313_training import checked_physics

from ..mdp import flatten_state, normalize_xi, unflatten_state
from ..motion import CONTROL_DT as DT
from ..networks import Policy, WorldModel
from .m4_evaluation import (CONTACT_FORCE_N, MIN_STANCE_S, MIN_SWING_LIFT_M, MIN_SWING_S,
                            TOUCHDOWN_WINDOW_S, TOUCHDOWN_XY_ERROR_M, _swing_and_touchdown, read_only_pose)
from .m4_task import M4TrackingSim, make_m4_sim
from .m451_perturb import apply_perturbation
from .m48_evaluation import power_ratio, save_archive
from .m5_selection import CONTACT, CONTACT_STABILITY, POSE_BALANCED, SELECT_WEIGHTS, eligible_iterations, score
from .m50_reference import MANIFEST, REFERENCE_ROOT, REPO, read_manifest
from .m52_online import write_results
from .m53_metrics import ARMS, UPPER
from .m53_online import spatial_with_elbows
from .m60_task import GROUPS, OUTPUT, FiniteGenerator, OnlineReference, clip_parameters, config_for, load_source, solver


SELECTION_SEEDS = (1601, 1602, 1603)
BASELINE_RESET_SEEDS = (1611, 1612, 1613)
SELECTION_RESET_SEEDS = (*BASELINE_RESET_SEEDS, 1614, 1615, 1616)
SELECTION_LONG_SEEDS = (1621, 1622, 1623)
HOLDOUT_SEEDS = (1801, 1802, 1803)
HOLDOUT_RESET_SEEDS = (1811, 1812, 1813, 1814, 1815, 1816)
HOLDOUT_LONG_SEEDS = (1821, 1822, 1823)
REFERENCE_KEYS = ('target', 'ref_p', 'ref_R', 'ref_q', 'ref_foot', 'ref_foot_R', 'planned_contact', 'phase', 'command')
WINDOW_FIELDS = ('x', 'y', 'z', 'vx', 'vy', 'vz', 'force_z_n', 'phase', 'plan_contact', 'actual_contact')
FRAMES_AROUND_EVENT = round(.40/DT)


@dataclass(frozen=True)
class Case:
    name: str
    command: tuple
    steps: int
    seed: int
    initial_clip: int
    perturb: bool = False
    finite: bool = False
    dynamic: bool = False


def short_cases(normal, perturb=(), *, unseen=False):
    entries = read_manifest()['heldout' if unseen else 'train']
    commands, lengths = clip_parameters(entries)
    return [Case(row['clip_id'], command, steps, seed, min(i, 2) if not unseen else 0, bool(j), True)
            for i, (row, command, steps) in enumerate(zip(entries, commands, lengths, strict=True))
            for j, seeds in enumerate((normal, perturb)) for seed in seeds]


def long_cases(seeds, *, extra=False):
    commands, _ = clip_parameters(read_manifest()['train'])
    chosen = [('F2_30s', 1, 30, False), ('F3_60s', 2, 60, False), ('F3_60s_dynamic', 2, 60, True)]
    if extra:
        chosen += [('F1_60s', 0, 60, False), ('F2_60s', 1, 60, False), ('F3_120s', 2, 120, False)]
    return [Case(name, commands[i], round(seconds/DT), seed, i, dynamic=dynamic)
            for name, i, seconds, dynamic in chosen for seed in seeds]


def legacy_cases():
    nominal = [Case(case.name+'_125x', case.command, case.steps, 1251+i, 0)
               for i, case in enumerate(short_cases((1251,)))]
    segments = [Case(case.name+'_125x', case.command, case.steps, 1254+i, 0, dynamic=case.dynamic)
                for i, case in enumerate(long_cases((1254,)))]
    return nominal+segments


@contextmanager
def cast_audit(records):
    """保留 NumPy/Warp 溢出警告的真实调用栈。"""
    with warnings.catch_warnings(record=False):
        warnings.filterwarnings('always', message='overflow encountered in cast', category=RuntimeWarning)
        original = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            if category is RuntimeWarning and 'overflow encountered in cast' in str(message):
                frames = traceback.extract_stack()[:-1]
                record = dict(message=str(message), file=filename, line=lineno,
                              stack=[f'{f.filename}:{f.lineno} {f.name} {f.line}' for f in frames[-24:]])
                frame = sys._getframe().f_back
                while frame is not None:
                    if frame.f_code.co_name == 'put_data' and 'mujoco_warp' in frame.f_code.co_filename:
                        field, value = frame.f_locals.get('f'), frame.f_locals.get('val')
                        if field is not None and np.issubdtype(np.asarray(value).dtype, np.number):
                            a = np.asarray(value)
                            exceptional = a[~np.isfinite(a) | (np.abs(a) > np.finfo(np.float32).max)]
                            record.update(field=field.name, dtype=str(a.dtype), shape=list(a.shape),
                                          nonfinite=int((~np.isfinite(a)).sum()),
                                          outside_f32=len(exceptional), examples=[str(x) for x in np.unique(exceptional)[:8]])
                        break
                    frame = frame.f_back
                if record not in records:
                    records.append(record)
            original(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        try:
            yield
        finally:
            warnings.showwarning = original


@torch.no_grad()
def rollout(sim, motion, original, pi, pars, cpu, cases, *, wm=None, observe=None, replan=None,
            generator_type=FiniteGenerator):
    device = motion.q.device
    ids = torch.arange(len(cases), device=device)
    frames = motion.clip_start[ids.new_tensor([c.initial_clip for c in cases])]
    online = OnlineReference(original, motion, cpu, len(cases), device, [c.command for c in cases],
                             [c.steps for c in cases], [c.finite for c in cases], generator_type=generator_type)
    task, g = online.task, online.generator
    sim.reset(ids, frames)
    online.reset(ids, ids, sim.state())
    nominal = ids[ids.new_tensor([not c.perturb for c in cases], dtype=torch.bool)]
    if len(nominal) != len(ids):
        apply_perturbation(sim, [c.seed for c in cases], 'combined', 1.)
        sim.reset(nominal, frames[nominal])
        sim.refresh_startup_pose(ids)
    initial = tuple(x.cpu().numpy().copy() for x in sim.state())
    sim.f.zero_()
    dynamic = ids[ids.new_tensor([c.dynamic for c in cases], dtype=torch.bool)]
    sensors = sim.ground_contacts()
    limits = ids.new_tensor([c.steps for c in cases])
    max_steps = max(c.steps for c in cases)
    failure = torch.zeros_like(ids)
    hist, trace = None, {}
    force = motion.q.new_zeros((len(cases), 2, 3))
    clipped = torch.zeros_like(sim.a_prev, dtype=torch.bool)
    states, actions, parameters = [], [], []
    for tick in range(max_steps+1):
        f, state = g.ring.head.clone(), sim.state()
        if len(dynamic) and tick in (200, 450, 700, 1000):
            cmd = (.14, 5/6, 0.) if tick in (200, 700) else (.20, 10/9, 0.)
            g.set_commands(dynamic, g.fk.tensor(cmd).expand(len(dynamic), -1))
            online.check_window(dynamic)
        if replan is not None:
            replan(tick, online)
        ticket = online.provider.issue(f)
        ref = ticket.sample(f[:, None], (*REWARD_FIELDS, 'phase'))
        # 原始发布值也保留终止前的相位和末段速度。
        plan = g.feet_history.read(ids, f)
        gait = g.gait_history.read(ids, f)
        bp, rotation, bv, bw = task.kin.forward(*state)
        ix = motion.foot_indices
        fr, fw = rotation[:, ix], bw[:, ix]
        offset = (fr@motion.sole_offsets[..., None]).squeeze(-1)
        sole = bp[:, ix]+offset
        velocity = bv[:, ix]+torch.linalg.cross(fw, offset)
        sample = dict(p=state[0], R=state[1], q=state[4], qd=state[5], foot=sole, foot_R=fr, foot_v=velocity,
                      contact=force[..., 2] >= CONTACT_FORCE_N, force=force[..., 2],
                      alive=failure == 0, failure=failure, clamp=clipped, previous_action=sim.a_prev,
                      ref_p=ref['root_p'][:, 0], ref_R=ref['root_R'][:, 0], ref_q=ref['q'][:, 0],
                      ref_foot=ref['foot_p'][:, 0], ref_foot_R=ref['foot_R'][:, 0], phase=plan.progress,
                      planned_contact=plan.contacts, target=plan.sole, command=g.request, gait_kind=gait.kind,
                      planned_steps=gait.completed, guide_yaw=gait.anchor[..., 2], foot_omega_z=fw[..., 2],
                      foot_omega_z_error=fw[..., 2]-ref['foot_w'][:, 0, :, 2],
                      foot_xy_speed=velocity[..., :2].norm(dim=-1))
        for name, value in sample.items():
            trace.setdefault(name, []).append(value.clone())
        if wm is not None:
            states.append(flatten_state(state))
        if tick == max_steps:
            break
        running = (failure == 0) & (tick < limits)
        obs = task.goals.obs(task, state, sim.a_prev, sim.xi, f, ticket)
        hist = obs[:, None].expand(-1, pars.hist, -1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), 1)
        action = pi(hist, task.goals.goal(state, f, f, ticket))
        action = torch.where(running[:, None], action, 0.)
        target = sim.pd_target(action)
        if wm is not None:
            actions.append(task.effective_action(target))
            parameters.append(normalize_xi(sim.xi).clone())
        clipped = task.target_clip_mask(action)
        with read_only_pose(sim.robot):
            after, good = checked_physics(sim, state, target, isolate_recoverable=True)
        if observe is not None:
            observe(tick, ticket, sim, task, state, after, action, target)
        fallen = original.termination(after, f+1)
        failure = torch.where(running & fallen, 1, failure)
        if good is not None:
            failure = torch.where(running & ~good, 2, failure)
        _, forces, _ = sensors.read()
        force = torch.as_tensor(forces, device=device)
        reset = ids[(failure != 0) | (tick+1 > limits)]
        if len(reset) and tick+1 < max_steps:
            sim.reset(reset, frames[reset])
        next_tick = torch.minimum(f+1, limits)
        sim.ep_step, sim.f, sim.a_prev = next_tick, next_tick.clone(), action.clone()
        online.advance(tick < limits)
    values = {name: torch.stack(rows).cpu().numpy() for name, rows in trace.items()}
    if wm is not None:
        errors, counts = rollout_prediction(wm, torch.stack(states), torch.stack(actions), torch.stack(parameters),
                                            torch.stack(trace['failure']), limits)
        values.update(wm16_normalized=errors[None].cpu().numpy(), wm16_windows=counts[None].cpu().numpy())
    return initial, values


def rollout_prediction(wm, states, actions, parameters, failures, limits):
    from .m60_training import state_error_floor

    width = 16
    starts = torch.arange(0, max(len(actions)-width+1, 0), width, device=states.device)
    ends = starts[:, None]+width
    window, env = ((ends <= limits) & (failures[ends[:, 0]] == 0)).nonzero(as_tuple=True)
    starts = starts[window]
    total, count = states.new_zeros(len(limits)), limits.new_zeros(len(limits))
    if len(starts):
        state = unflatten_state(states[starts, env])
        for step in range(width):
            t = starts+step
            state = wm.step(state, actions[t, env], parameters[t, env])
        scale = torch.maximum(wm.out_norm.std(), state_error_floor(states.device))
        energy = (wm.state_error(state, unflatten_state(states[starts+width, env]))/scale).square().mean(-1)
        total.index_add_(0, env, energy)
        count.index_add_(0, env, torch.ones_like(env))
    return (total/count).sqrt(), count


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def planned_events(contacts):
    events = []
    for side in range(2):
        for start, stop in runs(~contacts[:, side]):
            if start and stop < len(contacts):
                events.append((start, stop, side))
    return sorted(events, key=lambda event: event[1])


def diagnostic(data, end, info, previous, termination):
    lift, landing, side = info
    foot, contact = data['foot'][:end+1, side], data['contact'][:end+1, side]
    time = np.arange(end+1)*DT
    target = data['target'][landing, side]
    _, matched = _swing_and_touchdown(time, foot, contact, target, lift*DT, landing*DT, DT)
    last = round(matched/DT) if matched is not None else None
    samples = []
    for a, b in runs(~contact):
        if a == 0 or b < lift-round(TOUCHDOWN_WINDOW_S/DT) or a > landing+round(TOUCHDOWN_WINDOW_S/DT):
            continue
        arrival = b if b < len(time) else None
        clearance = float((foot[a:b, 2]-foot[a-1, 2]).max())
        load = (next((i for i in range(b, len(time)) if not contact[i]), len(time))-b)*DT if arrival is not None else 0.
        xy = float(np.linalg.norm(foot[b, :2]-target[:2])) if arrival is not None else None
        timing = (b-landing)*DT if arrival is not None else None
        reasons = []
        if (b-a)*DT < MIN_SWING_S-1e-10:
            reasons.append('unload_duration')
        if clearance < MIN_SWING_LIFT_M:
            reasons.append('swing_clearance')
        if timing is None or abs(timing) > TOUCHDOWN_WINDOW_S+1e-10:
            reasons.append('timing_window')
        if xy is not None and xy > TOUCHDOWN_XY_ERROR_M:
            reasons.append('position_xy')
        if load < MIN_STANCE_S-1e-10:
            reasons.append('continuous_load')
        if arrival is not None and previous is not None and arrival <= previous:
            reasons.append('event_order')
        samples.append((a, arrival, clearance, load, xy, timing, reasons, b-a))
    selected = next((s for s in samples if s[1] == last), None) if last is not None else None
    if selected is None and samples:
        selected = min(samples, key=lambda s: (len(s[6]), abs(s[5]) if s[5] is not None else np.inf))
    start, touch, clearance, load, xy, timing, reasons, unload = selected or (
        None, None, None, 0., None, None, ['unload_duration', 'timing_window'], 0)
    success = last is not None and (previous is None or last > previous)
    if success:
        reasons = []
        touch = last
    elif last is not None and 'event_order' not in reasons:
        reasons = [*reasons, 'event_order']
    if not success and termination == 'fall' and landing+round(TOUCHDOWN_WINDOW_S/DT) >= end:
        reasons = [*reasons, 'early_fall']
    if not success and termination in ('physics_error', 'reference_error') and landing+round(TOUCHDOWN_WINDOW_S/DT) >= end:
        reasons = [*reasons, 'invalid_state_or_reference']
    if not success and not reasons:
        # 原判据的时间窗按原始浮点时间比较。
        reasons = ['timing_window']
    observed = None if touch is None else data['foot'][touch, side]
    yaw, slide = None, None
    if touch is not None:
        rotation = data['foot_R'][touch, side]
        reference = data['ref_foot_R'][landing, side]
        delta = np.arctan2(rotation[1, 0], rotation[0, 0])-np.arctan2(reference[1, 0], reference[0, 0])
        yaw = float(np.rad2deg((delta+np.pi)%(2*np.pi)-np.pi))
        slide = float(data['foot_xy_speed'][touch:touch+round(load/DT), side].sum()*DT)
    row = dict(foot=('left', 'right')[side], planned_lift_s=lift*DT, planned_touch_s=landing*DT,
               planned_xyz_m=target.tolist(), actual_lift_s=None if start is None else start*DT,
               actual_touch_s=None if touch is None else touch*DT, actual_xyz_m=None if observed is None else observed.tolist(),
               unload_s=unload*DT, max_clearance_m=clearance, timing_error_s=timing, xy_error_m=xy,
               z_error_m=None if observed is None else float(observed[2]-target[2]), load_s=load,
               yaw_error_deg=yaw, contact_force_n=None if touch is None else float(data['force'][touch, side]),
               stance_slide_m=slide, matched=success, reasons=reasons)
    relative = np.arange(-FRAMES_AROUND_EVENT, FRAMES_AROUND_EVENT+1)
    frame = landing+relative
    valid = (frame >= 0) & (frame <= end)
    d = frame[valid]
    window = np.full((len(frame), len(WINDOW_FIELDS)), np.nan, dtype=np.float32)
    window[valid] = np.column_stack((data['foot'][d, side], data['foot_v'][d, side], data['force'][d, side],
                                    data['phase'][d, side], data['planned_contact'][d, side], data['contact'][d, side]))
    return row, window, touch if success else previous


def summarize(data, case, group, env, kin):
    invalid = np.flatnonzero(data['failure'][1:case.steps+1])
    end = int(invalid[0]) if len(invalid) else case.steps
    termination = {1: 'fall', 2: 'physics_error'}.get(int(data['failure'][end+1]), None) if len(invalid) else 'reference_end'
    if not case.finite and not len(invalid):
        termination = 'time_limit'
    planned = planned_events(data['planned_contact'][:case.steps+1])
    standing = bool(data['planned_contact'][case.steps].all()) and data['gait_kind'][case.steps] == 0
    valid_task = len(planned) == 4 and standing if case.finite else len(planned) >= 4
    if case.finite and not valid_task and termination == 'reference_end':
        termination = 'reference_error'
    events, windows, last = [], [], None
    meta = dict(group=group, case=case.name, env=env, episode=1, seed=case.seed, perturb=case.perturb,
                command=case.command, duration_s=case.steps*DT)
    for i, event in enumerate(planned, 1):
        values, window, last = diagnostic(data, end, event, last, termination)
        events.append(meta | dict(event=i) | values)
        windows.append(window)
    successful = [e for e in events if e['matched']]
    failed = [e for e in events if not e['matched']]
    observed = slice(1, end+1)
    support = data['contact'][observed] & data['planned_contact'][observed]
    r, ref = data['foot_R'][observed], data['ref_foot_R'][observed]
    root = data['p'][observed]-data['ref_p'][observed]
    rms = lambda x: float(np.square(x).mean()**.5) if np.size(x) else None
    head = lambda R: np.arctan2(R[..., 1, 0], R[..., 0, 0])
    posture = spatial_with_elbows(data, end, kin)
    upper = data['qd'][max(round(.20/DT), 1):end+1, UPPER]
    arm = data['qd'][max(round(.20/DT), 1):end+1, np.ravel(ARMS)]
    motion = dict(upper_acc=rms(np.diff(upper, axis=0)/DT), upper_jerk=rms(np.diff(upper, n=2, axis=0)/DT**2),
                  arm_hf_power=power_ratio(arm)[0] if len(arm) >= 4 else None)
    stance = _stance_metrics(data, observed, r, ref, support)
    angles = np.abs((head(r)-head(ref)+np.pi)%(2*np.pi)-np.pi)
    limits = (kin.q_lo.numpy(), kin.q_hi.numpy())
    over = np.maximum(limits[0]-data['q'][observed], data['q'][observed]-limits[1]) > 1e-5
    return meta | dict(
        steps=end, survived=end == case.steps, termination=termination,
        complete=end == case.steps and bool(valid_task) and len(successful) == len(planned),
        planned=len(planned), matched=len(successful), first_miss_s=failed[0]['planned_touch_s'] if failed else None,
        recovered_after_first_miss=any(e['matched'] and e['event'] > failed[0]['event'] for e in events) if failed else None,
        failure_reasons=dict(Counter(reason for event in failed for reason in event['reasons'])),
        touchdown_xy_rmse_m=rms([e['xy_error_m'] for e in successful]),
        touchdown_timing_rms_s=rms([e['timing_error_s'] for e in successful]),
        foot_rmse_m=rms(np.linalg.norm(data['foot'][observed]-data['ref_foot'][observed], axis=-1)),
        foot_so3_deg=rms(np.rad2deg(_angle(r, ref))), stance_yaw_deg=rms(np.rad2deg(angles[data['planned_contact'][observed]])),
        plan_load_fraction=float(support.sum()/max(1, data['planned_contact'][observed].sum())),
        root_xy_rmse_m=rms(np.linalg.norm(root[:, :2], axis=-1)), root_z_rmse_m=rms(root[:, 2]),
        root_heading_rmse_deg=rms(np.rad2deg((head(data['R'][observed])-head(data['ref_R'][observed])+np.pi)%(2*np.pi)-np.pi)),
        clamp_ratio=float(data['clamp'][observed].mean()) if end else None,
        over_limit_ratio=float(over.any(-1).mean()) if end else None,
        planned_lifts_s=[float(a*DT) for a, _, _ in planned] if case.steps <= 300 else None,
        planned_touches_s=[float(b*DT) for _, b, _ in planned] if case.steps <= 300 else None,
        end_double_support=bool(data['planned_contact'][case.steps].all()),
        end_gait_kind=int(data['gait_kind'][case.steps]),
    ) | stance | posture | motion, events, windows


def evaluate_batch(paths, cases, root, cpu, *, configuration=config_for, example_name=None, verbose=True,
                   prediction=False, transition_observers=None, trace_observer=None, replanners=None):
    from isaaclab.app import launch_simulation
    from ..kinematics import RobotKinematics
    from roban_motion.m312_rollout import _warmup

    anchor, rows, events, windows, examples = None, [], [], [], {}
    kin = RobotKinematics('cpu')
    for ident, (group, path) in paths.items():
        cfg = configuration(group)
        seed_ck, pars, motion, task = load_source(group, cfg, 'cuda:0', root)
        ck = seed_ck if path is None else torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        if path is not None and (ck['task_contract'] != seed_ck['task_contract'] or ck['group'] != group):
            raise ValueError('冻结评估的检查点不属于本组')
        pi = Policy(task.obs_dim, task.goals.spec.dim, hist=pars.hist, obs_adapter=pars.obs_adapter).cuda().eval()
        pi.load_state_dict(ck['pi'])
        wm = WorldModel(terrain_provider=task.terrain).cuda().eval() if prediction and all(c.finite for c in cases) else None
        if wm is not None:
            wm.load_state_dict(ck['wm'])
        physics = make_m4_sim('cuda:0', pars)
        with launch_simulation(physics, Namespace(device='cuda:0', visualizer=None, headless=True)):
            sim = M4TrackingSim(physics, len(cases), motion, task, eval_mode=True, goals=task.goals)
            _warmup(sim, 'cuda:0')
            observer = transition_observers.get(ident) if transition_observers is not None else None
            replan = replanners.get(ident) if replanners is not None else None
            initial, traces = rollout(sim, motion, task, pi, pars, cpu, cases, wm=wm, observe=observer, replan=replan)
        if anchor is None:
            anchor = initial, {key: traces[key] for key in REFERENCE_KEYS}
        else:
            for x, y in zip(initial, anchor[0], strict=True):
                np.testing.assert_allclose(x, y, atol=1e-7, rtol=0)
            for key in REFERENCE_KEYS:
                np.testing.assert_allclose(traces[key], anchor[1][key], atol=1e-7, rtol=0, err_msg=key)
        for i, case in enumerate(cases):
            data = {key: value[:, i] for key, value in traces.items()}
            row, steps, context = summarize(data, case, ident, i, kin)
            if trace_observer is not None:
                row.update(trace_observer(ident, case, row, steps, data) or {})
            if wm is not None:
                n = int(data['wm16_windows'][0])
                value = float(data['wm16_normalized'][0])
                row.update(wm16_windows=n, wm16_normalized=value if np.isfinite(value) else None)
            rows.append(row)
            events.extend(steps)
            windows.extend(context)
            key = example_name(ident, case) if example_name is not None else (
                ident if case.name == 'F2' and not case.perturb and case.seed in (SELECTION_SEEDS[0], HOLDOUT_SEEDS[0])
                else None)
            if key is not None:
                actual = {k: data[k][:row['steps']+1] for k in ('p', 'R', 'q', 'foot')}
                target = {k: data[k][:case.steps+1] for k in ('ref_p', 'ref_R', 'ref_q', 'ref_foot')}
                examples[key] = actual | target
            if verbose:
                print(f'{ident} {case.name}/{case.seed} {row["matched"]}/{row["planned"]}，{row["termination"]}', flush=True)
        del sim, pi, wm, ck
        torch.cuda.empty_cache()
    return rows, events, windows, examples


def run_suite(paths, batches, root, directory, *, diagnostics=True):
    directory.mkdir(parents=True, exist_ok=True)
    cpu = solver()
    rows, events, windows, examples, audit = [], [], [], {}, []
    for batch in batches:
        with cast_audit(audit):
            result = evaluate_batch(paths, batch, root, cpu)
        rows.extend(result[0])
        events.extend(result[1])
        windows.extend(result[2])
        examples.update(result[3])
        write_results(directory/'trials.csv', rows)
    if diagnostics:
        write_results(directory/'footsteps.csv', [dict(event_id=i) | row for i, row in enumerate(events)])
        save_archive(directory/'diagnostics.npz', dict(window_dt=DT, center_frame=FRAMES_AROUND_EVENT,
                      window_fields=WINDOW_FIELDS, warp_cast=audit),
                     dict(windows=np.stack(windows)) | {f'{name}_{key}': v for name, trace in examples.items()
                                                      for key, v in trace.items()})
    return rows


def baseline(root, out):
    cases = short_cases(SELECTION_SEEDS, BASELINE_RESET_SEEDS)
    old = legacy_cases()
    long = long_cases(SELECTION_LONG_SEEDS)
    batches = (cases+old[:3], [c for c in long+old[3:] if not c.dynamic], [c for c in long+old[3:] if c.dynamic])
    return run_suite({'C1000': ('a', None), 'B500': ('b', None)}, batches, root, out/'frozen_baseline')


ONLINE_CONTACT = tuple(replace(metric, scale=.015) if metric.name == 'foot_rmse' else metric for metric in CONTACT)
ONLINE_FIELDS = ('complete', 'survived', 'case', 'seed', 'matched', 'planned', 'termination', 'foot_rmse_m',
                 'foot_so3_deg', 'stance_yaw_deg', 'plan_load_fraction', 'root_xy_rmse_m', 'root_z_rmse_m',
                 'root_heading_rmse_deg', 'tilt_rms_deg', 'loaded_normal_angular_speed_rms_rad_s',
                 'loaded_sole_speed_rms_m_s', 'loaded_segment_slide_mean_mm', 'elbow_local_rmse_m',
                 'hand_local_rmse_m', 'upper_arm_world_deg_rms', 'forearm_world_deg_rms',
                 'upper_acc', 'upper_jerk', 'arm_hf_power', 'over_limit_ratio', 'clamp_ratio')


def for_selection(rows):
    return [{name: r.get(name) for name in ONLINE_FIELDS} for r in rows]


def clip_table(rows):
    result = {}
    for name in dict.fromkeys(r['case'] for r in rows):
        group = [r for r in rows if r['case'] == name]

        def mean(key):
            values = [r[key] for r in group]
            return np.mean(values, axis=0).tolist() if None not in values else None

        posture = dict(tilt_rms_deg=mean('tilt_rms_deg'), upper_arm_world_deg_rms=mean('upper_arm_world_deg_rms'),
                       forearm_world_deg_rms=mean('forearm_world_deg_rms'))
        stance = dict(plan_load_fraction=mean('plan_load_fraction'), all=dict(so3_rms_deg=mean('foot_so3_deg')),
                      planned_stance=dict(yaw_rms_deg=mean('stance_yaw_deg')),
                      support=dict(omega=dict(rms=mean('loaded_normal_angular_speed_rms_rad_s')),
                                   speed=dict(rms=mean('loaded_sole_speed_rms_m_s')),
                                   segment_mean=dict(distance_mm=mean('loaded_segment_slide_mean_mm'))))
        kpts = {p: dict(local_rmse_m=mean(f'{p}_local_rmse_m')) for p in ('hand', 'elbow')}
        result[name] = dict(
            complete=sum(r['complete'] for r in group), survives=sum(r['survived'] for r in group), attempts=len(group),
            observed=dict(foot_position_rmse_m=mean('foot_rmse_m'), root_xy_rmse_m=mean('root_xy_rmse_m'),
                          body=dict(root_z_rmse_m=mean('root_z_rmse_m'), root_heading_rmse_deg=mean('root_heading_rmse_deg')),
                          posture=dict(all=posture), stance=stance, keypoints=kpts, arm_hf_power=mean('arm_hf_power'),
                          upper_smoothness=dict(after_startup=dict(acceleration_rms_rad_s2=mean('upper_acc'),
                                                                  jerk_rms_rad_s3=mean('upper_jerk'))),
                          control=dict(angle_over_limit_frame_ratio=mean('over_limit_ratio'), clamp_ratio=mean('clamp_ratio'))))
    return result


def candidate_score(record, *, view=SELECT_WEIGHTS):
    nominal = clip_table(record['short'])
    perturb = clip_table(record['perturb']) if 'perturb' in record else None
    quality = score(nominal, perturb, weights=view, contact_terms=ONLINE_CONTACT)
    short = score(nominal, weights=view, contact_terms=ONLINE_CONTACT).outcomes
    fixed = [r for r in record.get('long', []) if 'dynamic' not in r['case']]
    fixed_rates = [r['matched']/r['planned'] for r in fixed if r['planned']]
    long = (sum(r['matched'] for r in fixed)/sum(r['planned'] for r in fixed), min(fixed_rates)) if fixed_rates else (-1., -1.)
    errors = (quality.accepted_contact, quality.accepted_body, -quality.total if quality.total is not None else -np.inf)
    order = (*short, *long, *(quality.outcomes[i] for i in (2, 3, 6, 7) if perturb is not None), *errors)
    return order, quality


def epoch_paths(root, group, iteration):
    return {'C1000': ('a', None), group: (group, root/GROUPS[group]/'checkpoints'/f'iter_{iteration:04d}.pt')}


def periodic(out, root, group, iteration, *, last=False):
    from .m60_training import link_checkpoint, write_json

    directory = out/GROUPS[group]
    dest = directory/'evaluation.json'
    info = json.loads(dest.read_text()) if dest.is_file() else dict(milestones={}, cycles={})
    records = info['milestones']
    cpu = solver()
    label = str(iteration)
    if label not in records:
        rows, _, _, _ = evaluate_batch(epoch_paths(out, group, iteration), short_cases(SELECTION_SEEDS), root, cpu)
        records[label] = dict(short=for_selection([r for r in rows if r['group'] == group]))
        write_json(dest, info)
    full = last or iteration % 500 == 0
    if full and label not in info['cycles']:
        nominal = {key: dict(nominal=clip_table(row['short'])) for key, row in records.items()}
        candidates = eligible_iterations(nominal, iteration, expected_attempts=dict.fromkeys(('F1', 'F2', 'F3'), 3))
        best_short = int(max(records, key=lambda k: candidate_score(records[k])[0][:4]))
        candidates = sorted(set(candidates) | {best_short})
        for candidate in candidates:
            row = records[str(candidate)]
            if 'long' not in row:
                batches = (short_cases((), SELECTION_RESET_SEEDS),
                           [c for c in long_cases(SELECTION_LONG_SEEDS[:1]) if not c.dynamic],
                           [c for c in long_cases(SELECTION_LONG_SEEDS[:1]) if c.dynamic])
                rows = []
                for batch in batches:
                    scores, _, _, _ = evaluate_batch(epoch_paths(out, group, candidate), batch, root, cpu)
                    rows.append(for_selection([r for r in scores if r['group'] == group]))
                row['perturb'] = rows[0]
                row['long'] = rows[1]+rows[2]
                write_json(dest, info)
        eligible = {key: r for key, r in records.items() if 'long' in r}
        best = max(eligible, key=lambda k: candidate_score(eligible[k])[0])
        last_cycle = list(info['cycles'].values())[-1] if info['cycles'] else None
        order, scores = candidate_score(eligible[best])
        previous = tuple(x if x is not None else -np.inf for x in last_cycle['order']) if last_cycle else None
        passed = scores.accepted_contact and scores.accepted_body
        stagnant = (last_cycle['stagnant']+1 if last_cycle is not None and order <= previous and passed else 0)
        ongoing = records[label]
        severe = (sum(r['survived'] for r in ongoing['short']) <= 7
                  or any(r['termination'] in ('physics_error', 'reference_error') for r in ongoing['short']+ongoing['long']))
        if last_cycle:
            prior = records[str(last_cycle['best'])]
            current_fixed = candidate_score(ongoing)[0][4]
            prior_fixed = candidate_score(prior)[0][4]
            current_foot = candidate_score(ongoing)[1].metrics['foot_rmse']['value']
            prior_foot = candidate_score(prior)[1].metrics['foot_rmse']['value']
            severe |= (current_fixed < prior_fixed-.15 and current_foot is not None and prior_foot is not None
                       and current_foot > 1.25*prior_foot)
        info['cycles'][label] = dict(best=int(best), order=[x if np.isfinite(x) else None for x in order],
                                     stagnant=stagnant, stop=stagnant >= 3 or severe,
                                     severe=severe, candidates=candidates, score=asdict(scores))
    pool = {key: row for key, row in records.items() if 'long' in row} or records
    views = dict(best_contact=CONTACT_STABILITY, best_composite=SELECT_WEIGHTS, best_posture=POSE_BALANCED)
    aliases = {name: max(pool, key=lambda k: candidate_score(pool[k], view=weights)[0])
               for name, weights in views.items()}
    aliases['best_task'] = max(pool, key=lambda k: candidate_score(pool[k])[0][:-3])
    for name, key in aliases.items():
        link_checkpoint(directory/'checkpoints'/f'iter_{int(key):04d}.pt', directory/'checkpoints'/f'{name}.pt')
    info['aliases'] = {name: int(key) for name, key in aliases.items()}
    write_json(dest, info)
    return info['cycles'].get(label)


def final(out, root):
    from .m51_evaluation import evaluate_cases
    from .m52_evaluation import compare_summary
    from .m53_metrics import measure_keypoints
    from .m60_training import write_json

    directory = out/'final_evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory/'selected.json'
    if lock.is_file():
        selected = json.loads(lock.read_text())
    else:
        selected = {}
        for group, folder in GROUPS.items():
            directory_group = out/folder
            marker = directory_group/'train.exitcode'
            if not marker.is_file() or marker.read_text().strip() != '0':
                raise ValueError(f'M6.0-{group.upper()} 尚无训练完成标记')
            records = json.loads((directory_group/'evaluation.json').read_text())['milestones']
            pool = {key: row for key, row in records.items() if 'long' in row}
            if not pool:
                raise ValueError('最终锁定至少需要完成短段与固定长段的候选')
            start = int(max(pool, key=lambda k: candidate_score(pool[k])[0]))
            selected[group] = dict(iteration=start, checkpoint=str(directory_group/'checkpoints'/f'iter_{start:04d}.pt'))
        write_json(lock, selected)
    paths = {key: (key, Path(value['checkpoint'])) for key, value in selected.items()}
    frozen = {'C1000': ('a', None), 'B500': ('b', None)}
    cases = long_cases(HOLDOUT_LONG_SEEDS, extra=True)
    # 正常长段的种子不改变复位，另用同一组留出种子施加全幅扰动。
    cases += [replace(case, perturb=True) for case in cases]
    batches = (short_cases(HOLDOUT_SEEDS, HOLDOUT_RESET_SEEDS), short_cases(HOLDOUT_SEEDS, HOLDOUT_RESET_SEEDS, unseen=True),
               *[[c for c in cases if c.name == name] for name in dict.fromkeys(c.name for c in cases)])
    if not (directory/'diagnostics.npz').exists():
        run_suite(paths | frozen, batches, root, directory)
    offline = directory/'offline_regression.json'
    offline_rows = json.loads(offline.read_text()) if offline.is_file() else {}
    offline_paths = {key: path for key, (_, path) in paths.items()}
    offline_paths.update({key: REPO/config_for(group)['source'] for key, (group, _) in frozen.items()})
    opt = Namespace(out=directory, reference_root=root, library=MANIFEST)
    for split in ('train', 'heldout'):
        if all(split in offline_rows.get(key, {}) for key in offline_paths):
            continue
        resets = {}
        for key, path in offline_paths.items():
            cases = {}
            evaluate_cases(opt, path, cases, split=split, seeds=(*HOLDOUT_SEEDS, *HOLDOUT_RESET_SEEDS),
                           nominal_seeds=HOLDOUT_SEEDS, resets=resets, measure=measure_keypoints)
            offline_rows.setdefault(key, {})[split] = dict(nominal=compare_summary(cases, HOLDOUT_SEEDS),
                                                            perturb=compare_summary(cases, HOLDOUT_RESET_SEEDS), trials=cases)
        write_json(offline, offline_rows)


def render(out, root=REFERENCE_ROOT):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from ..kinematics import RobotKinematics
    from ..rotations import mat_to_quat
    from .m410_visuals import render_video
    from .m50_reference import load_clip

    directory = out/'final_evaluation'
    with np.load(directory/'diagnostics.npz', allow_pickle=False) as package:
        fields = ('p', 'R', 'q', 'foot', 'ref_p', 'ref_R', 'ref_q', 'ref_foot')
        groups = {group: {key: package[f'{group}_{key}'] for key in fields} for group in GROUPS}
    def f2_rows(filename):
        with (directory/filename).open() as stream:
            return [r for r in csv.DictReader(stream)
                    if r['case'] == 'F2' and int(r['seed']) == HOLDOUT_SEEDS[0] and r['perturb'] == 'False']

    trial = {r['group']: r for r in f2_rows('trials.csv')}
    events = {g: [r for r in f2_rows('footsteps.csv') if r['group'] == g] for g in GROUPS}
    target = events['a']
    plan = dict(targets=np.array([ast.literal_eval(r['planned_xyz_m']) for r in target]),
                touch=np.array([float(r['planned_touch_s']) for r in target]),
                sides=np.array([int(r['foot'] == 'right') for r in target]))
    kin = RobotKinematics('cpu')
    item = next(e for e in read_manifest()['train'] if e['clip_id'] == 'F2')
    clip = load_clip(item, kin, 'cpu', root, 'train')

    def pose(p, rotation, q):
        return np.concatenate((p, mat_to_quat(torch.as_tensor(rotation)).numpy(), np.zeros_like(p), np.zeros_like(p), q), -1)

    def panels(names, *_):
        anchor = groups['a']
        result = [dict(state=pose(anchor['ref_p'], anchor['ref_R'], anchor['ref_q']), feet=anchor['ref_foot'],
                       title='M3.13-R2 Reference', row=None) | plan]
        for key, x in groups.items():
            feature = trial[key]
            size = len(x['q'])
            arm_error = x['q'][:, np.ravel(ARMS)]-x['ref_q'][:size, np.ravel(ARMS)]
            row = dict(steps=int(feature['steps']), termination=feature['termination'],
                       foot_position_rmse_m=float(feature['foot_rmse_m'] or 'nan'),
                       root_xy_rmse_m=float(feature['root_xy_rmse_m'] or 'nan'),
                       whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(arm_error).mean()))),
                       footsteps=[dict(actual_touchdown_s=float(event['actual_touch_s']) if event['matched'] == 'True' else None)
                                  for event in events[key]])
            panel = dict(state=pose(x['p'], x['R'], x['q']), feet=x['foot'], title=f'M6.0-{key.upper()}', row=row)
            if not feature['foot_rmse_m']:
                panel['caption'] = '无有效控制步'
            result.append(panel | plan)
        return result

    names = ('reference', 'a', 'b')
    sections = [(label, HOLDOUT_SEEDS[0], names, angle) for label, angle in (('正面', 180), ('侧面', 90))]
    render_video({}, {}, clip, directory/'F2_online.mp4', sections=sections, panels_from=panels, panel_clock=True)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
    for key, values in groups.items():
        size = len(values['p'])
        time = np.arange(size)*DT
        errors = (np.linalg.norm(values['p'][:, :2]-values['ref_p'][:size, :2], axis=-1),
                  values['p'][:, 2]-values['ref_p'][:size, 2],
                  *np.linalg.norm(values['foot']-values['ref_foot'][:size], axis=-1).T)
        for ax, z, title in zip(axes.flat, errors, ('Root XY', 'Root Z', 'Left sole', 'Right sole'), strict=True):
            ax.plot(time, 1000*z, label=f'M6.0-{key.upper()}')
            ax.set(title=title, xlabel='s', ylabel='mm')
            ax.grid(alpha=.25)
    axes[0, 0].legend()
    fig.savefig(directory/'F2_online.pdf')
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'periodic', 'evaluate', 'render'))
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument('--iteration', type=int)
    parser.add_argument('--last', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == 'baseline':
        baseline(args.reference_root, args.out)
    elif args.mode == 'periodic':
        periodic(args.out, args.reference_root, args.group, args.iteration, last=args.last)
    elif args.mode == 'evaluate':
        final(args.out, args.reference_root)
    else:
        render(args.out, args.reference_root)


if __name__ == '__main__':
    main()
