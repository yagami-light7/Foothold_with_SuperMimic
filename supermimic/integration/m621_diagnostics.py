"""冻结真实状态和控制输入，配对诊断 WM 及难例落脚。"""

import ast
import csv
from collections import Counter
from math import isfinite
from time import perf_counter

import numpy as np
import torch

from roban_motion.m313_reward import make_task

from ..mdp import flatten_state, normalize_xi, unflatten_state
from ..motion import CONTROL_DT as DT
from ..networks import WorldModel
from ..roban import JOINT_NAMES
from .m48_evaluation import load_archive, save_archive
from .m50_reference import REPO
from .m60_evaluation import CONTACT_FORCE_N, evaluate_batch, short_cases
from .m60_task import FUTURE, OnlineTicket, load_source
from .m60_training import DEVICE, state_error_floor, update_info
from .m61_evaluation import GRID_CELLS, GRID_NORMAL, GRID_PERTURB, LONG_SEEDS, continuous_long, finite_cases
from .m621_task import config_for


A1750 = REPO/config_for()['source']
M61_750 = REPO/'outputs/m6_1/online_continuous/checkpoints/iter_0750.pt'
HORIZONS = (1, 4, 8, 16)
WIDTH = HORIZONS[-1]


class Capture:
    def __init__(self, *, fixed=False):
        self.fixed = fixed
        self.rows = []
        self.refs = []

    def __call__(self, tick, ticket, sim, task, before, after, action, target):
        s, s1 = flatten_state(before), flatten_state(after)
        row = dict(s=s, s1=s1, a=action, pd=target)
        if self.fixed:
            previous = sim.a_prev.clone()
            context, fields = sim.action_context(target, previous)
            reward = task.reward(unflatten_state(s1), ticket.first+1, action, previous, command=ticket,
                                 ep_step=ticket.first+1, **context)
            row.update(a_prev=previous, a_prev2=fields['a_prev2'], a_exec=fields['a_exec'],
                       xi=normalize_xi(sim.xi).clone(), reward=reward)
            if tick % WIDTH == 0:
                offsets = torch.arange(FUTURE+1, device=s.device)
                kept = torch.minimum(ticket.first[:, None]+offsets, ticket.limit[:, None])
                ref = ticket.reader(ticket, kept, ticket.offsets(kept)).clone()
                self.refs.append((ref, ticket.limit.clone(), ticket.velocity_at_start_zero.clone()))
        self.rows.append(row)

    def data(self):
        return {key: torch.stack([r[key] for r in self.rows]).cpu().numpy() for key in self.rows[0]}

    def windows(self, trials, cases, arrays):
        samples, labels = [], []
        for env, case in enumerate(cases):
            row = trials[env]
            for t in range(0, row['steps']-WIDTH+1, WIDTH):
                reference, limit, zero = self.refs[t//WIDTH]
                values = {key: a[t:t+WIDTH, env] for key, a in arrays.items() if key in
                          ('s', 's1', 'a', 'pd', 'a_prev', 'a_prev2', 'a_exec', 'xi', 'reward')}
                samples.append(values | dict(ref=reference[env].cpu().numpy(), limit=int(limit[env]),
                                              zero=bool(zero[env]), first=t))
                labels.append(dict(case=case.name, seed=case.seed, perturb=case.perturb, tick=t,
                                   steady=not case.finite and t*DT >= 2.))
        return samples, labels


@torch.no_grad()
def fixed_predictions(out, wm, task, *, archive='wm_diagnostic.npz', cohorts=None):
    meta, data = load_archive(out/archive)
    if not meta or not len(data.get('s', ())):
        raise RuntimeError('固定 WM 诊断集不存在或为空')
    device = task.default_q.device
    scale = torch.as_tensor(data['scale'], device=device)

    def sole(state):
        p, r, *_ = task.kin.forward(*state)
        idx = task.motion.foot_indices
        return p[:, idx]+(r[:, idx]@task.motion.sole_offsets[..., None]).squeeze(-1)

    errors = {f'step{h}': [] for h in HORIZONS}
    for begin in range(0, len(data['s']), 64):
        x = {k: torch.as_tensor(v[begin:begin+64], device=device) for k, v in data.items() if k != 'scale'}
        state = unflatten_state(x['s'][:, 0])
        ids = torch.arange(len(x['s']), device=device)

        def read(_, ticks, offsets):
            return x['ref'][ids[:, None], offsets]

        ticket = OnlineTicket(ids, x['first'], torch.ones_like(ids), ids, torch.ones_like(ids, dtype=torch.bool),
                              x['limit'], None, read, x['zero'])
        for i in range(WIDTH):
            state = wm.step(state, x['a_exec'][:, i], x['xi'][:, i])
            if i+1 not in HORIZONS:
                continue
            real = unflatten_state(x['s1'][:, i])
            f = x['first']+i+1
            prediction = task.reward(state, f, x['a'][:, i], x['a_prev'][:, i], command=ticket,
                                     ep_step=f, a_prev2=x['a_prev2'][:, i], pd_target=x['pd'][:, i])
            relative = state[1].transpose(-2, -1)@real[1]
            angle = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1)-1)*.5).clamp(-1, 1).acos().rad2deg()
            values = ((wm.state_error(state, real)/scale).square().mean(-1),
                      (state[0]-real[0]).square().sum(-1),
                      (sole(state)-sole(real)).square().sum(-1).mean(-1),
                      angle.square(), (prediction-x['reward'][:, i]).square())
            errors[f'step{i+1}'].append(torch.stack(values, -1).cpu().numpy())
    keys = ('normalized', 'root_m', 'foot_m', 'root_orientation_deg', 'reward_gap')
    values = {k: np.concatenate(v) for k, v in errors.items()}
    labels = meta['windows']
    groups = dict(all=np.ones(len(labels), dtype=bool))
    if cohorts is None:
        groups.update(short=np.array([r['case'] != 'L_G06_30' for r in labels]),
                      long_steady=np.array([r['steady'] for r in labels]),
                      G06=np.array([r['case'] == 'L_G06_30' for r in labels]),
                      G20=np.array([r['case'] == 'G20' for r in labels]),
                      nominal=np.array([not r['perturb'] for r in labels]),
                      perturbed=np.array([r['perturb'] for r in labels]))
    else:
        groups.update(cohorts(labels))
    if not all(x.any() for x in groups.values()):
        raise RuntimeError('固定 WM 诊断集缺少一种预定工况')
    stats = {group: dict(windows=int(mask.sum())) | {
        h: dict(zip(keys, [float(e)**.5 for e in a[mask].mean(0)], strict=True))
        for h, a in values.items()} for group, mask in groups.items()}
    if not all(isfinite(v) for g in stats.values() for h in errors for v in g[h].values()):
        raise FloatingPointError('固定真实窗口的 WM 诊断出现非有限值')
    return stats.pop('all') | dict(by_case=stats)


def historical_events():
    source = REPO/'outputs/m6_1/final_evaluation'
    with (source/'footsteps.csv').open(newline='') as stream:
        events = [r for r in csv.DictReader(stream) if r['case'] in ('G20', 'L_G06_30')]
    with (source/'trials.csv').open(newline='') as stream:
        trials = [r for r in csv.DictReader(stream) if r['case'] in ('G20', 'L_G06_30')]
    result = {}
    for group in ('A1750', 'M61'):
        items = {}
        for case in ('G20', 'L_G06_30'):
            e = [r for r in events if r['group'] == group and r['case'] == case]
            t = [r for r in trials if r['group'] == group and r['case'] == case]
            if not e or not t:
                raise RuntimeError(f'缺少历史逐落脚证据 {group} {case}')
            failures = [r for r in e if r['matched'] == 'False']
            items[case] = dict(trials=len(t), complete=sum(r['complete'] == 'True' for r in t),
                               matched=len(e)-len(failures), planned=len(e),
                               reasons=dict(Counter(k for r in failures for k in ast.literal_eval(r['reasons']))),
                               foot_mm=float(np.mean([float(r['foot_rmse_m']) for r in t]))*1000,
                               jerk_rad_s3=float(np.mean([float(r['upper_jerk']) for r in t])))
        result[group] = items
    return result


def event_context(data, arrays, row, events):
    details = []
    env = row['env']
    select = [e for e in events if (e['event'] == 4 if row['case'] == 'G20' else not e['matched'])]
    for event in select:
        side = 0 if event['foot'] == 'left' else 1
        planned = round(event['planned_touch_s']/DT)
        near = slice(max(1, planned-10), min(row['steps'], planned+10)+1)
        actual = event['actual_touch_s']
        at = round(actual/DT) if actual is not None else planned
        index = min(at, row['steps'])
        s = unflatten_state(torch.from_numpy(arrays['s1'][max(index-1, 0), env]))
        root_error = data['p'][index]-data['ref_p'][index]
        start = max(near.start-1, 0)
        stop = min(near.stop, len(arrays['a']))
        raw, target, speed = arrays['a'][start:stop, env], arrays['pd'][start:stop, env], data['qd'][near]
        def step_change(x):
            changes = np.abs(np.diff(x, axis=0))
            if not len(changes):
                return 0., None
            jump = changes.max(axis=0)
            joint = int(jump.argmax())
            return float(jump[joint]), JOINT_NAMES[joint]

        raw_delta, raw_joint = step_change(raw)
        pd_delta, pd_joint = step_change(target)
        details.append({k: event[k] for k in ('event', 'foot', 'planned_touch_s', 'actual_touch_s',
                        'max_clearance_m', 'timing_error_s', 'xy_error_m', 'load_s', 'matched', 'reasons')} |
                       dict(contact_force_n=data['force'][index:min(index+5, row['steps']+1), side].tolist(),
                            sole_z_mm=float(data['foot'][index, side, 2]*1000),
                            reference_sole_z_mm=float(data['ref_foot'][index, side, 2]*1000),
                            root_error_mm=(root_error*1000).tolist(), root_speed_mps=float(s[2].norm()),
                            root_angular_rate_rad_s=float(s[3].norm()),
                            root_tilt_deg=float(np.rad2deg(np.arccos(np.clip(data['R'][index, 2, 2], -1, 1)))),
                            swing_progress=float(data['phase'][index, side]),
                            joint_speed_peak_rad_s=float(np.abs(speed).max(initial=0.)),
                            raw_action_step_max=raw_delta, raw_action_peak_joint=raw_joint,
                            pd_step_max_rad=pd_delta, pd_peak_joint=pd_joint))
    return details


def diagnostics(out, root, cpu):
    from .m621_evaluation import phase_summary

    at = perf_counter()
    paths = {'A1750': ('online', None), 'M61-750': ('online', M61_750)}
    short = [c for c in short_cases((GRID_NORMAL,), GRID_PERTURB[:1]) if c.name == 'F2']
    short += finite_cases((GRID_CELLS[20],), (GRID_NORMAL,), GRID_PERTURB[:1])
    long = continuous_long((('L_G06_30', GRID_CELLS[6][1], 30),), LONG_SEEDS[1:2], perturb=True)
    arrays, labels, targeted = [], [], []
    for cases in (short, long):
        observers = {name: Capture(fixed=name == 'A1750') for name in paths}
        captured = {}

        def trace(name, case, row, events, data):
            if row['termination'] in ('physics_error', 'reference_error'):
                raise RuntimeError(f'{name} {case.name} 的固定数据出现无效状态或参考')
            if name not in captured:
                captured[name] = observers[name].data()
            details = event_context(data, captured[name], row, events) if case.name != 'F2' else []
            if case.name != 'F2':
                targeted.append({k: row[k] for k in ('group', 'case', 'seed', 'perturb', 'matched', 'planned',
                                'foot_rmse_m', 'upper_jerk', 'plan_load_fraction')} | dict(events=details) |
                                phase_summary(name, case, row, events, data))

        rows, *_ = evaluate_batch(paths, cases, root, cpu, configuration=config_for, verbose=False,
                                  transition_observers=observers, trace_observer=trace)
        windows, info = observers['A1750'].windows(rows[:len(cases)], cases, captured['A1750'])
        arrays.extend(windows)
        labels.extend(info)
        print(f'固定真实轨迹 {cases[0].name}，新增 {len(windows)} 个 16 步窗口', flush=True)
    source, _, _, original = load_source('online', config_for(), DEVICE, root)
    task = make_task(original)
    wm = WorldModel(terrain_provider=task.terrain).cuda().eval()
    wm.load_state_dict(source['wm'])
    scale = torch.maximum(wm.out_norm.std(), state_error_floor(DEVICE)).cpu().numpy()
    archive = {k: np.stack([x[k] for x in arrays]) for k in arrays[0]} | dict(scale=scale)
    save_archive(out/'wm_diagnostic.npz', dict(windows=labels, checkpoints=[str(A1750), str(M61_750)],
                 scale='A1750 out_norm.std 与原 state_error_floor 的逐维较大值', reference_nodes=FUTURE+1, dt=DT,
                 actor='A1750', stride=WIDTH), archive)
    scores, times = {}, {}
    for name, path in (('A1750', A1750), ('M61-750', M61_750)):
        ck = source if name == 'A1750' else torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        wm.load_state_dict(ck['wm'])
        start = perf_counter()
        scores[name] = fixed_predictions(out, wm, task)
        times[name] = perf_counter()-start
    result = dict(wm=scores, wm_seconds=times, seconds=perf_counter()-at,
                  historical=historical_events(), paired_focus=targeted)
    update_info(out/'preflight.json', 'diagnostics', result)
    return result
