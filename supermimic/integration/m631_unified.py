"""M6.3.1 冻结协议补评、独立新种子配对和统一权重选择。"""

from argparse import Namespace
from ast import literal_eval
from collections import Counter
import csv
import json
from time import perf_counter

import numpy as np
import torch

from ..kinematics import RobotKinematics
from ..motion import CONTROL_DT as DT
from ..networks import Policy
from .m4_task import M4TrackingSim, make_m4_sim
from .m48_evaluation import load_archive, save_archive
from .m52_online import write_results
from .m60_evaluation import Case, REFERENCE_KEYS, rollout, short_cases, summarize
from .m60_task import FiniteGenerator, load_source, solver
from .m60_training import write_json
from .m621_evaluation import phase_summary
from .m622_dynamic import ScriptTrace, serialized
from .m622_evaluation import switch_metrics
from .m622_task import config_for as evaluation_config
from .m63_evaluation import final_cases, motion_details, protocol
from .m63_reference import course, finite_case
from .m631_reference import dynamic_cases


CANDIDATES = {'J2500': 'best_multidirectional.pt', 'J4500': 'best_dynamic.pt', 'J6000': 'last.pt'}
NEW_SEEDS = ((164111, False), (164119, True), (164131, True))
FILES = ('trials', 'footsteps', 'commands')
PREVIEW = dict(forward='F1', turning_left='turning_120s_1', turning_right='turning_120s_-1',
               spin_left='spin_120s_1', spin_right='spin_120s_-1', dynamic='dynamic_0_60s')
PREVIEW_TICKS = round(30/DT)


def holdout(cfg):
    suites = {name: [] for name in ('forward', 'turning', 'spin', 'dynamic')}
    for seed, perturb in NEW_SEEDS:
        suites['forward'].extend(short_cases((), (seed,))[:1] if perturb else short_cases((seed,))[:1])
        suites['forward'].append(finite_case('forward_low_frequency', (.19, 5/6, 0.), seed, perturb))
        for mode, name in enumerate(('turning', 'spin'), 1):
            for sign in (1, -1):
                cmd = course(mode, cfg, .64, .67, 1., sign)
                suites[name].append(Case(f'{name}_120s_{sign}', cmd, round(120/DT), seed, 0, perturb))
    for seconds in (60, 120):
        suites['dynamic'].extend(dynamic_cases(cfg, NEW_SEEDS, seconds))
    return suites


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def event_key(row, field):
    return row['suite'], row['case'], int(row['seed']), int(row[field])


def compare_frozen(old, payload):
    # 冻结结果来自原批次，按用例逐项核对计划步和改令版本。
    for field, key, numeric, exact in (
        ('footsteps', 'event', 'planned_xyz_m', ('foot', 'planned_lift_s', 'planned_touch_s')),
        ('commands', 'requested_tick', 'request', ('kind', 'effective_tick', 'version')),
    ):
        indexed = {event_key(r, key): r for r in old[field] if r['group'] == 'M63'}
        expected = [r for r in old['trials'] if r['group'] == 'M63']
        expected = {(r['suite'], r['case'], int(r['seed'])): int(r['planned']) for r in expected}
        for item in payload[field]:
            anchor = indexed[event_key(item, key)]
            if any(str(item[k]) != anchor[k] for k in exact):
                raise ValueError(f'冻结 {field} 的计划与原试次不同：{event_key(item, key)}')
            np.testing.assert_allclose(item[numeric], literal_eval(anchor[numeric]), atol=1e-6, rtol=0,
                                       err_msg=str(event_key(item, key)))
        if field == 'footsteps' and any(
                r['planned'] != expected[(r['suite'], r['case'], r['seed'])] for r in payload['trials']):
            raise ValueError('冻结试次的计划落脚数量发生变化')


def paired_batch(entries, paths, root, cpu, *, capture, generator_type=FiniteGenerator, preview_limits=None):
    from isaaclab.app import launch_simulation
    from roban_motion.m312_rollout import _warmup

    first, pars, motion, task = load_source('online', evaluation_config(), 'cuda:0', root)
    names = list(paths)
    cases = [case for _, case in entries]
    width = len(cases)
    policies = []
    for name, path in paths.items():
        saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        contracts = ('task_contract', 'goal_contract', 'physical_contract', 'policy_contract')
        if saved['group'] != 'online' or saved['progress']['joint'] != int(name[1:]) or any(
                saved.get(k) != first.get(k) for k in contracts):
            raise ValueError(f'检查点的轮次或评估契约不符：{path}')
        actor = Policy(task.obs_dim, task.goals.spec.dim, hist=pars.hist, obs_adapter=pars.obs_adapter).cuda().eval()
        actor.load_state_dict(saved['pi'])
        policies.append(actor)
    del saved, first

    def policy(hist, goal):
        # 各权重有独立 Actor，物理世界同一 CUDA 图并行推进。
        return torch.cat([actor(h, g) for actor, h, g in zip(
            policies, hist.split(width), goal.split(width), strict=True)])

    expanded = cases*len(names)
    scripts = ScriptTrace(expanded)
    physics = make_m4_sim('cuda:0', pars)
    with launch_simulation(physics, Namespace(device='cuda:0', visualizer=None, headless=True)):
        sim = M4TrackingSim(physics, len(expanded), motion, task, eval_mode=True, goals=task.goals)
        _warmup(sim, 'cuda:0')
        initial, traces = rollout(sim, motion, task, policy, pars, cpu, expanded, replan=scripts,
                                  generator_type=generator_type)
    scripts.verify_finished()
    for offset in range(width, len(expanded), width):
        for x in initial:
            np.testing.assert_allclose(x[:width], x[offset:offset+width], atol=1e-7, rtol=0)
        for key in REFERENCE_KEYS:
            x = traces[key]
            np.testing.assert_allclose(x[:, :width], x[:, offset:offset+width], atol=1e-7, rtol=0, err_msg=key)

    kin = RobotKinematics('cpu')
    payload = {key: [] for key in FILES}
    preview = {}
    if preview_limits is None:
        preview_limits = {(NEW_SEEDS[0][0], name): (label, None if label in ('forward', 'dynamic') else PREVIEW_TICKS)
                          for label, name in PREVIEW.items()}
    for slot, case in enumerate(expanded):
        group = names[slot//width]
        env = slot % width
        suite = entries[env][0]
        data = {key: value[:case.steps+1, slot] for key, value in traces.items()}
        row, events, _ = summarize(data, case, group, env, kin)
        record = dict(suite=suite, **row)
        record.update(phase_summary(group, case, row, events, data), **motion_details(group, case, row, events, data))
        payload['trials'].append(record)
        payload['footsteps'].extend(dict(suite=suite, **event) for event in events)
        meta = {key: record[key] for key in ('suite', 'group', 'case', 'seed', 'perturb', 'env')}
        changes = scripts.records[slot]
        for j, entry in enumerate(changes):
            boundary = changes[j+1]['effective_tick'] if j+1<len(changes) else case.steps+1
            payload['commands'].append(meta | switch_metrics(entry, data, row, events, boundary))
        sample = preview_limits.get((case.seed, case.name))
        if capture and sample:
            label, limit = sample
            limit = case.steps if limit is None else min(case.steps, limit)
            for key in ('p', 'R', 'q', 'foot'):
                preview[f'{group}_{label}_{key}'] = data[key][:min(limit, row['steps'])+1].copy()
                if group == names[0]:
                    preview[f'ref_{label}_{key}'] = data['ref_'+key][:limit+1].copy()
    del sim, traces
    torch.cuda.empty_cache()
    return payload, preview


def verify_jobs(lock, results, todo):
    for k in FILES:
        actual = Counter(r['batch'] for r in results[k])
        expected = Counter({name: entry[k] for name, entry in lock['batches'].items() if entry[k]})
        if actual != expected:
            raise ValueError(f'补评恢复时 {k} 行数与已完成批次不一致')
    if not lock['batches'].keys() <= todo.keys():
        raise ValueError('补评批次与当前协议不同')


def evaluate(out, root, cfg):
    dest = out/'unified_evaluation'
    dest.mkdir(parents=True, exist_ok=True)
    history = out/'final_evaluation'
    state = json.loads((out/'preflight.json').read_text())
    marker = out/'online_multidirectional'/'train.exitcode'
    if marker.read_text().strip() != '0' or state['protocol'] != protocol(cfg):
        raise ValueError('训练状态或冻结评估协议不匹配')
    historical_lock = json.loads((history/'selected.json').read_text())
    if historical_lock['iteration'] != 2500 or len(historical_lock['batches']) != 13:
        raise ValueError('缺少完整的 J2500 冻结结果')
    old = {key: read_rows(history/f'{key}.csv') for key in FILES}
    ckpts = out/'online_multidirectional'/'checkpoints'
    paths = {key: ckpts/value for key, value in CANDIDATES.items()}
    fresh = holdout(cfg)
    frozen = final_cases(cfg)
    lock_path = dest/'selection.json'
    manifest = dict(fresh={k: [serialized(c) for c in v] for k, v in fresh.items()},
                    checkpoints=CANDIDATES, generator=state['revision']['commit'])
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else dict(manifest, batches={})
    if any(lock.get(k) != v for k, v in manifest.items()):
        raise ValueError('新种子协议、评估权重或生成器发生变化')
    todo = {}
    for cohort, suites in (('frozen', frozen), ('new', fresh)):
        for finite in (True, False):
            tag = f'{cohort}_{"short" if finite else "long"}'
            todo[tag] = [(suite, case) for suite, seq in suites.items() for case in seq if case.finite == finite]
    results = {k: [r for r in read_rows(dest/f'{k}.csv') if r['batch'] in lock['batches']] for k in FILES}
    verify_jobs(lock, results, todo)
    write_json(lock_path, lock)
    archive = dest/'gait_preview.npz'
    cpu = solver()
    for tag, entries in todo.items():
        if tag in lock['batches']:
            continue
        start = perf_counter()
        capture = tag.startswith('new')
        weights = paths if capture else {k: paths[k] for k in ('J4500', 'J6000')}
        print(f'{tag} 开始，{len(weights)} 组共 {len(entries)*len(weights)} 个 CUDA 环境', flush=True)
        payload, preview = paired_batch(entries, weights, root, cpu, capture=capture)
        if not capture:
            compare_frozen(old, payload)
        for key, rows in payload.items():
            results[key].extend(dict(batch=tag, cohort='new' if capture else 'frozen', **r) for r in rows)
            if rows:
                write_results(dest/f'{key}.csv', results[key])
        if preview:
            _, stored = load_archive(archive)
            save_archive(archive, dict(seed=NEW_SEEDS[0][0], examples=PREVIEW), stored | preview)
        lock['batches'][tag] = {k: len(v) for k, v in payload.items()}
        write_json(lock_path, lock)
        print(f'{tag} 完成，{len(payload["trials"])} 个试次，耗时 {perf_counter()-start:.1f}s', flush=True)
