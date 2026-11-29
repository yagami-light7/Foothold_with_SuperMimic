"""连续参数基线、训练中选模和锁定后的独立复评。"""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict, replace
import csv
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch

from ..motion import CONTROL_DT as DT
from .m48_evaluation import save_archive
from .m5_selection import (BODY_LIMITS, CONTACT, CONTACT_LIMITS, CONTACT_STABILITY, POSE_BALANCED,
                           SELECT_WEIGHTS, score)
from .m50_reference import MANIFEST, REFERENCE_ROOT, REPO
from .m52_online import write_results
from .m60_evaluation import (FRAMES_AROUND_EVENT, HOLDOUT_RESET_SEEDS, HOLDOUT_SEEDS, WINDOW_FIELDS, Case, cast_audit,
                             clip_table, evaluate_batch, for_selection, long_cases, short_cases)
from .m60_task import ReferenceGenerationError, solver
from .m60_training import link_checkpoint, update_info, write_json
from .m61_sampling import GRID, continuous, schedule
from .m61_task import OUTPUT, RUNS, config_for


SELECTION_NORMAL = 61101
SELECTION_PERTURB = (61111, 61112, 61113)
SELECTION_LONG = 61121
GRID_NORMAL = 62001
GRID_PERTURB = (62011, 62012, 62013)
LONG_SEEDS = (62021, 62022, 62023)
RANDOM_SEED = 62031
HISTORY = ('F1', 'F2', 'F3')
GRID_CELLS = tuple((f'G{i:02d}', g) for i, g in enumerate(GRID))
SELECTION_CELLS = (('K00', GRID[0]), ('H1', GRID[42]), ('H2', GRID[6]), ('K11', GRID[-1]),
                   ('S1', (.145, .91, 0.)), ('S2', (.192, .88, 0.)),
                   ('S3', (.160, 1.073, 0.)), ('S4', (.174, .983, 0.)))
CONTACT_TERMS = tuple(replace(term, scale=.012) if term.name == 'foot_rmse' else term for term in CONTACT)
GATES = (*CONTACT_LIMITS, *BODY_LIMITS, 'load', 'over_limit')
INVALID = ('physics_error', 'reference_error')


def random_cells():
    return [(f'R{i:02d}', command) for i, command in enumerate(continuous(32, RANDOM_SEED).tolist())]


def finite_cases(cells, nominal=(), perturb=()):
    frequencies = torch.tensor([cmd[1] for _, cmd in cells], dtype=torch.float64)
    ends = schedule(frequencies)[-1].tolist()
    return [Case(name, tuple(command), end, seed, 0, biased, True)
            for (name, command), end in zip(cells, ends, strict=True)
            for biased, seeds in ((False, nominal), (True, perturb)) for seed in seeds]


def selection_short(nominal=(), perturb=()):
    return short_cases(nominal, perturb) + finite_cases(SELECTION_CELLS, nominal, perturb)


def continuous_long(specs, seeds, *, perturb=False):
    return [Case(name, tuple(command), round(duration/DT), seed, 0, biased)
            for name, command, duration in specs for seed in seeds
            for biased in ((False, True) if perturb else (False,))]


def selection_long():
    specs = [('L_H1_30', GRID[42], 30), ('L_H2_30', GRID[6], 30), ('L_S4_30', SELECTION_CELLS[-1][1], 30)]
    return long_cases((SELECTION_LONG,))+continuous_long(specs, (SELECTION_LONG,), perturb=True)


def final_long():
    specs = [('L_G00_30', GRID[0], 30), ('L_G06_30', GRID[6], 30), ('L_G42_30', GRID[42], 30),
             ('L_G48_30', GRID[-1], 30), ('L_G24_60', GRID[24], 60), ('L_R00_60', random_cells()[0][1], 60)]
    historical = [c for c in long_cases(LONG_SEEDS, extra=True) if c.name in
                  ('F2_30s', 'F3_60s', 'F3_120s', 'F3_60s_dynamic')]
    return historical+[replace(c, perturb=True) for c in historical]+continuous_long(specs, LONG_SEEDS, perturb=True)


def frozen_batches():
    return (finite_cases(GRID_CELLS, (GRID_NORMAL,), GRID_PERTURB),
            finite_cases(random_cells(), (GRID_NORMAL,), GRID_PERTURB),
            short_cases(HOLDOUT_SEEDS, HOLDOUT_RESET_SEEDS)+
            short_cases(HOLDOUT_SEEDS, HOLDOUT_RESET_SEEDS, unseen=True))


def by_case(cases):
    return [[case for case in cases if case.name == name] for name in dict.fromkeys(c.name for c in cases)]


def protocol():
    data = dict(
        selection=selection_short((SELECTION_NORMAL,), SELECTION_PERTURB),
        selection_long=selection_long(), grid=frozen_batches()[0], random=frozen_batches()[1],
        historical=frozen_batches()[2], long=final_long())
    return dict(**{k: [asdict(c) | dict(command=list(c.command)) for c in cases] for k, cases in data.items()},
                random_parameter_seed=RANDOM_SEED, metrics=dict(foot_mean_m=.012, foot_p95_m=.015,
                complete=.95, matched=.98, category_weights=list(SELECT_WEIGHTS)),
                improvement=dict(task_fraction=.005, normalized_penalty=.01,
                                 min_joint=1000, stagnant_full_cycles=3, degrade_full_cycles=2))


def trial_key(row):
    return row['group'], row['case'], int(row['seed']), row['perturb'] in (True, 'True')


def baseline_complete(out):
    directory = out/'frozen_baseline'
    path = directory/'trials.csv'
    if not path.is_file() or not (directory/'diagnostics.npz').is_file():
        return False
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {('A1750', c.name, c.seed, c.perturb) for split in frozen_batches() for c in split}
    return (len(rows) == len(expected) and {trial_key(r) for r in rows} == expected and
            all(r.get('wm16_windows') for r in rows if r['termination'] not in INVALID))


def demo_cells():
    indices = (0, 6, 24, 42, 48)
    cells = [GRID_CELLS[i] for i in indices]+[random_cells()[0]]
    return dict(cells)


def _trial_batch(paths, cases, root, cpu, *, demos=False, audit=None):
    wanted = demo_cells() if demos else {}

    def keep(ident, case):
        return f'{ident}_{case.name}' if case.name in wanted and not case.perturb and case.seed == GRID_NORMAL else None

    try:
        with cast_audit([] if audit is None else audit):
            return evaluate_batch(paths, cases, root, cpu, configuration=config_for, example_name=keep, verbose=False,
                                  prediction=demos)
    except ReferenceGenerationError as exc:
        reason = str(exc)
    if len(cases) == 1:
        case = cases[0]
        return ([dict(group=g, case=case.name, seed=case.seed, perturb=case.perturb, command=case.command,
                      duration_s=case.steps*DT, steps=0, survived=False, complete=False,
                      planned=4 if case.finite else 0, matched=0,
                      termination='reference_error', generator_failure=reason) for g in paths], [], [], {})
    mid = len(cases)//2
    # 释放失败场景后，再分批隔离失败参数。
    left = _trial_batch(paths, cases[:mid], root, cpu, demos=demos, audit=audit)
    right = _trial_batch(paths, cases[mid:], root, cpu, demos=demos, audit=audit)
    return left[0]+right[0], left[1]+right[1], left[2]+right[2], left[3] | right[3]


def _suite(paths, batches, root, directory, *, demos=False):
    directory.mkdir(parents=True, exist_ok=True)
    cpu = solver()
    rows, events, windows, traces, audit = [], [], [], {}, []
    for index, batch in enumerate(batches, 1):
        observed, steps, context, examples = _trial_batch(paths, batch, root, cpu, demos=demos, audit=audit)
        rows.extend(observed)
        events.extend(steps)
        windows.extend(context)
        traces.update(examples)
        totals = {g: sum(r['complete'] for r in observed if r['group'] == g) for g in paths}
        print(f'第 {index}/{len(batches)} 批，每组 {len(batch)} 试次，完整任务 {totals}', flush=True)
        write_results(directory/'trials.csv', rows)
    write_results(directory/'footsteps.csv', [dict(event_id=i) | row for i, row in enumerate(events)])
    save_archive(directory/'diagnostics.npz', dict(window_dt=DT, center_frame=FRAMES_AROUND_EVENT,
                  window_fields=WINDOW_FIELDS, warp_cast=audit), dict(windows=np.asarray(windows)) |
                 {f'{name}_{field}': x for name, trace in traces.items() for field, x in trace.items()})
    return rows


def baseline(out, root, group='online'):
    locked = out/'preflight.json'
    original = json.loads(locked.read_text()).get('protocol') if locked.is_file() else None
    if original is not None and original != protocol():
        raise ValueError('冻结基线参数与已锁定协议不一致')
    update_info(locked, 'protocol', protocol())
    if not baseline_complete(out):
        _suite({'A1750': ('online', None)}, frozen_batches(), root, out/'frozen_baseline', demos=True)
    with (out/'frozen_baseline/trials.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    invalid = [r['case'] for r in rows if r['termination'] in INVALID]
    update_info(locked, 'baseline', dict(trials=len(rows), invalid=invalid))
    if invalid:
        raise RuntimeError('冻结基线出现无效 Newton 转移或参考，见逐试次记录')
    return 0


def _by_rate(rows, key):
    bins = {}
    for r in rows:
        bins.setdefault(r['case'], []).append(float(r[key]))
    rates = [mean(samples) for samples in bins.values()]
    return (mean(rates), min(rates)) if rates else (-1., -1.)


def decision_score(row, *, weights=SELECT_WEIGHTS):
    observed = row['short']+row.get('perturb', [])
    continuous_rows = [r for r in observed if r['case'] not in HISTORY]
    recovery = [r for r in continuous_rows if r['seed'] in SELECTION_PERTURB]
    history = [r for r in observed if r['case'] in HISTORY]
    fixed = [r for r in row.get('long', []) if 'dynamic' not in r['case']]
    safety = all(r['termination'] not in INVALID for r in observed+fixed)
    tasks = (*_by_rate(continuous_rows, 'complete'), *_by_rate(continuous_rows, 'survived'),
             *_by_rate([r | dict(matched_rate=r['matched']/max(1, r['planned'])) for r in fixed], 'matched_rate'),
             *_by_rate(recovery, 'complete'), *_by_rate(history, 'complete'))
    nominal = clip_table([r for r in observed if r['seed'] == SELECTION_NORMAL])
    quality = score(nominal, weights=weights, contact_terms=CONTACT_TERMS)
    violations = []
    for name in GATES:
        raw = quality.metrics[name]['penalty']
        violations.append(1. if raw is None else max(0., 1.-raw if name == 'load' else raw-1.))
    passed = safety and all(v == 0. for v in violations)
    penalty = -quality.total if quality.total is not None else -float('inf')
    rank = (safety, *tasks, passed, -sum(violations), penalty)
    monitor = (float(safety), *tasks, -sum(violations), penalty)
    return rank, monitor, dict(gate_passed=passed, task_metrics=tasks, score=asdict(quality),
                               gate_violations=dict(zip(GATES, violations, strict=True)))


def material_improvement(current, previous):
    if previous is None:
        return True
    for index, (now, before) in enumerate(zip(current, previous, strict=True)):
        if now == before:
            continue
        tolerance = .01 if index >= len(current)-2 else .005
        if abs(now-before) > tolerance:
            return now > before
    return False


def stopping(cycle, best_monitor, iteration, *, unhealthy=False, numerical=False, fixed_budget=False,
             targets_met=False):
    previous = cycle.get('monitor')
    reference = tuple(float('-inf') if x is None else x for x in previous) if previous is not None else None
    improved = material_improvement(best_monitor, reference)
    stagnant = 0 if improved else cycle.get('stagnant', 0)+1
    degraded = cycle.get('degraded', 0)+1 if unhealthy else 0
    qualified = cycle.get('qualified', 0)+1 if targets_met else 0
    reason = None
    if numerical:
        reason = 'numerical'
    elif degraded >= 2:
        reason = 'degradation'
    elif iteration >= 1000 and stagnant >= 3 and not fixed_budget:
        reason = 'stagnation'
    elif iteration >= 1000 and qualified >= 2 and stagnant >= 1 and not fixed_budget:
        reason = 'targets_met'
    monitor = best_monitor if improved else reference
    return dict(monitor=[float(x) if isfinite(x) else None for x in monitor], stagnant=stagnant,
                degraded=degraded, qualified=qualified, stop=reason is not None, stop_reason=reason)


def periodic(out, root, group, iteration, *, last=False):
    directory = out/RUNS[group]
    path, ledger = directory/'evaluation.json', directory/'checkpoints'
    info = json.loads(path.read_text()) if path.is_file() else dict(milestones={}, cycles={})
    records, cycles = info['milestones'], info['cycles']
    key = str(iteration)
    cpu = solver()

    def evaluate(number, cases):
        checkpoint = ledger/f'iter_{int(number):04d}.pt'
        rows, *_ = _trial_batch({'candidate': (group, checkpoint)}, cases, root, cpu)
        return for_selection(rows)

    if key not in records:
        short = evaluate(key, selection_short((SELECTION_NORMAL,), SELECTION_PERTURB[:1]))
        records[key] = dict(short=short)
        if any(r['termination'] in INVALID for r in short):
            cycles[key] = dict(best=iteration, stop=True, stop_reason='numerical')
        write_json(path, info)
    if (last or iteration % 500 == 0) and key not in cycles:
        ranked = sorted(records, key=lambda k: (decision_score(dict(short=records[k]['short']))[0], -int(k)),
                        reverse=True)
        options = list(dict.fromkeys([key, *ranked[:2]]))
        for candidate in options:
            entry = records[candidate]
            if 'long' not in entry:
                entry['perturb'] = evaluate(candidate, selection_short((), SELECTION_PERTURB[1:]))
                entry['long'] = [row for batch in by_case(selection_long()) for row in evaluate(candidate, batch)]
                write_json(path, info)
        eligible = [k for k, r in records.items() if 'long' in r]
        best = max(eligible, key=lambda k: (decision_score(records[k])[0], -int(k)))
        _, monitor, metrics = decision_score(records[best])
        current = records[key]
        current_score = decision_score(current)[2]
        now = current_score['task_metrics']
        previous = cycles[max(cycles, key=int)] if cycles else {}
        prior = decision_score(records[str(previous['best'])])[2]['task_metrics'] if previous else now
        severe = now[2] < .75 or now[4] < prior[4]-.15 or now[0] < prior[0]-.25
        numeric = any(r['termination'] in INVALID for r in current['short']+current['perturb']+current['long'])
        ck = torch.load(ledger/f'iter_{iteration:04d}.pt', map_location='cpu', mmap=True, weights_only=False)
        targets = (current_score['gate_passed'] and now[0] >= .95 and now[1] >= .75 and now[2] == 1.
                   and now[4] >= .98 and now[8] == 1.)
        cycle = stopping(previous, monitor, iteration, unhealthy=severe, numerical=numeric,
                         fixed_budget=ck['effective']['fixed_budget'], targets_met=targets)
        cycles[key] = dict(best=int(best), candidates=[int(k) for k in options], **metrics, **cycle)
    pool = [k for k, r in records.items() if 'long' in r] or list(records)
    aliases = {tag: max(pool, key=lambda k: (decision_score(records[k], weights=view)[0], -int(k)))
               for tag, view in (('best_contact', CONTACT_STABILITY), ('best_composite', SELECT_WEIGHTS),
                                 ('best_posture', POSE_BALANCED))}
    aliases['best_task'] = max(pool, key=lambda k: (decision_score(records[k])[0][:-3], -int(k)))
    for alias, number in aliases.items():
        link_checkpoint(ledger/f'iter_{int(number):04d}.pt', ledger/f'{alias}.pt')
    info['aliases'] = {key: int(value) for key, value in aliases.items()}
    write_json(path, info)
    cycle = cycles.get(key, {})
    print(f'M6.1 周期 {iteration}，最佳 {info["aliases"]["best_composite"]}，'
          f'停滞 {cycle.get("stagnant", "-")}，决策 {cycle.get("stop_reason") or "继续"}', flush=True)


def _offline(destination, candidates, root):
    from .m51_evaluation import evaluate_cases
    from .m53_metrics import measure_keypoints

    path = destination/'offline_regression.json'
    previous = json.loads(path.read_text()) if path.is_file() else {}
    args = Namespace(out=destination, reference_root=root, library=MANIFEST)
    for split in ('train', 'heldout'):
        if all(split in previous.get(k, {}) for k in candidates):
            continue
        resets = {}
        for label, checkpoint in candidates.items():
            rows = {}
            evaluate_cases(args, checkpoint, rows, split=split, seeds=(*HOLDOUT_SEEDS, *HOLDOUT_RESET_SEEDS),
                           nominal_seeds=HOLDOUT_SEEDS, resets=resets, measure=measure_keypoints)
            previous.setdefault(label, {})[split] = rows
        write_json(path, previous)


def evaluate(out, root, group='online'):
    directory = out/RUNS[group]
    dest = out/'final_evaluation' if group == 'online' else directory/'final_evaluation'
    dest.mkdir(parents=True, exist_ok=True)
    marker = directory/'train.exitcode'
    if not marker.is_file() or marker.read_text().strip() != '0':
        raise ValueError('正式训练完成后才锁定候选和执行终评')
    lock = dest/'selected.json'
    if lock.is_file():
        selected = json.loads(lock.read_text())
    else:
        last = torch.load(directory/'checkpoints/last.pt', map_location='cpu', weights_only=False, mmap=True)
        wall = last['progress'].get('stop_reason') == 'wall_clock'
        if wall:
            number, name = last['iteration'], 'last.pt'
        else:
            info = json.loads((directory/'evaluation.json').read_text())
            number = info['aliases']['best_composite']
            name = f'iter_{number:04d}.pt'
        selected = dict(iteration=number, group=group, checkpoint=name, wall_clock=wall)
        write_json(lock, selected)
    choice = directory/'checkpoints'/selected['checkpoint']
    if not (dest/'diagnostics.npz').is_file():
        _suite({'A1750': ('online', None), 'M61': (group, choice)},
               (*frozen_batches(), *by_case(final_long())), root, dest, demos=True)
    _offline(dest, {'A1750': REPO/config_for()['source'], 'M61': choice}, root)


def plot(out, root, group='online'):
    from .m61_visuals import figures

    return figures(out, group)


def render(out, root, group='online'):
    from .m61_visuals import figures, video

    figures(out, group)
    video(out, root, group)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('periodic',))
    parser.add_argument('--group', choices=RUNS, required=True)
    parser.add_argument('--iteration', type=int, required=True)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--last', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    periodic(args.out, args.reference_root, args.group, args.iteration, last=args.last)


if __name__ == '__main__':
    main()
