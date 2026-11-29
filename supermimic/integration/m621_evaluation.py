"""按固定协议评估长段能力，锁定候选后执行配对复评。"""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..motion import CONTROL_DT as DT
from .m48_evaluation import save_archive
from .m50_reference import REFERENCE_ROOT
from .m52_online import write_results
from .m5_selection import CONTACT, score
from .m60_evaluation import evaluate_batch, for_selection, long_cases, short_cases
from .m60_task import ReferenceGenerationError, solver
from .m60_training import link_checkpoint, write_json
from .m61_evaluation import (GATES, GRID_CELLS, INVALID, LONG_SEEDS, SELECTION_CELLS, continuous_long,
                             final_long, finite_cases, frozen_batches, material_improvement)
from .m621_diagnostics import M61_750
from .m621_task import OUTPUT, RUN, config_for


SELECTION_NORMAL, SELECTION_PERTURB, SELECTION_LONG = 62111, 62121, 62131
NEW_NORMAL, NEW_PERTURB = (62611,), (62621, 62622)
BASELINES = {'A1750': ('online', None), 'M61-750': ('online', M61_750)}
CONTINUOUS_LONG = ('L_G00_30', 'L_G06_30', 'L_G42_30', 'L_G48_30', 'L_G24_60', 'L_R00_60')
CASE_DEMO = ('L_G06_30', LONG_SEEDS[1], True)


def selection_cases():
    short = short_cases((SELECTION_NORMAL,), (SELECTION_PERTURB,))
    short += finite_cases((*SELECTION_CELLS, GRID_CELLS[20]), (SELECTION_NORMAL,), (SELECTION_PERTURB,))
    cells = tuple((f'L_G{i:02d}_30', GRID_CELLS[i][1], 30) for i in (6, 24, 42))
    long = continuous_long(cells, (SELECTION_LONG,), perturb=True)
    f3 = next(c for c in long_cases((SELECTION_LONG,)) if c.name == 'F3_60s')
    return short, long+[f3, replace(f3, perturb=True)]


def final_cases():
    grid, random, history = frozen_batches()
    long = final_long()
    g06 = (('L_G06_60', GRID_CELLS[6][1], 60),)
    unseen_cells = [GRID_CELLS[i] for i in (0, 6, 20, 24, 42, 48)]
    unseen_long = tuple((f'L_G{i:02d}_30', GRID_CELLS[i][1], 30) for i in (6, 24, 42)) + g06
    paired = continuous_long(unseen_long, NEW_NORMAL)+[
        replace(c, perturb=True) for c in continuous_long(unseen_long, NEW_PERTURB)]
    f3 = [c for c in long_cases((*NEW_NORMAL, *NEW_PERTURB)) if c.name == 'F3_60s']
    paired += [replace(c, perturb=c.seed in NEW_PERTURB) for c in f3]
    return dict(grid=grid, random=random, historical=history,
                continuous_long=[c for c in long if c.name in CONTINUOUS_LONG],
                historical_long=[c for c in long if c.name not in CONTINUOUS_LONG],
                G06_60=continuous_long(g06, LONG_SEEDS, perturb=True),
                new_short=finite_cases(unseen_cells, NEW_NORMAL, NEW_PERTURB), new_long=paired)


def protocol():
    short, long = selection_cases()
    return dict(
        selection={key: [asdict(c) | dict(command=list(c.command)) for c in cases]
                   for key, cases in dict(short=short, long=long).items()},
        final={key: [asdict(c) | dict(command=list(c.command)) for c in cases]
               for key, cases in final_cases().items()},
        history_baselines=list(BASELINES), min_joint=1000, stagnant_cycles=3,
        short_every=250, extra_short=[100], full_every=500, baseline_cycle=0)


def by_duration(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[(case.finite, 0 if case.finite else case.steps)].append(case)
    return groups.values()


def short_rank(rows):
    safety = all(r['termination'] not in INVALID for r in rows)
    historical = [r for r in rows if r['case'] in ('F1', 'F2', 'F3')]
    return (safety, mean(float(r['survived']) for r in rows),
            mean(float(r['complete']) for r in rows),
            mean(float(r['complete']) for r in historical) if historical else 0.)


def ranking(short, long):
    from .m60_evaluation import clip_table

    valid, _, short_complete, historical = short_rank(short)
    valid = valid and all(r['termination'] not in INVALID for r in long)
    bins = defaultdict(list)
    for r in long:
        if r['case'].startswith('L_G'):
            bins[r['case']].append(r['matched']/max(1, r['planned']))
    quality = score(clip_table(short+long), contact_terms=CONTACT)
    gate = all(quality.metrics[key]['penalty'] is not None and
               (quality.metrics[key]['penalty'] >= 1. if key == 'load' else quality.metrics[key]['penalty'] <= 1.)
               for key in GATES)
    metrics = quality.metrics
    weight = lambda key: metrics[key]['penalty'] if metrics[key]['penalty'] is not None else 1e6
    # 先比较任务结果，再比较脚、承重、滑动和身体状态，最后才用综合分打破并列。
    support = weight('load') if metrics['load']['penalty'] is not None else 0.
    rank = (float(valid), mean(float(r['survived']) for r in long),
            sum(r['matched'] for r in long)/max(1, sum(r['planned'] for r in long)),
            min(mean(group) for group in bins.values()),
            mean(float(r['complete']) for r in long), short_complete, historical,
            -weight('foot_rmse'), support, -weight('segment_slide'), -weight('root_tilt'),
            -quality.total if quality.total is not None else -1e6)
    return rank, dict(gate_passed=valid and gate, quality=asdict(quality))


def cycle_status(previous, rank, iteration, *, numerical=False, full=True):
    baseline = tuple(previous['monitor'])
    improved = material_improvement(rank, baseline)
    stale = (0 if improved else previous['stagnant']+1) if full else previous['stagnant']
    reason = 'numerical' if numerical else None
    if reason is None and full and iteration >= 1000 and stale >= 3:
        reason = 'stagnation'
    return dict(monitor=list(rank if improved else baseline), stagnant=stale,
                stop=reason is not None, stop_reason=reason)


def assess(paths, batches, root, cpu):
    results = []
    for cases in batches:
        try:
            rows, *_ = evaluate_batch(paths, cases, root, cpu, configuration=config_for,
                                      example_name=lambda *_: None, verbose=False)
        except ReferenceGenerationError as exc:
            return [dict(case=case.name, seed=case.seed, matched=0, planned=0, complete=False,
                         survived=False, termination='reference_error', reason=str(exc)) for case in cases]
        results.extend(for_selection(rows))
        if any(r['termination'] in INVALID for r in rows):
            break
    return results


def freeze_selection(out, root, cpu):
    path = out/'preflight.json'
    info = json.loads(path.read_text())
    current = protocol()
    if info.get('protocol') == current and 'selection_zero' in info:
        return info['selection_zero']
    short_spec, long_spec = selection_cases()
    paths = {'A1750': BASELINES['A1750']}
    now = perf_counter()
    short = assess(paths, (short_spec,), root, cpu)
    short_s = perf_counter()-now
    now = perf_counter()
    long = assess(paths, by_duration(long_spec), root, cpu)
    long_s = perf_counter()-now
    if not all(r['termination'] not in INVALID for r in short+long):
        raise RuntimeError('A1750 第零周期出现 Reference 或 Physics Error')
    rank, metrics = ranking(short, long)
    data = dict(short=short, long=long, monitor=list(rank), stagnant=0, short_s=short_s, long_s=long_s, **metrics)
    write_json(path, info | dict(protocol=current, selection_zero=data))
    print(f'锁定第零周期，短段 {short_s:.1f} s，长段 {long_s:.1f} s，落脚 {rank[2]:.2%}', flush=True)
    return data


def periodic(out, root, iteration, *, last=False):
    directory = out/RUN
    path, checkpoints = directory/'evaluation.json', directory/'checkpoints'
    info = json.loads(path.read_text()) if path.is_file() else dict(milestones={}, cycles={})
    records, cycles = info['milestones'], info['cycles']
    key = str(iteration)
    if key in cycles:
        return cycles[key]
    short_spec, long_spec = selection_cases()
    cpu = solver()

    def evaluate(number, batches):
        return assess({'candidate': ('online', checkpoints/f'iter_{int(number):04d}.pt')}, batches, root, cpu)

    def invalid(rows):
        return any(r['termination'] in INVALID for r in rows)

    def stop_invalid(number):
        cycles[key] = dict(best=info.get('best_iteration'), numerical_candidate=int(number),
                           stop=True, stop_reason='numerical')
        write_json(path, info)
        print(f'候选 {number} 出现 Physics 或 Reference Error，停止训练', flush=True)
        return cycles[key]

    if key not in records:
        at = perf_counter()
        records[key] = dict(short=evaluate(key, (short_spec,)), short_s=perf_counter()-at)
        write_json(path, info)
    if invalid(records[key]['short']):
        return stop_invalid(key)

    full = iteration % 500 == 0
    if full or last:
        prior_boundary = (iteration-1)//500*500
        pool = [k for k in records if not invalid(records[k]['short']) and prior_boundary < int(k) <= iteration]
        pool.sort(key=lambda k: (*short_rank(records[k]['short']), -int(k)), reverse=True)
        leaders = [pool[0]]
        if len(pool) > 1:
            first, second = (short_rank(records[k]['short']) for k in pool[:2])
            if first[:2] == second[:2] and first[2]-second[2] <= 1./len(short_spec)+1e-8:
                leaders.append(pool[1])
        for k in leaders:
            candidate = records[k]
            if 'long' not in candidate:
                at = perf_counter()
                candidate.update(long=evaluate(k, by_duration(long_spec)), long_s=perf_counter()-at)
                write_json(path, info)
            if invalid(candidate['long']):
                return stop_invalid(k)
            ordered, results = ranking(candidate['short'], candidate['long'])
            candidate.update(rank=list(ordered), **results)
        eligible = [k for k, v in records.items() if 'rank' in v]
        best = max(eligible, key=lambda k: (*records[k]['rank'], -int(k)))
        expected = json.loads((out/'preflight.json').read_text())['selection_zero']
        history = [int(k) for k, v in cycles.items() if int(k) < iteration and 'monitor' in v and v['full']]
        previous = cycles[str(max(history))] if history else expected
        record = records[best]
        cycle = cycle_status(previous, tuple(record['rank']), iteration, full=full)
        cycles[key] = dict(best=int(best), candidates=list(map(int, leaders)), full=full,
                           gate_passed=record['gate_passed'], **cycle)
        info['best_iteration'] = int(best)
        link_checkpoint(checkpoints/f'iter_{int(best):04d}.pt', checkpoints/'best.pt')
        write_json(path, info)
    current = cycles.get(key, {})
    print(f'周期 {iteration}，最佳 {info.get("best_iteration", "-")}，'
          f'停滞 {current.get("stagnant", "-")}，{current.get("stop_reason") or "继续"}', flush=True)
    return current


def phase_summary(_, case, row, events, data):
    if case.finite:
        return {}
    result = {}
    for segment, label in enumerate(('early', 'middle', 'late')):
        start, stop = case.steps*segment//3+1, min(row['steps'], case.steps*(segment+1)//3)
        segment_slice = slice(start, stop+1)
        plan = data['planned_contact'][segment_slice]
        loaded = plan & data['contact'][segment_slice]
        delta = data['p'][segment_slice]-data['ref_p'][segment_slice]
        foot = data['foot'][segment_slice]-data['ref_foot'][segment_slice]
        rotation, reference = (data[k][segment_slice] for k in ('R', 'ref_R'))
        tilt = np.arccos(np.clip((rotation[..., 2]*reference[..., 2]).sum(-1), -1., 1.))
        heading = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])-np.arctan2(reference[:, 1, 0], reference[:, 0, 0])
        rms = lambda x: float(np.sqrt(np.square(x).mean())) if x.size else None
        result.update({f'{label}_samples': len(delta),
                       f'{label}_foot_rmse_m': rms(np.linalg.norm(foot, axis=-1)),
                       f'{label}_root_xy_rmse_m': rms(np.linalg.norm(delta[:, :2], axis=-1)),
                       f'{label}_root_z_rmse_m': rms(delta[:, 2]),
                       f'{label}_root_tilt_rmse_deg': rms(np.rad2deg(tilt)),
                       f'{label}_root_heading_rmse_deg': rms(np.rad2deg(np.arctan2(np.sin(heading), np.cos(heading)))),
                       f'{label}_plan_load_fraction': float(loaded.sum()/plan.sum()) if plan.any() else None,
                       f'{label}_cumulative_slide_m': float(data['foot_xy_speed'][segment_slice][loaded].sum()*DT)
                       if len(delta) else None})
    return result


def evaluate(out, root):
    directory, dest = out/RUN, out/'final_evaluation'
    if not (directory/'train.exitcode').is_file() or (directory/'train.exitcode').read_text().strip() != '0':
        raise RuntimeError('正式训练结束后才锁定终评候选')
    validation = json.loads((out/'preflight.json').read_text())
    if validation['protocol'] != protocol():
        raise RuntimeError('终评协议与训练前锁定值不一致')
    dest.mkdir(parents=True, exist_ok=True)
    lock = dest/'selected.json'
    if lock.is_file():
        selected = json.loads(lock.read_text())
    else:
        ledger = json.loads((directory/'evaluation.json').read_text())
        iteration = ledger['best_iteration']
        selected = dict(iteration=iteration, checkpoint=f'iter_{iteration:04d}.pt', protocol=validation['protocol'])
        write_json(lock, selected)
    archive = dest/'gait_preview.npz'
    if archive.is_file() and all((dest/f'{key}.csv').is_file() for key in ('trials', 'footsteps')):
        return
    paths = BASELINES | {'M621': ('online', directory/'checkpoints'/selected['checkpoint'])}
    cpu = solver()
    rows, events, examples = [], [], {}

    def keep(ident, case):
        return ident if (case.name, case.seed, case.perturb) == CASE_DEMO else None

    for suite, cases in final_cases().items():
        for batch in by_duration(cases):
            trials, footsteps, _, media = evaluate_batch(paths, batch, root, cpu, configuration=config_for,
                                                          example_name=keep, verbose=False, trace_observer=phase_summary)
            rows.extend(dict(suite=suite) | row for row in trials)
            events.extend(dict(suite=suite) | row for row in footsteps)
            examples.update(media)
            print(f'终评 {suite}，每个策略 {len(batch)} 个配对环境', flush=True)
    write_results(dest/'trials.csv', rows)
    write_results(dest/'footsteps.csv', events)
    save_archive(archive, dict(case=CASE_DEMO[0], seed=CASE_DEMO[1], perturb=CASE_DEMO[2], dt=DT,
                               iteration=selected['iteration']),
                 {f'{name}_{key}': value for name, trace in examples.items() for key, value in trace.items()})


def render(out, root):
    from .m621_visuals import render_final

    return render_final(out, root)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('periodic',))
    parser.add_argument('--group', choices=('online',), required=True)
    parser.add_argument('--iteration', required=True, type=int)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--last', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    periodic(args.out, args.reference_root, args.iteration, last=args.last)


if __name__ == '__main__':
    main()
