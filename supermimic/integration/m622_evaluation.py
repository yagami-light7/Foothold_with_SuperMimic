"""冻结动态复评、选模与停止条件，以及训练后的独立入口。"""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..motion import CONTROL_DT as DT
from .m48_evaluation import save_archive
from .m50_reference import REFERENCE_ROOT, REPO
from .m52_online import write_results
from .m5_selection import CONTACT, score
from .m60_evaluation import clip_table, evaluate_batch, for_selection, long_cases, short_cases
from .m60_task import ReferenceGenerationError, solver
from .m60_training import link_checkpoint, write_json
from .m61_evaluation import GATES, GRID_CELLS, INVALID, SELECTION_CELLS, continuous_long, finite_cases, material_improvement
from .m621_evaluation import by_duration, final_cases as prior_final_cases, phase_summary
from .m622_dynamic import ScriptTrace, ScriptedCase, aggregate_latency, scripted_case, serialized
from .m622_task import OUTPUT, RUN, config_for


M61 = REPO/'outputs/m6_1/online_continuous/checkpoints/iter_0750.pt'
M621 = REPO/'outputs/m6_2_1/online_mixed/checkpoints/iter_1000.pt'
BASELINES = {'A1750': ('online', None), 'M61': ('online', M61), 'M621': ('online', M621)}
ALIASES = ('best_dynamic', 'best_task', 'best_tracking', 'best_composite')
SETTLE_TICKS = 20
DEMO = ('D30_0', 62626, True)


def selection_cases():
    normal, pert = (62211,), (62221,)
    short = short_cases(normal, pert)
    cells = [c for c in SELECTION_CELLS if c[0] != 'H2']+[GRID_CELLS[i] for i in (6,20)]
    short += finite_cases(cells, normal, pert)
    fixed = continuous_long((('L_G24_30', GRID_CELLS[24][1], 30),
                             ('L_G06_60', GRID_CELLS[6][1],60)), (62231,), perturb=True)
    # 每种时长均包含三类首个改令，随后按随机时钟和变化类型执行。
    dynamic = [scripted_case(f'D{n}_{k}', n, 62271+n+k, 62241+b, bool(b),
                             initial=GRID_CELLS[6][1] if k==0 else None, first_kind=k)
               for n in (30,60) for k in range(3) for b in (0,1)]
    history = historical_dynamic((62251,))
    return dict(short=short, fixed=fixed, dynamic=dynamic, historical_dynamic=history)


def historical_dynamic(seeds):
    result = []
    for case in long_cases(seeds):
        if not case.dynamic:
            continue
        switches = [(200,(.14,5/6,0.)), (450,(.20,10/9,0.)), (700,(.14,5/6,0.)), (1000,(.20,10/9,0.))]
        for perturb in (False,True):
            result.append(ScriptedCase(case.name, case.command, case.steps, case.seed, case.initial_clip, perturb,
                                      switches=tuple((tick,'both',cmd) for tick,cmd in switches)))
    return result


def final_cases():
    batches = prior_final_cases()
    historical = batches.pop('historical_long')
    seeds = tuple(dict.fromkeys(c.seed for c in historical if c.dynamic))
    batches['historical_long'] = [c for c in historical if not c.dynamic]
    batches['historical_dynamic'] = historical_dynamic(seeds)
    # 与周期序列的参数种子和初态种子分离，长段覆盖三个时长。
    for duration in (30,60,120):
        batches[f'dynamic_{duration}'] = [
            scripted_case(f'D{duration}_{k}', duration, 62900+duration+k, seed, perturb,
                          initial=GRID_CELLS[6][1] if k==0 else None, first_kind=k)
            for k in range(3) for seed,perturb in ((62625,False),(62626,True),(62627,True))]
    return batches


def protocol():
    return dict(selection={k:[serialized(c) for c in v] for k,v in selection_cases().items()},
                final={k:[serialized(c) for c in v] for k,v in final_cases().items()},
                candidates=['A1750','M61','M621','M622'], min_joint=2000, stale_cycles=3, severe_cycles=2,
                settling=dict(foot_rmse_m=.015, tilt_rmse_deg=2., observation_ticks=SETTLE_TICKS))


def switch_metrics(entry, data, row, events, boundary):
    event = dict(entry)
    event.pop('earliest',None)
    active = event.get('effective_tick')
    end = min(row['steps']+1,boundary)
    event.update(settling_ms=None, survived_to_effect=active is not None and active < end)
    if not event['survived_to_effect']:
        return event
    difference = data['foot'][:end]-data['ref_foot'][:end]
    foot_sq = np.square(difference).sum(-1).mean(-1)
    z_dot = (data['R'][:end,:,2]*data['ref_R'][:end,:,2]).sum(-1)
    tilt_sq = np.rad2deg(np.arccos(np.clip(z_dot,-1.,1.)))**2
    planned = data['planned_contact'][:end]
    support = planned & data['contact'][:end]
    actual_speed = data['foot_xy_speed'][:end]
    for label,a,b in (('before',max(1,active-40),active),('after',active,min(end,active+60))):
        part = slice(a,b)
        scoped = [v for v in events if a*DT <= v['planned_touch_s'] < b*DT]
        event.update({f'{label}_foot_mm':1e3*float(np.sqrt(foot_sq[part].mean())) if a<b else None,
                      f'{label}_tilt_deg':float(np.sqrt(tilt_sq[part].mean())) if a<b else None,
                      f'{label}_slide_mm':1e3*float(actual_speed[part][support[part]].sum()*DT),
                      f'{label}_load_fraction':float(support[part].sum()/planned[part].sum())
                      if planned[part].any() else None,
                      f'{label}_matched':sum(v['matched'] for v in scoped), f'{label}_planned':len(scoped)})
    for i in range(active+SETTLE_TICKS,end+1):
        trial = slice(i-SETTLE_TICKS,i)
        if foot_sq[trial].mean() <= .015**2 and tilt_sq[trial].mean() <= 2.**2:
            event['settling_ms'] = (i-active)*DT*1000
            break
    return event


def evaluate_scripts(paths,cases,root,cpu,*,capture=None,example=None,fail_fast=False,trace_metrics=None):
    traces={g:ScriptTrace(cases) for g in paths}
    switches, misses = [], []
    def observe(group,case,row,events,data):
        misses.extend(dict(e) for e in events if not e['matched'])
        records=traces[group].records[row['env']]
        for j,entry in enumerate(records):
            boundary=(records[j+1]['effective_tick'] if j+1<len(records) else case.steps+1)
            meta={k:row[k] for k in ('group','case','seed','perturb','env')}
            switches.append(meta|switch_metrics(entry,data,row,events,boundary))
        extra = trace_metrics(group,case,row,events,data) if trace_metrics is not None else {}
        return phase_summary(group,case,row,events,data) | extra
    try:
        result=evaluate_batch(paths,cases,root,cpu,configuration=lambda _:config_for(),
                              example_name=example or (lambda *_:None),verbose=False,
                              transition_observers=capture,trace_observer=observe,replanners=traces)
        for trace in traces.values():
            trace.verify_finished()
        return result[0],result[1],switches,misses,result[3]
    except ReferenceGenerationError as exc:
        if not fail_fast:
            raise
        return ([dict(termination='reference_error',reason=str(exc),case=cases[0].name)],[],[],[],{})


def assess(paths,suites,root,cpu):
    result=dict(switches=[],missed=[],seconds={})
    for name,cases in suites.items():
        start=perf_counter()
        rows=[]
        for batch in by_duration(cases):
            trial,_,changes,misses,_=evaluate_scripts(paths,batch,root,cpu,fail_fast=True)
            rows.extend(for_selection(trial))
            result['switches'].extend(changes)
            result['missed'].extend(misses)
            if any(r['termination'] in INVALID for r in trial):
                result['error']=[r for r in trial if r['termination'] in INVALID]
                break
        result[name]=rows
        result['seconds'][name]=perf_counter()-start
        if 'error' in result:
            break
    result['latency']=aggregate_latency(result['switches'])
    return result


def ratio(rows):
    return sum(r['matched'] for r in rows)/max(1,sum(r['planned'] for r in rows))


def scores(entry):
    dyn, short, fixed = (entry[k] for k in ('dynamic','short','fixed'))
    history=entry['historical_dynamic']
    quality=score(clip_table(dyn+fixed+short+history),contact_terms=CONTACT)
    worst=min(r['matched']/max(1,r['planned']) for r in dyn)
    tasks=(mean(float(r['complete']) for r in dyn),mean(float(r['survived']) for r in dyn),ratio(dyn),worst,
           mean(float(r['complete']) for r in fixed),mean(float(r['survived']) for r in fixed),ratio(fixed),
           mean(float(r['complete']) for r in short),mean(float(r['survived']) for r in short))
    values=quality.metrics
    gate=all(values[key]['penalty'] is not None and (values[key]['penalty']>=1. if key=='load'
             else values[key]['penalty']<=1.) for key in GATES)
    norm=lambda key:values[key]['penalty'] if values[key]['penalty'] is not None else 1e6
    errors=(norm('foot_rmse'),norm('root_xy'),norm('root_z'),norm('root_tilt'))
    penalty=quality.total if quality.total is not None else 1e6
    tracking=-mean(errors)
    dynamic=(*tasks, tracking, -penalty)
    composite=-(4*(1-tasks[0])+4*(1-tasks[1])+2*(1-tasks[2])+(1-tasks[3])+(1-tasks[4])+
                (1-tasks[7])+penalty)
    return dict(rank=list(dynamic), task=list(tasks), tracking=tracking, composite=composite, gate_passed=gate,
                quality=values, penalty=penalty)


def cycle(previous,current,iteration,*,severe=False,numerical=False,full=True):
    monitor=tuple(previous['monitor'])
    improved=material_improvement(tuple(current),monitor)
    stale=(0 if improved else previous['stagnant']+1) if full else previous['stagnant']
    degraded=(previous.get('severe',0)+1 if severe else 0) if full else previous.get('severe',0)
    reason=None
    if numerical:
        reason='numerical'
    elif degraded>=2:
        reason='severe_degradation'
    elif full and iteration>=2000 and stale>=3:
        reason='stagnation'
    return dict(monitor=list(current if improved else monitor),stagnant=stale,severe=degraded,
                stop=reason is not None,stop_reason=reason)


def freeze_baseline(out,root,cpu):
    path=out/'preflight.json'
    info=json.loads(path.read_text())
    rules=protocol()
    if info.get('protocol')==rules and 'baseline' in info:
        return info['baseline']
    result=assess({'A1750':BASELINES['A1750']},selection_cases(),root,cpu)
    if 'error' in result:
        raise ReferenceGenerationError(f'A1750 冻结动态基线未通过：{result["error"]}')
    result.update(scores(result))
    write_json(path,info|dict(protocol=rules,baseline=result))
    print(f'A1750 动态基线 {sum(r["complete"] for r in result["dynamic"])}/{len(result["dynamic"])}，'
          f'落脚 {ratio(result["dynamic"]):.2%}，切换 {len(result["switches"])} 次',flush=True)
    return result


def periodic(out,root,iteration,*,last=False):
    directory=out/RUN
    path, ck=directory/'evaluation.json',directory/'checkpoints'
    baseline=json.loads((out/'preflight.json').read_text())['baseline']
    ledger=json.loads(path.read_text()) if path.is_file() else dict(milestones={},cycles={},best={})
    records, cycles=ledger['milestones'], ledger['cycles']
    key=str(iteration)
    if key in cycles:
        return cycles[key]
    candidate={'candidate':('online',ck/f'iter_{iteration:04d}.pt')}
    cpu=solver()
    short=selection_cases()
    record=records.get(key)
    if record is None:
        record=assess(candidate,{'short':short.pop('short')},root,cpu)
        records[key]=record
        write_json(path,ledger)
    else:
        short.pop('short')
    full=iteration%500==0
    if 'error' not in record and (full or last) and 'rank' not in record:
        extra=assess(candidate,short,root,cpu)
        record.update({k:v for k,v in extra.items() if k not in ('seconds','missed')})
        record['seconds'].update(extra['seconds'])
        record['missed'].extend(extra['missed'])
        if 'error' not in record:
            record.update(scores(record))
        write_json(path,ledger)
    past=[int(i) for i,c in cycles.items() if int(i)<iteration and c.get('full')]
    previous=cycles[str(max(past))] if past else dict(monitor=baseline['rank'],stagnant=0,severe=0)
    options={0:baseline}|{int(k):v for k,v in records.items() if 'rank' in v}
    order={'best_dynamic':lambda r:tuple(r['rank']),'best_task':lambda r:tuple(r['task']),
           'best_tracking':lambda r:(r['tracking'],tuple(r['task'])),
           'best_composite':lambda r:(r['composite'],tuple(r['task']))}
    best={name:max(options,key=lambda k:(key_fn(options[k]),-k)) for name,key_fn in order.items()}
    for name,winner in best.items():
        link_checkpoint(ck/('initial.pt' if winner==0 else f'iter_{winner:04d}.pt'),ck/f'{name}.pt')
    ledger['best']=best
    if 'error' in record or full or last:
        severe=False
        if 'rank' in record:
            actual, zero=record['task'],baseline['task']
            # 两轮完整周期的显著存活或落脚退化可早停，硬门槛独立记录。
            severe=actual[1]<zero[1]-.15 or actual[2]<zero[2]-.10 or actual[8]<zero[8]-.15
        cycles[key]=dict(full=full,best=best,gate_passed=options[best['best_dynamic']]['gate_passed'],
                         **cycle(previous,options[best['best_dynamic']]['rank'],iteration,
                                 severe=severe,numerical='error' in record,full=full))
    write_json(path,ledger)
    state=cycles.get(key,{})
    print(f'M6.2.2 周期 {iteration}，动态最佳 {best["best_dynamic"]}，停滞 {state.get("stagnant","-")}，'
          f'{state.get("stop_reason") or "继续"}',flush=True)
    return state


def final_selection(directory, frozen):
    ledger = json.loads((directory/'evaluation.json').read_text())
    iteration = ledger['best']['best_dynamic']
    checkpoint = 'initial.pt' if iteration == 0 else f'iter_{iteration:04d}.pt'
    selected = dict(iteration=iteration, checkpoint=checkpoint, comparison_iteration=iteration,
                    protocol=frozen, aliases={}, batches={})
    if iteration != 0:
        return selected
    # 第零轮胜出时核对策略张量和 Normalizer，复用同权重的闭环轨迹。
    cpu_load = dict(map_location='cpu', weights_only=False, mmap=True)
    source = torch.load(REPO/config_for()['source'], **cpu_load)
    initial = torch.load(directory/'checkpoints'/checkpoint, **cpu_load)
    a, b = source['pi'], initial['pi']
    contracts = ('task_contract', 'goal_contract', 'physical_contract', 'policy_contract')
    if (a.keys() != b.keys() or any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in a) or
            any(source.get(k) != initial.get(k) for k in contracts)):
        raise RuntimeError('第零轮权重、Normalizer 或评估契约与 A1750 不一致')
    trained = [(int(k), tuple(v['rank'])) for k,v in ledger['milestones'].items() if 'rank' in v]
    if not trained:
        raise RuntimeError('没有完成长评的微调权重可作独立对照')
    candidate = max(trained, key=lambda item: (item[1], -item[0]))[0]
    return selected | dict(comparison_iteration=candidate, aliases={'M622_Best': 'A1750'},
                           actor_and_normalizer_identical=True)


def evaluate(out,root):
    directory, final = out/RUN, out/'final_evaluation'
    marker = directory/'train.exitcode'
    if not marker.is_file() or marker.read_text().strip() != '0':
        raise RuntimeError('正式训练结束后才锁定终评候选')
    frozen = json.loads((out/'preflight.json').read_text())['protocol']
    if frozen != protocol():
        raise RuntimeError('终评种子与训练前锁定协议不一致')
    final.mkdir(parents=True, exist_ok=True)
    lock, archive = final/'selected.json', final/'gait_preview.npz'
    if lock.is_file():
        selected = json.loads(lock.read_text())
        if selected['protocol'] != frozen:
            raise RuntimeError('续跑使用原终评协议')
    else:
        selected = final_selection(directory, frozen)
        write_json(lock, selected)
    checkpoint = f'iter_{selected["comparison_iteration"]:04d}.pt'
    paths = BASELINES | {'M622': ('online', directory/'checkpoints'/checkpoint)}
    print(f'终评正式最佳 {selected["iteration"]}，微调对照 {selected["comparison_iteration"]}', flush=True)

    def demo(group,case):
        return group if (case.name,case.seed,case.perturb) == DEMO else None

    def write_demo(media):
        save_archive(archive, dict(case=DEMO[0],seed=DEMO[1],perturb=DEMO[2],
                                   iteration=selected['comparison_iteration'],official_iteration=selected['iteration']),
                     {f'{group}_{field}':x for group,track in media.items() for field,x in track.items()})

    return write_final_batches(final,root,paths,final_cases(),selected,demo,write_demo)


def write_final_batches(final,root,paths,suites,selected,demo,write_demo,roll=evaluate_scripts):
    lock, archive = final/'selected.json', final/'gait_preview.npz'
    batches = [(f'{suite}:{i}', suite, batch) for suite,cases in suites.items()
               for i,batch in enumerate(by_duration(cases))]
    completed = selected['batches']
    files = {name: final/f'{name}.csv' for name in ('trials','footsteps','commands')}
    results = {name: [] for name in files}
    for name, file in files.items():
        if file.is_file():
            with file.open(newline='') as stream:
                results[name] = [row for row in csv.DictReader(stream) if row['batch'] in completed]
        if len(results[name]) != sum(v[name] for v in completed.values()):
            raise RuntimeError(f'已完成批次的 {name} 行数与终评记录不一致')
    if all(key in completed for key,_,_ in batches):
        if not archive.is_file():
            raise RuntimeError('终评结果缺少对比轨迹')
        return
    print(f'独立复评 {len(completed)}/{len(batches)} 批已存', flush=True)
    cpu = solver()

    for key,suite,batch in batches:
        if key in completed:
            continue
        trial,steps,commands,_,media = roll(paths,batch,root,cpu,example=demo)
        payload = dict(trials=trial, footsteps=steps, commands=commands)
        for name,items in payload.items():
            if items:
                results[name].extend(dict(suite=suite,batch=key)|r for r in items)
                write_results(files[name], results[name])
        if media:
            write_demo(media)
        # 三份结果写稳后登记批次。中断后的未登记行会在续跑时重算。
        completed[key] = {name: len(items) for name,items in payload.items()}
        write_json(lock, selected)
        print(f'独立复评 {len(completed)}/{len(batches)} {suite}，每策略 {len(batch)} 个配对试次', flush=True)


def render(out,root):
    from .m622_visuals import render_final

    return render_final(out,root)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('periodic',))
    parser.add_argument('--group',choices=('online',),required=True)
    parser.add_argument('--iteration',type=int,required=True)
    parser.add_argument('--out',type=Path,default=OUTPUT)
    parser.add_argument('--reference-root',type=Path,default=REFERENCE_ROOT)
    parser.add_argument('--last',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    periodic(args.out,args.reference_root,args.iteration,last=args.last)


if __name__=='__main__':
    main()
