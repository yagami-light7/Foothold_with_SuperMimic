"""M6.2.3 的配对闭环、价值和固定预测诊断。"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch
from scipy.stats import spearmanr

from ..mdp import normalize_xi
from ..motion import CONTROL_DT as DT
from ..networks import Critic
from ..roban import JOINT_NAMES
from .m48_evaluation import load_archive, power_ratio, save_archive
from .m50_reference import REFERENCE_ROOT, REPO
from .m60_task import solver
from .m60_training import link_checkpoint, write_json
from .m61_evaluation import GRID_CELLS, INVALID, continuous_long
from .m621_diagnostics import Capture, WIDTH, fixed_predictions
from .m621_evaluation import by_duration
from .m622_diagnostics import D0, fixed_diagnostic as historical_wm
from .m622_dynamic import aggregate_latency, scripted_case, serialized
from .m622_evaluation import (BASELINES, DEMO, evaluate_scripts, final_cases, scores,
                              selection_cases as historical_selection, write_final_batches)
from .m622_task import OUTPUT as HISTORY, RUN, config_for


BRANCHES = ('a', 'b', 'c')
VALUE_HORIZON = 100
VALUE_STRIDE = 25
G06_DEMO = ('L_G06_30', 62022, True)
EXAMPLES = {'G06': G06_DEMO, 'dynamic': DEMO}
M622 = HISTORY/RUN/'checkpoints'/'iter_1500.pt'
D3_ARCHIVE = 'wm_d3.npz'
LEGS = [i for i, name in enumerate(JOINT_NAMES) if name.startswith('leg_')]


def selection_cases():
    suites = historical_selection()
    suites['fixed'] += continuous_long((('L_G06_30', GRID_CELLS[6][1], 30),), (62231,), perturb=True)
    return suites


def protocol():
    return dict(selection={k:[serialized(c) for c in v] for k,v in selection_cases().items()},
                final={k:[serialized(c) for c in v] for k,v in final_cases().items()},
                checkpoints=[100, 250, 500, 750, 1000], value_horizon=VALUE_HORIZON,
                value_stride=VALUE_STRIDE, examples={tag:list(v) for tag,v in EXAMPLES.items()})


class ValueCapture:
    def __init__(self, path):
        p = REPO/config_for()['source'] if path is None else path
        ck = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
        self.gamma = float(ck['args']['gamma'])
        weights = ck['critic']
        self.model = Critic(weights['norm.mean'].numel()).cuda().eval().requires_grad_(False)
        self.model.load_state_dict(weights)
        self.rows = []
        self.arrays = None

    def __call__(self, tick, ticket, sim, task, before, after, action, target):
        f = ticket.first
        goal = task.goals.goal(before, f, f, ticket)
        xi = normalize_xi(sim.xi)
        critic_input = torch.cat((task.critic_features(before, f, xi, command=ticket, ep_step=f), goal), -1)
        previous = sim.a_prev.clone()
        fields, _ = sim.action_context(target, previous)
        reward = task.reward(after, f+1, action, previous, command=ticket, ep_step=f+1, **fields)
        self.rows.append(torch.stack((self.model(critic_input), reward), dim=-1))

    def summarize(self, row):
        if row['termination'] in INVALID:
            return {}
        if self.arrays is None:
            self.arrays = torch.stack(self.rows).cpu().numpy()
            self.rows.clear()
        end = min(len(self.arrays),row['steps']+int(row['termination']=='fall'))
        prediction, reward = self.arrays[:end,row['env']].T
        terminal = row['termination'] in ('reference_end','fall')
        starts = list(range(0,end,VALUE_STRIDE))
        valid = [t for t in starts if terminal or t+VALUE_HORIZON <= end]
        if not valid:
            return dict(value_samples=0, value_timeout_omitted=len(starts))
        discount = self.gamma**np.arange(VALUE_HORIZON)
        lengths = [min(VALUE_HORIZON,end-t) for t in valid]
        returns = np.array([np.dot(discount[:n],reward[t:t+n]) for t,n in zip(valid,lengths,strict=True)])
        values = prediction[valid]
        delta = values-returns
        if not np.isfinite(delta).all():
            raise FloatingPointError('真实价值诊断出现非有限值')
        rho = spearmanr(values,returns).statistic if len(values)>1 and np.ptp(values)>0 and np.ptp(returns)>0 else None
        # 真实终止可缩短回报窗。时限删去不满观察窗的起点。
        return dict(value_samples=len(valid), value_timeout_omitted=len(starts)-len(valid),
                    value_mean=float(values.mean()), finite_return_mean=float(returns.mean()),
                    value_bias=float(delta.mean()), value_rmse=float(np.sqrt(np.square(delta).mean())),
                    value_spearman=None if rho is None else float(rho))


def tracking_details(_, case, row, events, data):
    index = slice(1,row['steps']+1)
    contact = data['planned_contact'][index]
    swing = (data['phase'][index] > 0) & (data['phase'][index] < 1) & ~contact
    difference = data['foot'][index]-data['ref_foot'][index]
    xy_square = np.square(difference[...,:2]).sum(-1)
    z_square = np.square(difference[...,2])
    rms_square = lambda x: float(np.sqrt(x.mean())) if x.size else None
    speed = data['qd'][round(.20/DT):row['steps']+1, LEGS]
    acc = np.diff(speed, axis=0)/DT
    jerk = np.diff(speed, n=2, axis=0)/DT**2
    measured = [e['max_clearance_m'] for e in events if e['max_clearance_m'] is not None]
    return dict(swing_xy_rmse_m=rms_square(xy_square[swing]), swing_z_rmse_m=rms_square(z_square[swing]),
                stance_xy_rmse_m=rms_square(xy_square[contact]),
                swing_clearance_mean_m=float(np.mean(measured)) if measured else None,
                swing_clearance_min_m=min(measured,default=None),
                clearance_failures=sum('swing_clearance' in e['reasons'] for e in events),
                lower_acc=rms_square(np.square(acc)), lower_jerk=rms_square(np.square(jerk)),
                lower_hf_power=power_ratio(speed)[0] if len(speed)>=4 else None)


def run_batch(paths,cases,root,cpu,*,example=None,fail_fast=False,values=False):
    captures = {g:ValueCapture(path) for g,(_,path) in paths.items()} if values else {}

    def summarize(group,case,row,events,data):
        value = captures[group].summarize(row) if group in captures else {}
        return tracking_details(group,case,row,events,data) | value

    return evaluate_scripts(paths,cases,root,cpu,capture=captures,example=example,
                            fail_fast=fail_fast,trace_metrics=summarize)


def assess(paths,suites,root,cpu):
    result = dict(switches=[], missed=[], seconds={})
    for suite,cases in suites.items():
        started = perf_counter()
        rows = []
        for batch in by_duration(cases):
            trial, _, changes, misses, _ = run_batch(paths,batch,root,cpu,fail_fast=True,values='dynamic' in suites)
            rows.extend(trial)
            result['switches'].extend(changes)
            result['missed'].extend(misses)
            errors = [r for r in trial if r['termination'] in INVALID]
            if errors:
                result['error'] = errors
                break
        result[suite] = rows
        result['seconds'][suite] = perf_counter()-started
        if 'error' in result:
            break
    result['latency'] = aggregate_latency(result['switches'])
    if 'error' not in result and 'dynamic' in suites:
        result.update(scores(result))
    return result


def periodic(directory,root,iteration):
    out = directory.parent
    baseline = json.loads((out/'preflight.json').read_text())['baseline']
    file = directory/'evaluation.json'
    ledger = json.loads(file.read_text()) if file.is_file() else dict(milestones={},cycles={},best={'best_dynamic':0})
    key = str(iteration)
    if key in ledger['cycles']:
        if ledger['cycles'][key].get('stop'):
            raise FloatingPointError(f'周期 {iteration} 的严重异常仍需处理')
        return
    suites = selection_cases()
    if iteration in (100,250,750):
        suites = {'short':suites['short']}
    checkpoint = directory/'checkpoints'/f'iter_{iteration:04d}.pt'
    record = assess({'candidate':('online',checkpoint)},suites,root,solver())
    if 'error' not in record:
        # 三组串行执行，先对照第零轮公开的工况、落脚数和改令时钟。
        trial_keys = ('case','seed','perturb','duration_s','planned','end_double_support','end_gait_kind')
        conditions = lambda rows: [(*[r[k] for k in trial_keys],tuple(r['command'])) for r in rows]
        for suite in suites:
            if conditions(baseline[suite]) != conditions(record[suite]):
                record['error'] = [{'suite':suite, 'reason':'参考计划与公共基线不一致'}]
                break
        switch_keys = ('case','seed','perturb','requested_tick','request','effective_tick','version')
        clocks = lambda r: [tuple(x[k] for k in switch_keys) for x in r['switches']]
        if 'dynamic' in suites and clocks(baseline)!=clocks(record):
            record['error'] = [{'reason':'实际消费指令与公共时钟不一致'}]
    ledger['milestones'][key] = record
    candidates = {0:baseline} | {int(k):v for k,v in ledger['milestones'].items() if 'rank' in v and not v.get('error')}
    rank = lambda k: (tuple(candidates[k]['rank']),-k)
    winner = max(candidates,key=rank)
    trained = max((k for k in candidates if k),key=rank,default=None)
    links = {'best_dynamic':winner}
    if trained is not None:
        links['best_trained'] = trained
    for alias,i in links.items():
        source = 'initial.pt' if i == 0 else f'iter_{i:04d}.pt'
        link_checkpoint(checkpoint.parent/source,checkpoint.parent/f'{alias}.pt')
    ledger['best'] = links
    invalid = bool(record.get('error'))
    ledger['cycles'][key] = dict(best=links, stop=invalid, stop_reason='invalid_evaluation' if invalid else None)
    write_json(file,ledger)
    if invalid:
        raise FloatingPointError(f'周期 {iteration} 出现严重物理或参考异常，已保留当前检查点')
    print(f'M6.2.3 {directory.name} 周期 {iteration}，正式候选 {winner}，组内最佳 {trained}',flush=True)


def d3_cohorts(labels):
    return {name:np.array([fn(r) for r in labels]) for name,fn in {
        'switch':lambda r:r['switch_window'],
        'steady':lambda r:not r['switch_window'],
        'G06':lambda r:r['case']=='WM_D3_G06',
        'normal':lambda r:not r['perturb'],
    }.items()}


@torch.no_grad()
def prepare_d3(out,root,cpu):
    cases = [scripted_case('WM_D3_G06',30,62361,62365,True,initial=GRID_CELLS[6][1],first_kind=0),
             scripted_case('WM_D3_normal',30,62362,62366,False,first_kind=1),
             scripted_case('WM_D3_both',30,62363,62367,True,first_kind=2)]
    observer = Capture(fixed=True)
    rows, _, commands, _, _ = evaluate_scripts({'M622':('online',M622)},cases,root,cpu,capture={'M622':observer})
    if any(r['termination'] in INVALID for r in rows):
        raise RuntimeError('D3 真值轨迹存在物理或参考异常')
    arrays, labels = observer.windows(rows,cases,observer.data())
    clocks = {c.name:[r['effective_tick'] for r in commands if r['case']==c.name] for c in cases}
    records, keep = [], []
    for values,label in zip(arrays,labels,strict=True):
        tick = label['tick']
        near = any(tick<=t+24 and tick+WIDTH>=t for t in clocks[label['case']])
        if near or tick%(4*WIDTH)==0:
            records.append(values)
            keep.append(label|dict(switch_window=near))
    with np.load(D0/'wm_diagnostic.npz',allow_pickle=False) as archive:
        scale = archive['scale']
    bundle = {k:np.stack([r[k] for r in records]) for k in records[0]} | dict(scale=scale)
    save_archive(out/D3_ARCHIVE,dict(windows=keep,checkpoint=str(M622.relative_to(REPO)),
                                     cases=[serialized(c) for c in cases],actual_switches=commands,dt=DT),bundle)
    counts = {key:int(value.sum()) for key,value in d3_cohorts(keep).items()}
    if not all(counts.values()):
        raise RuntimeError('D3 缺少正常、困难或改令轨迹窗口')
    print(f'D3 已冻结 {len(keep)} 个窗口，覆盖 {counts}',flush=True)
    return dict(windows=len(keep), cohorts=counts)


def fixed_diagnostic(out,wm,task):
    metrics = historical_wm(HISTORY,wm,task)
    d3 = fixed_predictions(out,wm,task,archive=D3_ARCHIVE,cohorts=d3_cohorts)
    return metrics | dict(datasets=metrics['datasets']|{'D3':d3})


def evaluate(out,root):
    info = json.loads((out/'preflight.json').read_text())
    if info['protocol'] != protocol():
        raise RuntimeError('复评协议与训练前锁定结果不一致')
    final = out/'final_evaluation'
    final.mkdir(parents=True,exist_ok=True)
    lock, archive = final/'selected.json', final/'gait_preview.npz'
    milestones = {}
    for branch in BRANCHES:
        run = out/branch
        if not (run/'train.exitcode').is_file() or (run/'train.exitcode').read_text().strip() != '0':
            raise RuntimeError(f'{branch.upper()} 未完成共同预算')
        ledger = json.loads((run/'evaluation.json').read_text())
        milestones[branch] = ledger['best']['best_trained']
    chosen = dict(checkpoints=milestones,protocol=info['protocol'])
    if lock.is_file():
        selected = json.loads(lock.read_text())
        if any(selected[key]!=value for key,value in chosen.items()):
            raise RuntimeError('复评权重或协议在续跑时变化')
    else:
        selected = chosen | dict(batches={})
        write_json(lock,selected)
    paths = {g:BASELINES[g] for g in ('A1750','M621')} | {'M622':('online',M622)}
    paths.update({g:('online',out/g/'checkpoints'/f'iter_{i:04d}.pt') for g,i in milestones.items()})

    def demo(group,case):
        return next((f'{tag}_{group}' for tag,v in EXAMPLES.items() if v==(case.name,case.seed,case.perturb)),None)

    def write_demo(media):
        meta, data = load_archive(archive)
        meta = dict(examples={k:list(v) for k,v in EXAMPLES.items()},checkpoints=milestones)
        data.update({f'{g}_{k}':x for g,track in media.items() for k,x in track.items()})
        save_archive(archive,meta,data)

    return write_final_batches(final,root,paths,final_cases(),selected,demo,write_demo,roll=run_batch)


def render(out,root):
    from .m623_visuals import render_final

    return render_final(out,root)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('periodic',))
    parser.add_argument('--group',choices=('online',),required=True)
    parser.add_argument('--iteration',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference-root',type=Path,default=REFERENCE_ROOT)
    parser.add_argument('--last',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        periodic(args.out,args.reference_root,args.iteration)
    except FloatingPointError:
        traceback.print_exc()
        return 76


if __name__=='__main__':
    sys.exit(main())
