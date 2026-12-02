"""在训练前留出的 D0–D3 协议上比较统一策略与初始化权重。"""

import ast
import json
from pathlib import Path
from time import perf_counter

from ..motion import CONTROL_DT as DT
from .m48_evaluation import load_archive,save_archive
from .m50_reference import REPO
from .m52_online import write_results
from .m60_task import solver
from .m60_training import write_json
from .m631_unified import FILES,paired_batch,read_rows,verify_jobs
from .m64_domain import ExpansionGenerator
from .m64_evaluation import HOLDOUT_SEEDS,unpack


def examples(cases):
    seed = HOLDOUT_SEEDS[0][0]
    requests = (
        ('old_forward', 'D0_forward_b0_short_+1', None),
        ('edge_forward', 'D2_forward_b3_30_+1', 15),
        ('edge_turn', 'D2_turning_b3_30_+1', 20),
        ('edge_spin', 'D2_spin_b3_30_-1', 30),
        ('dynamic', 'mix_3000_000', None),
    )
    available = {(c.seed,c.name) for _,c in cases}
    return {(seed, case):(label, None if seconds is None else round(seconds/DT))
            for label,case,seconds in requests if (seed, case) in available}


def evaluate(out,root,cfg):
    run = out/'online_multidirectional'
    if (run/'train.exitcode').read_text().strip()!='0':
        raise RuntimeError('独立终评需要正式训练正常退出')
    ledger = json.loads((run/'evaluation.json').read_text())
    best = ledger['best']['best_unified']['iteration']
    final = max(map(int,ledger['cycles']))
    folder = run/'checkpoints'
    paths = {f'J{cfg["source_iteration"]}':REPO/cfg['source'],f'J{best}':folder/'best_unified.pt'}
    if final!=best:
        paths[f'J{final}'] = folder/'last.pt'
    data = json.loads((out/'preflight.json').read_text())
    locked = data['evaluation']['holdout']
    cases = list(unpack(locked))
    selected_examples = examples(cases)
    if len(selected_examples)!=5:
        raise ValueError('终评回放用例缺失')
    dest = out/'final_evaluation'
    dest.mkdir(parents=True,exist_ok=True)
    manifest = dict(checkpoints={k:str(v.relative_to(REPO)) for k,v in paths.items()},
                    cases=locked,periodic_winner=f'J{best}',final=f'J{final}')
    index = dest/'selection.json'
    lock = json.loads(index.read_text()) if index.is_file() else dict(manifest,batches={})
    if any(lock[k]!=v for k,v in manifest.items()):
        raise ValueError('终评轨迹须沿用同一协议与检查点')
    todo = dict(short=[x for x in cases if x[1].finite],long=[x for x in cases if not x[1].finite])
    raw = {k:[r for r in read_rows(dest/f'{k}.csv') if r['batch'] in lock['batches']] for k in FILES}
    verify_jobs(lock,raw,todo)
    write_json(index,lock)
    cpu = solver()
    archive = dest/'gait_preview.npz'
    for batch, items in todo.items():
        if batch in lock['batches']:
            continue
        clock = perf_counter()
        print(f'M6.4 独立终评 {batch}，CUDA 配对共 {len(items)*len(paths)} 个环境',flush=True)
        payload, tracks = paired_batch(items,paths,root,cpu,capture=True,generator_type=ExpansionGenerator,
                                       preview_limits=selected_examples)
        for k,v in payload.items():
            raw[k].extend(dict(batch=batch,**r) for r in v)
            if v:
                write_results(dest/f'{k}.csv',raw[k])
        _,previous = load_archive(archive)
        preview = {label:dict(seed=seed,case=case) for (seed,case),(label,_) in selected_examples.items()}
        save_archive(archive,dict(examples=preview),previous | tracks)
        lock['batches'][batch] = {k:len(v) for k,v in payload.items()}
        write_json(index,lock)
        print(f'M6.4 独立终评 {batch} 完成，耗时 {perf_counter()-clock:.1f}s',flush=True)


def render(out,root,policy=None):
    import numpy as np
    import torch

    from ..kinematics import RobotKinematics
    from ..rotations import mat_to_quat
    from .m410_visuals import render_video
    from .m50_reference import load_clip,read_manifest
    from .m53_metrics import ARMS

    dest = out/'final_evaluation'
    lock = json.loads((dest/'selection.json').read_text())
    if set(lock['batches'])!={'short','long'}:
        raise RuntimeError('请先完成独立终评')
    winner = policy or lock['periodic_winner']
    if winner not in lock['checkpoints']:
        raise ValueError(f'复评不存在权重 {winner}')
    media,tracks = load_archive(dest/'gait_preview.npz')
    rows = {(int(r['seed']),r['case']):r for r in read_rows(dest/'trials.csv') if r['group']==winner}
    events = read_rows(dest/'footsteps.csv')
    titles = dict(old_forward='D0 · Forward start and stop',edge_forward='D2 · Boundary forward',
                  edge_turn='D2 · Boundary turn',edge_spin='D2 · Boundary spin',dynamic='D3 · Mixed commands')

    def panels(names,*_):
        label = names[0]
        key = media['examples'][label]
        row = rows[key['seed'],key['case']]

        def track(group):
            p,R,q,foot = (tracks[f'{group}_{label}_{k}'] for k in ('p','R','q','foot'))
            quat = mat_to_quat(torch.as_tensor(R)).numpy()
            return dict(state=np.concatenate((p,quat,np.zeros_like(p),np.zeros_like(p),q),-1),feet=foot)

        actual,ref = track(winner),track('ref')
        shown = (len(ref['state'])-1)*DT
        steps = [r for r in events if r['group']==winner and r['case']==key['case'] and
                 int(r['seed'])==key['seed'] and float(r['planned_touch_s'])<=shown+1e-9]
        markers = dict(targets=np.asarray([ast.literal_eval(r['planned_xyz_m']) for r in steps]),
                       touch=np.asarray([float(r['planned_touch_s']) for r in steps]),
                       sides=np.asarray([int(r['foot']=='right') for r in steps]))
        arm = 13+np.ravel(ARMS)
        delta = actual['state'][:,arm]-ref['state'][:len(actual['state']),arm]
        metrics = dict(steps=int(row['steps']),termination=row['termination'],
                       foot_position_rmse_m=float(row['foot_rmse_m']),root_xy_rmse_m=float(row['root_xy_rmse_m']),
                       whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(delta).mean()))),
                       footsteps=[dict(actual_touchdown_s=float(r['actual_touch_s']) if r['matched']=='True' else None)
                                  for r in steps])
        caption = f'{float(row["duration_s"]):.1f} s 试次 · 足部 RMSE {1000*float(row["foot_rmse_m"]):.1f} mm'
        return [ref | markers | dict(title='M3.14.1-F Reference',row=None),
                actual | markers | dict(title=f'M6.4 {winner}',row=metrics,caption=caption)]

    clip = load_clip(read_manifest()['train'][1],RobotKinematics('cpu'),'cpu',root,'train')
    sections = [(title,media['examples'][k]['seed'],(k,'policy'),132) for k,title in titles.items()]
    render_video({}, {}, clip, dest/'comparison.mp4', sections=sections,panels_from=panels,
                 banner=f'Roban M6.4 {winner}',panel_clock=True,follow_reference=True)
