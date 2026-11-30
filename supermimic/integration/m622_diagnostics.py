"""共用 D0 尺度，固定 M6.2.1 连续闭环和动态改令闭环。"""

from time import perf_counter

import numpy as np
import torch

from roban_motion.m313_reward import make_task

from ..networks import WorldModel
from .m48_evaluation import save_archive
from .m50_reference import REPO
from .m60_task import FUTURE, load_source
from .m60_training import DEVICE, update_info
from .m61_evaluation import GRID_CELLS, INVALID, continuous_long
from .m621_diagnostics import Capture, WIDTH, fixed_predictions
from .m622_dynamic import scripted_case, serialized
from .m622_evaluation import BASELINES, evaluate_scripts
from .m622_task import config_for


D0 = REPO/'outputs/m6_2_1'
DYNAMIC_ARCHIVE = 'wm_dynamic.npz'


def diagnostic_cohorts(labels):
    return {key:np.array([check(r) for r in labels]) for key,check in {
        'D1':lambda r:r['dataset']=='D1',
        'D2':lambda r:r['dataset']=='D2',
        'D2_switch':lambda r:r['dataset']=='D2' and r['switch_window'],
        'D2_steady':lambda r:r['dataset']=='D2' and not r['switch_window']
    }.items()}


@torch.no_grad()
def fixed_diagnostic(out,wm,task):
    d0=fixed_predictions(D0,wm,task)
    d12=fixed_predictions(out,wm,task,archive=DYNAMIC_ARCHIVE,cohorts=diagnostic_cohorts)
    parts=d12['by_case']
    return {k:v for k,v in d0.items() if k!='by_case'}|dict(
        datasets={'D0':d0,'D1':parts['D1'],'D2':parts['D2']},
        switch={'D2_switch':parts['D2_switch'],'D2_steady':parts['D2_steady']})


@torch.no_grad()
def prepare(out,root,cpu):
    fixed=continuous_long(tuple((f'F_D1_{i}',GRID_CELLS[i][1],30) for i in (6,24)),(62481,),perturb=True)
    dynamic=[scripted_case(f'D_D2_{i}',30,62490+i,62510+i//2,bool(i%2),
                           initial=GRID_CELLS[6][1] if i<2 else None,first_kind=i%3) for i in range(4)]
    records,labels,definitions=[],[],{}
    at=perf_counter()
    for dataset,cases,group,model in (('D1',fixed,'M621',BASELINES['M621']),
                                      ('D2',dynamic,'A1750',BASELINES['A1750'])):
        observer=Capture(fixed=True)
        rows,_,changes,_,_=evaluate_scripts({group:model},cases,root,cpu,capture={group:observer})
        if any(r['termination'] in INVALID for r in rows):
            raise RuntimeError(f'{dataset} 诊断闭环出现物理或参考异常')
        samples, info=observer.windows(rows,cases,observer.data())
        active={}
        for change in changes:
            active.setdefault((change['case'],change['seed'],change['perturb']),[]).append(change['effective_tick'])
        for values,label in zip(samples,info,strict=True):
            tick=label['tick']
            times=active.get((label['case'],label['seed'],label['perturb']),[])
            near=any(tick<=t+24 and tick+WIDTH>=t for t in times)
            if near or tick%(4*WIDTH)==0:
                records.append(values)
                labels.append(label|dict(dataset=dataset,switch_window=near))
        definitions[dataset]=dict(checkpoint=group,cases=[serialized(c) for c in cases], actual_switches=changes)
        print(f'{dataset} 固定窗 {sum(r["dataset"]==dataset for r in labels)} 个',flush=True)
    with np.load(D0/'wm_diagnostic.npz',allow_pickle=False) as original:
        scale=original['scale']
    bundle={k:np.stack([r[k] for r in records]) for k in records[0]}|dict(scale=scale)
    save_archive(out/DYNAMIC_ARCHIVE,dict(windows=labels,definition=definitions,dt=.02,
                 reference_nodes=FUTURE+1,scale='沿用 D0 中 A1750 的尺度'),bundle)
    ck,_,_,original=load_source('online',config_for(),DEVICE,root)
    task=make_task(original)
    wm=WorldModel(terrain_provider=task.terrain).cuda().eval()
    results={}
    for name,(_,path) in BASELINES.items():
        saved=ck if path is None else torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        wm.load_state_dict(saved['wm'])
        results[name]=fixed_diagnostic(out,wm,task)
    update_info(out/'preflight.json','wm_diagnostics',dict(seconds=perf_counter()-at,models=results))
    print('D0/D1/D2 与历史 WM 已锁定',flush=True)
