"""冻结 D0–D3 复评、课程放行和统一检查点排行。"""

from collections import Counter
import csv
from dataclasses import replace
import json
from statistics import mean

import torch

from ..motion import CONTROL_DT as DT
from .m60_evaluation import Case
from .m60_task import solver
from .m60_training import link_checkpoint, write_json
from .m622_dynamic import ScriptedCase, serialized
from .m63_evaluation import final_cases
from .m63_reference import finite_case
from .m631_unified import paired_batch
from .m64_domain import ExpansionGenerator, MODES, scripted_catalogue


PERIODIC_SEEDS = ((64071,False),(64073,True))
HOLDOUT_SEEDS = ((64091,False),(64093,True))
ARTIFACT = 'evaluation.json'


def split_catalogue(catalogue):
    train, held = {}, {}
    for mode, bands in catalogue.items():
        train[mode], held[mode] = [], []
        for j, band in enumerate(bands):
            # 留出已过参考验收的组合。旧参数域使用原冻结种子另测。
            index = len(band)//2
            omit = j>0 and len(band)>1
            held[mode].append(band[index:index+1] if omit else [])
            train[mode].append([c for i,c in enumerate(band) if not omit or i!=index])
    return train,held


def fixed_panel(domain, pools, bands, seeds, seconds=None):
    suite = []
    for seed,perturb in seeds:
        for mode in MODES:
            for band in bands:
                if not pools[mode][band]:
                    continue
                length,frequency,yaw = pools[mode][band][len(pools[mode][band])//2]
                for sign in ((1,-1) if yaw else (1,)):
                    name = f'{domain}_{mode}_b{band}_{seconds or "short"}_{sign:+d}'
                    cmd = (length, frequency, sign*yaw)
                    case = (Case(name,cmd,round(seconds/DT),seed,0,perturb)
                            if seconds else finite_case(name,cmd,seed,perturb))
                    suite.append((f'{domain}{band}' if domain=='D1' else domain,case))
    return suite


def mixed_panel(cfg, catalogue, seeds):
    # 长改令序列使用不同于采集和网格验收的固定随机源。
    local = cfg | dict(expansion=cfg['expansion'] | dict(preflight_seed=seeds[0][0]))
    return [('D3', replace(case, seed=seed, perturb=perturb))
            for seconds in (60,120)
            for case,(seed,perturb) in zip(scripted_catalogue(
                catalogue, local, count=len(seeds), duration=round(seconds/DT)), seeds, strict=True)]


def freeze(cfg, catalogue, train, held):
    old = final_cases(cfg)
    historical = []
    for mode,cases in old.items():
        for c in cases:
            if c.finite and c.seed in (63711,63719) and (c.name in ('F1','F2','F3') or '_grid_1_1_' in c.name
                                                       and mode in ('turning','spin')):
                historical.append(('D0',c))
    continuous = [('D0',c) for cases in old.values() for c in cases
                  if not c.finite and c.steps==1500 and c.seed==63711]
    short = historical+fixed_panel('D1',train,(1,2),PERIODIC_SEEDS)+fixed_panel('D2',held,(3,),PERIODIC_SEEDS)
    full = (continuous+fixed_panel('D1',train,(1,2),PERIODIC_SEEDS[:1],30)
            +fixed_panel('D2',held,(2,3),PERIODIC_SEEDS[:1],30)+mixed_panel(cfg,catalogue,PERIODIC_SEEDS))
    holdout = (fixed_panel('D0',train,(0,),HOLDOUT_SEEDS)+fixed_panel('D0',train,(0,),HOLDOUT_SEEDS,30)
               +fixed_panel('D1',train,(1,2),HOLDOUT_SEEDS,30)+fixed_panel('D2',held,(1,2,3),HOLDOUT_SEEDS,30)
               +mixed_panel(cfg,catalogue,HOLDOUT_SEEDS))
    return {k:[dict(suite=s,**serialized(c)) for s,c in v]
            for k,v in (('short',short),('full',full),('holdout',holdout))}


def unpack(values):
    for record in values:
        args = dict(record)
        suite = args.pop('suite')
        args['command'] = tuple(args['command'])
        cls = ScriptedCase if 'switches' in args else Case
        if cls is ScriptedCase:
            args['switches'] = tuple((tick,kind,tuple(cmd)) for tick,kind,cmd in args['switches'])
        yield suite,cls(**args)


def mode_of(command):
    length, _, yaw = command
    return 'forward' if not yaw else ('turning' if length else 'spin')


def d0_baseline(path, protocol):
    with path.open(newline='') as stream:
        raw = {(r['case'],int(r['seed'])):r for r in csv.DictReader(stream)
               if r['group']=='J4500' and r['cohort']=='frozen'}
    baseline = {}
    for key in ('short','full'):
        cases = [c for _,c in unpack([x for x in protocol[key] if x['suite']=='D0'])]
        counts = {}
        for mode in MODES:
            rows = [raw[(c.name,c.seed)] for c in cases if mode_of(c.command)==mode]
            counts[mode] = dict(survival=sum(r['survived']=='True' for r in rows)/len(rows),
                                match=sum(int(r['matched']) for r in rows)/sum(int(r['planned']) for r in rows))
        baseline[key] = counts
    return baseline


def totals(rows):
    keys = ('foot_rmse_m','root_xy_rmse_m','root_z_rmse_m','root_tilt_rmse_deg','root_heading_rmse_deg',
            'axial_speed_m_s','yaw_rate_rad_s','turn_radius_m','center_drift_m','max_center_drift_m',
            'swing_clearance_mean_m','continuous_load_s','touchdown_timing_rms_s','loaded_segment_slide_mean_mm',
            'upper_acc','lower_acc','upper_jerk','lower_jerk','action_rate_rms')
    return dict(cases=len(rows), survived=sum(r['survived'] for r in rows),complete=sum(r['complete'] for r in rows),
                planned=sum(r['planned'] for r in rows),matched=sum(r['matched'] for r in rows),
                **{k:mean(v) for k in keys if (v := [r[k] for r in rows if r.get(k) is not None])})


def grouping(rows):
    groups = {}
    for r in rows:
        domain = r['suite']
        mode = mode_of(r['command']) if domain!='D3' else 'dynamic'
        sign = '+' if r['command'][2]>0 else ('-' if r['command'][2]<0 else '0')
        label = f'{domain}/{mode}/{sign}/{round(r["duration_s"]) if r["duration_s"]>=20 else "short"}'
        groups.setdefault(label,[]).append(r)
    return {k:totals(v) for k,v in groups.items()}


def gate(stage, short, full, baseline, severe):
    reviews = {}
    for label, rows in (('short',short),('full',full)):
        if not rows:
            continue
        old = [r for r in rows if r['suite']=='D0']
        if old:
            for mode in MODES:
                g = totals([r for r in old if mode_of(r['command'])==mode])
                b = baseline[label][mode]
                observed = g['survived']/g['cases'],g['matched']/max(1,g['planned'])
                limit = max(.80,b['survival']-.10),max(.65,b['match']-.12)
                reviews[f'D0/{label}/{mode}'] = dict(observed=observed,limit=limit,
                                                     accepted=all(x>=y for x,y in zip(observed,limit,strict=True)))
    targeted = 'D11' if stage<=1 else 'D12'
    for mode in MODES:
        rows = [r for r in short if r['suite']==targeted and mode_of(r['command'])==mode]
        g = totals(rows)
        observed = g['survived']/g['cases'],g['matched']/max(1,g['planned'])
        limit = .75,.65
        reviews[f'{targeted}/{mode}'] = dict(observed=observed,limit=limit,
                                               accepted=all(x>=y for x,y in zip(observed,limit,strict=True)))
    return dict(accepted=not severe and all(v['accepted'] for v in reviews.values()), checks=reviews)


def periodic(out,root,iteration,last=False):
    info = json.loads((out/'preflight.json').read_text())
    frozen = info['evaluation']
    directory = out/'online_multidirectional'
    checkpoint = directory/'checkpoints'/f'iter_{iteration:04d}.pt'
    ledger = directory/ARTIFACT
    runs = json.loads(ledger.read_text()) if ledger.is_file() else dict(cycles={},best={})
    if str(iteration) in runs['cycles']:
        return
    ck = torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    stage = ck['progress']['sampling_state']['stage']
    del ck
    paths = {f'J{iteration}':checkpoint}
    cpu = solver()
    pack = lambda entries: paired_batch(list(unpack(entries)),paths,root,cpu,capture=False,
                                         generator_type=ExpansionGenerator)[0]
    short = pack(frozen['short'])
    full = last or iteration%info['effective_cfg']['long_evaluation_every']==0
    expanded = pack(frozen['full']) if full else {k:[] for k in short}
    rows = short['trials']+expanded['trials']
    severe = [(r['suite'],r['case'],r['termination']) for r in rows
              if r['termination'] in ('reference_error','physics_error')]
    changes = expanded['commands']
    recovered = [r['settling_ms']/1000 for r in changes if r['settling_ms'] is not None]
    reasons = {}
    for foot in short['footsteps']+expanded['footsteps']:
        _,_,yaw = foot['command']
        mode = mode_of(foot['command'])
        if foot['suite']=='D3' or foot['matched']:
            continue
        sign = '+' if yaw>0 else ('-' if yaw<0 else '0')
        key = '/'.join((foot['suite'],mode,sign,foot['foot']))
        reasons.setdefault(key,Counter()).update(foot['reasons'])
    groups = grouping(rows)
    entry = dict(stage=stage,full=full,groups=groups,gate=gate(stage,short['trials'],expanded['trials'],
                                                           info['d0_baseline'],severe),
                 severe=severe, failures=reasons,
                 recovery=dict(requested=len(changes),recovered=len(recovered),
                               mean_s=mean(recovered) if recovered else None))
    runs['cycles'][str(iteration)] = entry
    if full and not severe:
        long = [g for k,g in groups.items() if not k.endswith('/short')]
        old = [g for k,g in groups.items() if k.startswith('D0/')]
        surv = [g['survived']/g['cases'] for g in long]
        rate = lambda g: g['matched']/max(1,g['planned'])
        score = [min(surv),mean(surv),len(recovered)/max(1,len(changes)),min(map(rate,old)),
                 mean(map(rate,groups.values())),mean(g['complete']/g['cases'] for g in groups.values())]
        for alias in (f'best_stage{stage}', 'best_unified'):
            if alias not in runs['best'] or score>runs['best'][alias]['score']:
                link_checkpoint(checkpoint,directory/'checkpoints'/f'{alias}.pt')
                runs['best'][alias] = dict(iteration=iteration,score=score)
    write_json(ledger,runs)
    print(f'M6.4 周期评估 {iteration}，{len(rows)} 试次，课程门槛 {entry["gate"]["accepted"]}',flush=True)
