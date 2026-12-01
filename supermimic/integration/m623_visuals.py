"""从冻结配对轨迹和训练指标生成 M6.2.3 曲线及同步视频。"""

import ast
import csv
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..kinematics import RobotKinematics
from ..rotations import mat_to_quat
from .m410_visuals import render_video
from .m48_evaluation import load_archive
from .m50_reference import load_clip, read_manifest
from .m53_metrics import ARMS


GROUPS = ('A1750', 'a', 'b', 'c')
STEPS = (100,250,500,750,1000)


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def tables(out):
    # 中断后续跑可能保留重复轮次，用最近一条更新的记录。
    history = {g:{int(r['joint_iteration']):r for r in read(out/g/'train.csv')} for g in GROUPS[1:]}
    cycles = {g:json.loads((out/g/'evaluation.json').read_text())['milestones'] for g in GROUPS[1:]}
    checkpoints = {g:{i:torch.load(out/g/'checkpoints'/f'iter_{i:04d}.pt',map_location='cpu',mmap=True,
                                weights_only=False)['progress']['prediction'] for i in STEPS} for g in GROUPS[1:]}
    return history, cycles, checkpoints


def figures(out, dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    history, cycles, checkpoints = tables(out)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pdf = Path(tmp)/dest.name
        with PdfPages(pdf) as output:
            def save(fig, axes):
                for ax in axes.flat:
                    ax.set_xlabel('Joint iteration')
                    ax.grid(alpha=.2)
                    ax.legend(loc='best')
                output.savefig(fig)
                plt.close(fig)

            fig, axes = plt.subplots(2,3,figsize=(12,7),layout='constrained')
            series = ('actor_reward_gradnorm','actor_weighted_bootstrap_gradnorm','pi_gradnorm',
                      'actor_grad_cosine','actor_update_norm','v_loss')
            labels = ('Reward gradient norm','Weighted bootstrap gradient norm','Total actor gradient norm',
                      'Gradient cosine','Actor update norm','Critic loss')
            for ax,key,label in zip(axes.flat,series,labels,strict=True):
                ax.set_title(label)
                for g in GROUPS[1:]:
                    x = [i for i in STEPS if history[g].get(i,{}).get(key)]
                    ax.plot(x,[float(history[g][i][key]) for i in x],marker='o',label=g.upper())
                    fixed = 'fixed_actor_total_gradnorm' if key=='pi_gradnorm' else 'fixed_'+key
                    f = [i for i in STEPS if history[g].get(i,{}).get(fixed)]
                    if f:
                        ax.plot(f,[float(history[g][i][fixed]) for i in f],linestyle='--',label=f'{g.upper()} fixed')
            save(fig,axes)

            fig, axes = plt.subplots(2,2,figsize=(11,8),layout='constrained')
            for ax,dataset in zip(axes.flat,('D0','D1','D2','D3'),strict=True):
                ax.set_title(dataset+' normalized state RMSE')
                for g in GROUPS[1:]:
                    for horizon,style in ((1,':'),(4,'-.'),(8,'--'),(16,'-')):
                        values = [checkpoints[g][i]['datasets'][dataset][f'step{horizon}']['normalized'] for i in STEPS]
                        ax.plot(STEPS,values,linestyle=style,label=f'{g.upper()} · {horizon}')
            save(fig,axes)

            fig, axes = plt.subplots(2,3,figsize=(12,7),layout='constrained')
            baseline = json.loads((out/'preflight.json').read_text())['baseline']
            for ax,(suite,key,scale,title) in zip(axes.flat,(
                ('short','complete',100,'Short task completion (%)'),
                ('dynamic','complete',100,'Dynamic task completion (%)'),
                ('dynamic','foot_rmse_m',1000,'Dynamic sole RMSE (mm)'),
                ('dynamic','value_bias',1,'Critic minus 100-step return'),
                ('dynamic','value_rmse',1,'Critic finite-return RMSE'),
                ('dynamic','value_spearman',1,'Critic return Spearman ρ'),
            ),strict=True):
                ax.set_title(title)
                for g in GROUPS[1:]:
                    x,y = [],[]
                    for i, record in [(0,baseline),*((int(k),r) for k,r in cycles[g].items())]:
                        values = [float(r[key]) for r in record.get(suite,[]) if r.get(key) is not None]
                        if values:
                            x.append(i)
                            y.append(mean(values)*scale)
                    ax.plot(x,y,marker='o',label=g.upper())
            save(fig,axes)
        pdf.replace(dest)


def render_final(out, root):
    final = out/'final_evaluation'
    archive = final/'gait_preview.npz'
    if not archive.is_file():
        raise RuntimeError('先完成独立闭环复评')
    info,data = load_archive(archive)
    trials,events = (read(final/f'{name}.csv') for name in ('trials','footsteps'))
    sections = []
    for tag, heading in (('G06','G06 · fixed command'),('dynamic','30 s · dynamic commands')):
        _,seed,_ = info['examples'][tag]
        sections.append((heading,seed,(tag,*GROUPS),132))

    def panels(panel_names, *_):
        tag = panel_names[0]
        case, seed, perturbed = info['examples'][tag]
        def chosen(r):
            return r['case']==case and int(r['seed'])==seed and (r['perturb']=='True')==perturbed
        rows = {r['group']:r for r in trials if chosen(r)}
        steps = {g:[r for r in events if r['group']==g and chosen(r)] for g in GROUPS}

        def track(group, prefix=''):
            p,R,q,foot = (data[f'{tag}_{group}_{prefix}{key}'] for key in ('p','R','q','foot'))
            quat = mat_to_quat(torch.as_tensor(R)).numpy()
            return dict(state=np.concatenate((p,quat,np.zeros_like(p),np.zeros_like(p),q),-1),feet=foot)

        plan = steps['A1750']
        overlay = dict(targets=np.asarray([ast.literal_eval(r['planned_xyz_m']) for r in plan]),
                       touch=np.asarray([float(r['planned_touch_s']) for r in plan]),
                       sides=np.asarray([int(r['foot']=='right') for r in plan]))
        ref = track('A1750','ref_')
        result = [ref|dict(title='M3.13-R2 reference',row=None)|overlay]
        for g in GROUPS:
            actual,r = track(g),rows[g]
            real,expected = actual['state'][:,13+np.ravel(ARMS)], ref['state'][:len(actual['state']),13+np.ravel(ARMS)]
            values = dict(steps=int(r['steps']),termination=r['termination'],
                          foot_position_rmse_m=float(r['foot_rmse_m'] or 'nan'),
                          root_xy_rmse_m=float(r['root_xy_rmse_m'] or 'nan'),
                          whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(real-expected).mean()))),
                          footsteps=[dict(actual_touchdown_s=float(e['actual_touch_s']) if e['matched']=='True' else None)
                                     for e in steps[g]])
            label = g if g=='A1750' else f'{g.upper()}{info["checkpoints"][g]}'
            result.append(actual|dict(title=label,row=values)|overlay)
        return result

    figures(out,final/'figures.pdf')
    clip = load_clip(read_manifest()['train'][1],RobotKinematics('cpu'),'cpu',root,'train')
    return render_video({}, {}, clip, final/'continuous_gait.mp4',sections=sections,panels_from=panels,
                        banner='Roban M6.2.3',panel_clock=True,follow_reference=True)
