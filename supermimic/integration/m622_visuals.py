"""训练后从配对归档绘制改令响应与网格对比。"""

import ast
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..kinematics import RobotKinematics
from ..motion import CONTROL_DT as DT
from ..rotations import mat_to_quat
from .m410_visuals import render_video
from .m48_evaluation import load_archive
from .m50_reference import load_clip, read_manifest
from .m53_metrics import ARMS
from .m61_sampling import HIGH, LOW


GROUPS=('A1750','M61','M621','M622')


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def render_final(out,root):
    final=out/'final_evaluation'
    archive = final/'gait_preview.npz'
    if not archive.is_file():
        raise RuntimeError('先完成最终独立复评并保留配对轨迹')
    info,data=load_archive(archive)
    alias = info.get('official_iteration') == 0
    title = dict(zip(GROUPS, ('A1750 / Best' if alias else 'A1750', 'M6.1-750', 'M6.2.1-1000',
                             f'M6.2.2-{info["iteration"]}' + (' (fine-tuned)' if alias else '')), strict=True))
    trials=read(final/'trials.csv')
    chosen=lambda r:r['case']==info['case'] and int(r['seed'])==info['seed'] and (r['perturb']=='True')==info['perturb']
    rows={r['group']:r for r in trials if chosen(r)}
    events = [r for r in read(final/'footsteps.csv') if chosen(r)]
    footsteps = {g:[r for r in events if r['group'] == g] for g in GROUPS}
    changes=[r for r in read(final/'commands.csv') if chosen(r) and r['group']=='A1750']
    def track(group,prefix=''):
        p,R,q,foot=(data[f'{group}_{prefix}{key}'] for key in ('p','R','q','foot'))
        quat=mat_to_quat(torch.as_tensor(R)).numpy()
        return dict(state=np.concatenate((p,quat,np.zeros_like(p),np.zeros_like(p),q),-1),feet=foot)
    plan=footsteps['A1750']
    overlay=dict(targets=np.asarray([ast.literal_eval(r['planned_xyz_m']) for r in plan]),
                 touch=np.asarray([float(r['planned_touch_s']) for r in plan]),
                 sides=np.asarray([int(r['foot']=='right') for r in plan]))
    ref=track('A1750','ref_')
    def panels(*_):
        result=[ref|dict(title='M3.13-R2 reference',row=None)|overlay]
        for group in GROUPS:
            actual,row=track(group),rows[group]
            arm=np.ravel(ARMS)
            delta=actual['state'][:,13+arm]-ref['state'][:len(actual['state']),13+arm]
            metrics=dict(steps=int(row['steps']),termination=row['termination'],
                         foot_position_rmse_m=float(row['foot_rmse_m'] or 'nan'),
                         root_xy_rmse_m=float(row['root_xy_rmse_m'] or 'nan'),
                         whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(delta).mean()))),
                         footsteps=[dict(actual_touchdown_s=float(e['actual_touch_s']) if e['matched']=='True' else None)
                                    for e in footsteps[group]])
            result.append(actual|dict(title=title[group],row=metrics)|overlay)
        return result
    plot(final,trials,changes,data,title)
    clip=load_clip(read_manifest()['train'][1],RobotKinematics('cpu'),'cpu',root,'train')
    render_video({}, {}, clip, final/'continuous_gait.mp4',
                 sections=[('30 s · dynamic commands',info['seed'],('reference',*GROUPS),132)],
                 panels_from=panels,banner='Roban M6.2.2',panel_clock=True,follow_reference=True)


def plot(final,trials,changes,data,titles):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with TemporaryDirectory(dir=final) as tmp:
        pdf=Path(tmp)/'figures.pdf'
        with PdfPages(pdf) as output:
            fig, axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
            for group in GROUPS:
                actual,reference=data[f'{group}_foot'],data[f'{group}_ref_foot']
                t=np.arange(len(actual))*DT
                axes[1].plot(t,np.sqrt(np.square(actual-reference[:len(actual)]).sum(-1).mean(-1))*1000,
                             label=titles[group],alpha=.8)
                R,ref=data[f'{group}_R'],data[f'{group}_ref_R'][:len(actual)]
                tilt=np.rad2deg(np.arccos(np.clip((R[...,2]*ref[...,2]).sum(-1),-1,1)))
                axes[2].plot(t,tilt,alpha=.8)
            command=[ast.literal_eval(changes[0]['old']),*[ast.literal_eval(v['request']) for v in changes]]
            ticks=[0,*[int(v['effective_tick']) for v in changes],len(data['A1750_ref_foot'])-1]
            axes[0].step(np.array(ticks)*DT,[v[0] for v in command]+[command[-1][0]],where='post',color='#3274a1')
            axis_hz=axes[0].twinx()
            axis_hz.step(np.array(ticks)*DT,[v[1] for v in command]+[command[-1][1]],where='post',color='#cd7238')
            axis_hz.set_ylabel('Frequency (Hz)',color='#cd7238')
            for axis in axes:
                for r in changes:
                    axis.axvspan(int(r['requested_tick'])*DT,int(r['effective_tick'])*DT,color='gray',alpha=.14)
            axes[0].set_ylabel('Step length (m)',color='#3274a1')
            axes[1].set_ylabel('Sole error (mm)')
            axes[1].legend()
            axes[2].set(ylabel='Root tilt error (deg)',xlabel='Time (s)')
            axes[0].set_title('Dynamic command response | shaded: request to effective reference')
            output.savefig(fig)
            plt.close(fig)

            fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
            squares={}
            for group in GROUPS:
                bins=[[] for _ in range(49)]
                for row in trials:
                    if row['suite']=='grid' and row['group']==group and row['foot_rmse_m']:
                        bins[int(row['case'][1:])].append(float(row['foot_rmse_m'])*1000)
                squares[group]=np.array([np.mean(x) if x else np.nan for x in bins]).reshape(7,7)
            top=max(float(np.nanmax(x)) for x in squares.values())
            lengths=np.linspace(LOW[0],HIGH[0],7)
            frequencies=np.linspace(LOW[1],HIGH[1],7)
            # 每个网格色块中心对齐真正执行的指令。
            half_length=(lengths[1]-lengths[0])/2
            half_frequency=(frequencies[1]-frequencies[0])/2
            extent=(lengths[0]-half_length,lengths[-1]+half_length,
                    frequencies[0]-half_frequency,frequencies[-1]+half_frequency)
            fig.suptitle('7 × 7 gait grid | four paired trials per cell')
            for ax,group in zip(axes.flat,GROUPS,strict=True):
                im=ax.imshow(squares[group],origin='lower',extent=extent,
                             aspect='auto',vmin=0,vmax=top,cmap='viridis')
                ax.set(title=titles[group],xlabel='Step length (m)',ylabel='Frequency (Hz)',
                       xticks=lengths,yticks=frequencies)
            fig.colorbar(im,ax=list(axes.flat),label='Sole RMSE (mm)')
            output.savefig(fig)
            plt.close(fig)
        pdf.replace(final/'figures.pdf')
