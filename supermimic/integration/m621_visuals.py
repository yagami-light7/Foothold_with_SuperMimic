"""从锁定后的轨迹和 CSV 生成长段对照视频及曲线。"""

import ast
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..kinematics import RobotKinematics
from ..rotations import mat_to_quat
from .m410_visuals import render_video
from .m48_evaluation import load_archive
from .m50_reference import load_clip, read_manifest
from .m53_metrics import ARMS
from .m621_task import RUN


MODEL_NAMES = ('A1750', 'M61-750', 'M621')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def figures(out, destination, trials, selected):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    run = out/RUN
    preflight = json.loads((out/'preflight.json').read_text())
    ledger = json.loads((run/'evaluation.json').read_text())
    train = read_csv(run/'train.csv')
    with TemporaryDirectory(dir=destination.parent) as scratch:
        temporary = Path(scratch)/destination.name
        with PdfPages(temporary) as pdf:
            fig, panels = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
            for panel, fields in zip(panels.flat, (('wm_loss',), ('v_loss',), ('pi_gradnorm',),
                    ('sim_rew',), ('collection_fps', 'total_fps'), ('foot_rmse_m', 'root_rmse_m')), strict=True):
                for key in fields:
                    panel.plot([int(r['iteration']) for r in train], [float(r[key] or 'nan') for r in train], label=key)
                panel.axvline(selected+int(next(r for r in train if r['stage'] == 'joint')['iteration'])-1,
                              color='#42885f', linestyle='--')
                panel.set_xlabel('Total update')
                panel.legend(fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)

            fig, panels = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
            records = sorted((int(k), r) for k, r in ledger['milestones'].items() if 'rank' in r)
            for panel, index, label in zip(panels.flat, (1, 2, 3, 5),
                                           ('Long survival', 'Long matching', 'Worst long cell', 'Short complete')):
                panel.plot([n for n, _ in records], [100*r['rank'][index] for _, r in records], 'o-')
                panel.axhline(100*preflight['selection_zero']['monitor'][index], color='gray', linestyle='--')
                panel.set(xlabel='Joint update', ylabel=f'{label}, %')
            pdf.savefig(fig)
            plt.close(fig)

            fig, panels = plt.subplots(2, 3, figsize=(12, 6), layout='constrained')
            phases = ('early', 'middle', 'late')
            metrics = (('foot_rmse_m', 1000, 'Sole RMSE, mm'), ('root_xy_rmse_m', 1000, 'Root XY RMSE, mm'),
                       ('root_z_rmse_m', 1000, 'Root Z RMSE, mm'), ('plan_load_fraction', 100, 'Bearing, %'),
                       ('cumulative_slide_m', 1000, 'Cumulative slide, mm'))
            for ax, (key, scale, name) in zip(panels.flat, metrics):
                for model in MODEL_NAMES:
                    subset = [r for r in trials if r['group'] == model and r['case'] == 'L_G06_30'
                              and r['suite'] == 'continuous_long']
                    ax.plot(phases, [np.mean([float(r[f'{phase}_{key}']) for r in subset if r[f'{phase}_{key}']])*scale
                                     for phase in phases], 'o-', label=model)
                ax.set_ylabel(name)
                ax.legend(fontsize=8)
            panels.flat[-1].axis('off')
            fig.suptitle('G06 · 30 s · paired reset')
            pdf.savefig(fig)
            plt.close(fig)
        temporary.replace(destination)


def render_final(out, root):
    final = out/'final_evaluation'
    metadata, data = load_archive(final/'gait_preview.npz')
    if not metadata:
        raise RuntimeError('需要先执行最终独立复评')
    case, seed, biased = metadata['case'], metadata['seed'], metadata['perturb']
    iteration = metadata['iteration']
    trials = read_csv(final/'trials.csv')
    names = dict(zip(MODEL_NAMES, ('A1750', 'M6.1-750', f'M6.2.1-{iteration}'), strict=True))

    def chosen(row):
        return row['case'] == case and int(row['seed']) == seed and (row['perturb'] == 'True') == biased

    footfalls = [r for r in read_csv(final/'footsteps.csv') if chosen(r)]
    events = {g: [r for r in footfalls if r['group'] == g] for g in MODEL_NAMES}
    chosen_trials = {r['group']: r for r in trials if chosen(r)}
    plan = dict(targets=np.array([ast.literal_eval(r['planned_xyz_m']) for r in events['A1750']]),
                touch=np.array([float(r['planned_touch_s']) for r in events['A1750']]),
                sides=np.array([int(r['foot'] == 'right') for r in events['A1750']]))
    clip = load_clip(read_manifest()['train'][1], RobotKinematics('cpu'), 'cpu', root, 'train')

    def track(group, prefix=''):
        p, r, q, feet = (data[f'{group}_{prefix}{key}'] for key in ('p', 'R', 'q', 'foot'))
        quat = mat_to_quat(torch.as_tensor(r)).numpy()
        return dict(state=np.concatenate((p, quat, np.zeros_like(p), np.zeros_like(p), q), -1), feet=feet)

    def panels(*_):
        ref = track('A1750', 'ref_')
        result = [ref | dict(title='M3.13-R2 reference', row=None) | plan]
        for model in MODEL_NAMES:
            actual = track(model)
            row = chosen_trials[model]
            arm = np.ravel(ARMS)
            error = actual['state'][:, 13+arm]-ref['state'][:len(actual['state']), 13+arm]
            metrics = dict(steps=int(row['steps']), termination=row['termination'],
                           foot_position_rmse_m=float(row['foot_rmse_m'] or 'nan'),
                           root_xy_rmse_m=float(row['root_xy_rmse_m'] or 'nan'),
                           whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(error).mean()))),
                           footsteps=[dict(actual_touchdown_s=float(e['actual_touch_s']) if e['matched'] == 'True'
                                           else None) for e in events[model]])
            result.append(actual | dict(title=names[model], row=metrics) | plan)
        return result

    figures(out, final/'figures.pdf', trials, iteration)
    render_video({}, {}, clip, final/'continuous_gait.mp4', sections=[('G06 · 30 s · 0.200 m · 0.833 Hz', seed,
                 ('reference', *MODEL_NAMES), 132)], panels_from=panels, banner='Roban M6.2.1', panel_clock=True,
                 follow_reference=True)
