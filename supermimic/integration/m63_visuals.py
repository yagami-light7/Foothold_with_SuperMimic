"""从独立复评原始结果绘制参数热图和同步回放。"""

import ast
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..kinematics import RobotKinematics
from ..motion import CONTROL_DT
from ..rotations import mat_to_quat
from .m410_visuals import render_video
from .m48_evaluation import load_archive
from .m50_reference import load_clip, read_manifest
from .m53_metrics import ARMS
from .m63_evaluation import HOLDOUT_SEEDS


def heatmaps(final, *, policy_label='M6.3'):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with (final/'trials.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    groups = (('forward', 'A1750', 1), ('forward', 'M63', 1), ('turning', 'M63', -1), ('turning', 'M63', 1),
              ('spin', 'M63', -1), ('spin', 'M63', 1), ('backward', 'M63', 1))
    modes = {r['suite'] for r in rows}
    groups = [item for item in groups if item[0] in modes]
    with TemporaryDirectory(dir=final) as folder, PdfPages(f'{folder}/heatmaps.pdf') as figures:
        for field, scale, name in (('foot_rmse_m', 1000, 'Foot RMSE (mm)'), ('complete', 100, 'Task completion (%)')):
            matrices = []
            for mode, model, sign in groups:
                value = np.full((3, 3), np.nan)
                for i in range(3):
                    for j in range(3):
                        candidates = [r[field] for r in rows if r['group'] == model and r['case'] ==
                                      f'{mode}_grid_{i}_{j}_{sign}' and r[field] != '']
                        if candidates:
                            value[j, i] = np.mean([float(v == 'True') if field == 'complete' else float(v)
                                                   for v in candidates])*scale
                matrices.append(value)
            maximum = 100 if field == 'complete' else float(np.nanmax(matrices))
            fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout='constrained')
            fig.suptitle(name)
            for ax, value, (mode, model, sign) in zip(axes.flat, matrices, groups):
                im = ax.imshow(value, origin='lower', vmin=0, vmax=maximum)
                label = policy_label if model == 'M63' else model
                ax.set(title=f'{mode} {label}'+(f' ({sign:+})' if mode in ('spin', 'turning') else ''),
                       xlabel='Yaw span' if mode == 'spin' else 'Command amplitude',
                       ylabel='Frequency', xticks=[0, 1, 2], yticks=[0, 1, 2],
                       xticklabels=('low', 'mid', 'high'), yticklabels=('low', 'mid', 'high'))
            for ax in axes.flat[len(groups):]:
                ax.set_axis_off()
            fig.colorbar(im, ax=list(axes.flat), shrink=.8)
            figures.savefig(fig)
            plt.close(fig)
        figures.close()
        Path(folder, 'heatmaps.pdf').replace(final/'heatmaps.pdf')


def render_final(final, root, *, preview_s=None):
    archive = final/'gait_preview.npz'
    if not archive.is_file():
        raise RuntimeError('先完成 M6.3 独立复评')
    info, data = load_archive(archive)
    milestone = info.get('milestone', 'M6.3')
    reference_label = info.get('reference_label', 'M3.13-R2')
    seed = HOLDOUT_SEEDS[0][0]
    with (final/'trials.csv').open() as stream:
        rows = {r['case']: r for r in csv.DictReader(stream) if r['group'] == 'M63' and int(r['seed']) == seed}
    with (final/'footsteps.csv').open() as stream:
        steps = [r for r in csv.DictReader(stream) if r['group'] == 'M63' and int(r['seed']) == seed]
    names = dict(forward='F2', turning='turning_30s_1', spin='spin_30s_1',
                 backward='backward_30s_1', dynamic='dynamic_0')
    names = info.get('examples', names)

    def panels(panel_names, *_):
        mode = panel_names[0]
        case = names[mode]
        row = rows[case]
        events = [r for r in steps if r['case'] == case]
        overlay = dict(targets=np.asarray([ast.literal_eval(r['planned_xyz_m']) for r in events]),
                       touch=np.asarray([float(r['planned_touch_s']) for r in events]),
                       sides=np.asarray([int(r['foot'] == 'right') for r in events]))

        def track(prefix=''):
            p, R, q, foot = (data[f'{mode}_M63_{prefix}{k}'] for k in ('p', 'R', 'q', 'foot'))
            quat = mat_to_quat(torch.as_tensor(R)).numpy()
            return dict(state=np.concatenate((p, quat, np.zeros_like(p), np.zeros_like(p), q), -1), feet=foot)

        actual, reference = track(), track('ref_')
        arm = 13+np.ravel(ARMS)
        delta = actual['state'][:, arm]-reference['state'][:len(actual['state']), arm]
        metrics = dict(steps=int(row['steps']), termination=row['termination'],
                       foot_position_rmse_m=float(row['foot_rmse_m'] or 'nan'),
                       root_xy_rmse_m=float(row['root_xy_rmse_m'] or 'nan'),
                       whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(delta).mean()))),
                       footsteps=[dict(actual_touchdown_s=float(e['actual_touch_s']) if e['matched'] == 'True' else None)
                                  for e in events])
        if preview_s is not None:
            # 预览保留实际时间轴，长段指标继续引用完整复评。
            stop = round(preview_s/CONTROL_DT)+1
            for pose in (actual, reference):
                pose.update({key: value[:stop] for key, value in pose.items()})
            overlay = {key: value[overlay['touch'] <= preview_s] for key, value in overlay.items()}
        return [reference | overlay | dict(title=f'{reference_label} Reference', row=None),
                actual | overlay | dict(title=f'{milestone} iteration {info["iteration"]}', row=metrics)]

    clip = load_clip(read_manifest()['train'][1], RobotKinematics('cpu'), 'cpu', root, 'train')
    sections = [(label.title(), seed, (label, 'policy'), 132) for label in names if f'{label}_M63_p' in data]
    if not sections:
        raise RuntimeError('复评暂时没有可渲染的轨迹')
    render_video({}, {}, clip, final/'multidirectional.mp4', sections=sections, panels_from=panels,
                 banner=f'Roban {milestone}', panel_clock=True, follow_reference=True)
