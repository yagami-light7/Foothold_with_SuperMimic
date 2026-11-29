"""原始 F2、C1000 与 A/B 的四路同步视频和一份关键点曲线。"""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'
    os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from ..kinematics import RobotKinematics
from ..motion import CONTROL_DT
from ..roban import JOINT_NAMES
from .m410_visuals import render_video
from .m50_reference import REFERENCE_ROOT, REPO, load_clip, read_manifest
from .m51_metrics import read_guide_heading, trace_signals
from .m52_audit import frozen_task
from .m52_orientation import keypoints, posture_signals, trace_states
from .m52_task import RootTiltMDP
from .m52_visuals import plots
from .m53_evaluation import BASELINE_ARCHIVE
from .m53_metrics import ARMS, UPPER, local_points
from .m53_task import OUTPUT, SOURCE, ArmKeypoints


def draw_results(output, motion, mdp, guide, traces, rows, labels, info, seed, *, stem='F2_keypoints'):
    arm = ArmKeypoints(mdp.kin)
    pair = {name: trace_states(trace, motion) for name, trace in traces.items()}
    poses = {name: tuple(keypoints(s, mdp.kin, arm) for s in coords) for name, coords in pair.items()}
    signals = {name: posture_signals(*coords, mdp.kin, points=poses[name])[0] for name, coords in pair.items()}

    def more_pages(pdf, plt):
        def grid(titles, series, seconds, *, width=4):
            fig, axes = plt.subplots((len(titles)+width-1)//width, width, figsize=(12, 8), layout='constrained')
            for ax, title, column in zip(axes.flat, titles, series, strict=True):
                for (name, y), time in zip(column.items(), seconds, strict=True):
                    ax.plot(time[:len(y)], y, '--' if name == 'Reference' else '-', label=name)
                ax.set(title=title, xlabel='s')
                ax.grid(alpha=.25)
            axes.flat[0].legend(fontsize=7)
            pdf.savefig(fig)
            plt.close(fig)

        ref_pose = poses['c1000'][1]
        ref = local_points(ref_pose, 'elbow').numpy()*1000
        local = {labels[k]: local_points(v[0], 'elbow').numpy()*1000 for k, v in poses.items()}
        time = np.arange(len(ref))*CONTROL_DT
        titles, series = [], []
        for side, side_name in enumerate(('Left', 'Right')):
            for axis, axis_name in enumerate('XYZ'):
                titles.append(f'{side_name} elbow local {axis_name} (mm)')
                series.append({'Reference': ref[:, side, axis]} | {name: data[:, side, axis] for name, data in local.items()})
            titles.append(f'{side_name} elbow local error (mm)')
            series.append({'Reference': np.zeros(len(ref))} |
                          {labels[key]: 1000*np.asarray(data['elbow_torso_local_m'])[:, side] for key, data in signals.items()})
        grid(titles, series, [time]*(len(labels)+1))

        titles, series = [], []
        for side, side_name in enumerate(('Left', 'Right')):
            for joint, lab in zip(ARMS[side], ('pitch', 'abduction', 'axial', 'flexion'), strict=True):
                titles.append(f'{side_name} shoulder/elbow {lab} (rad)')
                series.append({'Reference': pair['c1000'][1][4][:, joint].numpy()} |
                              {labels[name]: value[0][4][:, joint].numpy() for name, value in pair.items()})
        grid(titles, series, [time]*(len(labels)+1))

        titles = ['Upper arm local error (deg)', 'Forearm local error (deg)', 'Foot position error (mm)',
                  'Loaded sole speed (mm/s)', 'Upper acceleration (rad/s²)', 'Upper jerk (rad/s³)',
                  'Elbow fore-aft P95−P05 (mm)', 'Elbow fore-aft correlation']
        fig, axes = plt.subplots(2, 4, figsize=(12, 8), layout='constrained')
        for index, (name, trace) in enumerate(traces.items()):
            t = np.arange(len(trace['state']))*CONTROL_DT
            foot = trace_signals(trace, mdp, guide)
            loaded = trace['contact'] & foot['planned']
            errors = np.linalg.norm(trace['foot']-motion.foot_p[trace['frame']].numpy(), axis=-1)
            qd = pair[name][0][5][:, UPPER].numpy()
            values = (signals[name]['upper_arm_local_deg'], signals[name]['forearm_local_deg'],
                      errors*1000, np.where(loaded, foot['speed']*1000, np.nan),
                      np.diff(qd, axis=0)/CONTROL_DT, np.diff(qd, n=2, axis=0)/CONTROL_DT**2)
            for ax, data in zip(axes.flat[:6], values, strict=True):
                y = np.asarray(data)
                if not len(y):
                    continue
                signal = y if y.shape[-1] == 2 else np.sqrt(np.square(y).mean(axis=-1))
                if signal.ndim == 2:
                    line, = ax.plot(t[-len(y):], signal[:, 0], label=labels[name])
                    ax.plot(t[-len(y):], signal[:, 1], '--', color=line.get_color())
                else:
                    ax.plot(t[-len(y):], signal, label=labels[name])
            metrics = rows[name]['keypoints']['elbow']
            for ax, values in zip(axes.flat[6:], (np.asarray(metrics['actual_range90_m'])[:, 0]*1000,
                                                   metrics['swing_phase']), strict=True):
                ax.bar(np.arange(2)+.24*(index-1), values, width=.22, label=labels[name])
                ax.set_xticks((0, 1), ('Left', 'Right'))
        for ax, title in zip(axes.flat, titles, strict=True):
            ax.set_title(title, fontsize=9)
            ax.grid(alpha=.25)
        axes.flat[0].legend(fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)

    plots(output/f'{stem}.pdf', traces, rows, labels, mdp, guide, info, extra_pages=more_pages)

    def skeleton(pose):
        return torch.stack(tuple(pose[part] for part in ('shoulder', 'elbow', 'hand')), dim=-2)

    def panels(names, _seed, _info, _arrays, reference):
        original = skeleton(poses['c1000'][1]).numpy()
        result = [dict(state=reference['state'], feet=reference['feet'], title='Original Reference', row=None,
                       arm_overlay={'actual': original}, caption='肩—肘—手连线 · 青色左侧，橙色右侧')]
        for name in names[1:]:
            trace, row = traces[name], rows[name]
            pose, ref = poses[name]
            local = torch.stack([local_points(ref, part) for part in ('shoulder', 'elbow', 'hand')], dim=-2)
            aligned = local@pose['torso_R'].mT[:, None]+pose['torso_p'][:, None, None]
            left, right = (1000*x for x in row['keypoints']['elbow']['local_rmse_m'])
            caption = f'肘部局部 RMSE {left:.1f} / {right:.1f} mm · 浅色虚线为当前躯干系参考'
            result.append(dict(state=trace['state'][:, :13+len(JOINT_NAMES)], feet=trace['foot'],
                               title=labels[name], row=dict(row, whole_body=row['body']), caption=caption,
                               arm_overlay={'reference': aligned.numpy(), 'actual': skeleton(pose).numpy()}))
        return result

    names = ('reference', *labels.keys())
    sections = [(f'关键点跟踪 · {name}', seed, names, azimuth) for name, azimuth in
                (('正面', 180), ('侧面', 90), ('斜前方', 145), ('俯视', 90), ('上身特写', 145))]
    render_video(info, {}, motion, output/f'{stem}.mp4', sections=sections, panels_from=panels,
                 show_hand_errors=True, panel_clock=True, banner='Roban F2', elevations=(-8, -8, -24, -89, -16),
                 camera_framing=((.53, 2.20),)*4+((.85, 1.40),))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--seed', type=int, choices=(1001, 1002, 1003), default=1001)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ExitStack() as opened:
        package = opened.enter_context(np.load(args.out/'cuda_evaluation.npz', allow_pickle=False))
        info = json.loads(package['metadata'].item())
        if not info.get('complete'):
            parser.error('请先完成 M5.3 独立离线复评')
        winners = info['winners']
        baseline = opened.enter_context(np.load(BASELINE_ARCHIVE, allow_pickle=False))
        archives = {'c1000': baseline}
        stem = 'F2_keypoints'
        names = tuple(winners.values())
        if info.get('recheck'):
            if winners['b'] == 'b2000':
                print('B2000 已有同种子 F2 视频和诊断，沿用原 M5.3 文件', flush=True)
                return
            names = (winners['b'], 'b2000')
            archives['b2000'] = opened.enter_context(np.load(REPO/info['original_archive'], allow_pickle=False))
            stem = 'F2_keypoints_recheck'
        labels = {'c1000': 'M5.2-C1000'} | {name: f'M5.3-{name.upper()}' for name in names}
        rows = {name: info['cases'][name]['seen']['F2'][str(args.seed)] for name in labels}
        keys = ('state', 'frame', 'foot', 'foot_R', 'foot_velocity', 'force', 'contact', 'foot_angular_velocity')
        traces = {name: {key: archives.get(name, package)[row['prefix']+key] for key in keys}
                  for name, row in rows.items()}
    kin = RobotKinematics('cpu')
    entry = next(row for row in read_manifest()['train'] if row['clip_id'] == 'F2')
    motion = load_clip(entry, kin, 'cpu', args.reference_root, 'train')
    mdp = frozen_task(kin, motion, torch.load(SOURCE, map_location='cpu', mmap=True, weights_only=False), RootTiltMDP)
    guide = read_guide_heading(args.reference_root/entry['file_path'])
    draw_results(args.out, motion, mdp, guide, traces, rows, labels, info, args.seed, stem=stem)


if __name__ == '__main__':
    main()
