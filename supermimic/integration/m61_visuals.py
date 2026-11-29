"""合并连续参数分布、泛化热力图和训练曲线，并渲染同条件 Demo。"""

import ast
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from ..motion import CONTROL_DT
from .m61_evaluation import GRID_CELLS, GRID_NORMAL, decision_score, demo_cells
from .m61_sampling import ANCHORS, HIGH, LOW, N_BINS
from .m61_task import RUNS


HEATMAPS = (
    ('complete', 'Complete task, %', 100.),
    ('matched', 'Footstep match, %', 100.),
    ('foot_rmse_m', 'Sole RMSE, mm', 1000.),
    ('touchdown_timing_rms_s', 'Touchdown time RMS, ms', 1000.),
    ('root_xy_rmse_m', 'Root XY RMSE, mm', 1000.),
    ('tilt_rms_deg', 'Root tilt RMS, deg', 1.),
    ('loaded_normal_angular_speed_rms_rad_s', 'Stance angular slip, rad/s', 1.),
    ('loaded_segment_slide_mean_mm', 'Stance horizontal slip, mm', 1.),
    ('wm16_normalized', 'WM normalized RMSE, 16 steps', 1.),
)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _axes(ax):
    ax.set(xlabel='Step length, m', ylabel='Alternating footfalls, Hz')


def _distribution(pdf, out, info, sampling=None):
    rows = read_csv(out/'generator.csv')
    random = [r for r in rows if r['distribution'] == 'random']
    x = np.array([float(r['request_length_m']) for r in random])
    f = np.array([float(r['request_frequency_hz']) for r in random])
    ok = np.array([r['complete'] == 'True' for r in random])
    chosen = [r for r in random if r.get('effective_frequency_hz')]
    delta_f = [1000*(float(r['effective_frequency_hz'])-float(r['request_frequency_hz'])) for r in chosen]
    delta_l = [1000*(float(r['effective_length_m'])-float(r['request_length_m'])) for r in chosen]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    ax[0].scatter(x[ok], f[ok], s=10, color='#3173a7', label='M6.1 generated samples')
    if not ok.all():
        ax[0].scatter(x[~ok], f[~ok], marker='x', color='crimson', label='Generator failure')
    ax[0].scatter(*np.asarray(ANCHORS)[:, :2].T, s=40, marker='D', color='#a94920', label='M6.0 anchors')
    ax[0].legend(fontsize=8)
    _axes(ax[0])
    ax[1].scatter([float(r['request_frequency_hz']) for r in chosen], delta_f, s=9, color='#3173a7')
    ax[1].set(xlabel='Requested frequency, Hz', ylabel='Effective minus requested, mHz')
    ax[2].scatter([float(r['request_length_m']) for r in chosen], delta_l, s=9, color='#3173a7')
    ax[2].set(xlabel='Requested length, m', ylabel='Effective minus requested, mm')
    for panel in ax:
        panel.grid(alpha=.2)
    pdf.savefig(fig)
    plt.close(fig)

    lifecycle = info.get('lifecycle', [])
    if sampling is None and not lifecycle:
        return
    measured = lifecycle[-1]['gait_distribution'] if sampling is None else sampling
    data = measured['histograms']
    names = [('reset', 'Reset'), ('transition', 'Transition'), ('actor', 'Actor / Critic replay'), ('wm', 'WM replay')]
    hist = [np.asarray(data[key], dtype=float)/max(1, np.asarray(data[key][0]).sum())*100 for key, _ in names]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout='constrained')
    bulk = max(np.max(h) for h in hist)
    for j, (h, (_, name)) in enumerate(zip(hist, names, strict=True)):
        for i, kind in enumerate(('Requested', 'Effective')):
            panel = axes[i, j]
            image = panel.imshow(h[i], origin='lower', aspect='auto', vmin=0, vmax=bulk, cmap='viridis',
                                 extent=(LOW[0], HIGH[0], LOW[1], HIGH[1]))
            panel.set_title(f'{name} · {kind}', fontsize=9)
            _axes(panel)
    fig.colorbar(image, ax=list(axes.flat), label='Samples per cell, %', shrink=.75)
    fig.suptitle('Replay lifecycle preflight' if sampling is None else 'Formal training distribution')
    pdf.savefig(fig)
    plt.close(fig)


def _cells(rows, metric, scale):
    values = np.full((N_BINS, N_BINS), np.nan)
    policy, reference = [], []
    for i, (name, _) in enumerate(GRID_CELLS):
        trials = [r for r in rows if r['case'] == name]
        good = [r for r in trials if r['termination'] != 'reference_error']
        y, x = divmod(i, N_BINS)
        if len(good) < len(trials):
            reference.append((x, y))
        if any(r['complete'] != 'True' for r in good):
            policy.append((x, y))
        if metric == 'complete' and good:
            values[y, x] = sum(r['complete'] == 'True' for r in good)/len(good)*scale
        elif metric == 'matched' and good:
            values[y, x] = sum(int(r['matched']) for r in good)/max(1, sum(int(r['planned']) for r in good))*scale
        else:
            samples = [float(r[metric]) for r in good if r.get(metric)]
            if samples:
                values[y, x] = np.mean(samples)*scale
    return values, policy, reference


def _heatmap(ax, values, low, high, *, cmap='viridis', policy=(), reference=()):
    image = ax.imshow(values, origin='lower', vmin=low, vmax=high, cmap=cmap, aspect='auto')
    if policy:
        ax.scatter(*zip(*policy, strict=True), facecolors='none', edgecolors='#ff553d', s=28)
    if reference:
        ax.scatter(*zip(*reference, strict=True), marker='x', color='gray', s=30)
    ax.set_xticks((0, 3, 6), ('.14', '.17', '.20'))
    ax.set_yticks((0, 3, 6), ('.833', '.972', '1.111'))
    ax.set_facecolor('#ebeef0')
    _axes(ax)
    return image


def _grid(pdf, baseline, candidate=None):
    if candidate is None:
        fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout='constrained')
        for ax, (key, label, unit) in zip(axes.flat, HEATMAPS, strict=True):
            values, policy, reference = _cells(baseline, key, unit)
            ax.set_title(label)
            if np.isfinite(values).any():
                floor = 0. if key in ('complete', 'matched') else float(np.nanmin(values))
                high = 100. if key in ('complete', 'matched') else max(float(np.nanmax(values)), floor+1e-8)
                fig.colorbar(_heatmap(ax, values, floor, high, policy=policy, reference=reference), ax=ax)
            else:
                ax.text(.5, .5, 'No measured windows', transform=ax.transAxes, ha='center')
                ax.set_axis_off()
        fig.suptitle('A1750 · 49 cells · one nominal and three perturbed resets per cell')
        pdf.savefig(fig)
        plt.close(fig)
        return
    for start in range(0, len(HEATMAPS), 3):
        fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout='constrained')
        for ax, (key, label, unit) in zip(axes, HEATMAPS[start:start+3], strict=True):
            a, pa, ra = _cells(baseline, key, unit)
            b, pb, rb = _cells(candidate, key, unit)
            observed = np.concatenate((a[np.isfinite(a)], b[np.isfinite(b)]))
            low, high = (float(observed.min()), float(observed.max())) if observed.size else (0., 1.)
            if key in ('complete', 'matched'):
                low, high = 0., 100.
            bound = np.abs((b-a)[np.isfinite(b-a)]).max(initial=1e-8)
            image = _heatmap(ax[0], a, low, max(high, low+1e-8), policy=pa, reference=ra)
            _heatmap(ax[1], b, low, max(high, low+1e-8), policy=pb, reference=rb)
            delta = _heatmap(ax[2], b-a, -bound, bound, cmap='coolwarm')
            fig.colorbar(image, ax=list(ax[:2]), shrink=.8)
            fig.colorbar(delta, ax=ax[2], shrink=.8)
            for panel, title in zip(ax, ('A1750', 'M6.1', 'M6.1 − A1750'), strict=True):
                panel.set_title(f'{title} · {label}', fontsize=9)
        fig.suptitle('Grid metrics · rings mark policy failures · crosses mark generator failures')
        pdf.savefig(fig)
        plt.close(fig)


def _training(pdf, directory):
    path = directory/'evaluation.json'
    if not path.is_file():
        return
    ledger = json.loads(path.read_text())
    records = sorted((int(k), decision_score(v)[2]) for k, v in ledger['milestones'].items())
    if not records:
        return
    ticks, scores = zip(*records, strict=True)
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout='constrained')
    y = [s['task_metrics'] for s in scores]
    for ax, column, label in zip(axes.flat, (0, 8, 1, 4), ('Continuous complete', 'Anchor complete', 'Worst cell',
                                                                 'Fixed long footstep match')):
        ax.plot(ticks, [a[column]*100 if a[column] >= 0 else np.nan for a in y], 'o-', ms=3)
        ax.set_ylabel(label+' %')
    axes[1, 1].plot(ticks, [(s['score']['metrics']['foot_rmse']['value'] or np.nan)*1000 for s in scores], 'o-', ms=3)
    axes[1, 1].set_ylabel('Sole RMSE, mm')
    axes[1, 2].plot(ticks, [s['score']['total'] for s in scores], 'o-', ms=3)
    axes[1, 2].set_ylabel('Selection penalty')
    train = read_csv(directory/'train.csv')
    joint = [r for r in train if r['stage'] == 'joint']
    for ax, keys, label in ((axes[2, 0], ('v_loss',), 'Critic loss'),
                            (axes[2, 1], ('pi_gradnorm',), 'Actor gradient'),
                            (axes[2, 2], ('collection_fps', 'total_fps'), 'FPS')):
        for key in keys:
            ax.plot([int(r['joint_iteration']) for r in joint], [float(r[key]) for r in joint], label=key)
        ax.set_ylabel(label)
        if len(keys) > 1:
            ax.legend(fontsize=8)
    winner = ledger['aliases']['best_composite']
    stops = [int(k) for k, v in ledger['cycles'].items() if v['stop']]
    for ax in axes.flat:
        ax.set_xlabel('Joint iteration')
        ax.grid(alpha=.2)
        ax.axvline(winner, color='#31804e', linestyle='--', linewidth=.8)
        for stop in stops:
            ax.axvline(stop, color='#a94920', linestyle=':', linewidth=.8)
    pdf.savefig(fig)
    plt.close(fig)
    predicted = []
    for tick in ticks:
        ck = torch.load(directory/'checkpoints'/f'iter_{tick:04d}.pt', map_location='cpu', weights_only=False, mmap=True)
        value = ck['progress'].get('prediction', {}).get('step16', {}).get('normalized')
        predicted.append(value)
    if any(x is not None for x in predicted):
        fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
        ax.plot(ticks, predicted, 'o-')
        ax.axvline(winner, color='#31804e', linestyle='--', linewidth=.8)
        ax.set(xlabel='Joint iteration', ylabel='WM 16-step normalized RMSE')
        ax.grid(alpha=.2)
        pdf.savefig(fig)
        plt.close(fig)


def figures(out, group):
    info = json.loads((out/'preflight.json').read_text())
    baseline = read_csv(out/'frozen_baseline/trials.csv')
    run = out/RUNS[group]
    final = out/'final_evaluation' if group == 'online' else run/'final_evaluation'
    finished = (final/'diagnostics.npz').is_file()
    output = final/'figures.pdf' if finished else out/'preflight.pdf'
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch)/output.name
        with PdfPages(temporary) as pdf:
            if finished:
                ck = torch.load(run/'checkpoints/last.pt', map_location='cpu', weights_only=False, mmap=True)
                _distribution(pdf, out, info, ck['progress'].get('sampling'))
                trials = read_csv(final/'trials.csv')
                _grid(pdf, [r for r in trials if r['group']=='A1750'], [r for r in trials if r['group']=='M61'])
                _training(pdf, run)
            else:
                _distribution(pdf, out, info)
                _grid(pdf, baseline)
        temporary.replace(output)
    print(f'M6.1 曲线 {output}', flush=True)


def video(out, root, group):
    from ..kinematics import RobotKinematics
    from ..rotations import mat_to_quat
    from .m410_visuals import render_video
    from .m50_reference import load_clip, read_manifest
    from .m53_metrics import ARMS

    final = out/'final_evaluation' if group == 'online' else out/RUNS[group]/'final_evaluation'
    winner = json.loads((final/'selected.json').read_text())['iteration']
    rows = read_csv(final/'trials.csv')
    events = read_csv(final/'footsteps.csv')
    clip = load_clip(read_manifest()['train'][1], RobotKinematics('cpu'), 'cpu', root, 'train')
    packed = np.load(final/'diagnostics.npz', allow_pickle=False)

    def state(p, r, q):
        return np.concatenate((p, mat_to_quat(torch.as_tensor(r)).numpy(), np.zeros_like(p), np.zeros_like(p), q), -1)

    def panels(names, *_):
        cell = names[0]
        trials = {r['group']: r for r in rows if r['case']==cell and int(r['seed'])==GRID_NORMAL}
        context = {g: [r for r in events if r['case']==cell and r['group']==g and int(r['seed'])==GRID_NORMAL]
                   for g in ('A1750', 'M61')}
        plan = dict(targets=np.array([ast.literal_eval(r['planned_xyz_m']) for r in context['A1750']]),
                    touch=np.array([float(r['planned_touch_s']) for r in context['A1750']]),
                    sides=np.array([int(r['foot']=='right') for r in context['A1750']]))
        read = lambda group, key: packed[f'{group}_{cell}_{key}']
        ref_p, ref_R, ref_q, ref_f = (read('A1750', field) for field in ('ref_p', 'ref_R', 'ref_q', 'ref_foot'))
        result = [dict(title='M3.13-R2', state=state(ref_p, ref_R, ref_q), feet=ref_f, row=None) | plan]
        for g, title in (('A1750', 'A1750'), ('M61', f'M6.1 {winner}')):
            p, r, q, foot = (read(g, field) for field in ('p', 'R', 'q', 'foot'))
            sample = trials[g]
            row = dict(steps=int(sample['steps']), termination=sample['termination'],
                       foot_position_rmse_m=float(sample['foot_rmse_m'] or 'nan'),
                       root_xy_rmse_m=float(sample['root_xy_rmse_m'] or 'nan'),
                       whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(q[:, np.ravel(ARMS)]
                                                                          -ref_q[:len(q), np.ravel(ARMS)]).mean()))),
                       footsteps=[dict(actual_touchdown_s=float(e['actual_touch_s']) if e['matched']=='True' else None)
                                  for e in context[g]])
            result.append(dict(title=title, state=state(p, r, q), feet=foot, row=row) | plan)
        return result

    names = {'G06': 'G06 / H2', 'G42': 'G42 / H1'}
    sections = [(f'{names.get(name, name)} · {command[0]:.3f} m · {command[1]:.3f} Hz',
                 GRID_NORMAL, (name, 'A1750', 'M61'), 132)
                for name, command in demo_cells().items()
                if all(f'{g}_{name}_p' in packed for g in ('A1750', 'M61'))]
    if not sections:
        packed.close()
        raise ValueError('终评归档缺少可配对的 Demo 轨迹')
    try:
        render_video({}, {}, clip, final/'continuous_gait.mp4', sections=sections, panels_from=panels,
                     banner='Roban M6.1', panel_clock=True)
    finally:
        packed.close()
