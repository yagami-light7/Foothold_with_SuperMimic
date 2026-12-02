"""锁定多方向周期复评、分项排行与同一策略的综合选模。"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np
import torch

from ..motion import CONTROL_DT as DT
from .m48_evaluation import load_archive, save_archive
from .m50_reference import REFERENCE_ROOT
from .m60_evaluation import Case, short_cases
from .m60_task import ReferenceGenerationError, load_source, solver
from .m60_training import link_checkpoint, write_json
from .m622_dynamic import serialized
from .m622_evaluation import evaluate_scripts, write_final_batches
from .m53_metrics import UPPER
from .m623_evaluation import LEGS, tracking_details
from .m63_reference import MODES, check_batch, course, finite_case, switch_cases
from .m63_training import OUTPUT, RUN, config_for

SELECTION_SEEDS = ((63101, False), (63103, True))
HOLDOUT_SEEDS = ((63711, False), (63719, True), (63731, True))


def enabled_modes(cfg):
    return MODES[:cfg.get('active_mode_count', 4)]


def scripted_directions(cfg, seeds):
    if cfg.get('active_mode_count') == 3:
        from .m631_reference import dynamic_cases

        return dynamic_cases(cfg, seeds)
    return switch_cases(cfg, seeds)


def short_protocol(cfg):
    suites = [('forward', c) for c in short_cases((63101,), (63103,))]
    for seed, perturb in SELECTION_SEEDS:
        suites.extend(('forward', finite_case(name, cmd, seed, perturb))
                      for name, cmd in (('G06', (.20, 5/6, 0.)), ('G20', (.20, 25/27, 0.)),
                                        ('forward_continuous', course(0, cfg, .28, .64))))
        for mode, name in enumerate(enabled_modes(cfg)[1:], 1):
            for i, sign in enumerate((-1, 1)):
                cmd = course(mode, cfg, .75+i*.15, .40+i*.30, .48, sign)
                if mode in (1, 2):
                    cmd = (*cmd[:2], sign*min(abs(cmd[2]), cfg['gentle_yaw_magnitude']))
                if mode == 3:
                    cmd = (max(cmd[0], cfg['gentle_backward_length']), *cmd[1:])
                suites.append((name, finite_case(f'{name}_basic_{i}', cmd, seed, perturb)))
    return suites


def extended_protocol(cfg):
    suites = []
    for mode, name in enumerate(enabled_modes(cfg)):
        for i, sign in enumerate((-1, 1)):
            if mode in (1, 2, 3):
                cmd = course(mode, cfg, .10+.65*i, .18+.65*i, .15+.85*i, sign)
                suites.append((name, finite_case(f'{name}_wide_{i}', cmd, 63103, True)))
            cmd = course(mode, cfg, .22+.6*i, .45+.35*i, 1., sign)
            durations = ((f'{angle}deg', math.radians(angle)/abs(cmd[2])+1.8) for angle in (180, 360)) if mode == 2 else (
                ('long', 15.),)
            for label, duration in durations:
                suites.append((name, Case(f'{name}_{label}_{i}', cmd, round(duration/DT), 63103, 0, True)))
    suites.extend(('dynamic', c) for c in scripted_directions(cfg, SELECTION_SEEDS[:1]))
    return suites


def final_cases(cfg):
    suites = {}
    for mode, name in enumerate(enabled_modes(cfg)):
        suite = []
        for seed, perturb in HOLDOUT_SEEDS:
            if mode == 0:
                suite.extend(short_cases((), (seed,)) if perturb else short_cases((seed,)))
            for i in range(3):
                for j in range(3):
                    for sign in (-1, 1) if mode in (1, 2) else (1,):
                        p = i/2
                        cmd = course(mode, cfg, p, j/2, p, sign)
                        suite.append(finite_case(f'{name}_grid_{i}_{j}_{sign}', cmd, seed, perturb))
            for duration in (30, 60, 120):
                for sign in (-1, 1) if mode in (1, 2) else (1,):
                    cmd = course(mode, cfg, .4, .73, 1., sign)
                    suite.append(Case(f'{name}_{duration}s_{sign}', cmd, round(duration/DT), seed, 0, perturb))
        suites[name] = suite
    suites['dynamic'] = scripted_directions(cfg, HOLDOUT_SEEDS)
    return suites


def protocol(cfg):
    return dict(short=[dict(mode=k, **serialized(c)) for k, c in short_protocol(cfg)],
                extended=[dict(mode=k, **serialized(c)) for k, c in extended_protocol(cfg)],
                holdout={k: [serialized(c) for c in v] for k, v in final_cases(cfg).items()},
                settle='沿用 M6.2.2 连续窗口的 15 mm 足部与 2° 倾角判据',
                footstep='沿用 M6.0 真实接触、卸载、摆动抬脚、落脚时刻及落脚位置判据',
                gate=dict(forward_survival=.75, forward_match=.65, new_survival=.50, new_match=.40))


def motion_details(group, case, row, events, data):
    end = row['steps']
    details = tracking_details(group, case, row, events, data)
    load = [e['contact_force_n'] for e in events if e['contact_force_n'] is not None]
    details['mean_touchdown_force_n'] = mean(load) if load else None
    loads = [e['load_s'] for e in events if e.get('actual_touch_s') is not None]
    details['continuous_load_s'] = mean(loads) if loads else None
    for part, joints in (('upper', UPPER), ('lower', LEGS)):
        # 同时记录实际关节速度和参考角差分，区分参考尖峰与闭环抖动。
        qd = data['qd'][10:end+1, joints]
        qref = data['ref_q'][10:case.steps+1, joints]
        if len(qd):
            details[f'{part}_speed_rms'] = float(np.sqrt(np.square(qd).mean()))
        for order, label in ((2, 'acc'), (3, 'jerk')):
            delta = np.diff(qref, n=order, axis=0)/DT**order
            if delta.size:
                details[f'ref_{part}_{label}_peak'] = float(np.abs(delta).max())
    delta_a = np.diff(data['previous_action'][1:end+1], axis=0)/DT
    if delta_a.size:
        details['action_rate_rms'] = float(np.sqrt(np.square(delta_a).mean()))
    if not end:
        return details
    p = data['p'][:end+1]
    R = data['R'][:end+1]
    y = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    ref_R = data['ref_R'][:end+1]
    ref_y = np.unwrap(np.arctan2(ref_R[:, 1, 0], ref_R[:, 0, 0]))
    angle = y[-1]-y[0]
    tilt = np.rad2deg(np.arccos(np.clip((R[1:, :, 2]*ref_R[1:, :, 2]).sum(-1), -1., 1.)))
    dp = np.diff(p[:, :2], axis=0)
    speed = np.sum(dp*np.column_stack((np.cos(y[:-1]), np.sin(y[:-1]))), axis=1)/DT
    moving = data['gait_kind'][1:end+1] > 0
    axial = float(speed[moving].mean()) if moving.any() else 0.
    root_w = float(np.diff(y)[moving].mean()/DT) if moving.any() else 0.
    spin = case.command[0] == 0 and case.command[2] != 0 and not getattr(case, 'switches', ())
    spin_progress = float(np.rad2deg(np.sign(case.command[2])*angle)) if spin else None
    return details | dict(axial_speed_m_s=axial, yaw_rate_rad_s=root_w, cumulative_yaw_deg=float(np.rad2deg(angle)),
                          root_tilt_rmse_deg=float(np.sqrt(np.square(tilt).mean())),
                          spin_180=spin_progress >= 180. if spin else None,
                          spin_360=spin_progress >= 360. if spin else None,
                          ref_cumulative_yaw_deg=float(np.rad2deg(ref_y[-1]-ref_y[0])),
                          turn_radius_m=(abs(axial/root_w) if case.command[0] > 0 and case.command[2]
                                         and abs(root_w) > 1e-6 else None),
                          center_drift_m=float(np.linalg.norm(p[-1, :2]-p[0, :2])),
                          max_center_drift_m=float(np.linalg.norm(p[:, :2]-p[0, :2], axis=-1).max()))


def roll(paths, cases, root, cpu, **kwargs):
    return evaluate_scripts(paths, cases, root, cpu, trace_metrics=motion_details, **kwargs)


def compact(rows):
    by_case = {}
    for r in rows:
        by_case.setdefault(r['case'], []).append(r)
    return {name: dict(trials=len(part), survived=sum(r['survived'] for r in part),
                       complete=sum(r['complete'] for r in part), planned=sum(r['planned'] for r in part),
                       matched=sum(r['matched'] for r in part),
                       **{key: mean(x) for key in
                          ('foot_rmse_m', 'root_xy_rmse_m', 'root_z_rmse_m', 'root_tilt_rmse_deg',
                           'root_heading_rmse_deg', 'upper_jerk', 'lower_jerk', 'axial_speed_m_s',
                           'yaw_rate_rad_s', 'cumulative_yaw_deg', 'ref_cumulative_yaw_deg', 'turn_radius_m',
                           'center_drift_m', 'swing_clearance_mean_m', 'plan_load_fraction', 'loaded_segment_slide_mean_mm',
                           'mean_touchdown_force_n', 'spin_180', 'spin_360', 'continuous_load_s',
                           'touchdown_timing_rms_s', 'swing_xy_rmse_m', 'swing_z_rmse_m', 'stance_xy_rmse_m',
                           'upper_speed_rms', 'lower_speed_rms', 'upper_acc', 'lower_acc', 'action_rate_rms',
                           'ref_upper_acc_peak', 'ref_lower_acc_peak', 'ref_upper_jerk_peak', 'ref_lower_jerk_peak',
                           'loaded_normal_angular_speed_rms_rad_s')
                          if (x := [r[key] for r in part if r.get(key) is not None])})
            for name, part in by_case.items()}


def ranking(rows):
    n = len(rows)
    planned = sum(r['planned'] for r in rows)
    return (sum(r['complete'] for r in rows)/n, sum(r['survived'] for r in rows)/n,
            sum(r['matched'] for r in rows)/max(planned, 1),
            -mean((r['foot_rmse_m'] if r['foot_rmse_m'] is not None else .25) for r in rows))


def gate(stage, rows, cfg):
    basic = {'forward': [r for r in rows if r['mode'] == 'forward' and r['case'] in ('F1', 'F2', 'F3')]}
    modes = enabled_modes(cfg)
    for name in modes[1:]:
        key = 'basic' if stage < 2 else 'wide'
        basic[name] = [r for r in rows if r['mode'] == name and f'_{key}_' in r['case']]
    grades = {}
    for mode, pack in basic.items():
        if pack:
            _, survived, matched, _ = ranking(pack)
            limits = (.75, .65) if mode == 'forward' else (.50, .40)
            grades[mode] = dict(survival=survived, matching=matched,
                                accepted=survived >= limits[0] and matched >= limits[1])
    return dict(accepted=len(grades) == len(modes) and all(v['accepted'] for v in grades.values()), modes=grades)


def periodic(out, root, iteration, *, last=False, cfg=None):
    frozen = json.loads((out/'preflight.json').read_text())
    cfg = cfg or config_for()
    if frozen['protocol'] != protocol(cfg):
        raise ValueError('周期复评协议发生变更')
    directory = out/RUN
    ledger = directory/'evaluation.json'
    record = json.loads(ledger.read_text()) if ledger.is_file() else dict(cycles={}, best={})
    if str(iteration) in record['cycles']:
        if severe := record['cycles'][str(iteration)]['severe']:
            raise FloatingPointError(f'同一检查点复评留有严重物理或参考错误：{severe}')
        return
    folder = directory/'checkpoints'
    path = folder/f'iter_{iteration:04d}.pt'
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    stage = ck['progress']['sampling_state']['stage']
    del ck
    cpu = solver()
    short = short_protocol(cfg)
    full = last or iteration % cfg['long_evaluation_every'] == 0
    # 推迟推进时仍在后续短周期补测扩大边界，轻量评估保持同一短段基准。
    wide_only = not full and stage == 2 and iteration >= cfg['stage_boundaries'][1]
    extra = extended_protocol(cfg) if full else (
        [(name, c) for name, c in extended_protocol(cfg) if '_wide_' in c.name] if wide_only else [])
    paths = {'M63': ('online', path)}

    def assess(entries):
        if not entries:
            return [], []
        modes = {case.name: mode for mode, case in entries}
        rows, _, switches, _, _ = roll(paths, [c for _, c in entries], root, cpu)
        for row in rows:
            row['mode'] = modes[row['case']]
        return rows, switches

    primary, _ = assess(short)
    fixed, _ = assess([(k, c) for k, c in extra if k != 'dynamic'])
    mixed, switches = assess([(k, c) for k, c in extra if k == 'dynamic'])
    rows = primary+fixed+mixed
    severe = [r['case'] for r in rows if r['termination'] in ('physics_error', 'reference_error')]
    entry = dict(full=full, stage=stage, gate=gate(stage, rows, cfg), short=compact(primary),
                 extended=compact(fixed+mixed), severe=severe,
                 command_effect_ms=[s['effective_ms'] for s in switches if s.get('effective_ms') is not None],
                 recovery_ms=[s['settling_ms'] for s in switches if s['settling_ms'] is not None])
    if switches and cfg.get('active_mode_count') == 3:
        alive = sum(s['survived_to_effect'] for s in switches)
        recovered = len(entry['recovery_ms'])
        entry['dynamic_recovery'] = dict(survived_to_effect=alive, recovered=recovered,
                                         rate=recovered/alive if alive else None)
    record['cycles'][str(iteration)] = entry
    if not severe:
        candidates = primary+fixed if full else primary
        scores = {mode: ranking([r for r in candidates if r['mode'] == mode]) for mode in enabled_modes(cfg)}
        if mixed:
            scores['dynamic'] = ranking(mixed)
            scores['multidirectional'] = tuple(mean(v) for v in zip(*scores.values(), strict=True))
        for name, score in scores.items():
            alias = 'best_'+name
            best = record['best'].get(alias)
            # 完整周期采用同一批固定短段与长段，可与历次完整周期直接比较。
            rank = [int(full), *score]
            if best is None or rank > best['score']:
                link_checkpoint(path, folder/f'{alias}.pt')
                record['best'][alias] = dict(iteration=iteration, score=rank)
    write_json(ledger, record)
    print(f'M6.3 周期复评 {iteration}，{len(rows)} 案例，课程门槛 {entry["gate"]["accepted"]}', flush=True)
    if severe:
        raise FloatingPointError(f'周期复评发生严重物理或参考错误：{severe}')


def diagnose_reference(directory, root, cfg):
    fault = directory/'physics_fault.npz'
    if not fault.is_file():
        return None
    metadata, values = load_archive(fault)
    match = re.search(r'环境 \[(\d+)\]，步态 \[\[([^\]]+)\]\]', metadata.get('reason', ''))
    if metadata.get('phase') != 'reference' or match is None:
        return None
    env = int(match[1])
    cmd = tuple(map(float, match[2].split(',')))
    mirror = (*cmd[:2], -cmd[2])
    cases = (Case('fault_fixed', cmd, round(12/DT), 0, 0),
             finite_case('fault_four_step', cmd, 0),
             Case('fault_opposite_turn', mirror, round(12/DT), 0, 0))
    _, _, motion, _ = load_source('online', cfg, 'cuda:0', root)
    rows, _ = check_batch(cases, motion, solver(), 'cuda:0')
    return dict(env=env, collector_step=metadata['step'], live_tick=int(values['frame'][env]), cases=rows)


def interrupted_roll(paths, cases, root, cpu, **kwargs):
    try:
        return roll(paths, cases, root, cpu, **kwargs)
    except ReferenceGenerationError as exc:
        if len(cases) == 1:
            case = cases[0]
            print(f'{case.name} / {case.seed} 参考失败，保留独立记录', flush=True)
            return ([dict(group=group, case=case.name, seed=case.seed, perturb=case.perturb,
                          command=case.command, duration_s=case.steps*DT, termination='reference_error',
                          reason=str(exc)) for group in paths], [], [], [], {})
    # 参考失败是同一组命令的共同问题。缩小批次，保留其他有效配对试次。
    middle = len(cases)//2
    rows, steps, commands, misses, media = interrupted_roll(paths, cases[:middle], root, cpu, **kwargs)
    more_rows, more_steps, more_commands, more_misses, more_media = interrupted_roll(
        paths, cases[middle:], root, cpu, **kwargs)
    return rows+more_rows, steps+more_steps, commands+more_commands, misses+more_misses, media | more_media


def evaluate(out, root, *, interrupted=False, cfg=None, historical=None):
    cfg = cfg or config_for()
    directory = out/RUN
    marker = directory/'train.exitcode'
    code = marker.read_text().strip() if marker.is_file() else ''
    if not code.isdecimal() or (code != '0') != interrupted:
        raise RuntimeError('需要已退出的训练。异常结束时用 evaluate --interrupted 评估现有权重')
    frozen = json.loads((out/'preflight.json').read_text())
    if frozen['protocol'] != protocol(cfg):
        raise ValueError('独立评估协议发生变更')
    ledger = json.loads((directory/'evaluation.json').read_text())
    ckpt = directory/'checkpoints'
    if interrupted:
        saved = torch.load(ckpt/'last.pt', map_location='cpu', mmap=True, weights_only=False)
        iteration = saved['progress']['joint']
        del saved
        if not iteration:
            raise RuntimeError('没有已保存的联合训练权重')
    else:
        iteration = ledger['best']['best_multidirectional']['iteration']
    final = out/('interrupted_evaluation' if interrupted else 'final_evaluation')
    final.mkdir(parents=True, exist_ok=True)
    archive = final/'gait_preview.npz'
    milestone = 'M6.3.1' if cfg.get('generator_revision') == 'F' else 'M6.3'
    reference_label = 'M3.14.1-F' if milestone == 'M6.3.1' else 'M3.13-R2'
    lock = final/'selected.json'
    selected = json.loads(lock.read_text()) if lock.is_file() else dict(iteration=iteration, batches={})
    if selected['iteration'] != iteration:
        raise ValueError('复评使用的权重轮次发生变化')
    weight = ckpt/f'iter_{iteration:04d}.pt'
    if interrupted and not weight.is_file():
        weight = ckpt/'last.pt'
    paths = {'M63': ('online', weight)}
    suites = final_cases(cfg)
    if interrupted:
        if 'reference_recheck' not in selected:
            selected['reference_recheck'] = diagnose_reference(directory, root, cfg)
            write_json(lock, selected)
            print(f'故障原指令独立复现 {selected["reference_recheck"]}', flush=True)
        # 同一批冻结短段同时测周期权重和最新权重。
        last_checked = max(map(int, ledger['cycles']), default=0)
        if last_checked and last_checked != iteration:
            if selected.get('periodic_iteration', last_checked) != last_checked:
                raise ValueError('断点复评的配对周期权重发生变化')
            selected['periodic_iteration'] = last_checked
    examples = dict(forward='F2', turning='turning_30s_1', spin='spin_30s_1', dynamic=suites['dynamic'][0].name)
    if 'backward' in suites:
        examples['backward'] = 'backward_30s_1'

    def paired(candidates, cases, *args, **kwargs):
        is_forward = cases[0].name.startswith(('F1', 'F2', 'F3', 'forward_'))
        if is_forward or (interrupted and cases[0].finite):
            candidates = candidates | {'A1750': ('online', None)}
        if historical:
            candidates = candidates | historical
        if interrupted:
            if cases[0].finite and (other := selected.get('periodic_iteration')):
                candidates = candidates | {f'M63-{other}': ('online', ckpt/f'iter_{other:04d}.pt')}
            return interrupted_roll(candidates, cases, *args, **kwargs)
        return roll(candidates, cases, *args, **kwargs)

    def demo(group, case):
        return next((f'{k}_{group}' for k, v in examples.items()
                     if case.name == v and case.seed == HOLDOUT_SEEDS[0][0]), None)

    def write_demo(media):
        _, data = load_archive(archive)
        data.update({f'{g}_{key}': value for g, case in media.items() for key, value in case.items()})
        save_archive(archive, dict(iteration=iteration, modes=list(examples), examples=examples,
                                   milestone=milestone, reference_label=reference_label), data)

    write_final_batches(final, root, paths, suites, selected, demo, write_demo, roll=paired)

    from .m63_visuals import heatmaps
    heatmaps(final, policy_label=milestone)


def render(out, root, *, interrupted=False):
    from .m63_visuals import render_final

    return render_final(out/('interrupted_evaluation' if interrupted else 'final_evaluation'), root,
                        preview_s=12 if interrupted else None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('periodic',))
    parser.add_argument('--group', choices=('online',), required=True)
    parser.add_argument('--iteration', type=int, required=True)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--last', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    periodic(args.out, args.reference_root, args.iteration, last=args.last)


if __name__ == '__main__':
    sys.exit(main())
