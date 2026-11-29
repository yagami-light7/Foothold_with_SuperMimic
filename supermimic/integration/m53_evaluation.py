"""冻结 A/B 权重的周期与最终 CUDA Newton 评估。"""

from argparse import ArgumentParser
from collections import ChainMap
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch

from ..kinematics import RobotKinematics
from .m48_evaluation import load_archive, save_archive
from .m5_selection import CONTACT_STABILITY, HANDS, POSE_BALANCED, eligible_iterations, score
from .m50_evaluation import DEFAULT_SEEDS, HOLDOUT_SEEDS, PERTURB_SEEDS, TRACE_FIELDS
from .m50_reference import MANIFEST, REFERENCE_ROOT, REPO, load_clip, read_manifest
from .m51_evaluation import evaluate_cases
from .m52_audit import frozen_task
from .m52_evaluation import NEW_SEEDS, SELECT, compare_summary, paired_windows, periodic
from .m52_task import OUTPUT as M52_OUTPUT, RootTiltMDP
from .m53_metrics import measure_keypoints
from .m53_task import GROUPS, OUTPUT, SOURCE, TRANSFER


BASELINE_ARCHIVE = M52_OUTPUT/'cuda_evaluation.npz'
ORIGINAL_ARCHIVE = OUTPUT/'cuda_evaluation.npz'
RECHECK_OUTPUT = OUTPUT/'recheck'
HISTORICAL_FINALISTS = ('c1000', 'a500', 'b2000')
HISTORICAL_SEEDS = SELECT+NEW_SEEDS
ARCHIVE_FIELDS = (*TRACE_FIELDS, 'foot_angular_velocity')


def rank(nominal, perturb=None, *, tilt_first=False, hand_baseline=None):
    # 保留共享周期入口的关键字参数，对应接触稳定与姿态均衡两个视角。
    weights = POSE_BALANCED if tilt_first else CONTACT_STABILITY
    return score(nominal, perturb, weights=weights, hand_baseline=hand_baseline).order


def load_baseline(args):
    source = torch.load(SOURCE, map_location='cpu', weights_only=False, mmap=True)
    kin = RobotKinematics('cpu')
    with np.load(BASELINE_ARCHIVE, allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].item())
        if not meta.get('complete') or meta['winners']['c'] != 'c1000':
            raise ValueError('需要 M5.2 独立终评中已锁定的 C1000')
        baseline = meta['cases']['c1000']
        relative = SOURCE.relative_to(REPO).parts
        if Path(baseline['checkpoint']).parts[-len(relative):] != relative:
            raise ValueError('C1000 的历史检查点与当前路径不符')
        baseline['checkpoint'] = str(SOURCE)
        arrays = {}
        for split, table in (('train', 'seen'), ('heldout', 'heldout')):
            for entry in read_manifest(args.library)[split]:
                motion = load_clip(entry, kin, 'cpu', args.reference_root, split)
                mdp = frozen_task(kin, motion, source, RootTiltMDP)
                for row in baseline[table][entry['clip_id']].values():
                    prefix = row['prefix']
                    traces = {key: archive[prefix+key] for key in ARCHIVE_FIELDS}
                    arrays.update({prefix+key: value for key, value in traces.items()})
                    row.update(measure_keypoints(traces, row, mdp))
    return baseline, arrays


def frozen_groups(args, root, group_names):
    expected = {entry['clip_id']: len(DEFAULT_SEEDS) for entry in read_manifest(args.library)['train']}
    groups = {}
    for group in group_names:
        directory = root/GROUPS[group]
        marker = directory/'train.exitcode'
        if not marker.is_file() or marker.read_text().strip() != '0':
            raise ValueError(f'M5.3-{group.upper()} 正式训练尚未完成')
        periodic_results = json.loads((directory/'evaluation/results.json').read_text())
        iterations = eligible_iterations(periodic_results['milestones'], 2000, expected_attempts=expected)
        groups[group] = {f'{group}{iteration}': directory/'checkpoints'/f'iter_{iteration:04d}.pt'
                         for iteration in iterations}
        for path in groups[group].values():
            if not path.is_file():
                raise FileNotFoundError(path)
    return groups


@contextmanager
def historical_cases(args, recheck):
    if not recheck:
        baseline, arrays = load_baseline(args)
        yield {'c1000': baseline}, arrays
        return
    with (np.load(BASELINE_ARCHIVE, allow_pickle=False) as baseline,
          np.load(ORIGINAL_ARCHIVE, allow_pickle=False) as previous):
        original = json.loads(previous['metadata'].item())
        if not original.get('complete') or original['winners'] != {'a': 'a500', 'b': 'b2000'}:
            raise ValueError('需要原 M5.3 终评锁定的 A500 和 B2000')
        # M5.3 已为 C1000 计算肘部关键点，原始轨迹仍由 M5.2 归档持有。
        # 两代都存在 b2000 前缀。配对时优先使用本代归档，C1000 再从旧档读取。
        yield {name: original['cases'][name] for name in HISTORICAL_FINALISTS}, ChainMap(previous, baseline)


def paired_resets(cases, arrays):
    resets = {}
    for case in cases.values():
        for table in ('seen', 'heldout'):
            for clip, rows in case.get(table, {}).items():
                for seed, row in rows.items():
                    state = arrays[row['prefix']+'state'][0]
                    np.testing.assert_allclose(state, resets.setdefault((clip, int(seed)), state), atol=1e-7, rtol=0.,
                                               err_msg=f'{clip}/{seed} 的 Reset 与归档不一致')
    return resets


def select_candidates(args, info, cases, arrays, groups, window_options):
    info['selection_windows_s'] = paired_windows(args, cases, arrays, 'train', SELECT, **window_options)
    for case in cases.values():
        case['nominal'] = compare_summary(case['seen'], DEFAULT_SEEDS)
        case['perturb'] = compare_summary(case['seen'], PERTURB_SEEDS)
    hand_baseline = HANDS.measure(cases['c1000']['nominal'])
    if hand_baseline is None:
        raise ValueError('C1000 缺少配对窗内的手部位置基线')
    sources = [name for names in groups.values() for name in names]
    scores = {name: score(cases[name]['nominal'], cases[name]['perturb'], hand_baseline=hand_baseline)
              for name in sources}
    info['selection_scores'] = {name: asdict(result) for name, result in scores.items()}
    info['selection_hand_baseline_m'] = hand_baseline
    for name, result in scores.items():
        print(f'{name.upper()} SELECT 完整率/存活率 {result.outcomes}，'
              f'接触 {result.accepted_contact}，身体 {result.accepted_body}，手部 {result.kept_hands}，'
              f'分项 {result.scores}，总分 {result.total}', flush=True)
    return {group: max(names, key=lambda name: scores[name].order) for group, names in groups.items()}


def final(args, *, recheck=False):
    archive = args.out/'cuda_evaluation.npz'
    info, arrays = load_archive(archive)
    if archive.exists() and info.get('recheck', False) != recheck:
        raise ValueError('复评模式与现有归档不一致')
    if info.get('complete'):
        print('已有完整归档，冻结候选', info['winners'], flush=True)
        return
    root = OUTPUT if recheck else args.out
    groups = frozen_groups(args, root, ('b',) if recheck else GROUPS)
    info.update(recheck=recheck, baseline_archive=str(BASELINE_ARCHIVE.relative_to(REPO)),
                selection_candidates={group: list(names) for group, names in groups.items()})
    sources = {name: path for names in groups.values() for name, path in names.items()}

    def save_progress():
        save_archive(archive, info, arrays)

    window_options = dict(source=SOURCE, mdp_type=RootTiltMDP, measure=measure_keypoints)
    with historical_cases(args, recheck) as (history, old_arrays):
        cases = info['cases']
        cases.update(history)
        read_arrays = ChainMap(arrays, old_arrays)
        if recheck:
            info['original_archive'] = str(ORIGINAL_ARCHIVE.relative_to(REPO))
        options = dict(arrays=arrays, resets=paired_resets(cases, read_arrays), measure=measure_keypoints,
                       on_clip_complete=save_progress)
        if 'winners' not in info:
            for name, path in sources.items():
                case = cases.setdefault(name, dict(checkpoint=str(path), seen={}))
                if case['checkpoint'] != str(path):
                    raise ValueError(f'{name} 冻结候选的路径已变化')
                evaluate_cases(args, path, case['seen'], seeds=SELECT, prefix=name, **options)
            info['winners'] = select_candidates(args, info, cases, read_arrays, groups, window_options)
            save_progress()
        winners = info['winners']
        print('SELECT 已锁定', winners, flush=True)
        for name in winners.values():
            if 'heldout' in history.get(name, {}):
                continue
            evaluate_cases(args, sources[name], cases[name]['seen'], seeds=HOLDOUT_SEEDS, prefix=name, **options)
            evaluate_cases(args, sources[name], cases[name].setdefault('heldout', {}), split='heldout',
                           seeds=HISTORICAL_SEEDS, prefix=name, **options)
        finalists = {name: cases[name] for name in (*history, *winners.values())}
        info['finalists'] = list(finalists)
        info['historical_windows_s'] = {
            'seen': paired_windows(args, finalists, read_arrays, 'train', SELECT+HOLDOUT_SEEDS, **window_options),
            'heldout': paired_windows(args, finalists, read_arrays, 'heldout', HISTORICAL_SEEDS, **window_options)}
        cohorts = dict(nominal=('seen', DEFAULT_SEEDS), perturb=('seen', PERTURB_SEEDS),
                       historical_reset=('seen', HOLDOUT_SEEDS), historical_unseen_nominal=('heldout', DEFAULT_SEEDS),
                       historical_unseen_perturb=('heldout', PERTURB_SEEDS), historical_unseen_130x=('heldout', NEW_SEEDS))
        for case in finalists.values():
            for name, (split, seeds) in cohorts.items():
                case[name] = compare_summary(case[split], seeds)
        info['complete'] = True
        save_progress()
    print('M5.3 已完成历史配对，组内冻结候选', winners, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('periodic', 'final', 'recheck'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--library', type=Path, default=MANIFEST)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    args = parser.parse_args()
    recheck = args.mode == 'recheck'
    args.out = args.out or (RECHECK_OUTPUT if recheck else OUTPUT)
    torch.set_num_threads(2)
    if args.mode == 'periodic':
        if args.checkpoint is None:
            parser.error('周期评估需要本组冻结检查点')
        periodic(args, groups=GROUPS, transfer=TRANSFER, group_field='m53_group', measure=measure_keypoints, score=rank)
    else:
        final(args, recheck=recheck)


if __name__ == '__main__':
    main()
