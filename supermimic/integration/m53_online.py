"""用 M5.2 的六个 M3.13 R2 工况配对比较 C1000 与冻结 A/B。"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch

from .m50_reference import REFERENCE_ROOT
from .m52_online import run_pair, scenarios, spatial, write_results
from .m53_metrics import keypoint_metrics
from .m53_task import OUTPUT, SOURCE, ArmKeypoints


def spatial_with_elbows(data, end, kin):
    def analyze(state, target, kin, segments):
        audit = keypoint_metrics(state, target, kin, ArmKeypoints(kin), segments=segments)
        pose = audit['posture']['all']
        arms = audit['keypoints']
        names = ('elbow_world_m_rms', 'upper_arm_local_deg_rms', 'upper_arm_world_deg_rms',
                 'forearm_local_deg_rms', 'forearm_world_deg_rms', 'hand_orientation_rms')
        detail = {key: pose[key] for key in names}
        for name in ('elbow', 'hand'):
            detail.update({f'{name}_{key}': value for key, value in arms[name].items()})
        return audit['posture'], detail

    return spatial(data, end, kin, analyze=analyze)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(args.out/'cuda_evaluation.npz', allow_pickle=False) as package:
        info = json.loads(package['metadata'].item())
    if not info.get('complete'):
        parser.error('请先完成 M5.3 独立离线复评')
    groups = 'ab'
    if info.get('recheck'):
        if info['winners']['b'] == 'b2000':
            print('B2000 已有同口径在线回归，沿用原 M5.3 结果', flush=True)
            return
        groups = 'b'
    paths = {'M5.2-C1000': SOURCE}
    for group in groups:
        winner = info['winners'][group]
        paths[f'M5.3-{winner.upper()}'] = Path(info['cases'][winner]['checkpoint'])
    rows = run_pair(paths, args.reference_root, scenarios(), spatial_metrics=spatial_with_elbows)
    write_results(args.out/'online_regression.csv', rows)


if __name__ == '__main__':
    main()
