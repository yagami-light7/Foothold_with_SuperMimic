"""核对连续采样、留出协议和未达门槛时的停滞。"""

import os
from pathlib import Path
import sys
import unittest

os.environ['SUPERMIMIC_ROBOT'] = 'roban'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from supermimic.integration.m61_evaluation import decision_score, protocol, stopping
from supermimic.integration.m61_sampling import (ANCHORS, HIGH, LOW, bins, commands, continuous,
                                                episode_ids, episode_metadata, schedule)


def example(landing=60):
    observed = dict(
        complete=True, survived=True, termination='reference_end', matched=4, planned=4,
        foot_rmse_m=.009, foot_so3_deg=3., stance_yaw_deg=2., plan_load_fraction=.98,
        root_xy_rmse_m=.047, root_z_rmse_m=.02213, root_heading_rmse_deg=2.5, tilt_rms_deg=1.3,
        loaded_normal_angular_speed_rms_rad_s=.13, loaded_sole_speed_rms_m_s=.025,
        loaded_segment_slide_mean_mm=13., elbow_local_rmse_m=[.05, .06], hand_local_rmse_m=[.044, .049],
        upper_arm_world_deg_rms=[12., 13.], forearm_world_deg_rms=[20., 21.],
        upper_acc=20., upper_jerk=1300., arm_hf_power=.07, over_limit_ratio=.0, clamp_ratio=.003)
    return dict(short=[observed | dict(seed=61101, case=case) for case in ('F1', 'F2', 'F3', 'K00')],
                long=[observed | dict(case='L_H1_30', planned=60, matched=landing, seed=61121)])


class Contracts(unittest.TestCase):
    def test_sampling_mixture_and_independence(self):
        rng = torch.Generator().manual_seed(0)
        x, category, _ = commands(30_000, rng)
        measured = torch.bincount(category, minlength=4)/len(x)
        torch.testing.assert_close(measured, torch.tensor([1/15, 1/15, 1/15, .8]), atol=.01, rtol=0)
        continuous_x = x[category == 3]
        self.assertLess(abs(float(torch.corrcoef(continuous_x[:, :2].T)[0, 1])), .025)
        self.assertTrue(bool((continuous_x[:, :2] >= x.new_tensor(LOW)).all() and
                             (continuous_x[:, :2] <= x.new_tensor(HIGH)).all() and (x[:, 2] == 0).all()))

    def test_episode_end_is_immutable_in_snapshot_id(self):
        x = torch.tensor(ANCHORS, dtype=torch.float64)
        lift, touch, end = schedule(x[:, 1])
        self.assertEqual(end.tolist(), [300, 260, 240])
        self.assertEqual(touch[0].tolist(), [80, 140, 200, 260])
        self.assertEqual(touch[2].tolist(), [65, 110, 155, 200])
        self.assertTrue(bool((touch > lift).all()))
        random = continuous(512, 611)
        end = schedule(random[:, 1])[-1]
        table, request, _, categories = episode_metadata('cpu')
        request_bin = bins(*random[:, :2].T)
        clips = episode_ids(torch.full_like(end, 3), request_bin, end)
        torch.testing.assert_close(table[clips], end)
        torch.testing.assert_close(request[clips], request_bin)
        self.assertTrue(bool((categories[clips] == 3).all()))

    def test_paired_bank_requests(self):
        anchors = torch.tensor(ANCHORS, dtype=torch.float64)
        library = torch.cat((anchors, continuous(1024, 61031)))
        first = commands(256, torch.Generator().manual_seed(5), catalogue=library)
        second = commands(256, torch.Generator().manual_seed(5), catalogue=library)
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(first[0], library[first[2]], atol=0, rtol=0)

    def test_frozen_protocol_is_seed_disjoint(self):
        plan = protocol()
        selection = {row['seed'] for k in ('selection', 'selection_long') for row in plan[k]}
        final = {row['seed'] for k in ('grid', 'random', 'historical', 'long') for row in plan[k]}
        self.assertFalse(selection & final)
        self.assertEqual(len(plan['grid']), 49*4)
        self.assertEqual(len(plan['random']), 32*4)
        self.assertEqual(len({tuple(x['command']) for x in plan['random']}), 32)

    def test_m60_b250_can_stagnate_before_passing_root_gate(self):
        rank, frozen, quality = decision_score(example())
        self.assertFalse(quality['gate_passed'])
        self.assertAlmostEqual(quality['gate_violations']['root_z'], .1065)
        cycle = stopping({}, frozen, 500)
        for iteration, matched in ((1000, 58), (1500, 55), (2000, 54)):
            weak, _, _ = decision_score(example(matched))
            self.assertGreater(rank, weak)
            cycle = stopping(cycle, frozen, iteration)
        self.assertEqual(cycle['stagnant'], 3)
        self.assertEqual(cycle['stop_reason'], 'stagnation')
        self.assertFalse(stopping(cycle, frozen, 750)['stop'])
        self.assertFalse(stopping(cycle, frozen, 2000, fixed_budget=True)['stop'])

    def test_numerical_and_sustained_degradation_are_independent(self):
        _, monitor, _ = decision_score(example())
        early = stopping({}, monitor, 250, numerical=True)
        self.assertEqual(early['stop_reason'], 'numerical')
        weak = stopping({}, monitor, 500, unhealthy=True)
        self.assertFalse(weak['stop'])
        self.assertEqual(stopping(weak, monitor, 1000, unhealthy=True)['stop_reason'], 'degradation')
        self.assertFalse(stopping(weak, monitor, 1000)['stop'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
