"""用合成边界与 M5.3 周期归档校验选模排序，仅在 CPU 执行。"""

from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ['SUPERMIMIC_ROBOT'] = 'roban'

from supermimic.integration.m5_selection import (CONTACT_STABILITY, POSE_BALANCED, SELECT_WEIGHTS,
                                                HANDS, Metric, eligible_iterations, score)


def read_periodic(group):
    path = REPO/'outputs/m5_3'/group/'evaluation/results.json'
    return json.loads(path.read_text())


def set_metric(rows, path, value):
    *parents, field = path.split('.')
    for row in rows.values():
        level = row['observed']
        for key in parents:
            level = level[key]
        level[field] = value


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = read_periodic('a_baseline')
        cls.b = read_periodic('b_elbow_position')

    def baseline(self):
        return deepcopy(self.b['milestones']['500']['nominal'])

    def test_inclusive_engineering_gates(self):
        rows = self.baseline()
        boundaries = {
            'stance.plan_load_fraction': .97, 'stance.support.omega.rms': .20,
            'stance.planned_stance.yaw_rms_deg': 5., 'stance.all.so3_rms_deg': 6.,
            'foot_position_rmse_m': .010, 'posture.all.tilt_rms_deg': 2.,
            'body.root_z_rmse_m': .020, 'body.root_heading_rmse_deg': 5.,
            'upper_smoothness.after_startup.acceleration_rms_rad_s2': 30.,
            'upper_smoothness.after_startup.jerk_rms_rad_s3': 2000.,
        }
        for path, value in boundaries.items():
            set_metric(rows, path, value)
        at_limit = score(rows)
        self.assertTrue(at_limit.accepted_contact and at_limit.accepted_body)
        for path, value in boundaries.items():
            with self.subTest(path=path):
                out = deepcopy(rows)
                set_metric(out, path, value-.000001 if path == 'stance.plan_load_fraction' else value+.000001)
                candidate = score(out)
                self.assertFalse(candidate.accepted_contact and candidate.accepted_body)
                self.assertGreater(at_limit.order, candidate.order)

    def test_load_and_elbow_small_differences(self):
        steady = self.baseline()
        less_steady = deepcopy(steady)
        set_metric(steady, 'stance.plan_load_fraction', .9819)
        set_metric(less_steady, 'stance.plan_load_fraction', .9879)
        self.assertEqual(score(steady).order, score(less_steady).order)
        for rows, elbow in ((steady, [.0254, .0273]), (less_steady, [.0235, .0254])):
            set_metric(rows, 'keypoints.elbow.local_rmse_m', elbow)
        for path, value in {
            'stance.support.omega.rms': .166, 'stance.support.segment_mean.distance_mm': 17.08,
            'foot_position_rmse_m': .00702, 'arm_hf_power': .0994,
            'control.angle_over_limit_frame_ratio': .168,
        }.items():
            set_metric(less_steady, path, value)
        for weights in (CONTACT_STABILITY, POSE_BALANCED, SELECT_WEIGHTS):
            self.assertGreater(score(steady, weights=weights).order, score(less_steady, weights=weights).order)

    def test_complete_and_survival_precede_quality(self):
        good = self.baseline()
        bad = deepcopy(good)
        set_metric(bad, 'stance.plan_load_fraction', .9)
        for rows, counts in ((good, (6, 3, 3)), (bad, (4, 4, 4))):
            for row, count in zip(rows.values(), counts, strict=True):
                row.update(attempts=6, complete=count, survives=6)
        nominal = self.baseline()
        self.assertGreater(score(bad).order, score(good).order)
        self.assertGreater(score(nominal, bad).order, score(nominal, good).order)
        bad['F1']['survives'] = 5
        self.assertGreater(score(nominal, bad).order, score(nominal, good).order)
        for row in good.values():
            row['complete'] = 4
        self.assertGreater(score(nominal, good).order, score(nominal, bad).order)
        good['F1']['survives'] = 4
        self.assertGreater(score(bad).order, score(good).order)

    def test_missing_measurements_and_hand_gate(self):
        rows = self.baseline()
        self.assertTrue(score(rows, hand_baseline=HANDS.measure(rows)).kept_hands)
        self.assertFalse(score(rows, hand_baseline=.02).kept_hands)
        set_metric(rows, 'stance.support.omega.rms', None)
        result = score(rows)
        self.assertFalse(result.accepted_contact)
        self.assertIsNone(result.total)
        json.dumps(asdict(result), allow_nan=False)
        self.assertLess(score({}).order, score(rows).order)
        self.assertLess(score(self.baseline(), {}).order, score(self.baseline(), self.baseline()).order)

    def test_m6_without_elbows_and_with_custom_scales(self):
        rows = self.baseline()
        set_metric(rows, 'keypoints.elbow.local_rmse_m', [None, .022])
        self.assertIsNone(score(rows).total)
        no_pose = score(rows, weights=(1, 2, 3), pose_terms=(), hand_baseline=0.)
        self.assertEqual(no_pose.weights, (1/3, 2/3, 0.))
        self.assertTrue(no_pose.kept_hands)
        self.assertIsNotNone(no_pose.total)
        term = Metric('hands', 'keypoints.hand.local_rmse_m', .050)
        result = score(rows, weights=(0, 0, 1), pose_terms=(term,))
        self.assertAlmostEqual(result.total, term.measure(rows)/.050)
        self.assertEqual(result.accepted_contact, no_pose.accepted_contact)
        with self.assertRaises(ValueError):
            score(rows, weights=(0, 0, 1), pose_terms=())

    def test_real_milestones_and_purity(self):
        expected = dict.fromkeys(('F1', 'F2', 'F3'), 3)
        self.assertEqual(eligible_iterations(self.a['milestones'], 2000, expected_attempts=expected),
                         [500, 1000, 1500, 2000])
        self.assertEqual(eligible_iterations(self.b['milestones'], 2000, expected_attempts=expected),
                         [500, 1500, 2000])
        self.assertEqual((self.b['best_contact_stability'], self.b['best_multi_reference']), (2000, 2000))
        b500 = self.baseline()
        previous = deepcopy(b500)
        b2000 = self.b['milestones']['2000']['nominal']
        for weights in (CONTACT_STABILITY, POSE_BALANCED, SELECT_WEIGHTS):
            result = score(b500, weights=weights)
            self.assertGreater(result.order, score(b2000, weights=weights).order)
            self.assertEqual(result, score(dict(reversed(b500.items())), weights=weights))
        self.assertEqual(b500, previous)

    def test_nominal_coverage_and_last_candidate(self):
        missing = self.baseline()
        del missing['F2']
        partial = self.baseline()
        partial['F2'].update(complete=2, attempts=2)
        milestones = {'500': {'nominal': missing}, '800': {'nominal': partial}}
        expected = dict.fromkeys(('F1', 'F2', 'F3'), 3)
        self.assertEqual(eligible_iterations(milestones, 1000, expected_attempts=expected), [1000])

    def test_legacy_and_periodic_compatibility(self):
        from supermimic.integration.m52_evaluation import rank as legacy_rank
        from supermimic.integration.m53_evaluation import rank as periodic_rank

        rows = self.baseline()
        previous = deepcopy(rows)
        for tilt_first, weights in ((False, CONTACT_STABILITY), (True, POSE_BALANCED)):
            self.assertEqual(legacy_rank(rows, tilt_first=tilt_first), legacy_rank(previous, tilt_first=tilt_first))
            self.assertEqual(periodic_rank(rows, tilt_first=tilt_first), score(rows, weights=weights).order)
        self.assertEqual(rows, previous)

    def test_historical_trace_sources(self):
        import numpy as np
        from supermimic.integration.m53_evaluation import BASELINE_ARCHIVE, ORIGINAL_ARCHIVE, historical_cases

        with (historical_cases(None, True) as (cases, traces),
              np.load(BASELINE_ARCHIVE, allow_pickle=False) as baseline,
              np.load(ORIGINAL_ARCHIVE, allow_pickle=False) as original):
            for name, source in (('c1000', baseline), ('a500', original), ('b2000', original)):
                prefix = cases[name]['seen']['F2']['1001']['prefix']
                np.testing.assert_array_equal(traces[prefix+'state'], source[prefix+'state'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
