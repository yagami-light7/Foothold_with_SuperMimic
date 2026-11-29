"""验证长段截断、不跨复位采样及独立的停滞判据。"""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

os.environ['SUPERMIMIC_ROBOT'] = 'roban'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from supermimic.buffer import ReplayBuffer
from supermimic.integration.m60_training import OnlineLearner, episode_flags, reference_end_tick
from supermimic.integration.m61_sampling import bins, commands, schedule
from supermimic.integration.m621_evaluation import cycle_status, final_cases, ranking, selection_cases
from supermimic.integration.m621_task import MAX_TICK, MIN_TICK, gait_phase, mixed_clip, mixed_metadata, sample_duration

from test_m61 import example


class Contracts(unittest.TestCase):
    def test_duration_seed_is_independent_and_immutable(self):
        gait_rng = torch.Generator().manual_seed(50003)
        time_rng = torch.Generator().manual_seed(62101)
        draw, category, _ = commands(20_000, gait_rng)
        flag, requested, tick = sample_duration(len(draw), time_rng, .5)
        self.assertLess(abs(float(flag.float().mean())-.5), .015)
        self.assertLess(abs(float(requested.mean())-16.), .04)
        self.assertLess(abs(float(torch.corrcoef(torch.stack((draw[:, 0], requested)))[0, 1])), .025)
        self.assertLess(abs(float(torch.corrcoef(torch.stack(((category == 3).double(), flag.double())))[0, 1])), .025)
        self.assertEqual((int(tick.min()), int(tick.max())), (MIN_TICK, MAX_TICK))
        offset, limits, request, _, groups = mixed_metadata('cpu')
        short = schedule(draw[:, 1])[-1]
        request_bin = bins(*draw[:, :2].T)
        clips, end = mixed_clip(short, category, request_bin, tick, flag, offset)
        torch.testing.assert_close(end, limits[clips], rtol=0, atol=0)
        torch.testing.assert_close(clips >= offset, flag)
        torch.testing.assert_close(request[clips], request_bin)
        torch.testing.assert_close(groups[clips], category)
        clock = torch.tensor([0, 20, 24, 81, 240, 260])
        torch.testing.assert_close(gait_phase(torch.tensor([0, 1, 1, 2, 3, 0]), clock),
                                   torch.tensor([0, 0, 0, 1, 2, 3]))

    def test_time_limit_does_not_clear_bootstrap(self):
        tick = torch.tensor([240, 600, 600, 300, 123, 650])
        limit = torch.tensor([240, 600, 600, 300, 900, 900])
        finite = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.bool)
        fall = torch.tensor([0, 0, 1, 1, 0, 0], dtype=torch.bool)
        manual = torch.tensor([0, 0, 0, 0, 1, 0], dtype=torch.bool)
        end, timeout, done = episode_flags(tick, limit, finite, fall, manual)
        self.assertEqual(end.tolist(), [True, False, False, False, False, False])
        self.assertEqual(timeout.tolist(), [False, True, False, False, True, False])
        self.assertEqual(done.tolist(), [True, True, True, True, True, False])
        provider = SimpleNamespace(bank=SimpleNamespace(final_tick=lambda clips: limit[clips]), finite=finite)
        terminal = (tick >= reference_end_tick(provider, torch.arange(len(tick)))) | fall
        self.assertEqual(terminal.tolist(), [True, False, True, True, False, False])
        rewards = torch.full((1, len(tick)), .1)
        for value in (2., -2.):
            learner = SimpleNamespace(critic=lambda x: torch.full(x.shape[:-1], value), value_upper=8.,
                                      config=SimpleNamespace(gamma=.99, lam=.95), horizon=1)
            result = OnlineLearner.critic_targets(learner, torch.zeros(2, len(tick), 1), rewards, terminal[None].float())
            torch.testing.assert_close(result[0, :3], torch.tensor([.1, .1+.99*value, .1]))

    def test_replay_masks_timeout_but_keeps_final_state(self):
        replay = ReplayBuffer(4, 1, 'cpu')
        for frame, boundary in ((598, False), (599, True), (0, False), (1, False)):
            row = {k: torch.zeros_like(v[0]) for k, v in replay.data.items()}
            row.update(f=torch.tensor([frame]), ep_step=torch.tensor([frame]), done=torch.tensor([boundary]),
                       timeout=torch.tensor([boundary]))
            row['s1'].fill_(frame+1)
            replay.add(row)
        window = replay.sample_windows(1, 4)
        self.assertEqual(window['mask'][0].tolist(), [1., 1., 0., 0.])
        self.assertEqual(float(window['s1'][0, 1, 0]), 600.)
        replay._sample_indices = lambda *_: (torch.tensor([2]), torch.tensor([0]))
        sample, history, _ = replay.sample_starts(1, 10, return_indices=True)
        self.assertEqual(int(sample['f'][0]), 0)
        self.assertTrue(bool((history['f'] == 0).all()))

    def test_future_holdouts_are_disjoint(self):
        short, long = selection_cases()
        p = final_cases()
        self.assertEqual([len(p[k]) for k in ('grid', 'random', 'historical', 'continuous_long')], [196, 128, 63, 36])
        holdout = {c.seed for key, cases in p.items() if key.startswith('new') for c in cases}
        earlier = {c.seed for c in short+long}|{c.seed for key, cases in p.items() if not key.startswith('new') for c in cases}
        self.assertFalse(holdout & earlier)
        self.assertFalse(any(c.dynamic for c in short+long))
        self.assertTrue(any(c.dynamic for c in p['historical_long']))

    def test_failing_gates_do_not_hold_stagnation(self):
        for key, failed_value in (('root_z_rmse_m', .02213), ('root_heading_rmse_deg', 5.046)):
            record = example()
            short = [row | dict(root_z_rmse_m=.01, root_heading_rmse_deg=2.) for row in record['short']]
            short = [row | {key: failed_value} for row in short]
            long = [record['long'][0] | dict(case='L_G06_30', **{key: failed_value})]
            rank, metrics = ranking(short, long)
            self.assertFalse(metrics['gate_passed'])
            status = dict(monitor=list(rank), stagnant=0)
            for joint, stagnant in ((500, 1), (750, 1), (1000, 2), (1500, 3)):
                status = cycle_status(status, rank, joint, full=joint % 500 == 0)
                self.assertEqual(status['stagnant'], stagnant)
                self.assertEqual(status['stop'], joint == 1500)
            self.assertEqual(status['stop_reason'], 'stagnation')
            self.assertEqual(cycle_status(status, rank, 250, numerical=True)['stop_reason'], 'numerical')
            better = (*rank[:2], rank[2]+.02, *rank[3:])
            self.assertEqual(cycle_status(status, better, 1500)['stagnant'], 0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
