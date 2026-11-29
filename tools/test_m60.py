"""M6.0 的落脚诊断、有限任务时钟及原 Bootstrap 语义 CPU 检查。"""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch

from supermimic.integration.m60_evaluation import (DT, HOLDOUT_LONG_SEEDS, HOLDOUT_RESET_SEEDS, HOLDOUT_SEEDS,
                                                   SELECTION_LONG_SEEDS, SELECTION_RESET_SEEDS, SELECTION_SEEDS,
                                                   diagnostic, planned_events)
from supermimic.integration.m60_task import OnlineTicket
from supermimic.integration.m60_training import OnlineLearner
from roban_motion.m313_reference import FUTURE, WIDTH


class Contracts(unittest.TestCase):
    def foot(self):
        n = 100
        data = dict(foot=np.zeros((n, 2, 3)), foot_v=np.zeros((n, 2, 3)), contact=np.ones((n, 2), bool),
                    force=np.full((n, 2), 20.), foot_R=np.tile(np.eye(3), (n, 2, 1, 1)),
                    ref_foot_R=np.tile(np.eye(3), (n, 2, 1, 1)), foot_xy_speed=np.zeros((n, 2)),
                    planned_contact=np.ones((n, 2), bool), target=np.zeros((n, 2, 3)), phase=np.zeros((n, 2)))
        data['planned_contact'][20:60, 0] = False
        return data

    def test_landing_order_and_match(self):
        data = self.foot()
        data['contact'][28:60, 0] = False
        data['foot'][28:60, 0, 2] = .04
        lifted = planned_events(data['planned_contact'])
        self.assertEqual(lifted, [(20, 60, 0)])
        row, window, match = diagnostic(data, 99, lifted[0], None, 'reference_end')
        self.assertTrue(row['matched'])
        self.assertEqual(match, 60)
        self.assertEqual(row['actual_touch_s'], 60*DT)
        self.assertTrue(np.isfinite(window).all())
        row, _, _ = diagnostic(data, 99, lifted[0], 60, 'reference_end')
        self.assertEqual(row['reasons'], ['event_order'])

    def test_multiple_reasons_and_early_fall(self):
        data = self.foot()
        data['contact'][67:70, 0] = False
        data['foot'][67:70, 0, 2] = .005
        data['foot'][70, 0, 0] = .20
        row, _, _ = diagnostic(data, 70, (20, 60, 0), None, 'fall')
        self.assertFalse(row['matched'])
        self.assertTrue({'unload_duration', 'swing_clearance', 'position_xy',
                         'continuous_load', 'early_fall'} <= set(row['reasons']))

    def test_ticket_repeat_and_clamp(self):
        first = torch.tensor([3, 10])
        ids = torch.arange(2)
        bound = first+4
        versions = torch.zeros((2, FUTURE+1), dtype=torch.long)

        def read(ticket, nodes, offsets):
            return (100*ticket.envs[:, None]+nodes)[..., None].expand(*nodes.shape, WIDTH+6).float()

        ticket = OnlineTicket(ids, first, ids, ids, ids.bool(), bound, versions, read, ids.bool())
        ticks = torch.tensor([[3, 20], [11, 12]])
        actual = ticket.sample(ticks, ('q', 'elbow_local'))
        repeated = ticket.repeat(3).sample(ticks.repeat(3, 1), ('q', 'elbow_local'))
        torch.testing.assert_close(repeated['q'], actual['q'].repeat(3, 1, 1))
        self.assertEqual(actual['q'][0,1,0].item(), 7)
        self.assertEqual(actual['elbow_local'][1,1,1,0].item(), 112)

    def test_original_lambda_return_uses_negative_values(self):
        learner = object.__new__(OnlineLearner)
        learner.horizon = 2
        learner.config = SimpleNamespace(gamma=.9, lam=.95)
        learner.value_upper = 3.
        learner.critic = lambda x: x.squeeze(-1)
        v = torch.tensor([0., 2., -1.])[:, None, None]
        r = torch.zeros(2, 1)
        target = learner.critic_targets(v, r, torch.zeros_like(r))
        torch.testing.assert_close(target[:, 0], torch.tensor([.9*(.05*2-.95*.9), -.9]))
        terminal = learner.critic_targets(v, r, torch.tensor([[0.], [1.]]))
        torch.testing.assert_close(terminal[:, 0], torch.tensor([.09, 0.]))

    def test_frozen_holdout_seeds(self):
        select = set(SELECTION_SEEDS + SELECTION_RESET_SEEDS + SELECTION_LONG_SEEDS)
        heldout = set(HOLDOUT_SEEDS + HOLDOUT_RESET_SEEDS + HOLDOUT_LONG_SEEDS)
        self.assertFalse(select & heldout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
