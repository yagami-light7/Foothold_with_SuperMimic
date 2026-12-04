"""验证周期接缝、接触锚点和跨站立段的相位与先验。"""

import numpy as np
import pytest

from roban_motion.gait import SwingEvent
from roban_motion.m39_prior import TAU, build_prior
from roban_motion.robot import RobanModel


@pytest.fixture(scope="module")
def prior():
    robot = RobanModel()
    return build_prior(robot)


def test_periodic_prior_is_c2_and_locally_adjusted(prior):
    archive = prior.archive()
    np.testing.assert_allclose(prior.spline(0.), prior.spline(TAU), atol=1e-14)
    for order in (1, 2):
        eps = 1e-7
        np.testing.assert_allclose(prior.spline(TAU-eps, order), prior.spline(eps, order), atol=5e-4)
    middle = ((archive["phase"] > archive["seam_width_rad"])
              & (archive["phase"] < TAU-archive["seam_width_rad"]))
    np.testing.assert_array_equal(archive["joint_position"][middle], archive["raw_joint_position"][middle])
    assert np.max(abs(archive["joint_position"]-archive["raw_joint_position"])) < .10


def test_event_aligned_prior_preserves_standing_and_varies_phase_rate(prior):
    time = np.arange(301)/50.
    events = (
        SwingEvent("left", .80, 1.60, 0),
        SwingEvent("right", 1.78, 2.50, 1),
        SwingEvent("left", 2.74, 3.70, 2),
        SwingEvent("right", 5.20, 6.00, 3),
    )
    track = prior.sample(time, events, step_kind=("start", "walk", "close", "start"),
                         step_start_frame=(30, 80, 125, 250))
    phase, weight = track["phase"], track["weight"]
    assert np.min(np.diff(phase)) >= -1e-12
    expected = np.array([prior.event_phase[i]+TAU*turn
                         for i, turn in ((3, 0), (0, 1), (1, 1), (2, 1),
                                         (3, 1), (0, 2), (1, 2), (2, 2))])
    np.testing.assert_allclose(phase[[40, 80, 89, 125, 137, 185, 260, 300]], expected, atol=1e-12)
    np.testing.assert_array_equal(weight[[0, 30, 80, 125, 185, 215, 250, 300]], [0., 0., 1., 1., 0., 0., 0., 1.])
    np.testing.assert_allclose(phase[185:251], 2*TAU)
    np.testing.assert_allclose(track["joint_position"][185:251],
                               np.broadcast_to(prior.standing["joint_position"], (66, 21)), atol=1e-14)
