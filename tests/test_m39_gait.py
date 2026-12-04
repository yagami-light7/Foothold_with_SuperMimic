"""验证变频相位、待生效指令、启停和连续落脚几何。"""

import numpy as np
import pytest

from roban_motion.gait import GaitParameters
from roban_motion.m36_library import contact_events
from roban_motion.m39_gait import GaitManager, plan_continuous_feet
from roban_motion.m39_root import _local_root_xy
from roban_motion.robot import RobanModel
from roban_motion.root import NominalReference


@pytest.fixture(scope="module")
def initial():
    robot = RobanModel()
    raw = NominalReference.from_model(robot)
    return robot, (raw.root_position, raw.root_quaternion, raw.foot_position, raw.foot_quaternion)


def test_online_stop_preserves_active_step_and_next_swing_remains_alternating():
    manager = GaitManager()
    walking = GaitParameters(.17, 1., .4, 0.)
    idle = GaitParameters(0., 0., .4, 0.)
    states = [manager.advance(walking if frame < 20 or frame >= 150 else idle) for frame in range(211)]
    assert states[20].swing_foot == "left"
    assert states[20].active_command == walking and states[20].pending_command == idle
    assert states[20].active_step is states[12].active_step
    first, closing, restart = manager.events[:3]
    assert (first.lift, first.touchdown, first.side) == (10, 50, 0)
    assert (closing.start, closing.lift, closing.touchdown, closing.side) == (50, 60, 100, 1)
    assert restart.start == 150 and restart.side == 0
    assert all(s.contacts == (True, True) and s.mode == "STANDING" for s in states[100:150])
    np.testing.assert_allclose([s.phase_unwrapped_rad for s in states[100:151]], 2*np.pi)


def test_variable_frequency_grid_matches_actual_contact_and_preserves_phase(initial):
    robot, pose = initial
    data = plan_continuous_feet(robot, 8., [(0., .17, 1.03, .4, 0.), (1.52, .17, .8333, .37, 0.),
                                          (4.34, .17, 1.1111, .42, 0.)], *pose)
    assert data["valid_frames"].all()
    assert contact_events(data["time"], data["contacts"]) == data["events"]
    assert set(np.round(data["effective_frequency_hz"], 3)) >= {0., .833, 1.111}
    assert np.all(np.diff(data["phase_unwrapped_rad"]) >= -1e-13)
    np.testing.assert_allclose(data["phase_unwrapped_rad"][data["touchdown_frame"]],
                               np.pi*np.arange(1, len(data["events"])+1))
    np.testing.assert_allclose((data["phase"][:, 1]-data["phase"][:, 0]) % 1., .5)
    np.testing.assert_equal(data["support_drift_m"], 0.)
    for key in ("velocity", "acceleration", "angular_velocity", "angular_acceleration"):
        np.testing.assert_equal(data[key][data["contacts"]], 0.)
    assert data["contacts"][-1].all()
    assert data["touchdown_time"][-1] <= data["time"][-1]


def test_closing_stride_stands_then_reverse_keeps_world_anchor(initial):
    robot, pose = initial
    data = plan_continuous_feet(robot, 14., [(0., .17, 1., .4, 0.), (3.5, 0., 0., .4, 0.),
                                           (7., -.14, 1., .4, 0.), (11., 0., 0., .4, 0.)], *pose)
    assert data["valid_frames"].all()
    assert (data["step_kind"] == "close").sum() == 2
    mid = (data["time"] >= 5.) & (data["time"] < 7.)
    np.testing.assert_equal(data["contacts"][mid], True)
    np.testing.assert_allclose(np.diff(data["position"][mid], axis=0), 0., atol=0.)
    after_forward, after_reverse = data["step_center_pose"][data["step_kind"] == "close"]
    assert after_forward[0] > data["center_pose"][0, 0]
    np.testing.assert_allclose(after_reverse[0]-after_forward[0], -4*.14, atol=1e-10)
    for i in data["touchdown_frame"][data["step_kind"] == "close"]:
        assert abs(data["position"][i, 0, 0]-data["position"][i, 1, 0]) < 1e-10
    assert data["contacts"][-1].all()
    assert data["gait_state"][-1] == "STANDING"


def test_long_pure_spin_has_fixed_center_and_correct_foot_radii(initial):
    robot, pose = initial
    data = plan_continuous_feet(robot, 36., [(0., 0., 1., .4, -.21)], *pose)
    assert data["valid_frames"].all()
    center = data["center_pose"][0, :2]
    np.testing.assert_allclose(data["center_pose"][:, :2]-center, 0., atol=1e-13)
    points = np.array([step.target_position[:2] for step in data["footsteps"]])
    np.testing.assert_allclose(np.linalg.norm(points-center, axis=1), .12, atol=1e-13)
    np.testing.assert_allclose(data["heading_yaw_rad"][-1]-data["heading_yaw_rad"][0], -36*.21, atol=1e-12)
    assert len(data["events"]) == 36


def test_reverse_root_style_mirrors_longitudinal_offset_through_close(initial):
    robot, pose = initial
    foot = plan_continuous_feet(robot, 7., [(0., .17, 1., .4, 0.), (2., -.14, 1., .4, 0.),
                                          (4., 0., 0., .4, 0.)], *pose)
    time = foot["time"]
    xy = np.tile([-.10, .02], (len(time), 1))
    local = _local_root_xy(foot, {"root_local_xy": xy}, {"root_local_xy": np.array([.01, 0.])})
    np.testing.assert_allclose(local[time < 1.8], xy[time < 1.8])
    np.testing.assert_allclose(local[time > 2.2, 0], .12)
    np.testing.assert_array_equal(local[:, 1], xy[:, 1])
    assert np.max(abs(np.diff(local[:, 0]))) < .025
