"""验证独立足位姿、接触边界与原机器人鞋底高度。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.footstep import plan_footsteps, quaternion_yaw, rotate_xy, yaw_quaternion
from roban_motion.gait import GaitConfig, GaitParameters, build_schedule
from roban_motion.m37_foot import plan_feet, swing_kinematics
from roban_motion.reference import quaternion_error
from roban_motion.robot import RobanModel
from roban_motion.root import NominalReference


def test_swing_derivatives_and_cross_pi_orientation():
    duration = .82
    p0, p1 = np.array([-.11, .04, .003]), np.array([.17, .15, .007])
    q0, q1 = yaw_quaternion(np.deg2rad([179., -173.]))
    height = .037
    endpoints = swing_kinematics(np.array([0., .5, 1.]), duration, p0, p1, q0, q1, height)
    pos, rot, velocity, acceleration, angular, angular_acceleration = endpoints
    np.testing.assert_allclose(pos[[0,-1]], [p0,p1], rtol=0, atol=1e-13)
    np.testing.assert_allclose(quaternion_error(rot[[0,-1]], (q0,q1)), 0., atol=1e-13)
    np.testing.assert_allclose(pos[1, 2], .5*(p0[2]+p1[2])+height)
    for derivative in (velocity, acceleration, angular, angular_acceleration):
        np.testing.assert_array_equal(derivative[[0,-1]], 0.)
    np.testing.assert_allclose(np.rad2deg(quaternion_yaw(rot[1])), -177.)
    assert angular[1, 2] > 0

    # 用位置和速度的差分独立核对内部解析导数，并以相对旋转比较世界角速度。
    h = 1e-5
    p, q, v, a, w, ddw = swing_kinematics(np.array([.37-h, .37, .37+h]), duration,
                                         p0, p1, q0, q1, height)
    np.testing.assert_allclose((p[2]-p[0])/(2*h*duration), v[1], atol=2e-9)
    np.testing.assert_allclose((v[2]-v[0])/(2*h*duration), a[1], atol=3e-9)
    rotations = Rotation.from_quat(q, scalar_first=True)
    np.testing.assert_allclose((rotations[2]*rotations[0].inv()).as_rotvec()/(2*h*duration), w[1], atol=1e-9)
    np.testing.assert_allclose((w[2]-w[0])/(2*h*duration), ddw[1], atol=1e-9)


@pytest.fixture(scope="module")
def robot_and_pose():
    robot = RobanModel()
    return robot, NominalReference.from_model(robot)


@pytest.mark.parametrize("length,rate", ((.12,0.), (.12,.2), (.0,-.2)))
def test_target_schedule_stance_clearance_and_yaw(robot_and_pose, length, rate):
    robot, raw = robot_and_pose
    gait = GaitConfig(duration=5.2, start_delay=.6, end_delay=.6, swing_height=.034)
    cmd = GaitParameters(length, 1., .4, rate)
    out = plan_feet(robot, cmd, gait, raw.root_position, raw.root_quaternion, raw.foot_position,
                    raw.foot_quaternion, step_width_m=.24)
    assert out["valid_frames"].all()
    assert len(out["events"])==4
    assert all(step.foot_id == side for step, side in zip(out["events"], ("left","right","left","right")))
    np.testing.assert_array_equal(out["position"][0], raw.foot_position)
    np.testing.assert_allclose(out["quaternion"][0], raw.foot_quaternion)
    np.testing.assert_array_equal(out["time"][out["lift_frame"]], [.8,1.8,2.8,3.8])
    np.testing.assert_array_equal(out["time"][out["touchdown_frame"]], [1.6,2.6,3.6,4.6])
    np.testing.assert_array_equal(out["support_drift_m"],0.)
    assert out["support_orientation_drift_rad"].max() < 1e-15
    assert out["swing_peak_clearance_m"].min()>.034
    assert out["sole_clearance_m"].min()>-1e-10
    np.testing.assert_allclose(out["heading_yaw_rad"][-1]-out["heading_yaw_rad"][0], 4*rate, atol=1e-13)
    for key in ("velocity", "acceleration", "angular_velocity", "angular_acceleration"):
        np.testing.assert_array_equal(out[key][out["contacts"]], 0.)
    touchdowns = out["position"][out["touchdown_frame"], [0,1,0,1]]
    if rate and length:
        assert abs(touchdowns[-1, 1]-touchdowns[1, 1]) > .03
    elif rate:
        # 零步长时同脚绕同一转心，落脚圆半径保持规划半站宽。
        center = raw.root_position[:2]
        np.testing.assert_allclose(np.linalg.norm(touchdowns[:,:2]-center,axis=1), .12, atol=1e-8)


def test_non_grid_footstep_events_are_explicitly_rejected(robot_and_pose):
    robot, raw = robot_and_pose
    gait = GaitConfig(duration=5.2, start_delay=.6, end_delay=.6)
    with pytest.raises(ValueError, match="50 Hz"):
        plan_feet(robot, GaitParameters(.1, 1.03, .4, 0.), gait, raw.root_position, raw.root_quaternion,
                  raw.foot_position, raw.foot_quaternion, step_width_m=.24)


@pytest.mark.parametrize("length,yaw_rate", ((.14, 0.), (.165, .16), (.004, .16), (0., -.2)))
def test_stance_centered_ignores_initial_fore_aft_stagger_after_first_landing(length, yaw_rate):
    root = np.array([2., -3., .73])
    heading = .65
    rotation = yaw_quaternion(heading)
    feet = np.column_stack((root[:2] + rotate_xy([[-.25, .12], [-.05, -.12]], heading),
                            [.003, .003]))
    gait = GaitConfig(duration=5.2, start_delay=.6, end_delay=.6, first_swing="left")
    schedule = build_schedule(GaitParameters(length, 1., .4, yaw_rate), gait)
    steps = plan_footsteps(schedule, gait, root, rotation, feet, np.tile(rotation, (2, 1)),
                          step_width_m=.24, stance_centered=True)
    center = feet[:, :2].mean(axis=0)
    positions = np.array([step.target_position for step in steps])
    local = rotate_xy(positions[:, :2] - center, -heading)
    assert [step.foot_id for step in steps] == ["left", "right", "left", "right"]
    np.testing.assert_allclose(quaternion_yaw([step.target_quaternion for step in steps]),
                               heading + yaw_rate * np.arange(1, 5), atol=1e-12)
    if yaw_rate == 0.:
        initial_support = rotate_xy(feet[1, :2] - center, -heading)[0]
        np.testing.assert_allclose(np.diff(np.r_[initial_support, local[:, 0]]),
                                   [length-.10, length, length, length], atol=1e-12)
    else:
        signed_radius = length/yaw_rate
        lane_radius = signed_radius - np.array([.12, -.12, .12, -.12])
        np.testing.assert_allclose(np.linalg.norm(local - [0., signed_radius], axis=1),
                                   abs(lane_radius), atol=1e-12)
