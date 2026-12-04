"""验证足锚变换的等变性、预瞄端点和原 Roban 腿链高度投影。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.footstep import quaternion_multiply, quaternion_yaw, rotate_xy, yaw_quaternion
from roban_motion.m36_root import (
    anchor_trajectory, reconstruct_root_guide, se2_compose, se2_exp, se2_inverse, se2_log,
)
from roban_motion.reference import quaternion_error
from roban_motion.robot import RobanModel
from roban_motion.root import NominalReference


@pytest.fixture(scope="module")
def nominal():
    return NominalReference.from_model(RobanModel())


def _paired_walk(nominal, direction=1., yaw_rate=.2):
    """构造有三次交替事件及胸根自然起伏的可控数学样本。"""
    time = np.arange(0., 2.42, .02)
    lift = np.array([.2, .94, 1.68])
    touch = np.array([.68, 1.42, 2.16])
    feet = np.repeat(nominal.foot_position[None], len(time), axis=0)
    root = np.repeat(nominal.root_position[None], len(time), axis=0)
    root[:, 0] = direction*.035*time
    root[:, 2] -= .022*np.sin(2*np.pi*time)**2
    yaw = 3.02 + yaw_rate*time
    attitude = Rotation.from_euler(
        "ZYX", np.c_[yaw, .045*np.sin(time), .03*np.sin(2*time)],
    ).as_quat(scalar_first=True)
    f_yaw = np.repeat(np.full_like(time[:, None], 3.02), 2, axis=1)
    contacts = np.ones((len(time), 2), bool)
    for side, lo, td in zip([0, 1, 0], lift, touch):
        phase = np.clip((time-lo)/(td-lo), 0, 1)
        feet[:, side, 0] += direction*.03*phase
        feet[:, side, 2] += .012*np.sin(np.pi*phase)
        f_yaw[:, side] += yaw_rate*phase
        contacts[(time > lo+1e-8) & (time < td-1e-8), side] = False
    return dict(time=time, source_root_position=root, source_root_quaternion=attitude,
                source_feet=feet, source_feet_q=yaw_quaternion(f_yaw),
                contacts=contacts, lift_off=lift, touchdown=touch, swing=["left", "right", "left"],
                nominal=nominal, support_height=feet[:, :, 2])


def _guide(inputs, feet=None, feet_q=None, **choices):
    return reconstruct_root_guide(**inputs,
                                  target_feet=inputs["source_feet"] if feet is None else feet,
                                  target_feet_q=inputs["source_feet_q"] if feet_q is None else feet_q,
                                  **choices)


def test_se2_inverse_and_log_exp_include_translation_coupling():
    poses = np.array([[.37, -.9, 1.2], [-.2, .47, -2.7], [.41, -.2, 2e-10]])
    np.testing.assert_allclose(se2_exp(se2_log(poses)), poses, atol=8e-16, rtol=0)
    np.testing.assert_allclose(se2_compose(se2_inverse(poses), poses), 0., atol=8e-16, rtol=0)
    np.testing.assert_allclose(se2_exp([1, 0, np.pi/2]), [2/np.pi, 2/np.pi, np.pi/2])


@pytest.mark.parametrize("direction,yaw_rate", [(1, .3), (-1, 0.), (0, .3), (0, -.3)])
def test_identity_and_global_rigid_equivariance(nominal, direction, yaw_rate):
    raw = _paired_walk(nominal, direction, yaw_rate)
    for strategy in ("none", "double", "preview"):
        identity = _guide(raw, strategy=strategy)
        np.testing.assert_allclose(identity["root_position"][:, :2], raw["source_root_position"][:, :2], atol=1e-14)
        np.testing.assert_allclose(identity["root_z_raw"], raw["source_root_position"][:, 2], atol=1e-14)
        np.testing.assert_allclose(quaternion_error(identity["root_quaternion"], raw["source_root_quaternion"]), 0., atol=1e-14)
        np.testing.assert_allclose(identity["anchor_transforms"], 0., atol=1e-14)
        yaw = 1.35
        translation = np.array([.45, -.68])
        target = raw["source_feet"].copy()
        target[:, :, :2] = translation+rotate_xy(target[:, :, :2], yaw)
        target_q = quaternion_multiply(yaw_quaternion(yaw), raw["source_feet_q"])
        adapted = _guide(raw, target, target_q, strategy=strategy)
        assert adapted["initial_alignment_ok"]
        np.testing.assert_allclose(adapted["root_position"][:, :2],
                                   translation+rotate_xy(identity["root_position"][:, :2], yaw), atol=3e-14)
        np.testing.assert_allclose(adapted["root_position"][:, 2], identity["root_position"][:, 2], atol=3e-14)
        expected_q = quaternion_multiply(yaw_quaternion(yaw), identity["root_quaternion"])
        np.testing.assert_allclose(quaternion_error(adapted["root_quaternion"], expected_q), 0., atol=2e-14)
        assert np.max(np.abs(np.diff(adapted["root_yaw"]))) < .01


def test_se2_transform_transition_is_c2_at_both_ends():
    transforms = np.array([[.01, .1, 3.08], [.24, -.15, 3.28-2*np.pi]])
    endpoints = np.array([1., 1.65])
    # 用二次差分逼近同一窗口两侧；缩短步长后误差分别呈二阶和一阶下降。
    for endpoint in endpoints:
        rates, accelerations = [], []
        for step in (1e-4, 1e-5):
            t = endpoint+step*np.arange(-2, 3)
            pose = anchor_trajectory(t, transforms, endpoints[None])
            side_before, side_after = pose[:3], pose[2:]
            rates.append(np.linalg.norm((side_after[1]-side_after[0]-side_before[2]+side_before[1])/step))
            accelerations.append(np.linalg.norm((np.diff(side_after, n=2, axis=0)
                                                 - np.diff(side_before, n=2, axis=0))/step**2))
        assert rates[1] < 3e-8 and rates[1] < .02*rates[0]
        assert accelerations[1] < .003 and accelerations[1] < .2*accelerations[0]


def test_big_step_preview_reduces_guide_peaks_and_uses_landed_fixed_anchor(nominal):
    raw = _paired_walk(nominal)
    feet = raw["source_feet"].copy()
    foot_yaw = quaternion_yaw(raw["source_feet_q"])
    for lo, td, side in zip(raw["lift_off"], raw["touchdown"], [0, 1, 0]):
        phase = np.clip((raw["time"]-lo)/(td-lo), 0., 1.)
        feet[:, side, 0] += .075*phase
        foot_yaw[:, side] += .14*phase
    guides = [_guide(raw, feet, yaw_quaternion(foot_yaw), strategy=strategy)
              for strategy in ("none", "double", "preview")]
    peaks = [np.max(np.linalg.norm(g["root_velocity"][:, :2], axis=1)) for g in guides]
    peaks_a = [np.max(np.linalg.norm(g["root_acceleration"][:, :2], axis=1)) for g in guides]
    assert peaks[0] > peaks[1] > peaks[2]
    assert peaks_a[0] > peaks_a[1] > peaks_a[2]
    for g in guides:
        np.testing.assert_allclose(se2_compose(g["anchor_transforms"][1:], g["source_anchor_pose"]),
                                   g["target_anchor_pose"], atol=1e-14)
    assert guides[2]["transfer_windows"][0, 0] < raw["touchdown"][0]
    assert np.max(np.linalg.norm(np.diff(guides[2]["root_quaternion"], axis=0), axis=1)) < .05


def test_height_masks_swing_and_projects_reach_at_fixed_initial_pose(nominal):
    time = np.arange(61)*.02
    root = np.repeat(nominal.root_position[None], len(time), axis=0)
    feet = np.repeat(nominal.foot_position[None], len(time), axis=0)
    target = feet.copy()
    foot_q = np.repeat(nominal.foot_quaternion[None], len(time), axis=0)
    contacts = np.ones((len(time), 2), bool)
    contacts[11:40, 0] = False
    feet[11:40, 0, 2] += .12
    target[11:40, 0, 2] += .12
    target[26, 0, 0] += .40
    known = dict(time=time, source_root_position=root, source_root_quaternion=yaw_quaternion(np.zeros(len(time))),
                 source_feet=feet, source_feet_q=foot_q, contacts=contacts, lift_off=[.2],
                 touchdown=[.8], swing=[0], nominal=nominal)
    guide = _guide(known, target, foot_q, z_speed_limit=.45, z_acceleration_limit=4.)
    np.testing.assert_allclose(guide["root_z_raw"], root[:, 2], atol=1e-13)
    np.testing.assert_allclose(guide["root_position"][0], root[0], atol=1e-13)
    assert guide["root_z_projection_status"] == "optimal"
    assert guide["root_position"][26, 2] < guide["root_z_raw"][26]-.01
    assert np.min(guide["root_z_speed_margin"]) >= -1e-8
    assert np.min(guide["root_z_acceleration_margin"]) >= -1e-5
    assert guide["root_guide_feasible"].all()
    target[0, 0, 1] += .03
    mismatch = _guide(known, target, foot_q)
    assert not mismatch["initial_alignment_ok"]
    assert not mismatch["root_guide_feasible"].any()
    np.testing.assert_allclose(mismatch["initial_foot_position_error"], .015, atol=1e-12)
