"""用独立数值例子验证评估规则，不需要 GPU 或推进仿真。"""

from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_newton_validation.contract import foot_min_z
from roban_newton_validation.metrics import (
    evaluate_trajectory,
    first_sustained_fall,
    quaternion_angle,
    signed_polygon_margin,
    stance_displacement,
    support_margin,
)


def trajectory(count=4):
    """提供静止、双脚接触的最小完整测量，供各测试单独改变一项。"""
    identity = np.array([1.0, 0, 0, 0])
    root = np.tile([0, 0, 0.7], (count, 1))
    feet = np.tile([[0, 0.1, 0], [0, -0.1, 0]], (count, 1, 1))
    return {
        "time": np.arange(count) * 0.05,
        "joint_position": np.zeros((count, 21)),
        "joint_velocity": np.zeros((count, 21)),
        "reference_joint_position": np.zeros((count, 21)),
        "reference_joint_velocity": np.zeros((count, 21)),
        "root_position": root,
        "reference_root_position": root.copy(),
        "root_quaternion": np.tile(identity, (count, 1)),
        "reference_root_quaternion": np.tile(identity, (count, 1)),
        "root_velocity": np.zeros((count, 6)),
        "reference_root_velocity": np.zeros((count, 6)),
        "foot_position": feet,
        "reference_foot_position": feet.copy(),
        "foot_quaternion": np.tile(identity, (count, 2, 1)),
        "reference_foot_quaternion": np.tile(identity, (count, 2, 1)),
        "foot_velocity": np.zeros((count, 2, 3)),
        "planned_contact": np.ones((count, 2)),
        "contact_force": np.tile([0.0, 0, 2], (count, 2, 1)),
        "com_position": root.copy(),
        "reference_com_position": root.copy(),
        "com_velocity": np.zeros((count, 3)),
        "torque": np.zeros((count, 21)),
        "torque_command": np.zeros((count, 21)),
        "torque_limit": np.ones(21),
        "unexpected_contact_force": np.zeros(count),
        "foot_min_z": np.zeros((count, 2)),
    }


def test_margin_measures_segment_distance_and_rotated_support():
    rectangle = np.array([[0, 0], [2, 0], [2, 1], [0, 1]])
    assert signed_polygon_margin(rectangle, [1, 0.5]) == pytest.approx(0.5)
    assert signed_polygon_margin(rectangle, [2, 0.5]) == pytest.approx(0)
    assert signed_polygon_margin(rectangle, [3, 0.5]) == pytest.approx(-1)
    # 包外角点的距离需要投影到有限线段，不能只取支撑直线距离。
    assert signed_polygon_margin(rectangle, [3, 2]) == pytest.approx(-np.sqrt(2))
    assert np.isnan(signed_polygon_margin([[0, 0], [1, 0], [2, 0]], [0, 0]))

    feet = np.zeros((2, 2, 3))
    quaternion = np.tile([np.sqrt(0.5), 0, 0, np.sqrt(0.5)], (2, 2, 1))
    contact = np.array([[1, 0], [0, 0]])
    # 脚绕世界 Z 转 90 度后，原局部 x=0.05 对应世界 y=0.05。
    result = support_margin(
        feet, quaternion, contact, np.array([[0, 0.05, 2], [0, 0, 2]])
    )
    assert result[0] == pytest.approx(0.04)
    assert np.isnan(result[1])


def test_quaternion_angle_accepts_sign_and_scale_equivalence():
    identity = np.array([1.0, 0, 0, 0])
    quarter_turn = np.array([np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
    actual = np.array(
        [-identity, 2 * identity, quarter_turn, [0, 0, 0, 0], [np.nan, 0, 0, 1]]
    )
    angle = quaternion_angle(actual, identity)
    assert np.allclose(angle[:3], [0, 0, np.pi / 4], atol=1e-14)
    assert np.isnan(angle[3:]).all()


def test_sustained_fall_retains_entire_evaluation_trajectory():
    data = trajectory(8)
    data["root_position"][:, 2] = [0.7, 0.4, 0.4, 0.7, 0.4, 0.4, 0.4, 0.4]
    data["joint_position"][6:] = 2
    before = {name: value.copy() for name, value in data.items()}
    assert first_sustained_fall(
        data["time"], data["root_position"][:, 2], np.zeros(8)
    ) == pytest.approx(0.2)
    summary, diagnostics = evaluate_trajectory(data, "B2")
    assert summary["fall_time_s"] == pytest.approx(0.2)
    assert summary["fall_observed"]
    assert summary["frames"] == 8
    assert summary["duration_s"] == pytest.approx(0.35)
    # 跌倒后的关节误差仍计入全程统计，并保留逐帧诊断。
    assert summary["joint_position_rmse_rad"] == pytest.approx(1)
    assert diagnostics["joint_position_error"].shape == (8, 21)
    assert np.all(diagnostics["joint_position_error"][-1] == 2)
    for name, value in before.items():
        assert np.array_equal(data[name], value)
    playback, _ = evaluate_trajectory(data, "A")
    assert not playback["fall_observed"]
    assert np.isnan(playback["fall_time_s"])


def test_force_contact_is_separate_from_plan_and_preserves_missing_values():
    data = trajectory()
    data["planned_contact"] = np.array([[1, 1], [1, 0], [0, 1], [1, 1]])
    data["contact_force"][:, :, 2] = [[2, 0], [1, 2], [np.nan, 2], [2, 2]]
    planned = data["planned_contact"].copy()
    summary, diagnostics = evaluate_trajectory(data, "B1")
    expected = [[1, 0], [0, 1], [np.nan, 1], [1, 1]]
    assert np.allclose(diagnostics["actual_contact"], expected, equal_nan=True)
    assert np.allclose(
        diagnostics["contact_mismatch"],
        [[0, 1], [1, 1], [np.nan, 0], [0, 0]],
        equal_nan=True,
    )
    assert summary["contact_mismatch_ratio"] == pytest.approx(3 / 7)
    assert summary["actual_contact_ratio"] == pytest.approx(5 / 7)
    assert np.array_equal(data["planned_contact"], planned)


def test_phase_slip_and_stance_anchors_reset_after_swing_or_missing_contact():
    data = trajectory()
    data["planned_contact"] = np.array([[1, 1], [1, 0], [0, 1], [1, 1]])
    data["foot_velocity"][:, :, 0] = np.arange(1, 9).reshape(4, 2)
    summary, diagnostics = evaluate_trajectory(data, "B2")
    assert np.allclose(
        diagnostics["planned_stance_slip_speed"],
        [[1, 2], [3, np.nan], [np.nan, 6], [7, 8]],
        equal_nan=True,
    )
    assert summary["phase_stance_foot_samples"] == 6
    assert summary["phase_swing_foot_samples"] == 2
    assert summary["phase_double_support_foot_samples"] == 4
    assert summary["phase_stance_stance_slip_speed_rmse_m_s"] == pytest.approx(
        np.sqrt(163 / 6)
    )
    assert summary["phase_swing_foot_tangential_speed_rmse_m_s"] == pytest.approx(
        np.sqrt(41 / 2)
    )
    assert summary["phase_double_support_stance_slip_speed_rmse_m_s"] == pytest.approx(
        np.sqrt(118 / 4)
    )
    assert np.isnan(summary["phase_swing_stance_slip_speed_rmse_m_s"])
    feet = np.zeros((6, 2, 3))
    feet[:, :, 0] = np.arange(6)[:, None]
    contact = np.array(
        [[1, 1], [1, 1], [0, np.nan], [1, 1], [1, 1], [1, 1]]
    )
    assert np.allclose(
        stance_displacement(feet, contact),
        [[0, 0], [1, 1], [np.nan, np.nan], [0, 0], [1, 1], [2, 2]],
        equal_nan=True,
    )


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_original_foot_primitive_minimum_z_under_arbitrary_tilt(kind):
    # 尺寸与局部位置采用原 Roban 脚碰撞体；独立枚举边界点作为几何依据。
    geometry = {
        "kind": kind,
        "position": np.array([0.038, 0, -0.035])
        if kind == "box"
        else np.array([0.11, 0, -0.035]),
        "rotation": np.eye(3),
        "size": np.array([0.06, 0.035, 0.005])
        if kind == "box"
        else np.array([0.04, 0.005, 0]),
    }
    if kind == "box":
        boundary = np.array(list(product((-1, 1), repeat=3))) * geometry["size"]
    else:
        angle = np.arange(8192) * (2 * np.pi / 8192)
        ring = np.column_stack(
            [0.04 * np.cos(angle), 0.04 * np.sin(angle), np.zeros(len(angle))]
        )
        boundary = np.concatenate([ring + [0, 0, -0.005], ring + [0, 0, 0.005]])
    boundary = boundary @ geometry["rotation"].T + geometry["position"]
    rotations = Rotation.from_euler(
        "xyz", [[0, 0, 0], [90, 0, 0], [18, -42, 71], [-113, 37, -29]], degrees=True
    )
    poses = np.zeros((4, 2, 7))
    poses[:, :, :3] = [0.2, -0.1, 0.04]
    poses[:, :, 3:] = rotations.as_quat()[:, None, :]
    actual = foot_min_z(poses, ([geometry], [geometry]))
    expected = np.array(
        [np.min(rotation.apply(boundary)[:, 2] + 0.04) for rotation in rotations]
    )
    assert np.allclose(actual, expected[:, None], atol=4e-9, rtol=0)
    assert np.allclose(actual[0], 0, atol=1e-15)
    # 同时覆盖单帧输入和批量输入的公开接口。
    assert np.allclose(foot_min_z(poses[2], ([geometry], [geometry])), actual[2])
