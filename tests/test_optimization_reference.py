"""CPU 原模型验证优化参考契约、真实目标残差与失败传播。"""

import copy

import numpy as np
import pytest

from roban_motion.collision import CollisionDiagnostics
from roban_motion.optimization.diagnostics import (
    actuated_positions,
    build_reference,
    independent_diagnostics,
    inspect_configuration,
)
from roban_motion.reference import MotionReference
from roban_motion.robot import RobanModel
from roban_motion.root import NominalReference


@pytest.fixture(scope="module")
def model_setup():
    """原始 MJCF 只读 FK，测试不导入 CUDA 或优化器。"""
    model = RobanModel()
    collision = CollisionDiagnostics(model)
    return model, collision, NominalReference.from_model(model, collision)


@pytest.fixture
def inputs(model_setup):
    model, _, raw = model_setup
    n = 5
    time = np.arange(n)*.02
    q = np.tile(model.nominal, (n, 1))
    root = np.tile(raw.root_position, (n, 1))
    root_quaternion = np.tile(raw.root_quaternion, (n, 1))
    feet = np.tile(raw.foot_position, (n, 1, 1))
    feet_quaternion = np.tile(raw.foot_quaternion, (n, 1, 1))
    com0 = model.reference(q[0], root[0], root_quaternion[0]).subtree_com[model.mj.body(model.base).id]
    com = np.tile(com0, (n, 1))
    contacts = np.ones((n, 2), dtype=bool)
    contacts[2:4, 1] = False
    weights = contacts.astype(float)
    diag = dict(
        ik_success=np.ones(n, dtype=bool),
        root_prior_position=root.copy(),
        root_prior_quaternion=root_quaternion.copy(),
    )
    for foot, side in enumerate(("left", "right")):
        diag[side+"_target_position"] = feet[:, foot].copy()
        diag[side+"_target_quaternion"] = feet_quaternion[:, foot].copy()
    source = MotionReference(
        time, root, root_quaternion, q, np.zeros_like(q),
        feet[:, 0], feet_quaternion[:, 0], feet[:, 1], feet_quaternion[:, 1],
        com, contacts[:, 0], contacts[:, 1], weights[:, 0], weights[:, 1],
        np.zeros(n),
        metadata=dict(
            schema_version="roban_motion_v2", frame="world_Z_up_m", quaternion_order="wxyz",
            sample_rate_hz=50., joint_names=model.joint_names.copy(), scenario="test",
            validation_passed=True, metric_old_success=1.,
        ),
        diagnostics=diag,
    )
    m31 = dict(
        time=time.copy(), baseline_source_time=time.copy(), baseline_source_index=np.arange(n),
        feasible=np.ones(n, dtype=bool), position=com.copy(), root_position=root.copy(),
        foot_position=feet.copy(), foot_quaternion=feet_quaternion.copy(), contacts=contacts.copy(),
        support_weight=weights.copy(), support_mode=np.zeros(n, dtype=int),
        lift_off_time=np.array([.04]), touchdown_time=np.array([.08]),
        swing_foot=np.array(["right"]), meta__pre_shift_duration_s=.04,
    )
    names = ["root_x", "root_y", "root_z", "root_yaw", "root_pitch", "root_roll"]+model.joint_names[::-1]
    q27 = np.zeros((n, 27))
    q27[:, :3] = root
    q27[:, 6:] = q[:, ::-1]
    achieved = dict(
        root_position=root.copy(), root_quaternion=root_quaternion.copy(),
        com_position=com.copy(), foot_position=feet.copy(), foot_quaternion=feet_quaternion.copy(),
    )
    solver = dict(
        optimization_success=np.ones(n, dtype=bool), converged=np.ones(n, dtype=bool),
        status=np.full(n, "converged"), foot_feasible=np.ones(n, dtype=bool), iterations=np.zeros(n, dtype=int),
    )
    return source, m31, q27, achieved, solver, names, model


def test_named_mapping_excludes_all_six_virtual_coordinates(inputs):
    source, _, q27, _, _, names, model = inputs
    q27[:, :6] = np.arange(6)+100
    q27[:, names.index(model.joint_names[2])] = .123
    actual = actuated_positions(q27, names, model)
    expected = source.joint_position.copy()
    expected[:, 2] = .123
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="唯一"):
        actuated_positions(q27, names[:-1]+[names[0]], model)


def test_reference_preserves_actual_values_and_alignment(inputs):
    source, m31, q27, achieved, solver, names, model = inputs
    source_metadata = copy.deepcopy(source.metadata)
    reference = build_reference(*inputs)
    np.testing.assert_array_equal(reference.time, m31["time"])
    np.testing.assert_array_equal(reference.com_position, achieved["com_position"])
    np.testing.assert_array_equal(reference.diagnostics["com_target"], m31["position"])
    np.testing.assert_array_equal(reference.joint_position, source.joint_position)
    np.testing.assert_array_equal(reference.left_contact, m31["contacts"][:, 0])
    np.testing.assert_array_equal(reference.right_contact, m31["contacts"][:, 1])
    assert reference.metadata["schema_version"] == "roban_motion_v2"
    assert reference.metadata["metadata_version"] == "m3_2"
    assert reference.metadata["metric_pre_shift_frames"] == 3
    assert "metric_old_success" not in reference.metadata
    assert source.metadata == source_metadata
    assert reference.metadata["dynamic_feasibility_established"] is False


def test_failed_solver_is_not_valid_reference_even_with_exact_tracking(inputs, tmp_path):
    inputs[4]["optimization_success"][2] = False
    inputs[4]["converged"][2] = False
    reference = build_reference(*inputs)
    assert not reference.diagnostics["ik_success"][2]
    assert reference.diagnostics["tracking_success"].all()
    path = tmp_path/"failed.npz"
    with pytest.raises(ValueError, match="IK"):
        reference.save(path)
    reference.save(path, allow_failures=True)
    with pytest.raises(ValueError, match="IK"):
        MotionReference.load(path)
    restored = MotionReference.load(path, allow_failures=True)
    assert not restored.diagnostics["optimization_success"][2]
    np.testing.assert_array_equal(restored.diagnostics["solver_joint_position"], inputs[2])
    with np.load(path, allow_pickle=False) as data:
        assert all(data[name].dtype.kind != "O" for name in data.files)


def test_convergence_does_not_hide_com_tracking_failure(inputs):
    inputs[1]["position"][:, 1] += .03
    reference = build_reference(*inputs)
    assert reference.diagnostics["converged"].all()
    assert reference.diagnostics["optimization_success"].all()
    assert not reference.diagnostics["tracking_success"].any()
    assert not reference.diagnostics["ik_success"].any()
    np.testing.assert_allclose(reference.diagnostics["com_error_xyz"][:, 1], -.03, atol=1e-12)
    assert reference.metadata["metric_com_error_rmse_m"] == pytest.approx(.03)
    assert not np.array_equal(reference.com_position, reference.diagnostics["com_target"])


def test_independent_fk_enforces_both_support_and_swing_foot_targets(inputs):
    inputs[1]["foot_position"][2:4, 1, 0] += .002
    reference = build_reference(*inputs)
    np.testing.assert_allclose(reference.diagnostics["foot_position_error"][2:4, 1], .002)
    assert not reference.diagnostics["foot_constraint_success"][2:4].any()
    assert reference.metadata["metric_swing_foot_position_max_m"] == pytest.approx(.002)
    assert np.isnan(reference.diagnostics["support_foot_position_error"][2:4, 1]).all()
    assert np.isnan(reference.diagnostics["swing_foot_position_error"][:2]).all()


def test_achieved_arrays_are_cross_checked_against_original_mjcf(inputs):
    inputs[3]["foot_position"][:, 0, 0] += .003
    inputs[3]["com_position"][:, 0] += .004
    reference = build_reference(*inputs)
    assert reference.diagnostics["foot_constraint_success"].all()
    assert not reference.diagnostics["independent_fk_success"].any()
    np.testing.assert_allclose(reference.diagnostics["independent_foot_error"][:, 0], .003)
    np.testing.assert_allclose(reference.diagnostics["independent_com_error"], .004)
    assert not reference.diagnostics["full_validation_success"].any()


def test_achieved_root_is_verified_from_named_virtual_coordinates(inputs):
    inputs[3]["root_position"][:, 0] += .005
    reference = build_reference(*inputs)
    np.testing.assert_allclose(reference.diagnostics["independent_root_error"], .005)
    assert not reference.diagnostics["independent_fk_success"].any()


def test_actual_time_velocity_and_acceleration_are_diagnostic_not_hardware_limits(inputs):
    reference = build_reference(*inputs)
    model = inputs[-1]
    # .004 rad / .02 s 给出 .2 rad/s，随后减速对应 -10 rad/s²。
    index = model.joint_names.index("head_yaw_joint") if "head_yaw_joint" in model.joint_names else 0
    reference.joint_position[:, index] = model.nominal[index]+np.array([0, .004, .004, .004, .004])
    independent_diagnostics(reference, model)
    assert reference.diagnostics["joint_acceleration"][1, index] == pytest.approx(-10)
    assert reference.metadata["metric_joint_velocity_max_rad_s"] == pytest.approx(.2)
    assert "joint_acceleration_success" not in reference.diagnostics


def test_joint_limit_and_known_velocity_limits_are_checked(inputs):
    reference = build_reference(*inputs)
    model = inputs[-1]
    reference.joint_position[2, 0] = model.limits[0, 1]+.001
    independent_diagnostics(reference, model)
    assert reference.diagnostics["joint_limit_margin"][2, 0] == pytest.approx(-.001)
    assert not reference.diagnostics["joint_limit_success"][2]
    assert not reference.diagnostics["joint_velocity_success"].all()
    assert not reference.diagnostics["ik_success"][2]


def test_root_tracking_is_measured_separately_from_com_tracking(inputs):
    inputs[1]["root_position"][:, 0] += .30
    reference = build_reference(*inputs)
    np.testing.assert_allclose(reference.diagnostics["root_error_norm"], .30)
    np.testing.assert_allclose(reference.diagnostics["com_error_norm"], 0, atol=1e-12)
    assert not reference.diagnostics["tracking_success"].any()
    assert reference.metadata["metric_root_xy_max_m"] == pytest.approx(.30)


def test_post_hoc_collision_failure_cannot_be_reported_as_full_validation(inputs):
    reference = build_reference(*inputs)
    model = inputs[-1]
    real_collision = CollisionDiagnostics(model)

    class CollisionWithPenetration:
        """只注入原几何诊断结果，验证碰撞失败在成功掩码中传播。"""

        def __getattr__(self, name):
            return getattr(real_collision, name)

        def inspect_data(self, *args):
            result = real_collision.inspect_data(*args)
            result["collision_depth"] = np.array([.002, 0, 0])
            return result

    independent_diagnostics(reference, model, CollisionWithPenetration())
    assert reference.diagnostics["optimization_success"].all()
    assert not reference.diagnostics["collision_success"].any()
    assert not reference.diagnostics["full_validation_success"].any()
    assert not reference.diagnostics["ik_success"].any()
    assert reference.metadata["collision_checked_post_hoc"] is True
    assert reference.metadata["collision_constrained_optimization"] is False


def test_infeasible_planner_and_missing_solver_mask_are_rejected(inputs):
    inputs[1]["feasible"][3] = False
    with pytest.raises(ValueError, match="planning-infeasible"):
        build_reference(*inputs)
    inputs[1]["feasible"][3] = True
    del inputs[4]["optimization_success"]
    with pytest.raises(ValueError, match="optimization_success"):
        build_reference(*inputs)


def test_single_configuration_diagnostics_reuse_original_geometry(inputs, model_setup):
    _, m31, q27, achieved, _, names, model = inputs
    _, collision, _ = model_setup
    result = inspect_configuration(
        q27[0], names, achieved["root_position"][0], achieved["root_quaternion"][0],
        m31["foot_position"][0], m31["foot_quaternion"][0], model,
        com_target=m31["position"][0]+[.01, 0, 0], root_target=m31["root_position"][0],
        root_quaternion_target=achieved["root_quaternion"][0], collision=collision,
    )
    np.testing.assert_allclose(result["com_error_xyz"], [-.01, 0, 0], atol=1e-12)
    np.testing.assert_allclose(result["foot_position_error"], 0, atol=1e-12)
    assert result["pair_distance"].shape == (len(collision.pairs),)
    assert result["collision_depth"].shape == (3,)


@pytest.mark.parametrize("explicit_validation", [False, True])
def test_kinematic_animation_labels_finite_failed_candidate(inputs, monkeypatch, tmp_path, explicit_validation):
    from roban_motion import visualization

    reference = build_reference(*inputs)
    captured = {}

    class AnimationWithoutEncoding:
        """执行真实帧更新并捕获标签，不生成 GIF 或中间图像。"""

        def __init__(self, figure, update, frames, **kwargs):
            captured["title"] = figure.axes[0].get_title()
            captured["labels"] = [update(i)[-1].get_text() for i in range(frames)]

        def save(self, *args, **kwargs):
            pass

    monkeypatch.setattr(visualization, "FuncAnimation", AnimationWithoutEncoding)
    mask = np.array([True, True, True, True, False]) if explicit_validation else None
    visualization.kinematic_animation(
        reference, inputs[-1], tmp_path/"candidate.gif",
        validation_mask=mask, title="M3.2 diagnostic replay",
    )
    assert captured["title"] == "M3.2 diagnostic replay"
    assert "FAILED FRAME - no configuration" not in captured["labels"][-1]
    if explicit_validation:
        assert "VALIDATED" in captured["labels"][0]
        assert "BEST CANDIDATE - validation failed" in captured["labels"][-1]
    else:
        assert "OK" in captured["labels"][-1]
