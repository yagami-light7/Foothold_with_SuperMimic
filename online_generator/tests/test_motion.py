"""验证步频二倍约定、足底坐标、TCRS 重建和参考文件契约。"""

from dataclasses import fields

import numpy as np
import pytest

from roban_motion.collision import CollisionDiagnostics
from roban_motion.evaluation import stance_displacement
from roban_motion.footstep import body_pose_at, quaternion_yaw
from roban_motion.gait import GaitConfig, GaitParameters, PhaseManager, build_schedule
from roban_motion.m2 import SCENARIOS, initial_state
from roban_motion.reference import (
    MotionReference,
    angular_velocity,
    derivative,
    joint_derivatives,
)
from roban_motion.robot import RobanModel
from roban_motion.root import (
    NominalReference,
    RootZFilter,
    reconstruct_root,
    weighted_root_height,
)
from roban_motion.trajectory import foot_trajectory, plan_motion, quaternion_slerp


@pytest.fixture(scope="module")
def setup_model():
    """只读原始资产，CPU 验证不导入 cuRobo。"""
    model = RobanModel()
    collision = CollisionDiagnostics(model)
    return model, collision, NominalReference.from_model(model, collision)


def test_exact_interface_and_factor_two():
    assert [f.name for f in fields(GaitParameters)] == [
        "step_length",
        "step_frequency",
        "swing_ratio",
        "wz",
    ]
    p = GaitParameters(0.02, 2.0, 0.35, 0.0)
    assert p.step_period == 0.5
    assert p.gait_period == 1.0
    assert p.swing_duration == 0.35
    schedule = build_schedule(
        p, GaitConfig(duration=4.0, start_delay=0.5, end_delay=0.5)
    )
    td = np.array([s.touchdown_time for s in schedule.steps])
    assert np.allclose(np.diff(td), 0.5)
    assert np.allclose(np.diff(td[::2]), 1.0)
    assert all(
        s.touchdown_time - s.lift_off_time == pytest.approx(0.35)
        for s in schedule.steps
    )
    assert np.allclose((schedule.right_phase - schedule.gait_phase) % 1, 0.5)
    assert np.all(schedule.contacts.any(1))
    assert np.any(schedule.contacts.all(1)[50:150])
    for side in ("left", "right"):
        assert np.all(
            getattr(schedule, side + "_support_weight")[
                ~getattr(schedule, side + "_contact")
            ]
            == 0
        )


def test_clock_variable_frequency_and_events():
    clock = PhaseManager(0.35)
    first = clock.advance(0.2, 2.0)
    second = clock.advance(0.2, 1.0)
    assert first["phase_unwrapped"] == pytest.approx(0.2)
    assert second["phase_unwrapped"] == pytest.approx(0.3)
    assert second["right_phase"] == pytest.approx((second["left_phase"] + 0.5) % 1)
    assert first["events"][0] == ("lift_off", "left", pytest.approx(0.15))


@pytest.mark.parametrize("ratio", [0.1, 0.35, 0.5])
def test_no_flight_and_complete_boundary_swings(ratio):
    schedule = build_schedule(
        GaitParameters(0.02, 1.0, ratio, 0.0),
        GaitConfig(duration=3.0, start_delay=0.5, end_delay=0.5),
    )
    assert len(schedule.steps) == 2
    assert schedule.contacts[0].all() and schedule.contacts[-1].all()
    assert np.all(schedule.contacts.any(1))
    if ratio == 0.5:
        interior = (schedule.time > 0.5) & (schedule.time < 2.5)
        # 端点同时接触仅是零时长的离散边界约定。
        boundaries = np.isclose(schedule.time % 1, 0.5)
        assert not np.any(schedule.contacts.all(1)[interior & ~boundaries])


def test_standing_and_invalid_parameters():
    schedule = build_schedule(GaitParameters(0, 0, 0.35, 0), GaitConfig())
    assert not schedule.steps and np.all(schedule.contacts)
    assert np.all(schedule.gait_phase == 0)
    assert np.all(schedule.left_support_weight == 1)
    for args in (
        (1, 0, 0.35, 0),
        (0, 0, 0.35, 0.1),
        (0, -1, 0.35, 0),
        (0, 1, 0.6, 0),
        (0, 1, 0, 0),
        (np.nan, 1, 0.35, 0),
    ):
        with pytest.raises(ValueError):
            GaitParameters(*args)
    with pytest.raises(ValueError, match="不足"):
        build_schedule(GaitParameters(0.02, 0.1, 0.35, 0), GaitConfig())


def test_sole_frame_nominal_and_roundtrip(setup_model):
    model, _, raw = setup_model
    assert raw.root_position[2] == pytest.approx(0.76965)
    assert np.allclose(raw.foot_position[:, 2], 0, atol=1e-12)
    assert np.allclose(raw.sole_offset[:, 2], -0.04)
    data = model.reference(model.nominal, raw.root_position, raw.root_quaternion)
    for f in range(2):
        link = data.xpos[model.mj.body(model.feet[f]).id]
        assert np.allclose(
            raw.link_positions(raw.foot_position[f], raw.foot_quaternion[f], f), link
        )


def test_all_flat_root_targets_before_ik(setup_model):
    model, _, raw = setup_model
    for parameters, config in SCENARIOS.values():
        p = plan_motion(
            parameters, config, *initial_state(model, raw), raw_reference=raw
        )
        assert (
            np.max(
                abs(p.root_diagnostics["root_unclamped_height"] - model.standing_height)
            )
            < 1e-12
        )
        assert np.max(abs(p.root_position[:, 2] - model.standing_height)) < 1e-12
        assert np.max(abs(derivative(p.root_position[:, 2], p.time))) < 1e-10
        assert (
            np.max(abs(derivative(derivative(p.root_position[:, 2], p.time), p.time)))
            < 1e-8
        )
        for side in ("left", "right"):
            assert (
                stance_displacement(
                    getattr(p, side + "_foot_position"), getattr(p, side + "_contact")
                )
                < 1e-12
            )
        for f in range(2):
            assert (
                np.min(getattr(p, ("left", "right")[f] + "_foot_position")[:, 2])
                >= -1e-12
            )


def test_nonflat_weighted_root_fallback_and_filter():
    # 非平地证明实际使用权重公式，而非写死常量高度。
    assert weighted_root_height(0.8, [0, 0.01], [0.1, 0.3], [1, 0])[0] == pytest.approx(
        0.9
    )
    assert weighted_root_height(0.8, [0, 0.01], [0.1, 0.3], [0, 1])[0] == pytest.approx(
        1.09
    )
    assert weighted_root_height(0.8, [0, 0.01], [0.1, 0.3], [1, 1])[0] == pytest.approx(
        0.995
    )
    fallback, flag = weighted_root_height(0.8, [0, 0.01], [0.1, 0.3], [0, 0])
    assert flag and fallback == pytest.approx(0.895)
    filt = RootZFilter()
    assert filt.step(0.8) == 0.8
    assert filt.step(1.0) == pytest.approx(0.825)
    assert filt.step(0.8) == pytest.approx(0.81625)


def test_geometric_root_reach_cap(setup_model):
    _, _, raw = setup_model
    roots = np.repeat(raw.root_position[None], 3, axis=0)
    roots[:, 0] = 0.2
    quats = np.repeat(raw.root_quaternion[None], 3, axis=0)
    feet = np.repeat(raw.foot_position[None], 3, axis=0)
    feet_q = np.repeat(raw.foot_quaternion[None], 3, axis=0)
    out, diag = reconstruct_root(roots, quats, feet, feet_q, np.ones((3, 2)), raw)
    assert np.all(out[:, 2] <= diag["root_reach_cap"] + 1e-12)
    assert out[0, 2] < raw.root_position[2] - 0.02
    # r=.5 交接时允许两软权重同时为零，但接触不飞行、根重建不塌缩。
    command = GaitParameters(0.015, 1.0, 0.5, 0.0)
    config = GaitConfig(duration=3.0, start_delay=0.5, end_delay=0.5)
    plan = plan_motion(
        command, config, *initial_state(setup_model[0], raw), raw_reference=raw
    )
    assert np.all(np.isfinite(plan.root_position))
    assert np.allclose(plan.root_position[:, 2], raw.root_position[2])
    assert np.any(plan.root_diagnostics["root_weight_fallback"])


def test_se2_signed_step_and_touchdown_heading(setup_model):
    model, _, raw = setup_model
    for name in ("S2", "S4", "S5", "S6", "S7"):
        command, config = SCENARIOS[name]
        schedule = build_schedule(command, config)
        p = plan_motion(command, config, *initial_state(model, raw), raw_reference=raw)
        body, _ = body_pose_at(schedule.time, schedule, *initial_state(model, raw)[:2])
        assert np.allclose(p.root_position[:, :2], body[:, :2])
        elapsed = schedule.motion_end - schedule.motion_start
        assert quaternion_yaw(p.root_quaternion[-1]) == pytest.approx(
            command.wz * elapsed
        )
        for step in p.steps:
            _, heading = body_pose_at(
                step.touchdown_time, schedule, *initial_state(model, raw)[:2]
            )
            assert quaternion_yaw(step.target_quaternion) == pytest.approx(
                quaternion_yaw(heading)
            )
        if command.wz == 0:
            assert p.root_position[-1, 0] == pytest.approx(
                command.step_length * len(p.steps)
            )
            touchdown_x = [
                body_pose_at(
                    step.touchdown_time, schedule, *initial_state(model, raw)[:2]
                )[0][0]
                for step in p.steps
            ]
            assert np.allclose(np.diff(np.r_[0.0, touchdown_x]), command.step_length)
        last_root, last_q = body_pose_at(
            p.steps[-1].touchdown_time, schedule, *initial_state(model, raw)[:2]
        )
        assert np.allclose(last_root[:2], p.root_position[-1, :2])
        assert np.allclose(last_q, p.root_quaternion[-1])
        if command.step_length == 0:
            assert np.allclose(p.root_position[:, :2], 0)
            assert any(
                np.linalg.norm(
                    s.target_position - raw.foot_position[int(s.foot_id == "right")]
                )
                > 0.001
                for s in p.steps
            )


def test_swing_quintic_and_slerp(setup_model):
    model, _, raw = setup_model
    g, c = SCENARIOS["S1"]
    plan = plan_motion(g, c, *initial_state(model, raw), raw_reference=raw)
    step = plan.steps[0]
    times = np.array(
        [
            step.lift_off_time,
            step.lift_off_time + 1e-5,
            (step.lift_off_time + step.touchdown_time) / 2,
            step.touchdown_time - 1e-5,
            step.touchdown_time,
        ]
    )
    positions, _ = foot_trajectory(
        times, raw.foot_position[0], raw.foot_quaternion[0], [step], c.swing_height
    )
    assert np.allclose(positions[0], raw.foot_position[0])
    assert np.allclose(positions[-1], step.target_position)
    assert positions[2, 2] == pytest.approx(c.swing_height)
    assert np.max(abs((positions[1] - positions[0]) / 1e-5)) < 1e-6
    assert np.max(abs((positions[-1] - positions[-2]) / 1e-5)) < 1e-6
    q = quaternion_slerp([1, 0, 0, 0], [-1, 0, 0, 0], np.linspace(0, 1, 11))
    assert np.allclose(q, [1, 0, 0, 0])
    time = np.arange(11) * 0.02
    angle = 0.3 * time
    qs = np.column_stack((np.cos(angle / 2), np.zeros((11, 2)), np.sin(angle / 2)))
    assert np.allclose(angular_velocity(qs, time), [0, 0, 0.3])


def test_original_collision_positive_and_negative_controls(setup_model):
    model, collision, raw = setup_model
    data = model.reference(model.nominal, raw.root_position, raw.root_quaternion)
    stand = collision.inspect_data(data, True, True)
    assert np.max(stand["collision_depth"]) == 0
    assert np.max(abs(stand["foot_ground_min_z"])) < 1e-12
    for left, right in zip(
        collision.foot_geom_ids["left"], collision.foot_geom_ids["right"]
    ):
        data.geom_xpos[right] = data.geom_xpos[left]
        data.geom_xmat[right] = data.geom_xmat[left]
    # 只移动测试数据中的碰撞几何作阳性对照，不改资产或模型参数。
    overlap = collision.inspect_data(data, True, True)
    assert overlap["collision_depth"][1] > 0.001
    for gid in collision.foot_geom_ids["left"]:
        data.geom_xpos[gid, 2] -= 0.01
    assert collision.inspect_data(data, True, True)["foot_ground_min_z"][
        0
    ] == pytest.approx(-0.01)


def test_reference_roundtrip_and_rejection(setup_model, tmp_path):
    model, _, raw = setup_model
    n = 3
    t = np.arange(n) * 0.02
    repeat = lambda x: np.repeat(np.asarray(x)[None], n, axis=0)
    ref = MotionReference(
        t,
        repeat(raw.root_position),
        repeat(raw.root_quaternion),
        repeat(model.nominal),
        np.zeros((n, 21)),
        repeat(raw.foot_position[0]),
        repeat(raw.foot_quaternion[0]),
        repeat(raw.foot_position[1]),
        repeat(raw.foot_quaternion[1]),
        np.zeros((n, 3)),
        np.ones(n, bool),
        np.ones(n, bool),
        np.ones(n),
        np.ones(n),
        np.zeros(n),
        {
            "frame": "world_Z_up_m",
            "quaternion_order": "wxyz",
            "joint_names": model.joint_names,
            "sample_rate_hz": 50.0,
        },
        {"ik_success": np.ones(n, bool)},
    )
    path = tmp_path / "reference.npz"
    ref.save(path)
    loaded = MotionReference.load(path)
    assert np.array_equal(loaded.joint_position, ref.joint_position)
    assert np.array_equal(loaded.left_support_weight, ref.left_support_weight)
    # 新旧入口读取同一无 pickle 归档，诊断帧映射为零训练质量。
    ref.metadata["supermimic_npz_v1"] = True
    ref.diagnostics["swing_progress"] = np.zeros((n, 2))
    ref.diagnostics["ik_success"][-1] = False
    ref.save(path, allow_failures=True)
    with np.load(path, allow_pickle=False) as exported:
        np.testing.assert_array_equal(exported["joint_pos"], ref.joint_position)
        np.testing.assert_array_equal(exported["quality"], [1., 1., 0.])
        np.testing.assert_array_equal(exported["contact_valid"][-1], [False, False])
    with pytest.raises(ValueError, match="IK"):
        MotionReference.load(path)
    np.testing.assert_array_equal(MotionReference.load(path, allow_failures=True).root_position, ref.root_position)
    ref.diagnostics["ik_success"][-1] = True
    loaded.left_contact[1] = False
    with pytest.raises(ValueError, match="摆动"):
        loaded.validate_structure()
    ref.joint_position[1] = np.nan
    with pytest.raises(ValueError, match="无效"):
        ref.save(path)


def test_joint_interval_and_second_difference():
    time = np.arange(10) * 0.02
    q = time[:, None] ** 2 * np.ones((1, 21))
    velocity, acceleration = joint_derivatives(q, time)
    assert np.allclose(velocity[:-1, 0], 2 * time[:-1] + 0.02)
    assert np.allclose(acceleration, 2.0)


def test_original_collision_geometry_animation(setup_model, tmp_path, monkeypatch):
    """回归 pybind 枚举/NumPy 整数比较问题，不能把胶囊和球体漏画成骨架。"""
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    from roban_motion.visualization import primitive_faces

    model = setup_model[0].mj
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] and (
            model.geom_contype[gid] or model.geom_conaffinity[gid]
        ):
            faces = primitive_faces(model, gid)
            assert faces is not None
            assert np.isfinite(faces).all()
            assert np.max(np.ptp(faces.reshape(-1, 3), axis=0)) > 0
