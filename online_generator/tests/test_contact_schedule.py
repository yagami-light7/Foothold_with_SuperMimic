"""独立验证准备段与原 M2 时序、落脚和时间对齐的兼容性。"""

from dataclasses import fields, replace

import numpy as np
import pytest

from roban_motion.contact_schedule import SupportMode, extend_contact_schedule
from roban_motion.footstep import body_pose_at, plan_footsteps
from roban_motion.gait import GaitConfig, GaitParameters, Schedule, build_schedule
from roban_motion.m2 import SCENARIOS
from roban_motion.trajectory import foot_trajectory


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_disabled_pre_shift_reproduces_all_m2_scenarios(scenario):
    command, config = SCENARIOS[scenario]
    original = build_schedule(command, config)
    extended = extend_contact_schedule(original)
    assert extended.pre_shift_duration == 0
    for field in fields(Schedule):
        a, b = getattr(original, field.name), getattr(extended, field.name)
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b
    np.testing.assert_array_equal(extended.source_time, original.time)
    np.testing.assert_array_equal(extended.source_index, np.arange(len(original.time)))


@pytest.mark.parametrize("first_swing", ["left", "right"])
def test_extra_double_support_and_support_foot_selection(first_swing):
    command = GaitParameters(0.015, 1.0, 0.35, 0.0)
    config = GaitConfig(duration=3.0, first_swing=first_swing)
    original = build_schedule(command, config)
    extended = extend_contact_schedule(original, 0.731)
    assert extended.pre_shift_duration == pytest.approx(0.74)
    count = 37
    assert len(extended.time) == len(original.time) + count
    assert extended.time[-1] == pytest.approx(config.duration + 0.74)
    assert extended.contacts[:count].all()
    assert np.all(extended.swing_id[:count] == -1)
    assert np.all(extended.left_support_weight[:count] == 1)
    assert np.all(extended.right_support_weight[:count] == 1)
    assert np.all(extended.support_mode[:count] == SupportMode.PRE_SHIFT)
    assert extended.support_mode[count] == SupportMode.DOUBLE_SUPPORT
    assert extended.steps[0].foot_id == first_swing
    in_swing = (extended.time > extended.steps[0].lift_off_time + 1e-10) & (
        extended.time < extended.steps[0].touchdown_time - 1e-10
    )
    expected = (
        SupportMode.RIGHT_SINGLE_SUPPORT
        if first_swing == "left"
        else SupportMode.LEFT_SINGLE_SUPPORT
    )
    assert np.all(extended.support_mode[in_swing] == expected)
    assert extended.support_mode[-1] == SupportMode.STANDING
    assert np.all(extended.contacts.any(axis=1))
    for name in (
        "left_contact",
        "right_contact",
        "left_support_weight",
        "right_support_weight",
        "gait_phase",
        "right_phase",
        "swing_id",
    ):
        np.testing.assert_array_equal(
            getattr(extended, name)[count:], getattr(original, name)
        )


def test_all_events_preserve_step_frequency_swing_duration_and_original_delay():
    command = GaitParameters(0.015, 1.3, 0.35, 0.0)
    original = build_schedule(command, GaitConfig())
    extended = extend_contact_schedule(original, 0.82)
    assert command.step_period == pytest.approx(1 / 1.3)
    assert command.gait_period == pytest.approx(2 / 1.3)
    for old, new in zip(original.steps, extended.steps, strict=True):
        assert new.step_index == old.step_index
        assert new.foot_id == old.foot_id
        assert new.lift_off_time == pytest.approx(old.lift_off_time + 0.82)
        assert new.touchdown_time == pytest.approx(old.touchdown_time + 0.82)
        assert new.touchdown_time - new.lift_off_time == pytest.approx(
            command.swing_duration
        )
    lifts = np.array([step.lift_off_time for step in extended.steps])
    touches = np.array([step.touchdown_time for step in extended.steps])
    np.testing.assert_allclose(np.diff(touches), command.step_period)
    np.testing.assert_allclose(np.diff(touches[::2]), command.gait_period)
    np.testing.assert_allclose(
        lifts[1:] - touches[:-1],
        (1 - 2 * command.swing_ratio) / command.step_frequency,
    )
    assert extended.motion_start == pytest.approx(original.motion_start + 0.82)
    assert extended.motion_end == pytest.approx(original.motion_end + 0.82)


@pytest.mark.parametrize("ratio", [0.1, 0.35, 0.5])
def test_boundary_contact_semantics_remain_original_without_flight(ratio):
    original = build_schedule(
        GaitParameters(0.015, 1, ratio, 0),
        GaitConfig(duration=3, start_delay=0, end_delay=1),
    )
    extended = extend_contact_schedule(original, 0.4)
    np.testing.assert_array_equal(extended.contacts[20:], original.contacts)
    assert np.all(extended.contacts.any(axis=1))
    for step in extended.steps:
        at_boundary = np.isclose(extended.time, step.lift_off_time, rtol=0, atol=1e-10)
        assert extended.contacts[at_boundary].all()


@pytest.mark.parametrize(
    "step_length,wz", [(0.015, 0.0), (-0.015, 0.0), (0.0, 0.06), (0.015, 0.06)]
)
def test_downstream_foot_and_root_trajectories_shift_together(step_length, wz):
    config = GaitConfig()
    original = build_schedule(GaitParameters(step_length, 1.0, 0.35, wz), config)
    extended = extend_contact_schedule(original, 0.8)
    root = np.array([0.02, 0.0, 0.77])
    root_q = np.array([1.0, 0.0, 0.0, 0.0])
    feet = np.array([[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]])
    feet_q = np.tile(root_q, (2, 1))
    old_steps = plan_footsteps(original, config, root, root_q, feet, feet_q)
    new_steps = plan_footsteps(extended, config, root, root_q, feet, feet_q)
    for a, b in zip(old_steps, new_steps, strict=True):
        np.testing.assert_allclose(a.target_position, b.target_position, atol=1e-14)
        np.testing.assert_allclose(a.target_quaternion, b.target_quaternion, atol=1e-14)
        assert b.lift_off_time == pytest.approx(a.lift_off_time + 0.8)
        assert b.touchdown_time == pytest.approx(a.touchdown_time + 0.8)
    for foot in (0, 1):
        name = ("left", "right")[foot]
        old_position, old_orientation = foot_trajectory(
            original.time,
            feet[foot],
            feet_q[foot],
            [step for step in old_steps if step.foot_id == name],
            config.swing_height,
        )
        new_position, new_orientation = foot_trajectory(
            extended.time,
            feet[foot],
            feet_q[foot],
            [step for step in new_steps if step.foot_id == name],
            config.swing_height,
        )
        np.testing.assert_allclose(
            new_position, extended.align_baseline(old_position), atol=1e-14
        )
        np.testing.assert_allclose(
            new_orientation, extended.align_baseline(old_orientation), atol=1e-14
        )
        np.testing.assert_allclose(new_position[:40], np.tile(feet[foot], (40, 1)))
    old_body, old_orientation = body_pose_at(original.time, original, root, root_q)
    new_body, new_orientation = body_pose_at(extended.time, extended, root, root_q)
    np.testing.assert_allclose(new_body, extended.align_baseline(old_body), atol=1e-14)
    np.testing.assert_allclose(
        new_orientation, extended.align_baseline(old_orientation), atol=1e-14
    )


def test_time_aligned_baseline_is_initial_hold_without_intentional_com_transfer():
    original = build_schedule(*SCENARIOS["S1"])
    extended = extend_contact_schedule(original, 0.3)
    values = np.column_stack(
        (original.time, original.time**2, np.full(len(original.time), 0.6))
    )
    aligned = extended.align_baseline(values)
    np.testing.assert_array_equal(aligned[:16], np.tile(values[0], (16, 1)))
    np.testing.assert_array_equal(aligned[15:], values)
    np.testing.assert_allclose(
        extended.source_time_at(extended.time), extended.source_time, atol=1e-14
    )
    assert extended.source_time_at(0.1) == 0
    assert extended.source_time_at(0.9) == pytest.approx(0.6)
    aligned[0] = -1
    assert values[0, 0] == 0
    with pytest.raises(ValueError, match="首维"):
        extended.align_baseline(values[:-1])
    for invalid in (-0.01, extended.time[-1] + 0.01, np.nan):
        with pytest.raises(ValueError):
            extended.source_time_at(invalid)


def test_standing_has_no_artificial_step_and_invalid_extensions_fail():
    original = build_schedule(*SCENARIOS["S0"])
    standing = extend_contact_schedule(original)
    assert not standing.steps
    assert np.all(standing.support_mode == SupportMode.STANDING)
    for duration in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="准备时长"):
            extend_contact_schedule(original, duration)
    for bad_time in (original.time + 0.1, original.time[::-1], original.time[:2]):
        with pytest.raises(ValueError):
            extend_contact_schedule(replace(original, time=bad_time), 0.2)
    contacts = original.left_contact.copy()
    contacts[0] = False
    with pytest.raises(ValueError, match="初始准备"):
        extend_contact_schedule(replace(original, left_contact=contacts), 0.2)
