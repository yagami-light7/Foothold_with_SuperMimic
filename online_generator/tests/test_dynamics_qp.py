"""用可计算的接触问题核查严格力解及失败诊断之间的界线。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roban_motion.dynamics import DynamicsSettings, aligned_baseline, solve_frame, support_samples
from roban_motion.reference import MotionReference


def _case(*, force=(0, 0, 400), moment=(0, 0, 0), actuator=0, contacts=(True, False), preference=None):
    polygon = np.array([[-.05, -.03, 0], [.05, -.03, 0], [.05, .03, 0], [-.05, .03, 0]])
    polygons = (polygon, polygon.copy())
    samples = support_samples(polygons, 12)
    frame = SimpleNamespace(
        rhs=np.r_[force, moment, actuator, np.zeros(20)].astype(float),
        sole_position=np.zeros((2, 3)),
        sole_rotation=np.tile(np.eye(3), (2, 1, 1)),
        jacobian=np.tile(np.eye(27)[:6], (2, 1, 1)),
    )
    return solve_frame(frame, polygons, samples, np.array(contacts), np.arange(6, 27), np.arange(6),
                       np.full(21, 20.), 400., DynamicsSettings(), target_fraction=preference,
                       future_swing=0 if preference is not None else None)


def test_static_force_and_cop_are_reconstructed_from_rays():
    result = _case(moment=(4, -8, 0), actuator=-3)
    assert result["qp_feasible"]
    np.testing.assert_allclose(result["normal_force_n"], [400, 0], atol=1e-7)
    np.testing.assert_allclose(result["contact_wrench"][1], 0)
    np.testing.assert_allclose(result["cop_xy_m"][0], [0.02, 0.01], atol=1e-8)
    np.testing.assert_allclose(result["dynamics_residual"], 0, atol=1e-7)
    assert result["torque_nm"][0] == -3
    assert result["torque_margin_nm"][0] == 17
    assert result["cop_margin_m"][0] == pytest.approx(0.02)


@pytest.mark.parametrize("kwargs,reason", [
    ({"force": (0, 0, -10)}, "negative_normal_force"),
    ({"force": (240, 0, 400)}, "aggregate_friction_limit"),
    ({"moment": (0, -30, 0)}, "aggregate_cop_outside"),
    ({"moment": (0, 0, 30)}, "coupled_contact_wrench_limit"),
    ({"actuator": 30}, "actuator_effort_limit"),
])
def test_torque_or_contact_failure_keeps_separate_positive_slack(kwargs, reason):
    result = _case(**kwargs)
    assert not result["qp_feasible"]
    assert result["failure_reason"] == reason
    assert result["slack_status"] == "optimal"
    assert result["slack_scaled_norm"] > 1e-4
    assert np.isfinite(result["slack_residual"]).all()
    assert np.isnan(result["torque_nm"]).all()


def test_friction_sensitivity_cannot_promote_the_main_result():
    result = _case(force=(240, 0, 400))
    assert result["friction_sensitivity_recovered"]
    assert not result["qp_feasible"]


def test_load_preference_and_minimum_use_the_same_strict_dynamics():
    result = _case(contacts=(True, True), preference=np.array([0., 1.]))
    assert result["qp_feasible"]
    assert result["normal_force_n"][0] == pytest.approx(200, abs=1e-6)
    assert result["preferred_normal_force_n"][0] < 1
    assert result["minimum_loading_status"] == "optimal"
    assert result["minimum_swing_load_n"] == pytest.approx(0, abs=1e-7)


def test_real_aligned_baseline_keeps_positions_and_original_events():
    source = MotionReference.load(Path("outputs/m2/S1.npz"))
    with np.load("outputs/m3_1/E1.npz", allow_pickle=False) as data:
        names = ("time", "contacts", "support_weight", "lift_off_time", "touchdown_time", "swing_foot",
                 "baseline_source_index", "baseline_source_time")
        plan = {name: data[name] for name in names}
    baseline = aligned_baseline(source, plan)
    np.testing.assert_array_equal(baseline.joint_position[:83], np.repeat(source.joint_position[:1], 83, axis=0))
    np.testing.assert_array_equal(baseline.root_position[82:], source.root_position)
    np.testing.assert_array_equal(baseline.diagnostics["step_lift_off_time"], [2.4400000000000004])
    np.testing.assert_array_equal(baseline.joint_velocity[:82], 0)
