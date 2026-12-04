"""核查 LIPM 的初态、跨相动态一致性及不可行诊断。"""

from dataclasses import replace

import numpy as np
import pytest

from roban_motion.lipm import LIPMSettings, lipm_consistency, plan_lipm
from roban_motion.support_geometry import SupportGeometry


def alternating_support():
    time = np.arange(81)*0.05
    foot = np.array([[-.08, -.035], [.08, -.035], [.08, .035], [-.08, .035]])
    geometry = SupportGeometry((foot, foot))
    positions = np.tile([[0., .13, 0.], [0., -.13, 0.]], (len(time), 1, 1))
    quaternions = np.tile([1., 0., 0., 0.], (len(time), 2, 1))
    contact = np.ones((len(time), 2), dtype=bool)
    contact[18:32, 0] = False
    contact[38:52, 1] = False
    return time, positions, quaternions, contact, geometry


def test_preview_retains_nonzero_initial_velocity_and_capture_terminal():
    inputs = alternating_support()
    # 轻微扰动采样间隔，覆盖分段精确积分及初速的连续传递。
    inputs[0][1:-1:2] += .004
    position = [0., 0., .64]
    velocity = [.012, -.015, 0.]
    acceleration = [.005, -.018, 0.]
    result = plan_lipm(*inputs, position, velocity, gravity=9.81,
                       initial_acceleration=acceleration)
    assert result['solver_status'] == 'optimal'
    assert result['feasible'].all()
    np.testing.assert_allclose(result['position'][0], position, atol=1e-12)
    np.testing.assert_allclose(result['velocity'][0], velocity, atol=1e-12)
    np.testing.assert_allclose(result['acceleration'][0], acceleration, atol=1e-12)
    np.testing.assert_array_equal(result['position'][:, 2], np.full(len(inputs[0]), .64))
    assert result['terminal_residual'] < 1e-10
    np.testing.assert_allclose(result['zmp'][-1], result['position'][-1, :2], atol=1e-10)
    assert result['zmp_support_margin_m'].min() >= -1e-8
    switches = result['support_switch']
    assert switches.sum() == 4
    assert np.all(result['zmp_transition_margin_m'][switches] >= -1e-8)
    assert np.all(np.linalg.norm(result['velocity'][switches], axis=1) > .01)
    assert result['position_step_residual_m'].max() < 1e-10
    assert result['velocity_step_residual_m_s'].max() < 1e-10

    # 独立复核应检出一个被篡改的 ZMP 节点，不能只检查已存求解器状态。
    altered_zmp = result['zmp'].copy()
    altered_zmp[5, 0] += .02
    residuals = lipm_consistency(inputs[0], result['position'], result['velocity'],
                                 result['acceleration'], altered_zmp, .64, 9.81)
    np.testing.assert_allclose(residuals['zmp_dynamics_residual_m'][5], .02, atol=1e-12)


def test_quasistatic_limits_have_an_independent_transfer_infeasibility_bound():
    settings = replace(LIPMSettings(), maximum_velocity_m_s=.15, maximum_acceleration_m_s2=.5)
    result = plan_lipm(*alternating_support(), [0., 0., .64], np.zeros(3), gravity=9.81,
                       settings=settings)
    assert result['failure_reason'] == 'speed_acceleration_infeasible'
    assert not result['feasible'].any()
    np.testing.assert_array_equal(result['transfer_from_frame'], [31])
    np.testing.assert_array_equal(result['transfer_to_frame'], [38])
    np.testing.assert_allclose(result['transfer_zmp_required_m'], [.21], atol=1e-12)
    np.testing.assert_allclose(result['transfer_zmp_upper_m'], [.15*.35+.64/9.81+.5*7*.05**2/6], atol=1e-12)
    assert result['transfer_zmp_deficit_m'][0] > .09


def test_optional_position_tracking_keeps_the_fixed_contact_preview_constraints():
    inputs = alternating_support()
    desired = np.column_stack((.028*np.sin(np.pi*inputs[0]/inputs[0][-1])**2, np.zeros(len(inputs[0]))))
    options = dict(gravity=9.81, position_reference=desired)
    initial = ([0., 0., .64], np.zeros(3))
    original = plan_lipm(*inputs, *initial, **options)
    tracked = plan_lipm(*inputs, *initial, settings=LIPMSettings(position_weight=50.), **options)
    assert original['feasible'].all() and tracked['feasible'].all()
    assert np.linalg.norm(tracked['position'][:, 0]-desired[:, 0]) < .5*np.linalg.norm(
        original['position'][:, 0]-desired[:, 0])
    np.testing.assert_array_equal(original['support_switch'], tracked['support_switch'])
    np.testing.assert_allclose(tracked['initial_state'][:2], initial, atol=1e-12)
    assert tracked['zmp_support_margin_m'].min() >= -1e-8
    assert np.nanmin(tracked['zmp_transition_margin_m']) >= -1e-8


def test_optional_speed_and_acceleration_bounds_are_applied_to_a_feasible_plan():
    settings = replace(LIPMSettings(), maximum_velocity_m_s=.35, maximum_acceleration_m_s2=.92)
    result = plan_lipm(*alternating_support(), [0., 0., .64], np.zeros(3), gravity=9.81,
                       settings=settings)
    assert result['feasible'].all()
    assert np.linalg.norm(result['velocity'], axis=1).max() <= .35
    assert np.linalg.norm(result['acceleration'], axis=1).max() <= .92


def test_missing_support_and_initial_zmp_are_explicit_failures():
    time, foot, quat, contact, geometry = alternating_support()
    contact[8] = False
    failure = plan_lipm(time, foot, quat, contact, geometry, [0., 0., .64], [0., 0., 0.], gravity=9.81)
    assert failure['failure_reason'] == 'no_support_contact'
    assert failure['failure_frame'] == 8
    assert failure['support_mode'][8] == 'none'
    assert not failure['feasible'].any()
    assert np.isnan(failure['zmp']).all()
    contact[8] = True
    failure = plan_lipm(time, foot, quat, contact, geometry, [0., .5, .64], [0., 0., 0.], gravity=9.81)
    assert failure['failure_reason'] == 'initial_zmp_outside_support'
    assert failure['failure_frame'] == 0
    assert failure['solver_status'] == 'not_run'


@pytest.mark.parametrize('invalid_budget', [0, -3, 2.5, True])
def test_invalid_iterations_rejected_before_qp_is_built(invalid_budget):
    with pytest.raises(ValueError, match='正整数'):
        LIPMSettings(qp_iteration_limit=invalid_budget)
