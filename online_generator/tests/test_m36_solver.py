"""在原 Roban 上复核固定先验、软上半身盒与软 Root 导向。"""

from dataclasses import replace

import numpy as np
import pytest

from roban_motion.optimization.m36_solver import M36Solver, MotionPriorTarget, UpperBodySettings
from roban_motion.robot import RobanModel


@pytest.fixture(scope="module")
def model():
    return RobanModel()


def nominal_problem(solver):
    q = np.r_[[0., 0., solver.raw.root_position[2], 0., 0., 0.], solver.tasks.robot.nominal]
    root_quaternion = np.array([1., 0., 0., 0.])
    feet = np.array([solver.raw.link_positions(solver.raw.foot_position[i], solver.raw.foot_quaternion[i], i)
                     for i in range(2)])
    evaluation = solver.tasks.evaluate(q, feet, solver.raw.foot_quaternion, q[:3], root_quaternion)
    target = MotionPriorTarget(feet, solver.raw.foot_quaternion, q[:3].copy(), root_quaternion,
                               evaluation.com.copy(), q.copy(), np.zeros(27), np.zeros(27))
    return q, target, evaluation


def test_temporal_prior_preserves_exact_changed_arm_configuration(model):
    solver = M36Solver(model)
    q, target, state = nominal_problem(solver)
    posture = target.posture.copy()
    arm = solver.names.index("zarm_l1_joint")
    posture[arm] += .021
    target = replace(target, posture=posture, prior_velocity=(posture-q)/.02,
                     com=np.array([5., -4., .6]))
    result, diag = solver.solve(q, target, previous=(q, state))
    assert result.optimization_success and diag["task_feasible"] and diag["strict_stationary"]
    np.testing.assert_array_equal(result.q[solver.upper_indices], target.posture[solver.upper_indices])
    assert diag["upper_velocity_deviation_max_rad_s"] < 1e-12
    assert diag["com_error_m"] > 5.


def test_soft_root_and_initial_configuration_do_not_override_feet(model):
    solver = M36Solver(model)
    q, target, _ = nominal_problem(solver)
    target = replace(target, root_position=target.root_position+[.4, .3, -.2])
    lower, upper = solver.optimizer.bounds(target)
    assert np.isneginf(lower[:6]).all() and np.isposinf(upper[:6]).all()
    result, diag = solver.solve(q, target, preserve_initial=True)
    np.testing.assert_array_equal(result.q, q)
    assert result.optimization_success and diag["task_feasible"] and not diag["root_guide_feasible"]


def test_soft_upper_checks_velocity_and_acceleration_in_terminal_box(model):
    limits = UpperBodySettings(mode="soft", maximum_correction_velocity_rad_s=.5,
                              maximum_correction_acceleration_rad_s2=4.)
    solver = M36Solver(model, upper=limits)
    q, target, state = nominal_problem(solver)
    index = solver.names.index("zarm_l1_joint")
    previous_q = q.copy()
    previous_q[index] += .004
    velocity, acceleration = np.zeros(27), np.zeros(27)
    velocity[index], acceleration[index] = .15, .5
    target = replace(target, prior_velocity=velocity, prior_acceleration=acceleration)
    kwargs = dict(previous=(previous_q, state), previous_previous=(q, state), dt=.02)
    result, diag = solver.solve(previous_q, target, **kwargs)
    assert result.optimization_success and diag["strict_stationary"]
    lower, upper = solver.optimizer.trajectory_bounds(target, kwargs["previous"], kwargs["previous_previous"], .02)
    center = .008+.5*.02**2+q[index]
    np.testing.assert_allclose([lower[index], upper[index]], [center-4*.02**2, center+4*.02**2], atol=1e-14)
    assert diag["upper_velocity_deviation_max_rad_s"] <= .5+1e-10
    assert diag["upper_acceleration_deviation_max_rad_s2"] <= 4+1e-10


def test_preserve_mode_reports_excess_speed_without_releasing_prior(model):
    solver = M36Solver(model)
    q, target, state = nominal_problem(solver)
    posture = target.posture.copy()
    posture[solver.names.index("zarm_l1_joint")] += .8
    result, diag = solver.solve(q, replace(target, posture=posture), previous=(q, state))
    assert result.status == "upper_prior_bounds_infeasible"
    assert not result.optimization_success and not diag["task_feasible"]
    np.testing.assert_array_equal(result.q, q)
