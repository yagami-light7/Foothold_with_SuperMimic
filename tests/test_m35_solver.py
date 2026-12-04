"""用原模型验证自由基座和独立末点验收的 M3.5 接口。"""

import numpy as np

from roban_motion.optimization.m35_solver import M35Solver
from roban_motion.optimization.whole_body_optimizer import FrameTarget
from roban_motion.robot import RobanModel


def test_m35_root_xy_is_independent_of_target_and_preserves_initial_boundary():
    model = RobanModel()
    solver = M35Solver(model)
    q = np.r_[[0., 0., model.standing_height, 0., 0., 0.], model.nominal]
    identity = [1., 0., 0., 0.]
    actual = solver.tasks.evaluate(q, np.zeros((2, 3)), [identity, identity], q[:3], identity)
    arbitrary_xy = np.array([1., -1., model.standing_height])
    target = FrameTarget(actual.foot_position, actual.foot_quaternion, arbitrary_xy,
                         actual.root_quaternion, actual.com, q)
    lower, upper = solver.optimizer.bounds(target)
    assert np.all(np.isneginf(lower[:2])) and np.all(np.isposinf(upper[:2]))
    for preserve in (True, False):
        result, diagnostics = solver.solve(q, target, preserve_initial=preserve)
        np.testing.assert_array_equal(result.q, q)
        assert result.optimization_success and diagnostics["task_feasible"]
        assert diagnostics["projected_gradient"] <= 1e-4
    assert solver.optimizer.weights.root_xy == 0.


def test_m35_collision_remains_a_failure_at_a_stationary_configuration(monkeypatch):
    model = RobanModel()
    solver = M35Solver(model, restart_count=0)
    q = np.r_[[0., 0., model.standing_height, 0., 0., 0.], model.nominal]
    identity = [1., 0., 0., 0.]
    actual = solver.tasks.evaluate(q, np.zeros((2, 3)), [identity, identity], q[:3], identity)
    target = FrameTarget(actual.foot_position, actual.foot_quaternion, actual.root_position,
                         actual.root_quaternion, actual.com, q)
    monkeypatch.setattr(solver.tasks, "clearance", lambda q, contacts: (0.02, 0., False))
    result, diagnostics = solver.solve(q, target)
    assert result.converged and diagnostics["strict_stationary"]
    assert not result.optimization_success and not diagnostics["task_feasible"]


def test_m35_root_orientation_bounds_follow_unwrapped_yaw():
    model = RobanModel()
    solver = M35Solver(model)
    q = np.r_[[0., 0., model.standing_height, np.pi+.03, 0., 0.], model.nominal]
    identity = [1., 0., 0., 0.]
    actual = solver.tasks.evaluate(q, np.zeros((2, 3)), [identity, identity], q[:3], identity)
    target = FrameTarget(actual.foot_position, actual.foot_quaternion, actual.root_position,
                         actual.root_quaternion, actual.com, q)
    lower, upper = solver.optimizer.bounds(target)
    np.testing.assert_allclose((upper[3]+lower[3])/2, q[3], atol=1e-12)
    result, diagnostics = solver.solve(q, target, preserve_initial=True)
    assert result.optimization_success and diagnostics["task_feasible"]
    np.testing.assert_array_equal(result.q, q)
