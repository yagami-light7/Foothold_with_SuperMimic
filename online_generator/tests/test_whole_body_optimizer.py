"""用可解析的 27 维任务检查 SQP 决策；真实机器人精度另由 GPU 实验验证。"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.optimization.task_jacobians import TaskEvaluation
from roban_motion.optimization.whole_body_optimizer import (
    FrameTarget,
    ObjectiveWeights,
    OptimizerSettings,
    WholeBodyOptimizer,
)


JOINT_NAMES = ["root_" + axis for axis in ("x", "y", "z", "yaw", "pitch", "roll")] + [
    f"joint_{index}" for index in range(21)
]
MOTOR_NAMES = JOINT_NAMES[6:]


class AnalyticTasks:
    """提供位置、足约束及可选弯曲约束，用于优化控制逻辑的 CPU 数学样例。"""

    def __init__(self, *, motor_com=True, curvature=0.0, unreachable_foot=False):
        self.motor_com = motor_com
        self.curvature = curvature
        self.unreachable_foot = unreachable_foot
        self.samples = []

    def evaluate(self, q, foot_position, foot_quaternion, root_position,
                 root_quaternion, jacobians=True):
        q = np.asarray(q)
        foot_state = q[6:18].reshape(2, 6).copy()
        foot_state[0, 0] += self.curvature * q[18] ** 2
        foot_jacobian = np.eye(27)[6:18]
        foot_jacobian[0, 18] += 2 * self.curvature * q[18]
        if self.unreachable_foot:
            foot_state[0, 0] = 0.005
            foot_jacobian[0] = 0
        foot_error = foot_state.copy()
        foot_error[:, :3] -= foot_position
        # 本组测试的姿态目标均为单位四元数；旋转向量残差仍采用 SO(3)。
        desired_feet = Rotation.from_quat(np.asarray(foot_quaternion)[:, [1, 2, 3, 0]])
        actual_feet = Rotation.from_rotvec(foot_state[:, 3:])
        foot_error[:, 3:] = (actual_feet * desired_feet.inv()).as_rotvec()
        foot_orientation = actual_feet.as_quat()[:, [3, 0, 1, 2]]
        actual_root_rotation = Rotation.from_euler("ZYX", q[3:6])
        desired_root_rotation = Rotation.from_quat(np.asarray(root_quaternion)[[1, 2, 3, 0]])
        root_error = np.r_[q[:3] - root_position,
                           (actual_root_rotation * desired_root_rotation.inv()).as_rotvec()]
        root_jacobian = np.zeros((6, 27))
        root_jacobian[:3, :3] = np.eye(3)
        root_jacobian[3:, 3:6] = np.eye(3)[:, ::-1]
        com = q[:3].copy()
        com_jacobian = np.zeros((3, 27))
        com_jacobian[:, :3] = np.eye(3)
        if self.motor_com:
            com[0] += q[18]
            com_jacobian[0, 18] = 1
        self.samples.append((q.copy(), foot_error.copy()))
        return TaskEvaluation(
            foot_error.ravel(), foot_jacobian if jacobians else None,
            com, com_jacobian if jacobians else None,
            root_error, root_jacobian if jacobians else None,
            foot_state[:, :3], foot_orientation, q[:3].copy(),
            actual_root_rotation.as_quat()[[3, 0, 1, 2]], {},
        )


def _weights(**updates):
    """去除无关正则后，各测试具有独立可计算的目标或限制。"""
    return ObjectiveWeights(**(dict(
        com=1000., root_xy=1000., root_z=1000., root_orientation=100.,
        posture=0., velocity=0., acceleration=0., root_velocity=0., root_acceleration=0.,
    ) | updates))


def _target(com=(0., 0., 0.)):
    return FrameTarget(
        np.zeros((2, 3)), np.tile([1., 0., 0., 0.], (2, 1)),
        np.zeros(3), np.array([1., 0., 0., 0.]), np.asarray(com), np.zeros(27),
    )


def _optimizer(tasks=None, *, settings=None, weights=None, lower=None, upper=None,
               velocity_limits=None):
    return WholeBodyOptimizer(
        tasks or AnalyticTasks(), JOINT_NAMES, MOTOR_NAMES,
        np.full(27, -1.) if lower is None else lower,
        np.full(27, 1.) if upper is None else upper,
        np.full(21, 1.) if velocity_limits is None else velocity_limits,
        settings=settings or OptimizerSettings(), weights=weights or _weights(),
    )


def test_nonzero_foot_error_is_recovered_without_moving_free_tasks():
    q = np.zeros(27)
    q[6] = 0.004
    result = _optimizer().solve(q, _target())
    assert result.optimization_success and result.foot_feasible
    assert result.q[6] == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(result.evaluation.foot_residual, 0., atol=1e-12)
    np.testing.assert_allclose(result.evaluation.com, 0., atol=1e-12)
    assert any(record["accepted"] for record in result.history)
    assert result.timings["qp_iterations"] > 0


def test_primary_foot_restoration_precedes_secondary_posture_cost():
    """旧脚虽在 1 mm 验收内，仍应恢复精确目标，不能因姿态先验代价增加而滞后。"""
    target = _target()
    foot_target = target.foot_position.copy()
    foot_target[0, 0] = 0.0005
    target = replace(target, foot_position=foot_target)
    result = _optimizer(weights=_weights(posture=1000.)).solve(np.zeros(27), target)
    assert result.optimization_success
    assert result.q[6] == pytest.approx(0.0005, abs=1e-9)
    assert any(row["primary_restoration_accepted"] for row in result.history)
    assert result.history[0]["primary_secondary_cost_change"] > 0
    assert result.evaluation.foot_residual[0] < 1e-8


def test_large_damping_cannot_fake_stationarity_with_a_tiny_step():
    """巨大正则虽产生小步，原目标的约束投影梯度仍须阻止误报收敛。"""
    settings = replace(OptimizerSettings(), maximum_iterations=1, damping=1e8, maximum_damping=1e8)
    result = _optimizer(settings=settings).solve(np.zeros(27), _target((0.1, 0., 0.)))
    assert not result.converged
    assert not result.optimization_success
    assert result.history[0]["projected_gradient"] > settings.projected_gradient_tolerance


def test_numeric_stall_remains_unsuccessful_with_nonzero_projected_gradient():
    """代价不能分辨时仍检查驻点，保留约束合格但未收敛的状态。"""
    settings = replace(OptimizerSettings(), damping=.01, root_xy_bound_m=0.)
    q = np.zeros(27)
    q[18] = float(np.float32(0.1))
    result = _optimizer(settings=settings, weights=_weights(com=1e6)).solve(
        q, _target((q[18]+1e-9, 0., 0.)), numerical_robustness=True,
    )
    assert result.status == "feasible_stalled_numeric"
    assert result.foot_feasible and result.bounds_feasible
    assert not result.converged and not result.optimization_success
    assert result.history[-1]["projected_gradient"] > settings.projected_gradient_tolerance
    assert result.timings["fk_cache_hits"] > 0
    assert result.timings["fk_calls"] == 1


def test_float64_armijo_can_resolve_small_real_decrease_without_relaxing_stationarity():
    """位移量级可被双精度分辨时，按相同驻点阈值完成真实小步。"""
    tasks = AnalyticTasks()
    tasks.state_dtype = np.float64
    settings = replace(OptimizerSettings(), damping=.01, root_xy_bound_m=0.)
    optimizer = WholeBodyOptimizer(tasks, JOINT_NAMES, MOTOR_NAMES, np.full(27, -1.),
                                    np.full(27, 1.), np.ones(21), settings,
                                    _weights(com=1e6), precise_descent=True)
    q = np.zeros(27)
    q[18] = 0.1
    result = optimizer.solve(q, _target((q[18]+1e-9, 0., 0.)), numerical_robustness=True)
    assert result.optimization_success
    assert result.q[18] > q[18]
    assert 0. < result.history[0]["actual_decrease"] < 1e-10
    assert result.history[-1]["projected_gradient"] <= 1e-4


def test_numerical_mode_preserves_primary_constraints_and_original_cost():
    """改进模式在有界恢复后仍可求得具有已知解析答案的约束点。"""
    settings = replace(OptimizerSettings(), root_xy_bound_m=0.0, trust_joint_rad=0.01)
    q = np.zeros(27)
    q[6] = 0.004
    result = _optimizer(settings=settings).solve(
        q, _target((0.03, 0., 0.)), numerical_robustness=True,
    )
    assert result.optimization_success
    np.testing.assert_allclose(result.q[[6, 18]], [0.0, 0.03], atol=2e-6)
    assert result.evaluation.foot_residual[0] == pytest.approx(0., abs=1e-10)
    assert result.history[0]["primary_restoration_accepted"]


def test_robot_joint_limit_remains_active_when_com_target_is_unreachable():
    upper = np.full(27, 1.)
    upper[18] = 0.06
    settings = replace(OptimizerSettings(), root_xy_bound_m=0.)
    result = _optimizer(settings=settings, upper=upper).solve(np.zeros(27), _target((0.4, 0., 0.)))
    assert result.foot_feasible and result.bounds_feasible and result.converged
    assert not result.tracking_success
    assert result.q[18] == pytest.approx(0.06, abs=1e-8)
    assert np.all(result.q[6:] <= upper[6:] + 1e-8)
    assert np.linalg.norm(result.evaluation.com - [0.4, 0., 0.]) > 0.3


def test_nonlinear_foot_violation_is_rejected_and_original_feasible_state_survives():
    tasks = AnalyticTasks(curvature=10.)
    settings = replace(OptimizerSettings(), root_xy_bound_m=0., line_search_steps=1,
                       restoration_steps=0)
    result = _optimizer(tasks, settings=settings).solve(np.zeros(27), _target((0.1, 0., 0.)))
    assert result.status == "line_search_failed" and not result.optimization_success
    assert result.foot_feasible and result.bounds_feasible
    assert not result.tracking_success
    np.testing.assert_array_equal(result.q, np.zeros(27))
    assert not any(record["accepted"] for record in result.history)
    assert any(np.linalg.norm(error[0, :3]) > 0.001 for _, error in tasks.samples)


def test_single_iteration_cannot_exceed_joint_trust_region():
    settings = replace(OptimizerSettings(), root_xy_bound_m=0.,
                       trust_joint_rad=0.015, maximum_iterations=1)
    result = _optimizer(settings=settings).solve(np.zeros(27), _target((0.4, 0., 0.)))
    assert result.q[18] == pytest.approx(0.015, abs=1e-8)
    assert np.max(np.abs(result.q[6:])) <= 0.015 + 1e-8
    assert result.foot_feasible and result.bounds_feasible
    assert result.status == "iteration_limit" and not result.optimization_success
    assert result.history[0]["accepted"]


def test_foot_restoration_cannot_escape_the_trust_region():
    settings = replace(OptimizerSettings(), root_xy_bound_m=0., line_search_steps=1)
    result = _optimizer(AnalyticTasks(curvature=50.), settings=settings).solve(
        np.zeros(27), _target((0.1, 0., 0.))
    )
    # 初始零空间步会产生 0.5m 足误差，恢复需要 0.5rad 的受限坐标变化。
    assert result.status == "line_search_failed" and not result.optimization_success
    assert result.foot_feasible
    np.testing.assert_array_equal(result.q, np.zeros(27))
    assert not any(record["accepted"] for record in result.history)


def test_root_com_tradeoff_is_measured_in_physical_errors():
    target = _target((0.1, 0., 0.))
    results = [
        _optimizer(AnalyticTasks(motor_com=False), weights=_weights(root_xy=weight)).solve(
            np.zeros(27), target
        ) for weight in (10., 1000., 10000.)
    ]
    for weight, result in zip((10., 1000., 10000.), results):
        assert result.optimization_success and result.foot_feasible
        expected_root_x = 0.1 * 1000. / (1000. + weight)
        assert result.evaluation.root_position[0] == pytest.approx(expected_root_x, abs=2e-7)
        assert np.linalg.norm(result.evaluation.foot_residual) < 1e-12
    com_errors = [np.linalg.norm(result.evaluation.com - target.com) for result in results]
    root_errors = [np.linalg.norm(result.evaluation.root_position) for result in results]
    assert com_errors[0] < com_errors[1] < com_errors[2]
    assert root_errors[0] > root_errors[1] > root_errors[2]
    assert not results[-1].tracking_success


def test_com_ball_restores_infeasible_seed_and_optimizes_root_at_boundary():
    """解析球面解要求两个坐标一起退让，逐轴限幅会错误通过。"""
    target = _target((0.08, 0.06, 0.0))
    tolerance = 0.02
    result = _optimizer(AnalyticTasks(motor_com=False), weights=_weights(com=0.)).solve(
        np.zeros(27), target, numerical_robustness=True,
        com_tolerance_m=tolerance, ablation_diagnostics=True,
    )
    assert result.optimization_success and result.com_constraint_feasible
    assert not result.tracking_success  # 现有正式检查仍使用原 2 mm。
    assert result.com_constraint_limit_m == tolerance
    assert result.history[0]["com_feasibility_phase"]
    assert not result.history[-1]["com_feasibility_phase"]
    assert result.history[-1]["projected_gradient"] <= OptimizerSettings().projected_gradient_tolerance
    norm = np.linalg.norm(result.evaluation.com-target.com)
    assert norm <= tolerance
    assert norm >= tolerance-1e-6
    np.testing.assert_allclose(result.evaluation.root_position, [0.064, 0.048, 0.], atol=8e-7)


def test_com_ball_does_not_certify_unreachable_reference_or_move_fixed_initial_state():
    """不可行的根工作域和锁定初态均保留硬约束失败，不可视为收敛。"""
    target = _target((0.08, 0.0, 0.0))
    optimizer = _optimizer(AnalyticTasks(motor_com=False), weights=_weights(com=0.),
                           settings=replace(OptimizerSettings(), root_xy_bound_m=0.01))
    for preserve_initial in (False, True):
        result = optimizer.solve(np.zeros(27), target, numerical_robustness=True,
                                 preserve_initial=preserve_initial, com_tolerance_m=0.002)
        assert result.foot_feasible and result.bounds_feasible
        assert not result.optimization_success and not result.com_constraint_feasible
        assert np.linalg.norm(result.evaluation.com-target.com) > 0.002
        if preserve_initial:
            np.testing.assert_array_equal(result.q, np.zeros(27))


def test_anisotropic_root_objective_requires_multiple_com_ball_support_planes():
    """不同轴权重的解析解用于检查附加切平面，而非只沿初始误差方向限幅。"""
    from scipy.optimize import brentq

    target = _target((0.08, 0.06, -0.06))
    weights = np.array([1000., 1000., 200.])
    tolerance = 0.02
    multiplier = brentq(lambda value: np.linalg.norm(
        weights/(weights+value)*target.com)-tolerance, 1e-10, 1e6)
    expected_root = multiplier/(weights+multiplier)*target.com
    result = _optimizer(AnalyticTasks(motor_com=False), weights=_weights(com=0., root_z=200.)).solve(
        np.zeros(27), target, numerical_robustness=True,
        com_tolerance_m=tolerance, ablation_diagnostics=True,
    )
    assert result.optimization_success and result.com_constraint_feasible
    assert any(record["com_cut_count"] > 1 for record in result.history)
    assert result.terminal_projected_gradient <= OptimizerSettings().projected_gradient_tolerance
    np.testing.assert_allclose(result.evaluation.root_position, expected_root,
                               atol=OptimizerSettings().step_tolerance)


def test_changed_foot_is_restored_before_returning_to_com_ball():
    """新足目标修复会暂时改变 CoM，恢复后仍可利用足零空间进入球内。"""
    class CoupledTasks(AnalyticTasks):
        def evaluate(self, q, *args, jacobians=True, **kwargs):
            evaluation = super().evaluate(q, *args, jacobians=jacobians, **kwargs)
            evaluation.com[0] += q[6]**2
            if jacobians:
                evaluation.com_jacobian[0, 6] += 2*q[6]
            return evaluation

    target = _target()
    foot_position = target.foot_position.copy()
    foot_position[0, 0] = 0.04
    target = replace(target, foot_position=foot_position)
    optimizer = _optimizer(CoupledTasks(), weights=_weights(com=0.),
                           settings=replace(OptimizerSettings(), root_xy_bound_m=0.))
    result = optimizer.solve(np.zeros(27), target, numerical_robustness=True, com_tolerance_m=.0005)
    assert result.optimization_success and result.com_constraint_feasible
    assert result.history[0]["primary_restoration_accepted"] and result.history[0]["com_feasibility_phase"]
    assert result.history[0]["com_error_m"] > .0005
    assert abs(result.q[6] - .04) < 1e-8
    assert np.linalg.norm(result.evaluation.com-target.com) < .0005


def test_initial_boundary_is_preserved_exactly_even_if_com_target_differs():
    q = np.zeros(27)
    q[0], q[18] = 0.01, 0.02
    result = _optimizer().solve(q, _target((0.15, 0., 0.)), preserve_initial=True)
    np.testing.assert_array_equal(result.q, q)
    assert result.status == "initial_state_preserved"
    assert result.optimization_success and not result.tracking_success
    assert result.iterations == 0 and result.history == []
    assert result.timings["qp_iterations"] == 0


def test_real_qp_infeasibility_is_not_reported_as_optimized_reference():
    lower = np.full(27, -1.)
    lower[6] = 0.005
    q = np.zeros(27)
    q[6] = 0.01
    result = _optimizer(lower=lower).solve(q, _target())
    assert result.status.startswith("qp_infeasible")
    assert not result.optimization_success and not result.foot_feasible
    assert result.bounds_feasible
    np.testing.assert_array_equal(result.q, q)
    assert result.history[-1]["qp_status"].startswith("infeasible")
    assert not any(record["accepted"] for record in result.history)


def test_uncontrollable_foot_residual_reports_linearized_infeasibility():
    result = _optimizer(AnalyticTasks(unreachable_foot=True)).solve(np.zeros(27), _target())
    assert result.status == "linearized_feet_infeasible"
    assert not result.optimization_success and not result.foot_feasible
    assert result.history[-1]["particular_residual"] >= 0.005
    assert result.timings["qp_iterations"] == 0


@pytest.mark.parametrize("dt", [0.02, 0.04])
def test_temporal_velocity_limit_uses_actual_frame_duration(dt):
    tasks = AnalyticTasks()
    optimizer = _optimizer(tasks, settings=replace(OptimizerSettings(), root_xy_bound_m=0.),
                           velocity_limits=np.full(21, 0.3))
    target = _target((0.1, 0., 0.))
    q = np.zeros(27)
    previous = (q, tasks.evaluate(q, target.foot_position, target.foot_quaternion,
                                  target.root_position, target.root_quaternion))
    result = optimizer.solve(q, target, previous=previous, dt=dt)
    assert result.optimization_success and result.bounds_feasible
    assert result.q[18] == pytest.approx(0.3 * dt, abs=1e-8)
    assert np.max(np.abs((result.q[6:] - q[6:]) / dt)) <= 0.3 + 1e-7


@pytest.mark.parametrize("dt", [0.02, 0.04])
def test_velocity_regularization_has_physical_dt_scaling(dt):
    tasks = AnalyticTasks()
    target = _target((0.1, 0., 0.))
    q = np.zeros(27)
    previous = (q, tasks.evaluate(q, target.foot_position, target.foot_quaternion,
                                  target.root_position, target.root_quaternion))
    optimizer = _optimizer(tasks, settings=replace(OptimizerSettings(), root_xy_bound_m=0.),
                           weights=_weights(velocity=1.), velocity_limits=np.full(21, 100.))
    result = optimizer.solve(q, target, previous=previous, dt=dt)
    expected_joint = 1000. * 0.1 / (1000. + 1. / dt**2)
    assert result.optimization_success
    assert result.q[18] == pytest.approx(expected_joint, abs=1e-7)


@pytest.mark.parametrize("dt", [0., -0.02, np.nan])
def test_invalid_timestep_is_rejected_before_any_optimization(dt):
    tasks = AnalyticTasks()
    with pytest.raises(ValueError, match="步长"):
        _optimizer(tasks).solve(np.zeros(27), _target(), dt=dt)
    assert tasks.samples == []
