"""验证足等式消元与实际 DAQP 约束，而不是无约束更新后的裁剪。"""

import numpy as np
import pytest

from roban_motion.optimization.nullspace import decompose
from roban_motion.optimization.qp_solver import solve_qp


def test_full_row_rank_foot_nullspace_and_nonzero_restoration():
    rng = np.random.default_rng(23)
    J = rng.normal(size=(12, 27))
    e = rng.normal(size=12) * 0.005
    result = decompose(J, e)
    assert result.rank == 12 and result.nullity == 15 and result.consistent
    np.testing.assert_allclose(J @ result.particular, -e, atol=2e-16)
    np.testing.assert_allclose(J @ result.Z, 0, atol=4e-15)
    np.testing.assert_allclose(result.Z.T @ result.Z, np.eye(15), atol=1e-15)
    dq = result.particular + result.Z @ rng.normal(size=15)
    np.testing.assert_allclose(J @ dq + e, 0, atol=1e-14)


def test_rank_deficient_consistent_task_uses_measured_rank():
    J = np.array([[1., 0., 2.], [2., 0., 4.], [0., 1., 0.]])
    result = decompose(J, np.array([0.01, 0.02, -0.03]))
    assert result.rank == 2 and result.nullity == 1 and result.consistent
    np.testing.assert_allclose(J @ result.particular, [-0.01, -0.02, 0.03], atol=1e-16)
    assert result.condition_number == pytest.approx(5.0)
    assert result.nullspace_residual < 1e-14


def test_inconsistent_foot_residual_is_explicitly_rejected():
    result = decompose(np.array([[1., 0.], [2., 0.]]), np.array([0.01, 0.04]))
    assert not result.consistent
    assert result.particular_residual > 0.001
    assert result.particular_residual > result.consistency_tolerance
    np.testing.assert_allclose(result.residual, [0.01, 0.04] + np.array([[1., 0.], [2., 0.]]) @ result.particular)


def test_rank_threshold_does_not_claim_damped_exact_projection():
    J = np.diag([1., 1e-10])
    result = decompose(J, np.array([0.1, 0.0]))
    assert result.rank == 1 and result.threshold == pytest.approx(1e-6)
    assert result.consistent
    assert result.nullspace_residual == pytest.approx(1e-10)
    assert not decompose(J, np.array([0.1, 0.01])).consistent


def test_zero_rank_and_empty_constraint_system():
    zero = decompose(np.zeros((12, 27)), np.zeros(12))
    assert zero.rank == 0 and zero.nullity == 27 and zero.consistent
    assert np.isinf(zero.condition_number)
    np.testing.assert_allclose(zero.Z.T @ zero.Z, np.eye(27))
    empty = decompose(np.empty((0, 3)), np.empty(0))
    assert empty.rank == 0 and empty.Z.shape == (3, 3) and empty.consistent


@pytest.mark.parametrize("J,e", [(np.zeros(3), np.zeros(3)), (np.ones((2, 3)), np.zeros(3)), (np.array([[np.nan]]), np.zeros(1))])
def test_decomposition_rejects_invalid_inputs(J, e):
    with pytest.raises(ValueError):
        decompose(J, e)


def test_daqp_solves_actual_coupled_inequalities():
    A = np.array([[1., 1.], [1., -1.]])
    result = solve_qp(np.eye(2), np.array([-2., -2.]), A,
                      np.array([-np.inf, -0.1]), np.array([1., 0.1]))
    assert result.success and result.status == "optimal" and result.exit_flag == 1
    np.testing.assert_allclose(result.solution, [0.5, 0.5], atol=1e-8)
    assert result.objective == pytest.approx(-1.75)
    assert result.primal_residual <= 1e-8
    assert result.iterations >= 1 and result.solve_time_s > 0
    assert result.backend_info["solver_called"]
    assert "setup_time" in result.backend_info and "solve_time" in result.backend_info
    # 无约束解逐元素裁剪到 [-1,1] 仍违反两个变量之和的真实上界。
    clipped = np.clip(np.array([2., 2.]), -1, 1)
    assert (A @ clipped)[0] > 1


def test_joint_and_trust_bounds_are_transformed_with_particular_correction():
    J = np.array([[1., 1., 0.]])
    task = decompose(J, np.array([0.1]))
    lo = np.array([-0.08, -0.08, -0.02])
    hi = np.array([0.08, 0.08, 0.02])
    target = np.array([0.07, 0.07, 1.0])
    H = task.Z.T @ task.Z + np.eye(task.nullity) * 1e-8
    g = task.Z.T @ (task.particular - target)
    result = solve_qp(H, g, task.Z, lo - task.particular, hi - task.particular)
    assert result.success
    dq = task.particular + task.Z @ result.solution
    np.testing.assert_allclose(J @ dq, [-0.1], atol=1e-14)
    assert np.all(dq >= lo - 1e-8) and np.all(dq <= hi + 1e-8)
    assert dq[2] == pytest.approx(0.02)


def test_infeasible_joint_bounds_do_not_return_a_clipped_candidate():
    result = solve_qp(np.eye(1), np.zeros(1), np.array([[1.], [1.]]),
                      np.array([2., -np.inf]), np.array([np.inf, 1.]))
    assert not result.success and result.solution is None
    assert result.exit_flag == -1 and result.status == "infeasible"
    assert result.iterations > 0 and result.primal_residual > 0


def test_iteration_limit_does_not_become_success():
    result = solve_qp(np.eye(2), np.array([-2., -2.]),
                      np.array([[1., 1.], [1., -1.]]),
                      np.array([-np.inf, -0.1]), np.array([1., 0.1]),
                      iteration_limit=1)
    assert not result.success and result.solution is None
    assert result.status == "iteration_limit" and result.exit_flag == -4
    assert result.iterations == 1


def test_zero_nullspace_checks_particular_feasibility():
    task = decompose(np.eye(2), np.array([0.01, -0.02]))
    assert task.nullity == 0 and task.consistent
    result = solve_qp(np.empty((0, 0)), np.empty(0), task.Z,
                      np.array([-0.03, -0.03]) - task.particular,
                      np.array([0.03, 0.03]) - task.particular)
    assert result.success and result.solution.shape == (0,) and result.iterations == 0
    failed = solve_qp(np.empty((0, 0)), np.empty(0), np.empty((1, 0)),
                      np.array([0.01]), np.array([0.02]))
    assert not failed.success and failed.solution is None
    assert failed.status == "infeasible_zero_dimension"


def test_singular_hessian_requires_explicit_regularization():
    args = (np.zeros(1), np.empty((0, 1)), np.empty(0), np.empty(0))
    with pytest.raises(ValueError, match="显式正则"):
        solve_qp(np.zeros((1, 1)), *args)
    solved = solve_qp(np.eye(1) * 1e-5, *args)
    assert solved.success


def test_equality_and_unconstrained_qp():
    result = solve_qp(np.eye(2), np.array([-1., -2.]), np.array([[1., 1.]]),
                      np.array([0.5]), np.array([0.5]))
    assert result.success
    np.testing.assert_allclose(result.solution, [-0.25, 0.75], atol=1e-8)
    free = solve_qp(np.eye(2), np.array([-1., -2.]), np.empty((0, 2)), np.empty(0), np.empty(0))
    assert free.success
    np.testing.assert_allclose(free.solution, [1., 2.], atol=1e-8)


@pytest.mark.parametrize("lo,hi,status", [(np.array([2.]), np.array([1.]), "infeasible_bounds"), (np.array([1.]), np.array([2.]), "infeasible_zero_row")])
def test_invalid_bounds_and_zero_rows_are_not_softened(lo, hi, status):
    result = solve_qp(np.eye(1), np.zeros(1), np.zeros((1, 1)), lo, hi)
    assert not result.success and result.status == status and result.solution is None


def test_qp_rejects_nonfinite_and_asymmetric_inputs():
    with pytest.raises(ValueError, match="有限"):
        solve_qp(np.eye(1), np.array([np.nan]), np.empty((0, 1)), np.empty(0), np.empty(0))
    with pytest.raises(ValueError, match="对称"):
        solve_qp(np.array([[1., 1.], [0., 1.]]), np.zeros(2), np.empty((0, 2)), np.empty(0), np.empty(0))
