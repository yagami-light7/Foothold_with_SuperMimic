"""DAQP 稠密凸 QP 后端，保留真实线性约束与求解失败状态。"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QPResult:
    """只在解通过独立线性可行性检查时暴露可接受的解向量。"""

    solution: np.ndarray | None
    status: str
    success: bool
    iterations: int
    objective: float
    primal_residual: float
    solve_time_s: float
    exit_flag: int | None
    backend_info: dict[str, Any] = field(default_factory=dict)


def _violation(A, lower, upper, candidate):
    """计算原始双边不等式的最大违反量，不裁剪候选解。"""
    value = A @ candidate
    return float(max(0.0, np.max(lower - value, initial=-np.inf),
                     np.max(value - upper, initial=-np.inf)))


def solve_qp(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    primal_tolerance: float = 1e-8,
    iteration_limit: int = 1000,
) -> QPResult:
    """最小化 ``0.5 zᵀHz + gᵀz``，约束为 ``lower <= Az <= upper``。

    调用方必须显式提供对称正定的 H；本层不会暗中正则、软化约束或
    对结果做逐元素裁剪。允许无界的一侧使用无穷大，禁止 NaN。
    DAQP 的真实退出码和 C 层统计保存在返回值中；仅将退出码 1
    （最优）且通过原始线性约束检查的有限解判为成功。
    """
    hessian = np.asarray(H, dtype=np.float64)
    gradient = np.asarray(g, dtype=np.float64)
    matrix = np.asarray(A, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if gradient.ndim != 1:
        raise ValueError("QP 线性目标必须是一维向量")
    n = gradient.size
    if hessian.shape != (n, n) or matrix.ndim != 2 or matrix.shape[1] != n:
        raise ValueError("QP Hessian、梯度与约束矩阵维数不一致")
    if lo.shape != (matrix.shape[0],) or hi.shape != lo.shape:
        raise ValueError("QP 上下界长度必须等于约束矩阵行数")
    if not all(np.isfinite(v).all() for v in (hessian, gradient, matrix)):
        raise ValueError("QP Hessian、梯度与约束矩阵必须有限")
    if np.isnan(lo).any() or np.isnan(hi).any():
        raise ValueError("QP 上下界不可包含 NaN")
    if not np.isfinite(primal_tolerance) or primal_tolerance <= 0:
        raise ValueError("QP 可行性容差必须有限且为正")
    if not isinstance(iteration_limit, (int, np.integer)) or iteration_limit <= 0:
        raise ValueError("QP 迭代预算必须为正整数")
    if not np.allclose(hessian, hessian.T, rtol=1e-12, atol=1e-14):
        raise ValueError("QP Hessian 必须对称")
    if n:
        try:
            np.linalg.cholesky(hessian)
        except np.linalg.LinAlgError as exc:
            raise ValueError("QP Hessian 必须由调用方显式正则为正定矩阵") from exc

    # 无法满足的界限直接拒绝，不能让后端将其误当作宽松或软约束。
    if np.any(lo > hi) or np.isposinf(lo).any() or np.isneginf(hi).any():
        return QPResult(None, "infeasible_bounds", False, 0, float("nan"),
                        float("inf"), 0.0, None,
                        {"backend": "daqp", "solver_called": False})
    if not n:
        candidate = np.empty(0, dtype=np.float64)
        residual = _violation(matrix, lo, hi, candidate)
        feasible = residual <= primal_tolerance
        return QPResult(candidate if feasible else None,
                        "optimal_zero_dimension" if feasible else "infeasible_zero_dimension",
                        feasible, 0, 0.0, residual, 0.0, None,
                        {"backend": "zero_dimension_check", "solver_called": False})

    # 零行约束也可能不可行；保留原始系统检查，后端只接收有信息的行。
    zero_row = np.all(matrix == 0.0, axis=1)
    if np.any(zero_row & ((lo > primal_tolerance) | (hi < -primal_tolerance))):
        return QPResult(None, "infeasible_zero_row", False, 0, float("nan"),
                        float("inf"), 0.0, None,
                        {"backend": "daqp", "solver_called": False})
    keep = ~zero_row & ~(np.isneginf(lo) & np.isposinf(hi))
    backend_A = np.ascontiguousarray(matrix[keep])
    backend_lo = np.ascontiguousarray(lo[keep])
    backend_hi = np.ascontiguousarray(hi[keep])
    # DAQP 的 5 表示严格等式；其余均为硬不等式，不启用软约束位。
    sense = np.where(backend_lo == backend_hi, 5, 0).astype(np.int32)
    import daqp

    started = perf_counter()
    try:
        candidate, backend_objective, exit_flag, info = daqp.solve(
            np.ascontiguousarray(hessian), np.ascontiguousarray(gradient),
            backend_A, backend_hi, backend_lo, sense,
            primal_tol=primal_tolerance, dual_tol=primal_tolerance,
            iter_limit=int(iteration_limit), eps_prox=0.0,
        )
    except Exception as exc:
        elapsed = perf_counter() - started
        return QPResult(None, "solver_error", False, 0, float("nan"),
                        float("inf"), elapsed, None,
                        {"backend": "daqp", "solver_called": True,
                         "error": f"{type(exc).__name__}: {exc}"})
    elapsed = perf_counter() - started
    backend_info = dict(info)
    backend_info.update(backend="daqp", solver_called=True,
                        backend_objective=float(backend_objective))
    exit_flag = int(exit_flag)
    iterations = int(info.get("iterations", 0))
    candidate = np.asarray(candidate, dtype=np.float64)
    finite = candidate.shape == (n,) and np.isfinite(candidate).all()
    residual = _violation(matrix, lo, hi, candidate) if finite else float("inf")
    objective = float(0.5 * candidate @ hessian @ candidate + gradient @ candidate) if finite else float("nan")
    success = exit_flag == 1 and finite and residual <= primal_tolerance
    if success:
        status = "optimal"
    elif exit_flag == -1:
        status = "infeasible"
    elif exit_flag == -4:
        # 当前 DAQP 0.8.5 的迭代预算耗尽码，原始码仍单独保存。
        status = "iteration_limit"
    elif exit_flag != 1:
        # 保留未知失败码原值，避免把不同数值失败笼统伪装成不可行。
        status = f"backend_exit_{exit_flag}"
    else:
        status = "invalid_backend_solution"
    return QPResult(candidate.copy() if success else None, status, success,
                    iterations, objective, residual, elapsed, exit_flag, backend_info)
