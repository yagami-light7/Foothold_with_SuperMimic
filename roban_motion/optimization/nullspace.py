"""用秩揭示 SVD 消去线性足位姿等式，不采用阻尼近似投影。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FootDecomposition:
    """保存最小范数特解、正交零空间及线性等式的一致性诊断。"""

    particular: np.ndarray
    Z: np.ndarray
    singular_values: np.ndarray
    rank: int
    threshold: float
    condition_number: float
    particular_residual: float
    nullspace_residual: float
    residual: np.ndarray
    consistency_tolerance: float
    consistent: bool

    @property
    def nullity(self) -> int:
        """返回剩余优化维数；足 Jacobian 的行数不等于实际秩。"""
        return self.Z.shape[1]


def decompose(
    J: np.ndarray,
    e: np.ndarray,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> FootDecomposition:
    """求解 ``J Δq = -e`` 并返回数值零空间。

    奇异值保留条件为 ``s > max(atol, rtol * s_max)``，不会通过阻尼
    把非零小奇异值变成看似精确的投影。特解一致性要求
    ``||J Δq_p + e||₂ <= atol + rtol * ||e||₂``；若舍弃方向无法修复
    给定残差，仍返回诊断，但 ``consistent`` 为假，调用方必须拒绝该步。
    条件数仅针对保留的非零奇异值；秩为零时记为无穷大。
    """
    matrix = np.asarray(J, dtype=np.float64)
    error = np.asarray(e, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("足 Jacobian 必须是二维矩阵")
    if error.shape != (matrix.shape[0],):
        raise ValueError("足残差长度必须等于 Jacobian 行数")
    if not np.isfinite(matrix).all() or not np.isfinite(error).all():
        raise ValueError("足 Jacobian 和残差必须是有限数值")
    if not np.isfinite([rtol, atol]).all() or rtol < 0 or atol < 0:
        raise ValueError("SVD 相对及绝对阈值必须有限且非负")

    # 必须保留完整右奇异向量，宽矩阵的额外列才是所需的零空间。
    U, singular_values, Vh = np.linalg.svd(matrix, full_matrices=True)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    threshold = max(float(atol), float(rtol) * largest)
    rank = int(np.count_nonzero(singular_values > threshold))
    if rank:
        particular = -Vh[:rank].T @ ((U[:, :rank].T @ error) / singular_values[:rank])
        condition = largest / float(singular_values[rank - 1])
    else:
        particular = np.zeros(matrix.shape[1], dtype=np.float64)
        condition = float("inf")
    Z = Vh[rank:].T.copy()
    residual = matrix @ particular + error
    particular_residual = float(np.linalg.norm(residual))
    nullspace_residual = float(np.linalg.norm(matrix @ Z, ord="fro"))
    consistency_tolerance = float(atol + rtol * np.linalg.norm(error))
    return FootDecomposition(
        particular=particular,
        Z=Z,
        singular_values=singular_values,
        rank=rank,
        threshold=threshold,
        condition_number=float(condition),
        particular_residual=particular_residual,
        nullspace_residual=nullspace_residual,
        residual=residual,
        consistency_tolerance=consistency_tolerance,
        consistent=particular_residual <= consistency_tolerance,
    )
