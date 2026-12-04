"""使用现有 cuRobo GPU 模型计算同一残差约定下的完整任务 Jacobian。"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from roban_motion.backend import CuroboBackend


def quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """计算可广播的 wxyz Hamilton 乘积，不改变输入四元数。"""
    scalar = left[..., :1] * right[..., :1] - (left[..., 1:] * right[..., 1:]).sum(
        dim=-1, keepdim=True
    )
    vector = (
        left[..., :1] * right[..., 1:]
        + right[..., :1] * left[..., 1:]
        + torch.linalg.cross(left[..., 1:], right[..., 1:], dim=-1)
    )
    return torch.cat((scalar, vector), dim=-1)


def so3_quaternion_residual(
    actual: torch.Tensor, desired: torch.Tensor
) -> torch.Tensor:
    """返回世界坐标最短旋转向量 log(actual·desired⁻¹)，近零处保留有限导数。"""
    actual, desired = torch.broadcast_tensors(actual, desired)
    actual = torch.nn.functional.normalize(actual, dim=-1)
    desired = torch.nn.functional.normalize(desired, dim=-1)
    inverse = torch.cat((desired[..., :1], -desired[..., 1:]), dim=-1)
    relative = quaternion_multiply(actual, inverse)
    relative = torch.where(relative[..., :1] < 0, -relative, relative)
    vector, scalar = relative[..., 1:], relative[..., :1]
    squared = vector.square().sum(dim=-1, keepdim=True)
    # 两个分支均需有限，否则 torch.where 的反传仍可能产生 0×NaN。
    safe_norm = squared.clamp_min(1e-12).sqrt()
    general = 2 * torch.atan2(safe_norm, scalar) / safe_norm
    # 单位四元数满足 2 asin(s)/s = 2 + s²/3 + 3s⁴/20 + O(s⁶)。
    series = 2 + squared / 3 + 3 * squared.square() / 20
    scale = torch.where(squared < 1e-8, series, general)
    return vector * scale


def pose_residual(
    actual_position: torch.Tensor,
    actual_quaternion: torch.Tensor,
    desired_position: torch.Tensor,
    desired_quaternion: torch.Tensor,
) -> torch.Tensor:
    """位置采用 actual−desired，姿态采用同一世界坐标 SO(3) 残差。"""
    return torch.cat(
        (
            actual_position - desired_position,
            so3_quaternion_residual(actual_quaternion, desired_quaternion),
        ),
        dim=-1,
    )


@dataclass
class TaskEvaluation:
    """面向 CPU QP 的独立结果副本；无 Jacobian 查询时对应字段为 None。"""

    foot_residual: np.ndarray
    foot_jacobian: np.ndarray | None
    com: np.ndarray
    com_jacobian: np.ndarray | None
    root_residual: np.ndarray
    root_jacobian: np.ndarray | None
    foot_position: np.ndarray
    foot_quaternion: np.ndarray
    root_position: np.ndarray
    root_quaternion: np.ndarray
    timings: dict[str, float]


class GPUKinematicsTasks:
    """在实际 27 DoF 模型上构造足、质心、胸根任务，不创建另一套质量模型。"""

    residual_size = 21

    def __init__(self, backend: CuroboBackend, *, reuse_inputs=False):
        if not backend.floating or len(backend.joint_names) != 27:
            raise ValueError("M3.2 任务必须使用完整 27 DoF 浮动根模型")
        if backend.nominal.device.type != "cuda":
            raise RuntimeError("任务运动学必须使用 cuRobo CUDA 模型")
        self.backend = backend
        self.reuse_inputs = reuse_inputs
        self._cached_targets = None
        self._cached_target_key = None
        self.device = backend.nominal.device
        self.joint_names = tuple(backend.joint_names)
        self.root_indices = np.array(
            [self.joint_names.index(name) for name in backend.virtual_names], dtype=int
        )

    def _synchronize(self) -> None:
        """同步实际设备，把内核执行与 CPU/GPU 传输计入相应阶段。"""
        torch.cuda.synchronize(self.device)

    def _tensor(self, value, shape, name):
        tensor = torch.as_tensor(value, device=self.device, dtype=torch.float32)
        if tensor.shape != shape or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} 必须是形状 {shape} 的有限数组")
        if "quaternion" in name and bool((tensor.norm(dim=-1) < 1e-10).any()):
            raise ValueError(f"{name} 不得包含零四元数")
        return tensor.detach().clone()

    def _inputs(
        self, q, foot_target_position, foot_target_quaternion,
        root_target_position, root_target_quaternion,
    ):
        if self.reuse_inputs:
            # CPU 上检查有限值，避免每个目标张量的 Python bool 触发设备同步。
            values = (q, foot_target_position, foot_target_quaternion,
                      root_target_position, root_target_quaternion)
            shapes = ((27,), (2, 3), (2, 4), (3,), (4,))
            arrays = tuple(np.asarray(value, dtype=np.float32) for value in values)
            for index, (array, shape) in enumerate(zip(arrays, shapes, strict=True)):
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"运动学输入 {index} 必须为有限的 {shape} 数组")
                if index in (2, 4) and np.any(np.linalg.norm(array, axis=-1) < 1e-10):
                    raise ValueError("目标四元数不得为零")
            key = tuple(array.tobytes() for array in arrays[1:])
            if key != self._cached_target_key:
                packed = np.concatenate([array.ravel() for array in arrays[1:]])
                tensor = torch.as_tensor(packed, device=self.device)
                self._cached_targets = tuple(part.reshape(shape) for part, shape in
                                             zip(tensor.split((6, 8, 3, 4)), shapes[1:], strict=True))
                self._cached_target_key = key
            return (torch.as_tensor(arrays[0], device=self.device), *self._cached_targets)
        return (
            self._tensor(q, (27,), "q"),
            self._tensor(foot_target_position, (2, 3), "foot_target_position"),
            self._tensor(foot_target_quaternion, (2, 4), "foot_target_quaternion"),
            self._tensor(root_target_position, (3,), "root_target_position"),
            self._tensor(root_target_quaternion, (4,), "root_target_quaternion"),
        )

    def _residuals(self, q_batch, targets):
        """单次 GPU FK 同时计算整批残差，足目标位置指原 link 原点。"""
        state = self.backend.fk(q_batch)
        count = len(q_batch)
        foot_positions, foot_quaternions = [], []
        for name in self.backend.model.feet:
            pose = state.tool_poses.get_link_pose(name)
            foot_positions.append(pose.position.reshape(count, 3))
            foot_quaternions.append(pose.quaternion.reshape(count, 4))
        feet = torch.stack(foot_positions, dim=1)
        feet_quaternion = torch.stack(foot_quaternions, dim=1)
        root_pose = state.tool_poses.get_link_pose(self.backend.model.base)
        root = root_pose.position.reshape(count, 3)
        root_quaternion = root_pose.quaternion.reshape(count, 4)
        com = state.robot_com.reshape(count, -1, 4)[:, 0, :3]
        foot_target, foot_orientation, root_target, root_orientation = targets
        foot_error = pose_residual(
            feet, feet_quaternion, foot_target, foot_orientation
        ).reshape(count, 12)
        root_error = pose_residual(root, root_quaternion, root_target, root_orientation)
        values = torch.cat((foot_error, com, root_error), dim=-1)
        return values, (feet, feet_quaternion, root, root_quaternion)

    def evaluate(
        self, q, foot_target_position, foot_target_quaternion,
        root_target_position, root_target_quaternion, jacobians=True,
    ) -> TaskEvaluation:
        """返回实际 FK 与同残差 Jacobian，所有 6 个虚拟根自由度均参与反传。"""
        self._synchronize()
        total_start = perf_counter()
        inputs = self._inputs(
            q, foot_target_position, foot_target_quaternion,
            root_target_position, root_target_quaternion,
        )
        count = self.residual_size if jacobians else 1
        variables = inputs[0][None].expand(count, -1).contiguous().clone()
        variables.requires_grad_(bool(jacobians))
        self._synchronize()
        input_s = perf_counter() - total_start
        start = perf_counter()
        with torch.set_grad_enabled(bool(jacobians)):
            values, poses = self._residuals(variables, inputs[1:])
            self._synchronize()
            fk_com_s = perf_counter() - start
            start = perf_counter()
            if jacobians:
                # 各批配置相同但变量互相独立：对角和的一次 VJP 恰好给出全部 21 行。
                # 不使用 vmap，以兼容当前 cuRobo 自定义 CUDA autograd Function。
                derivative = torch.autograd.grad(values.diagonal().sum(), variables)[0]
            else:
                derivative = None
            self._synchronize()
            jacobian_s = perf_counter() - start
        start = perf_counter()
        residual = values[0].detach().cpu().numpy().copy()
        pose_arrays = [value[0].detach().cpu().numpy().copy() for value in poses]
        jacobian = None if derivative is None else derivative.detach().cpu().numpy().copy()
        self._synchronize()
        transfer_s = perf_counter() - start
        timings = dict(
            input_transfer_s=input_s,
            fk_com_s=fk_com_s,
            jacobian_s=jacobian_s,
            output_transfer_s=transfer_s,
            total_s=perf_counter() - total_start,
        )
        return TaskEvaluation(
            residual[:12], None if jacobian is None else jacobian[:12],
            residual[12:15], None if jacobian is None else jacobian[12:15],
            residual[15:], None if jacobian is None else jacobian[15:],
            *pose_arrays, timings,
        )

    def validate_jacobians(
        self, q, foot_target_position, foot_target_quaternion,
        root_target_position, root_target_quaternion, eps=1e-3,
    ) -> dict:
        """使用同一 GPU 模型检查全部 27 列中心差分，包含六个虚拟根列。"""
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("Jacobian 中心差分步长必须为正有限数")
        total_start = perf_counter()
        evaluation = self.evaluate(
            q, foot_target_position, foot_target_quaternion,
            root_target_position, root_target_quaternion,
        )
        analytical = np.concatenate(
            (evaluation.foot_jacobian, evaluation.com_jacobian, evaluation.root_jacobian),
            axis=0,
        )
        inputs = self._inputs(
            q, foot_target_position, foot_target_quaternion,
            root_target_position, root_target_quaternion,
        )
        perturbations = torch.eye(27, device=self.device, dtype=torch.float32) * eps
        samples = torch.cat((inputs[0][None] + perturbations, inputs[0][None] - perturbations))
        with torch.no_grad():
            values, _ = self._residuals(samples, inputs[1:])
            # 实际 float32 输入间隔用于分母，消除 root_z≈0.77 时的量化误差。
            denominator = (samples[:27] - samples[27:]).diagonal()
            finite_difference = ((values[:27] - values[27:]) / denominator[:, None]).T
        difference = finite_difference.detach().cpu().numpy().copy()
        self._synchronize()
        error = np.abs(analytical - difference)
        return dict(
            joint_names=np.array(self.joint_names),
            root_indices=self.root_indices.copy(),
            eps=float(eps),
            analytical=analytical,
            finite_difference=difference,
            absolute_error=error,
            maximum_error=float(error.max()),
            foot_maximum_error=float(error[:12].max()),
            com_maximum_error=float(error[12:15].max()),
            root_task_maximum_error=float(error[15:].max()),
            root_columns_maximum_error=float(error[:, self.root_indices].max()),
            per_column_maximum_error=error.max(axis=0),
            total_s=perf_counter() - total_start,
            evaluation_timings=evaluation.timings,
        )


def validate_jacobians(tasks: GPUKinematicsTasks, *args, **kwargs) -> dict:
    """提供不绑定调用风格的检查入口，计算仍全部交给同一 GPU 任务对象。"""
    return tasks.validate_jacobians(*args, **kwargs)
