"""姿态残差的 CPU 数学测试；完整机器人 Jacobian 另用实际 CUDA 模型检查。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from roban_motion.optimization.task_jacobians import (
    GPUKinematicsTasks,
    pose_residual,
    quaternion_multiply,
    so3_quaternion_residual,
)


def _wxyz(rotation):
    """仅在测试中转换 SciPy 的 xyzw 顺序。"""
    return torch.tensor(rotation.as_quat()[..., [3, 0, 1, 2]], dtype=torch.float64)


def test_quaternion_product_matches_noncommuting_rotations():
    left = Rotation.from_euler("xyz", [0.2, -0.4, 0.3])
    right = Rotation.from_euler("zyx", [-0.5, 0.1, 0.6])
    result = quaternion_multiply(_wxyz(left), _wxyz(right))
    expected = _wxyz(left * right)
    assert min((result - expected).norm(), (result + expected).norm()) < 1e-12


def test_rotation_error_uses_world_residual_and_shortest_rotation():
    actual = Rotation.from_euler("xyz", [0.4, -0.2, 0.6])
    desired = Rotation.from_euler("xyz", [-0.3, 0.5, -0.1])
    expected = (actual * desired.inv()).as_rotvec()
    result = so3_quaternion_residual(_wxyz(actual), _wxyz(desired))
    np.testing.assert_allclose(result.numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(
        so3_quaternion_residual(-_wxyz(actual), _wxyz(desired)), expected, atol=1e-12
    )
    np.testing.assert_allclose(
        so3_quaternion_residual(_wxyz(actual), -_wxyz(desired)), expected, atol=1e-12
    )


def test_yaw_wrap_does_not_create_a_two_pi_error():
    actual = _wxyz(Rotation.from_euler("z", np.pi - 1e-4))
    desired = _wxyz(Rotation.from_euler("z", -np.pi + 1e-4))
    np.testing.assert_allclose(
        so3_quaternion_residual(actual, desired), [0, 0, -2e-4], atol=1e-12
    )


@pytest.mark.parametrize("angle", [0.0, 1e-10, 1e-5, 0.2])
def test_small_rotation_has_finite_correct_derivatives(angle):
    actual = _wxyz(Rotation.from_rotvec([angle, 0, 0])).requires_grad_(True)
    desired = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
    residual = so3_quaternion_residual(actual, desired)
    derivative = torch.autograd.functional.jacobian(
        lambda value: so3_quaternion_residual(value, desired), actual
    )
    assert torch.isfinite(derivative).all()
    np.testing.assert_allclose(residual.detach(), [angle, 0, 0], atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda value: so3_quaternion_residual(value, desired),
        (actual,), eps=1e-6, atol=2e-7, rtol=2e-6,
    )
    if angle == 0:
        np.testing.assert_allclose(derivative, np.c_[np.zeros(3), 2 * np.eye(3)], atol=1e-12)


def test_identity_error_at_nontrivial_orientation_has_finite_gradient():
    desired = _wxyz(Rotation.from_euler("xyz", [0.3, -0.4, 0.8]))
    actual = desired.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda value: so3_quaternion_residual(value, desired),
        (actual,), eps=1e-6, atol=2e-7,
    )
    np.testing.assert_allclose(so3_quaternion_residual(actual, desired).detach(), 0, atol=1e-15)


def test_pose_error_layout_and_batch_broadcast_are_consistent():
    actual_position = torch.tensor([[0.1, 0.2, 0.3], [-0.1, 0.4, 0.2]], dtype=torch.float64)
    desired_position = torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64)
    actual_orientation = _wxyz(Rotation.from_euler("z", [[0.1], [-0.2]]))
    desired_orientation = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
    error = pose_residual(
        actual_position, actual_orientation, desired_position, desired_orientation
    )
    np.testing.assert_allclose(error[:, :3], actual_position - desired_position)
    np.testing.assert_allclose(error[:, 3:], [[0, 0, 0.1], [0, 0, -0.2]], atol=1e-12)


def test_floating_root_and_real_cuda_backend_are_required():
    with pytest.raises(ValueError, match="27 DoF"):
        GPUKinematicsTasks(SimpleNamespace(floating=False, joint_names=list(range(21))))
    with pytest.raises(RuntimeError, match="CUDA"):
        GPUKinematicsTasks(SimpleNamespace(
            floating=True, joint_names=list(range(27)), nominal=torch.zeros(27)
        ))


@pytest.mark.parametrize("eps", [0, -0.1, np.inf, np.nan])
def test_invalid_finite_difference_step_is_rejected_before_device_work(eps):
    tasks = object.__new__(GPUKinematicsTasks)
    with pytest.raises(ValueError, match="步长"):
        tasks.validate_jacobians(None, None, None, None, None, eps=eps)
