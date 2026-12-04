"""初始质心适配的 CPU 契约测试，不以 CPU 结果替代正式 GPU 查询。"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.com_fk import _first_valid_configuration, _world_com


def _reference():
    """用两个具名关节检验一般映射，避免测试绑定 Roban 的原始数组次序。"""
    return SimpleNamespace(
        metadata={
            "joint_names": ["right", "left"],
            "quaternion_order": "wxyz",
            "frame": "world_Z_up_m",
        },
        joint_position=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        root_position=np.zeros((3, 3)),
        root_quaternion=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        diagnostics={"ik_success": np.array([False, True, True])},
    )


def test_first_valid_named_configuration_preserves_source():
    """跳过 IK 失败帧并按名称重排，返回副本不能改变只读源状态。"""
    reference = _reference()
    reference.joint_position.flags.writeable = False
    index, q, root, quaternion = _first_valid_configuration(reference, ["left", "right"])
    assert index == 1
    np.testing.assert_array_equal(q, [4.0, 3.0])
    q[:] = 0
    root[:] = 1
    quaternion[:] = 2
    np.testing.assert_array_equal(reference.joint_position[1], [3.0, 4.0])
    np.testing.assert_array_equal(reference.root_position[1], [0.0, 0.0, 0.0])


def test_finite_valid_state_and_mapping_are_required():
    """有限性、有效掩码及唯一关节名称必须同时成立。"""
    reference = _reference()
    reference.joint_position[1:] = np.nan
    with pytest.raises(ValueError, match="没有"):
        _first_valid_configuration(reference, ["left", "right"])
    reference.metadata["joint_names"] = ["left", "left"]
    with pytest.raises(ValueError, match="具名"):
        _first_valid_configuration(reference, ["left", "right"])


def test_world_transform_uses_wxyz_root_rotation():
    """非零根平移与旋转均需参与质心变换，不能把相对质心直接当世界位置。"""
    quaternion = Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]]
    np.testing.assert_allclose(
        _world_com([0.1, 0.0, -0.2], [1.0, 2.0, 0.8], quaternion),
        [1.0, 2.1, 0.6],
        atol=1e-12,
    )


def test_baseline_array_container_is_readable():
    """兼容既有只读 BaselineReference 数组容器而不依赖 Newton。"""
    reference = _reference()
    baseline = SimpleNamespace(
        metadata=reference.metadata,
        arrays={
            name: getattr(reference, name)
            for name in ("joint_position", "root_position", "root_quaternion")
        },
    )
    index, q, _, _ = _first_valid_configuration(baseline, ["left", "right"])
    assert index == 0
    np.testing.assert_array_equal(q, [2.0, 1.0])
