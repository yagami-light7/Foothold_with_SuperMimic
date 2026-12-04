"""覆盖坐标转换、具名映射和独立参考，避免仅验证程序能启动。"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.robot import RobanModel, converted_urdf


@pytest.fixture(scope="module")
def model() -> RobanModel:
    """使用原始 Roban 资产，不依赖 TCRS 的带哈希适配器。"""
    return RobanModel()


def test_named_contract_and_standing(model: RobanModel) -> None:
    """确认驱动顺序与执行器顺序不同，站姿脚底高度来自几何。"""
    assert model.joint_names[0] == "waist_yaw_joint"
    assert model.mj.joint(model.mj.actuator_trnid[0, 0]).name == "leg_l1_joint"
    assert model.standing_height == pytest.approx(0.76965, abs=1e-7)
    assert model.mass == pytest.approx(40.69992436, abs=1e-7)
    assert model.pelvis != model.base
    with pytest.raises(ValueError, match="21"):
        model.reference(np.zeros(20))


@pytest.mark.parametrize("floating", [False, True])
def test_axis_conversion_against_mujoco(
    model: RobanModel, tmp_path: Path, floating: bool
) -> None:
    """用独立 yourdfpy 计算转换树，在非零关节和根姿态下对照原 MJCF。"""
    import yourdfpy

    path = tmp_path / "converted.urdf"
    virtual = converted_urdf(model, path, floating)
    urdf = yourdfpy.URDF.load(path, load_meshes=False, build_scene_graph=True)
    q = np.linspace(-0.03, 0.05, 21)
    values = dict(zip(model.joint_names, q))
    translation = np.zeros(3)
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    if floating:
        translation = np.array([0.08, -0.03, 0.82])
        angles = [0.03, -0.04, 0.12]
        values.update(
            dict(zip(virtual, [*translation, angles[2], angles[1], angles[0]]))
        )
        quaternion = Rotation.from_euler("xyz", angles).as_quat()[[3, 0, 1, 2]]
    urdf.update_cfg(values)
    reference = model.reference(q, translation, quaternion)
    for name in model.links:
        transform = urdf.get_transform(name)
        bid = model.mj.body(model.body_names[name]).id
        np.testing.assert_allclose(transform[:3, 3], reference.xpos[bid], atol=2e-6)
        np.testing.assert_allclose(
            transform[:3, :3], reference.xmat[bid].reshape(3, 3), atol=2e-6
        )
    tree = ET.parse(path)
    for joint in tree.findall("joint"):
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            assert np.count_nonzero(axis) == 1
    assert path.exists()


def test_independent_mass_weighted_com(model: RobanModel) -> None:
    """URDF 惯性原点的质量加权结果与原 MJCF 的 subtree_com 相符。"""
    q = np.linspace(-0.03, 0.05, 21)
    data = model.reference(q)
    poses = {
        name: (
            data.xpos[model.mj.body(model.body_names[name]).id],
            data.xquat[model.mj.body(model.body_names[name]).id],
        )
        for name in model.links
    }
    np.testing.assert_allclose(
        model.weighted_com(poses),
        data.subtree_com[model.mj.body(model.base).id],
        atol=2e-6,
    )


def test_reject_duplicate_or_disconnected_tree(model: RobanModel) -> None:
    """错误树必须在进入 GPU 优化前被拒绝。"""
    tree = ET.fromstring(ET.tostring(model.tree.getroot()))
    tree.append(ET.fromstring(ET.tostring(tree.find("joint"))))
    old = model.tree
    try:
        model.tree = ET.ElementTree(tree)
        with pytest.raises(ValueError, match="重复"):
            model.validate()
    finally:
        model.tree = old
