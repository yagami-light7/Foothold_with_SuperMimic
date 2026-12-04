"""只读加载 Roban 资产，并提供独立的 MuJoCo 参考。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RobanModel:
    """保存具名关节、物理 link、惯性及原始模型；不修改外部资产。"""

    def __init__(self, config: Path | None = None, asset_root: Path | None = None):
        config = config or PROJECT_ROOT / "configs/roban.yaml"
        self.settings = yaml.safe_load(config.read_text())
        self.asset_root = (
            asset_root or PROJECT_ROOT / self.settings["asset_root"]
        ).resolve()
        self.urdf = self.asset_root / self.settings["urdf"]
        self.mjcf = self.asset_root / self.settings["mjcf"]
        self.tree = ET.parse(self.urdf)
        root = self.tree.getroot()
        self.links = {link.get("name"): link for link in root.findall("link")}
        self.joints = [j for j in root.findall("joint") if j.get("type") != "fixed"]
        self.joint_names = [j.get("name") for j in self.joints]
        self.limits = np.array(
            [
                [float(j.find("limit").get(k)) for k in ("lower", "upper")]
                for j in self.joints
            ]
        )
        self.velocity_limits = np.array(
            [float(j.find("limit").get("velocity")) for j in self.joints]
        )
        self.base = self.settings["base_link"]
        self.feet = [self.settings["left_foot"], self.settings["right_foot"]]
        self.pelvis = self.settings["pelvis"]
        self.body_names = {
            name: self.settings.get("mjcf_link_aliases", {}).get(name, name)
            for name in self.links
        }
        self.nominal = np.array(
            [
                self.settings["standing_joint_positions"].get(n, 0.0)
                for n in self.joint_names
            ]
        )
        self.mj = mujoco.MjModel.from_xml_path(str(self.mjcf))
        self.joint_ids = np.array([self.mj.joint(n).id for n in self.joint_names])
        self.qpos_indices = self.mj.jnt_qposadr[self.joint_ids]
        self.validate()
        # 将零关节站姿落到原始脚底几何的最低点，而非使用 scene 中的悬空高度。
        data = self.reference(self.nominal)
        lowest = []
        for foot in self.feet:
            bid = self.mj.body(foot).id
            for gid in np.flatnonzero(self.mj.geom_bodyid == bid):
                if not (self.mj.geom_contype[gid] or self.mj.geom_conaffinity[gid]):
                    continue
                kind = self.mj.geom_type[gid]
                if kind == mujoco.mjtGeom.mjGEOM_BOX:
                    height = (
                        np.abs(data.geom_xmat[gid].reshape(3, 3)[2])
                        @ self.mj.geom_size[gid]
                    )
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    axis_z = data.geom_xmat[gid].reshape(3, 3)[2, 2]
                    radius, half = self.mj.geom_size[gid, :2]
                    height = radius * np.sqrt(max(0.0, 1.0 - axis_z**2)) + half * abs(
                        axis_z
                    )
                else:
                    raise ValueError("脚底包含未处理的碰撞几何")
                lowest.append(data.geom_xpos[gid, 2] - height)
        self.standing_height = -float(min(lowest))

    def validate(self) -> None:
        """检查模型树、轴、质量、惯性和跨模型具名关节契约。"""
        root = self.tree.getroot()
        joints = root.findall("joint")
        names = [j.get("name") for j in joints]
        children = [j.find("child").get("link") for j in joints]
        if len(names) != len(set(names)) or len(children) != len(set(children)):
            raise ValueError("模型存在重复关节或多父 link")
        roots = set(self.links) - set(children)
        if roots != {self.base}:
            raise ValueError(f"根 link 不一致：{roots}")
        reached = {self.base}
        for _ in self.links:
            reached.update(
                j.find("child").get("link")
                for j in joints
                if j.find("parent").get("link") in reached
            )
        if reached != set(self.links) or len(joints) != len(self.links) - 1:
            raise ValueError("模型不是连通无环树")
        if (
            len(self.joints) != 21
            or self.mj.nq != 28
            or self.mj.nv != 27
            or self.mj.nu != 21
        ):
            raise ValueError("Roban 驱动关节或浮动基座维数不符")
        mj_names = [self.mj.joint(i).name for i in range(1, self.mj.njnt)]
        if set(mj_names) != set(self.joint_names):
            raise ValueError("URDF/MJCF 关节名称集合不符")
        if not np.allclose(self.limits, self.mj.jnt_range[self.joint_ids], atol=1e-7):
            raise ValueError("URDF/MJCF 关节限位不符")
        if np.any(self.nominal < self.limits[:, 0]) or np.any(
            self.nominal > self.limits[:, 1]
        ):
            raise ValueError("站姿超出关节限位")
        for j in self.joints:
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            if j.get("type") != "revolute" or not np.isclose(
                np.linalg.norm(axis), 1, atol=1e-5
            ):
                raise ValueError(f"不支持的关节/轴：{j.get('name')}")
        for name, link in self.links.items():
            inertial = link.find("inertial")
            if inertial is None or float(inertial.find("mass").get("value")) <= 0:
                raise ValueError(f"物理 link 缺少正质量：{name}")
            i = inertial.find("inertia")
            matrix = np.array(
                [
                    [float(i.get("i" + a + b, i.get("i" + b + a))) for b in "xyz"]
                    for a in "xyz"
                ]
            )
            if np.linalg.eigvalsh(matrix).min() < -1e-10:
                raise ValueError(f"惯性矩阵不是半正定：{name}")
        for mesh in root.iter("mesh"):
            if not (self.urdf.parent / mesh.get("filename")).is_file():
                raise FileNotFoundError(mesh.get("filename"))

    @property
    def mass(self) -> float:
        """原始 URDF 总质量，单位 kg。"""
        return sum(
            float(link.find("inertial/mass").get("value"))
            for link in self.links.values()
        )

    def reference(
        self,
        q: np.ndarray,
        translation: np.ndarray | None = None,
        quaternion: np.ndarray | None = None,
    ) -> mujoco.MjData:
        """在原 MJCF 上计算参考位姿和质心，四元数采用 wxyz。"""
        q = np.asarray(q)
        if q.shape != (21,) or not np.isfinite(q).all():
            raise ValueError("参考关节向量必须为 21 个有限数")
        data = mujoco.MjData(self.mj)
        data.qpos[:3] = np.zeros(3) if translation is None else translation
        data.qpos[3:7] = [1, 0, 0, 0] if quaternion is None else quaternion
        data.qpos[self.qpos_indices] = q
        mujoco.mj_forward(self.mj, data)
        return data

    def weighted_com(
        self, poses: dict[str, tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        """用独立的 URDF 惯性原点与 link 位姿计算 Σmᵢpᵢ/Σmᵢ。"""
        weighted = np.zeros(3)
        for name, link in self.links.items():
            inertial = link.find("inertial")
            origin = inertial.find("origin")
            local = (
                np.zeros(3)
                if origin is None
                else np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            )
            pos, quat = poses[name]
            rotation = Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])
            weighted += float(inertial.find("mass").get("value")) * (
                pos + rotation.apply(local)
            )
        return weighted / self.mass


def converted_urdf(model: RobanModel, path: Path, floating: bool = False) -> list[str]:
    """等价展开斜轴；可选添加世界根的六个有界标量关节。"""
    root = ET.fromstring(ET.tostring(model.tree.getroot()))
    # 临时文件改变位置后，网格路径必须仍指向原资产。
    for mesh in root.iter("mesh"):
        mesh.set("filename", str((model.urdf.parent / mesh.get("filename")).resolve()))
    # 原 URDF 含非标准 capsule；此临时模型仅供运动学使用，碰撞球必须另行标定。
    for link in root.findall("link"):
        for collision in list(link.findall("collision")):
            link.remove(collision)

    def helper(name: str) -> None:
        link = ET.SubElement(root, "link", name=name)
        inertia = ET.SubElement(link, "inertial")
        ET.SubElement(inertia, "mass", value="1e-12")
        ET.SubElement(
            inertia,
            "inertia",
            ixx="1e-12",
            iyy="1e-12",
            izz="1e-12",
            ixy="0",
            ixz="0",
            iyz="0",
        )

    for j in list(root.findall("joint")):
        if j.get("type") == "fixed":
            continue
        axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        if np.count_nonzero(np.abs(axis) > 1e-6) == 1:
            continue
        axis /= np.linalg.norm(axis)
        rotation, _ = Rotation.align_vectors(axis[None], np.array([[0.0, 0.0, 1.0]]))
        child = j.find("child").get("link")
        carrier = f"{j.get('name')}_axis_frame"
        helper(carrier)
        origin = j.find("origin")
        if origin is None:
            origin = ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
        old = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        )
        origin.set("rpy", " ".join(map(str, (old * rotation).as_euler("xyz"))))
        j.find("axis").set("xyz", "0 0 1")
        j.find("child").set("link", carrier)
        fixed = ET.SubElement(root, "joint", name=f"{carrier}_restore", type="fixed")
        ET.SubElement(fixed, "parent", link=carrier)
        ET.SubElement(fixed, "child", link=child)
        ET.SubElement(
            fixed,
            "origin",
            xyz="0 0 0",
            rpy=" ".join(map(str, rotation.inv().as_euler("xyz"))),
        )

    virtual_names = []
    if floating:
        helper("world")
        parent = "world"
        # T_world_chest = Tx Ty Tz Rz(yaw) Ry(pitch) Rx(roll)，仅作局部运动学参数化。
        for index, (suffix, kind, axis, limit) in enumerate(
            [
                ("x", "prismatic", "1 0 0", 2.0),
                ("y", "prismatic", "0 1 0", 2.0),
                ("z", "prismatic", "0 0 1", 2.0),
                ("yaw", "revolute", "0 0 1", 3.14),
                ("pitch", "revolute", "0 1 0", 0.6),
                ("roll", "revolute", "1 0 0", 0.6),
            ]
        ):
            child = model.base if index == 5 else f"root_{suffix}_frame"
            if child != model.base:
                helper(child)
            name = f"root_{suffix}"
            virtual_names.append(name)
            joint = ET.SubElement(root, "joint", name=name, type=kind)
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "axis", xyz=axis)
            ET.SubElement(
                joint,
                "limit",
                lower=str(-limit),
                upper=str(limit),
                velocity="10",
                effort="1000",
            )
            parent = child
    ET.ElementTree(root).write(path, encoding="unicode")
    return virtual_names
