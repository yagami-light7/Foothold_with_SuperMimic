"""只读导入正式参考，并适配 Newton 的具名关节、xyzw 和根 link 接口。"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

SCENARIOS = ("S0", "S1", "S1_right", "S2", "S3", "S4", "S5", "S6", "S7")
M35_SCENARIOS = ("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E5R")
JOINT_NAMES = (
    "waist_yaw_joint",
    *(f"leg_{side}{index}_joint" for side in ("l", "r") for index in range(1, 7)),
    *(f"zarm_{side}{index}_joint" for side in ("l", "r") for index in range(1, 5)),
)


def wxyz_to_xyzw(quaternion: np.ndarray) -> np.ndarray:
    """将 M2 的 wxyz 重排为本机 Isaac Lab 3.0 的 xyzw，不改变旋转。"""
    value = np.asarray(quaternion)
    if value.shape[-1:] != (4,):
        raise ValueError("四元数末维必须为 4")
    return value[..., [1, 2, 3, 0]].copy()


def xyzw_to_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """将模拟器 xyzw 重排回 M2 wxyz。"""
    value = np.asarray(quaternion)
    if value.shape[-1:] != (4,):
        raise ValueError("四元数末维必须为 4")
    return value[..., [3, 0, 1, 2]].copy()


def _rotate_xyzw(quaternion, vector):
    """在末维旋转局部偏移；只归一化计算副本，不改变原始参考。"""
    q = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if q.shape[-1:] != (4,) or not np.isfinite(q).all() or np.any(norm < 1e-12):
        raise ValueError("旋转需要有限非零四元数")
    q = q / norm
    vector = np.asarray(vector, dtype=float)
    return vector + 2 * np.cross(
        q[..., :3], np.cross(q[..., :3], vector) + q[..., 3:] * vector
    )


def sole_from_link(
    link_position, link_quaternion, sole_offset, *, quaternion_order="xyzw"
):
    """由实际足 body/link 位姿计算 M2 sole 原点，偏移随脚姿态一起旋转。"""
    if quaternion_order not in ("xyzw", "wxyz"):
        raise ValueError("必须明确 xyzw 或 wxyz")
    q = wxyz_to_xyzw(link_quaternion) if quaternion_order == "wxyz" else link_quaternion
    return np.asarray(link_position) + _rotate_xyzw(q, sole_offset)


def link_from_sole(
    sole_position, sole_quaternion, sole_offset, *, quaternion_order="wxyz"
):
    """把 M2 sole 目标还原为原足 link 位姿；两者坐标轴一致。"""
    if quaternion_order not in ("xyzw", "wxyz"):
        raise ValueError("必须明确 xyzw 或 wxyz")
    q = wxyz_to_xyzw(sole_quaternion) if quaternion_order == "wxyz" else sole_quaternion
    return np.asarray(sole_position) - _rotate_xyzw(q, sole_offset)


class JointCoordinateAdapter:
    """按名称重排恰好 21 个驱动关节，拒绝混入六个虚拟浮根坐标。"""

    def __init__(self, sim_joint_names, reference_joint_names=JOINT_NAMES):
        self.sim_joint_names = tuple(sim_joint_names)
        self.reference_joint_names = tuple(reference_joint_names)
        for names in (self.sim_joint_names, self.reference_joint_names):
            if (
                len(names) != 21
                or len(set(names)) != 21
                or set(names) != set(JOINT_NAMES)
            ):
                raise ValueError("必须通过名称精确映射 Roban 的 21 个驱动关节")
        self.to_sim_indices = np.array(
            [self.reference_joint_names.index(name) for name in self.sim_joint_names]
        )
        self.from_sim_indices = np.argsort(self.to_sim_indices)

    def to_sim(self, values):
        """把参考顺序的位置、速度、力矩或增益变换到模拟器顺序。"""
        array = np.asarray(values)
        if array.shape[-1:] != (21,):
            raise ValueError("驱动关节数据末维必须为 21")
        return array[..., self.to_sim_indices].copy()

    def from_sim(self, values):
        """把模拟器测量值恢复为 NPZ 的具名关节顺序。"""
        array = np.asarray(values)
        if array.shape[-1:] != (21,):
            raise ValueError("驱动关节数据末维必须为 21")
        return array[..., self.from_sim_indices].copy()


class RootCoordinateAdapter:
    """显式限定胸部 base_link 为 articulation root，不混用根体 CoM。"""

    def __init__(self, articulation_root_link: str):
        if articulation_root_link != "base_link":
            raise ValueError("M2 胸根必须对应 base_link；其他根需要独立的运动学转换")
        self.articulation_root_link = articulation_root_link

    @staticmethod
    def pose_to_sim(position, quaternion):
        """传给 write_root_link_pose_to_sim_index 的世界 pose7，姿态为 xyzw。"""
        return np.concatenate((position, wxyz_to_xyzw(quaternion)), axis=-1)

    @staticmethod
    def pose_from_sim(pose):
        """读取 root_link_pose_w，并恢复 M2 世界胸根位置及 wxyz 姿态。"""
        value = np.asarray(pose)
        if value.shape[-1:] != (7,):
            raise ValueError("根位姿末维必须为 7")
        return value[..., :3].copy(), xyzw_to_wxyz(value[..., 3:])

    @staticmethod
    def velocity_to_sim(linear_velocity, angular_velocity):
        """仅供 root link 速度 API；两部分都在世界坐标，不是根体 CoM 速度。"""
        return np.concatenate((linear_velocity, angular_velocity), axis=-1)


class BaselineReference:
    """只读参考；Hermite 插值的速度是位置插值的解析导数。"""

    def __init__(self, arrays: dict[str, np.ndarray], metadata: dict, path: Path, *,
                 root_velocity=None, initial_root_angular_velocity=None):
        self.path = Path(path)
        self.metadata = metadata
        self.arrays = arrays
        self._validate()
        self.time = arrays["time"]
        self.scenario = str(metadata["scenario"])
        self.joint_names = tuple(str(name) for name in metadata["joint_names"])
        self.duration = float(self.time[-1] - self.time[0])
        self.sample_rate_hz = float(metadata["sample_rate_hz"])
        self.sole_offset_local = np.asarray(metadata["sole_offset_local"], dtype=float)
        if root_velocity is None:
            root_velocity = np.gradient(arrays["root_position"], self.time, axis=0, edge_order=2)
        self._initial_root_angular_velocity = initial_root_angular_velocity
        self._joint = CubicHermiteSpline(
            self.time, arrays["joint_position"], arrays["joint_velocity"], axis=0
        )
        self._root = CubicHermiteSpline(
            self.time, arrays["root_position"], root_velocity, axis=0
        )
        self._rotations = {}
        self._slerp = {}
        for prefix in ("root", "left_foot", "right_foot"):
            rotation = Rotation.from_quat(wxyz_to_xyzw(arrays[prefix + "_quaternion"]))
            self._rotations[prefix] = rotation
            self._slerp[prefix] = Slerp(self.time, rotation)
        root = self._rotations["root"]
        # 左乘相对旋转对应世界空间角速度，段内与最短路径 SLERP 完全一致。
        self._root_omega = (root[1:] * root[:-1].inv()).as_rotvec() / np.diff(
            self.time
        )[:, None]
        self._phase_unwrapped = np.unwrap(arrays["gait_phase"] * 2 * np.pi) / (
            2 * np.pi
        )
        for value in self.arrays.values():
            value.flags.writeable = False

    @classmethod
    def load(cls, path: Path | str):
        """仅接受九个正式场景，不对源 NPZ 写入，也不读取 pickle。"""
        path = Path(path)
        if path.suffix != ".npz" or path.stem not in SCENARIOS:
            raise ValueError("只接受九个正式 M2 场景，开发失败文件不得用作 Baseline")
        with np.load(path, allow_pickle=False) as archive:
            arrays, metadata = {}, {}
            for name in archive.files:
                if name.startswith("meta__"):
                    value = archive[name].copy()
                    metadata[name[6:]] = value.item() if value.ndim == 0 else value
                elif not name.startswith("diag__"):
                    arrays[name] = archive[name].copy()
            # 不依赖成功声明代替检查，也不允许将失败文件改名后冒充成功场景。
            success = (
                archive["diag__ik_success"]
                if "diag__ik_success" in archive.files
                else None
            )
            if (
                success is None
                or success.shape != arrays.get("time", np.empty(0)).shape
                or not np.isin(success, (True, 1)).all()
            ):
                raise ValueError("参考缺少完整成功的逐帧 IK 记录")
        return cls(arrays, metadata, path)

    @classmethod
    def load_generated(cls, path: Path):
        """正式生成器先通过 MotionReference 准入，再复用同一 Newton 插值。"""
        from roban_motion.reference import MotionReference

        if path.suffix != ".npz" or path.stem not in M35_SCENARIOS:
            raise ValueError("M3.5 正式参考须使用 E0–E6 或 E5R 场景名")
        reference = MotionReference.load(path)
        diag = reference.diagnostics
        for name in ("ik_success", "reference_success"):
            mask = np.asarray(diag.get(name))
            if mask.shape != reference.time.shape or not np.isin(mask, (True, 1)).all():
                raise ValueError(f"参考缺少完整通过的逐帧 {name} 记录")
        arrays = {field.name: getattr(reference, field.name) for field in fields(reference)
                  if field.name not in ("metadata", "diagnostics")}

        def checked_velocity(name, shape):
            value = np.asarray(diag.get(name), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"参考缺少有效的 {name}")
            return value.copy()

        # 物理初始化使用输入状态的速度，后续 Hermite 结点使用实际轨迹导数。
        root_velocity = checked_velocity("root_velocity", (len(reference.time), 3))
        root_velocity[0] = checked_velocity("m35_initial_root_velocity", (3,))
        root_angular_velocity = checked_velocity("m35_initial_root_angular_velocity", (3,))
        if "m35_initial_joint_velocity" in diag:
            arrays["joint_velocity"][0] = checked_velocity("m35_initial_joint_velocity", (21,))
        return cls(arrays, reference.metadata, path, root_velocity=root_velocity,
                   initial_root_angular_velocity=root_angular_velocity)

    def _validate(self):
        """校验实际契约，提前暴露关节、浮根、单位或足底 frame 错配。"""
        expected = {
            "schema_version": "roban_motion_v2",
            "robot_model": "roban_s22_0901",
            "frame": "world_Z_up_m",
            "quaternion_order": "wxyz",
            "foot_frame": "sole_projection_of_link_origin",
        }
        for key, value in expected.items():
            if self.metadata.get(key) != value:
                raise ValueError(f"参考元数据 {key} 必须为 {value}")
        if self.metadata.get("scenario") != self.path.stem:
            raise ValueError("场景元数据与正式文件名不符")
        names = tuple(str(name) for name in self.metadata.get("joint_names", []))
        if len(names) != 21 or len(set(names)) != 21 or set(names) != set(JOINT_NAMES):
            raise ValueError("参考必须包含 Roban 的 21 个唯一驱动关节名称")
        time = np.asarray(self.arrays.get("time", []))
        if (
            time.ndim != 1
            or len(time) < 3
            or not np.isfinite(time).all()
            or not np.isclose(time[0], 0, atol=1e-10)
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError("参考时间必须从 0 开始、有限、严格递增且至少有三帧")
        if not np.isclose(
            self.metadata.get("sample_rate_hz", 0), 50.0
        ) or not np.allclose(np.diff(time), 0.02, rtol=0, atol=1e-8):
            raise ValueError("当前 Baseline 必须使用 M2 的 50 Hz 参考时间网格")
        size = len(time)
        dimensions = {
            "root_position": (size, 3),
            "root_quaternion": (size, 4),
            "joint_position": (size, 21),
            "joint_velocity": (size, 21),
            "left_foot_position": (size, 3),
            "left_foot_quaternion": (size, 4),
            "right_foot_position": (size, 3),
            "right_foot_quaternion": (size, 4),
            "com_position": (size, 3),
            "left_contact": (size,),
            "right_contact": (size,),
            "left_support_weight": (size,),
            "right_support_weight": (size,),
            "gait_phase": (size,),
        }
        for name, shape in dimensions.items():
            if name not in self.arrays:
                raise ValueError(f"参考缺少字段 {name}")
            value = np.asarray(self.arrays[name])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"参考 {name} 的维数或有限性不正确")
            if name.endswith("quaternion"):
                if not np.allclose(np.linalg.norm(value, axis=-1), 1, atol=2e-5):
                    raise ValueError(f"参考 {name} 未归一化")
                if np.any(np.sum(value[1:] * value[:-1], axis=-1) < -1e-6):
                    raise ValueError(f"参考 {name} 存在相邻符号跳变")
        if np.any((self.arrays["gait_phase"] < 0) | (self.arrays["gait_phase"] >= 1)):
            raise ValueError("归一化步态相位必须位于 [0,1)")
        contacts = []
        for side in ("left", "right"):
            contact = self.arrays[side + "_contact"]
            weight = self.arrays[side + "_support_weight"]
            if not np.isin(contact, (0, 1)).all():
                raise ValueError("参考接触必须是二值")
            if np.any((weight < 0) | (weight > 1)) or np.any(
                weight[~contact.astype(bool)] != 0
            ):
                raise ValueError("支撑权重必须位于 [0,1] 且摆动时为零")
            contacts.append(contact.astype(bool))
        if not np.all(contacts[0] | contacts[1]):
            raise ValueError("M2 参考不能出现双足同时离地")
        offset = np.asarray(self.metadata.get("sole_offset_local", []), dtype=float)
        if offset.shape != (2, 3) or not np.isfinite(offset).all():
            raise ValueError("必须保存左右足 sole 局部偏移 [2,3]")

    def sample(self, time) -> dict[str, np.ndarray]:
        """查询标量或时间数组；端点截断不外推，运行器应在最后参考帧结束。"""
        requested = np.asarray(time, dtype=float)
        if not np.isfinite(requested).all():
            raise ValueError("查询时间必须有限")
        query = np.clip(requested, self.time[0], self.time[-1])
        # 整数物理 tick 转浮点后，先吸附邻近参考节点，避免接触边界迟一物理步。
        next_index = np.clip(np.searchsorted(self.time, query), 0, len(self.time) - 1)
        previous_index = np.maximum(next_index - 1, 0)
        closest = np.where(
            abs(query - self.time[next_index]) < abs(query - self.time[previous_index]),
            next_index,
            previous_index,
        )
        query = np.where(
            abs(query - self.time[closest]) < 1e-10, self.time[closest], query
        )
        flat = query.reshape(-1)
        indices = np.searchsorted(self.time, query, side="right") - 1
        indices = np.clip(indices, 0, len(self.time) - 1)
        interval = np.minimum(indices, len(self.time) - 2)
        nearest = np.minimum(
            np.abs(query - self.time[indices]),
            np.abs(query - self.time[np.minimum(indices + 1, len(self.time) - 1)]),
        )
        result = {
            "time": query,
            "clamped": (requested < self.time[0]) | (requested > self.time[-1]),
            "reference_index": indices,
            "is_reference_knot": nearest < 1e-9,
            "joint_position": self._joint(query),
            "joint_velocity": self._joint(query, 1),
            "joint_acceleration": self._joint(query, 2),
            "root_position": self._root(query),
            "root_linear_velocity": self._root(query, 1),
            "root_angular_velocity": self._root_omega[interval].copy(),
        }
        for prefix in ("root", "left_foot", "right_foot"):
            result[prefix + "_quaternion"] = xyzw_to_wxyz(
                self._slerp[prefix](flat).as_quat()
            ).reshape(query.shape + (4,))
        if self._initial_root_angular_velocity is not None:
            result["root_angular_velocity"] = np.where(
                (query == self.time[0])[..., None], self._initial_root_angular_velocity,
                result["root_angular_velocity"],
            )
        for name in ("left_foot_position", "right_foot_position", "com_position"):
            value = self.arrays[name]
            result[name] = np.stack(
                [np.interp(flat, self.time, value[:, axis]) for axis in range(3)],
                axis=-1,
            ).reshape(query.shape + (3,))
        for side in ("left", "right"):
            # 二值接触保持区间起点状态；置信权重不作为模拟器实际接触或接触力。
            contact = self.arrays[side + "_contact"][indices].astype(bool)
            weight = np.interp(flat, self.time, self.arrays[side + "_support_weight"])
            result[side + "_contact"] = contact
            result[side + "_support_weight"] = np.where(
                contact, weight.reshape(query.shape), 0.0
            )
        phase = (
            np.interp(flat, self.time, self._phase_unwrapped).reshape(query.shape) % 1
        )
        result["gait_phase"] = phase
        result["left_phase"] = phase.copy()
        result["right_phase"] = (phase + 0.5) % 1
        return result
