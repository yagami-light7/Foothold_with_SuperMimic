"""统一运动参考、具名 NPZ 契约与四元数导数。"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_SUPERMIMIC_FIELDS = frozenset(("root_pos", "root_quat", "joint_pos", "joint_names", "fps",
                               "quaternion_order", "contact", "contact_valid", "swing_phase", "quality"))


def continuous_quaternions(quaternion: np.ndarray) -> np.ndarray:
    """归一化 wxyz 四元数，并选取相邻内积非负的等价符号。"""
    result = np.asarray(quaternion, dtype=float).copy()
    norms = np.linalg.norm(result, axis=-1, keepdims=True)
    if (
        result.ndim != 2
        or result.shape[1] != 4
        or not np.isfinite(result).all()
        or np.any(norms < 1e-12)
    ):
        raise ValueError("四元数必须是有限、非零的 [T,4] 数组")
    result /= norms
    for i in range(1, len(result)):
        if result[i - 1] @ result[i] < 0:
            result[i] *= -1
    return result


def derivative(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    """按实际时间网格求导，失败帧中的 NaN 保留并传播。"""
    if len(time) < 3:
        raise ValueError("运动参考至少需要三个时间样本")
    return np.gradient(values, time, axis=0, edge_order=2)


def joint_derivatives(
    position: np.ndarray, time: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """前向区间速度与中心二阶差分；末端复制最近区间/中心值以保持 [T,21]。"""
    if len(time) < 3 or not np.allclose(np.diff(time), np.diff(time)[0], atol=1e-9):
        raise ValueError("关节差分需要至少三个等间隔样本")
    dt = np.diff(time)[0]
    intervals = np.diff(position, axis=0) / dt
    velocity = np.concatenate((intervals, intervals[-1:]), axis=0)
    second = np.diff(position, n=2, axis=0) / dt**2
    acceleration = np.concatenate((second[:1], second, second[-1:]), axis=0)
    return velocity, acceleration


def angular_velocity(quaternion: np.ndarray, time: np.ndarray) -> np.ndarray:
    """以相对旋转的旋转向量估计世界坐标角速度，不对 Euler 角盲目求导。"""
    quaternion = continuous_quaternions(quaternion)
    rotations = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
    intervals = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / np.diff(time)[
        :, None
    ]
    result = np.empty((len(time), 3))
    result[0], result[-1] = intervals[0], intervals[-1]
    result[1:-1] = (intervals[:-1] + intervals[1:]) / 2
    return result


def quaternion_error(actual: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """计算 wxyz 位姿间最短旋转角，兼容批量与四元数符号。"""
    actual = np.asarray(actual)
    desired = np.asarray(desired)
    a = actual / np.linalg.norm(actual, axis=-1, keepdims=True)
    b = desired / np.linalg.norm(desired, axis=-1, keepdims=True)
    difference = np.minimum(
        np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1)
    )
    return 4 * np.arcsin(np.clip(difference / 2, 0, 1))


@dataclass
class MotionReference:
    """世界坐标的 Roban 参考；位置 m、关节 rad、时间 s、四元数 wxyz。"""

    time: np.ndarray
    root_position: np.ndarray
    root_quaternion: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    left_foot_position: np.ndarray
    left_foot_quaternion: np.ndarray
    right_foot_position: np.ndarray
    right_foot_quaternion: np.ndarray
    com_position: np.ndarray
    left_contact: np.ndarray
    right_contact: np.ndarray
    left_support_weight: np.ndarray
    right_support_weight: np.ndarray
    gait_phase: np.ndarray
    metadata: dict = field(default_factory=dict)
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)

    def validate_structure(self, allow_failures: bool = False) -> None:
        """检查维数、时间、约定和失败掩码；不把诊断文件误当有效参考。"""
        time = np.asarray(self.time)
        if (
            time.ndim != 1
            or len(time) < 3
            or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError("时间必须严格递增且至少有三个有限样本")
        size = len(time)
        shapes = {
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
        for name, shape in shapes.items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape:
                raise ValueError(f"{name} 维数错误：{value.shape}，应为 {shape}")
            if not allow_failures and not np.isfinite(value).all():
                raise ValueError(f"{name} 含无效帧，不能作为有效参考")
            if "quaternion" in name:
                valid = np.isfinite(value).all(axis=-1)
                if not np.allclose(np.linalg.norm(value[valid], axis=-1), 1, atol=2e-5):
                    raise ValueError(f"{name} 未归一化")
                pair = valid[1:] & valid[:-1]
                if np.any(np.sum(value[1:][pair] * value[:-1][pair], axis=-1) < -1e-6):
                    raise ValueError(f"{name} 存在符号跳变")
        for name in ("left_contact", "right_contact"):
            if not np.isin(getattr(self, name), [0, 1]).all():
                raise ValueError("接触状态必须为布尔或 0/1")
        for side in ("left", "right"):
            weight = getattr(self, side + "_support_weight")
            if not np.isfinite(weight).all() or np.any((weight < 0) | (weight > 1)):
                raise ValueError("支撑权重须为 [0,1] 有限数")
            if np.any(weight[~getattr(self, side + "_contact").astype(bool)] != 0):
                raise ValueError("摆动脚不得贡献支撑权重")
        if np.any(~(self.left_contact.astype(bool) | self.right_contact.astype(bool))):
            raise ValueError("M2 不允许飞行相")
        if np.any((self.gait_phase < 0) | (self.gait_phase >= 1)):
            raise ValueError("归一化步态相位必须位于 [0,1)")
        if (
            self.metadata.get("quaternion_order") != "wxyz"
            or self.metadata.get("frame") != "world_Z_up_m"
        ):
            raise ValueError("缺少明确的坐标/四元数元数据")
        if (
            len(self.metadata.get("joint_names", [])) != 21
            or len(set(self.metadata["joint_names"])) != 21
        ):
            raise ValueError("必须保存 21 个唯一的具名关节")
        frequency = float(self.metadata["sample_rate_hz"])
        if not np.allclose(np.diff(time), 1 / frequency, atol=1e-8):
            raise ValueError("时间网格与采样率不符")
        if not allow_failures and not np.all(
            self.diagnostics.get("ik_success", np.ones(size, dtype=bool))
        ):
            raise ValueError("参考包含未解决的 IK 失败")

    def save(self, path: Path, allow_failures: bool = False) -> None:
        """导出单个无 pickle NPZ；失败诊断必须由调用者显式允许。"""
        self.validate_structure(allow_failures)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f.name: np.asarray(getattr(self, f.name))
            for f in fields(self)
            if f.name not in ("metadata", "diagnostics")
        }
        for prefix, mapping in (
            ("meta__", self.metadata),
            ("diag__", self.diagnostics),
        ):
            for name, value in mapping.items():
                array = np.asarray(value)
                if array.dtype.kind == "O":
                    raise ValueError(f"{prefix}{name} 需要非 pickle 的标量或数组")
                arrays[prefix + name] = array
        if self.metadata.get("supermimic_npz_v1", False):
            # 同一归档兼容通用 SuperMimic 数据入口与原参考读取器。
            contact = np.column_stack((self.left_contact, self.right_contact))
            quality = np.asarray(self.diagnostics["ik_success"], dtype=bool)
            phase = np.asarray(self.diagnostics["swing_progress"])
            if quality.shape != (len(self.time),) or phase.shape != contact.shape or not (
                (phase >= 0.) & (phase <= 1.)
            ).all():
                raise ValueError("SuperMimic 质量掩码或摆动进度维数／取值无效")
            arrays.update(root_pos=self.root_position, root_quat=self.root_quaternion,
                          joint_pos=self.joint_position, joint_names=np.asarray(self.metadata["joint_names"]),
                          fps=np.asarray(self.metadata["sample_rate_hz"]),
                          quaternion_order=np.asarray(self.metadata["quaternion_order"]), contact=contact,
                          contact_valid=np.broadcast_to(quality[:, None], contact.shape),
                          swing_phase=phase, quality=quality.astype(np.float32))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path, allow_failures: bool = False) -> MotionReference:
        """读回参考并重新检查结构，不信任文件中的成功声明。"""
        with np.load(path, allow_pickle=False) as data:
            values, metadata, diagnostics = {}, {}, {}
            for name in data.files:
                value = data[name].copy()
                if name.startswith("meta__"):
                    metadata[name[6:]] = value.item() if value.ndim == 0 else value
                elif name.startswith("diag__"):
                    diagnostics[name[6:]] = value
                else:
                    values[name] = value
        if metadata.get("supermimic_npz_v1", False):
            values = {key: value for key, value in values.items() if key not in _SUPERMIMIC_FIELDS}
        reference = cls(**values, metadata=metadata, diagnostics=diagnostics)
        reference.validate_structure(allow_failures)
        return reference
