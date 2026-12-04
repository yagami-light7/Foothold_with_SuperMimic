"""只读使用既有 GPU 质心 FK，为 M3.1 提供独立的初始状态。"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation


def _first_valid_configuration(reference, joint_names):
    """按关节名称选取首个有限且 IK 有效的全身状态，不修改原参考。"""
    names = tuple(str(name) for name in reference.metadata.get("joint_names", ()))
    expected = tuple(joint_names)
    if (
        len(names) != len(expected)
        or len(set(names)) != len(names)
        or set(names) != set(expected)
    ):
        raise ValueError("初始 CoM FK 要求完整且唯一的具名驱动关节")
    if reference.metadata.get("quaternion_order") != "wxyz":
        raise ValueError("初始 CoM FK 要求明确的 wxyz 根四元数")
    if reference.metadata.get("frame") != "world_Z_up_m":
        raise ValueError("初始 CoM FK 要求 world_Z_up_m 世界坐标")
    arrays = getattr(reference, "arrays", None)

    def value(name):
        return np.asarray(arrays[name] if arrays is not None else getattr(reference, name))

    q = value("joint_position")
    root = value("root_position")
    quaternion = value("root_quaternion")
    if (
        q.ndim != 2
        or q.shape[1] != len(expected)
        or root.shape != (len(q), 3)
        or quaternion.shape != (len(q), 4)
    ):
        raise ValueError("初始 CoM FK 的关节、根位置或四元数维数错误")
    valid = (
        np.isfinite(q).all(axis=1)
        & np.isfinite(root).all(axis=1)
        & np.isfinite(quaternion).all(axis=1)
        & (np.linalg.norm(quaternion, axis=1) > 1e-12)
    )
    diagnostics = getattr(reference, "diagnostics", {})
    if "ik_success" in diagnostics:
        success = np.asarray(diagnostics["ik_success"])
        if success.shape != (len(q),):
            raise ValueError("IK 有效掩码必须与时间帧一一对应")
        valid &= success.astype(bool)
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError("参考没有可供初始 CoM FK 使用的有效全身状态")
    index = int(indices[0])
    order = [names.index(name) for name in expected]
    return index, q[index, order].copy(), root[index].copy(), quaternion[index].copy()


def _world_com(base_com, root_position, root_quaternion):
    """将固定胸根 GPU FK 返回的质心变换到 NPZ 的世界坐标。"""
    quaternion = np.asarray(root_quaternion, dtype=float)
    return np.asarray(root_position, dtype=float) + Rotation.from_quat(
        quaternion[[1, 2, 3, 0]]
    ).apply(base_com)


class InitialCoMFK:
    """仅构造固定胸根 Kinematics；从不构造 IK 或运行 Newton。"""

    def __init__(self, model=None):
        started = perf_counter()
        # 延迟导入既有 GPU 实现，使纯几何规划和 CPU 测试无需加载 CUDA。
        import torch

        from .backend import CuroboBackend
        from .robot import RobanModel

        self._torch = torch
        self.model = RobanModel() if model is None else model
        self.backend = CuroboBackend(self.model, floating=False)
        self.measurements = []
        self.timings = {"initialization_s": 0.0, "warmup_s": 0.0, "fk_s": []}
        self._closed = False
        try:
            torch.cuda.synchronize()
            self.timings["initialization_s"] = perf_counter() - started
            warmup_started = perf_counter()
            # 首次编译及预热明确分开计时，不混入单场初始质心查询。
            for _ in range(3):
                self.backend.fk(self.backend.nominal[None])
            torch.cuda.synchronize()
            self.timings["warmup_s"] = perf_counter() - warmup_started
            nominal_base = self._fk(self.model.nominal)
            self.nominal_root = np.array([0.0, 0.0, self.model.standing_height])
            self.nominal_com = self.nominal_root + nominal_base
            # 严格保留任务文档的有符号定义，垂直轨迹的符号由上层明确处理。
            self.vertical_offset = float(self.nominal_com[2] - self.nominal_root[2])
            cpu = self.model.reference(self.model.nominal, self.nominal_root)
            cpu_com = cpu.subtree_com[self.model.mj.body(self.model.base).id]
            self.nominal_cpu_error_m = float(np.linalg.norm(self.nominal_com - cpu_com))
            if self.nominal_cpu_error_m > 2e-5:
                raise RuntimeError("名义站姿 GPU/原始模型质心 FK 不一致")
        except BaseException:
            self.close()
            raise

    def _fk(self, canonical_q):
        """按模型名称转为 cuRobo 顺序，并显式同步测量一次 GPU FK。"""
        if self._closed:
            raise RuntimeError("初始 CoM FK 已关闭")
        torch = self._torch
        order = [self.model.joint_names.index(name) for name in self.backend.joint_names]
        q = torch.as_tensor(
            np.asarray(canonical_q)[order].copy(), dtype=torch.float32, device="cuda"
        )[None]
        torch.cuda.synchronize()
        started = perf_counter()
        with torch.no_grad():
            state = self.backend.fk(q)
            if not state.robot_com.is_cuda:
                raise RuntimeError("质心 FK 没有返回 CUDA 结果")
            result = state.robot_com[0, 0, :3].detach().cpu().numpy().astype(float)
        torch.cuda.synchronize()
        self.timings["fk_s"].append(perf_counter() - started)
        if not np.isfinite(result).all():
            raise RuntimeError("GPU 质心 FK 返回非有限结果")
        return result

    def initial_com(self, reference):
        """使用首个有效全身状态求世界质心，保留逐场 CPU FK 交叉核对。"""
        index, q, root, quaternion = _first_valid_configuration(
            reference, self.model.joint_names
        )
        base_com = self._fk(q)
        world = _world_com(base_com, root, quaternion)
        cpu = self.model.reference(q, root, quaternion)
        cpu_com = cpu.subtree_com[self.model.mj.body(self.model.base).id]
        error = float(np.linalg.norm(world - cpu_com))
        if error > 2e-5:
            raise RuntimeError(f"初始 GPU/原始模型质心 FK 不一致：{error:.6g} m")
        self.measurements.append(
            {
                "scenario": str(reference.metadata.get("scenario", "")),
                "initial_frame_index": index,
                "base_com": base_com.copy(),
                "world_com": world.copy(),
                "root_position": root.copy(),
                "cpu_error_m": error,
                "gpu_fk_s": self.timings["fk_s"][-1],
            }
        )
        return world.copy()

    def close(self):
        """释放仅在适配器生命周期内存在的临时 URDF。"""
        if not self._closed:
            self.backend.close()
            self._closed = True

    def __enter__(self):
        """允许同一 GPU FK 实例跨多个场景复用。"""
        return self

    def __exit__(self, *_):
        """结束查询后立即清理模型转换文件。"""
        self.close()
