"""静态 Raw Reference 的 TCRS 支撑加权根重建与原脚底坐标转换。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation


class TerrainHeight(Protocol):
    """世界 Z 向上、米制高度接口，后续可替换为观测高度图。"""

    def height_at(self, x: float, y: float) -> float: ...


class FlatTerrain:
    def height_at(self, x, y):
        return 0.0


def rotate_vector(quaternion, vector):
    """用 wxyz 旋转局部偏移，支持批量姿态。"""
    q = np.asarray(quaternion)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).apply(vector)


@dataclass(frozen=True)
class NominalReference:
    root_position: np.ndarray
    root_quaternion: np.ndarray
    foot_position: np.ndarray
    foot_quaternion: np.ndarray
    sole_offset: np.ndarray
    hip_offset: np.ndarray
    hip_ankle_reach: np.ndarray

    @classmethod
    def from_model(cls, model, collision=None):
        """从原 MJCF 静态零位和底面几何构造参考，不读取动态动作片段。"""
        from .collision import CollisionDiagnostics

        collision = collision or CollisionDiagnostics(model)
        root = np.array([0.0, 0.0, model.standing_height])
        root_q = np.array([1.0, 0.0, 0.0, 0.0])
        data = model.reference(model.nominal, root, root_q)
        # sole 原点是足 link 原点向实际底面的垂直投影；坐标轴沿原 link。
        offsets = np.array(
            [
                [0.0, 0.0, collision.support_polygons_local[s][0, 2]]
                for s in ("left", "right")
            ]
        )
        positions = []
        quaternions = []
        hips = []
        reaches = []
        for foot, side in enumerate(("l", "r")):
            bid = model.mj.body(model.feet[foot]).id
            q = data.xquat[bid].copy()
            positions.append(data.xpos[bid] + rotate_vector(q, offsets[foot]))
            quaternions.append(q)
            hips.append(data.xpos[model.mj.body(f"leg_{side}3_link").id] - root)
            # 复现 Roban adapter 的髋到踝链长；不套用 G1 的长度或 .96 安全缩放。
            reaches.append(
                sum(
                    np.linalg.norm(model.mj.body(f"leg_{side}{i}_link").pos)
                    for i in (4, 5, 6)
                )
            )
        return cls(
            root,
            root_q,
            np.array(positions),
            np.array(quaternions),
            offsets,
            np.array(hips),
            np.array(reaches),
        )

    def link_positions(self, sole_position, quaternion, foot):
        """规划/导出均采用 sole；传入 cuRobo 原足 link 任务前精确变换。"""
        return np.asarray(sole_position) - rotate_vector(
            quaternion, self.sole_offset[foot]
        )

    def sole_positions(self, link_position, quaternion, foot):
        return np.asarray(link_position) + rotate_vector(
            quaternion, self.sole_offset[foot]
        )


class RootZFilter:
    """复现 TCRS SupportAwareRootZFilter.step 的非对称 EMA 和逐帧限速。"""

    def __init__(self, alpha_up=0.5, alpha_down=0.35, max_delta=0.025):
        self.alpha_up, self.alpha_down, self.max_delta = alpha_up, alpha_down, max_delta
        self.value = None

    def step(self, target):
        if self.value is None:
            self.value = float(target)
        else:
            alpha = self.alpha_up if target > self.value else self.alpha_down
            self.value += np.clip(
                alpha * (target - self.value), -self.max_delta, self.max_delta
            )
        return self.value


def weighted_root_height(nominal_root_z, nominal_sole_z, terrain_height, weights):
    """TCRS: root_raw - weighted(foot_raw) + weighted(terrain)。"""
    total = float(np.sum(weights))
    offsets = nominal_root_z - np.asarray(nominal_sole_z)
    if total < 1e-6:
        # 复现 legacy 非飞行回退：名义平均净高加较低地面；不让归一化分母塌缩。
        return float(np.mean(offsets) + np.min(terrain_height)), True
    return float(np.dot(weights, np.asarray(terrain_height) + offsets) / total), False


def reconstruct_root(
    root_position, root_quaternion, feet, feet_q, weights, raw, terrain=None
):
    """加权地面高度 → Roban 髋踝几何上限 → TCRS 平滑 → 再次上限约束。"""
    terrain = terrain or FlatTerrain()
    output = np.asarray(root_position).copy()
    n = len(output)
    heights = np.array([[terrain.height_at(*p[:2]) for p in frame] for frame in feet])
    if not np.isfinite(heights).all():
        raise ValueError("地形高度查询必须为有限米制数值")
    requested = np.empty(n)
    caps = np.empty(n)
    fallback = np.zeros(n, bool)
    for t in range(n):
        requested[t], fallback[t] = weighted_root_height(
            raw.root_position[2], raw.foot_position[:, 2], heights[t], weights[t]
        )
        bounds = []
        for f in range(2):
            hip = output[t] + rotate_vector(root_quaternion[t], raw.hip_offset[f])
            ankle = raw.link_positions(feet[t, f], feet_q[t, f], f)
            distance = min(np.linalg.norm(ankle[:2] - hip[:2]), raw.hip_ankle_reach[f])
            vertical = np.sqrt(max(raw.hip_ankle_reach[f] ** 2 - distance**2, 0.0))
            # 与 TCRS _pelvis_reach_z_upper_bound 相同的连续支撑松弛。
            bounds.append(
                ankle[2]
                + vertical
                + (1 - weights[t, f]) * 0.04
                - (hip[2] - output[t, 2])
            )
        caps[t] = min(bounds)
    # 复用 Roban TCRS 的前后向 cap anticipation，避免上限下降突破滤波速率。
    safe_caps = caps.copy()
    rate = 0.003
    for t in range(1, n):
        safe_caps[t] = min(safe_caps[t], safe_caps[t - 1] + rate)
    for t in range(n - 2, -1, -1):
        safe_caps[t] = min(safe_caps[t], safe_caps[t + 1] + rate)
    filt = RootZFilter()
    for t in range(n):
        output[t, 2] = min(safe_caps[t], filt.step(min(requested[t], safe_caps[t])))
    return output, {
        "root_unclamped_height": requested,
        "root_reach_cap": caps,
        "root_safe_reach_cap": safe_caps,
        "terrain_height": heights,
        "root_weight_fallback": fallback,
    }
