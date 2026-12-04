"""使用原始 MJCF 几何进行独立碰撞、脚底与静态支撑域诊断。"""

from __future__ import annotations

from itertools import combinations

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def convex_hull(points: np.ndarray) -> np.ndarray:
    """返回逆时针二维凸包，退化支持域保留为空或线段。"""
    points = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return points
    return points[ConvexHull(points).vertices]


def signed_support_margin(point: np.ndarray, hull: np.ndarray) -> float:
    """CoM 投影到边界的距离；内部为正，外部为负，不代表动态稳定性。"""
    if len(hull) < 3:
        return float("nan")
    edge = np.roll(hull, -1, axis=0) - hull
    relative = np.asarray(point)[:2] - hull
    fraction = np.clip(
        np.sum(relative * edge, axis=1) / np.sum(edge * edge, axis=1), 0, 1
    )
    distance = np.linalg.norm(relative - fraction[:, None] * edge, axis=1).min()
    inside = np.all(edge[:, 0] * relative[:, 1] - edge[:, 1] * relative[:, 0] >= -1e-12)
    return float(distance if inside else -distance)


class CollisionDiagnostics:
    """只读原模型；诊断跨腿、脚脚及腿躯干，不宣称覆盖全身所有碰撞。"""

    categories = ("left_right_legs", "foot_foot", "leg_torso")

    def __init__(self, model, penetration_tolerance: float = 1e-4):
        self.robot, self.mj = model, model.mj
        self.penetration_tolerance = penetration_tolerance
        self.foot_ids = {
            side: self.mj.body(name).id
            for side, name in zip(("left", "right"), model.feet)
        }
        active = np.flatnonzero(
            (self.mj.geom_contype != 0) | (self.mj.geom_conaffinity != 0)
        )
        self.geom_ids = tuple(int(g) for g in active if self.mj.geom_bodyid[g] != 0)
        self.foot_geom_ids = {
            side: tuple(
                g
                for g in self.geom_ids
                if self._descendant(int(self.mj.geom_bodyid[g]), bid)
            )
            for side, bid in self.foot_ids.items()
        }
        if any(not value for value in self.foot_geom_ids.values()):
            raise ValueError("原模型双脚必须包含可诊断的碰撞几何")
        paths = [self._ancestors(bid)[::-1] for bid in self.foot_ids.values()]
        common = 0
        while common < min(map(len, paths)) and paths[0][common] == paths[1][common]:
            common += 1
        if common == min(map(len, paths)):
            raise ValueError("左右脚不能互为祖先")
        self.torso_body_ids = set(paths[0][:common]) - {0}
        self.leg_body_ids = {
            side: {
                b for b in range(1, self.mj.nbody) if self._descendant(b, path[common])
            }
            for side, path in zip(("left", "right"), paths)
        }
        self.pairs, self.excluded_pairs = [], []
        for first, second in combinations(self.geom_ids, 2):
            category = self._category(first, second)
            if category is None:
                continue
            b1, b2 = map(int, self.mj.geom_bodyid[[first, second]])
            w1, w2 = map(int, self.mj.body_weldid[[b1, b2]])
            p1 = int(self.mj.body_weldid[self.mj.body_parentid[w1]])
            p2 = int(self.mj.body_weldid[self.mj.body_parentid[w2]])
            if w1 == w2 or w1 == p2 or w2 == p1:
                self.excluded_pairs.append((first, second))
            else:
                self.pairs.append((first, second, category))
        self.pair_names = np.array(
            [[self._geom_name(a), self._geom_name(b)] for a, b, _ in self.pairs]
        )
        self.pair_categories = np.array([category for _, _, category in self.pairs])
        data = mujoco.MjData(self.mj)
        mujoco.mj_forward(self.mj, data)
        self.support_polygons_local = {}
        self.support_polygon_notes = {}
        for side, bid in self.foot_ids.items():
            points = []
            curved = False
            for gid in self.foot_geom_ids[side]:
                vertices, approximate = self._vertices(gid)
                world = (
                    vertices @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
                )
                points.append((world - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3))
                curved |= approximate
            points = np.vstack(points)
            bottom = float(points[:, 2].min())
            hull = convex_hull(points[points[:, 2] <= bottom + 1e-6, :2])
            if len(hull) < 3:
                raise ValueError("原足底没有可用的平面接触面，不能静默构造任意矩形")
            self.support_polygons_local[side] = np.column_stack(
                (hull, np.full(len(hull), bottom))
            )
            self.support_polygon_notes[side] = (
                "原脚底底面凸包；圆面以64边内接多边形近似"
                if curved
                else "原脚底平面底面凸包"
            )

    def _ancestors(self, body: int) -> list[int]:
        result = [body]
        while body:
            body = int(self.mj.body_parentid[body])
            result.append(body)
        return result

    def _descendant(self, body: int, ancestor: int) -> bool:
        return ancestor in self._ancestors(body)

    def _geom_name(self, geom: int) -> str:
        bid = int(self.mj.geom_bodyid[geom])
        return self.mj.geom(geom).name or f"{self.mj.body(bid).name}:geom_{geom}"

    def _category(self, a: int, b: int) -> str | None:
        ba, bb = map(int, self.mj.geom_bodyid[[a, b]])
        lf, rf = self.foot_geom_ids["left"], self.foot_geom_ids["right"]
        if (a in lf and b in rf) or (a in rf and b in lf):
            return "foot_foot"
        left, right = self.leg_body_ids["left"], self.leg_body_ids["right"]
        if (ba in left and bb in right) or (bb in left and ba in right):
            return "left_right_legs"
        legs = left | right
        if (ba in legs and bb in self.torso_body_ids) or (
            bb in legs and ba in self.torso_body_ids
        ):
            return "leg_torso"
        return None

    def _vertices(self, geom: int) -> tuple[np.ndarray, bool]:
        """提取原脚底顶点；圆柱底面使用保守内接多边形。"""
        size = self.mj.geom_size[geom]
        kind = self.mj.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            return np.array(
                [
                    (x, y, z)
                    for x in (-size[0], size[0])
                    for y in (-size[1], size[1])
                    for z in (-size[2], size[2])
                ]
            ), False
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            angle = np.arange(64) * 2 * np.pi / 64
            circle = size[0] * np.column_stack((np.cos(angle), np.sin(angle)))
            return np.vstack(
                [np.column_stack((circle, np.full(64, z))) for z in (-size[1], size[1])]
            ), True
        raise ValueError(f"尚未支持的原脚底几何：{kind}")

    def geom_min_z(self, geom: int, data) -> float:
        """解析计算脚底 box/cylinder 的最低点，不使用图形网格估计地面。"""
        row = data.geom_xmat[geom].reshape(3, 3)[2]
        size = self.mj.geom_size[geom]
        if self.mj.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(row) @ size
        elif self.mj.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = size[1] * abs(row[2]) + size[0] * np.linalg.norm(row[:2])
        else:
            raise ValueError("脚底最低点只支持原模型的 box/cylinder")
        return float(data.geom_xpos[geom, 2] - extent)

    def support_polygons_world(self, data) -> dict[str, np.ndarray]:
        return {
            side: polygon @ data.xmat[self.foot_ids[side]].reshape(3, 3).T
            + data.xpos[self.foot_ids[side]]
            for side, polygon in self.support_polygons_local.items()
        }

    def inspect_data(
        self,
        data,
        left_contact: bool,
        right_contact: bool,
        com: np.ndarray | None = None,
    ) -> dict:
        """诊断已计算的原模型状态，避免独立验证中重复执行 FK。"""
        distances = np.array(
            [
                mujoco.mj_geomDistance(self.mj, data, a, b, 1.0, None)
                for a, b, _ in self.pairs
            ]
        )
        if not np.isfinite(distances).all():
            raise ValueError("MuJoCo 返回非有限几何距离")
        depth = np.array(
            [
                max(
                    0.0,
                    -float(
                        distances[self.pair_categories == category].min(initial=0.0)
                    ),
                )
                for category in self.categories
            ]
        )
        minimum_z = np.array(
            [
                min(self.geom_min_z(g, data) for g in self.foot_geom_ids[side])
                for side in ("left", "right")
            ]
        )
        world = self.support_polygons_world(data)
        active = [
            world[side][:, :2]
            for side, contact in (("left", left_contact), ("right", right_contact))
            if contact
        ]
        hull = convex_hull(np.vstack(active)) if active else np.empty((0, 2))
        if com is None:
            com = data.subtree_com[self.mj.body(self.robot.base).id]
        return {
            "pair_distance": distances,
            "collision_depth": depth,
            "foot_ground_min_z": minimum_z,
            "support_margin": signed_support_margin(com, hull),
            "support_hull": hull,
        }

    def inspect_frame(
        self, q, root_position, root_quat, left_contact, right_contact, com=None
    ) -> dict:
        return self.inspect_data(
            self.robot.reference(q, root_position, root_quat),
            left_contact,
            right_contact,
            com,
        )
