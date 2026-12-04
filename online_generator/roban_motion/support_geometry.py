"""复用原 Roban 足底的水平支撑几何，不改变 M2 的坐标约定。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .root import rotate_vector


class GeometryError(ValueError):
    """支撑区域退化或安全边距不可行时的显式诊断。"""


def convex_polygon(points: np.ndarray) -> np.ndarray:
    """清除重复点并返回逆时针凸包；不把线段或空集冒充支撑面。"""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise GeometryError("支撑顶点必须为有限的 [N,2] 数组")
    points = np.unique(points, axis=0)
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        raise GeometryError("支撑多边形为空或退化，至少需要三个不共线顶点")
    try:
        polygon = points[ConvexHull(points).vertices]
    except QhullError as error:
        raise GeometryError("无法构造非退化支撑凸包") from error
    # 减去局部原点，避免世界平移使鞋带公式发生不必要的消去。
    shifted = polygon - polygon[0]
    following = np.roll(shifted, -1, axis=0)
    twice_area = np.sum(shifted[:, 0] * following[:, 1] - following[:, 0] * shifted[:, 1])
    if twice_area == 0:
        raise GeometryError("支撑多边形面积为零")
    return polygon if twice_area > 0 else polygon[::-1]


def _halfplanes(polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逆时针边的单位内法线满足 n·x >= b。"""
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals, np.sum(normals * polygon, axis=1)


def erode_polygon(points: np.ndarray, margin: float) -> np.ndarray:
    """用欧氏圆盘精确侵蚀凸多边形：每条单位法线约束向内平移 margin。"""
    if not np.isfinite(margin) or margin < 0:
        raise GeometryError("安全边距必须是非负有限数")
    original = convex_polygon(points)
    if margin == 0:
        return original.copy()
    normals, offsets = _halfplanes(original)
    polygon = original.copy()
    for normal, offset in zip(normals, offsets + margin):
        distance = polygon @ normal - offset
        inside = distance >= 0
        if not np.any(inside):
            raise GeometryError(f"安全边距 {margin:g} m 导致支撑区域为空或退化")
        following = np.roll(polygon, -1, axis=0)
        next_distance = np.roll(distance, -1)
        crosses = inside != np.roll(inside, -1)
        # 每条边先输出保留端点，再输出与新边界的交点，保持逆时针顺序。
        candidates = np.empty((len(polygon), 2, 2))
        candidates[:, 0] = polygon
        fraction = np.zeros(len(polygon))
        fraction[crosses] = distance[crosses] / (distance[crosses] - next_distance[crosses])
        candidates[:, 1] = polygon + fraction[:, None] * (following - polygon)
        polygon = candidates[np.column_stack((inside, crosses))]
        if len(polygon) < 3:
            raise GeometryError(f"安全边距 {margin:g} m 导致支撑区域为空或退化")
    try:
        result = convex_polygon(polygon)
    except GeometryError as error:
        raise GeometryError(f"安全边距 {margin:g} m 导致支撑区域为空或退化") from error
    if np.any(result @ normals.T < offsets[None, :] + margin - 1e-10):
        raise GeometryError("安全多边形未满足原始半平面侵蚀约束")
    return result


def polygon_centroid(points: np.ndarray) -> np.ndarray:
    """计算均匀面密度的面积质心，不采用顶点平均值。"""
    polygon = convex_polygon(points)
    origin = polygon[0]
    shifted = polygon - origin
    following = np.roll(shifted, -1, axis=0)
    cross = shifted[:, 0] * following[:, 1] - following[:, 0] * shifted[:, 1]
    return origin + np.sum((shifted + following) * cross[:, None], axis=0) / (3 * cross.sum())


def signed_polygon_margin(points: np.ndarray, point: np.ndarray) -> float:
    """到边界线段的最短欧氏距离，内部为正；几何裕量不代表动态稳定性。"""
    polygon = convex_polygon(points)
    point = np.asarray(point, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise GeometryError("待检查点必须是有限的二维坐标")
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = point - polygon
    fraction = np.clip(np.sum(relative * edges, axis=1) / np.sum(edges**2, axis=1), 0, 1)
    distance = np.linalg.norm(relative - fraction[:, None] * edges, axis=1).min()
    normals, offsets = _halfplanes(polygon)
    inside = np.all(normals @ point >= offsets - 1e-12)
    return float(distance if inside else -distance)


def point_in_polygon(points: np.ndarray, point: np.ndarray, tolerance: float = 1e-10) -> bool:
    """检查点是否在闭合凸支撑域内，显式容许浮点边界误差。"""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise GeometryError("包含判断容差必须是非负有限数")
    return signed_polygon_margin(points, point) >= -tolerance


def transform_sole_polygon(
    local_polygon: np.ndarray, position: np.ndarray, quaternion: np.ndarray
) -> np.ndarray:
    """把 sole 局部平面用世界 sole 位姿变换后投影到世界 XY；四元数为 wxyz。"""
    local = np.asarray(local_polygon, dtype=float)
    if local.ndim != 2 or local.shape[1] not in (2, 3) or not np.isfinite(local).all():
        raise GeometryError("sole 局部顶点必须为有限的 [N,2] 或 [N,3] 数组")
    if local.shape[1] == 2:
        local = np.column_stack((local, np.zeros(len(local))))
    position = np.asarray(position, dtype=float)
    quaternion = np.asarray(quaternion, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise GeometryError("sole 世界位置必须为有限三维坐标")
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-12:
        raise GeometryError("sole 姿态必须是有效的 wxyz 四元数")
    world = rotate_vector(quaternion, local) + position
    return convex_polygon(world[:, :2])


def _foot_index(foot: int | str) -> int:
    if foot in (0, "left"):
        return 0
    if foot in (1, "right"):
        return 1
    raise GeometryError("支撑脚必须是 0/left 或 1/right")


@dataclass(frozen=True)
class SupportGeometry:
    """以原碰撞底面为来源的左右足 sole 多边形；不重新定义足中心。"""

    local_polygons: tuple[np.ndarray, np.ndarray]
    source_notes: tuple[str, str] = ("原 Roban 足底", "原 Roban 足底")

    @classmethod
    def from_collision(cls, collision, sole_offsets=None) -> "SupportGeometry":
        """把既有足 link 底面减去既有 sole 偏移，保留其不对称 XY 轮廓。"""
        source = [np.asarray(collision.support_polygons_local[s], dtype=float) for s in ("left", "right")]
        if sole_offsets is None:
            sole_offsets = np.array([[0.0, 0.0, p[0, 2]] for p in source])
        sole_offsets = np.asarray(sole_offsets, dtype=float)
        if sole_offsets.shape != (2, 3) or not np.isfinite(sole_offsets).all():
            raise GeometryError("左右足既有 sole 偏移必须是有限的 [2,3] 数组")
        local_polygons = []
        for foot, polygon in enumerate(source):
            if polygon.ndim != 2 or polygon.shape[1] != 3:
                raise GeometryError("原足 link 底面必须使用 [N,3] 顶点")
            local = polygon - sole_offsets[foot]
            if not np.allclose(local[:, 2], 0, atol=1e-8, rtol=0):
                raise GeometryError("原底面与既有 sole 偏移不一致，不能静默另定足底坐标")
            ordered = convex_polygon(local[:, :2])
            local_polygons.append(np.column_stack((ordered, np.zeros(len(ordered)))))
        notes = tuple(collision.support_polygon_notes[s] for s in ("left", "right"))
        return cls(tuple(local_polygons), notes)

    def foot_polygon(self, position, quaternion, foot: int | str) -> np.ndarray:
        return transform_sole_polygon(self.local_polygons[_foot_index(foot)], position, quaternion)

    def safe_polygon(self, position, quaternion, foot: int | str, margin: float) -> np.ndarray:
        return erode_polygon(self.foot_polygon(position, quaternion, foot), margin)

    def target(self, position, quaternion, foot: int | str, margin: float) -> np.ndarray:
        """返回指定未来支撑脚安全域的面积质心 XY。"""
        return polygon_centroid(self.safe_polygon(position, quaternion, foot, margin))

    def support_polygon(self, positions, quaternions, contacts) -> np.ndarray:
        """单支撑用该足底，双支撑用双足底凸包；飞行状态显式失败。"""
        positions = np.asarray(positions, dtype=float)
        quaternions = np.asarray(quaternions, dtype=float)
        contacts = np.asarray(contacts)
        if positions.shape != (2, 3) or quaternions.shape != (2, 4) or contacts.shape != (2,):
            raise GeometryError("支撑构造要求位置 [2,3]、wxyz 姿态 [2,4] 和接触 [2]")
        if not np.isin(contacts, (0, 1)).all():
            raise GeometryError("左右足接触状态必须为二值")
        polygons = [self.foot_polygon(positions[f], quaternions[f], f) for f in range(2) if contacts[f]]
        if not polygons:
            raise GeometryError("双脚均无接触，无法构造准静态支撑区域")
        return convex_polygon(np.vstack(polygons))
