"""验证原足底来源、世界变换、欧氏侵蚀和面积质心。"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.collision import CollisionDiagnostics
from roban_motion.robot import RobanModel
from roban_motion.root import NominalReference
from roban_motion.support_geometry import (
    GeometryError,
    SupportGeometry,
    convex_polygon,
    erode_polygon,
    point_in_polygon,
    polygon_centroid,
    signed_polygon_margin,
    transform_sole_polygon,
)


@pytest.fixture(scope="module")
def original_geometry():
    model = RobanModel()
    collision = CollisionDiagnostics(model)
    nominal = NominalReference.from_model(model, collision)
    return collision, nominal, SupportGeometry.from_collision(collision, nominal.sole_offset)


def test_vertex_order_and_area_centroid_not_vertex_average():
    # 非矩形梯形可以区分面积质心与顶点均值。
    unordered = np.array([[2, 2], [0, 0], [0, 2], [4, 0], [2, 2], [1, 1]])
    polygon = convex_polygon(unordered)
    assert len(polygon) == 4
    edges = np.roll(polygon, -1, axis=0) - polygon
    following = np.roll(edges, -1, axis=0)
    assert np.all(edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0] > 0)
    assert np.allclose(polygon_centroid(polygon), [14 / 9, 8 / 9])
    assert not np.allclose(polygon_centroid(polygon), polygon.mean(axis=0))


def test_disk_erosion_shifts_each_edge_by_euclidean_margin():
    rectangle = np.array([[-0.055, -0.04], [0.15, -0.04], [0.15, 0.04], [-0.055, 0.04]])
    safe = erode_polygon(rectangle, 0.01)
    assert np.allclose(safe.min(axis=0), [-0.045, -0.03])
    assert np.allclose(safe.max(axis=0), [0.14, 0.03])
    assert np.allclose(polygon_centroid(safe), [0.0475, 0])
    # 斜边必须使用单位法线距离，不能按坐标轴或质心缩放替代。
    diamond = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]])
    inner = erode_polygon(diamond, 0.1)
    assert np.allclose(np.max(abs(inner), axis=0), 1 - 0.1 * np.sqrt(2))
    assert all(signed_polygon_margin(diamond, point) == pytest.approx(0.1) for point in inner)


def test_empty_or_degenerate_safe_polygon_is_explicit_failure():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for margin in (0.5, 0.6):
        with pytest.raises(GeometryError, match="为空或退化"):
            erode_polygon(square, margin)
    for margin in (-0.01, np.nan, np.inf):
        with pytest.raises(GeometryError, match="安全边距"):
            erode_polygon(square, margin)
    with pytest.raises(GeometryError, match="为空或退化"):
        convex_polygon(np.array([[0, 0], [1, 0], [2, 0]]))


def test_signed_margin_uses_nearest_boundary_segment():
    rectangle = np.array([[0, 0], [2, 0], [2, 1], [0, 1]])
    assert signed_polygon_margin(rectangle, [1, 0.5]) == pytest.approx(0.5)
    assert signed_polygon_margin(rectangle, [3, 2]) == pytest.approx(-np.sqrt(2))
    assert signed_polygon_margin(rectangle, [2, 0.5]) == pytest.approx(0)
    assert point_in_polygon(rectangle, [0, 0])
    assert not point_in_polygon(rectangle, [3, 2])


def test_existing_original_bottom_is_not_replaced_by_bounding_rectangle(original_geometry):
    collision, nominal, geometry = original_geometry
    for foot, side in enumerate(("left", "right")):
        polygon = geometry.local_polygons[foot]
        assert len(polygon) > 4
        assert np.allclose(polygon[:, 2], 0)
        assert np.allclose(polygon[:, :2].min(axis=0), [-0.055, -0.04])
        assert np.allclose(polygon[:, :2].max(axis=0), [0.15, 0.04])
        link_points = polygon + nominal.sole_offset[foot]
        assert np.allclose(convex_polygon(link_points[:, :2]), convex_polygon(collision.support_polygons_local[side][:, :2]))
    assert np.allclose(geometry.local_polygons[0], geometry.local_polygons[1])


def test_world_sole_transformation_includes_yaw_and_tilt(original_geometry):
    _, _, geometry = original_geometry
    quaternion = Rotation.from_euler("zyx", [0.7, -0.2, 0.15]).as_quat()[[3, 0, 1, 2]]
    position = np.array([0.5, -0.2, 0.03])
    expected = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).apply(geometry.local_polygons[0]) + position
    actual = geometry.foot_polygon(position, quaternion, "left")
    assert np.allclose(actual, convex_polygon(expected[:, :2]))
    yaw = Rotation.from_euler("z", np.pi / 2).as_quat()[[3, 0, 1, 2]]
    rotated = geometry.foot_polygon(position, yaw, 0)
    assert np.allclose(polygon_centroid(rotated), position[:2] + np.array([[0, -1], [1, 0]]) @ polygon_centroid(geometry.local_polygons[0][:, :2]))


def test_double_support_and_future_foot_target_are_distinct(original_geometry):
    _, nominal, geometry = original_geometry
    positions = nominal.foot_position.copy()
    quaternions = nominal.foot_quaternion.copy()
    double = geometry.support_polygon(positions, quaternions, [1, 1])
    right = geometry.foot_polygon(positions[1], quaternions[1], "right")
    single = geometry.support_polygon(positions, quaternions, [0, 1])
    assert np.allclose(single, right)
    target = geometry.target(positions[1], quaternions[1], "right", 0.01)
    safe = geometry.safe_polygon(positions[1], quaternions[1], 1, 0.01)
    assert point_in_polygon(safe, target)
    assert not np.allclose(target, polygon_centroid(double))
    assert target[1] < 0
    left_target = geometry.target(positions[0], quaternions[0], 0, 0.01)
    assert np.allclose(left_target, [target[0], -target[1]], atol=1e-12)
    with pytest.raises(GeometryError, match="双脚均无接触"):
        geometry.support_polygon(positions, quaternions, [0, 0])


def test_wrong_sole_offset_and_invalid_world_input_are_rejected(original_geometry):
    collision, nominal, geometry = original_geometry
    wrong = nominal.sole_offset.copy()
    wrong[0, 2] = 0
    with pytest.raises(GeometryError, match="sole 偏移不一致"):
        SupportGeometry.from_collision(collision, wrong)
    with pytest.raises(GeometryError, match="四元数"):
        geometry.foot_polygon([0, 0, 0], [0, 0, 0, 0], 0)
    with pytest.raises(GeometryError, match="支撑脚"):
        geometry.foot_polygon([0, 0, 0], [1, 0, 0, 0], "both")
    with pytest.raises(GeometryError, match="为空或退化"):
        transform_sole_polygon([[0, 0], [1, 0], [0, 1]], [0, 0, 0], [np.sqrt(0.5), np.sqrt(0.5), 0, 0])


def test_geometry_default_offset_is_derived_from_existing_source(original_geometry):
    collision, _, explicit = original_geometry
    derived = SupportGeometry.from_collision(collision)
    assert all(np.array_equal(a, b) for a, b in zip(derived.local_polygons, explicit.local_polygons))
    fake = SimpleNamespace(
        support_polygons_local={"left": np.array([[0, 0, -0.06], [1, 0, -0.06], [0, 1, -0.06]]), "right": np.array([[0, 0, -0.06], [1, 0, -0.06], [0, 1, -0.06]])},
        support_polygon_notes={"left": "测试原底面", "right": "测试原底面"},
    )
    geometry = SupportGeometry.from_collision(fake)
    assert np.all(geometry.local_polygons[0][:, 2] == 0)
