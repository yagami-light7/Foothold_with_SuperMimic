"""在 M3.7.1 F2 固定足时序上复用 M3.5 LIPM 生成 CoM 导向。"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .collision import CollisionDiagnostics
from .lipm import LIPMSettings
from .m3_5 import plan_from_feet
from .reference import derivative
from .support_geometry import GeometryError, SupportGeometry, signed_polygon_margin


def build_guide(baseline, foot, solver, *, friction_coefficient=0.5):
    """验证足接口和实际 CoM，规划并导出用于复验的紧凑导向。"""
    time = np.asarray(foot["time"])
    contacts = np.asarray(foot["contacts"])
    if not np.array_equal(baseline.time, time) or not np.array_equal(
        np.column_stack((baseline.left_contact, baseline.right_contact)), contacts,
    ):
        raise ValueError("F2 实际参考和足轨时间或接触计划不一致")
    d = baseline.diagnostics
    planned_positions = np.stack((d["left_target_position"], d["right_target_position"]), axis=1)
    planned_quaternions = np.stack((d["left_target_quaternion"], d["right_target_quaternion"]), axis=1)
    if not (np.array_equal(planned_positions, foot["position"])
            and np.array_equal(planned_quaternions, foot["quaternion"])):
        raise ValueError("F2 的 SQP 目标和原足轨位置或姿态不一致")
    if (baseline.metadata["frame"] != "world_Z_up_m" or baseline.metadata["quaternion_order"] != "wxyz"
            or baseline.metadata["foot_frame"] != "sole_projection_of_link_origin"
            or not np.allclose(baseline.metadata["sole_offset_local"], solver.raw.sole_offset, atol=1e-12, rtol=0)
            or float(baseline.metadata["dy_friction"]) != friction_coefficient):
        raise ValueError("F2 的世界坐标、sole 或摩擦约定不一致")

    actual = np.asarray(d["independent_com_position"])
    np.testing.assert_allclose(actual, baseline.com_position, atol=1e-12, rtol=0)
    velocity = derivative(actual, time)
    acceleration = derivative(velocity, time)
    # 恒高模型沿用原首节点的世界 Z；只投影垂向导数，保留实际水平初态。
    initial_velocity = np.r_[velocity[0, :2], 0.]
    initial_acceleration = np.r_[acceleration[0, :2], 0.]
    settings = LIPMSettings(friction_coefficient=friction_coefficient, position_weight=50.0)
    plan = plan_from_feet(solver, dict(time=time, foot_position=foot["position"],
                                     foot_quaternion=foot["quaternion"], contacts=contacts,
                                     initial_com=actual[0], initial_com_velocity=initial_velocity),
                          settings, initial_acceleration=initial_acceleration, position_reference=actual[:, :2])

    # 保留未侵蚀的实际支撑多边形，并分别记录安全域与实际边界的 ZMP 裕度。
    geometry = SupportGeometry.from_collision(CollisionDiagnostics(solver.tasks.robot), solver.raw.sole_offset)
    polygons = []
    for positions, quaternions, active in zip(foot["position"], foot["quaternion"], contacts, strict=True):
        try:
            polygons.append(geometry.support_polygon(positions, quaternions, active))
        except GeometryError:
            # 规划器已记录坏节点，保留无效顶点计数以便导出失败诊断。
            polygons.append(np.empty((0, 2)))
    counts = np.array([len(polygon) for polygon in polygons])
    vertices = np.full((len(time), int(counts.max()), 2), np.nan)
    margin = np.full(len(time), np.nan)
    for i, polygon in enumerate(polygons):
        vertices[i, :counts[i]] = polygon
        if len(polygon) and np.isfinite(plan["zmp"][i]).all():
            margin[i] = signed_polygon_margin(polygon, plan["zmp"][i])
    fields = ("position", "velocity", "acceleration", "zmp", "support_mode", "zmp_support_margin_m",
              "zmp_transition_margin_m", "zmp_reference", "feasible", "height_m", "gravity_m_s2",
              "preview_duration_s", "preview_contact_switches", "initial_state", "support_switch",
              "initial_residual", "terminal_residual", "position_step_residual_m",
              "velocity_step_residual_m_s", "zmp_dynamics_residual_m", "solver_status",
              "qp_iterations", "qp_primal_residual", "qp_exit_flag", "objective", "failure_reason",
              "failure_frame", "geometry_error")
    weights = {key: value for key, value in asdict(settings).items() if value is not None}
    return {key: plan[key] for key in fields if key in plan} | weights | dict(
        schema_version="roban_f2_com_guide_m3_8_a", frame="world_Z_up_m", quaternion_order="wxyz",
        time=time, contacts=contacts, actual_com=actual, actual_com_velocity=velocity,
        actual_com_acceleration=acceleration, lift_off_time=foot["lift_off_time"],
        touchdown_time=foot["touchdown_time"], swing_foot=foot["swing_foot"],
        support_polygon_xy=vertices, support_polygon_vertex_count=counts, zmp_physical_margin_m=margin,
        com_xy_correction_m=np.linalg.norm(plan["position"][:, :2]-actual[:, :2], axis=1),
    )
