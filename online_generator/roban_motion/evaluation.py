"""逐帧独立复核导出的运动参考，分别报告运动学与碰撞状态。"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .collision import CollisionDiagnostics
from .reference import (
    MotionReference,
    angular_velocity,
    derivative,
    joint_derivatives,
    quaternion_error,
)
from .root import NominalReference


@dataclass
class Evaluation:
    metrics: dict[str, float]
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    @property
    def kinematic_passed(self) -> bool:
        return all(
            value for name, value in self.checks.items() if name != "body_collision"
        )

    def attach(self, reference: MotionReference) -> None:
        """数值摘要与逐帧数组一起存入同一 NPZ，不再写旁路 JSON。"""
        reference.metadata.update({"metric_" + k: v for k, v in self.metrics.items()})
        reference.metadata.update({"check_" + k: v for k, v in self.checks.items()})
        reference.metadata["validation_passed"] = self.passed
        reference.metadata["kinematic_passed"] = self.kinematic_passed


def stance_displacement(positions: np.ndarray, contact: np.ndarray) -> float:
    """在每个连续接触段内相对段首计算位移，触地后的新落点单独计段。"""
    maximum, anchor = 0.0, None
    for value, active in zip(positions, contact):
        if not active:
            anchor = None
        elif np.isfinite(value).all():
            if anchor is None:
                anchor = value.copy()
            maximum = max(maximum, float(np.linalg.norm(value - anchor)))
    return maximum


def evaluate(
    reference: MotionReference, model, collision: CollisionDiagnostics | None = None
) -> Evaluation:
    """不信任 NPZ 的成功标志，重新计算原模型 FK、CoM、限位和接触几何。"""
    start = perf_counter()
    reference.validate_structure(allow_failures=True)
    if list(reference.metadata["joint_names"]) != model.joint_names:
        raise ValueError("导出关节顺序与原始 Roban 模型不符")
    collision = collision or CollisionDiagnostics(model)
    raw = NominalReference.from_model(model, collision)
    n = len(reference.time)
    valid = (
        np.isfinite(reference.joint_position).all(axis=1)
        & np.isfinite(reference.root_position).all(axis=1)
        & np.isfinite(reference.root_quaternion).all(axis=1)
    )
    foot_fk, orientation_fk = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    com_fk = np.full(n, np.nan)
    leg_reach_ratio = np.full((n, 2), np.nan)
    ground, depth = np.full((n, 2), np.nan), np.full((n, 3), np.nan)
    pair_distances = np.full((n, len(collision.pairs)), np.nan)
    margin = np.full(n, np.nan)
    for i in np.flatnonzero(valid):
        data = model.reference(
            reference.joint_position[i],
            reference.root_position[i],
            reference.root_quaternion[i],
        )
        for foot, side in enumerate(("left", "right")):
            bid = model.mj.body(model.feet[foot]).id
            foot_fk[i, foot] = np.linalg.norm(
                raw.sole_positions(data.xpos[bid], data.xquat[bid], foot)
                - getattr(reference, side + "_foot_position")[i]
            )
            hip_id = model.mj.body(f"leg_{('l', 'r')[foot]}3_link").id
            leg_reach_ratio[i, foot] = (
                np.linalg.norm(data.xpos[bid] - data.xpos[hip_id])
                / raw.hip_ankle_reach[foot]
            )
            orientation_fk[i, foot] = quaternion_error(
                data.xquat[bid], getattr(reference, side + "_foot_quaternion")[i]
            )
        com_fk[i] = np.linalg.norm(
            data.subtree_com[model.mj.body(model.base).id] - reference.com_position[i]
        )
        diagnostic = collision.inspect_data(
            data,
            bool(reference.left_contact[i]),
            bool(reference.right_contact[i]),
            reference.com_position[i],
        )
        ground[i], depth[i], margin[i], pair_distances[i] = (
            diagnostic["foot_ground_min_z"],
            diagnostic["collision_depth"],
            diagnostic["support_margin"],
            diagnostic["pair_distance"],
        )
    # 主任务误差以实际 FK 导出值相对原始规划目标计算，不以 IK.success 代替。
    foot_error = np.column_stack(
        [
            np.linalg.norm(
                getattr(reference, s + "_foot_position")
                - reference.diagnostics[s + "_target_position"],
                axis=1,
            )
            for s in ("left", "right")
        ]
    )
    foot_angle = np.column_stack(
        [
            quaternion_error(
                getattr(reference, s + "_foot_quaternion"),
                reference.diagnostics[s + "_target_quaternion"],
            )
            for s in ("left", "right")
        ]
    )
    torso_error = quaternion_error(
        reference.root_quaternion, reference.diagnostics["root_prior_quaternion"]
    )
    q = reference.joint_position
    velocity, acceleration = joint_derivatives(q, reference.time)
    limit = np.maximum(model.limits[:, 0] - q, q - model.limits[:, 1]).clip(0)
    velocity_violation = np.maximum(abs(velocity) - model.velocity_limits, 0)
    delta = np.abs(np.diff(q, axis=0))
    all_valid = bool(valid.all() and np.all(reference.diagnostics["ik_success"]))

    def maximum(value) -> float:
        return float(np.nanmax(value)) if np.isfinite(value).any() else float("nan")

    stance = max(
        stance_displacement(
            getattr(reference, s + "_foot_position"), getattr(reference, s + "_contact")
        )
        for s in ("left", "right")
    )
    target_stance = max(
        stance_displacement(
            reference.diagnostics[s + "_target_position"],
            getattr(reference, s + "_contact"),
        )
        for s in ("left", "right")
    )
    root_velocity = derivative(reference.root_position, reference.time)
    root_acceleration = derivative(root_velocity, reference.time)
    com_velocity = derivative(reference.com_position, reference.time)
    root_com = reference.com_position - reference.root_position
    omega = (
        angular_velocity(reference.root_quaternion, reference.time)
        if all_valid
        else np.full((n, 3), np.nan)
    )
    prior = reference.diagnostics["root_prior_position"]
    prior_v = derivative(prior, reference.time)
    prior_a = derivative(prior_v, reference.time)
    metrics = {
        "nominal_root_height_m": model.standing_height,
        "leg_reach_ratio_max": maximum(leg_reach_ratio),
        "root_reconstruction_flat_deviation_m": maximum(
            abs(prior[:, 2] - model.standing_height)
        ),
        "root_reconstruction_vz_max_m_s": maximum(abs(prior_v[:, 2])),
        "root_reconstruction_az_max_m_s2": maximum(abs(prior_a[:, 2])),
        "root_actual_flat_deviation_m": maximum(
            abs(reference.root_position[:, 2] - model.standing_height)
        ),
        "ik_success_rate": float(np.mean(reference.diagnostics["ik_success"])),
        "ik_first_success_rate": float(
            np.mean(reference.diagnostics["ik_first_success"])
        ),
        "ik_recovery_frames": float(np.sum(reference.diagnostics["ik_attempts"] > 1)),
        "foot_error_max_m": maximum(foot_error),
        "left_foot_error_max_m": maximum(foot_error[:, 0]),
        "right_foot_error_max_m": maximum(foot_error[:, 1]),
        "foot_angle_max_rad": maximum(foot_angle),
        "torso_error_max_rad": maximum(torso_error),
        "joint_limit_violation_rad": maximum(limit),
        "joint_velocity_violation_rad_s": maximum(velocity_violation),
        "joint_velocity_max_rad_s": maximum(abs(velocity)),
        "joint_acceleration_max_rad_s2": maximum(abs(acceleration)),
        "joint_delta_max_rad": maximum(delta),
        "stance_displacement_m": stance,
        "stance_target_displacement_m": target_stance,
        "ground_penetration_m": max(0.0, -float(np.nanmin(ground)))
        if valid.any()
        else float("nan"),
        "foot_clearance_peak_m": maximum(ground),
        "body_penetration_m": maximum(depth),
        "body_collision_frames": float(
            np.sum(np.any(depth > collision.penetration_tolerance, axis=1))
        ),
        "independent_fk_position_m": maximum(foot_fk),
        "independent_fk_orientation_rad": maximum(orientation_fk),
        "independent_com_error_m": maximum(com_fk),
        "com_height_range_m": float(
            np.nanmax(reference.com_position[:, 2])
            - np.nanmin(reference.com_position[:, 2])
        )
        if valid.any()
        else float("nan"),
        "com_velocity_max_m_s": maximum(np.linalg.norm(com_velocity, axis=1)),
        "com_acceleration_max_m_s2": maximum(
            np.linalg.norm(derivative(com_velocity, reference.time), axis=1)
        ),
        "root_to_com_distance_max_m": maximum(np.linalg.norm(root_com, axis=1)),
        "root_prior_error_max_m": maximum(
            np.linalg.norm(
                reference.root_position - reference.diagnostics["root_prior_position"],
                axis=1,
            )
        ),
        "root_velocity_max_m_s": maximum(np.linalg.norm(root_velocity, axis=1)),
        "root_acceleration_max_m_s2": maximum(
            np.linalg.norm(root_acceleration, axis=1)
        ),
        "root_angular_velocity_max_rad_s": maximum(np.linalg.norm(omega, axis=1)),
        "root_net_displacement_m": float(
            np.linalg.norm(reference.root_position[-1] - reference.root_position[0])
        ),
        "upper_body_deviation_max_rad": maximum(
            abs(
                q[
                    :,
                    [
                        i
                        for i, nm in enumerate(model.joint_names)
                        if nm.startswith("zarm_")
                    ],
                ]
                - model.nominal[
                    [
                        i
                        for i, nm in enumerate(model.joint_names)
                        if nm.startswith("zarm_")
                    ]
                ]
            )
        ),
        "support_margin_min_m": float(np.nanmin(margin))
        if valid.any()
        else float("nan"),
        "com_outside_support_fraction": float(np.mean(margin[valid] < 0))
        if valid.any()
        else float("nan"),
        "ik_latency_median_ms": float(np.median(reference.diagnostics["ik_wall_ms"])),
        "ik_latency_p95_ms": float(
            np.percentile(reference.diagnostics["ik_wall_ms"], 95)
        ),
        "steps": float(len(reference.diagnostics["step_foot_id"])),
    }
    checks = {
        "all_frames": all_valid,
        "foot_position": metrics["foot_error_max_m"] <= 0.001,
        "foot_orientation": metrics["foot_angle_max_rad"] <= 0.01,
        "torso_orientation": metrics["torso_error_max_rad"] <= 0.01,
        "joint_position": metrics["joint_limit_violation_rad"] <= 1e-6,
        "leg_reach": metrics["leg_reach_ratio_max"] <= 1 + 1e-6,
        "root_prior": metrics["root_prior_error_max_m"] <= 0.01,
        "joint_velocity": metrics["joint_velocity_violation_rad_s"] <= 1e-3,
        "joint_continuity": metrics["joint_delta_max_rad"] <= 0.12,
        "independent_fk": metrics["independent_fk_position_m"] <= 2e-5
        and metrics["independent_fk_orientation_rad"] <= 2e-4,
        "independent_com": metrics["independent_com_error_m"] <= 2e-5,
        "stored_joint_velocity": np.allclose(
            reference.joint_velocity, velocity, atol=1e-6, equal_nan=False
        ),
        "stance_target_fixed": target_stance <= 1e-9,
        "stance_foot_fixed": stance <= 0.002,
        "foot_ground": metrics["ground_penetration_m"] <= 0.001,
        "body_collision": metrics["body_penetration_m"]
        <= collision.penetration_tolerance,
    }
    reference.diagnostics.update(
        {
            "foot_position_error": foot_error,
            "foot_orientation_error": foot_angle,
            "torso_error": torso_error,
            "joint_delta": np.diff(q, axis=0),
            "root_prior_velocity": prior_v,
            "root_prior_acceleration": prior_a,
            "joint_acceleration": acceleration,
            "root_velocity": root_velocity,
            "root_acceleration": root_acceleration,
            "root_angular_velocity": omega,
            "com_velocity": com_velocity,
            "root_to_com_displacement": root_com,
            "support_margin": margin,
            "foot_ground_min_z": ground,
            "collision_depth": depth,
            "collision_pair_distance": pair_distances,
            "independent_foot_error": foot_fk,
            "independent_com_error": com_fk,
            "leg_reach_ratio": leg_reach_ratio,
        }
    )
    reference.metadata.update(
        {
            "collision_pair_names": collision.pair_names,
            "collision_pair_categories": collision.pair_categories,
            "collision_categories": collision.categories,
            "collision_penetration_tolerance_m": collision.penetration_tolerance,
            "support_geometry_note": collision.support_polygon_notes["left"],
            "evaluation_s": perf_counter() - start,
        }
    )
    for side, polygon in collision.support_polygons_local.items():
        reference.metadata[side + "_support_polygon_local"] = polygon
    result = Evaluation(metrics, {k: bool(v) for k, v in checks.items()})
    result.attach(reference)
    return result
