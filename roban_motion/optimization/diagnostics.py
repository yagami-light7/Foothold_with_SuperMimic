"""M3.2 的独立原模型诊断、兼容参考导出与集中可视化。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from ..collision import CollisionDiagnostics
from ..reference import (
    MotionReference,
    angular_velocity,
    continuous_quaternions,
    derivative,
    joint_derivatives,
    quaternion_error,
)
from ..root import NominalReference


def actuated_positions(q27, backend_joint_names, model):
    """按名称提取驱动关节，不把虚拟根坐标混入 21 个关节。"""
    q27 = np.asarray(q27, dtype=float)
    names = list(backend_joint_names)
    if len(names) != 27 or len(set(names)) != 27 or q27.shape[-1] != 27:
        raise ValueError("优化状态需要 27 个唯一具名坐标")
    if not set(model.joint_names).issubset(names):
        raise ValueError("优化状态缺少原模型的驱动关节名称")
    return q27[..., [names.index(name) for name in model.joint_names]].copy()


def _maximum(values):
    """空摆动组与全无效数组返回 NaN，避免伪造零误差。"""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else float("nan")


def _minimum(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(finite.min()) if finite.size else float("nan")


def _rms(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan")


def _virtual_root_pose(q27, names):
    """按已验证的 Tx Ty Tz Rz Ry Rx 链独立重建虚拟根实际位姿。"""
    q27 = np.asarray(q27)
    names = list(names)
    translation = q27[..., [names.index("root_"+axis) for axis in "xyz"]]
    angles = q27[..., [names.index("root_"+axis) for axis in ("yaw", "pitch", "roll")]]
    quaternion = Rotation.from_euler("ZYX", angles).as_quat()[..., [3, 0, 1, 2]]
    return translation, quaternion


def inspect_configuration(
    q27,
    backend_joint_names,
    root_position,
    root_quaternion,
    foot_position_target,
    foot_quaternion_target,
    model,
    *,
    com_target=None,
    root_target=None,
    root_quaternion_target=None,
    contacts=(True, True),
    collision=None,
):
    """单帧 A 实验复用原 MJCF 的独立 FK、具名限位和碰撞诊断。"""
    collision = collision or CollisionDiagnostics(model)
    raw = NominalReference.from_model(model, collision)
    joint_position = actuated_positions(q27, backend_joint_names, model)
    data = model.reference(joint_position, root_position, root_quaternion)
    positions, quaternions = [], []
    for foot, name in enumerate(model.feet):
        body = model.mj.body(name).id
        positions.append(raw.sole_positions(data.xpos[body], data.xquat[body], foot))
        quaternions.append(data.xquat[body].copy())
    positions, quaternions = np.array(positions), np.array(quaternions)
    com = data.subtree_com[model.mj.body(model.base).id].copy()
    diagnostic = collision.inspect_data(data, bool(contacts[0]), bool(contacts[1]), com)
    diagnostic.update(
        com_position=com,
        foot_position=positions,
        foot_quaternion=quaternions,
        foot_position_error=np.linalg.norm(positions-foot_position_target, axis=-1),
        foot_orientation_error=quaternion_error(quaternions, foot_quaternion_target),
        joint_limit_margin=np.minimum(
            joint_position-model.limits[:, 0], model.limits[:, 1]-joint_position
        ),
    )
    virtual_position, virtual_quaternion = _virtual_root_pose(q27, backend_joint_names)
    diagnostic["independent_root_error"] = np.linalg.norm(virtual_position-root_position)
    diagnostic["independent_root_orientation_error"] = quaternion_error(virtual_quaternion, root_quaternion)
    if com_target is not None:
        diagnostic["com_error_xyz"] = com-np.asarray(com_target)
    if root_target is not None:
        diagnostic["root_error_xyz"] = np.asarray(root_position)-np.asarray(root_target)
    if root_quaternion_target is not None:
        diagnostic["root_orientation_error"] = quaternion_error(
            root_quaternion, root_quaternion_target
        )
    return diagnostic


def independent_diagnostics(
    reference,
    model,
    collision=None,
    *,
    tracking_tolerance_m=0.002,
    root_position_tolerance_m=0.25,
    root_orientation_tolerance_rad=0.10,
    free_root_xy=False,
    motion_prior=False,
):
    """逐帧复核，分别保留收敛、足约束、跟踪及完整运动学诊断掩码。"""
    started = perf_counter()
    reference.validate_structure(allow_failures=True)
    if list(reference.metadata["joint_names"]) != model.joint_names:
        raise ValueError("导出关节顺序与原始模型不一致")
    if min(tracking_tolerance_m, root_position_tolerance_m, root_orientation_tolerance_rad) <= 0:
        raise ValueError("独立跟踪验收阈值必须为正")
    collision = collision or CollisionDiagnostics(model)
    raw = NominalReference.from_model(model, collision)
    n, diag = len(reference.time), reference.diagnostics
    targets = np.stack([diag[side+"_target_position"] for side in ("left", "right")], axis=1)
    quaternion_targets = np.stack([diag[side+"_target_quaternion"] for side in ("left", "right")], axis=1)
    stored_feet = np.stack([getattr(reference, side+"_foot_position") for side in ("left", "right")], axis=1)
    stored_quaternions = np.stack([getattr(reference, side+"_foot_quaternion") for side in ("left", "right")], axis=1)
    valid = (
        np.isfinite(reference.joint_position).all(axis=1)
        & np.isfinite(reference.root_position).all(axis=1)
        & np.isfinite(reference.root_quaternion).all(axis=1)
        & (np.linalg.norm(reference.root_quaternion, axis=1) > 1e-12)
    )
    feet = np.full((n, 2, 3), np.nan)
    quaternions = np.full((n, 2, 4), np.nan)
    com = np.full((n, 3), np.nan)
    ground = np.full((n, 2), np.nan)
    depth = np.full((n, 3), np.nan)
    pair_distance = np.full((n, len(collision.pairs)), np.nan)
    margin = np.full(n, np.nan)
    for i in np.flatnonzero(valid):
        data = model.reference(reference.joint_position[i], reference.root_position[i], reference.root_quaternion[i])
        for foot, name in enumerate(model.feet):
            body = model.mj.body(name).id
            feet[i, foot] = raw.sole_positions(data.xpos[body], data.xquat[body], foot)
            quaternions[i, foot] = data.xquat[body]
        com[i] = data.subtree_com[model.mj.body(model.base).id]
        frame = collision.inspect_data(data, bool(reference.left_contact[i]), bool(reference.right_contact[i]), com[i])
        ground[i], depth[i], pair_distance[i], margin[i] = (
            frame["foot_ground_min_z"], frame["collision_depth"], frame["pair_distance"], frame["support_margin"]
        )
    foot_error = np.linalg.norm(feet-targets, axis=2)
    foot_angle = quaternion_error(quaternions, quaternion_targets)
    independent_foot_error = np.linalg.norm(feet-stored_feet, axis=2)
    independent_foot_angle = quaternion_error(quaternions, stored_quaternions)
    independent_com_error = np.linalg.norm(com-reference.com_position, axis=1)
    virtual_position, virtual_quaternion = _virtual_root_pose(diag["solver_joint_position"], reference.metadata["solver_joint_names"])
    independent_root_error = np.linalg.norm(virtual_position-reference.root_position, axis=1)
    independent_root_angle = quaternion_error(virtual_quaternion, reference.root_quaternion)
    com_error = com-diag["com_target"]
    if free_root_xy or motion_prior:
        # M3.5 只复核高度先验和躯干姿态，水平坐标没有跟踪目标。
        root_error = np.full_like(reference.root_position, np.nan)
        root_error[:, 2] = reference.root_position[:, 2]-diag["root_height_prior"]
        root_distance = abs(root_error[:, 2])
        posture_prior = diag["posture_prior"]
        initial_joint = diag["initial_joint_position"]
        initial_root = diag["initial_root_position"]
        initial_orientation = diag["initial_root_quaternion"]
        if motion_prior:
            root_error = reference.root_position-diag["root_prior_position"]
            root_distance = np.linalg.norm(root_error, axis=1)
    else:
        root_error = reference.root_position-diag["root_prior_position"]
        root_distance = np.linalg.norm(root_error, axis=1)
        posture_prior = diag["m2_joint_position"]
        initial_joint = posture_prior[0]
        initial_root = diag["m2_root_position"][0]
        initial_orientation = diag["m2_root_quaternion"][0]
    root_angle = quaternion_error(reference.root_quaternion, diag["root_prior_quaternion"])
    q, time = reference.joint_position, reference.time
    velocity, acceleration = joint_derivatives(q, time)
    joint_margin = np.minimum(q-model.limits[:, 0], model.limits[:, 1]-q)
    velocity_margin = model.velocity_limits-abs(velocity)
    root_velocity = derivative(reference.root_position, time)
    root_acceleration = derivative(root_velocity, time)
    root_omega = angular_velocity(reference.root_quaternion, time) if valid.all() else np.full((n, 3), np.nan)
    contacts = np.column_stack((reference.left_contact, reference.right_contact)).astype(bool)
    foot_success = valid & np.all(foot_error <= 0.001, axis=1) & np.all(foot_angle <= 0.01, axis=1)
    tracking_success = (
        valid & (np.linalg.norm(com_error, axis=1) <= tracking_tolerance_m)
        & (root_distance <= root_position_tolerance_m)
        & (root_angle <= root_orientation_tolerance_rad)
    )
    if motion_prior:
        # 动作先验阶段的 Root 与 CoM 指标只用于诊断，求解与导出仍须通过脚、限位和几何门槛。
        tracking_success = valid & diag["initial_alignment_ok"]
    independent_success = (
        valid & np.all(independent_foot_error <= 2e-5, axis=1)
        & np.all(independent_foot_angle <= 2e-4, axis=1)
        & (independent_com_error <= 2e-5)
        & (independent_root_error <= 2e-5) & (independent_root_angle <= 2e-4)
    )
    collision_success = valid & np.all(depth <= collision.penetration_tolerance, axis=1)
    joint_success = valid & np.all(joint_margin >= -1e-6, axis=1)
    velocity_success = valid & np.all(velocity_margin >= -1e-3, axis=1)
    stored_velocity_success = valid & np.all(abs(reference.joint_velocity-velocity) <= 1e-6, axis=1)
    ground_success = valid & np.all(ground >= -0.001, axis=1)
    # 完整诊断只涵盖本里程碑已检查的运动学与几何项目，绝不表示动力学可行。
    full_validation = foot_success & independent_success & collision_success & joint_success & velocity_success & stored_velocity_success & ground_success
    optimization = np.asarray(diag["optimization_success"], dtype=bool)
    native = np.asarray(diag.get("native_ik_success", np.ones(n, dtype=bool)), dtype=bool)
    reference_success = native & optimization & tracking_success & full_validation
    diag.update(
        independent_foot_position=feet,
        independent_foot_quaternion=quaternions,
        independent_com_position=com,
        independent_foot_error=independent_foot_error,
        independent_foot_orientation_error=independent_foot_angle,
        independent_com_error=independent_com_error,
        independent_root_error=independent_root_error,
        independent_root_orientation_error=independent_root_angle,
        foot_position_error=foot_error,
        foot_orientation_error=foot_angle,
        support_foot_position_error=np.where(contacts, foot_error, np.nan),
        swing_foot_position_error=np.where(~contacts, foot_error, np.nan),
        support_foot_orientation_error=np.where(contacts, foot_angle, np.nan),
        swing_foot_orientation_error=np.where(~contacts, foot_angle, np.nan),
        com_error_xyz=com_error,
        com_error_norm=np.linalg.norm(com_error, axis=1),
        com_error_xy=np.linalg.norm(com_error[:, :2], axis=1),
        com_error_z=com_error[:, 2],
        root_error_xyz=root_error,
        root_error_norm=root_distance,
        root_orientation_error=root_angle,
        joint_limit_margin=joint_margin,
        joint_velocity_margin=velocity_margin,
        joint_velocity_actual=velocity,
        joint_acceleration=acceleration,
        joint_posture_deviation=q-posture_prior,
        root_velocity=root_velocity,
        root_acceleration=root_acceleration,
        root_angular_velocity=root_omega,
        com_velocity=derivative(com, time),
        foot_ground_min_z=ground,
        collision_depth=depth,
        collision_pair_distance=pair_distance,
        support_margin=margin,
        foot_constraint_success=foot_success,
        tracking_success=tracking_success,
        independent_fk_success=independent_success,
        collision_success=collision_success,
        joint_limit_success=joint_success,
        joint_velocity_success=velocity_success,
        stored_joint_velocity_success=stored_velocity_success,
        ground_success=ground_success,
        full_validation_success=full_validation,
        reference_success=reference_success,
        ik_success=reference_success,
    )
    if motion_prior:
        diag["root_guide_tracking_success"] = (valid & (root_distance <= root_position_tolerance_m)
                                                & (root_angle <= root_orientation_tolerance_rad))
        reference.metadata["motion_prior_soft_root"] = True
    masks = {"": np.ones(n, dtype=bool)}
    prep = float(reference.metadata.get("pre_shift_duration_s", 0))
    if prep > 0:
        masks["pre_shift_"] = time <= time[0]+prep+1e-10
    metrics = {}
    for prefix, mask in masks.items():
        selected_contacts = contacts[mask]
        metrics.update({
            prefix+"frames": int(mask.sum()),
            prefix+"com_error_rmse_m": _rms(np.linalg.norm(com_error[mask], axis=1)),
            prefix+"com_error_max_m": _maximum(np.linalg.norm(com_error[mask], axis=1)),
            prefix+"com_xy_rmse_m": _rms(np.linalg.norm(com_error[mask, :2], axis=1)),
            prefix+"com_z_rmse_m": _rms(com_error[mask, 2]),
            prefix+"foot_position_rmse_m": _rms(foot_error[mask]),
            prefix+"foot_position_max_m": _maximum(foot_error[mask]),
            prefix+"foot_orientation_max_rad": _maximum(foot_angle[mask]),
            prefix+"support_foot_position_max_m": _maximum(foot_error[mask][selected_contacts]),
            prefix+"swing_foot_position_max_m": _maximum(foot_error[mask][~selected_contacts]),
            prefix+"root_position_rmse_m": _rms(root_distance[mask]),
            prefix+"root_position_max_m": _maximum(root_distance[mask]),
            prefix+"root_xy_max_m": _maximum(np.linalg.norm(root_error[mask, :2], axis=1)),
            prefix+"root_z_max_m": _maximum(abs(root_error[mask, 2])),
            prefix+"root_orientation_max_rad": _maximum(root_angle[mask]),
            prefix+"joint_velocity_max_rad_s": _maximum(abs(velocity[mask])),
            prefix+"joint_acceleration_max_rad_s2": _maximum(abs(acceleration[mask])),
            prefix+"root_velocity_max_m_s": _maximum(np.linalg.norm(root_velocity[mask], axis=1)),
            prefix+"root_angular_velocity_max_rad_s": _maximum(np.linalg.norm(root_omega[mask], axis=1)),
            prefix+"joint_limit_margin_min_rad": _minimum(joint_margin[mask]),
            prefix+"joint_posture_deviation_max_rad": _maximum(abs(q[mask]-posture_prior[mask])),
            prefix+"joint_velocity_margin_min_rad_s": _minimum(velocity_margin[mask]),
            prefix+"collision_depth_max_m": _maximum(depth[mask]),
            prefix+"collision_frames": int(np.sum(~collision_success[mask])),
            prefix+"ground_penetration_max_m": max(0.0, -_minimum(ground[mask])),
            prefix+"optimization_success_rate": float(np.mean(optimization[mask])),
            prefix+"foot_constraint_success_rate": float(np.mean(foot_success[mask])),
            prefix+"tracking_success_rate": float(np.mean(tracking_success[mask])),
            prefix+"full_validation_success_rate": float(np.mean(full_validation[mask])),
            prefix+"reference_success_rate": float(np.mean(reference_success[mask])),
        })
    metrics.update(
        independent_fk_position_max_m=_maximum(independent_foot_error),
        independent_fk_orientation_max_rad=_maximum(independent_foot_angle),
        independent_com_error_max_m=_maximum(independent_com_error),
        independent_root_position_max_m=_maximum(independent_root_error),
        independent_root_orientation_max_rad=_maximum(independent_root_angle),
        support_margin_min_m=_minimum(margin),
        initial_joint_delta_rad=_maximum(abs(q[0]-initial_joint)),
        initial_root_delta_m=float(np.linalg.norm(reference.root_position[0]-initial_root)),
        initial_root_orientation_delta_rad=float(quaternion_error(reference.root_quaternion[0], initial_orientation)),
    )
    reference.metadata.update({"metric_"+name: value for name, value in metrics.items()})
    reference.metadata.update(
        validation_passed=bool(reference_success.all()),
        kinematic_passed=bool((foot_success & independent_success & joint_success & velocity_success & stored_velocity_success & ground_success).all()),
        tracking_passed=bool(tracking_success.all()),
        optimization_passed=bool(optimization.all()),
        collision_checked_post_hoc=True,
        collision_constrained_optimization=False,
        dynamic_feasibility_established=False,
        tracking_tolerance_m=tracking_tolerance_m,
        root_position_tolerance_m=root_position_tolerance_m,
        root_orientation_tolerance_rad=root_orientation_tolerance_rad,
        collision_pair_names=collision.pair_names,
        collision_pair_categories=collision.pair_categories,
        collision_categories=collision.categories,
        collision_penetration_tolerance_m=collision.penetration_tolerance,
        independent_validation_s=perf_counter()-started,
    )
    return metrics


def build_reference(
    source: MotionReference,
    m31: dict,
    q27: np.ndarray,
    achieved: dict,
    solverdiag: dict,
    backend_joint_names,
    model,
    *,
    tracking_tolerance_m=0.002,
    root_position_tolerance_m=0.25,
    root_orientation_tolerance_rad=0.10,
):
    """保留 M2 契约并增加版本字段；目标和实际 FK 从不同输入分别保存。"""
    time = np.asarray(m31["time"], dtype=float)
    n = len(time)
    index = np.asarray(m31["baseline_source_index"], dtype=int)
    if index.shape != (n,) or np.any(index < 0) or np.any(index >= len(source.time)):
        raise ValueError("M3.1 原参考对齐索引无效")
    if not np.asarray(m31["feasible"], dtype=bool).all():
        raise ValueError("不能将 planning-infeasible 的 M3.1 目标标为优化成功输入")
    if "optimization_success" not in solverdiag:
        raise ValueError("必须显式提供逐帧 optimization_success，不能从正常退出推断")
    if np.asarray(solverdiag["optimization_success"]).shape != (n,):
        raise ValueError("optimization_success 必须为逐帧数组")
    q27 = np.asarray(q27, dtype=float)
    if q27.shape != (n, 27):
        raise ValueError("完整优化状态必须是 [T,27]")
    joint_position = actuated_positions(q27, backend_joint_names, model)
    velocity, _ = joint_derivatives(joint_position, time)
    metadata = {name: value for name, value in source.metadata.items() if not (
        name.startswith("metric_") or name.startswith("check_") or name.startswith("timing_")
    )}
    for name in ("validation_passed", "kinematic_passed", "generation_s", "generation_frames_s", "evaluation_s"):
        metadata.pop(name, None)
    metadata.update(
        metadata_version="m3_2",
        extended_schema_version="roban_whole_body_optimization_m3_2",
        generator="curobo_native_ik_plus_nullspace_sequential_qp",
        solver_joint_names=np.asarray(backend_joint_names),
        pre_shift_duration_s=float(np.asarray(m31.get("meta__pre_shift_duration_s", 0))),
        optimization_failure_semantics="finite_best_candidate_is_not_success",
        success_mask_semantics="native_ik_and_optimization_and_tracking_and_full_validation",
    )
    diag = {}
    for name, values in solverdiag.items():
        values = np.asarray(values)
        if values.dtype.kind == "O":
            raise ValueError(f"求解诊断 {name} 需要非对象数组")
        diag[name] = values.copy()
    diag.update(
        native_ik_success=np.asarray(source.diagnostics["ik_success"])[index].copy(),
        optimization_success=np.asarray(solverdiag["optimization_success"], dtype=bool),
        ik_success=np.zeros(n, dtype=bool),
        solver_joint_position=q27.copy(),
        baseline_source_time=np.asarray(m31["baseline_source_time"]).copy(),
        baseline_source_index=index.copy(),
        com_target=np.asarray(m31["position"]).copy(),
        com_achieved=np.asarray(achieved["com_position"]).copy(),
        root_target=np.asarray(m31["root_position"]).copy(),
        root_achieved=np.asarray(achieved["root_position"]).copy(),
        root_prior_position=np.asarray(m31["root_position"]).copy(),
        root_prior_quaternion=np.asarray(source.diagnostics["root_prior_quaternion"])[index].copy(),
        m2_com_position=np.asarray(source.com_position)[index].copy(),
        m2_root_position=np.asarray(source.root_position)[index].copy(),
        m2_root_quaternion=np.asarray(source.root_quaternion)[index].copy(),
        m2_joint_position=np.asarray(source.joint_position)[index].copy(),
        m31_support_mode=np.asarray(m31["support_mode"]).copy(),
    )
    for foot, side in enumerate(("left", "right")):
        diag[side+"_target_position"] = np.asarray(m31["foot_position"])[:, foot].copy()
        diag[side+"_target_quaternion"] = np.asarray(m31["foot_quaternion"])[:, foot].copy()
    diag["step_lift_off_time"] = np.asarray(m31["lift_off_time"]).copy()
    diag["step_touchdown_time"] = np.asarray(m31["touchdown_time"]).copy()
    diag["step_foot_id"] = np.asarray(m31["swing_foot"]).copy()
    root_quaternion = continuous_quaternions(achieved["root_quaternion"])
    foot_quaternion = np.stack([
        continuous_quaternions(np.asarray(achieved["foot_quaternion"])[:, foot])
        for foot in range(2)
    ], axis=1)
    reference = MotionReference(
        time=time.copy(),
        root_position=np.asarray(achieved["root_position"]).copy(),
        root_quaternion=root_quaternion,
        joint_position=joint_position,
        joint_velocity=velocity,
        left_foot_position=np.asarray(achieved["foot_position"])[:, 0].copy(),
        left_foot_quaternion=foot_quaternion[:, 0],
        right_foot_position=np.asarray(achieved["foot_position"])[:, 1].copy(),
        right_foot_quaternion=foot_quaternion[:, 1],
        com_position=np.asarray(achieved["com_position"]).copy(),
        left_contact=np.asarray(m31["contacts"])[:, 0].astype(bool),
        right_contact=np.asarray(m31["contacts"])[:, 1].astype(bool),
        left_support_weight=np.asarray(m31["support_weight"])[:, 0].copy(),
        right_support_weight=np.asarray(m31["support_weight"])[:, 1].copy(),
        gait_phase=np.asarray(source.gait_phase)[index].copy(),
        metadata=metadata,
        diagnostics=diag,
    )
    independent_diagnostics(
        reference, model, tracking_tolerance_m=tracking_tolerance_m,
        root_position_tolerance_m=root_position_tolerance_m,
        root_orientation_tolerance_rad=root_orientation_tolerance_rad,
    )
    reference.validate_structure(allow_failures=True)
    return reference


def plot_optimization(reference, path: Path):
    """一张综合图覆盖十四类诊断，明确区分 M2、期望 CoM 与实际 FK。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"保留既有优化图：{path}")
    t, d, m = reference.time, reference.diagnostics, reference.metadata
    fig, axes = plt.subplots(7, 2, figsize=(18, 25), constrained_layout=True)
    axes = axes.ravel()
    colors = ("tab:red", "tab:green", "tab:blue")
    for dim, (label, color) in enumerate(zip("XYZ", colors)):
        axes[0].plot(t, d["m2_com_position"][:, dim], color=color, ls=":", alpha=.55, label=f"M2 {label}")
        axes[0].plot(t, d["com_target"][:, dim], color=color, ls="--", label=f"M3.1 desired {label}")
        axes[0].plot(t, reference.com_position[:, dim], color=color, label=f"M3.2 FK {label}")
        axes[1].plot(t, d["com_error_xyz"][:, dim]*1000, color=color, label=label)
        axes[2].plot(t, d["root_target"][:, dim], color=color, ls="--", label=f"Target {label}")
        axes[2].plot(t, reference.root_position[:, dim], color=color, label=f"FK {label}")
    axes[1].plot(t, d["com_error_norm"]*1000, color="black", label="Norm")
    axes[1].axhline(m["tracking_tolerance_m"]*1000, color="grey", ls=":")
    axes[3].plot(t, d["root_orientation_error"], label="SO(3) shortest angle")
    axes[3].axhline(m["root_orientation_tolerance_rad"], color="grey", ls=":")
    for foot, side in enumerate(("Left", "Right")):
        axes[4].plot(t, d["foot_position_error"][:, foot]*1000, label=side)
        axes[5].plot(t, d["foot_orientation_error"][:, foot], label=side)
        axes[9].step(t, getattr(reference, side.lower()+"_contact").astype(int)+(1.3 if foot else 0), where="post", label=side)
    axes[4].axhline(1, color="grey", ls=":")
    axes[5].axhline(.01, color="grey", ls=":")
    axes[6].plot(t, reference.joint_position, linewidth=.7)
    axes[7].plot(t, reference.joint_velocity, linewidth=.7)
    axes[8].plot(t, d["joint_acceleration"], linewidth=.7)
    axes[10].plot(t, d["joint_limit_margin"], linewidth=.7)
    axes[10].axhline(0, color="black", ls=":")
    # 历史数组按单独一维字段保存，允许每帧迭代数不同而不使用对象数组。
    history_iteration = d.get("history_iteration")
    history_objective = d.get("history_objective")
    history_frame = d.get("history_frame")
    if history_iteration is not None and history_objective is not None and history_frame is not None:
        frames = np.unique(history_frame)
        selected = frames[np.unique(np.linspace(0, len(frames)-1, min(6, len(frames))).astype(int))] if len(frames) else []
        for frame in selected:
            mask = history_frame == frame
            axes[11].semilogy(np.asarray(history_iteration)[mask], np.maximum(np.asarray(history_objective)[mask], 1e-16), label=f"Frame {frame}")
    else:
        axes[11].plot(t, d.get("iterations", np.zeros(len(t))), label="SQP iterations / frame")
    if "history_qp_objective" in d:
        axes[12].plot(d["history_qp_objective"], label="QP objective")
    for name in ("history_linear_constraint_residual", "history_jz_residual", "history_constraint_residual"):
        if name in d:
            axes[12].plot(d[name], label=name.removeprefix("history_"))
    timing_found = False
    for name, values in d.items():
        values = np.asarray(values)
        if values.shape == t.shape and (name.endswith("_s") or name.endswith("_ms")) and any(token in name for token in ("time", "wall", "fk", "jacobian", "qp", "svd", "validation", "transfer")):
            axes[13].plot(t, values*(1 if name.endswith("_ms") else 1000), label=name)
            timing_found = True
    if not timing_found:
        axes[13].text(.03, .6, "Timing fields are retained in the NPZ", transform=axes[13].transAxes)
    labels = [
        ("CoM: original M2 / M3.1 desired / M3.2 achieved", "Position (m)"),
        ("Independent CoM tracking error", "Error (mm)"),
        ("TCRS Root target versus achieved Root", "Position (m)"),
        ("Root orientation error", "Angle (rad)"),
        ("Independent left/right foot position error", "Error (mm)"),
        ("Independent left/right foot orientation error", "Angle (rad)"),
        ("21 actuated joint positions", "Position (rad)"),
        ("Joint velocities, actual reference timestep", "Velocity (rad/s)"),
        ("Joint accelerations, finite differences", "Acceleration (rad/s2)"),
        ("Actual contact schedule; swing foot is not a contact", "Contact (offset)"),
        ("Signed margin to true actuated joint limits", "Margin (rad)"),
        ("SQP convergence: representative frames", "Objective"),
        ("QP objective and linear constraint diagnostics", "Value"),
        ("Measured optimization timing", "Latency (ms)"),
    ]
    prep = float(m.get("pre_shift_duration_s", 0))
    for index, (ax, (title, ylabel)) in enumerate(zip(axes, labels)):
        ax.set(title=title, ylabel=ylabel, xlabel="Iteration / history entry" if index in (11, 12) else "Time (s)")
        ax.grid(alpha=.2)
        if index not in (11, 12) and prep:
            ax.axvline(prep, color="black", ls=":", alpha=.45)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7, ncol=3 if index in (0, 2) else 2)
    fig.suptitle(
        f"M3.2 {m.get('scenario', '')}: desired and achieved kinematics\n"
        f"Optimization {100*np.mean(d['optimization_success']):.1f}% | "
        f"Tracking {100*np.mean(d['tracking_success']):.1f}% | "
        f"Full checked validation {100*np.mean(d['full_validation_success']):.1f}%\n"
        "Collision checked after optimization; no dynamics or physical walking validation",
        fontsize=14,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
