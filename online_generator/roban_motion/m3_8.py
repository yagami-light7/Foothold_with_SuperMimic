"""复跑 F2 基线并仅对两档 CoM 软目标执行相同的独立验收。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .dynamics import DynamicsSettings, analyze_reference, required_floor_wrench, summarize, support_samples
from .m3_4 import _atomic_npz
from .m3_5 import _dynamics_contract
from .m3_7 import _write_table
from .optimization.ablation_analysis import _store_dynamics
from .optimization.diagnostics import independent_diagnostics
from .optimization.m36_solver import M36Solver, UpperBodySettings
from .optimization.whole_body_optimizer import ObjectiveWeights, OptimizerSettings
from .reference import MotionReference, derivative, quaternion_error
from .robot import RobanModel
from .support_geometry import signed_polygon_margin


BASELINE = Path("outputs/m3_7_1/forward/F2")
OUTPUT = Path("outputs/m3_8_a")
SOURCE_CONFIG = Path("configs/m3_6.yaml")


def _check_inputs(ref, foot):
    """使用首轮足规划档案核对全部脚目标、权重、事件和时间格。"""
    d = ref.diagnostics
    contact = np.column_stack((ref.left_contact, ref.right_contact))
    weight = np.column_stack((ref.left_support_weight, ref.right_support_weight))
    pairs = {"time": ref.time, "contacts": contact, "support_weight": weight,
             "position": np.stack((d["left_target_position"], d["right_target_position"]), axis=1),
             "quaternion": np.stack((d["left_target_quaternion"], d["right_target_quaternion"]), axis=1),
             "lift_off_time": d["step_lift_off_time"], "touchdown_time": d["step_touchdown_time"],
             "swing_foot": d["step_foot_id"]}
    if not all(np.array_equal(value, foot[key]) for key, value in pairs.items()):
        raise ValueError("参考修改了 F2 足目标、接触、支撑权重或事件")


def _centroidal_diagnostics(reference, dynamics, settings, record):
    """用力学验收的相内导数重算 CoM 和所需净 CoP，包括无力解的帧。"""
    model, data = dynamics.model, dynamics.data
    base = model.body(dynamics.robot.base).id
    polygons = dynamics.support_polygons_local
    inner = support_samples(polygons, settings.support_directions)
    n = len(reference.time)
    com_velocity, com_acceleration, momentum, momentum_rate = (np.full((n, 3), np.nan) for _ in range(4))
    cop, cop_without_momentum = (np.full((n, 2), np.nan) for _ in range(2))
    margin, full_margin = np.full(n, np.nan), np.full(n, np.nan)
    com_jacobian, momentum_map = np.empty((3, model.nv)), np.empty((3, model.nv))
    for i in np.flatnonzero(record["derivative_valid"]):
        velocity = record["velocity"][i]
        frame = dynamics.frame(record["qpos"][i], velocity, record["acceleration"][i])
        active = np.flatnonzero(record["contacts"][i])
        origin, force, moment = required_floor_wrench(frame, dynamics.root_dof_indices, active[0])
        center = data.subtree_com[base].copy()
        np.testing.assert_allclose(center, reference.com_position[i], atol=2e-5, rtol=0.)
        mujoco.mj_jacSubtreeCom(model, data, com_jacobian, base)
        mujoco.mj_angmomMat(model, data, momentum_map, base)
        com_velocity[i] = com_jacobian @ velocity
        com_acceleration[i] = force/dynamics.mass_kg + model.opt.gravity
        momentum[i] = momentum_map @ velocity
        momentum_rate[i] = moment - np.cross(center-origin, force)
        if force[2] <= 1e-5:
            continue
        cop[i] = origin[:2] + np.array([-moment[1], moment[0]])/force[2]
        cop_without_momentum[i] = center[:2] - center[2]*force[:2]/force[2]
        for contours, result in ((inner, margin), (polygons, full_margin)):
            hull = np.concatenate([frame.sole_position[j, :2] +
                                   (contours[j] @ frame.sole_rotation[j].T)[:, :2] for j in active])
            result[i] = signed_polygon_margin(hull, cop[i])
    reference.diagnostics.update(
        dynamics_com_velocity=com_velocity, dynamics_com_acceleration=com_acceleration,
        centroidal_angular_momentum=momentum, centroidal_angular_momentum_rate=momentum_rate,
        required_cop_xy_m=cop, required_cop_without_momentum_xy_m=cop_without_momentum,
        required_cop_margin_m=margin, required_cop_full_margin_m=full_margin,
        dynamics_derivative_valid=record["derivative_valid"],
    )


def _summarize(ref, baseline, guide, case, record):
    d, b = ref.diagnostics, baseline.diagnostics
    single = record["contacts"].sum(axis=1) == 1
    outside = d["required_cop_margin_m"] < -1e-7
    failed = d["dy_failure_reason"]
    upper = np.isin(ref.metadata["joint_names"], ref.metadata["upper_joint_names"])
    guide_error = ref.com_position[:, :2] - guide["position"][:, :2]
    root_delta = ref.root_position - baseline.root_position
    leg_delta = ref.joint_position[:, ~upper] - baseline.joint_position[:, ~upper]
    torque = d["dy_torque_margin_nm"][record["qp_feasible"]]
    first = np.flatnonzero(~record["contact_and_dynamics_valid"])
    cop_momentum = d["required_cop_xy_m"]-d["required_cop_without_momentum_xy_m"]
    acceleration_error = d["dynamics_com_acceleration"][:, :2]-guide["acceleration"][:, :2]
    peak_growth = {key: np.max(abs(d[key][:, ~upper]), axis=0)-np.max(abs(b[key][:, ~upper]), axis=0)
                   for key in ("joint_velocity_actual", "joint_acceleration")}

    def peak_norm(series):
        values = np.linalg.norm(series, axis=-1)
        return float(np.max(values[np.isfinite(values)])) if np.isfinite(values).any() else None

    def rmse_norm(series):
        values = np.sum(series**2, axis=-1)
        return float(np.sqrt(np.mean(values[np.isfinite(values)]))) if np.isfinite(values).any() else None

    tracking_rms, tracking_peak = rmse_norm(guide_error), peak_norm(guide_error)

    return dict(
        variant=case, frames=len(ref.time), single_support_frames=int(single.sum()),
        kinematic_frames=int(d["full_validation_success"].sum()), sqp_frames=int(d["converged"].sum()),
        reference_frames=int(d["reference_success"].sum()),
        valid_dynamics_derivative_frames=int(record["derivative_valid"].sum()),
        joint_position_frames=int(d["joint_limit_success"].sum()), joint_velocity_frames=int(d["joint_velocity_success"].sum()),
        contact_kinematics_frames=int(record["contact_kinematics_valid"].sum()),
        inverse_dynamics_frames=int(record["qp_feasible"].sum()),
        combined_frames=int(record["contact_and_dynamics_valid"].sum()),
        combined_ratio=float(record["contact_and_dynamics_valid"].mean()),
        single_dynamics_frames=int((single & record["qp_feasible"]).sum()),
        single_combined_frames=int((single & record["contact_and_dynamics_valid"]).sum()),
        single_combined_ratio=float(record["contact_and_dynamics_valid"][single].mean()),
        single_coarse_derivative_force_pass_frames=int((single & d["dy_sensitivity_feasible"]).sum()),
        cop_outside_frames=int(outside.sum()), single_cop_outside_frames=int((outside & single).sum()),
        cop_max_outside_mm=max(0., -1e3*float(np.nanmin(d["required_cop_margin_m"]))),
        single_cop_max_outside_mm=max(0., -1e3*float(np.nanmin(d["required_cop_margin_m"][single]))),
        single_cop_p95_outside_mm=float(np.nanpercentile(np.maximum(0., -1e3*d["required_cop_margin_m"][single]), 95)),
        cop_failure_frames=int(np.count_nonzero(failed == "aggregate_cop_outside")),
        friction_failure_frames=int(np.count_nonzero(failed == "aggregate_friction_limit")),
        single_friction_failure_frames=int(np.count_nonzero(single & (failed == "aggregate_friction_limit"))),
        effort_failure_frames=int(np.count_nonzero(failed == "actuator_effort_limit")),
        min_success_torque_margin_nm=float(np.nanmin(torque)) if torque.size else None,
        first_combined_failure_s=ref.time[first[0]] if first.size else None,
        foot_peak_mm=1e3*float(np.max(d["foot_position_error"])),
        foot_angle_peak_rad=float(np.max(d["foot_orientation_error"])),
        com_tracking_rmse_mm=None if tracking_rms is None else 1e3*tracking_rms,
        com_tracking_peak_mm=None if tracking_peak is None else 1e3*tracking_peak,
        actual_com_shift_peak_mm=1e3*peak_norm(ref.com_position[:, :2]-baseline.com_position[:, :2]),
        com_speed_peak_m_s=peak_norm(d["dynamics_com_velocity"]),
        com_acceleration_peak_m_s2=peak_norm(d["dynamics_com_acceleration"]),
        single_com_xy_acceleration_error_rmse_m_s2=rmse_norm(acceleration_error[single]),
        single_momentum_cop_term_rmse_mm=1e3*rmse_norm(cop_momentum[single]),
        momentum_peak_kg_m2_s=peak_norm(d["centroidal_angular_momentum"]),
        momentum_rate_peak_nm=peak_norm(d["centroidal_angular_momentum_rate"]),
        root_xy_deviation_peak_mm=1e3*peak_norm(root_delta[:, :2]),
        root_z_deviation_peak_mm=1e3*float(np.max(abs(root_delta[:, 2]))),
        root_angle_deviation_peak_rad=float(np.max(quaternion_error(ref.root_quaternion, baseline.root_quaternion))),
        leg_deviation_rms_rad=float(np.sqrt(np.mean(leg_delta**2))), leg_deviation_peak_rad=float(np.max(abs(leg_delta))),
        upper_source_peak_rad=float(np.max(abs(ref.joint_position[:, upper]-b["posture_prior"][:, upper]))),
        root_speed_peak_m_s=peak_norm(d["root_velocity"]), root_acceleration_peak_m_s2=peak_norm(d["root_acceleration"]),
        root_angular_speed_peak_rad_s=peak_norm(d["root_angular_velocity"]),
        root_angular_acceleration_peak_rad_s2=peak_norm(derivative(d["root_angular_velocity"], ref.time)),
        leg_speed_peak_rad_s=float(np.max(abs(d["joint_velocity_actual"][:, ~upper]))),
        leg_acceleration_peak_rad_s2=float(np.max(abs(d["joint_acceleration"][:, ~upper]))),
        max_increase_in_leg_joint_speed_peak_rad_s=max(0., float(peak_growth["joint_velocity_actual"].max())),
        max_increase_in_leg_joint_acceleration_peak_rad_s2=max(0., float(peak_growth["joint_acceleration"].max())),
    )


def run(output):
    from .m38_com import build_guide
    from .m38_sqp import cost_contract, record_baseline_costs, refine_reference

    output = Path(output)
    old_outputs = (Path("outputs/m3_7_1").resolve(), Path("outputs/m3_7").resolve())
    if any(p == output.resolve() or p in output.resolve().parents for p in old_outputs):
        raise ValueError("M3.8-A 须使用与历史实验分离的目录")
    config = yaml.safe_load(SOURCE_CONFIG.read_text())
    weights = ObjectiveWeights(**config["weights"])
    settings = OptimizerSettings(**yaml.safe_load(Path(config["solver_config"]).read_text())["settings"])
    upper = UpperBodySettings(mode="preserve", **config["upper"])
    model = RobanModel()
    solver = M36Solver(model, settings=settings, weights=weights, upper=upper)
    dynamics, effort = _dynamics_contract(model, Path(config["newton_config"]))
    validation = DynamicsSettings()
    baseline = MotionReference.load(BASELINE/"reference.npz")
    with np.load(BASELINE/"foot_trajectory.npz", allow_pickle=False) as source:
        foot = dict(source.items())
    _check_inputs(baseline, foot)
    independent_diagnostics(baseline, model, motion_prior=True)
    prep = baseline.metadata["pre_shift_duration_s"]
    baseline_record = analyze_reference(baseline, dynamics, validation, effort, prep)
    for key, count in (("qp_feasible", 104), ("contact_kinematics_valid", 256), ("contact_and_dynamics_valid", 104)):
        if baseline_record[key].sum() != count or not np.array_equal(baseline_record[key], baseline.diagnostics["dy_"+key]):
            raise RuntimeError(f"F2 基线的 {key} 与 M3.7.1 不一致，暂停权重实验")
    print("A 基线复验匹配：力解 104，接触 256，联合 104。", flush=True)

    guide = build_guide(baseline, foot, solver, friction_coefficient=validation.friction)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_npz(output/"com_guide.npz", lambda path: np.savez_compressed(path, **guide))
    variants = "ABC" if np.asarray(guide["feasible"]).all() else "A"
    config_record = dict(reference=str(BASELINE/"reference.npz"), foot_plan=str(BASELINE/"foot_trajectory.npz"),
                         case="F2", source="forward_012", step_length_m=.17, step_frequency_hz=1., yaw_rate_rad_s=0.,
                         optimizer=asdict(settings), upper=asdict(upper), dynamics=asdict(validation),
                         effort_limit_nm=dict(zip(dynamics.joint_names, effort.tolist())),
                         variants={variant: cost_contract(variant, weights) for variant in "ABC"})
    (output/"config.yaml").write_text(yaml.safe_dump(config_record, allow_unicode=True, sort_keys=False))

    rows = []
    for variant in variants:
        if variant == "A":
            record = baseline_record
            ref = record_baseline_costs(baseline, guide["position"], weights) if variants == "ABC" else baseline
        else:
            ref = refine_reference(baseline, guide["position"], model, variant=variant,
                                   settings=settings, weights=weights, upper=upper)
            record = analyze_reference(ref, dynamics, validation, effort, prep)
        _check_inputs(ref, foot)
        _store_dynamics(ref, record, summarize(record | {"root_indices": dynamics.root_dof_indices},
                                               "F2", variant, validation))
        ref.metadata.update(m38_variant=variant, dy_model_mjcf=dynamics.audit["mjcf_path"],
                            dy_friction=validation.friction, dy_effort_limit_nm=effort)
        d = ref.diagnostics
        d.update(kinematic_valid=d["full_validation_success"], optimization_converged=d["converged"],
                 dynamics_feasible=d["dy_qp_feasible"])
        _centroidal_diagnostics(ref, dynamics, validation, record)
        path = output/variant/"reference.npz"
        path.parent.mkdir(exist_ok=True)
        _atomic_npz(path, lambda staged: ref.save(staged, allow_failures=True))
        com_cost = config_record["variants"][variant]["com_xy"]
        row = dict(variant=variant, step_length_m=config_record["step_length_m"],
                   step_frequency_hz=config_record["step_frequency_hz"], yaw_rate_rad_s=config_record["yaw_rate_rad_s"],
                   com_weight=com_cost["weight"], com_scale_m=com_cost["scale"],
                   com_weight_per_m2=com_cost["weight"]/com_cost["scale"]**2) | _summarize(
                       ref, baseline, guide, variant, record)
        if row["upper_source_peak_rad"] != 0:
            raise RuntimeError(f"{variant} 未精确保留原 Source 上身")
        rows.append(row)
        print(f"{variant} {row['reference_frames']}/{row['frames']} 参考有效，"
              f"接触与力解 {row['combined_frames']} 帧，其中单支撑 {row['single_combined_frames']} 帧。", flush=True)
    _write_table(output/"comparison.csv", rows)
    if variants == "A":
        raise RuntimeError("CoM 规划未通过验收，已保留 CoM 规划诊断与复验基线")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
