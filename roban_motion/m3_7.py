"""用统一 Roban 动作先验与独立步态生成九条平地全身参考。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from .footstep import quaternion_yaw
from .gait import GaitConfig, GaitParameters, SwingEvent
from .m3_4 import _atomic_npz
from .m3_5 import _attach_dynamics, _dynamics_contract
from .m3_6 import generate
from .m36_library import MotionLibrary, align_motion
from .m36_root import reconstruct_root_guide
from .optimization.m36_solver import M36Solver, UpperBodySettings
from .optimization.whole_body_optimizer import ObjectiveWeights, OptimizerSettings
from .reference import MotionReference, angular_velocity, derivative, joint_derivatives, quaternion_error
from .robot import RobanModel


def case_table(config):
    """50 Hz 网格上的整数交替周期保留真实离地、触地边界。"""
    cases = []
    for name, kind, length, ticks, yaw, swing_height in config["cases"]:
        steps = config["number_of_steps"]
        start, end = config["start_delay_s"], config["end_delay_s"]
        cases.append(dict(case_id=name, motion_type=kind, step_length_m=length, step_frequency_hz=50./ticks,
                          yaw_rate_rad_s=yaw, step_width_m=config["step_width_m"],
                          swing_ratio=config["swing_ratio"], swing_clearance_m=swing_height,
                          landing_clearance_m=config["landing_clearance_m"], start_delay_s=start,
                          end_delay_s=end, duration_s=round(start+steps*ticks/50.+end, 10),
                          number_of_steps=steps, source_clip_id=config["source_clip"],
                          preview_fraction=config["preview_fraction"]))
    if len(cases) != len({row["case_id"] for row in cases}):
        raise ValueError("实验 Case ID 必须唯一")
    return cases


def _case_path(output, case):
    return output/case["motion_type"]/case["case_id"]


def _write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def _peak(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return float(finite.max()) if finite.size else None


def _smallest(values):
    peak = _peak(-np.asarray(values))
    return -peak if peak is not None else None


def _norm_peak(values):
    return _peak(np.linalg.norm(values, axis=-1))


def _source_export(directory, clip, model):
    """保留原时间节点及原模型 FK，动作库视频不借用生成结果。"""
    directory.mkdir(parents=True, exist_ok=True)
    velocity, acceleration = joint_derivatives(clip.joint_position, clip.time)
    diag = dict(joint_acceleration=acceleration, support_clearance=clip.foot_ground_min_z,
                contact_confidence=clip.metadata["contact_confidence"])
    reference = MotionReference(
        clip.time, clip.root_position, clip.root_quaternion, clip.joint_position, velocity,
        clip.foot_position[:, 0], clip.foot_quaternion[:, 0], clip.foot_position[:, 1], clip.foot_quaternion[:, 1],
        clip.com_position, clip.contacts[:, 0], clip.contacts[:, 1], clip.support_weight[:, 0],
        clip.support_weight[:, 1], clip.phase[:, 0],
        dict(schema_version="roban_motion_v2", robot_model="roban_s22_0901", frame="world_Z_up_m",
             quaternion_order="wxyz", joint_names=model.joint_names, sample_rate_hz=50., scenario="SOURCE", source_clip_id=clip.prior_id),
        diag,
    )
    path = directory/"source.npz"
    if path.exists():
        existing = MotionReference.load(path)
        if existing.metadata["source_clip_id"] != clip.prior_id:
            raise ValueError("实验目录已有不同源片段，请指定新目录")
    else:
        _atomic_npz(path, reference.save)
    m = clip.metadata
    _write_json(directory/"metadata.json", dict(
        case_id="SOURCE", motion_type="forward", clip_id=clip.prior_id, source_class="motion_prior",
        source_path=m["source_path"], library_scene_id=m["scene_id"], frames=len(clip.time), sample_rate_hz=50.,
        duration_s=float(clip.time[-1]), step_length_m=m["step_length"], step_frequency_hz=m["step_frequency"],
        yaw_rate_rad_s=m["yaw_rate"], step_width_m=m["step_width_m"], number_of_steps=len(clip.events),
        contact_semantics="library_planned_labels",
        events=[dict(foot=str(step.foot_id), lift_off_s=float(step.lift_off_time),
                     touchdown_s=float(step.touchdown_time)) for step in clip.events]))


def _prepare(path, case, clip, robot):
    from .m37_foot import plan_feet

    command = GaitParameters(case["step_length_m"], case["step_frequency_hz"], case["swing_ratio"], case["yaw_rate_rad_s"])
    gait = GaitConfig(duration=case["duration_s"], start_delay=case["start_delay_s"], end_delay=case["end_delay_s"],
                      swing_height=case["swing_clearance_m"], first_swing=clip.events[0].foot_id)
    started = perf_counter()
    data = plan_feet(robot, command, gait, clip.root_position[0], clip.root_quaternion[0], clip.foot_position[0],
                     clip.foot_quaternion[0], step_width_m=case["step_width_m"], landing_clearance_m=case["landing_clearance_m"],
                     stance_centered=case.get("stance_centered", False))
    steps, events = data.pop("footsteps"), data.pop("events")
    if len(events) != case["number_of_steps"]:
        raise ValueError(f"{case['case_id']} 实测事件数与配置不一致")
    data.update(lift_off_time=np.array([step.lift_off_time for step in events]),
                touchdown_time=np.array([step.touchdown_time for step in events]),
                swing_foot=np.array([step.foot_id for step in events]), planning_s=perf_counter()-started)
    _write_json(path/"footsteps.json", [dict(
        foot=step.foot_id, lift_off_time_s=step.lift_off_time, touchdown_time_s=step.touchdown_time,
        position_m=step.target_position.tolist(), quaternion_wxyz=step.target_quaternion.tolist(),
        yaw_rad=float(quaternion_yaw(step.target_quaternion))) for step in steps])
    _atomic_npz(path/"foot_trajectory.npz", lambda staged: np.savez_compressed(staged, **data))
    print(f"{case['case_id']} 足预检：{np.count_nonzero(data['valid_frames'])}/{len(data['time'])}", flush=True)


def _solve(path, case, clip, solver, dynamics, effort):
    with np.load(path/"foot_trajectory.npz", allow_pickle=False) as archive:
        foot = dict(archive.items())
    if not foot["valid_frames"].all():
        raise ValueError(f"{case['case_id']} 足预检失败：{foot['failure_reason']}")
    events = tuple(SwingEvent(str(side), float(lo), float(td), i) for i, (side, lo, td) in enumerate(
        zip(foot["swing_foot"], foot["lift_off_time"], foot["touchdown_time"])))
    robot = solver.tasks.robot
    start = perf_counter()
    source = align_motion(clip, foot["time"], events, robot)
    timings = dict(alignment_s=perf_counter()-start, selection_s=0.)
    if not np.array_equal(source.contacts, foot["contacts"]):
        raise ValueError(f"{case['case_id']} phase_alignment_failed：目标接触无法和源事件对应")
    waist = source.joint_position[:, robot.joint_names.index("waist_yaw_joint")]
    initial = (clip.root_position[0], clip.root_quaternion[0])
    target = (foot["position"], foot["quaternion"], *initial)
    guide = reconstruct_root_guide(
        source.time, source.root_position, source.root_quaternion, source.foot_position, source.foot_quaternion,
        foot["position"], foot["quaternion"], foot["contacts"], foot["lift_off_time"], foot["touchdown_time"],
        foot["swing_foot"], solver.raw, strategy="preview", preview_fraction=case["preview_fraction"],
        support_weights=foot["support_weight"], support_height=foot["support_height"],
        initial_root=initial, source_waist_yaw=waist,
    )
    _atomic_npz(path/"root_guide.npz", lambda staged: np.savez_compressed(staged, time=source.time, **guide))
    # 导出目标接触与支撑权重，源相位仅作先验时间数据保留。
    phase = foot["phase"]
    if phase.ndim == 1:
        phase = np.stack((phase, (phase+.5)%1), axis=1)
    source = replace(source, support_weight=foot["support_weight"], phase=phase)
    reference = generate(solver, source, clip, target, guide, case["case_id"], "preview", "preserve", timings)
    reference.metadata.update(case, extended_schema_version="roban_independent_foot_m3_7",
                              target_source="independent_footstep_and_swing")
    reference.diagnostics.update(target_foot_velocity=foot["velocity"], target_foot_acceleration=foot["acceleration"],
                                 target_foot_angular_velocity=foot["angular_velocity"],
                                 target_foot_angular_acceleration=foot["angular_acceleration"],
                                 target_sole_clearance=foot["sole_clearance_m"], source_phase_aligned=True)
    _attach_dynamics(reference, dynamics, effort)
    d = reference.diagnostics
    d.update(kinematic_valid=d["full_validation_success"] & d["initial_alignment_ok"],
             optimization_converged=d["converged"], dynamics_feasible=d["dy_qp_feasible"])
    _atomic_npz(path/"reference.npz", lambda staged: reference.save(staged, allow_failures=True))
    return reference


def _summarize(path, case, ref):
    from .m36_analysis import _support_drift

    n, time, d = len(ref.time), ref.time, ref.diagnostics
    contact = np.column_stack((ref.left_contact, ref.right_contact))
    actual = np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)
    target = np.stack((d["left_target_position"], d["right_target_position"]), axis=1)
    target_quat = np.stack((d["left_target_quaternion"], d["right_target_quaternion"]), axis=1)
    source = d["source_foot_position"]
    source_speed = derivative(source, time)
    velocity = ref.joint_velocity
    upper = np.isin(ref.metadata["joint_names"], ref.metadata["upper_joint_names"])
    arm = np.char.startswith(np.asarray(ref.metadata["joint_names"], dtype=str), "zarm_")
    first, count = np.unique(d["status"][~d["reference_success"]], return_counts=True)
    kinetic = dict(frames=n, kinematic_valid=int(d["kinematic_valid"].sum()),
                   optimization_converged=int(d["optimization_converged"].sum()), formal_frames=int(d["reference_success"].sum()),
                   formal_reference=bool(d["reference_success"].all()), guide_feasible_frames=int(d["guide_root_guide_feasible"].sum()),
                   guide_projection=str(d["guide_root_z_projection_status"]),
                   failure_status=dict(zip(first.tolist(), count.tolist())),
                   foot_position_peak_mm=1e3*float(d["foot_position_error"].max()),
                   foot_orientation_peak_rad=float(d["foot_orientation_error"].max()),
                   support_drift_mm=1e3*_support_drift(actual, contact),
                   actual_swing_clearance_min_mm=_smallest(d["foot_ground_min_z"][~contact]*1e3),
                   actual_swing_clearance_peak_mm=_peak(d["foot_ground_min_z"][~contact]*1e3),
                   foot_ground_min_mm=_smallest(d["foot_ground_min_z"]*1e3),
                   source_to_target_foot_position_peak_m=_norm_peak(target-source),
                   target_foot_speed_peak_m_s=_norm_peak(d["target_foot_velocity"]),
                   source_foot_speed_peak_m_s=_norm_peak(source_speed),
                   target_foot_acceleration_peak_m_s2=_norm_peak(d["target_foot_acceleration"]),
                   source_foot_acceleration_peak_m_s2=_norm_peak(derivative(source_speed, time)),
                   target_foot_angular_speed_peak_rad_s=_norm_peak(d["target_foot_angular_velocity"]),
                   source_foot_angular_speed_peak_rad_s=max(_norm_peak(angular_velocity(d["source_foot_quaternion"][:, i], time)) for i in range(2)),
                   source_to_target_foot_angle_peak_rad=float(quaternion_error(d["source_foot_quaternion"], target_quat).max()),
                   source_swing_clearance_peak_mm=_peak(d["source_ground"][~contact]*1e3),
                   guide_root_speed_peak_m_s=_norm_peak(d["guide_root_velocity"]),
                   guide_root_acceleration_peak_m_s2=_norm_peak(d["guide_root_acceleration"]),
                   actual_root_speed_peak_m_s=_norm_peak(d["root_velocity"]),
                   actual_root_acceleration_peak_m_s2=_norm_peak(d["root_acceleration"]),
                   actual_root_angular_speed_peak_rad_s=_norm_peak(d["root_angular_velocity"]),
                   actual_root_horizontal_displacement_m=float(np.linalg.norm(ref.root_position[-1,:2]-ref.root_position[0,:2])),
                   actual_root_horizontal_excursion_m=_norm_peak(ref.root_position[:, :2]-ref.root_position[0, :2]),
                   actual_root_yaw_delta_rad=float(np.diff(np.unwrap(quaternion_yaw(ref.root_quaternion))[[0,-1]])[0]),
                   guide_root_position_error_peak_m=_peak(d["root_error_norm"]),
                   source_root_height_range_mm=1e3*float(np.ptp(d["source_root_position"][:,2])),
                   guide_root_height_range_mm=1e3*float(np.ptp(d["root_prior_position"][:,2])),
                   actual_root_height_range_mm=1e3*float(np.ptp(ref.root_position[:,2])),
                   joint_position_margin_min_rad=_smallest(d["joint_limit_margin"]),
                   joint_speed_peak_rad_s=_peak(abs(velocity)), joint_acceleration_peak_rad_s2=_peak(abs(d["joint_acceleration"])),
                   max_collision_depth_mm=_peak(d["collision_depth"]*1e3),
                   upper_prior_rmse_rad=float(np.sqrt(np.mean(d["joint_posture_deviation"][:, upper]**2))),
                   upper_prior_peak_rad=_peak(abs(d["joint_posture_deviation"][:, upper])),
                   arm_speed_peak_rad_s=_peak(abs(velocity[:, arm])), arm_acceleration_peak_rad_s2=_peak(abs(d["joint_acceleration"][:, arm])),
                   sqp_mean_ms=float(d["sqp_frame_total_s"].mean()*1e3), sqp_p95_ms=float(np.percentile(d["sqp_frame_total_s"],95)*1e3))
    force = d["dynamics_feasible"]
    labels, counts = np.unique(d["dy_failure_reason"][~force], return_counts=True)
    failures = np.flatnonzero(~force)
    dynamic = dict(frames=n, dynamics_feasible=int(force.sum()), dynamics_ratio=float(force.mean()),
                   contact_and_dynamics_valid=int(d["dy_contact_and_dynamics_valid"].sum()),
                   first_infeasible_s=float(time[failures[0]]) if failures.size else None,
                   failures=dict(zip(labels.tolist(), counts.tolist())),
                   floating_force_residual_peak_n=_peak(d["dy_root_force_residual_n"][force]),
                   floating_moment_residual_peak_nm=_peak(d["dy_root_moment_residual_nm"][force]),
                   torque_margin_min_nm=_smallest(d["dy_torque_margin_nm"][force]),
                   friction_margin_min=1.-_peak(d["dy_friction_utilization"][force]) if force.any() else None,
                   cop_margin_min_mm=_smallest(d["dy_cop_margin_m"][force]*1000.),
                   support_speed_peak_m_s=_peak(d["dy_support_linear_speed_m_s"]),
                   support_acceleration_peak_m_s2=_peak(d["dy_support_linear_acceleration_m_s2"]),
                   touchdown_impact_risk=bool(d["dy_touchdown_impact_risk"].any()),
                   com_speed_peak_m_s=_norm_peak(d["com_velocity"]), analysis_s=float(ref.metadata["dy_total_analysis_s"]))
    _write_json(path/"kinematics.json", kinetic)
    _write_json(path/"dynamics.json", dynamic)
    with (path/"footsteps.json").open() as stream:
        steps = json.load(stream)
    with np.load(path/"foot_trajectory.npz", allow_pickle=False) as foot:
        heading = foot["heading_yaw_rad"]
        target_yaw = float(heading[-1]-heading[0])
        target_stance_drift = _peak(foot["support_drift_m"])
    row = case | kinetic | dynamic | dict(first_lift_off_s=steps[0]["lift_off_time_s"],
                                          last_touchdown_s=steps[-1]["touchdown_time_s"], target_final_heading_delta_rad=target_yaw,
                                          target_stance_drift_mm=target_stance_drift*1000.,
                                          commanded_path_length_m=case["step_length_m"]*len(steps))
    for key in ("failure_status", "failures"):
        row[key] = " | ".join(f"{label}={count}" for label, count in row[key].items())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m3_7.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("feet", "solve", "figures", "all"), default="all")
    parser.add_argument("--stance-centered", action="store_true", help="M3.7.1：用初始站姿中点构造对称的落脚中心线")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    output = args.output or Path("outputs/m3_7_1" if args.stance_centered else cfg["output_directory"])
    protected = ("m2", "m3_1", "m3_2", "m3_3", "m3_4", "m3_5", "m3_6", "newton_validation")
    if args.stance_centered:
        protected += ("m3_7",)
    if any((Path("outputs")/key).resolve() in (output.resolve(), *output.resolve().parents) for key in protected):
        parser.error("M3.7 只能写入独立的实验目录")
    cases = case_table(cfg)
    if args.stance_centered:
        for case in cases:
            case["stance_centered"] = True
    for case in cases:
        file = _case_path(output, case)/"config.json"
        if file.is_file() and json.loads(file.read_text()) != case:
            raise ValueError(f"已有不同参数 {file}，请为另一次实验指定新的 --output")
        if not file.is_file():
            _write_json(file, case)
    _write_table(output/"tables"/"configurations.csv", cases)
    if args.stage in ("figures", "all", "feet"):
        from .m37_analysis import plot_feet, plot_results
    if args.stage == "figures":
        plot_feet(output, cases)
        plot_results(output, cases)
        return
    previous = yaml.safe_load(Path(cfg["m36_config"]).read_text())
    robot = RobanModel()
    source = MotionLibrary(robot, Path(previous["library"])).load(cfg["source_clip"])
    _source_export(output/"source", source, robot)
    if args.stage in ("feet", "all"):
        for case in cases:
            path = _case_path(output, case)
            if not (path/"foot_trajectory.npz").exists():
                _prepare(path, case, source, robot)
        if not args.stance_centered:
            plot_feet(output, cases)
    if args.stage in ("solve", "all"):
        settings = OptimizerSettings(**yaml.safe_load(Path(previous["solver_config"]).read_text())["settings"])
        solver = M36Solver(robot, settings=settings, weights=ObjectiveWeights(**previous["weights"]),
                           upper=UpperBodySettings(mode="preserve", **previous["upper"]))
        dynamics, effort = _dynamics_contract(robot, Path(previous["newton_config"]))
        rows = []
        for case in cases:
            path = _case_path(output, case)
            reference_path = path/"reference.npz"
            ref = MotionReference.load(reference_path, allow_failures=True) if reference_path.exists() else _solve(path, case, source, solver, dynamics, effort)
            row = _summarize(path, case, ref)
            rows.append(row)
            print(f"{case['case_id']} {row['frames']} 帧 | 运动学 {row['kinematic_valid']} | 正式 {row['formal_frames']} | 力与接触 {row['contact_and_dynamics_valid']}", flush=True)
        _write_table(output/"tables"/"validation.csv", rows)
    if args.stage == "all" and not args.stance_centered:
        plot_results(output, cases)


if __name__ == "__main__":
    main()
