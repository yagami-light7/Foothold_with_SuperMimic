"""在 CPU 上生成、验证并归档连续可变步态 Roban 参考。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from .dynamics import DynamicsSettings, analyze_reference, summarize
from .footstep import quaternion_yaw, rotate_xy
from .m3_4 import _atomic_npz, _pose_arrays
from .m3_5 import _dynamics_contract
from .m3_6 import _q27
from .m3_7 import _write_json, _write_table
from .m3_8 import _centroidal_diagnostics
from .m36_analysis import _support_drift
from .m39_gait import plan_continuous_feet
from .m39_root import continuous_root_guide
from .optimization.ablation_analysis import _store_dynamics
from .optimization.diagnostics import independent_diagnostics
from .optimization.m36_solver import M36Solver, MotionPriorTarget, UpperBodySettings
from .optimization.whole_body_optimizer import ObjectiveWeights, OptimizerSettings
from .reference import MotionReference, continuous_quaternions, derivative, joint_derivatives
from .robot import RobanModel


CONFIG = Path("configs/m3_9.yaml")


def _whole_body(solver, foot, prior, guide, standing, case, source_id):
    """连续热启动每个原始采样节点，保留独立复核所需的失败候选。"""
    time = foot["time"]
    root, root_q = guide["root_position"], guide["root_quaternion"]
    posture = _q27(solver, root, root_q, prior["joint_position"])
    dt = float(time[1]-time[0])
    pv = np.vstack((np.zeros(27), np.diff(posture, axis=0)/dt))
    pa = np.vstack((np.zeros((2, 27)), np.diff(posture, n=2, axis=0)/dt**2))
    model = solver.tasks.robot
    feet, foot_q = foot["position"], foot["quaternion"]
    link = np.stack([solver.raw.link_positions(feet[:, side], foot_q[:, side], side) for side in range(2)], axis=1)
    initial = _q27(solver, standing["root_position"], standing["root_quaternion"], standing["joint_position"])
    previous = older = None
    last_feasible = initial
    results, decisions = [], []
    started = perf_counter()
    for i in range(len(time)):
        target = MotionPriorTarget(link[i], foot_q[i], root[i], root_q[i], root[i],
                                   posture[i], pv[i], pa[i])
        result, decision = solver.solve(last_feasible, target, previous=previous, previous_previous=older,
                                        dt=dt, contacts=foot["contacts"][i], preserve_initial=i == 0,
                                        alternate=posture[i] if i else None)
        results.append(result)
        decisions.append(decision)
        older, previous = previous, (result.q.copy(), result.evaluation)
        if result.optimization_success and decision["task_feasible"]:
            last_feasible = previous[0]
    sqp_time = perf_counter()-started
    q27 = np.stack([row.q for row in results])
    np.testing.assert_array_equal(q27[0], initial)
    pose = _pose_arrays(results, solver.raw)
    joints = q27[:, solver.tasks.motor]
    speed, _ = joint_derivatives(joints, time)
    diagnostics = dict(
        solver_joint_position=q27, com_target=pose["com_position"], root_prior_position=root,
        root_height_prior=root[:, 2], root_prior_quaternion=root_q, posture_prior=prior["joint_position"],
        initial_root_position=standing["root_position"], initial_root_quaternion=standing["root_quaternion"],
        initial_joint_position=standing["joint_position"], initial_alignment_ok=np.full(len(time), guide["initial_alignment_ok"]),
        guide_feasible=guide["root_guide_feasible"], guide_reach_margin_m=guide["root_guide_reach_margin"],
        guide_z_projection_status=np.asarray(guide["root_z_projection_status"]),
        left_target_position=feet[:, 0], left_target_quaternion=foot_q[:, 0],
        right_target_position=feet[:, 1], right_target_quaternion=foot_q[:, 1],
        step_lift_off_time=foot["lift_off_time"], step_touchdown_time=foot["touchdown_time"],
        step_foot_id=foot["swing_foot"], target_foot_velocity=foot["velocity"],
        target_foot_acceleration=foot["acceleration"], target_foot_angular_velocity=foot["angular_velocity"],
        target_foot_angular_acceleration=foot["angular_acceleration"], target_sole_clearance=foot["sole_clearance_m"],
        foot_plan_valid=foot["valid_frames"], foot_plan_failure_reason=foot["failure_reason"],
        prior_phase=prior["phase"], prior_weight=prior["weight"],
    )
    diagnostics.update({key: foot[key] for key in (
        "phase", "phase_unwrapped_rad", "gait_state", "requested_command", "active_command",
        "effective_frequency_hz", "step_kind", "center_pose", "swing_progress", "step_start_frame",
    )})
    diagnostics.update({key: np.asarray([getattr(row, key) for row in results]) for key in
                        ("status", "converged", "optimization_success", "iterations")})
    diagnostics.update({"sqp_"+key: np.asarray([row[key] for row in decisions]) for key in
                        ("frame_total_s", "attempt_count", "total_iterations", "strict_stationary",
                         "projected_gradient", "task_feasible", "upper_prior_exact")})
    for key in ("mjcf_fk_s", "mjcf_jacobian_s", "qp_construction_s", "qp_solve_s",
                "nullspace_s", "nonlinear_validation_s", "fk_calls", "fk_cache_hits"):
        diagnostics["solver_"+key] = np.asarray([row.timings.get(key, 0.) for row in results])
    contact, support = foot["contacts"], foot["support_weight"]
    ref = MotionReference(
        time, pose["root_position"], continuous_quaternions(pose["root_quaternion"]), joints, speed,
        pose["foot_position"][:, 0], continuous_quaternions(pose["foot_quaternion"][:, 0]),
        pose["foot_position"][:, 1], continuous_quaternions(pose["foot_quaternion"][:, 1]),
        pose["com_position"], contact[:, 0], contact[:, 1], support[:, 0], support[:, 1], foot["phase"][:, 0],
        dict(scenario=case, case_id=case, source_clip_id=source_id, robot_model="roban_s22_0901",
             sample_rate_hz=50., duration_s=float(time[-1]), frame="world_Z_up_m", quaternion_order="wxyz",
             schema_version="roban_motion_v2", extended_schema_version="roban_continuous_gait_m3_9",
             foot_frame="sole_projection_of_link_origin", sole_offset_local=solver.raw.sole_offset,
             joint_names=model.joint_names, solver_joint_names=solver.names, upper_joint_names=solver.upper_names,
             weight_com=0., timing_sqp_s=sqp_time, supermimic_npz_v1=True),
        diagnostics,
    )
    independent_diagnostics(ref, model, motion_prior=True)
    diagnostics.update(
        kinematic_valid=diagnostics["full_validation_success"] & guide["initial_alignment_ok"],
        optimization_converged=diagnostics["converged"],
        com_acceleration=derivative(diagnostics["com_velocity"], time),
    )
    return ref


def _dynamics(ref, dynamics, effort):
    settings = DynamicsSettings()
    record = analyze_reference(ref, dynamics, settings, effort, 0.)
    stats = summarize(record | {"root_indices": dynamics.root_dof_indices}, ref.metadata["case_id"], "M3.9", settings)
    _store_dynamics(ref, record, stats)
    ref.diagnostics.update(dynamics_feasible=record["qp_feasible"], dy_cop_xy_m=record["cop_xy_m"],
                           dy_derivative_valid=record["derivative_valid"])
    _centroidal_diagnostics(ref, dynamics, settings, record)
    ref.metadata.update(dy_friction=settings.friction, dy_effort_limit_nm=effort)


def _summary(ref, foot, timing):
    t, d = ref.time, ref.diagnostics
    n = len(t)
    contact = foot["contacts"]
    feet = np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)
    side = (foot["swing_foot"] == "right").astype(int)
    land = foot["touchdown_frame"]
    observed = np.argwhere(contact[1:] & ~contact[:-1])
    expected = np.column_stack((land-1, side))
    discrepancy = len(set(map(tuple, observed)) ^ set(map(tuple, expected)))
    active_changes = np.flatnonzero(np.any(np.diff(foot["active_command"], axis=0) != 0., axis=1))+1
    cycle = np.flatnonzero(np.diff(np.floor(foot["phase_unwrapped_rad"]/(2*np.pi)+1e-10)) > 0)+1
    speed = np.linalg.norm(d["root_velocity"], axis=-1)
    acceleration = np.linalg.norm(d["root_acceleration"], axis=-1)
    standing = foot["gait_state"] == "STANDING"
    upper = np.isin(ref.metadata["joint_names"], ref.metadata["upper_joint_names"])
    failures = Counter(d["status"][~d["reference_success"]].tolist())

    def peak(series, default=0.):
        return float(np.max(series)) if np.size(series) else default

    def near(indices):
        return np.unique(np.clip(indices[:, None]+np.arange(-3, 4), 0, n-1))

    sqp = d["sqp_frame_total_s"]*1000
    root_yaw = np.unwrap(quaternion_yaw(ref.root_quaternion))
    feet_error = np.linalg.norm(feet[land, side]-foot["position"][land, side], axis=-1)
    row = dict(case=ref.metadata["case_id"], duration_s=float(t[-1]), frames=n, steps=len(land),
               close_steps=int(np.count_nonzero(foot["step_kind"] == "close")), unexpected_touchdowns=discrepancy,
               frequency_min_hz=float(np.min(foot["effective_frequency_hz"][foot["effective_frequency_hz"] > 0.], initial=np.inf)),
               frequency_max_hz=peak(foot["effective_frequency_hz"]), end_double_support=bool(contact[-1].all()),
               end_state=str(foot["gait_state"][-1]), single_support_s=float(np.count_nonzero(contact[:-1].sum(1) == 1)*.02),
               double_support_s=float(np.count_nonzero(contact[:-1].all(1))*.02),
               foot_plan_valid_frames=int(foot["valid_frames"].sum()), guide_valid_frames=int(d["guide_feasible"].sum()),
               kinematic_frames=int(d["kinematic_valid"].sum()), sqp_frames=int(d["converged"].sum()),
               formal_frames=int(d["reference_success"].sum()), sqp_last_third_frames=int(d["converged"][2*n//3:].sum()),
               sqp_last_third_total=int(n-2*n//3), joint_limit_frames=int(d["joint_limit_success"].sum()),
               velocity_limit_frames=int(d["joint_velocity_success"].sum()),
               foot_peak_mm=1000*peak(d["foot_position_error"]), touchdown_peak_mm=1000*peak(feet_error),
               foot_angle_peak_rad=peak(d["foot_orientation_error"]), stance_drift_mm=1000*_support_drift(feet, contact),
               minimum_sole_mm=1000*float(d["foot_ground_min_z"].min()),
               collision_depth_mm=1000*peak(d["collision_depth"]),
               swing_clearance_peak_mm=1000*peak(foot["swing_peak_clearance_m"]),
               target_foot_speed_peak_m_s=peak(np.linalg.norm(foot["velocity"], axis=-1)),
               target_foot_accel_peak_m_s2=peak(np.linalg.norm(foot["acceleration"], axis=-1)),
               root_distance_m=float(np.linalg.norm(ref.root_position[-1, :2]-ref.root_position[0, :2])),
               root_yaw_delta_rad=float(root_yaw[-1]-root_yaw[0]), root_guide_error_peak_mm=1000*peak(d["root_error_norm"]),
               root_speed_peak_m_s=peak(speed), root_accel_peak_m_s2=peak(acceleration),
               root_angular_speed_peak_rad_s=peak(np.linalg.norm(d["root_angular_velocity"], axis=-1)),
               end_root_speed_m_s=float(speed[-1]), standing_root_speed_peak_m_s=peak(speed[standing]),
               joint_speed_peak_rad_s=peak(abs(ref.joint_velocity)), joint_accel_peak_rad_s2=peak(abs(d["joint_acceleration"])),
               upper_prior_peak_delta_rad=peak(abs((ref.joint_position-d["posture_prior"])[:, upper])),
               switches_joint_speed_peak_rad_s=peak(abs(ref.joint_velocity[near(active_changes)])),
               switches_root_accel_peak_m_s2=peak(acceleration[near(active_changes)]),
               cycles_joint_speed_peak_rad_s=peak(abs(ref.joint_velocity[near(cycle)])),
               cycles_root_accel_peak_m_s2=peak(acceleration[near(cycle)]),
               cycles_failed_frames=int(np.count_nonzero(~d["reference_success"][near(cycle)])),
               switches_failed_frames=int(np.count_nonzero(~d["reference_success"][near(active_changes)])),
               failure_status=" | ".join(f"{name}={count}" for name, count in failures.items()),
               sqp_mean_ms=float(sqp.mean()), sqp_p50_ms=float(np.median(sqp)), sqp_p95_ms=float(np.percentile(sqp, 95)),
               sqp_max_ms=peak(sqp), sqp_iteration_mean=float(np.mean(d["iterations"])), sqp_iteration_max=int(peak(d["iterations"])),
               **timing)
    if "dy_contact_and_dynamics_valid" in d:
        margins = d["dy_cop_margin_m"]
        margins = margins[np.isfinite(margins)]
        required = d["required_cop_margin_m"]
        single = contact.sum(axis=1) == 1
        loads = d["dy_normal_force_n"][d["dynamics_feasible"]]
        torque_margins = d["dy_torque_margin_nm"][d["dynamics_feasible"]]
        row.update(force_frames=int(d["dynamics_feasible"].sum()),
                   contact_kinematic_frames=int(d["dy_contact_kinematics_valid"].sum()),
                   combined_frames=int(d["dy_contact_and_dynamics_valid"].sum()),
                   single_combined_frames=int(d["dy_contact_and_dynamics_valid"][single].sum()),
                   required_cop_outside_frames=int(np.count_nonzero(required < -1e-7)),
                   required_cop_min_mm=1000*float(np.nanmin(required)) if np.isfinite(required).any() else None,
                   cop_min_success_mm=1000*float(margins.min()) if margins.size else None,
                   peak_normal_force_n=float(np.nanmax(loads)) if loads.size else None,
                   minimum_torque_margin_nm=float(np.nanmin(torque_margins)) if torque_margins.size else None,
                   com_speed_peak_m_s=peak(np.linalg.norm(d["com_velocity"], axis=-1)),
                   com_accel_peak_m_s2=peak(np.linalg.norm(d["com_acceleration"], axis=-1)))
    row["generation_time_ratio"] = timing["generation_s"]/float(t[-1])
    if not np.isfinite(row["frequency_min_hz"]):
        row["frequency_min_hz"] = 0.
    return row


def _export_tables(path, foot, commands, row):
    t = foot["time"]
    # 逐次请求记录首次生效或被后续请求替换，零步频要等收步完成。
    requests = []
    for i, (begin, *command) in enumerate(commands):
        until = commands[i+1][0] if i+1 < len(commands) else np.inf
        indices = np.flatnonzero((t >= begin-1e-9) & (t < until-1e-9) &
                                 np.all(np.isclose(foot["active_command"], command, atol=1e-8, rtol=0.), axis=1))
        applied = float(t[indices[0]]) if indices.size else None
        requests.append(dict(request_s=begin, command=command, applied_s=applied,
                             delay_s=None if applied is None else round(applied-begin, 9)))
    _write_json(path/"gait_commands.json", dict(columns=["step_length_m", "step_frequency_hz", "swing_ratio", "wz_rad_s"],
                                               requests=requests))
    row["command_delay_max_s"] = max((r["delay_s"] for r in requests if r["delay_s"] is not None), default=0.)
    row["unapplied_commands"] = sum(r["applied_s"] is None for r in requests)
    steps = []
    for i, step in enumerate(foot["footsteps"]):
        node = foot["step_start_frame"][i]
        center = foot["step_center_pose"][i]
        side = int(step.foot_id == "right")
        touchdown = foot["touchdown_frame"][i]
        other = foot["position"][touchdown, 1-side]
        relative = rotate_xy(step.target_position[:2]-other[:2], -center[2])
        steps.append(dict(step=i+1, foot=step.foot_id, kind=str(foot["step_kind"][i]),
                          start_s=t[node], lift_off_s=step.lift_off_time, touchdown_s=step.touchdown_time,
                          x_m=step.target_position[0], y_m=step.target_position[1], z_m=step.target_position[2],
                          yaw_rad=float(quaternion_yaw(step.target_quaternion)),
                          adjacent_forward_m=relative[0], adjacent_width_m=abs(relative[1]),
                          step_center_x_m=center[0], step_center_y_m=center[1], step_center_yaw_rad=center[2],
                          actual_period_s=step.touchdown_time-t[node],
                          actual_swing_ratio=foot["step_effective_swing_ratio"][i]))
    if steps:
        _write_table(path/"footsteps.csv", steps)
    else:
        (path/"footsteps.csv").write_text("step,foot,kind,start_s,lift_off_s,touchdown_s,x_m,y_m,z_m\n")
    _write_table(path/"contact_schedule.csv", [
        dict(time_s=x, left_contact=int(contact[0]), right_contact=int(contact[1]), left_phase=phase[0], right_phase=phase[1],
             gait_state=str(state), effective_frequency_hz=f, accumulated_phase_rad=a,
             request_step_m=r[0], request_hz=r[1], request_swing_ratio=r[2], request_yaw_rad_s=r[3],
             active_step_m=c[0], active_hz=c[1], active_swing_ratio=c[2], active_yaw_rad_s=c[3])
        for x, contact, phase, state, f, a, r, c in zip(
            t, foot["contacts"], foot["phase"], foot["gait_state"], foot["effective_frequency_hz"], foot["phase_unwrapped_rad"],
            foot["requested_command"], foot["active_command"], strict=True)
    ])
    _write_json(path/"diagnostics.json", row)


def run(config, output, selected=None, *, smoke=False):
    from .m39_prior import build_prior

    cfg = yaml.safe_load(Path(config).read_text())
    output = Path(output)
    root = output.resolve()
    protected = [p.resolve() for p in Path("outputs").iterdir() if p.name != "m3_9"]
    if any(p == root or p in root.parents for p in protected):
        raise ValueError("M3.9 必须写在新目录，历史输出保持只读")
    shared = yaml.safe_load(Path(cfg["m36_config"]).read_text())
    robot = RobanModel()
    settings = OptimizerSettings(**yaml.safe_load(Path(shared["solver_config"]).read_text())["settings"])
    solver = M36Solver(robot, settings=settings, weights=ObjectiveWeights(**shared["weights"]),
                       upper=UpperBodySettings(mode="preserve", **shared["upper"]))
    t0 = perf_counter()
    prior = build_prior(robot, Path(shared["library"]))
    prep_s = perf_counter()-t0
    standing = prior.standing
    prior_archive = prior.archive()
    if not smoke:
        path = output/"periodic_prior"/"periodic_prior.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_npz(path, lambda temp: np.savez_compressed(temp, **prior_archive))
        dyn, effort = _dynamics_contract(robot, Path(shared["newton_config"]))
    cases = cfg["cases"] if not smoke else {"SMOKE": dict(directory="smoke", duration_s=6., commands=[
        [0., 0., 0., .4, 0.], [.4, .14, 1., .4, 0.], [2.1, -.14, 5/6, .4, .12], [3.8, 0., 0., .4, 0.],
    ])}
    table = output/"tables"/"validation.csv"
    # 单例修复或补跑复用其它实验已保存的摘要，以保持总表完整。
    remaining = {entry["directory"] for name, entry in cases.items() if selected and name not in selected}
    rows = [json.loads(path.read_text()) for folder in sorted(remaining)
            if (path := output/folder/"diagnostics.json").is_file()]
    for case, entry in cases.items():
        if selected and case not in selected:
            continue
        started = perf_counter()
        foot = plan_continuous_feet(
            robot, entry["duration_s"], entry["commands"], standing["root_position"], standing["root_quaternion"],
            standing["foot_position"], standing["foot_quaternion"], step_width_m=cfg["step_width_m"],
            swing_height=cfg["swing_height_m"], landing_clearance_m=cfg["landing_clearance_m"],
            initial_prepare_s=cfg["initial_prepare_s"])
        start = perf_counter()
        sample = prior.sample(foot["time"], foot["events"], step_kind=foot["step_kind"],
                              step_start_frame=foot["step_start_frame"])
        query_time = perf_counter()-start
        start = perf_counter()
        guide = continuous_root_guide(foot, sample, standing, solver, cfg["preview_fraction"])
        root_time = perf_counter()-start
        ref = _whole_body(solver, foot, sample, guide, standing, case, prior.source_clip)
        timing = dict(prior_build_s=prep_s, phase_manager_s=foot["timing_gait_s"], footstep_s=foot["timing_footstep_s"],
                      foot_trajectory_s=foot["timing_foot_trajectory_s"], prior_query_s=query_time, root_reconstruction_s=root_time,
                      sqp_s=ref.metadata["timing_sqp_s"], generation_s=perf_counter()-started)
        if not smoke:
            start = perf_counter()
            _dynamics(ref, dyn, effort)
            timing["dynamics_s"] = perf_counter()-start
        path = output/entry["directory"]
        path.mkdir(parents=True, exist_ok=True)
        _atomic_npz(path/"reference.npz", lambda temp: ref.save(temp, allow_failures=True))
        row = _summary(ref, foot, timing)
        _export_tables(path, foot, entry["commands"], row)
        rows.append(row)
        print(f"{case} {row['frames']} 帧 | {row['steps']} 步 | 参考 {row['formal_frames']} | "
              f"动力学联合 {row.get('combined_frames', '—')} | {row['generation_s']:.2f} s", flush=True)
        _write_table(table, sorted(rows, key=lambda item: item["case"]))
    return rows


def supermimic_provider(paths, model, clip_names):
    """让通用 Roban Provider 用参考声明的踝投影足底约定。"""
    from supermimic.motion_reference import MotionReferenceProvider

    offsets = []
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            offsets.append(source["meta__sole_offset_local"])
    if not all(value.shape == (2, 3) and np.array_equal(value, offsets[0]) for value in offsets):
        raise ValueError("多段参考必须使用相同的具名足底偏置")

    class _DeclaredSoleProvider(MotionReferenceProvider):
        def _foot_sole_offsets(self):
            # 默认通用入口的足底原点向前 47.5 mm，M3.7.1 和 M3.9 均使用踝原点投影。
            return self.q.new_tensor(offsets[0])

    return _DeclaredSoleProvider(paths, model, "cpu", 50., clip_names=clip_names)


def audit_supermimic(config, output):
    """只读验收通用 Roban Provider 的任意起点、未来窗口与终点冻结。"""
    import torch
    from supermimic.kinematics import RobotKinematics

    torch.set_num_threads(1)
    cases = yaml.safe_load(Path(config).read_text())["cases"]
    paths = [Path(output)/case["directory"]/"reference.npz" for case in cases.values()]
    references = [MotionReference.load(path) for path in paths]
    model = RobotKinematics("cpu")
    motion = supermimic_provider(paths, model, list(cases))
    count = sum(len(ref.time) for ref in references)
    assert motion.num_frames == count
    for index, reference in enumerate(references):
        begin, end = int(motion.clip_start[index]), int(motion.clip_end[index])
        frames = torch.arange(begin, end+1)
        anchor = motion.anchor(frames)
        query = motion.indices(frames, frames=8, dt=.04)
        expected = torch.minimum(frames[:, None]+torch.arange(1, 9)*2, torch.tensor(end))
        torch.testing.assert_close(query, expected)
        result = motion.sample(query, anchor)
        goal = motion.body_goal(motion.ref_state(frames), frames, anchor, frames=8, dt=.04)
        assert torch.isfinite(goal).all() and torch.isfinite(result["foot_p"]).all()
        assert result["contact_valid"].all() and (result["quality"] == 1.).all()
        expected_contact = np.column_stack((reference.left_contact, reference.right_contact))
        np.testing.assert_array_equal(motion.contact[begin:end+1].numpy(), expected_contact)
        actual_sole = np.stack((reference.left_foot_position, reference.right_foot_position), axis=1)
        np.testing.assert_allclose(motion.foot_p[begin:end+1].numpy(), actual_sole, atol=2e-3, rtol=0.)
        torch.testing.assert_close(result["root_p"][-1], motion.root_p[end].expand(8, -1))
    print(f"SuperMimic CPU 通用入口：{count} 个起点，{8*count} 个未来目标，无越界或跨片段。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", nargs="+", choices=tuple(f"E{i}" for i in range(1, 7)))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-supermimic", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.smoke and args.output is None:
        parser.error("冒烟试验用 --output 指定临时目录")
    output = args.output or cfg["output_directory"]
    if args.audit_supermimic:
        audit_supermimic(args.config, output)
    else:
        run(args.config, output, args.case, smoke=args.smoke)


if __name__ == "__main__":
    main()
