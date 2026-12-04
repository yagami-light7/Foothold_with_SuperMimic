"""用 M3.6 的实际运动学和力解生成一份对照表及综合诊断图。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .footstep import quaternion_yaw
from .m35_analysis import _peak_norm, _reference_row, _stat
from .reference import MotionReference, derivative


def _count(mask):
    return int(np.count_nonzero(mask))


def _same_rate_prior(samples, from_time, to_time):
    """历史对照按整段归一化时间插值，保留双方自身事件和时长。"""
    old = (from_time-from_time[0])/(from_time[-1]-from_time[0])
    new = (to_time-to_time[0])/(to_time[-1]-to_time[0])
    values = np.asarray(samples).reshape(len(old), -1)
    result = np.column_stack([np.interp(new, old, series) for series in values.T])
    return result.reshape(len(new), *np.shape(samples)[1:])


def _mask_failure_time(time, mask):
    failed = np.flatnonzero(~np.asarray(mask, dtype=bool))
    return float(time[failed[0]]) if len(failed) else np.nan


def _support_drift(positions, contacts):
    """按每段连续支撑起点计算足底最大漂移。"""
    result = 0.
    for foot, contact in enumerate(contacts.T):
        edges = np.flatnonzero(np.diff(np.r_[False, contact, False]))
        for start, end in edges.reshape(-1, 2):
            result = max(result, _peak_norm(positions[start:end, foot]-positions[start, foot]))
    return result


def _style_row(ref, prior, upper, arm, hand_delta):
    time, joint = ref.time, ref.joint_position
    speed = np.diff(joint, axis=0)/np.diff(time)[:, None]
    acceleration = np.diff(speed, axis=0)/np.diff(time)[1:, None]
    # 运动量用时间平均的关节速度平方，单位 rad²/s²，无力矩或能耗解释。
    energy = np.sum(np.sum(speed[:, upper]**2, axis=1)*np.diff(time))/(time[-1]-time[0])
    delta = joint[:, upper]-prior[:, upper]
    return dict(upper_rmse_rad=float(np.sqrt(np.mean(delta**2))),
                upper_deviation_max_rad=_stat(abs(delta)), upper_motion_energy_rad2_s2=energy,
                arm_velocity_peak_rad_s=_stat(abs(speed[:, arm])),
                arm_acceleration_peak_rad_s2=_stat(abs(acceleration[:, arm])),
                hand_local_rmse_mm=1000*float(np.sqrt(np.mean(np.sum(hand_delta**2, axis=-1)))))


def _m36_row(path, ref):
    time, d, meta = ref.time, ref.diagnostics, ref.metadata
    row = dict(experiment=path.stem, scene=meta["baseline_scene"], group="M3.6",
               source_clip=meta["source_clip_id"], prior_comparison="event_aligned_source",
               strategy=meta["m36_strategy"], upper_mode=meta["m36_mode"],
               target_step_scale=meta["target_step_scale"], target_time_scale=meta["target_time_scale"],
               target_yaw_per_step_rad=meta["target_yaw_per_step_rad"])
    row.update(_reference_row(ref))
    upper = np.isin(meta["joint_names"], meta["upper_joint_names"])
    arm = np.char.startswith(np.asarray(meta["joint_names"], dtype=str), "zarm_")
    row.update(_style_row(ref, d["posture_prior"], upper, arm, d["hand_root_local"]-d["source_hand_root_local"]))
    feet = np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)
    contact = np.column_stack((ref.left_contact, ref.right_contact))
    force = d["dy_qp_feasible"]
    row.update(
        root_guide_frames=_count(d["guide_root_guide_feasible"]),
        guide_position_tracking_frames=_count(d["root_guide_tracking_success"]),
        initial_alignment_ok=bool(d["guide_initial_alignment_ok"]),
        guide_height_status=str(d["guide_root_z_projection_status"]),
        guide_preview_fraction=float(d.get("guide_preview_fraction_selected", np.nan)),
        guide_speed_peak_m_s=_peak_norm(d["guide_root_velocity"]),
        guide_acceleration_peak_m_s2=_peak_norm(d["guide_root_acceleration"]),
        guide_angular_speed_peak_rad_s=_peak_norm(d["guide_root_angular_velocity"]),
        guide_xy_error_max_mm=1000*_peak_norm(d["root_error_xyz"][:, :2]),
        guide_z_correction_max_mm=1000*_stat(abs(d["guide_root_z_raw"]-d["guide_root_z_projected"])),
        source_root_z_range_mm=1000*np.ptp(d["source_root_position"][:, 2]),
        guide_root_z_range_mm=1000*np.ptp(d["root_prior_position"][:, 2]),
        actual_root_z_range_mm=1000*np.ptp(ref.root_position[:, 2]),
        root_acceleration_peak_m_s2=_peak_norm(d["root_acceleration"]),
        support_foot_drift_mm=1000*_support_drift(feet, contact),
        swing_clearance_min_mm=1000*_stat(d["foot_ground_min_z"][~contact], np.min),
        swing_clearance_max_mm=1000*_stat(d["foot_ground_min_z"][~contact]),
        first_kinematic_failure_s=_mask_failure_time(time, d["full_validation_success"]),
        first_strict_failure_s=_mask_failure_time(time, d["reference_success"]),
        com_peak_speed_m_s=_peak_norm(d["com_velocity"]),
        com_peak_acceleration_m_s2=_peak_norm(d["com_acceleration"]),
        angular_momentum_peak_kg_m2_s=_peak_norm(d["centroidal_angular_momentum"]),
        dynamics_force_residual_max_n=_stat(d["dy_root_force_residual_n"][force]),
        dynamics_moment_residual_max_nm=_stat(d["dy_root_moment_residual_nm"][force]),
        friction_margin_ratio=1.-float(meta.get("dy_friction_utilization_max", np.nan)),
        swing_force_peak_n=_peak_norm(d["dy_contact_wrench"][..., :3][~contact]),
        selection_s=float(meta["timing_selection_s"]), alignment_s=float(meta["timing_alignment_s"]),
        guide_xy_s=float(d["guide_root_xy_s"]), guide_z_s=float(d["guide_root_z_s"]),
        independent_fk_s=float(meta["independent_validation_s"]),
        generation_time_s=float(meta["timing_sqp_s"]),
        strict_stationary_frames=_count(d["sqp_strict_stationary"]),
        projected_gradient_max=_stat(d["sqp_projected_gradient"]),
        restarted_frames=_count(d["sqp_attempt_count"] > 1),
        sqp_iterations=int(d["sqp_total_iterations"].sum()),
        qp_iterations=int(d["sqp_total_qp_iterations"].sum()),
    )
    # CoM 残差只作与源动作的对照，M3.6 没有此跟踪成本或成功门槛。
    row["com_vs_source_max_mm"] = row.pop("com_tracking_max_mm")
    ms = 1e3*d["sqp_frame_total_s"]
    row.update(frame_mean_ms=_stat(ms, np.mean), frame_median_ms=_stat(ms, np.median),
               frame_p95_ms=_stat(ms, lambda values: np.percentile(values, 95)), frame_max_ms=_stat(ms))
    return row


def _baseline_row(scene, baseline, candidate, model):
    row = dict(experiment=scene, scene=scene, group="M3.5", strategy="free_root_xy", upper_mode="nominal",
               source_clip=candidate.metadata["source_clip_id"], prior_comparison="normalized_time_only")
    row.update(_reference_row(baseline))
    d = baseline.diagnostics
    source = candidate.diagnostics
    time = baseline.time
    names = list(candidate.metadata["joint_names"])
    order = [names.index(name) for name in baseline.metadata["joint_names"]]
    prior = _same_rate_prior(source["posture_prior"][:, order], candidate.time, time)
    hand_prior = _same_rate_prior(source["source_hand_root_local"], candidate.time, time)
    hand = np.empty_like(hand_prior)
    ids = [model.mj.body(f"{side}_handball").id for side in ("l", "r")]
    rotation = Rotation.from_quat(baseline.root_quaternion, scalar_first=True).inv()
    joints = [list(baseline.metadata["joint_names"]).index(name) for name in model.joint_names]
    for i, (p, q, pose) in enumerate(zip(baseline.root_position, baseline.root_quaternion, baseline.joint_position)):
        data = model.reference(pose[joints], p, q)
        hand[i] = rotation[i].apply(data.xpos[ids]-p)
    upper = np.isin(baseline.metadata["joint_names"], candidate.metadata["upper_joint_names"])
    arm = np.char.startswith(np.asarray(baseline.metadata["joint_names"], dtype=str), "zarm_")
    row.update(_style_row(baseline, prior, upper, arm, hand-hand_prior))
    contacts = np.column_stack((baseline.left_contact, baseline.right_contact))
    feet = np.stack((baseline.left_foot_position, baseline.right_foot_position), axis=1)
    row.update(root_acceleration_peak_m_s2=_peak_norm(d["root_acceleration"]),
               support_foot_drift_mm=1e3*_support_drift(feet, contacts),
               com_peak_speed_m_s=_peak_norm(d["com_velocity"]),
               com_peak_acceleration_m_s2=_peak_norm(d.get("com_acceleration", derivative(d["com_velocity"], time))),
               frame_median_ms=1000*_stat(d["m35_frame_total_s"], np.median),
               first_strict_failure_s=_mask_failure_time(time, d["reference_success"]),
               independent_fk_s=float(baseline.metadata["independent_validation_s"]),
               friction_margin_ratio=1.-float(baseline.metadata["dy_friction_utilization_max"]))
    return row


def _plot_trace(out, representative, variants):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, d = representative.time, representative.diagnostics
    fig, axes = plt.subplots(4, 3, figsize=(16.4, 14.2), layout="constrained")
    (foot, anchor, xy), (z, velocity, acceleration), (yaw, weight, upper), (error, com, dynamics) = axes
    for side, i, color in (("left", 0, "tab:blue"), ("right", 1, "tab:orange")):
        source = d["source_foot_position"][:, i]
        target = d[f"{side}_target_position"]
        foot.plot(*source[:, :2].T, ls=":", color=color, label=f"{side.title()} source")
        foot.plot(*target[:, :2].T, color=color, label=f"{side.title()} target")
        indices = np.flatnonzero(d["step_foot_id"] == side)
        at = np.searchsorted(t, d["step_touchdown_time"][indices]-1e-8)
        foot.scatter(*target[at, :2].T, s=16, color=color)
        weight.plot(t, d["guide_support_weights"][:, i], color=color, label=side.title())
        error.plot(t, 1000*d["foot_position_error"][:, i], color=color, label=side.title())
    anchor_t, transform = d["guide_anchor_time"], d["guide_anchor_transforms"]
    sequence = d["guide_anchor_trajectory"]
    for i, label, color in ((0, "TX", "tab:blue"), (1, "TY", "tab:green")):
        anchor.plot(t, 1000*sequence[:, i], color=color, label=f"{label} (mm)")
        anchor.scatter(anchor_t, 1000*transform[:, i], color=color, s=14)
    anchor_yaw = anchor.twinx()
    anchor_yaw.plot(t, sequence[:, 2], color="tab:purple", lw=1.)
    anchor_yaw.scatter(anchor_t, transform[:, 2], color="tab:purple", s=14)
    anchor_yaw.set_ylabel("Rotation (rad)", color="tab:purple")
    for lo, hi in d["guide_transfer_windows"]:
        anchor.axvspan(lo, hi, alpha=.08, color="tab:blue")
    for label, position, quat, color, ls in (
        ("Source", d["source_root_position"], d["source_root_quaternion"], "#64748b", ":"),
        ("Guide", d["root_prior_position"], d["root_prior_quaternion"], "tab:orange", "--"),
        ("Optimized", representative.root_position, representative.root_quaternion, "tab:blue", "-"),
    ):
        kw = dict(label=label, color=color, ls=ls)
        xy.plot(*position[:, :2].T, **kw)
        z.plot(t, position[:, 2], **kw)
        heading = np.unwrap(quaternion_yaw(quat))
        yaw.plot(t, heading, **kw)
        yaw.plot(t, derivative(heading, t), ls="-.", color=color, lw=.8, alpha=.65)
    z.plot(t, d["guide_root_z_raw"], color="tab:green", ls=":", label="Unclipped Z guide")
    velocity.plot(t, np.linalg.norm(d["root_velocity"], axis=1), color="black", lw=1.0, label="Optimized")
    acceleration.plot(t, np.linalg.norm(d["root_acceleration"], axis=1), color="black", lw=1.0, label="Optimized")
    for name, ref in variants.items():
        for axis, key in ((velocity, "guide_root_velocity"), (acceleration, "guide_root_acceleration")):
            axis.plot(ref.time, np.linalg.norm(ref.diagnostics[key], axis=1), label=f"{name} guide", lw=1.)
    joint_names = list(representative.metadata["joint_names"])
    for name, color in (("zarm_l1_joint", "tab:blue"), ("zarm_r1_joint", "tab:orange"), ("waist_yaw_joint", "tab:green")):
        if name in joint_names:
            i = joint_names.index(name)
            upper.plot(t, d["posture_prior"][:, i], ls="--", color=color, lw=1.8)
            upper.plot(t, representative.joint_position[:, i], color=color, lw=.8, label=name.replace("_joint", ""))
    error.axhline(1., ls="--", color="grey", label="1 mm gate")
    error.set_yscale("symlog", linthresh=1e-4)
    for i, (label, color) in enumerate(zip("XYZ", ("tab:blue", "tab:orange", "tab:green"))):
        com.plot(t, representative.com_position[:, i], label=label, color=color)
        com.plot(t, d["com_target"][:, i], ls=":", color=color)
    margin = np.asarray(d["dy_cop_margin_m"], dtype=float)
    margins = np.ma.masked_invalid(margin).min(axis=1).filled(np.nan) if margin.ndim == 2 else margin
    dynamics.plot(t, 1000*margins, color="tab:blue", label="Minimum foot CoP margin")
    for key, color, label in (("dy_qp_feasible", "tab:red", "Force QP failed"),
                              ("dy_contact_and_dynamics_valid", "tab:orange", "Joint check failed")):
        failed = ~np.asarray(d[key], dtype=bool)
        dynamics.scatter(t[failed], np.zeros(failed.sum()), s=9, color=color, label=label)
    dynamics.axhline(0., ls=":", color="grey")
    labels = ((foot, "Source and target feet", "X (m)", "Y (m)"),
              (anchor, "Fixed SE(2) anchors and preview windows", "Time (s)", "Translation (mm)"),
              (xy, "Source, guide and optimized Root XY", "X (m)", "Y (m)"),
              (z, "Source, guide and optimized Root Z", "Time (s)", "Height (m)"),
              (velocity, "Root linear speed", "Time (s)", "Speed (m/s)"),
              (acceleration, "Root linear acceleration", "Time (s)", "Acceleration (m/s²)"),
              (yaw, "Root yaw (solid/dashed) and rate (dot-dash)", "Time (s)", "rad, rad/s"),
              (weight, "Normalized Root Z support weights", "Time (s)", "Weight"),
              (upper, "Upper-body motion (dashed = source)", "Time (s)", "Joint position (rad)"),
              (error, "Independent foot tracking", "Time (s)", "Position error (mm)"),
              (com, "Actual CoM (dotted = source)", "Time (s)", "Position (m)"),
              (dynamics, "Inverse dynamics and contact outcomes", "Time (s)", "CoP margin (mm)"))
    for axis, title, xlabel, ylabel in labels:
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7, ncol=2)
    foot.set_aspect("equal", adjustable="datalim")
    xy.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"M3.6  ·  {representative.metadata['scenario']} / {representative.metadata['m36_strategy']}\n"
                 f"{representative.metadata['source_clip_id']}", fontsize=15)
    fig.savefig(out, dpi=135)
    plt.close(fig)


def _plot_comparison(out, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = (("M3.5", "nominal", "#66788f", "M3.5"),
              ("M3.6", "preserve", "#167387", "M3.6 preserve"),
              ("M3.6", "soft", "#d88c47", "M3.6 soft"))
    scenes = [row["scene"] for row in rows if row["group"] == "M3.5"]
    if not scenes:
        return
    clip_rows = {(row["scene"], row["group"], row["upper_mode"]): row for row in rows
                 if row["experiment"] == row["scene"] or row["experiment"] == f"{row['scene']}_preview_{row['upper_mode']}"}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), layout="constrained")
    metrics = (("formal_frames", "Formal reference frames", "%"),
               ("dynamics_feasible_frames", "Floating-base force QP", "%"),
               ("dynamics_contact_frames", "Force QP and contact consistency", "%"),
               ("upper_rmse_rad", "Upper-body deviation from source", "RMSE (rad)"),
               ("arm_velocity_peak_rad_s", "Peak arm joint speed", "rad/s"),
               ("arm_acceleration_peak_rad_s2", "Peak arm joint acceleration", "rad/s²"))
    xs = np.arange(len(scenes))
    for axis, (key, title, unit) in zip(axes.flat, metrics):
        for offset, (group, mode, colour, label) in zip((-.25, 0., .25), groups):
            values = []
            for scene in scenes:
                stats = clip_rows.get((scene, group, mode))
                value = stats[key] if stats else np.nan
                values.append(100*value/stats["frames"] if unit == "%" and stats else value)
            axis.bar(xs+offset, values, color=colour, label=label, width=.23)
        axis.set(title=title, ylabel=unit, xticks=xs, xticklabels=scenes)
        if unit == "%":
            axis.set_ylim(0, 108)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("M3.5 and M3.6  ·  matched motion classes\n"
                 "Different source clips and contact schedules. M3.5 style uses normalized clip time.", fontsize=14)
    fig.savefig(out, dpi=135)
    plt.close(fig)


def summarize_suite(output, robot):
    """仅读最终参考和已有基线，生成单个 CSV 及两张综合图。"""
    output = Path(output)
    sequences = {path.stem: (path, MotionReference.load(path, allow_failures=True))
                 for path in sorted((output/"full_body").glob("*.npz"))}
    if not sequences:
        raise ValueError(f"{output} 缺少已生成的 M3.6 全身参考")
    rows = [_m36_row(path, ref) for path, ref in sequences.values()]
    for stem, (_, ref) in sequences.items():
        scene = ref.metadata["baseline_scene"]
        current = Path("outputs/m3_5/full_body")/f"{scene}.npz"
        if stem == f"{scene}_preview_preserve" and current.is_file():
            rows.append(_baseline_row(scene, MotionReference.load(current), ref, robot))
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (output/"comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    chosen = "C_large_preview_preserve"
    if chosen not in sequences:
        chosen = next((key for key in sequences if key.startswith("C_") and "_preview_" in key), next(iter(sequences)))
    representative = sequences[chosen][1]
    case = representative.metadata["scenario"]
    tracks = {ref.metadata["m36_strategy"]: ref for _, ref in sequences.values()
              if ref.metadata["scenario"] == case and ref.metadata["m36_mode"] == "preserve"}
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    _plot_trace(figures/"diagnostics.png", representative, tracks)
    _plot_comparison(figures/"comparison.png", rows)
    return rows
