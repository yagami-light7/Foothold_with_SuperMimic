"""汇总 M3.5 的规划、全身候选、独立力学与历史对照。"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .dynamics import DynamicsSettings, analyze_reference, summarize as summarize_dynamics
from .optimization.ablation_analysis import _store_dynamics, load_baseline
from .reference import MotionReference, quaternion_error


M2 = "A M2"
LEGACY = "B M3.1+M3.3"
SQP = "M3.5.1 SQP"
FULL = "C M3.5.2+M3.5.3"
GROUP_LABELS = {M2: "A", LEGACY: "B", SQP: "SQP", FULL: "C"}

FIELDS = (
    "experiment m2_source group planner_status planner_failure_reasons planner_frames planner_feasible_frames "
    "planner_time_s planned_com_speed_max_m_s planned_com_acceleration_max_m_s2 "
    "zmp_support_margin_min_mm zmp_transition_margin_min_mm lipm_residual_max_m "
    "lipm_velocity_residual_max_m_s terminal_dcm_error_mm "
    "quasistatic_solver_status quasistatic_failure_reason quasistatic_feasible_frames quasistatic_zmp_deficit_max_mm "
    "reference_status frames duration_s single_support_frames kinematic_frames task_feasible_frames "
    "strict_sqp_frames strict_stationary_frames formal_frames formal_clip status_counts "
    "dynamics_feasible_frames dynamics_contact_frames dynamics_single_support_frames "
    "dynamics_failure_reasons dynamics_first_failure_s contact_failure_reasons contact_first_failure_s "
    "dynamics_time_s contact_cop_margin_min_mm "
    "contact_friction_peak_ratio torque_margin_min_nm support_speed_max_m_s "
    "touchdown_preimpact_min_m_s touchdown_impact_risk com_tracking_max_mm "
    "foot_tracking_max_mm foot_orientation_max_rad torso_orientation_max_rad root_z_error_max_mm "
    "root_xy_excursion_max_mm root_step_max_mm root_speed_max_m_s root_angular_speed_max_rad_s "
    "joint_step_max_rad joint_speed_max_rad_s joint_acceleration_max_rad_s2 "
    "joint_margin_min_rad joint_velocity_margin_min_rad_s support_projection_margin_min_mm "
    "collision_depth_max_mm projected_gradient_max restarted_frames generation_time_s "
    "frame_mean_ms frame_p95_ms frame_max_ms fk_com_time_s jacobian_time_s qp_time_s "
    "nonlinear_validation_time_s newton_b2_outcome newton_b2_fall_time_s"
).split()


def _stat(values, reduce=np.max):
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return float(reduce(finite)) if finite.size else np.nan


def _peak_norm(values):
    return _stat(np.linalg.norm(np.asarray(values, dtype=float), axis=-1))


def _status_counts(values):
    counts = Counter(str(value) for value in np.asarray(values).reshape(-1) if str(value))
    return " | ".join(f"{status}={count}" for status, count in sorted(counts.items()))


def _load_plan(path):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return dict(data.items())


def _planner_row(plan, *, legacy):
    if not plan:
        return {"planner_status": "unavailable"}
    status = plan.get("summary__outcome") if legacy else plan.get("solver_status")
    if status is None:
        status = "feasible" if plan["feasible"].all() else "infeasible"
    status = np.asarray(status)
    planner = dict(
        planner_status=str(status.item()) if status.ndim == 0 else _status_counts(status),
        planner_frames=len(plan["time"]),
        planner_feasible_frames=int(np.count_nonzero(plan["feasible"])),
        planned_com_speed_max_m_s=_peak_norm(plan["velocity"]),
        planned_com_acceleration_max_m_s2=_peak_norm(plan["acceleration"]),
    )
    if legacy:
        planner["planner_time_s"] = _stat(plan.get("summary__planner_total_s", []))
        if "transfer__reason" in plan:
            planner["planner_failure_reasons"] = _status_counts(plan["transfer__reason"][~plan["transfer__feasible"]])
    else:
        dcm_error = np.nan
        if plan["feasible"].all():
            time_constant = np.sqrt(plan["height_m"]/plan["gravity_m_s2"])
            capture = plan["position"][-1, :2] + time_constant*plan["velocity"][-1, :2]
            dcm_error = np.linalg.norm(capture-plan["zmp"][-1])
        planner.update(
            planner_time_s=_stat(plan.get("solve_time_s", [])),
            planner_failure_reasons=str(plan.get("failure_reason", "")),
            zmp_support_margin_min_mm=1000*_stat(plan.get("zmp_support_margin_m", []), np.min),
            zmp_transition_margin_min_mm=1000*_stat(plan.get("zmp_transition_margin_m", []), np.min),
            lipm_residual_max_m=_stat(np.r_[plan.get("position_step_residual_m", []),
                                           plan.get("zmp_dynamics_residual_m", [])]),
            lipm_velocity_residual_max_m_s=_stat(plan.get("velocity_step_residual_m_s", [])),
            terminal_dcm_error_mm=1000*dcm_error,
        )
        if "quasistatic__feasible" in plan:
            limited = np.broadcast_to(plan["quasistatic__feasible"], plan["feasible"].shape)
            planner.update(
                quasistatic_solver_status=str(plan["quasistatic__solver_status"]),
                quasistatic_failure_reason=str(plan["quasistatic__failure_reason"]),
                quasistatic_feasible_frames=int(np.count_nonzero(limited)),
                quasistatic_zmp_deficit_max_mm=1000*_stat(plan.get("quasistatic__transfer_zmp_deficit_m", [])),
            )
    return planner


def _dynamics_counts(diag, single, time):
    """逐帧 QP 成功与力学、接触联合通过分别汇总。"""
    if "dy_qp_feasible" not in diag:
        return {}
    force = np.asarray(diag["dy_qp_feasible"], dtype=bool)
    contact = np.asarray(diag["dy_contact_and_dynamics_valid"], dtype=bool)
    failed_contact = force & ~contact
    settings = DynamicsSettings()
    limits = ("support_linear_speed_m_s", "support_angular_speed_rad_s",
              "support_linear_acceleration_m_s2", "support_angular_acceleration_rad_s2")
    reasons = [key for key in limits if np.any(failed_contact & (diag["dy_"+key] > getattr(settings, key)))]
    for key in ("touchdown_impact_risk", "touchdown_impact_unknown"):
        if np.any(failed_contact & diag.get("dy_"+key, False)):
            reasons.append(key)
    return dict(
        dynamics_feasible_frames=int(force.sum()),
        dynamics_contact_frames=int(contact.sum()),
        dynamics_single_support_frames=int((contact & single).sum()),
        dynamics_failure_reasons=_status_counts(diag["dy_failure_reason"][~force]),
        contact_failure_reasons=" | ".join(reasons),
        contact_first_failure_s=float(time[failed_contact][0]) if failed_contact.any() else np.nan,
        support_speed_max_m_s=_stat(diag.get("dy_support_linear_speed_m_s", [])),
    )


def _reference_row(ref):
    """按保存的独立掩码计数，并从同一实际轨迹测 Root 与关节连续性。"""
    diag, meta = ref.diagnostics, ref.metadata
    nq = len(ref.time)
    single = ~(ref.left_contact & ref.right_contact)
    formal = np.asarray(diag.get("reference_success", diag["ik_success"]), dtype=bool)
    if "full_validation_success" in diag:
        kinematic = np.asarray(diag["full_validation_success"], dtype=bool)
        task = kinematic & np.asarray(diag["tracking_success"], dtype=bool)
    else:
        # M2 已按独立姿态、足和限位检查导出，未给定单独的 CoM 目标。
        kinematic, task = formal, None
    try:
        ref.validate_structure()
        admitted = bool(formal.all())
    except ValueError:
        admitted = False
    timing = 1000*np.asarray(diag.get("m35_frame_total_s", diag.get("frame_total_s", [])))
    if not timing.size:
        timing = np.asarray(diag.get("ik_wall_ms", []))
    root_xy = ref.root_position[:, :2]
    root_error = diag["root_error_xyz"] if "root_error_xyz" in diag else ref.root_position-diag["root_prior_position"]
    torso_error = diag.get("root_orientation_error", [])
    if not len(torso_error):
        torso_error = quaternion_error(ref.root_quaternion, diag["root_prior_quaternion"])
    attempts = np.asarray(diag.get("m35_attempt_count", []))
    row = dict(
        reference_status="admitted" if admitted else "rejected",
        frames=nq,
        duration_s=float(ref.time[-1]-ref.time[0]),
        single_support_frames=int(single.sum()),
        kinematic_frames=int(kinematic.sum()),
        task_feasible_frames=int(task.sum()) if task is not None else "",
        strict_sqp_frames=int(np.count_nonzero(diag["optimization_success"])) if "optimization_success" in diag else "",
        strict_stationary_frames=int(np.count_nonzero(diag.get("m35_strict_stationary", diag["converged"])))
        if "converged" in diag else "",
        formal_frames=int(formal.sum()),
        formal_clip=admitted,
        status_counts=_status_counts(diag.get("status", [])),
        com_tracking_max_mm=1000*_stat(diag.get("com_error_norm", [])),
        foot_tracking_max_mm=1000*_stat(diag["foot_position_error"]),
        foot_orientation_max_rad=_stat(diag["foot_orientation_error"]),
        torso_orientation_max_rad=_stat(torso_error),
        root_z_error_max_mm=1000*_stat(abs(root_error[:, 2])),
        root_xy_excursion_max_mm=1000*_peak_norm(root_xy-root_xy[0]),
        root_step_max_mm=1000*_peak_norm(np.diff(ref.root_position, axis=0)),
        root_speed_max_m_s=_peak_norm(diag["root_velocity"]),
        root_angular_speed_max_rad_s=_peak_norm(diag["root_angular_velocity"]),
        joint_step_max_rad=_stat(abs(np.diff(ref.joint_position, axis=0))),
        joint_speed_max_rad_s=_stat(abs(ref.joint_velocity)),
        joint_acceleration_max_rad_s2=_stat(abs(np.asarray(diag.get("joint_acceleration", [])))),
        joint_margin_min_rad=_stat(diag.get("joint_limit_margin", []), np.min),
        joint_velocity_margin_min_rad_s=_stat(diag.get("joint_velocity_margin", []), np.min),
        support_projection_margin_min_mm=1000*_stat(diag.get("support_margin", []), np.min),
        collision_depth_max_mm=1000*_stat(diag.get("collision_depth", [])),
        projected_gradient_max=_stat(diag.get("m35_projected_gradient", [])),
        restarted_frames=int(np.count_nonzero(attempts > 1)) if attempts.size else "",
        generation_time_s=float(meta.get("m35_solve_s", meta.get("generation_s", np.nan))),
        frame_mean_ms=_stat(timing, np.mean),
        frame_p95_ms=_stat(timing, lambda value: np.percentile(value, 95)),
        frame_max_ms=_stat(timing),
    )
    for target, current, old in (("fk_com_time_s", "mjcf_fk_s", "fk_com_s"),
                                 ("jacobian_time_s", "mjcf_jacobian_s", "jacobian_s"),
                                 ("qp_time_s", "qp_solve_s", "qp_solve_s"),
                                 ("nonlinear_validation_time_s", "nonlinear_validation_s", "nonlinear_validation_s")):
        row[target] = _stat(diag.get("m35_work_"+current, diag.get(old, [])), np.sum)
    row.update(_dynamics_counts(diag, single, ref.time))
    if "dy_qp_feasible" in diag:
        row.update(
            dynamics_first_failure_s=meta.get("dy_first_infeasible_s", np.nan),
            dynamics_time_s=meta.get("dy_total_analysis_s", np.nan),
            contact_cop_margin_min_mm=1000*meta.get("dy_cop_margin_min_m", np.nan),
            contact_friction_peak_ratio=meta.get("dy_friction_utilization_max", np.nan),
            torque_margin_min_nm=meta.get("dy_min_torque_margin_nm", np.nan),
            touchdown_preimpact_min_m_s=meta.get("dy_preimpact_normal_speed_m_s", np.nan),
            touchdown_impact_risk=meta.get("dy_touchdown_impact_risk", ""),
        )
    return row


def _base_row(case, scene, group):
    return dict(experiment=case, m2_source=scene, group=group)


def _newton_row(path, full_path):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        # 只有同一正式全身参考实际完成的仿真才进入该行。
        if Path(str(data["reference_path"])).resolve() != full_path.resolve():
            return {}
        return dict(newton_b2_outcome=str(data["summary__outcome"]),
                    newton_b2_fall_time_s=_stat(data.get("summary__fall_time_s", [])))


def _write_comparison(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _plot_suite(path, rows, series):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    panels = [row for row in rows if "frames" in row or "planner_frames" in row]
    fig, axes = plt.subplot_mosaic(
        [["status", "zmp"], ["status", "com"], ["status", "root"], ["status", "timing"]],
        figsize=(15, 9.5), width_ratios=(1.1, 1), layout="constrained",
    )
    columns = ("LIPM/CoM", "Kinematics", "Task", "Strict SQP", "Admission", "Dyn + contact")
    masks = ("planner_feasible_frames", "kinematic_frames", "task_feasible_frames", "strict_sqp_frames",
             "formal_frames", "dynamics_contact_frames")
    heat = np.full((len(panels), len(masks)), np.nan)
    for index, row in enumerate(panels):
        for column, mask in enumerate(masks):
            total = row.get("planner_frames" if column == 0 else "frames", 0)
            count = row.get(mask, "")
            if total and count != "":
                heat[index, column] = 100.0*count/total
    state = axes["status"]
    if panels:
        palette = plt.colormaps["RdYlGn"].with_extremes(bad="#edf0f3")
        state.imshow(np.ma.masked_invalid(heat), aspect="auto", cmap=palette, norm=Normalize(0, 100))
        state.set_xticks(range(len(columns)), columns, rotation=24, ha="right")
        state.set_yticks(range(len(panels)), [f"{r['experiment']} · {GROUP_LABELS[r['group']]}" for r in panels])
        for (i, j), score in np.ndenumerate(heat):
            label = f"{score:.1f}".removesuffix(".0") if np.isfinite(score) else "–"
            state.text(j, i, label, ha="center", va="center", fontsize=8,
                       color="white" if 0 <= score < 8 or score > 92 else "#17222e")
        for index in range(1, len(panels)):
            if panels[index]["experiment"] != panels[index-1]["experiment"]:
                state.axhline(index-.5, color="white", lw=2.)
    state.set_title("Frame pass rates (%)  ·  A M2 / B M3.1+3.3 / SQP fixed targets / C new pipeline", fontsize=10)
    colors = {case: plt.colormaps["tab10"](i) for i, case in enumerate(series)}
    for case, (plan, ref) in series.items():
        color = colors[case]
        if "zmp_support_margin_m" in plan:
            axes["zmp"].plot(plan["time"], 1000*plan["zmp_support_margin_m"], label=case, color=color)
        if ref is not None:
            axes["com"].plot(ref.time, 1000*ref.diagnostics["com_error_norm"], label=case, color=color)
            step = 1000*np.linalg.norm(np.diff(ref.root_position, axis=0), axis=1)
            axes["root"].plot(ref.time[1:], step, label=case, color=color)
    axes["zmp"].axhline(0, color="grey", ls=":", lw=.9)
    axes["com"].axhline(2, color="grey", ls=":", lw=.9)
    axes["zmp"].set(title="C · planned ZMP margin in the eroded support region", ylabel="Margin (mm)")
    axes["com"].set(title="C · independent full-body CoM tracking", ylabel="Error (mm)")
    axes["root"].set(title="C · adjacent Root position changes", ylabel="XYZ step (mm)", xlabel="Time (s)")
    for key in ("zmp", "com", "root"):
        ax = axes[key]
        if ax.get_legend_handles_labels()[0]:
            ax.legend(ncol=4, fontsize=7, loc="best")
        ax.grid(alpha=.23)
    performance = [row for row in panels if row["group"] in (SQP, FULL) and np.isfinite(row.get("frame_p95_ms", np.nan))]
    if performance:
        x = np.arange(len(performance))
        for field, marker, label in (("frame_mean_ms", "o", "Mean"), ("frame_p95_ms", "^", "P95"),
                                     ("frame_max_ms", "_", "Max")):
            axes["timing"].plot(x, [row[field] for row in performance], marker=marker, ms=6, ls="none", label=label)
        axes["timing"].set_xticks(x, [f"{row['experiment']} {GROUP_LABELS[row['group']]}" for row in performance],
                                 rotation=28, ha="right", fontsize=7)
        axes["timing"].legend(ncol=3, fontsize=7)
    axes["timing"].axhline(20, color="grey", ls=":", lw=.9)
    axes["timing"].set(title="Per-frame generation wall time", ylabel="Time (ms)")
    axes["timing"].grid(axis="y", alpha=.23)
    fig.suptitle("M3.5 · Foot + CoM driven generation", fontsize=14)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize_suite(output, cases, legacy_config, dynamics, effort):
    """就地读取真实产物，用一份汇总表和一张图标出各阶段完成情况。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    m2_dir = Path(legacy_config["reference_directory"])
    old_plan_dir = Path(legacy_config["com_directory"])
    old_dir = Path(legacy_config["output_directory"]).parent
    settings = DynamicsSettings()
    rows, series = [], {}
    for case, scene in cases.items():
        source_path = m2_dir/f"{scene}.npz"
        raw_row = _base_row(case, scene, M2)
        if source_path.is_file():
            raw = MotionReference.load(source_path)
            record = analyze_reference(raw, dynamics, settings, effort, 0.0)
            record["root_indices"] = dynamics.root_dof_indices
            _store_dynamics(raw, record, summarize_dynamics(record, case, M2, settings))
            raw_row.update(_reference_row(raw))
        else:
            raw_row["reference_status"] = "unavailable"
        rows.append(raw_row)

        old_plan = _load_plan(old_plan_dir/f"{case}.npz")
        old_row = _base_row(case, scene, LEGACY) | _planner_row(old_plan, legacy=True)
        if (old_dir/"sqp"/f"{case}.npz").is_file() and (old_dir/"dynamics"/f"{case}.npz").is_file():
            old_row.update(_reference_row(load_baseline(case, old_dir)))
        elif old_plan and not old_plan["feasible"].all():
            old_row["reference_status"] = "planner_infeasible"
        else:
            old_row["reference_status"] = "unavailable"
        rows.append(old_row)

        sqp_path = output/"sqp"/f"{case}.npz"
        if sqp_path.is_file():
            fixed = MotionReference.load(sqp_path, allow_failures=True)
            rows.append(_base_row(case, scene, SQP) | _planner_row(old_plan, legacy=True) | _reference_row(fixed))

        plan = _load_plan(output/"com"/f"{case}.npz")
        full_path = output/"full_body"/f"{case}.npz"
        full_row = _base_row(case, scene, FULL) | _planner_row(plan, legacy=False)
        ref = MotionReference.load(full_path, allow_failures=True) if full_path.is_file() else None
        if ref is not None:
            full_row.update(_reference_row(ref))
            full_row.update(_newton_row(output/"newton"/f"B2_{case}.npz", full_path))
        elif plan and not plan["feasible"].all():
            full_row["reference_status"] = "planner_infeasible"
        else:
            full_row["reference_status"] = "unavailable"
        rows.append(full_row)
        series[case] = (plan, ref)
    _write_comparison(output/"comparison.csv", rows)
    _plot_suite(output/"comparison.png", rows, series)
    return rows
