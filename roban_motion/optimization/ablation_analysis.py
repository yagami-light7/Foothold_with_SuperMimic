"""M3.4 的独立力学复核、逐组汇总与合并图形。"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from ..dynamics import DynamicsSettings, analyze_reference, audit_newton_model
from ..dynamics import summarize as summarize_dynamics
from ..dynamics_model import RobanDynamics
from ..reference import MotionReference


SCENARIOS = ("E0", "E1", "E2")
VARIANTS = ("A", "B", "C05", "C1", "C2", "C5", "C10")
BASELINE = "M3.3"
_DYNAMICS_ARRAYS = (
    "qp_feasible",
    "strict_status",
    "contact_kinematics_valid",
    "contact_and_dynamics_valid",
    "failure_reason",
    "root_force_residual_n",
    "root_moment_residual_nm",
    "slack_scaled_norm",
    "torque_nm",
    "torque_margin_nm",
    "contact_wrench",
    "normal_force_n",
    "cop_margin_m",
    "inner_cop_margin_m",
    "friction_utilization",
    "support_linear_speed_m_s",
    "support_angular_speed_rad_s",
    "support_linear_acceleration_m_s2",
    "support_angular_acceleration_rad_s2",
    "touchdown_normal_velocity_m_s",
    "touchdown_impact_risk",
    "preferred_normal_force_n",
    "minimum_swing_load_n",
    "sensitivity_feasible",
    "sensitivity_available",
)
_DYNAMICS_METRICS = (
    "first_infeasible_s",
    "failure_reasons",
    "root_force_residual_max_n",
    "root_moment_residual_max_nm",
    "min_torque_margin_nm",
    "friction_utilization_max",
    "cop_margin_min_m",
    "preimpact_normal_speed_m_s",
    "touchdown_impact_risk",
    "lift_off_swing_minimum_n",
    "coarse_derivative_feasibility_changes",
    "total_analysis_s",
)


def _store_dynamics(reference, record, summary):
    """逐帧只保留力/接触复核和失败依据，时间与姿态复用参考字段。"""
    reference.diagnostics.update({
        "dy_" + key: np.asarray(record[key]) for key in _DYNAMICS_ARRAYS
    })
    reference.metadata.update({"dy_" + key: summary[key] for key in _DYNAMICS_METRICS})


class AblationDynamics:
    """每次实验仅加载一次原 MJCF，使用 M3.3 的参数和已审计限幅。"""

    def __init__(self, robot=None):
        self.model = RobanDynamics(robot)
        self.settings = DynamicsSettings()
        self.effort, self.audit = audit_newton_model(
            self.model,
            Path("configs/newton_validation.yaml"),
            Path("outputs/newton_validation/pd_800hz/B2_S1.npz"),
        )

    def attach(self, reference):
        """允许复核未收敛候选，保留原参考的严格加载掩码。"""
        meta = reference.metadata
        prep = float(meta.get("pre_shift_duration_s", 0.0))
        record = analyze_reference(reference, self.model, self.settings, self.effort, prep)
        record["root_indices"] = self.model.root_dof_indices
        summary = summarize_dynamics(record, str(meta["scenario"]), str(meta["ablation_variant"]), self.settings)
        _store_dynamics(reference, record, summary)
        meta.update({
            "dy_diagnostic_only": not bool(reference.diagnostics["reference_success"].all()),
            "dy_model_mjcf": self.model.audit["mjcf_path"],
            "dy_friction": self.settings.friction,
            "dy_effort_limit_nm": self.effort,
            "dy_audit_source": self.audit["newton_reference"],
        })
        return summary


def load_baseline(case, baseline_dir=Path("outputs/m3_3")):
    """读取同一场景的 M3.3 联合优化与已完成的力学审计。"""
    baseline_dir = Path(baseline_dir)
    reference = MotionReference.load(baseline_dir / "sqp" / f"{case}.npz", allow_failures=True)
    with np.load(baseline_dir / "dynamics" / f"{case}.npz", allow_pickle=False) as source:
        pairs = (
            ("time", reference.time),
            ("root_position", reference.root_position),
            ("com_position", reference.com_position),
            ("contacts", np.column_stack((reference.left_contact, reference.right_contact))),
            ("source_reference_success", reference.diagnostics["reference_success"]),
        )
        if not all(np.array_equal(source["com_aware__" + name], value) for name, value in pairs):
            raise ValueError(f"{case} 的 M3.3 逆动力学和参考帧不一致")
        record = {key: source["com_aware__" + key] for key in _DYNAMICS_ARRAYS}
        summary = {key: source["com_aware__summary__" + key].item() for key in _DYNAMICS_METRICS}
    _store_dynamics(reference, record, summary)
    reference.metadata.update(ablation_variant=BASELINE, ablation_com_limit_m=np.nan, scenario=case)
    return reference


def _phase_labels(reference):
    """在原节点识别准备、离地、单支撑、触地及其余双支撑。"""
    time = reference.time
    diag = reference.diagnostics
    phase = np.full(len(time), "standing", dtype="U20")
    lift = np.asarray(diag["step_lift_off_time"])
    touchdown = np.asarray(diag["step_touchdown_time"])
    if len(lift):
        phase[:] = "double_support"
        phase[time < float(reference.metadata["pre_shift_duration_s"]) - 1e-9] = "pre_shift"
        phase[~(reference.left_contact & reference.right_contact)] = "single_support"
        phase[time > touchdown[-1] + 1e-9] = "terminal_support"
        for events, label in ((lift, "lift_off"), (touchdown, "touchdown")):
            for event in events:
                phase[np.isclose(time, event, atol=1e-9, rtol=0)] = label
    return phase


def _finite_stat(values, operation=np.max):
    array = np.asarray(values)
    finite = array[np.isfinite(array)]
    return float(operation(finite)) if finite.size else np.nan


def _count_status(values):
    return " | ".join(f"{status}={count}" for status, count in sorted(Counter(values).items()))


def _final_history_values(diag, name, size):
    """选取每帧最后一条迭代记录，缺失驻点检查的帧保留 NaN。"""
    result = np.full(size, np.nan)
    frames = np.asarray(diag.get("history_frame", []), dtype=int)
    if name in diag and len(frames):
        frame, reverse_index = np.unique(frames[::-1], return_index=True)
        result[frame] = np.asarray(diag[name])[len(frames) - 1 - reverse_index]
    return result


def _active_fraction(diag, selection):
    """按迭代统计活动约束比例，缺失记录保留空值。"""
    lower = np.asarray(diag.get("history_active_lower", []))
    upper = np.asarray(diag.get("history_active_upper", []))
    if lower.ndim != 2 or not len(lower):
        return np.nan
    active = (lower | upper)[:, selection]
    return float(np.any(active, axis=1).mean())


def summarize(reference):
    """逐项给出物理可行、任务可行、严格准入及状态统计。"""
    diag, meta = reference.diagnostics, reference.metadata
    variant = str(meta["ablation_variant"])
    root = np.asarray(diag["root_error_xyz"])
    root_xy = 1000.0 * np.linalg.norm(root[:, :2], axis=-1)
    root_z = 1000.0 * abs(root[:, 2])
    root_norm = 1000.0 * np.linalg.norm(root, axis=-1)
    com = 1000.0 * np.linalg.norm(diag["com_error_xyz"], axis=-1)
    feet = 1e6 * np.max(diag["foot_position_error"], axis=-1)
    root_angle = diag["root_orientation_error"]
    physical = np.asarray(diag["full_validation_success"], dtype=bool)
    tolerance = float(meta.get("ablation_com_limit_m", np.nan))
    nominal_com = float(meta.get("tracking_tolerance_m", 0.002))
    com_under_limit = np.asarray(diag.get("ablation_com_feasible", (
        com <= 1000.0 * (tolerance if np.isfinite(tolerance) else nominal_com)
    )), dtype=bool)
    root_accepted = diag.get("ablation_root_feasible", (
        (root_norm <= 1000.0 * float(meta["root_position_tolerance_m"]))
        & (root_angle <= float(meta["root_orientation_tolerance_rad"]))
    ))
    # A/B 的消融任务与原联合准入不同，曲线额外保存所有候选的原 2 mm 检查。
    goal = np.asarray(diag.get("ablation_task_feasible", (
        physical & root_accepted & com_under_limit
    )), dtype=bool)
    strict = np.asarray(diag["reference_success"], dtype=bool)
    statuses = diag["status"].astype(str)
    phase = _phase_labels(reference)
    peaks = " | ".join(
        f"{label}={_finite_stat(root_xy[phase == label]):.3f}"
        for label in dict.fromkeys(phase.tolist())
    )
    maximum_index = int(np.nanargmax(root_xy)) if np.isfinite(root_xy).any() else -1
    index = maximum_index if maximum_index >= 0 else None
    stationarity = _final_history_values(diag, "history_projected_gradient", len(root))
    timing = 1000.0 * np.asarray(diag["frame_total_s"])
    dyn = np.asarray(diag["dy_qp_feasible"], dtype=bool)
    dyn_contact = np.asarray(diag["dy_contact_and_dynamics_valid"], dtype=bool)
    com_constraint = physical & com_under_limit
    names = list(meta["solver_joint_names"])
    actuated = [name in meta["joint_names"] for name in names]
    root_q = [name.startswith("root_") for name in names]
    predicted = np.asarray(diag.get("history_predicted_decrease", []))
    actual = np.asarray(diag.get("history_actual_decrease", []))
    row = dict(
        experiment=meta["scenario"],
        variant=variant,
        frames=len(root),
        com_limit_mm=1000.0 * tolerance,
        kinematic_frames=int(physical.sum()),
        task_frames=int(goal.sum()),
        task_ratio=float(goal.mean()),
        root_accepted_frames=int(np.sum(physical & root_accepted)),
        com_feasible_frames=int(com_constraint.sum()),
        nominal_com_2mm_frames=int(np.sum(physical & (com <= 2.0))),
        converged_frames=int(np.sum(diag.get("converged", diag["optimization_success"]))),
        optimization_feasible_frames=int(np.sum(diag["optimization_success"])),
        reference_success_frames=int(strict.sum()),
        reference_success_ratio=float(strict.mean()),
        status_counts=_count_status(statuses),
        dynamics_feasible_frames=int(dyn.sum()),
        dynamics_feasible_ratio=float(dyn.mean()),
        dynamics_contact_frames=int(dyn_contact.sum()),
        dynamics_task_frames=int(np.sum(dyn_contact & goal)),
        dynamics_failure_reasons=meta["dy_failure_reasons"],
        dynamic_fail_first_s=meta["dy_first_infeasible_s"],
        dynamics_torque_margin_min_nm=meta["dy_min_torque_margin_nm"],
        dynamics_cop_margin_min_mm=1000.0 * meta["dy_cop_margin_min_m"],
        dynamics_peak_friction=meta["dy_friction_utilization_max"],
        dynamics_total_s=meta["dy_total_analysis_s"],
        root_position_max_mm=_finite_stat(root_norm),
        root_xy_max_mm=_finite_stat(root_xy),
        root_z_max_mm=_finite_stat(root_z),
        root_angle_max_rad=_finite_stat(root_angle),
        root_xy_max_com_feasible_mm=_finite_stat(root_xy[com_constraint]),
        root_xyz_max_com_feasible_mm=_finite_stat(root_norm[com_constraint]),
        com_max_com_feasible_mm=_finite_stat(com[com_constraint]),
        com_max_mm=_finite_stat(com),
        foot_max_um=_finite_stat(feet),
        foot_angle_max_rad=_finite_stat(diag["foot_orientation_error"]),
        root_xy_peak_by_phase_mm=peaks,
        root_xy_peak_frame=maximum_index,
        root_xy_peak_time_s=float(reference.time[index]) if index is not None else np.nan,
        root_xy_peak_phase=str(phase[index]) if index is not None else "",
        root_xy_peak_joint_margin_rad=_finite_stat(diag["joint_limit_margin"][index], np.min) if index is not None else np.nan,
        root_xy_peak_velocity_margin_rad_s=_finite_stat(diag["joint_velocity_margin"][index], np.min) if index is not None else np.nan,
        joint_margin_min_rad=_finite_stat(diag["joint_limit_margin"], np.min),
        joint_velocity_margin_min_rad_s=_finite_stat(diag["joint_velocity_margin"], np.min),
        root_linear_rate_max_m_s=_finite_stat(np.linalg.norm(diag["root_velocity"], axis=-1)),
        root_angular_rate_max_rad_s=_finite_stat(np.linalg.norm(diag["root_angular_velocity"], axis=-1)),
        root_xyz_step_max_mm=1000.0 * _finite_stat(np.linalg.norm(np.diff(reference.root_position, axis=0), axis=-1)),
        frame_mean_ms=_finite_stat(timing, np.mean),
        frame_p95_ms=_finite_stat(timing, lambda v: np.percentile(v, 95)),
        frame_max_ms=_finite_stat(timing),
        final_pg_max=_finite_stat(stationarity),
        final_pg_median=_finite_stat(stationarity, np.median),
        armijo_requested_max=_finite_stat(diag.get("history_armijo_required_decrease", [])),
        predicted_drop_max=_finite_stat(predicted),
        actual_drop_max=_finite_stat(actual),
        trial_model_ratio_median=_finite_stat(diag.get("history_model_ratio", []), np.median),
        hessian_condition_max=_finite_stat(diag.get("history_hessian_condition", [])),
        active_joint_iteration_ratio=_active_fraction(diag, actuated),
        active_root_iteration_ratio=_active_fraction(diag, root_q),
    )
    for key in ("fk_com_s", "jacobian_s", "input_transfer_s", "output_transfer_s", "nullspace_s",
                "qp_construction_s", "qp_solve_s", "nonlinear_validation_s"):
        values = np.asarray(diag.get(key, []))
        row[key] = float(values.sum()) if len(values) else np.nan
    return row


def write_comparison(output, rows):
    """统一汇总列，输出可直接读取的单份 UTF-8 CSV。"""
    if not rows:
        return
    with (Path(output) / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format(value, ".9g") if isinstance(value, float) else value
                             for key, value in row.items()})


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _plot_series(reference):
    diag = reference.diagnostics
    delta = diag["root_error_xyz"]
    return (
        1000.0 * np.linalg.norm(delta[:, :2], axis=-1),
        1000.0 * delta[:, 2],
        diag["root_orientation_error"],
        1000.0 * np.linalg.norm(diag["com_error_xyz"], axis=-1),
        1e6 * np.max(diag["foot_position_error"], axis=1),
        1000.0 * np.linalg.norm(diag["root_velocity"], axis=-1),
    )


def plot_case(output, case, variants, original):
    """一张图呈现原目标下 Root、CoM、双足误差及 Root 线速度。"""
    plt = _pyplot()
    references = dict(variants)
    references[BASELINE] = original
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 9), sharex=True, layout="constrained")
    axes = axes.ravel()
    options = dict(A="#0072b2", B="#d55e00")
    colors = plt.get_cmap("viridis")(np.linspace(0.1, 0.8, 5))
    options.update(dict(zip(VARIANTS[2:], colors, strict=True)))
    for name in (*VARIANTS, BASELINE):
        if name not in references:
            continue
        reference = references[name]
        style = dict(color=options.get(name, "#484848"), linestyle="--" if name == BASELINE else "-")
        label = name
        if name.startswith("C"):
            label = f"C {1000.0 * float(reference.metadata['ablation_com_limit_m']):g} mm"
        for axis, series in zip(axes, _plot_series(reference), strict=True):
            axis.plot(reference.time, series, linewidth=1.2, label=label, **style)
    titles = (
        ("Root horizontal tracking", "XY error (mm)"),
        ("Root height tracking", "Signed Z error (mm)"),
        ("Root orientation tracking", "Angle error (rad)"),
        ("CoM tracking", "3D error (mm)"),
        ("Foot tracking", "Max. of both feet (µm)"),
        ("Root speed continuity", "Linear speed (mm/s)"),
    )
    for axis, (title, ylabel) in zip(axes, titles, strict=True):
        axis.set(title=title, ylabel=ylabel)
        axis.grid(alpha=.2)
        prep = float(original.metadata.get("pre_shift_duration_s", 0.0))
        if prep > 0:
            axis.axvspan(original.time[0], prep, color="#56b4e9", alpha=.09)
        for events in ("step_lift_off_time", "step_touchdown_time"):
            for event in original.diagnostics[events]:
                axis.axvline(event, linewidth=.8, alpha=.45, color="#333333", linestyle=":")
    axes[3].axhline(2.0, color="#333333", linewidth=1.0, linestyle=":", label="2 mm original gate")
    axes[4].set_yscale("symlog", linthresh=.01)
    axes[4].axhline(1000.0, color="#333333", linewidth=1.0, linestyle=":")
    axes[4].set_xlabel("Time (s)")
    axes[5].set_xlabel("Time (s)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[3].legend(handles=[axes[3].lines[-1]], fontsize=8)
    fig.suptitle(f"{case} | Root–CoM ablation under original foot and contact targets")
    fig.savefig(Path(output) / f"{case}.png", dpi=145)
    plt.close(fig)


def _status_class(status):
    if status.startswith("converged") or status == "initial_state_preserved":
        return "Converged / fixed initial"
    if status == "feasible_stalled_numeric":
        return "Numerical stall"
    if status == "feasible_nonstationary":
        return "Feasible, nonstationary"
    if status == "iteration_limit":
        return "Iteration limit"
    return "Other termination"


def plot_tradeoff(output, rows):
    """比较局部 CoM–Root 权衡、终止状态和原严格加载比例。"""
    plt = _pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), layout="constrained")
    colors = dict(zip(
        ("Converged / fixed initial", "Numerical stall", "Feasible, nonstationary",
         "Iteration limit", "Other termination"),
        ("#009e73", "#f0e442", "#e69f00", "#d55e00", "#cc79a7"),
        strict=True,
    ))
    for column, case in enumerate(SCENARIOS):
        by_variant = {r["variant"]: r for r in rows if r["experiment"] == case}
        if not by_variant:
            continue
        trade = axes[0, column]
        constraints = [by_variant[name] for name in VARIANTS[2:] if name in by_variant]
        for row in constraints:
            feasible_everywhere = row["com_feasible_frames"] == row["frames"]
            trade.scatter(row["com_limit_mm"], row["root_xy_max_com_feasible_mm"],
                          marker="o" if feasible_everywhere else "x", color="#0072b2")
            trade.annotate(f"{row['com_feasible_frames']}/{row['frames']}",
                           (row["com_limit_mm"], row["root_xy_max_com_feasible_mm"]),
                           xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
        if constraints:
            trade.set_xscale("log")
            positions = [row["com_limit_mm"] for row in constraints]
            trade.set_xticks(positions, labels=[f"{position:g}" for position in positions])
        for name, color in (("A", "#0072b2"), ("B", "#d55e00"), (BASELINE, "#494949")):
            if name in by_variant:
                trade.axhline(by_variant[name]["root_xy_max_mm"], color=color, linestyle="--",
                              linewidth=.8, label=f"{name} peak")
        trade.set(title=f"{case} | Root–CoM trade-off", xlabel="CoM radius (mm)",
                  ylabel="Peak Root XY on CoM-feasible frames (mm)")
        trade.grid(alpha=.25)
        trade.legend(loc="best", fontsize=7)
        status = axes[1, column]
        names = [name for name in (*VARIANTS, BASELINE) if name in by_variant]
        shown = []
        for name in names:
            counts = Counter()
            for part in by_variant[name]["status_counts"].split(" | "):
                label, count = part.rsplit("=", maxsplit=1)
                counts[_status_class(label)] += int(count)
            shown.append(counts)
        bottom = np.zeros(len(names))
        x = np.arange(len(names))
        for kind, color in colors.items():
            fraction = np.array([counts[kind] / by_variant[name]["frames"]
                                 for name, counts in zip(names, shown, strict=True)])
            status.bar(x, fraction, bottom=bottom, color=color, label=kind)
            bottom += fraction
        strict = [by_variant[name]["reference_success_ratio"] for name in names]
        status.scatter(x, strict, color="#111111", marker="_", s=100, label="Original strict gate")
        status.set(title=f"{case} | SQP termination", ylabel="Frame fraction", ylim=(0, 1.04))
        status.set_xticks(x, labels=names, rotation=25)
        status.grid(axis="y", alpha=.25)
        if column == 2:
            status.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2)
    fig.suptitle("C markers: all frames feasible (circle), partial coverage (cross)")
    fig.savefig(Path(output) / "tradeoff_status.png", dpi=145)
    plt.close(fig)
