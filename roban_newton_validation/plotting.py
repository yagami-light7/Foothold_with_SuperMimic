"""单张综合诊断图，不导出逐帧图像或额外 JSON。"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _row_rms(value: np.ndarray) -> np.ndarray:
    """按帧计算有限分量的均方根，整帧缺失时保留 NaN。"""
    value = np.asarray(value, dtype=float)
    valid = np.isfinite(value)
    count = np.sum(valid, axis=-1)
    total = np.sum(np.where(valid, value**2, 0), axis=-1)
    return np.sqrt(
        np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
    )


def _row_max(value: np.ndarray) -> np.ndarray:
    """按帧求最大值，不触发全缺失样本警告。"""
    value = np.asarray(value, dtype=float)
    valid = np.isfinite(value)
    result = np.max(np.where(valid, value, -np.inf), axis=-1)
    return np.where(np.any(valid, axis=-1), result, np.nan)


def plot_diagnostics(
    trajectory: Mapping[str, np.ndarray],
    summary: Mapping,
    diagnostics: Mapping[str, np.ndarray],
    path: str | Path,
) -> Path:
    """绘制关节、Root、足、接触、滑移、力矩及 CoM；缺测曲线留空并说明。"""
    time = np.asarray(trajectory["time"], dtype=float)
    count = len(time)

    def read(name: str, tail: tuple = ()) -> np.ndarray:
        return np.asarray(
            trajectory.get(name, np.full((count, *tail), np.nan)), dtype=float
        )

    def diag(name: str, tail: tuple = ()) -> np.ndarray:
        return np.asarray(
            diagnostics.get(name, np.full((count, *tail), np.nan)), dtype=float
        )

    colors = ("tab:blue", "tab:orange")
    figure, axes = plt.subplots(6, 2, figsize=(16, 21), constrained_layout=False)
    axes = axes.ravel()
    for axis in axes:
        axis.grid(alpha=0.22)
        axis.set_xlabel("Time [s]")
        axis.tick_params(labelsize=8)

    q, qref = read("joint_position", (21,)), read("reference_joint_position", (21,))
    names = np.asarray(trajectory.get("joint_names", []), dtype=str)
    # 选取躯干和左右腿的代表关节；完整 21 关节误差由下一格汇总。
    selected = [0, 1, 3, 5, 7, 9]
    for index in selected:
        label = str(names[index]) if len(names) == 21 else f"joint {index}"
        (line,) = axes[0].plot(time, q[:, index], lw=0.9, label=label)
        axes[0].plot(
            time, qref[:, index], "--", color=line.get_color(), lw=0.6, alpha=0.65
        )
    axes[0].set(
        title="Joint positions: measured / reference dashed", ylabel="Position [rad]"
    )
    axes[0].legend(fontsize=7, ncol=3)
    axes[1].plot(
        time, _row_rms(diag("joint_position_error", (21,))), label="position RMSE"
    )
    axes[1].set(title="All 21 joints: tracking error", ylabel="Position error [rad]")
    right = axes[1].twinx()
    right.plot(
        time,
        _row_rms(diag("joint_velocity_error", (21,))),
        color="tab:red",
        label="velocity RMSE",
        alpha=0.8,
    )
    right.set_ylabel("Velocity error [rad/s]", color="tab:red")

    root, rootref = read("root_position", (3,)), read("reference_root_position", (3,))
    for index, label in enumerate(("x", "y", "z")):
        (line,) = axes[2].plot(time, root[:, index], lw=1, label=label)
        axes[2].plot(time, rootref[:, index], "--", color=line.get_color(), lw=0.8)
    axes[2].set(
        title="Root world position: measured / reference dashed", ylabel="Position [m]"
    )
    axes[2].legend(fontsize=8)
    axes[3].plot(time, diag("root_position_error") * 1000, label="position error [mm]")
    axes[3].set(title="Root pose error and tilt", ylabel="Position error [mm]")
    right = axes[3].twinx()
    right.plot(
        time,
        np.rad2deg(diag("root_orientation_error")),
        color="tab:orange",
        label="orientation error",
    )
    right.plot(
        time, np.rad2deg(diag("root_tilt")), color="tab:red", alpha=0.65, label="tilt"
    )
    right.axhline(
        np.rad2deg(summary.get("fall_maximum_root_tilt_rad", np.pi / 3)),
        color="tab:red",
        ls=":",
        lw=0.8,
    )
    right.set_ylabel("Orientation error / tilt [deg]")
    right.legend(fontsize=7, loc="upper right")

    for foot, label in enumerate(("left", "right")):
        axes[4].plot(
            time,
            diag("foot_position_error", (2,))[:, foot] * 1000,
            color=colors[foot],
            label=label,
        )
    axes[4].set(title="Foot pose errors", ylabel="Position error [mm]")
    axes[4].legend(fontsize=8)
    right = axes[4].twinx()
    for foot in range(2):
        right.plot(
            time,
            np.rad2deg(diag("foot_orientation_error", (2,))[:, foot]),
            "--",
            color=colors[foot],
            alpha=0.6,
        )
    right.set_ylabel("Orientation error dashed [deg]")
    z, feetref = read("foot_min_z", (2,)), read("reference_foot_position", (2, 3))
    for foot, label in enumerate(("left", "right")):
        axes[5].plot(
            time,
            z[:, foot] * 1000,
            color=colors[foot],
            label=label + " lowest geometry",
        )
        axes[5].plot(
            time,
            feetref[:, foot, 2] * 1000,
            "--",
            color=colors[foot],
            lw=0.8,
            alpha=0.7,
        )
    axes[5].axhline(0, color="black", lw=0.7)
    axes[5].set(
        title="Ground clearance: geometry / reference sole dashed", ylabel="Height [mm]"
    )
    axes[5].legend(fontsize=7)

    planned, actual = read("planned_contact", (2,)), diag("actual_contact", (2,))
    for foot, label in enumerate(("left", "right")):
        offset = foot * 1.4
        axes[6].step(
            time,
            planned[:, foot] + offset,
            where="post",
            color=colors[foot],
            label=label + " planned",
        )
        axes[6].step(
            time,
            actual[:, foot] * 0.85 + offset,
            where="post",
            color=colors[foot],
            ls=":",
            label=label + " actual",
        )
    axes[6].set(
        title="Contact schedule and force-threshold measurement",
        ylabel="Contact (right offset)",
    )
    axes[6].legend(fontsize=7, ncol=2)
    force = read("contact_force", (2, 3))
    for foot, label in enumerate(("left", "right")):
        axes[7].plot(
            time, force[:, foot, 2], color=colors[foot], label=label + " vertical"
        )
        axes[7].plot(
            time,
            np.linalg.norm(force[:, foot, :2], axis=-1),
            "--",
            color=colors[foot],
            lw=0.8,
            label=label + " tangential",
        )
    axes[7].set(title="Measured ground contact force", ylabel="Force [N]")
    axes[7].legend(fontsize=7, ncol=2)

    for foot, label in enumerate(("left", "right")):
        axes[8].plot(
            time,
            diag("planned_stance_slip_speed", (2,))[:, foot],
            color=colors[foot],
            label=label + " speed",
        )
    axes[8].set(
        title="Planned stance: tangential speed and segment displacement",
        ylabel="Slip speed [m/s]",
    )
    right = axes[8].twinx()
    for foot in range(2):
        right.plot(
            time,
            diag("planned_stance_displacement", (2,))[:, foot] * 1000,
            "--",
            color=colors[foot],
            alpha=0.55,
        )
    right.set_ylabel("Displacement dashed [mm]")
    axes[8].legend(fontsize=7)
    axes[9].plot(
        time, _row_max(diag("torque_fraction", (21,))), label="max |applied| / limit"
    )
    axes[9].plot(
        time,
        _row_max(diag("torque_command_fraction", (21,))),
        "--",
        label="max |command| / limit",
        alpha=0.7,
    )
    axes[9].axhline(1, color="black", lw=0.8)
    axes[9].set(title="Torque and saturation", ylabel="Torque / per-joint limit")
    axes[9].text(
        0.02,
        0.97,
        f"Peak applied: {summary.get('torque_peak_nm', np.nan):.3g} N m",
        transform=axes[9].transAxes,
        fontsize=8,
        va="top",
    )
    right = axes[9].twinx()
    # 饱和比例严格来自原始命令，不把低于阈值的未知帧当成未饱和。
    saturated = diag("torque_saturated", (21,))
    valid = np.isfinite(saturated)
    denominator = valid.sum(axis=1)
    ratio = np.divide(
        np.where(valid, saturated, 0).sum(axis=1),
        denominator,
        out=np.full(count, np.nan),
        where=denominator > 0,
    )
    right.plot(time, ratio, color="tab:red", alpha=0.45)
    right.set(ylabel="Saturated joint fraction", ylim=(-0.02, 1.02))
    axes[9].legend(fontsize=7)

    com, comref = read("com_position", (3,)), read("reference_com_position", (3,))
    axes[10].plot(com[:, 0], com[:, 1], label="measured CoM")
    axes[10].plot(comref[:, 0], comref[:, 1], "--", label="reference CoM")
    axes[10].plot(root[:, 0], root[:, 1], ":", label="measured Root")
    feet = read("foot_position", (2, 3))
    for foot, label in enumerate(("left foot", "right foot")):
        axes[10].plot(
            feet[:, foot, 0],
            feet[:, foot, 1],
            color=colors[foot],
            lw=0.8,
            alpha=0.6,
            label=label,
        )
        axes[10].plot(
            feetref[:, foot, 0],
            feetref[:, foot, 1],
            "--",
            color=colors[foot],
            lw=0.7,
            alpha=0.6,
        )
    axes[10].set(
        title="CoM, Root and foot XY; foot reference dashed",
        xlabel="World x [m]",
        ylabel="World y [m]",
    )
    axes[10].set_aspect("equal", adjustable="datalim")
    axes[10].legend(fontsize=7, ncol=2)
    axes[11].plot(
        time, diag("support_margin_planned_contact") * 1000, label="planned contact"
    )
    axes[11].plot(
        time,
        diag("support_margin_actual_contact") * 1000,
        label="measured contact",
        alpha=0.8,
    )
    axes[11].plot(
        time,
        diag("support_margin_reference_planned_contact") * 1000,
        "--",
        label="reference / planned",
        alpha=0.6,
    )
    axes[11].axhline(0, color="black", lw=0.7)
    axes[11].set(
        title="CoM projection margin: rectangle proxy, not ZMP",
        ylabel="Signed support margin [mm]",
    )
    right = axes[11].twinx()
    right.plot(time, diag("root_height"), color="tab:red", lw=0.7, alpha=0.5)
    right.axhline(
        summary.get("fall_minimum_root_height_m", 0.45), color="tab:red", ls=":", lw=0.7
    )
    right.set_ylabel("Root height [m]", color="tab:red")
    axes[11].legend(fontsize=7)

    fall_time = float(summary.get("fall_time_s", np.nan))
    if np.isfinite(fall_time):
        for index, axis in enumerate(axes):
            if index != 10:
                axis.axvline(fall_time, color="crimson", ls=":", lw=0.9)
    mode, scenario = summary.get("mode", "?"), summary.get("scenario", "")
    interpretation = {
        "A": "Kinematic state playback; contact forces do not establish dynamic feasibility.",
        "B1": "Externally prescribed Root; only actuated joints evolve under PD and gravity.",
        "B2": "Free-floating Root after initialization; joint PD only, no balance controller.",
    }.get(mode, "")
    figure.suptitle(
        f"{summary.get('reference_group', 'unspecified')} | {scenario} | {mode}\n{interpretation}", fontsize=13, y=0.993
    )
    missing = ", ".join(summary.get("missing_arrays", [])) or "none"
    footer = "Missing measurements (blank curves / NaN metrics): " + missing
    footer += f"\nContact threshold: force norm > {summary.get('contact_force_threshold_n', 1):g} N. Foot support is a geometric rectangle proxy. Red dotted line: sustained fall onset."
    figure.text(0.04, 0.015, textwrap.fill(footer, 155), fontsize=8, va="bottom")
    figure.tight_layout(rect=(0.02, 0.05, 0.98, 0.965), h_pad=1.6, w_pad=2.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path
