"""将独立 CoM 规划的几何、连续性和不可行诊断汇入单张图片。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .footstep import quaternion_yaw


def plot_com_diagnostics(
    trajectory,
    schedule,
    root_position,
    nominal_com,
    foot_position,
    foot_quaternion,
    output,
):
    """绘制期望轨迹及原 M2 对照；图中不声称已经实现全身运动。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"保留已有诊断图，请使用新路径：{output}")
    time = np.asarray(trajectory.time)
    desired = np.asarray(trajectory.position)
    root = np.asarray(root_position)
    nominal = np.asarray(nominal_com)
    feet, feet_q = np.asarray(foot_position), np.asarray(foot_quaternion)
    size = len(time)
    if (
        desired.shape != (size, 3)
        or root.shape != (size, 3)
        or nominal.shape != (size, 3)
        or feet.shape != (size, 2, 3)
        or feet_q.shape != (size, 2, 4)
        or not np.array_equal(time, schedule.time)
    ):
        raise ValueError("绘图输入必须与同一扩展接触时间轴对齐")

    meta, diag = trajectory.metadata, trajectory.diagnostics
    prep = float(meta["pre_shift_duration_s"])
    velocity_limit = float(meta["maximum_velocity_m_s"])
    acceleration_limit = float(meta["maximum_acceleration_m_s2"])
    safety_margin = float(meta["safety_margin_m"])
    speed = np.linalg.norm(trajectory.velocity, axis=1)
    acceleration = np.linalg.norm(trajectory.acceleration, axis=1)
    failed = ~np.asarray(trajectory.feasible, dtype=bool)
    transitions = np.diff(np.r_[False, failed, False].astype(int))
    failed_intervals = list(
        zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))
    )
    fig, axes = plt.subplots(
        4, 2, figsize=(15, 14), gridspec_kw={"height_ratios": [1.65, 1, 1, 1.12]}
    )
    fig.subplots_adjust(
        left=0.075, right=0.975, bottom=0.065, top=0.935,
        hspace=0.43, wspace=0.24,
    )
    fig.suptitle(
        f"{output.stem} | M3.1 support-aware desired CoM\n"
        "Independent geometric planner | no optimized full-body or physics result",
        fontsize=15,
    )
    left_color, right_color = "#0072B2", "#D98700"
    desired_color, nominal_color = "#6F3C9B", "#7F7F7F"
    axis_colors = ("#D55E00", "#0072B2", "#009E73")

    world = axes[0, 0]
    # 仅显示初末及每次触地后的足底快照，避免将摆动中间几何画成支撑区域。
    snapshots = {0, size - 1}
    snapshots.update(
        min(int(np.searchsorted(time, step.touchdown_time - 1e-10)), size - 1)
        for step in schedule.steps
    )
    for number, frame in enumerate(sorted(snapshots)):
        for foot, color in enumerate((left_color, right_color)):
            polygon = np.asarray(diag["foot_polygons"][frame, foot], dtype=float)
            safe = np.asarray(diag["safe_foot_polygons"][frame, foot], dtype=float)
            side = ("Left", "Right")[foot]
            world.add_patch(
                Polygon(
                    polygon,
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.12,
                    linewidth=0.9,
                    label=f"{side} sole polygon" if number == 0 else None,
                )
            )
            world.add_patch(
                Polygon(
                    safe,
                    closed=True,
                    fill=False,
                    edgecolor=color,
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.8,
                    label=f"{side} safe polygon" if number == 0 else None,
                )
            )
            center = np.asarray(diag["foot_safe_centroids"][frame, foot])
            world.scatter(
                center[0], center[1], marker="+", color=color, s=42, linewidths=1.1,
                label="Safe area centroids" if number == 0 and foot == 0 else None,
            )
            # Sole 原点与不对称足底的面积形心不同，短箭头同时标出原点和偏航。
            xy = feet[frame, foot, :2]
            yaw = float(quaternion_yaw(feet_q[frame, foot]))
            world.arrow(
                *xy, 0.025 * np.cos(yaw), 0.025 * np.sin(yaw), color=color,
                width=0.0005, head_width=0.004, length_includes_head=True, alpha=0.6,
            )
    world.plot(*nominal[:, :2].T, "--", color=nominal_color, lw=1.3, label="M2 nominal FK CoM")
    world.plot(*root[:, :2].T, color="#008066", lw=1.0, label="TCRS root XY")
    world.plot(*desired[:, :2].T, color=desired_color, lw=2.1, label="M3.1 desired CoM")
    initial = np.asarray(meta["initial_com"])
    world.scatter(*initial[:2], color="black", marker="*", s=100, zorder=6, label="Initial CoM")
    for index, transfer in enumerate(trajectory.transfers):
        target = np.asarray(transfer.requested_target)
        endpoint = np.asarray(transfer.planned_endpoint)
        world.scatter(
            *target[:2], marker="s", facecolors="none", edgecolors="#B34D00", s=55,
            zorder=5, label="Requested support target" if index == 0 else None,
        )
        world.scatter(
            *endpoint[:2], marker="x", color="#333333", s=24, zorder=6,
            label="Planned endpoint" if index == 0 else None,
        )
        world.annotate(str(index + 1), endpoint[:2], xytext=(4, 4), textcoords="offset points", fontsize=7)
    world.autoscale_view()
    world.margins(0.08)
    world.set_aspect("equal", adjustable="datalim")
    world.set(title="World XY: support geometry and desired path", xlabel="World X (m)", ylabel="World Y (m)")
    # 上方留出独立图例带，不让图例覆盖未来支撑脚及其面积形心。
    ymin, ymax = world.get_ylim()
    world.set_ylim(ymin, ymax + 0.055)
    world.legend(fontsize=6.1, ncol=3, loc="upper center", framealpha=0.9)

    xyz = axes[0, 1]
    for component, color in enumerate(axis_colors):
        name = "XYZ"[component]
        xyz.plot(time, desired[:, component], color=color, lw=1.6, label=f"Desired {name}")
        xyz.plot(time, nominal[:, component], color=color, lw=0.85, ls="--", alpha=0.7, label=f"M2 nominal {name}")
    xyz.plot(time, root[:, 2], color="#333333", lw=0.8, ls=":", label="TCRS root Z")
    xyz.set(title="CoM coordinates: desired vs original M2", ylabel="World position (m)")
    xyz.legend(fontsize=7, ncol=3, loc="best")

    velocity_axis, acceleration_axis = axes[1]
    velocity_axis.plot(time, speed, color=desired_color, lw=1.5, label="Desired |v|")
    velocity_axis.axhline(velocity_limit, color="#B22222", ls="--", lw=1.1, label="Configured limit")
    velocity_axis.set(title="Analytical CoM velocity norm", ylabel="Speed (m/s)")
    velocity_axis.legend(fontsize=8, loc="upper right")
    acceleration_axis.plot(time, acceleration, color=desired_color, lw=1.5, label="Desired |a|")
    acceleration_axis.axhline(acceleration_limit, color="#B22222", ls="--", lw=1.1, label="Configured limit")
    acceleration_axis.set(title="Analytical CoM acceleration norm", ylabel="Acceleration (m/s²)")
    acceleration_axis.legend(fontsize=8, loc="upper right")

    contact_axis, weight_axis = axes[2]
    for foot, color in enumerate((left_color, right_color)):
        side = ("Left", "Right")[foot]
        offset = 1.35 * (1 - foot)
        contact_axis.step(
            time, schedule.contacts[:, foot].astype(int) + offset,
            where="post", color=color, lw=1.4, label=side,
        )
        weight_axis.plot(
            time, getattr(schedule, side.lower() + "_support_weight"),
            color=color, lw=1.4, label=side,
        )
    contact_axis.set(
        title="Planned binary contacts (vertically offset)",
        ylabel="Contact", yticks=[0, 1, 1.35, 2.35],
        yticklabels=["R: swing", "R: stance", "L: swing", "L: stance"], ylim=(-0.1, 2.5),
    )
    contact_axis.legend(fontsize=8, loc="upper right")
    weight_axis.set(title="Planned support weights (geometric blend)", ylabel="Weight", ylim=(-0.05, 1.1))
    weight_axis.legend(fontsize=8, loc="upper right")

    margin_axis = axes[3, 0]
    margins = np.asarray(diag["safe_support_margin_m"])
    margin_axis.plot(time, margins * 1000, color=desired_color, lw=1.4)
    margin_axis.axhline(0, color="#333333", lw=0.9, ls="--")
    margin_axis.fill_between(time, margins * 1000, 0, where=margins < 0, color="#C0392B", alpha=0.25)
    margin_axis.set(
        title=f"Desired CoM XY margin to active safe region (erosion {safety_margin * 1000:g} mm)",
        ylabel="Signed geometric margin (mm)",
    )

    time_axes = [xyz, velocity_axis, acceleration_axis, contact_axis, weight_axis, margin_axis]
    for axis in time_axes:
        if prep:
            axis.axvspan(0, prep, color="#6C7A89", alpha=0.11, zorder=0)
            axis.axvline(prep, color="#333333", lw=0.9, alpha=0.7)
        for start, stop in failed_intervals:
            # 用相邻采样中点表示被标为不可行的帧，包含独立的单帧失败。
            a = time[start] if start == 0 else (time[start - 1] + time[start]) / 2
            b = time[-1] if stop == size else (time[stop - 1] + time[stop]) / 2
            axis.axvspan(a, b, color="#C0392B", alpha=0.12, zorder=0)
        for event in schedule.steps:
            color = left_color if event.foot_id == "left" else right_color
            axis.axvline(event.lift_off_time, color=color, ls="--", lw=0.7, alpha=0.5)
            axis.axvline(event.touchdown_time, color=color, ls=":", lw=0.8, alpha=0.5)
        axis.set(xlim=(time[0], time[-1]), xlabel="Extended reference time (s)")

    summary = axes[3, 1]
    summary.axis("off")
    transfers = trajectory.transfers
    rejected = sum(not transfer.feasible for transfer in transfers)
    endpoint_error = max(
        (np.linalg.norm(transfer.requested_target - transfer.planned_endpoint) for transfer in transfers),
        default=0.0,
    )
    summary.text(
        0, 1.02,
        f"Preparation: {prep:.3f} s | duration: {time[-1]:.3f} s | events: {2 * len(schedule.steps)}\n"
        f"Transfers: {len(transfers)} | infeasible: {rejected} | infeasible frames: {failed.sum()}/{size}\n"
        f"Sample peaks: |v|={np.max(speed):.4g} m/s, |a|={np.max(acceleration):.4g} m/s²\n"
        f"Max requested/planned endpoint error: {endpoint_error:.3g} m",
        transform=summary.transAxes, va="top", fontsize=8.5, linespacing=1.4,
    )
    if transfers:
        rows = []
        for index, transfer in enumerate(transfers[:7]):
            target, endpoint = transfer.requested_target, transfer.planned_endpoint
            rows.append([
                str(index + 1), f"{transfer.start_time:.2f}–{transfer.end_time:.2f}",
                f"{target[0]:+.3f}, {target[1]:+.3f}",
                f"{endpoint[0]:+.3f}, {endpoint[1]:+.3f}",
                "OK" if transfer.feasible else "INFEASIBLE",
            ])
        table = summary.table(
            cellText=rows, colLabels=["ID", "Interval (s)", "Target XY (m)", "Planned end XY", "Limits"],
            loc="center", cellLoc="center", colWidths=[0.06, 0.18, 0.27, 0.27, 0.22],
            bbox=[0, 0.02, 1, 0.60],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(6.6)
        for index, transfer in enumerate(transfers[:7]):
            if not transfer.feasible:
                for column in range(5):
                    table[index + 1, column].set_facecolor("#FADBD8")
        if len(transfers) > 7:
            summary.text(0, -0.08, "First 7 transfers shown; all transfers are retained in NPZ.", fontsize=7)
    else:
        summary.text(0.02, 0.35, "Standing: no artificial horizontal transfer.", fontsize=10)
    for axis in axes.flat:
        if axis is not summary:
            axis.grid(alpha=0.2, linewidth=0.6)
            axis.tick_params(labelsize=8)
            axis.title.set_fontsize(10)
    fig.legend(
        handles=[
            Patch(facecolor="#6C7A89", alpha=0.2, label="Additional pre-shift"),
            Line2D([0], [0], color="#333333", lw=0.9, label="Pre-shift end"),
            Line2D([0], [0], color=left_color, ls="--", lw=0.8, label="Lift-off (foot color)"),
            Line2D([0], [0], color=left_color, ls=":", lw=0.9, label="Touchdown (foot color)"),
            Patch(facecolor="#C0392B", alpha=0.2, label="Infeasible candidate interval"),
        ],
        loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.012),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=140, facecolor="white")
    finally:
        plt.close(fig)
    return output
