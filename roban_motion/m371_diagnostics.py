"""对比 M3.7 基线和 M3.7.1 的逐步足部几何与独立 FK 跟踪。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .footstep import quaternion_yaw


_FAMILIES = {"forward": "F", "turning": "T", "spin": "S"}


def _forward(yaw):
    return np.array((np.cos(yaw), np.sin(yaw)))


def _left(yaw):
    return np.array((-np.sin(yaw), np.cos(yaw)))


def _midpoint(a, b):
    return a + 0.5 * (b - a)


def _xyz(point):
    return " ".join(f"{component:.6f}" for component in point)


def _signed_radius(point, center, yaw):
    relative = point[:2] - center
    return float(np.copysign(np.linalg.norm(relative), -relative @ _left(yaw)))


def _measure(directory, version):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    steps = json.loads((directory / "footsteps.json").read_text(encoding="utf-8"))
    with np.load(directory / "foot_trajectory.npz", allow_pickle=False) as foot:
        time, plan, heading = foot["time"], foot["position"], foot["heading_yaw_rad"]
        lift, touchdown = foot["lift_frame"], foot["touchdown_frame"]
        contacts, sides = foot["contacts"], foot["swing_foot"]
    with np.load(directory / "reference.npz", allow_pickle=False) as ref:
        fk = ref["diag__independent_foot_position"]
        fk_q = ref["diag__independent_foot_quaternion"]
        root_xy = ref["root_position"][0, :2]
        ref_time = ref["time"]
        ref_contacts = np.column_stack((ref["left_contact"], ref["right_contact"]))
    with np.load(directory / "root_guide.npz", allow_pickle=False) as guide:
        anchor_poses = guide["target_anchor_pose"]
        anchor_time, anchor_foot = guide["anchor_time"][1:], guide["anchor_foot"][1:]

    if not np.array_equal(time, ref_time) or not np.array_equal(contacts, ref_contacts):
        raise ValueError(f"{directory} 足计划和最终参考的时间或接触标签不一致")
    if not (len(steps) == len(lift) == len(touchdown) == len(anchor_poses) == len(sides)):
        raise ValueError(f"{directory} 足步、轨迹和 Root 导向的事件数量不一致")

    # 原足步的旋转中心以首帧 Root 为锚，新足步以首帧两足中点为锚。
    yaw0 = heading[0]
    initial_xy = plan[0, :, :2]
    origin = root_xy if version == "baseline" else initial_xy.mean(axis=0)
    omega = config["yaw_rate_rad_s"]
    body_radius = config["step_length_m"] * config["step_frequency_hz"] / omega if omega else None
    center = origin + body_radius * _left(yaw0) if body_radius is not None else None
    lateral_mid = (initial_xy.mean(axis=0) - origin) @ _left(yaw0)
    last_touchdown = np.zeros(2, dtype=int)
    initial_stagger = (plan[0, 1, :2] - plan[0, 0, :2]) @ _forward(yaw0)
    rows = []
    for index, (step, lo, td) in enumerate(zip(steps, lift, touchdown, strict=True)):
        side = int(step["foot"] == "right")
        other = 1 - side
        if (step["foot"] != sides[index] or (index and step["foot"] == steps[index-1]["foot"])
                or not np.allclose((time[lo], time[td], time[td]),
                                   (step["lift_off_time_s"], step["touchdown_time_s"], anchor_time[index]), atol=1e-10, rtol=0)
                or anchor_foot[index] != side
                or not (contacts[lo, side] and contacts[td, side] and contacts[lo:td+1, other].all())
                or contacts[lo+1:td, side].any()):
            raise ValueError(f"{directory} 第 {index+1} 步的交替脚、采样节点或接触窗口不一致")
        target = np.asarray(step["position_m"])
        old_other_td, old_same_td = last_touchdown[other], last_touchdown[side]
        step_axis = _forward(_midpoint(heading[old_other_td], heading[td]))
        swing_axis = _forward(_midpoint(heading[old_same_td], heading[td]))
        swing = plan[td, side] - plan[lo, side]
        fk_swing = fk[td, side] - fk[lo, side]
        target_heading = float(step["yaw_rad"])
        guide_yaw_error = anchor_poses[index, 2] - target_heading
        fk_yaw = float(quaternion_yaw(fk_q[td, side]))
        fk_heading_error = fk_yaw - target_heading
        row = dict(
            case_id=config["case_id"], version=version, step_index=index+1,
            foot=step["foot"], step_phase="startup" if index == 0 else "successive",
            swing_phase="first_for_foot" if old_same_td == 0 else "successive_for_foot",
            command_step_m=config["step_length_m"], command_frequency_hz=config["step_frequency_hz"],
            command_yaw_rate_rad_s=omega, initial_right_ahead_of_left_mm=1e3*initial_stagger,
            lift_off_s=float(time[lo]), touchdown_s=float(time[td]),
            planned_lift_xyz_m=_xyz(plan[lo, side]), planned_touchdown_xyz_m=_xyz(target),
            fk_lift_xyz_m=_xyz(fk[lo, side]), fk_touchdown_xyz_m=_xyz(fk[td, side]),
            step_forward_mm=1e3*((plan[td, side, :2]-plan[td, other, :2]) @ step_axis),
            fk_step_forward_mm=1e3*((fk[td, side, :2]-fk[td, other, :2]) @ step_axis),
            swing_forward_mm=1e3*(swing[:2] @ swing_axis),
            swing_xy_norm_mm=1e3*np.linalg.norm(swing[:2]), swing_xyz_norm_mm=1e3*np.linalg.norm(swing),
            fk_swing_xy_norm_mm=1e3*np.linalg.norm(fk_swing[:2]), fk_swing_xyz_norm_mm=1e3*np.linalg.norm(fk_swing),
            step_heading_delta_rad=float(heading[td]-heading[old_other_td]),
            touchdown_heading_rad=float(heading[td]-yaw0),
            target_foot_yaw_rad=target_heading, fk_foot_yaw_rad=fk_yaw,
            planner_touchdown_error_mm=1e3*np.linalg.norm(plan[td, side]-target),
            guide_anchor_xy_error_mm=1e3*np.linalg.norm(anchor_poses[index, :2]-target[:2]),
            guide_anchor_yaw_error_rad=float(abs(np.arctan2(np.sin(guide_yaw_error), np.cos(guide_yaw_error)))),
            fk_touchdown_error_mm=1e3*np.linalg.norm(fk[td, side]-target),
            fk_yaw_error_rad=float(abs(np.arctan2(np.sin(fk_heading_error), np.cos(fk_heading_error)))),
            body_signed_radius_mm=None, expected_foot_signed_radius_mm=None,
            lift_signed_radius_mm=None, touchdown_signed_radius_mm=None,
            fk_touchdown_signed_radius_mm=None, projected_steady_step_geometry_mm=None,
        )
        if center is not None:
            # 有符号半径标示足轨位于 ICC 哪一侧。S 组内足越过 ICC 时为负。
            lane_y = lateral_mid + (0.5-side)*config["step_width_m"]
            offset_x = (initial_xy[side]-origin) @ _forward(yaw0) if version == "baseline" else 0.
            expected = np.copysign(np.hypot(body_radius-lane_y, offset_x), body_radius-lane_y)
            row.update(body_signed_radius_mm=1e3*body_radius, expected_foot_signed_radius_mm=1e3*expected,
                       lift_signed_radius_mm=1e3*_signed_radius(plan[lo, side], center, heading[old_same_td]),
                       touchdown_signed_radius_mm=1e3*_signed_radius(target, center, heading[td]),
                       fk_touchdown_signed_radius_mm=1e3*_signed_radius(fk[td, side], center, heading[td]))
            if index and version == "new":
                # 新轨道相邻目标的横向半宽一正一负，切向投影为中心弧对应的弦长。
                row["projected_steady_step_geometry_mm"] = 2e3*body_radius*np.sin(0.5*row["step_heading_delta_rad"])
        rows.append(row)
        last_touchdown[side] = td
    return rows


def _plot(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    base = "#64748b"
    new = "#0f766e"
    colors = {"left": "#1d4ed8", "right": "#b45309"}
    fig = plt.figure(figsize=(13.5, 9.4), layout="constrained")
    grid = fig.add_gridspec(4, 3, height_ratios=(.12, 1, 1, 1.3))
    legend_ax = fig.add_subplot(grid[0, :])
    legend_ax.set_axis_off()
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in (1, 2)])
    # 前两排共享阶段含义，底排用同一坐标轴跨越六条转向轨道。
    turn_ax = fig.add_subplot(grid[3, :])
    fig.suptitle("Roban M3.7.1 | Footstep geometry audit", fontsize=19, fontweight="bold")
    for col, case in enumerate(("F1", "F2", "F3")):
        groups = [[r for r in rows if r["case_id"] == case and r["version"] == version]
                  for version in ("baseline", "new")]
        command = groups[1][0]["command_step_m"]*1000
        x = [r["step_index"] for r in groups[1]]
        labels = [f"{r['step_index']} {r['foot'][0].upper()}" for r in groups[1]]
        for row_idx, field in enumerate(("step_forward_mm", "swing_xy_norm_mm")):
            ax = axes[row_idx, col]
            ax.axvspan(0.65, 1.35 if row_idx == 0 else 2.35, color="#fef3c7", alpha=.65, zorder=0)
            target = (1+row_idx)*command
            ax.axhline(target, color="#475569", lw=1, linestyle=":", zorder=1)
            if row_idx == 0:
                ax.axhline(0, color="#cbd5e1", lw=.8)
                ax.set_title(f"{case}  |  {command:.0f} mm command", fontweight="bold")
            for group, color, line, mark in zip(groups, (base, new), ("--", "-"), ("o", "D"), strict=True):
                ax.plot(x, [r[field] for r in group], line, marker=mark, color=color, lw=1.8, ms=5)
            ax.set_xlim(.6, 4.4)
            ax.set_xticks(x, labels)
            ax.grid(axis="y", color="#e2e8f0", lw=.7)
    for row_idx in (0, 1):
        low = min(ax.get_ylim()[0] for ax in axes[row_idx])
        high = max(ax.get_ylim()[1] for ax in axes[row_idx])
        for ax in axes[row_idx]:
            ax.set_ylim(low, high)
    axes[0, 0].set_ylabel("Adjacent forward step (mm)")
    axes[1, 0].set_ylabel("Same-foot swing, XY norm (mm)")
    legend_ax.legend(handles=[Line2D([], [], color=base, linestyle="--", marker="o", label="M3.7 baseline"),
                              Line2D([], [], color=new, marker="D", label="M3.7.1"),
                              Line2D([], [], color="#475569", ls=":", label="Steady target")],
                     loc="center", ncols=3, frameon=False)
    axes[1, 2].text(.98, .06, "Shaded: first swing of each foot", transform=axes[1, 2].transAxes,
                    ha="right", color="#92400e", fontsize=9)
    axes[0, 0].text(.04, .9, "Shaded: startup step", transform=axes[0, 0].transAxes,
                    color="#92400e", fontsize=9)

    for i, case in enumerate(("T1", "T2", "T3", "S1", "S2", "S3")):
        group = [r for r in rows if r["case_id"] == case and r["version"] == "new"]
        center = group[0]["body_signed_radius_mm"]
        turn_ax.scatter(i, center, marker="_", s=260, color="#475569", linewidth=2, zorder=3)
        for side, dx in (("left", -.18), ("right", .18)):
            row = next(r for r in group if r["foot"] == side)
            turn_ax.scatter(i+dx, row["touchdown_signed_radius_mm"], color=colors[side], s=50, zorder=3)
    turn_ax.axhline(0, color="#64748b", lw=1)
    turn_ax.set_xticks(range(6), ("T1", "T2", "T3", "S1", "S2", "S3"))
    turn_ax.set_ylabel("Signed radius (mm)")
    turn_ax.set_title("M3.7.1 touchdown lanes relative to the instantaneous center of rotation", fontweight="bold")
    turn_ax.grid(axis="y", color="#e2e8f0", lw=.7)
    turn_ax.legend(handles=[Line2D([], [], color=colors["left"], marker="o", ls="", label="Left touchdown"),
                            Line2D([], [], color=colors["right"], marker="o", ls="", label="Right touchdown"),
                            Line2D([], [], color="#475569", marker="_", ls="", label="Commanded body path")], loc="upper right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def diagnose(baseline: Path, candidate: Path):
    """写出全部逐步事件（世界坐标、两种距离、局部转向及跟踪误差）和一张诊断图。"""
    baseline, candidate = Path(baseline), Path(candidate)
    if baseline.resolve() == candidate.resolve():
        raise ValueError("诊断输出路径须与基线分离")
    rows = []
    for kind, prefix in _FAMILIES.items():
        for number in range(1, 4):
            case = f"{prefix}{number}"
            early = _measure(baseline / kind / case, "baseline")
            late = _measure(candidate / kind / case, "new")
            for old, new in zip(early, late, strict=True):
                rows.extend((old, new))
    table = candidate / "tables" / "footstep_comparison.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: f"{value:.10g}" if isinstance(value, float) else value for key, value in row.items()}
                         for row in rows)
    _plot(candidate / "figures" / "footstep_symmetry.png", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/m3_7"))
    parser.add_argument("--candidate", type=Path, default=Path("outputs/m3_7_1"))
    args = parser.parse_args()
    rows = diagnose(args.baseline, args.candidate)
    print(f"已生成 {len(rows)} 条基线与新轨迹事件对照和足步对称性诊断图")


if __name__ == "__main__":
    main()
