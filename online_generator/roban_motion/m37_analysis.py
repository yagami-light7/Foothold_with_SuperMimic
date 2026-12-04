"""汇总 M3.7 独立足部计划与生成参考的诊断图。"""

from pathlib import Path

import numpy as np

from .footstep import quaternion_yaw
from .reference import MotionReference


SIDES = ("Left", "Right")
FOOT_COLORS = ("#167d92", "#cf783b")
SOURCE, GUIDE, ACTUAL = "#708198", "#d27b35", "#217b92"


def _files(output, cases, filename):
    return [(case["case_id"], output/case["motion_type"]/case["case_id"]/filename) for case in cases]


def _style(ax):
    ax.grid(alpha=.17, zorder=0)
    ax.tick_params(labelsize=7, pad=2)
    ax.spines[["top", "right"]].set_visible(False)


def _timeline(ax, time, row, last, lift=(), touch=()):
    """统一同一行的播放时间，并区分离地和接触边界。"""
    ax.set_xlim(time[0], time[-1])
    if row == last:
        ax.set_xlabel("Time (s)", fontsize=8)
    else:
        ax.tick_params(labelbottom=False)
    for event in lift:
        ax.axvline(event, lw=.65, color="#7890a1", ls=":", alpha=.6, zorder=1)
    for event in touch:
        ax.axvline(event, lw=.65, color="#617387", alpha=.5, zorder=1)


def _canvas(count, columns):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(count, columns, figsize=(3.2*columns, max(4.6, 1.55*count+1.9)),
                             squeeze=False, layout="constrained")
    for row in axes:
        for axis in row:
            _style(axis)
    return plt, fig, axes


def _headings(axes, titles):
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, loc="left", fontsize=10, fontweight="medium", pad=9)


def _save(plt, figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=145, facecolor="white")
    plt.close(figure)
    return path


def plot_feet(output, cases):
    """仅从独立足部档案绘制目标，求解之前即可复核落脚与抬脚。"""
    from matplotlib.lines import Line2D

    output = Path(output)
    files = _files(output, cases, "foot_trajectory.npz")
    if not files:
        raise ValueError("缺少待绘制的 M3.7 足部计划")
    plt, fig, axes = _canvas(len(files), 5)
    fig.suptitle("M3.7  /  Independent foot plans", ha="left", x=.01, fontsize=18)
    _headings(axes, ("Touchdown geometry (m)", "Sole clearance (mm)", "Linear speed (m/s)",
                     "Linear acceleration (m/s²)", "Foot yaw change (rad)"))
    yaw_min = yaw_max = 0.
    for row, (name, file) in enumerate(files):
        with np.load(file, allow_pickle=False) as foot:
            time, position, contact = (foot[key] for key in ("time", "position", "contacts"))
            lift, touch = foot["lift_off_time"], foot["touchdown_time"]
            touchdown = np.searchsorted(time, touch-1e-9)
            yaw = np.unwrap(quaternion_yaw(foot["quaternion"]), axis=0)
            metrics = (foot["sole_clearance_m"]*1e3, np.linalg.norm(foot["velocity"], axis=-1),
                       np.linalg.norm(foot["acceleration"], axis=-1), yaw-yaw[0])
            yaw_min = min(yaw_min, float(metrics[-1].min()))
            yaw_max = max(yaw_max, float(metrics[-1].max()))
            spatial = position[..., :2]-position[0, :, :2].mean(axis=0)
            spatial_axis, *timelines = axes[row]
            for i, (side, color) in enumerate(zip(SIDES, FOOT_COLORS)):
                spatial_axis.plot(*spatial[:, i].T, color=color, lw=1.2, label=side)
                spatial_axis.scatter(*spatial[0, i], s=16, color=color, marker="s", zorder=4)
                if len(touchdown):
                    landed = touchdown[~contact[touchdown-1, i]]
                    spatial_axis.scatter(*spatial[landed, i].T, s=16, color=color, zorder=4)
                for ax, values in zip(timelines, metrics):
                    ax.plot(time, values[:, i], color=color, lw=1.2, label=side)
            spatial_axis.set_ylabel(name, fontsize=10, fontweight="bold")
            spatial_axis.set_aspect("equal", adjustable="datalim")
            if row == len(files)-1:
                spatial_axis.set_xlabel("X (m)", fontsize=8)
            for ax in timelines:
                _timeline(ax, time, row, len(files)-1, lift, touch)
            timelines[0].axhline(0, lw=.7, ls="--", color="#ad4949")
            failed = ~np.asarray(foot.get("valid_frames", np.ones(len(time), dtype=bool)), dtype=bool)
            if failed.any():
                timelines[0].scatter(time[failed], np.zeros(failed.sum()), color="#ad4949", s=10,
                                     marker="x", label="Planner failure", zorder=5)
    # 各例使用同一偏航刻度，避免把直行中浮点量级的航向变化放大。
    padding = max(.02, .055*(yaw_max-yaw_min))
    for axis in axes[:, -1]:
        axis.set_ylim(yaw_min-padding, yaw_max+padding)
    axes[0, 0].legend(loc="best", fontsize=7, ncol=2, frameon=False)
    boundaries = [Line2D([], [], color="#7890a1", ls=":", lw=1, label="Lift-off"),
                  Line2D([], [], color="#617387", lw=1, label="Touchdown")]
    axes[0, 1].legend(handles=boundaries, loc="upper right", fontsize=6.2, frameon=False)
    return _save(plt, fig, output/"figures"/"foot_trajectory.png")


def _root_traces(reference, axes):
    d, time = reference.diagnostics, reference.time
    spatial, height, speed, yaw = axes
    for label, points, quat, color, style in (
        ("Aligned source", d["source_root_position"], d["source_root_quaternion"], SOURCE, ":"),
        ("Root guide", d["root_prior_position"], d["root_prior_quaternion"], GUIDE, "--"),
        ("Optimized", reference.root_position, reference.root_quaternion, ACTUAL, "-"),
    ):
        kw = dict(label=label, color=color, ls=style, lw=1.3)
        spatial.plot(*(points[:, :2]-points[0, :2]).T, **kw)
        height.plot(time, points[:, 2]*1e3, **kw)
        speed.plot(time, np.linalg.norm(np.gradient(points, time, axis=0, edge_order=2), axis=1), **kw)
        heading = np.unwrap(quaternion_yaw(quat))
        yaw.plot(time, heading-heading[0], **kw)
    spatial.set_aspect("equal", adjustable="datalim")


def _foot_difference(reference, foot, ax):
    """比较相同采样时刻的源与新脚速，衰减曲线显示源足。"""
    time = reference.time
    source = reference.diagnostics["source_foot_position"]
    source_speed = np.linalg.norm(np.gradient(source, time, axis=0, edge_order=2), axis=-1)
    target_speed = np.linalg.norm(foot["velocity"], axis=-1)
    for i, color in enumerate(FOOT_COLORS):
        ax.plot(time, source_speed[:, i], color=color, ls=":", lw=1.)
        ax.plot(time, target_speed[:, i], color=color, lw=1.2)


def _quality(reference, ax):
    """展示可读取参考、力平衡与完整接触的区别，CoP 只画已求得的值。"""
    time, d = reference.time, reference.diagnostics
    margin = np.ma.masked_invalid(d["dy_cop_margin_m"])
    if margin.ndim == 2:
        margin = margin.min(axis=1)
    ax.plot(time, margin.filled(np.nan)*1e3, color=ACTUAL, lw=1.1, label="CoP margin")
    ax.axhline(0., lw=.65, color="#82909b")
    flags = ((~d["reference_success"], "#872a45", "Reference rejected", "x", -3.5),
             (~d["dy_qp_feasible"], "#ad4949", "Force QP failed", "|", -2.),
             (d["dy_qp_feasible"] & ~d["dy_contact_and_dynamics_valid"], "#d78336", "Contact check failed", "|", -2.))
    for failed, color, label, marker, level in flags:
        if np.any(failed):
            ax.scatter(time[failed], np.full(np.count_nonzero(failed), level), s=10,
                       color=color, label=label, marker=marker, zorder=5)


def plot_results(output, cases):
    """比较对齐源与新参考，保留求解失败和接触力学失败各自标记。"""
    output = Path(output)
    refs = _files(output, cases, "reference.npz")
    feet = _files(output, cases, "foot_trajectory.npz")
    if not refs:
        raise ValueError("缺少待绘制的 M3.7 参考")
    plt, fig, axes = _canvas(len(refs), 7)
    fig.suptitle("M3.7  /  Source, Root guide and whole-body reference", ha="left", x=.01, fontsize=18)
    _headings(axes, ("Root XY from start (m)", "Root height (mm)", "Root linear speed (m/s)",
                     "Root yaw from start (rad)", "Foot speed (m/s)\nDotted: aligned source",
                     "Upper prior error (mrad)", "Foot CoP margin (mm)\nTicks: force/contact failures"))
    for row, ((name, path), (_, foot_path)) in enumerate(zip(refs, feet)):
        ref = MotionReference.load(path, allow_failures=True)
        d, time = ref.diagnostics, ref.time
        coords, height, speed, yaw, foot_speed, upper_error, quality = axes[row]
        _root_traces(ref, (coords, height, speed, yaw))
        with np.load(foot_path, allow_pickle=False) as foot:
            _foot_difference(ref, foot, foot_speed)
        upper = np.isin(ref.metadata["joint_names"], ref.metadata["upper_joint_names"])
        error = np.max(np.abs(d["posture_prior"][:, upper]-ref.joint_position[:, upper]), axis=1)
        upper_error.plot(time, error*1e3, color="#447564", lw=1.2)
        upper_error.set_ylim(-.06*max(1., error.max()*1e3), max(1., error.max()*1.05e3))
        _quality(ref, quality)
        coords.set_ylabel(name, fontsize=10, fontweight="bold")
        if row == len(refs)-1:
            coords.set_xlabel("X (m)", fontsize=8)
        for ax in axes[row, 1:]:
            _timeline(ax, time, row, len(refs)-1, d["step_lift_off_time"], d["step_touchdown_time"])
    axes[0, 1].legend(loc="best", fontsize=6.5, frameon=False)
    axes[0, -1].legend(loc="best", fontsize=6.5, frameon=False)
    return _save(plt, fig, output/"figures"/"reference_diagnostics.png")
