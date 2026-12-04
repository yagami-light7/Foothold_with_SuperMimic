"""用 CPU 软件渲染连续步态，并生成阶段、姿势和性能诊断图。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import uniform_filter1d

from .footstep import quaternion_yaw
from .reference import MotionReference, derivative


CASES = (
    ("E1", "e1_continuous_forward", "Continuous forward"),
    ("E2", "e2_variable_step_length", "Variable step length"),
    ("E3", "e3_variable_frequency", "Variable frequency"),
    ("E4", "e4_variable_turning", "Variable turning"),
    ("E5", "e5_forward_stop_backward", "Forward, stop, reverse"),
    ("E6", "e6_comprehensive", "Continuous demo"),
)
BASELINE_REFERENCE = Path("outputs/m3_7_1/forward/F2/reference.npz")
FPS = 25
WIDTH, HEIGHT = 800, 624
SCENE_WIDTH, SCENE_HEIGHT = 524, 450
GRID_WIDTH, GRID_HEIGHT = 1936, 1088
LEFT, RIGHT = "#147f7d", "#a26026"
ACTUAL, REQUEST, GUIDE = "#1d618e", "#a04d2b", "#62717c"
KEY_JOINTS = ("leg_l4_joint", "zarm_l2_joint")


def _contacts(ref):
    return np.column_stack((ref.left_contact, ref.right_contact)).astype(bool)


def _feet(ref):
    return np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)


def _events(ref):
    d = ref.diagnostics
    return d["step_lift_off_time"], d["step_touchdown_time"], d["step_foot_id"]


def _indices(time, timestamps):
    return np.searchsorted(time, np.asarray(timestamps)-1e-9).clip(0, len(time)-1)


def _command_changes(ref):
    request = ref.diagnostics["requested_command"]
    return ref.time[1:][np.any(np.diff(request, axis=0) != 0., axis=1)]


def _save_figure(plt, fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=138, facecolor="white")
    plt.close(fig)
    return path


def _figure(plt, rows, cols, size, title):
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained", squeeze=False)
    fig.suptitle(title, fontweight="bold", fontsize=17)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.17, lw=.65)
        ax.tick_params(labelsize=8)
    return fig, axes


def _format_time(ax, time, changes):
    ax.set_xlim(time[0], time[-1])
    for boundary in changes:
        ax.axvline(boundary, color="#b4bec6", lw=.7, ls=":", zorder=0)


def plot_commands(output, records):
    """逐场景对齐接触、双足相位和请求／生效指令。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = _figure(plt, len(records), 5, (18., 2.20*len(records)+.75),
                        "Roban M3.9 · Continuous gait phase and commands")
    for axis, title in zip(axes[0], ("Contact and wrapped phase", "Step length (m)",
                                    "Step frequency (Hz)", "Swing ratio", "Yaw rate (rad/s)"), strict=True):
        axis.set_title(title, fontsize=11, loc="left")
    for row, (key, _, ref) in enumerate(records):
        t, d, contacts = ref.time, ref.diagnostics, _contacts(ref)
        phase_ax, *commands = axes[row]
        for i, color in enumerate((LEFT, RIGHT)):
            phase_ax.fill_between(t, .07+i*1.1, .95+i*1.1, where=contacts[:, i],
                                  step="mid", color=color, alpha=.13, linewidth=0.)
            phase_ax.plot(t, d["phase"][:, i]*.83+.08+i*1.1, color=color, lw=.9)
        phase_ax.set(ylim=(0., 2.14), yticks=(.53, 1.63), yticklabels=("L", "R"))
        phase_ax.set_ylabel(key, weight="bold", fontsize=12)
        for i, axis in enumerate(commands):
            axis.step(t, d["requested_command"][:, i], where="post", color=REQUEST, ls="--", lw=1.2)
            axis.step(t, d["active_command"][:, i], where="post", color=ACTUAL, lw=1.1)
        if "effective_frequency_hz" in d:
            commands[1].step(t, d["effective_frequency_hz"], where="post", color=GUIDE, lw=.75, ls=":")
        if row == 0:
            phase_ax.legend(handles=[Line2D([], [], color=LEFT, label="Phase"),
                                    Line2D([], [], color=LEFT, alpha=.25, lw=7, label="Contact")],
                            ncols=2, fontsize=7, loc="upper right", framealpha=.94)
            commands[1].legend(handles=[Line2D([], [], color=REQUEST, ls="--", label="Request"),
                                         Line2D([], [], color=ACTUAL, label="Active"),
                                         Line2D([], [], color=GUIDE, ls=":", label="Grid timing")],
                               fontsize=7, loc="best", framealpha=.94)
        for axis in axes[row]:
            _format_time(axis, t, _command_changes(ref))
            if row == len(records)-1:
                axis.set_xlabel("Time (s)", fontsize=8)
    return _save_figure(plt, fig, output/"figures"/"gait_commands.png")


def plot_kinematics(output, records):
    """对照实际落脚、Root、足速、代表关节与 SQP 耗时和失败帧。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    titles = ("Touchdowns and Root XY", "Root Z / yaw", "Foot height",
              "Foot speed", "Knee / arm position", "Knee / arm speed", "SQP time and failures")
    fig, axes = _figure(plt, len(records), len(titles), (22.6, 2.21*len(records)+.8),
                        "Roban M3.9 · Independent kinematic playback and SQP")
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=10, loc="left")
    for row, (key, _, ref) in enumerate(records):
        t, d, feet = ref.time, ref.diagnostics, _feet(ref)
        ax_xy, ax_root, ax_height, ax_footv, ax_joint, ax_jointv, ax_sqp = axes[row]
        ax_xy.set_ylabel(f"{key}  ·  Y (m)", weight="bold", fontsize=9)
        root = ref.root_position
        root_guide = d["root_prior_position"]
        ax_xy.plot(*root_guide[:, :2].T, color=GUIDE, ls="--", lw=.8)
        ax_xy.plot(*root[:, :2].T, color=ACTUAL, lw=1.)
        _, touchdowns, sides = _events(ref)
        for i, color in enumerate((LEFT, RIGHT)):
            at = _indices(t, touchdowns[sides == ("left", "right")[i]])
            ax_xy.scatter(*feet[at, i, :2].T, color=color, s=6, zorder=3)
        ax_xy.scatter(*root[0, :2], color=ACTUAL, marker="x", s=19)
        ax_xy.set_aspect("equal", adjustable="datalim")
        ax_xy.set_xlabel("X (m)", fontsize=8)
        ax_root.plot(t, root[:, 2], color=ACTUAL, lw=.9)
        ax_root.plot(t, root_guide[:, 2], color=GUIDE, lw=.85, ls="--")
        yaw = quaternion_yaw(ref.root_quaternion)
        valid = np.isfinite(yaw)
        yaw[valid] = np.unwrap(yaw[valid])
        ax_yaw = ax_root.twinx()
        ax_yaw.spines["top"].set_visible(False)
        ax_yaw.tick_params(labelsize=7, colors=REQUEST)
        ax_yaw.plot(t, np.rad2deg(yaw), color=REQUEST, lw=.85, alpha=.83)
        ax_yaw.set_ylabel("deg", fontsize=7, color=REQUEST)
        ax_yaw.set_xlim(t[0], t[-1])
        for i, color in enumerate((LEFT, RIGHT)):
            ax_height.plot(t, 1000.*feet[:, i, 2], color=color, lw=.82)
            ax_footv.plot(t, np.linalg.norm(derivative(feet[:, i], t), axis=1), color=color, lw=.82)
        names = tuple(ref.metadata["joint_names"])
        for name, color in zip(KEY_JOINTS, (LEFT, RIGHT), strict=True):
            index = names.index(name)
            ax_joint.plot(t, ref.joint_position[:, index], color=color, lw=.82)
            ax_jointv.plot(t, ref.joint_velocity[:, index], color=color, lw=.82)
        cost_time = 1000.*d["sqp_frame_total_s"]
        ax_sqp.plot(t, cost_time, color=ACTUAL, lw=.66)
        finite = cost_time[np.isfinite(cost_time)]
        if len(finite):
            med, high = np.percentile(finite, (50, 95))
            ax_sqp.axhline(high, color=GUIDE, ls=":", lw=.8)
            ax_sqp.text(.98, .98, f"P50 {med:.1f}  /  P95 {high:.1f} ms", transform=ax_sqp.transAxes,
                        ha="right", va="top", fontsize=7, bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        failed = ~np.asarray(d["converged"], dtype=bool)
        if np.any(failed):
            ax_sqp.scatter(t[failed], cost_time[failed], color="#a34047", marker="x", s=14, label="SQP failure")
        for axis, units in zip(axes[row, 1:], ("m", "mm", "m/s", "rad", "rad/s", "ms"), strict=True):
            axis.set_ylabel(units, fontsize=8)
            _format_time(axis, t, _command_changes(ref))
            if row == len(records)-1:
                axis.set_xlabel("Time (s)", fontsize=8)
        if row == 0:
            ax_xy.legend(handles=[Line2D([], [], color=ACTUAL, label="Root"),
                                  Line2D([], [], color=GUIDE, ls="--", label="Guide"),
                                  Line2D([], [], color=LEFT, marker="o", ls="", label="L TD"),
                                  Line2D([], [], color=RIGHT, marker="o", ls="", label="R TD")],
                         ncols=2, fontsize=7, loc="best")
            ax_joint.legend(handles=[Line2D([], [], color=LEFT, label="Left knee"),
                                     Line2D([], [], color=RIGHT, label="Left arm")], fontsize=7, loc="best")
    return _save_figure(plt, fig, output/"figures"/"kinematic_diagnostics.png")


def plot_prior(output):
    """一张图保留源周期和处理后周期的幅度、端点以及髋根相对量。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.spatial.transform import Rotation

    with np.load(output/"periodic_prior"/"periodic_prior.npz", allow_pickle=False) as archive:
        prior = dict(archive.items())
    phase = prior["phase"]/(2*np.pi)
    events = prior["event_phase"]/(2*np.pi)
    fig, axes = _figure(plt, 2, 3, (13.2, 6.9),
                        f"Roban M3.9 · Periodic motion prior · {prior['source_clip'].item()}")
    raw, periodic = prior["raw_joint_position"], prior["joint_position"]
    names = list(prior["joint_names"])
    knee = names.index(KEY_JOINTS[0])
    arm = names.index(KEY_JOINTS[1])
    waist = names.index("waist_yaw_joint")
    for col, (index, name) in enumerate(((knee, "Left knee"), (arm, "Left arm"), (waist, "Waist yaw"))):
        ax = axes[0, col]
        ax.plot(phase, raw[:, index], color=GUIDE, ls="--", lw=1.15)
        ax.plot(phase, periodic[:, index], color=ACTUAL, lw=1.45)
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_ylabel("rad")
    ax = axes[0, 0]
    ax.legend(handles=[Line2D([], [], color=GUIDE, ls="--", label="Source cycle"),
                       Line2D([], [], color=ACTUAL, label="Periodic prior")], loc="best", fontsize=8)
    ax = axes[1, 0]
    ax.plot(phase, prior["raw_root_height"], color=GUIDE, ls="--", lw=1.15)
    ax.plot(phase, prior["root_height"], color=ACTUAL, lw=1.45)
    ax.set_title("Root height over support", fontsize=11, loc="left")
    ax.set_ylabel("m")
    ax = axes[1, 1]
    for key, alpha, ls in (("raw_root_local_quaternion", .7, "--"), ("root_local_quaternion", 1., "-")):
        euler = Rotation.from_quat(prior[key], scalar_first=True).as_euler("xyz", degrees=True)
        for i, color in enumerate((LEFT, REQUEST, ACTUAL)):
            ax.plot(phase, euler[:, i], color=color, lw=1.1, ls=ls, alpha=alpha)
    ax.legend(handles=[Line2D([], [], color=color, label=label)
                       for color, label in zip((LEFT, REQUEST, ACTUAL), ("Roll", "Pitch", "Yaw"), strict=True)],
              loc="best", fontsize=7, ncols=3)
    ax.set_title("Heading-relative Root angles", fontsize=11, loc="left")
    ax.set_ylabel("deg")
    ax = axes[1, 2]
    scale = np.maximum(np.ptp(raw, axis=0), .01)
    ax.plot(phase, np.linalg.norm((periodic-raw)/scale, axis=1), color=ACTUAL, lw=1.4)
    ax.set_title("Seam correction · normalized joint norm", fontsize=11, loc="left")
    ax.set_ylabel("dimensionless")
    for ax in axes.flat:
        ax.set_xlim(0., 1.)
        for event in events[1:-1]:
            ax.axvline(event, color="#9eabb5", lw=.8, ls=":", zorder=0)
    for ax in axes[-1]:
        ax.set_xlabel("Phase (cycles) · vertical lines mark source gait events")
    return _save_figure(plt, fig, output/"figures"/"periodic_prior.png")


def _software_backend():
    """先锁定无 GPU 的 Mesa 后端，再导入任何可能加载 MuJoCo 的模块。"""
    if "mujoco" in sys.modules and os.environ.get("MUJOCO_GL") != "osmesa":
        raise RuntimeError("请在独立进程使用 MUJOCO_GL=osmesa，已有 MuJoCo 上下文无法安全切换")
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ.setdefault("LP_NUM_THREADS", "2")


def _frame_indices(time):
    """使用真实时间采样并保留末节点，即使总时长与视频网格不整除。"""
    elapsed = np.minimum(np.arange(int(np.ceil((time[-1]-time[0])*FPS-1e-8))+1)/FPS, time[-1]-time[0])
    return np.rint(elapsed/(time[1]-time[0])).astype(int).clip(0, len(time)-1)


def _check_video(path, width, height, frames):
    from .m37_video import _check_video as probe
    probe(path, width, height, frames)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                    "-map", "0:v:0", "-f", "null", "-"], check=True)


def _track_camera(root):
    """平滑跟随世界位置并保持相机朝向固定，保留所有运动方向的视觉参照。"""
    rows = np.arange(len(root))
    valid = np.isfinite(root[:, :2]).all(axis=1)
    if not valid.any():
        return np.zeros((len(root), 2))
    xy = np.column_stack([np.interp(rows, rows[valid], data[valid]) for data in root[:, :2].T])
    return uniform_filter1d(xy, size=19, axis=0, mode="nearest")


def _baseline_record(path):
    """用原参考的固定指令补齐字幕数据，保留原轨迹和验证掩码。"""
    reference = MotionReference.load(path)
    meta = reference.metadata
    values = [meta[key] for key in ("step_length_m", "step_frequency_hz", "swing_ratio", "yaw_rate_rad_s")]
    time = reference.time
    fixed = np.broadcast_to(values, (len(time), 4))
    last_touch = reference.diagnostics["step_touchdown_time"][-1]
    states = np.where(time < meta["start_delay_s"], "PREPARE", np.where(time >= last_touch, "SETTLE", "WALKING"))
    return str(meta["case_id"]), "M3.7.1 original reference", replace(
        reference, diagnostics=reference.diagnostics | dict(requested_command=fixed, active_command=fixed, gait_state=states)
    )


def _render_case(output, record, robot, scene, *, destination=None, display_tag=None):
    from PIL import Image, ImageDraw, ImageFont
    from roban_newton_validation.media import VideoWriter
    from .m37_video import AMBER, BG, BOLD, FONT, MUTED, RED, TEAL, WHITE

    key, title, ref = record
    path = destination if destination is not None else output/next(
        directory for case, directory, _ in CASES if case == key)/"video.mp4"
    frames = _frame_indices(ref.time)
    if destination is None and path.exists() and path.stat().st_mtime_ns >= path.with_name("reference.npz").stat().st_mtime_ns:
        _check_video(path, WIDTH, HEIGHT, len(frames))
        return path
    d, root, feet, contacts = ref.diagnostics, ref.root_position, _feet(ref), _contacts(ref)
    q = ref.joint_position[:, [tuple(ref.metadata["joint_names"]).index(name) for name in robot.joint_names]]
    quat = ref.root_quaternion
    valid = np.isfinite(np.column_stack((root, q, quat))).all(axis=1)
    camera = _track_camera(root)
    _, touchdown_times, sides = _events(ref)
    touchdown_indices = _indices(ref.time, touchdown_times)
    all_xy = np.vstack((root[:, :2], feet[:, :, :2].reshape(-1, 2)))
    all_xy = all_xy[np.isfinite(all_xy).all(axis=1)]
    if len(all_xy):
        map_center = (all_xy.max(axis=0)+all_xy.min(axis=0))*.5
        map_scale = 188/max(1., np.ptp(all_xy, axis=0).max()*1.14)
    else:
        map_center, map_scale = np.zeros(2), 188.
    map_mid = np.array([661., 284.])
    yaw = quaternion_yaw(quat)
    tiny = ImageFont.truetype(FONT, 16)
    small = ImageFont.truetype(FONT, 19)
    main = ImageFont.truetype(BOLD, 34)
    status_font = ImageFont.truetype(BOLD, 18)
    colors = (TEAL, AMBER)
    layout = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(layout)
    tag = display_tag or ("ROBAN / ORIGINAL BASELINE" if destination is not None else "ROBAN / M3.9")
    draw.text((16, 9), tag, fill=TEAL, font=tiny)
    draw.text((16, 33), f"{key} / {title}", fill=WHITE, font=main)
    draw.rounded_rectangle((532, 82, 790, 526), radius=9, fill=(24, 37, 53))
    draw.text((548, 99), "World XY · footsteps", fill=WHITE, font=small)
    draw.text((548, 128), "+X →     +Y ↑", fill=MUTED, font=tiny)
    draw.rectangle((548, 172, 775, 396), outline=(60, 80, 100), width=1)
    draw.text((548, 411), "L", fill=TEAL, font=small)
    draw.text((570, 411), "R", fill=AMBER, font=small)
    draw.text((596, 413), "◆ touchdown", fill=MUTED, font=tiny)
    draw.text((548, 443), "→ Root heading", fill=MUTED, font=tiny)
    draw.text((548, 471), "Solid: actual Root path", fill=MUTED, font=tiny)
    patches = [
        (16, "KIN", d["kinematic_valid"] if "kinematic_valid" in d else d["full_validation_success"]),
        (138, "SQP", d["converged"]),
    ]
    if "dynamics_feasible" in d:
        patches.append((263, "FORCE", d["dynamics_feasible"]))

    def project(points):
        return map_mid + (points-map_center)*map_scale*np.array([1., -1.])

    xy_pixels = project(root[:, :2])
    touchdown_xy = project(feet[touchdown_indices, (sides == "right").astype(int), :2])

    def draw_frame(i):
        image = layout.copy()
        if valid[i]:
            scene.camera.lookat[:2] = camera[i]
            image.paste(scene.draw(root[i], quat[i], q[i]), (0, 78))
        pen = ImageDraw.Draw(image)
        if not valid[i]:
            pen.text((80, 258), "No finite pose at this sample", fill=RED, font=small)
        rows = np.arange(i+1)[valid[:i+1]]
        for segment in np.split(rows, np.flatnonzero(np.diff(rows) != 1)+1):
            if len(segment) > 1:
                if display_tag is not None and len(segment) > 200:
                    # 长时回放的缩略足迹按屏幕分辨率取样，避免重复绘制数千个像素段。
                    segment = np.r_[segment[::max(1, len(segment)//200)], segment[-1]]
                pen.line([tuple(point) for point in xy_pixels[segment]], fill=(127, 164, 199), width=2)
        for node, side, point in zip(touchdown_indices, sides, touchdown_xy, strict=True):
            if node > i:
                break
            if np.isfinite(point).all():
                x, y = point
                pen.polygon(((x-3, y), (x, y-4), (x+3, y), (x, y+4)),
                            fill=colors[int(side == "right")])
        live = project(feet[i, :, :2])
        for s, (x, y) in enumerate(live):
            if np.isfinite((x, y)).all():
                pen.ellipse((x-5, y-5, x+5, y+5), outline=colors[s], width=2,
                            fill=colors[s] if contacts[i, s] else None)
        if valid[i]:
            x, y = xy_pixels[i]
            dx, dy = np.cos(yaw[i])*17., -np.sin(yaw[i])*17.
            pen.line((x, y, x+dx, y+dy), fill=WHITE, width=2)
            pen.ellipse((x+dx-2., y+dy-2., x+dx+2., y+dy+2.), fill=WHITE)
        length, frequency, _, yaw_rate = d["active_command"][i]
        if np.any(d["active_command"][i] != d["requested_command"][i]):
            requested = d["requested_command"][i]
            pen.text((548, 497), f"Req {requested[0]:+.2f} m / {requested[1]:.2f} Hz / {requested[3]:+.2f}",
                     fill=AMBER, font=tiny)
        support = "+".join(side for side, on in zip("LR", contacts[i], strict=True) if on) or "None"
        airborne = "".join(side for side, on in zip("LR", contacts[i], strict=True) if not on) or "-"
        elapsed = ref.time[i]-ref.time[0]
        duration = ref.time[-1]-ref.time[0]
        pen.text((16, 538),
                 f"{elapsed:05.2f}/{duration:.2f}s · {d['gait_state'][i]} · "
                 f"{length:+.3f} m · {frequency:.2f} Hz · yaw {yaw_rate:+.2f} rad/s",
                 fill=WHITE, font=small)
        for x, name, mask in patches:
            pen.text((x, 574), f"{name} {'OK' if mask[i] else 'FAIL'}",
                     fill=TEAL if mask[i] else (AMBER if name == "FORCE" else RED), font=status_font)
        pen.text((455, 574), f"Support {support}  ·  Swing {airborne}", fill=MUTED, font=small)
        pen.line((16, 611, 784, 611), fill=(58, 74, 91), width=3)
        pen.line((16, 611, 16+768.*elapsed/duration, 611), fill=TEAL, width=3)
        return np.asarray(image)

    with TemporaryDirectory(prefix=".render_", dir=path.parent) as work:
        staged = Path(work)/path.name
        with VideoWriter(staged, WIDTH, HEIGHT, FPS) as writer:
            for index in frames:
                writer.write(draw_frame(index))
        _check_video(staged, WIDTH, HEIGHT, len(frames))
        staged.replace(path)
    return path


def _make_grid(output, videos, frame_counts, *, with_baseline=False):
    from .m37_video import BOLD, FONT

    folder = output/"grids"
    folder.mkdir(parents=True, exist_ok=True)
    filename = "m3_9_with_baseline_grid.mp4" if with_baseline else "m3_9_all_references_grid.mp4"
    path = folder/filename
    total = max(frame_counts)
    columns = 4 if with_baseline else 3
    grid_width = GRID_WIDTH+644 if with_baseline else GRID_WIDTH
    if path.is_file() and path.stat().st_mtime_ns >= max(video.stat().st_mtime_ns for video in videos):
        _check_video(path, grid_width, GRID_HEIGHT, total)
        return path
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-filter_complex_threads", "2"]
    width, height, stride_x, stride_y = 640, 500, 644, 504
    filters, positions = [], []
    for i, (video, count) in enumerate(zip(videos, frame_counts, strict=True)):
        command.extend(("-threads", "1", "-i", str(video)))
        track = f"[{i}:v]scale={width}:{height},setsar=1,tpad=stop_mode=clone:stop={total-count}"
        if count < total:
            track += (f",drawtext=fontfile={BOLD}:text=ENDED:x=w-tw-14:y=10:fontsize=18"
                      f":fontcolor=white:box=1:boxcolor=0x0f1722@0.9:boxborderw=5:enable='gte(n,{count})'")
        filters.append(f"{track}[v{i}]")
        # 七组的末行只有三个面板，整体居中，避免留下空的第八格。
        offset = stride_x//2 if with_baseline and i >= columns else 0
        positions.append(f"{i%columns*stride_x+offset}_{i//columns*stride_y}")
    panels = "".join(f"[v{i}]" for i in range(len(videos)))
    title = "ROBAN  /  M3.7.1 F2 baseline + six M3.9 references" if with_baseline else (
        "ROBAN M3.9   /   Continuous variable gait")
    filters.append(
        f"{panels}xstack=inputs={len(videos)}:layout={'|'.join(positions)}:fill=0x0f1722,"
        f"pad={grid_width}:{GRID_HEIGHT}:4:46:0x0f1722,"
        f"drawtext=fontfile={BOLD}:text='{title}':"
        "x=16:y=11:fontsize=25:fontcolor=0xf2f7fb,"
        f"drawtext=fontfile={FONT}:text='1x time  |  equal camera scale  |  short clips freeze after their final sample':"
        "x=16:y=1060:fontsize=17:fontcolor=0xafc2d3[out]"
    )
    with TemporaryDirectory(prefix=".render_", dir=folder) as work:
        staged = Path(work)/path.name
        subprocess.run(command+["-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-frames:v",
                                str(total), "-c:v", "libx264", "-threads", "3", "-preset", "fast",
                                "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged)],
                       check=True)
        _check_video(staged, grid_width, GRID_HEIGHT, total)
        staged.replace(path)
    return path


def render_results(output, records, *, baseline_reference=None):
    """按顺序复用一个 OSMesa 场景，以正常速度渲染完整各条轨迹。"""
    _software_backend()
    from OpenGL.GL import GL_RENDERER, glGetString
    from .m37_video import _Scene
    from .robot import RobanModel

    robot = RobanModel()
    initial = records[0][2].root_quaternion[0]
    azimuth = 132. + np.rad2deg(quaternion_yaw(initial)) if np.isfinite(initial).all() else 132.
    scene = _Scene(robot, azimuth, (0., 0.), size=(SCENE_WIDTH, SCENE_HEIGHT))
    display = glGetString(GL_RENDERER)
    if not display or not any(name in display.lower() for name in (b"llvmpipe", b"softpipe", b"software rasterizer")):
        scene.renderer.close()
        raise RuntimeError(f"M3.9 仅允许 CPU 软件渲染，当前为 {display}")
    print(f"CPU renderer: {display.decode()}", flush=True)
    paths = []
    try:
        for record in records:
            path = _render_case(output, record, robot, scene)
            paths.append(path)
            print(f"视频完整解码通过 {path}", flush=True)
        if len(records) == len(CASES):
            counts = [len(_frame_indices(ref.time)) for _, _, ref in records]
            if baseline_reference is None:
                print(_make_grid(output, paths, counts), flush=True)
            else:
                baseline = _baseline_record(baseline_reference)
                # 基线单独渲染到临时目录，正式目录只新增七组对照视频。
                with TemporaryDirectory(prefix="m39_baseline_") as work:
                    path = _render_case(output, baseline, robot, scene, destination=Path(work)/"baseline.mp4")
                    print(_make_grid(output, [path, *paths], [len(_frame_indices(baseline[2].time)), *counts],
                                     with_baseline=True), flush=True)
    finally:
        scene.renderer.close()
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_9"))
    parser.add_argument("--stage", choices=("all", "figures", "videos", "prior"), default="all")
    parser.add_argument("--case", choices=tuple(key for key, _, _ in CASES), action="append")
    parser.add_argument("--with-baseline", action="store_true", help="加入原 M3.7.1 F2，输出七组对照")
    args = parser.parse_args()
    if args.case and args.stage != "videos":
        parser.error("--case 只用于部分视频续跑，请配合 --stage videos")
    if args.with_baseline and (args.case or args.stage != "videos"):
        parser.error("七组对照请使用 --stage videos --with-baseline")
    output = args.output
    if args.stage in ("all", "figures", "prior") and args.case is None:
        print(plot_prior(output), flush=True)
    if args.stage == "prior":
        return
    records = [(key, title, MotionReference.load(output/directory/"reference.npz", allow_failures=True))
               for key, directory, title in CASES if args.case is None or key in args.case]
    if args.stage in ("all", "figures"):
        print(plot_commands(output, records), flush=True)
        print(plot_kinematics(output, records), flush=True)
    if args.stage in ("all", "videos"):
        render_results(output, records, baseline_reference=BASELINE_REFERENCE if args.with_baseline else None)


if __name__ == "__main__":
    main()
