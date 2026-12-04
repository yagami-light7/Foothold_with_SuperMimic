"""用相同时间轴绘制 F2 诊断图，渲染 A/B/C 的实际参考姿态。"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .reference import MotionReference


VARIANTS = ("A", "B", "C")
TITLES = ("Baseline", "Weak CoM cost", "Moderate CoM cost")
COLORS = ("#235d92", "#0b856e", "#b45a30")
LINES = ("-", "--", "-.")
WIDTH, HEIGHT = (800, 780)
FPS = 25


def _load(output):
    refs = [MotionReference.load(output/key/"reference.npz", allow_failures=True)
            for key in VARIANTS]
    with np.load(output/"com_guide.npz", allow_pickle=False) as archive:
        guide = dict(archive.items())
    for ref in refs:
        if (not np.array_equal(ref.time, guide["time"])
                or not np.array_equal(np.column_stack((ref.left_contact, ref.right_contact)), guide["contacts"])):
            raise ValueError("A/B/C 共用的接触时序或时间网格不一致")
    return refs, guide


def _polygon(guide, index):
    count = int(guide["support_polygon_vertex_count"][index])
    points = guide["support_polygon_xy"][index, :count]
    return np.vstack((points, points[0])) if count else points


def plot_results(output, refs, guide):
    """合成一张图，以同一时间网格对照全时域各项物理量。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    time = guide["time"]
    contacts = guide["contacts"]
    fig, axes = plt.subplots(5, 3, figsize=(15.1, 12.6), layout="constrained")
    fig.suptitle(
        "Roban F2 · CoM-guided dynamics refinement\n"
        "A/B/C share the same 50 Hz foot trajectory and contact schedule",
        fontsize=16, fontweight="bold",
    )
    ax_contact, ax_feas, ax_margin = axes[0]
    ax_com_x, ax_com_y, ax_polygon = axes[1]
    ax_cop_x, ax_cop_y, ax_h = axes[2]
    ax_root_x, ax_root_y, ax_root_z = axes[3]
    ax_vel, ax_acc, ax_joint = axes[4]

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.tick_params(labelsize=8)
        if ax is ax_polygon:
            continue
        for event in guide["lift_off_time"]:
            ax.axvline(event, c="#a5b2bd", lw=.8, ls=":", zorder=0)
        for event in guide["touchdown_time"]:
            ax.axvline(event, c="#a5b2bd", lw=.75, ls="--", zorder=0)
        ax.set_xlim(time[0], time[-1])
        ax.set_xticks(np.arange(np.ceil(time[0]), time[-1]+.1, 1))
        ax.tick_params(labelbottom=ax in axes[-1])

    for foot, color in enumerate((COLORS[1], COLORS[2])):
        ax_contact.fill_between(time, foot+.13, foot+.81, where=contacts[:, foot], step="mid",
                                color=color, linewidth=0)
    ax_contact.set(ylim=(0, 2), yticks=(.47, 1.47), yticklabels=("Left", "Right"))
    ax_contact.set_title("Planned contact schedule", loc="left")
    ax_contact.legend(handles=[Line2D([], [], color="#768694", ls=":", label="Lift-off"),
                               Line2D([], [], color="#768694", ls="--", label="Touchdown")],
                      loc="upper right", ncols=2, fontsize=7, framealpha=.92)

    for i, (ref, color, line) in enumerate(zip(refs, COLORS, LINES, strict=True)):
        diag = ref.diagnostics
        kw = dict(color=color, ls=line, lw=1.25)
        for ax, values in (
            (ax_com_x, ref.com_position[:, 0]), (ax_com_y, ref.com_position[:, 1]),
            (ax_cop_x, diag["required_cop_xy_m"][:, 0]), (ax_cop_y, diag["required_cop_xy_m"][:, 1]),
            (ax_margin, 1000.*diag["required_cop_margin_m"]),
            (ax_root_x, ref.root_position[:, 0]), (ax_root_y, ref.root_position[:, 1]),
            (ax_root_z, ref.root_position[:, 2]),
            (ax_vel, np.linalg.norm(diag["dynamics_com_velocity"][:, :2], axis=1)),
            (ax_acc, np.linalg.norm(diag["dynamics_com_acceleration"][:, :2], axis=1)),
            (ax_h, np.linalg.norm(diag["centroidal_angular_momentum"], axis=1)),
        ):
            ax.plot(time, values, **kw)
        upper = np.isin(ref.metadata["joint_names"], ref.metadata["upper_joint_names"])
        change = abs(ref.joint_position - refs[0].joint_position)
        ax_joint.plot(time, np.rad2deg(np.max(change[:, ~upper], axis=1)), **kw)
        ax_joint.plot(time, np.rad2deg(np.max(change[:, upper], axis=1)), color=color, ls=":", lw=1.)
        # 浅色为失败区间，实色为 QP 与接触均通过，三角标记首次联合失败。
        passed = diag["dy_contact_and_dynamics_valid"]
        ax_feas.fill_between(time, i+.11, i+.73, color="#e7edf2", linewidth=0)
        ax_feas.fill_between(time, i+.11, i+.73, where=passed, step="mid", color=color, linewidth=0)
        failed = np.flatnonzero(~passed)
        if failed.size:
            ax_feas.scatter(time[failed[0]], i+.80, marker="v", s=27, color="#9c3443", zorder=5)

    ax_feas.set(ylim=(0, 3), yticks=(.42, 1.42, 2.42), yticklabels=VARIANTS)
    ax_feas.set_title("Joint feasibility · ▼ first failure", loc="left")
    ax_feas.set_ylabel("Contact + ID QP", fontsize=8)
    for ax, values in (
        (ax_com_x, guide["position"][:, 0]), (ax_com_y, guide["position"][:, 1]),
        (ax_cop_x, guide["zmp"][:, 0]), (ax_cop_y, guide["zmp"][:, 1]),
        (ax_margin, 1000.*guide["zmp_physical_margin_m"]),
        (ax_vel, np.linalg.norm(guide["velocity"][:, :2], axis=1)),
        (ax_acc, np.linalg.norm(guide["acceleration"][:, :2], axis=1)),
    ):
        ax.plot(time, values, color="#272d34", lw=1.15, ls=":", zorder=4)
    ax_margin.axhline(0, color="#768694", lw=.7)
    ax_margin.legend(handles=[
        Line2D([], [], color="#272d34", lw=1.15, ls=":", label="Planned ZMP / physical hull"),
        *(Line2D([], [], color=color, ls=line, label=key)
          for key, color, line in zip(VARIANTS, COLORS, LINES, strict=True)),
    ], loc="lower right", ncols=2, fontsize=7, framealpha=.95)
    ax_com_x.legend(handles=[
        *(Line2D([], [], color=color, ls=line, label=f"{key} · {title}")
          for key, title, color, line in zip(VARIANTS, TITLES, COLORS, LINES, strict=True)),
        Line2D([], [], color="#272d34", lw=1.15, ls=":", label="LIPM guide"),
    ], loc="upper left", fontsize=7, framealpha=.94)
    ax_joint.legend(handles=[
        Line2D([], [], color="#768694", label="Leg · maximum"),
        Line2D([], [], color="#768694", ls=":", label="Arms + waist · maximum"),
    ], loc="upper right", fontsize=7, framealpha=.94)

    # 支撑图取每段单支撑的中点，实线为实际规划多边形，黑点为同刻的规划 ZMP。
    for i, (lo, td) in enumerate(zip(guide["lift_off_time"], guide["touchdown_time"], strict=True)):
        index = int(np.argmin(abs(time - (lo+td)/2)))
        polygon = _polygon(guide, index)
        foot = int(contacts[index, 1])
        color = (COLORS[1], COLORS[2])[foot]
        if len(polygon):
            ax_polygon.fill(*polygon.T, color=color, alpha=.15, linewidth=0)
            ax_polygon.plot(*polygon.T, color=color, lw=1.05)
            low = polygon.min(axis=0)
            ax_polygon.annotate(f"{time[index]:.2f}s", (low[0], low[1]), xytext=(0, -10),
                                textcoords="offset points", fontsize=7)
        ax_polygon.plot(*guide["zmp"][index], "o", color="#272d34", ms=3,
                        label="Planned ZMP" if i == 0 else None)
    ax_polygon.set_aspect("equal", adjustable="datalim")
    ax_polygon.margins(.22)
    ax_polygon.set_title("Support polygons · mid single support", loc="left")
    ax_polygon.set_xlabel("World X (m)", fontsize=8)
    ax_polygon.set_ylabel("World Y (m)", fontsize=8)
    ax_polygon.legend(loc="lower right", fontsize=7, framealpha=.94)

    for ax, title, unit in (
        (ax_com_x, "CoM X · actual and planned", "m"), (ax_com_y, "CoM Y · actual and planned", "m"),
        (ax_cop_x, "Required CoP X · dotted planned ZMP", "m"),
        (ax_cop_y, "Required CoP Y · dotted planned ZMP", "m"),
        (ax_margin, "Signed margin · CoP QP hull / ZMP physical hull", "mm"),
        (ax_h, "Centroidal angular momentum · norm", "kg·m²/s"),
        (ax_root_x, "Root X", "m"), (ax_root_y, "Root Y", "m"), (ax_root_z, "Root Z", "m"),
        (ax_vel, "CoM XY speed", "m/s"), (ax_acc, "CoM XY acceleration · norm", "m/s²"),
        (ax_joint, "Joint deviation from baseline A", "deg"),
    ):
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=8)
    path = output/"figures"/"com_dynamics_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, facecolor="white")
    plt.close(fig)
    return path


def _check_video(path, width, height, frames):
    from .m37_video import _check_video as check_format
    check_format(path, width, height, frames)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                    "-map", "0:v:0", "-f", "null", "-"], check=True)


def render_results(output, refs, guide):
    """复用 M3.7 的 Roban 网格渲染器与编码器，三组同相机、同播放速度。"""
    from PIL import Image, ImageDraw, ImageFont
    from roban_newton_validation.media import VideoWriter
    from .footstep import quaternion_yaw
    from .m37_video import AMBER, BG, BOLD, FONT, MUTED, TEAL, WHITE, _Scene
    from .robot import RobanModel

    time = guide["time"]
    if len(time) < 2 or not np.allclose(np.diff(time), 1./50., atol=1e-10, rtol=0):
        raise ValueError("M3.8 回放需要原 F2 的 50 Hz 均匀网格")
    indices = np.rint(np.arange(round((time[-1]-time[0])*FPS)+1)*50./FPS).astype(int)
    camera_roots = refs[0].root_position[:, :2]
    center = (camera_roots.min(axis=0)+camera_roots.max(axis=0))/2
    azimuth = 132. + np.rad2deg(quaternion_yaw(refs[0].root_quaternion[0]))
    commands = "F2 · 0.170 m step · 1.00 Hz · yaw +0.00 rad/s"
    scene_bounds = np.vstack((guide["support_polygon_xy"].reshape(-1, 2),
                              guide["actual_com"][:, :2]))
    map_center = (np.nanmin(scene_bounds, axis=0)+np.nanmax(scene_bounds, axis=0))/2
    map_half_range = max(.15, float(np.max(np.nanmax(scene_bounds, axis=0)-map_center))+.065)
    small = ImageFont.truetype(FONT, 19)
    normal = ImageFont.truetype(FONT, 23)
    large = ImageFont.truetype(BOLD, 40)
    map_origo = np.array([670., 361.])
    cap = 107.
    planned_color = (213, 234, 145)
    actual_color = (143, 200, 249)
    robot = RobanModel()
    scene = _Scene(robot, azimuth, center, size=(540, 510))

    def project(point):
        # 越过小图边框的所需 CoP 截到边框，真实裕度直接保留在文字中。
        delta = (np.asarray(point)-map_center)*[1., -1.]*cap/map_half_range
        return tuple(map_origo+np.clip(delta, -cap, cap))

    def card(key, title, ref):
        panel = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(panel)
        draw.text((20, 16), "ROBAN / M3.8-A", font=normal, fill=TEAL)
        draw.text((20, 50), f"{key} / {title}", font=large, fill=WHITE)
        draw.text((20, 105), commands, font=normal, fill=MUTED)
        draw.rounded_rectangle((548, 150, 789, 642), radius=11, fill=(24, 37, 53))
        draw.text((562, 169), "Support · world XY", font=normal, fill=WHITE)
        draw.text((562, 204), "+X →   +Y ↑", font=small, fill=MUTED)
        draw.rectangle((563, 254, 777, 468), outline=(70, 86, 104), width=2)
        for label, color, y in (("○  Required CoP", AMBER, 480), ("×  Planned ZMP", planned_color, 510),
                                ("•  Actual CoM", actual_color, 540)):
            draw.text((562, y), label, font=small, fill=color)
        order = [list(ref.metadata["joint_names"]).index(name) for name in robot.joint_names]
        diag = ref.diagnostics
        return panel, ref.joint_position[:, order], diag

    def draw_frame(frame, ref, panel, joints, diag):
        result = panel.copy()
        result.paste(scene.draw(ref.root_position[frame], ref.root_quaternion[frame], joints[frame]), (0, 132))
        draw = ImageDraw.Draw(result)
        polygon = _polygon(guide, frame)
        if len(polygon):
            draw.polygon([project(point) for point in polygon[:-1]], fill=(35, 64, 80),
                         outline=(119, 159, 172), width=2)
        point = diag["required_cop_xy_m"][frame]
        if np.isfinite(point).all():
            x, y = project(point)
            draw.ellipse((x-6, y-6, x+6, y+6), outline=AMBER, width=3)
        point = guide["zmp"][frame]
        if np.isfinite(point).all():
            x, y = project(point)
            draw.line((x-5, y-5, x+5, y+5), fill=planned_color, width=2)
            draw.line((x+5, y-5, x-5, y+5), fill=planned_color, width=2)
        x, y = project(ref.com_position[frame, :2])
        draw.ellipse((x-3, y-3, x+3, y+3), fill=actual_color)
        margin = 1000.*diag["required_cop_margin_m"][frame]
        if np.isfinite(margin):
            draw.text((562, 596), f"CoP margin {margin:+.1f} mm", font=small, fill=TEAL if margin >= 0 else AMBER)
        support = "+".join(side for side, active in zip("LR", guide["contacts"][frame], strict=True) if active)
        draw.text((20, 659), f"{time[frame]:.2f} / {time[-1]:.2f} s  |  Support {support}", font=normal, fill=WHITE)
        for x, label, passed in (
            (458, "SQP", diag["converged"][frame]),
            (621, "FORCE", diag["dy_qp_feasible"][frame]),
            (777, "JOINT", diag["dy_contact_and_dynamics_valid"][frame]),
        ):
            draw.text((x, 662), f"{label} {'OK' if passed else 'FAIL'}", font=small,
                      fill=TEAL if passed else AMBER, anchor="ra")
        reason = diag["dy_failure_reason"][frame]
        if not diag["dy_qp_feasible"][frame]:
            draw.text((20, 700), str(reason).replace("_", " "), font=small, fill=MUTED)
        draw.line((20, 755, 780, 755), fill=(61, 80, 99), width=4)
        draw.line((20, 755, 20+760*(time[frame]-time[0])/(time[-1]-time[0]), 755), fill=TEAL, width=4)
        return np.asarray(result)

    videos = []
    try:
        for key, title, ref in zip(VARIANTS, TITLES, refs, strict=True):
            path = output/key/"video.mp4"
            if not path.exists():
                panel, joints, diag = card(key, title, ref)
                if not all(np.isfinite(values).all() for values in (ref.root_position, ref.root_quaternion, joints)):
                    raise ValueError(f"{key} 的实际参考存在无效姿态")
                # 临时编码在同一分区，验证完成后才替换为交付文件。
                with TemporaryDirectory(prefix=".render_", dir=path.parent) as temp:
                    candidate = Path(temp)/path.name
                    with VideoWriter(candidate, WIDTH, HEIGHT, FPS) as writer:
                        for frame in indices:
                            writer.write(draw_frame(frame, ref, panel, joints, diag))
                    _check_video(candidate, WIDTH, HEIGHT, len(indices))
                    candidate.replace(path)
            else:
                _check_video(path, WIDTH, HEIGHT, len(indices))
            videos.append(path)
            print(f"视频完整解码通过 {path}", flush=True)
    finally:
        scene.renderer.close()

    grid = output/"m3_8_a_grid.mp4"
    if not grid.exists():
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-filter_complex_threads", "2"]
        for path in videos:
            command.extend(("-threads", "1", "-i", str(path)))
        filter_graph = (
            "[0:v]scale=640:624[a];[1:v]scale=640:624[b];[2:v]scale=640:624[c];"
            "[a][b][c]xstack=inputs=3:layout=0_0|644_0|1288_0:fill=0x0f1722,"
            "pad=1944:712:8:52:0x0f1722,"
            f"drawtext=fontfile={BOLD}:text='ROBAN M3.8-A  /  F2   CoM-guided dynamics refinement':"
            "x=15:y=13:fontsize=26:fontcolor=0xf2f7fb,"
            f"drawtext=fontfile={FONT}:text='1x time  |  shared feet and contact clock  |  JOINT = contact and force QP':"
            "x=15:y=684:fontsize=18:fontcolor=0xafc2d3[out]"
        )
        with TemporaryDirectory(prefix=".render_", dir=output) as temp:
            candidate = Path(temp)/grid.name
            subprocess.run(command+["-filter_complex", filter_graph, "-map", "[out]", "-an",
                                    "-c:v", "libx264", "-threads", "4", "-preset", "fast",
                                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                    str(candidate)], check=True)
            _check_video(candidate, 1944, 712, len(indices))
            candidate.replace(grid)
    else:
        _check_video(grid, 1944, 712, len(indices))
    print(f"视频完整解码通过 {grid}", flush=True)
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_8_a"))
    parser.add_argument("--stage", choices=("all", "figures", "videos"), default="all")
    args = parser.parse_args()
    refs, guide = _load(args.output)
    if args.stage in ("all", "figures"):
        print(plot_results(args.output, refs, guide), flush=True)
    if args.stage in ("all", "videos"):
        render_results(args.output, refs, guide)


if __name__ == "__main__":
    main()
