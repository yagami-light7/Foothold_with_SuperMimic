"""对比同源 Roban 参考，独立验收并按实际失败时刻结束播放。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .m311_solver import DT
from .m312_bench import configuration
from .m312_media import dynamics, validate
from .m3141_validation import read_csv, representative, write_csv
from .m314_experiments import execute


def plot_branch(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(out/"diagnosis/fault_frames.csv")
    device = next((r["device"] for r in rows if r["device"].startswith("cuda")), "cpu")
    rows = [r for r in rows if r["device"] == device]
    versions = dict.fromkeys(r["revision"] for r in rows)
    fig, axs = plt.subplots(5, 1, figsize=(11, 10), sharex=True, layout="constrained")
    for rev in versions:
        selected = [r for r in rows if r["revision"] == rev]
        t = [float(r["t"]) for r in selected]
        for ax, key, unit in zip(axs, ("knee", "knee_velocity", "knee_accel", "knee_jerk", "level"),
                                ("Knee [rad]", "Velocity [rad/s]", "Acceleration [rad/s²]", "Jerk [rad/s³]", "IK level"), strict=True):
            ax.plot(t, [float(r[key]) for r in selected], label=rev, lw=1.35, drawstyle="steps-post" if key=="level" else "default")
            ax.set_ylabel(unit)
            ax.grid(alpha=.25)
        if rev == "A":
            axs[0].plot(t, [float(r["knee_prior"]) for r in selected], color=".35", ls="--", lw=1, label="Motion Prior")
    for ax in axs:
        ax.axvspan(417*DT, 429*DT, color="#d98237", alpha=.09)
        ax.axvline(428*DT, color="#883d29", lw=.9, ls=":")
    axs[-1].set_yticks([1, 2, 3])
    axs[-1].set_xlabel("Reference time [s] / 50 Hz")
    axs[0].legend(ncols=6)
    fig.suptitle(f"Roban F0 / right knee across the originally rejected window · {device}", fontweight="bold")
    path = out/"figures"/"knee_branch.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def media(cpu, device, revision, out, capture=True, *, exclude_backward=False):
    from PIL import Image, ImageDraw, ImageFont
    from roban_newton_validation.media import VideoWriter
    from .m310_demo import _scene
    from .m37_video import AMBER, BG, BOLD, FONT, MUTED, TEAL, WHITE
    from .m39_media import _check_video

    cases = representative(exclude_backward=exclude_backward)
    groups = []
    fk_rows, dyn_rows = [], []
    with TemporaryDirectory(prefix="m3141-dynamics-") as tmp:
        for rev in ("A", revision):
            rows, _, _, data = execute(cpu, cases, device, robust=True, revision=rev, capture=capture,
                                        keep=tuple(range(len(cases))), label=f"视频 {rev}")
            for j, r in enumerate(rows):
                end = r["end_tick"]+1
                result = validate(cpu, {k: v[:end, j] for k, v in data.items()}, configuration())
                fk_rows.append(dict(revision=rev, case=cases[j].name, **result))
            groups.append((rev, data, rows))
        for j, case in enumerate(cases):
            length = min(group[2][j]["end_tick"] for group in groups)+1
            if length < 5:
                continue
            path = Path(tmp)/"sample.csv"
            sample = {k: np.stack([d[k][:length, j] for _, d, _ in groups], axis=1) for k in groups[0][1]}
            sample |= dict(time=np.arange(length)*DT, names=np.array([v for v, _, _ in groups]))
            dynamics(cpu, sample, path)
            dyn_rows.extend(dict(case=case.name, **r) for r in read_csv(path))
    write_csv(out/"validation"/"independent_fk.csv", fk_rows)
    if dyn_rows:
        write_csv(out/"validation"/"dynamics.csv", dyn_rows)

    labels = dict(F0="F0 positive turn", opposite="Opposite turn", spin="Spin in place",
                  backward="Walk backwards", dynamic="Dynamic changes")
    fps, width, height = 25, 1200, 630
    viewport = (432, 382)
    scene = _scene(cpu.tasks.robot, viewport)
    scene.camera.distance = 1.74
    scene.camera.azimuth = 88.
    scene.camera.elevation = -14.
    header, title, small = (ImageFont.truetype(path, px) for path, px in ((BOLD, 28), (BOLD, 22), (FONT, 16)))
    dest = out/"videos"/"reference_comparison.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with TemporaryDirectory(prefix=".render_", dir=dest.parent) as tmp:
            path = Path(tmp)/dest.name
            with VideoWriter(path, width, height, fps) as writer:
                for j, case in enumerate(cases):
                    for tick in range(0, case.end+1, 2):
                        canvas = Image.new("RGB", (width, height), BG)
                        pen = ImageDraw.Draw(canvas)
                        pen.text((23, 17), f"ROBAN  /  {j+1}/{len(cases)}   {labels[case.name]}", fill=WHITE, font=header)
                        pen.text((24, 55), f"{tick*DT:05.2f} s   |   1x playback   |   cyan = left sole, amber = right sole   |   FK circles: planned, dots: actual",
                                 fill=MUTED, font=small)
                        for i, (version, data, rows) in enumerate(groups):
                            x, y = 23+587*i, 96
                            pen.text((x, y), "A / Frozen M3.14" if i==0 else f"{version} / M3.14.1", fill=WHITE, font=title)
                            if tick > rows[j]["end_tick"]:
                                pen.text((x, 229), f"Future node {rows[j]['failed_tick']} rejected: {rows[j].get('reason', rows[j]['code'])}",
                                         fill=AMBER, font=title)
                                continue
                            p, q, joint = (data[k][tick, j] for k in ("root_position", "root_quaternion", "joints"))
                            l, f, w = data["active_commands"][tick, j]
                            pen.text((x, y+35), f"L {l:+.3f} m     f {f:.3f} Hz     yaw {w:+.3f} rad/s", fill=MUTED, font=small)
                            scene.camera.lookat[:2] = p[:2]
                            canvas.paste(scene.draw(p, q, joint), (x, y+66))
                            ox, oy = x+494, 348
                            pen.line((ox-49, oy, ox+49, oy), fill=MUTED)
                            pen.line((ox, oy-49, ox, oy+49), fill=MUTED)
                            for side, color in enumerate((TEAL, AMBER)):
                                def coord(key):
                                    dxy = data[key][tick, j, side, :2]-p[:2]
                                    return ox+155*dxy[0], oy-155*dxy[1]
                                u, v = coord("target_feet")
                                pen.ellipse((u-6, v-6, u+6, v+6), outline=color, width=2)
                                u, v = coord("actual_feet")
                                pen.ellipse((u-2, v-2, u+2, v+2), fill=color)
                            support = "".join(s for s, b in zip("LR", data["contacts"][tick, j], strict=True) if b)
                            pen.text((x, 564), f"Support {support:2}   |   Root Z {p[2]:.3f} m   |   knees L {joint[4]:+.2f}, R {joint[10]:+.2f} rad",
                                     fill=TEAL, font=small)
                        writer.write(np.asarray(canvas))
                        total += 1
            _check_video(path, width, height, total)
            path.replace(dest)
    finally:
        scene.renderer.close()
