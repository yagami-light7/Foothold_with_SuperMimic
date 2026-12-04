"""渲染独立 CUDA 在线环境的异构轨迹，回放过程使用 CPU 软件渲染。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .m39_media import _check_video, _software_backend
from .m310_demo import _scene
from .m311_solver import DT


def capture_cuda(config, solver, device, output):
    from .m3_11 import _event, generator

    if torch.device(device).type != "cuda":
        raise ValueError("异构视频使用 CUDA 在线采集")
    rng = np.random.default_rng(config["seed"])
    count = 250
    g = generator(config, solver, 16, device)
    commands = g.fk.tensor([[.14, 1., 0.], [.20, 1., 0.], [.17, 5/6, 0.], [.17, 10/9, 0.],
                           [.165, 1., .16], [.165, 1., -.16], [0., 1., .16], [0., 1., -.16],
                           [-.14, 1., 0.], [-.14, 10/9, 0.], [0., 0., 0.], [0., 0., 0.],
                           [.165, 10/9, .16], [.165, 5/6, -.16], [.14, 5/6, 0.], [.20, 10/9, 0.]])
    g.reset(g.envs, gait_commands=commands)
    if not bool(g.ensure_future().all()):
        raise RuntimeError("异构演示预热失败")
    rows = []
    for tick in range(count+1):
        _event(g, rng, tick, count, "G4")
        choice = g.provider.get_current(g.envs)
        assert bool(choice.valid.all()), (tick, g.failure.tolist())
        x = choice.frame
        foot = g.feet_history.read(g.envs, choice.tick)
        rows.append(tuple(value.cpu().numpy() for value in
                          (x.root_position, x.root_orientation, x.joint_position, x.active_command,
                           x.contacts, x.gait_phase, g.request, x.foot_position, foot.sole,
                           x.phase_unwrapped, choice.version, x.foot_orientation, foot.sole_q,
                           x.joint_velocity, x.com)))
        if tick < count:
            result = g.advance()
            if not bool(result.valid.all()):
                raise RuntimeError(f"演示无法消费第 {tick+1} 帧")
    destination = output/"videos"/"gpu_capture.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    keys = ("root_position", "root_quaternion", "joints", "active_commands", "contacts", "phase",
            "requested_commands", "actual_feet", "target_feet", "unwrapped_phase", "version",
            "actual_foot_quaternion", "target_foot_quaternion", "joint_velocity", "com")
    with TemporaryDirectory(prefix=".m311_capture_", dir=destination.parent) as temporary:
        staged = Path(temporary)/destination.name
        np.savez_compressed(staged, **{k: np.stack(data) for k, data in zip(keys, zip(*rows, strict=True), strict=True)},
                            time=np.arange(len(rows))*DT, device=np.array(str(device)))
        staged.replace(destination)
    return destination


def _validate_capture(d, cpu, output):
    from .m3_7 import _write_table
    from .m310_online import _IndependentFrameCheck

    dt_foot = np.diff(d["actual_feet"], axis=0)/DT
    dd_foot = np.linalg.norm(np.diff(dt_foot, axis=0), axis=-1).max(axis=-1)
    root_a = np.linalg.norm(np.diff(d["root_position"], n=2, axis=0)/DT**2, axis=-1)
    switches = np.diff(d["version"], axis=0) != 0
    near_switch = switches[:-1] | switches[1:]
    touches = ~d["contacts"][:-1] & d["contacts"][1:]
    assert np.all(np.diff(d["unwrapped_phase"], axis=0) >= -1e-10)
    checker = _IndependentFrameCheck(cpu)
    data = (d[k].reshape((-1,)+d[k].shape[2:]) for k in
            ("root_position", "root_quaternion", "joints", "joint_velocity", "actual_feet",
             "target_feet", "actual_foot_quaternion", "target_foot_quaternion", "com", "contacts"))
    count, start = 0, perf_counter()
    for p, r, q, qd, sole, target, foot_q, target_q, com, contacts in zip(*data, strict=True):
        pose = SimpleNamespace(root_position=p, root_quaternion=r, foot_quaternion=foot_q, com=com)
        want = SimpleNamespace(position=target, quaternion=target_q, state=SimpleNamespace(contacts=contacts))
        if not checker.check(q, qd, pose, want, sole):
            raise RuntimeError(f"异构录像第 {count} 个参考未通过独立复核")
        count += 1
    _write_table(output/"validation"/"cuda_demo_continuity.csv", [
        dict(frames=count, independent_cpu_s=perf_counter()-start, touchdowns=int(touches.sum()),
             published_version_crossings=int(switches.sum()), foot_speed_change_peak_m_s=float(dd_foot.max()),
             version_foot_speed_change_peak_m_s=float(dd_foot[near_switch].max(initial=0.)),
             root_accel_peak_m_s2=float(root_a.max()),
             version_root_accel_peak_m_s2=float(root_a[near_switch].max(initial=0.)))])


def render_capture(cpu, output):
    _software_backend()
    from PIL import Image, ImageDraw, ImageFont

    from roban_newton_validation.media import VideoWriter
    from .m37_video import AMBER, BG, BOLD, FONT, MUTED, TEAL, WHITE

    folder = output/"videos"
    source = folder/"gpu_capture.npz"
    with np.load(source, allow_pickle=False) as archive:
        d = {key: archive[key] for key in archive.files}
        if not str(d["device"]).startswith("cuda"):
            raise ValueError("演示归档须来自 CUDA 在线运行")
        _validate_capture(d, cpu, output)
        root, quat, joint, command, contact, phase, request, time = (
            d[k][::2] for k in ("root_position", "root_quaternion", "joints", "active_commands",
                                "contacts", "phase", "requested_commands", "time"))
    width, height = 1124, 956
    tile_w, tile_h = 272, 217
    scene = _scene(cpu.tasks.robot, (tile_w, 165))
    main = ImageFont.truetype(BOLD, 26)
    font = ImageFont.truetype(FONT, 13)
    try:
        with TemporaryDirectory(prefix=".m311_render_", dir=folder) as temporary:
            video = Path(temporary)/"gpu_heterogeneous.mp4"
            with VideoWriter(video, width, height, 25) as writer:
                for i, seconds in enumerate(time):
                    canvas = Image.new("RGB", (width, height), BG)
                    pen = ImageDraw.Draw(canvas)
                    pen.text((14, 8), "ROBAN / M3.11 CUDA  ·  16 ONLINE ENVIRONMENTS", font=main, fill=WHITE)
                    pen.text((15, 43), f"{seconds:04.2f} s   ·   Active command: step m / cadence Hz / yaw rad/s"
                             "    ·    L and R indicate support", font=font, fill=MUTED)
                    for env in range(16):
                        x, y = 8+(env % 4)*278, 67+(env//4)*221
                        pen.rounded_rectangle((x, y, x+tile_w, y+tile_h), radius=8, fill=(25, 40, 56))
                        scene.camera.lookat[:2] = root[i, env, :2]
                        canvas.paste(scene.draw(root[i, env], quat[i, env], joint[i, env]), (x, y+25))
                        l, f, wz = command[i, env]
                        label = f"{env+1:02d}  |  {l:+.3f} / {f:.2f} / {wz:+.2f}"
                        color = AMBER if np.any(command[i, env] != request[i, env]) else WHITE
                        pen.text((x+7, y+5), label, font=font, fill=color)
                        support = "+".join(side for side, yes in zip("LR", contact[i, env], strict=True) if yes)
                        a, b = phase[i, env]
                        pen.text((x+7, y+198), f"Support {support:<3}     Phase {a:.2f} / {b:.2f}", font=font, fill=TEAL)
                    writer.write(np.asarray(canvas))
            _check_video(video, width, height, len(time))
            video.replace(folder/video.name)
    finally:
        scene.renderer.close()
    return folder/"gpu_heterogeneous.mp4"


def plot_results(output):
    """把正式设备数据与原 CPU 基线放在可读的单张图中。"""
    import csv
    from statistics import median
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def table(folder, name):
        path = output/folder/name
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    generation = [r for r in table("benchmarks", "cuda_generator.csv") if r["outcome"] == "complete"]
    kernel = table("benchmarks", "fk_jacobian.csv")+table("benchmarks", "cpu_fk_jacobian.csv")
    quality = table("validation", "cuda_kinematics.csv")
    experiments = table("validation", "cuda_online.csv")
    rollout = [r for count in (16, 64, 256) for r in table("rollout_integration", f"cuda_{count}.csv")]
    if not generation or not kernel:
        raise ValueError("请先完成 CUDA 基准以绘制性能图")

    colors = ("#137c75", "#315f94", "#c28541")
    fig, axes = plt.subplots(3, 3, figsize=(13.8, 10), layout="constrained")
    fig.suptitle("Roban M3.11  |  Batched online reference on RTX 4060 Laptop", weight="bold", fontsize=16)
    axes = axes.flatten()

    def series(ax, records, field, label, color):
        grouped = {}
        for r in records:
            if r.get(field):
                grouped.setdefault(int(r["batch"]), []).append(float(r[field]))
        if grouped:
            sizes = sorted(grouped)
            ax.plot(sizes, [median(grouped[b]) for b in sizes], "o-", label=label, color=color, ms=4)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sizes, [f"{b:,}" for b in sizes])
        ax.set_xlabel("Environments per batch")

    for mode, color in zip(("W1", "W2", "W3"), colors, strict=True):
        rows = [r for r in generation if r["workload"] == mode]
        for ax, name in zip(axes[:3], ("useful_fps", "wall_ms_p95", "gpu_peak_mib"), strict=True):
            series(ax, rows, name, mode, color)
    axes[0].axhline(137.29, ls=":", lw=1., color="#6a7881", label="M3.10 CPU E1")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    for ax, title in zip(axes[:3], ("Useful reference frames/s", "Control iteration P95 (ms)", "Peak Torch VRAM (MiB)"), strict=True):
        ax.set_title(title, loc="left")
        ax.legend(fontsize=8)

    for (dtype, label, dev), color in zip((("torch.float32", "CUDA FP32", "cuda:0"),
                                          ("torch.float64", "CUDA FP64", "cuda:0"),
                                          ("torch.float64", "MuJoCo CPU foot FK/Jac.", "cpu_mjcf_feet")), colors, strict=True):
        rows = [r for r in kernel if r["operation"] == "FK+Jacobian" and r["dtype"] == dtype and r["device"]==dev]
        series(axes[3], rows, "fps", label, color)
    axes[3].set_yscale("log")
    axes[3].set_title("FK + Jacobian (configurations/s)", loc="left")
    axes[3].legend(fontsize=8)

    if quality:
        datasets = list(dict.fromkeys(r["source"] for r in quality))
        index = np.arange(len(datasets))
        for i, (dtype, label) in enumerate((("torch.float64", "FP64"), ("torch.float32", "FP32"))):
            y = [float(r["jacobian_error"]) for r in quality if r["dtype"] == dtype]
            axes[4].bar(index+(.34*(i-.5)), y, width=.34, label=label, color=colors[i])
        axes[4].legend(fontsize=8)
        axes[4].set_yscale("log")
        axes[4].set_xticks(index, [d.replace("joint_range", "limits") for d in datasets], fontsize=8)
    axes[4].set_title("Max Jacobian error vs. MuJoCo", loc="left")

    if experiments:
        width = .34
        x = np.arange(len(experiments))
        it = [float(r["mean_iterations"]) for r in experiments]
        iteration_bars = axes[5].bar(x-width*.5, it, width, color=colors[0], label="SQP iterations")
        twin = axes[5].twinx()
        pass_bars = twin.bar(x+width*.5, [float(r["solve_success"])*100 for r in experiments], width,
                             color=colors[1], alpha=.8, label="Online success")
        twin.set_ylim(0, 110)
        twin.set_ylabel("Success (%)")
        axes[5].set_xticks(x, [r["case"] for r in experiments])
        axes[5].legend(handles=[iteration_bars, pass_bars], fontsize=8, loc="lower left")
    axes[5].set_title("Motion modes · iterations / success", loc="left")

    for ax, column, label in ((axes[6], "replan_ms_p95", "Replan P95"), (axes[6], "reset_ms_p95", "Reset P95")):
        series(ax, [r for r in generation if r["workload"]=="W3"], column, label,
               colors[0 if column.startswith("replan") else 2])
    axes[6].set_title("Async operations (ms)", loc="left")
    axes[6].legend(fontsize=8)

    if rollout:
        for j, mode in enumerate(("R0", "R1")):
            rows = [dict(r, batch=r["envs"]) for r in rollout if r["source"] == mode]
            series(axes[7], rows, "collection_fps", mode, colors[j])
            if mode == "R1":
                snapshot = [dict(r, pool_mib=str(int(r["snapshot_bytes"])/2**20)) for r in rows]
                series(axes[8], snapshot, "pool_mib", "Snapshot pool", colors[1])
        axes[7].set_yscale("log")
        axes[7].legend(fontsize=8)
        axes[8].legend(fontsize=8)
    axes[7].set_title("Newton collection (frames/s)", loc="left")
    axes[8].set_title("Replay reference pool (MiB)", loc="left")
    for ax in axes:
        ax.grid(alpha=.20)
        ax.tick_params(labelsize=8)
    target = output/"figures"/"gpu_benchmark.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=145, facecolor="white")
    plt.close(fig)
    return target
