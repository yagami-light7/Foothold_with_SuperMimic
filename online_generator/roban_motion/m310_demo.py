"""交互式在线演示和已执行参考的视频输出。"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from typing import TYPE_CHECKING

import numpy as np

from .m39_media import _check_video, _software_backend

if TYPE_CHECKING:
    from .gait import GaitParameters
    from .m310_online import OnlineFrame


DT = .02
WIDTH, HEIGHT, FPS = 800, 556, 25


@dataclass(frozen=True, slots=True)
class DisplaySample:
    reference: OnlineFrame
    requested: GaitParameters
    available: int
    output_fps: float
    refill_fps: float
    refill_ms: float
    sqp_mean_ms: float
    sqp_p95_ms: float
    underrun: int
    failures: int
    misses: int
    error: str | None


class LiveSession:
    """50 Hz 消费线程独立于界面绘制，不让窗口渲染决定参考时钟。"""

    def __init__(self, solver, prior, cfg):
        from .m310_online import BufferConfig, OnlineMotionGenerator, ReferenceUnavailable

        self.refills = deque(maxlen=64)
        self.solve_times = deque(maxlen=250)
        self.stats_lock = Lock()
        self.wake = Event()
        self.errors = []
        self.underrun = self.misses = self.failures = 0

        def record_refill(row):
            with self.stats_lock:
                self.refills.append(row)

        self.generated = OnlineMotionGenerator(solver, prior, BufferConfig(**cfg["buffer"]), steps=cfg["steps"],
                                               on_refill=record_refill)
        self.generated.initialize()
        self.generated.prime()
        self.generated.start_worker()

        def consume():
            while not self.wake.is_set():
                tick = self.generated.buffer.current().tick+1
                deadline = self.epoch+tick*DT
                if self.wake.wait(max(0., deadline-perf_counter())):
                    break
                self.misses += int(perf_counter()-deadline > DT)
                try:
                    frame = self.generated.consume()
                except (ReferenceUnavailable, RuntimeError) as exc:
                    self.errors.append(str(exc))
                    self.underrun += isinstance(exc, ReferenceUnavailable)
                    break
                with self.stats_lock:
                    self.solve_times.append(frame.timing["sqp_s"]*1e3)
                self.failures += int(not frame.quality)

        self.epoch = perf_counter()
        self.worker = Thread(target=consume, name="roban-viewer-clock", daemon=True)
        self.worker.start()

    def command(self, length, frequency, yaw):
        return self.generated.set_command(float(length), float(frequency), float(yaw))

    def sample(self):
        frame = self.generated.buffer.current()
        measured = frame.tick/max(perf_counter()-self.epoch, .001)
        with self.stats_lock:
            times = tuple(self.solve_times)
            last = next((r for r in reversed(self.refills) if r["kind"] == "refill"), None)
        refill_ms = last["wall_s"]*1e3 if last else 0.
        refill_fps = last["frames"]/max(last["wall_s"], 1e-9) if last else 0.
        return DisplaySample(frame, self.generated.request.gait, self.generated.buffer.available,
                             measured, refill_fps, refill_ms, float(np.mean(times)) if times else 0.,
                             float(np.percentile(times, 95)) if times else 0., self.underrun,
                             self.failures, self.misses, self.errors[-1] if self.errors else None)

    def close(self):
        self.wake.set()
        self.worker.join()
        self.generated.close()


def _scene(robot, size):
    from OpenGL.GL import GL_RENDERER, glGetString
    from .m37_video import _Scene

    scene = _Scene(robot, 132., (0., 0.), size=size)
    renderer = glGetString(GL_RENDERER)
    if not renderer or not any(key in renderer.lower() for key in (b"llvmpipe", b"softpipe", b"software rasterizer")):
        scene.renderer.close()
        raise RuntimeError(f"M3.10 只允许软件渲染，检测到 {renderer}")
    return scene


class Dashboard:
    def __init__(self, robot):
        from PIL import ImageFont
        from .m37_video import BOLD, FONT

        self.scene = _scene(robot, (450, 450))
        self.title = ImageFont.truetype(BOLD, 30)
        self.font = ImageFont.truetype(FONT, 16)
        self.bold = ImageFont.truetype(BOLD, 16)
        self.small = ImageFont.truetype(FONT, 14)

    def draw(self, sample):
        from PIL import Image, ImageDraw
        from .m37_video import AMBER, BG, MUTED, RED, TEAL, WHITE

        af = sample.reference
        req, act = sample.requested, af.foot.state.active_command
        pose = af.evaluated
        self.scene.camera.lookat[:2] = pose.root_position[:2]
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        image.paste(self.scene.draw(pose.root_position, pose.root_quaternion, af.joint_position), (0, 72))
        pen = ImageDraw.Draw(image)
        pen.text((14, 10), "ROBAN / M3.10 ONLINE", font=self.title, fill=WHITE)
        pen.text((16, 48), "Live kinematic reference · 50 Hz consumer clock", font=self.small, fill=TEAL)
        pen.rounded_rectangle((462, 72, 792, 522), radius=11, fill=(24, 37, 53))
        fields = [
            (f"{af.tick*DT:05.2f} s   {af.foot.state.mode}", WHITE),
            ("Step m  /  Freq Hz  /  Yaw rad/s", MUTED),
            (f"Requested  {req.step_length:+.3f} / {req.step_frequency:.3f} / {req.wz:+.2f}", AMBER),
            (f"Active          {act.step_length:+.3f} / {act.step_frequency:.3f} / {act.wz:+.2f}", TEAL),
            (f"Phase L / R     {af.foot.state.foot_phase[0]:.3f} / {af.foot.state.foot_phase[1]:.3f}", WHITE),
            ("Support            "+"+".join(label for label, ok in zip("LR", af.foot.state.contacts) if ok), WHITE),
            (f"Buffer                {sample.available:2d} frames", TEAL),
            (f"Generate / output    {sample.refill_fps:.1f} / {sample.output_fps:.2f} FPS", WHITE),
            (f"Last refill           {sample.refill_ms:.1f} ms", WHITE),
            (f"SQP mean / P95     {sample.sqp_mean_ms:.1f} / {sample.sqp_p95_ms:.1f} ms", WHITE),
            (f"Underrun / failure   {sample.underrun} / {sample.failures}", RED if sample.error or sample.failures else TEAL),
            (f"Clock deadlines missed     {sample.misses}", WHITE),
        ]
        for i, (label, color) in enumerate(fields):
            pen.text((475, 87+i*35), label, font=self.bold if not i else self.font, fill=color)
        footer = sample.error or "Space: start/stop   ·   Length, frequency, yaw adjustable during playback"
        pen.text((16, 534), footer, font=self.small, fill=RED if sample.error else MUTED)
        return image

    def close(self):
        self.scene.renderer.close()


def capture_exercise(live):
    """在真实时钟上逐条提交指令和采样，渲染及编码在采集结束后进行。"""
    limit = 19
    pending = iter([(1., (.14, 1., 0.)), (4., (.20, 1., 0.)), (7., (.165, 10/9, .16)),
                    (10., (0., 0., 0.)), (13., (-.14, 1., 0.)), (16., (0., 0., 0.))])
    action = next(pending, None)
    captured = []
    for i in range(limit*FPS):
        aim = live.epoch+i/FPS+DT/2
        sleep(max(0., aim-perf_counter()))
        now = perf_counter()-live.epoch
        while action and now >= action[0]:
            live.command(*action[1])
            action = next(pending, None)
        captured.append(live.sample())
    deviation = max(abs(sample.reference.tick*DT-i/FPS) for i, sample in enumerate(captured))
    print(f"采集 {len(captured)} 帧，参考时钟和画面取样最大差 {deviation*1e3:.1f} ms，"
          f"耗尽 {live.underrun}，消费截止超时 {live.misses}，求解失败 {live.failures}。", flush=True)
    return captured


def render_exercise(captured, dashboard, destination):
    from roban_newton_validation.media import VideoWriter

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".live_", dir=destination.parent) as stage:
        video = Path(stage)/destination.name
        with VideoWriter(video, WIDTH, HEIGHT, FPS) as writer:
            for sample in captured:
                writer.write(np.asarray(dashboard.draw(sample)))
        _check_video(video, WIDTH, HEIGHT, len(captured))
        video.replace(destination)
    print(f"实录 {destination}", flush=True)


def viewer(live, dashboard, *, self_test=False):
    """实际窗口仅负责滑块、启停和呈现，所有动作都由在线流计算。"""
    import tkinter as tk
    from PIL import ImageTk

    top = tk.Tk()
    top.title("Roban M3.10 Online Motion Reference")
    picture = tk.Label(top, bg="#0f1722")
    picture.pack()
    controls = tk.Frame(top)
    controls.pack(fill="x")
    slider = {}
    changed = None
    walking = False

    def send():
        if walking:
            live.command(slider["length"].get(), float(np.clip(slider["frequency"].get(), 5/6, 10/9)),
                         slider["yaw"].get())

    def update(_=None):
        nonlocal changed
        if changed is not None:
            top.after_cancel(changed)
        changed = top.after(120, safe_send)

    def safe_send():
        nonlocal changed
        changed = None
        try:
            send()
            status.set("Command accepted")
        except ValueError as exc:
            status.set(str(exc))

    def start():
        nonlocal walking
        walking = True
        safe_send()

    def stop():
        nonlocal walking
        walking = False
        live.command(0., 0., 0.)
        status.set("Stop requested")

    for key, name, lo, hi, res, init in (
        ("length", "Step length (m)", -.14, .20, .005, .17),
        ("frequency", "Frequency (Hz)", 5/6, 10/9, .001, 1.),
        ("yaw", "Yaw rate (rad/s)", -.24, .24, .01, 0.),
    ):
        item = tk.Scale(controls, label=name, from_=lo, to=hi, resolution=res, orient="horizontal",
                        length=178, command=update)
        item.set(init)
        item.pack(side="left")
        slider[key] = item
    tk.Button(controls, text="Start", command=start).pack(side="left", padx=3)
    tk.Button(controls, text="Stop", command=stop).pack(side="left", padx=3)
    status = tk.StringVar(value="Ready")
    tk.Label(top, textvariable=status).pack(fill="x")
    top.bind("<space>", lambda _: stop() if walking else start())

    def refresh():
        image = ImageTk.PhotoImage(dashboard.draw(live.sample()), master=top)
        picture.configure(image=image)
        picture.image = image
        top.after(32, refresh)

    if self_test:
        top.after(200, start)
        top.after(1600, lambda: slider["yaw"].set(.16))
        top.after(3100, stop)
        top.after(6900, top.destroy)
    top.after(0, refresh)
    top.mainloop()


def replay(output, cfg, cases):
    from .m39_media import _render_case
    from .reference import MotionReference
    from .robot import RobanModel

    robot = RobanModel()
    scene = _scene(robot, (524, 450))
    try:
        for name, title in zip(cfg["cases"], ("Continuous forward", "Variable step length", "Variable frequency",
                                                "Variable turning", "Start, stop, reverse", "Runtime random commands"), strict=True):
            if cases and name not in cases:
                continue
            folder = output/cfg["cases"][name]["directory"]
            source, dest = folder/"reference.npz", folder/"video.mp4"
            ref = MotionReference.load(source, allow_failures=True)
            if not dest.is_file() or dest.stat().st_mtime_ns < source.stat().st_mtime_ns:
                _render_case(output, (name, title, ref), robot, scene, destination=dest, display_tag="ROBAN / M3.10 STREAM CAPTURE")
            print(dest, flush=True)
    finally:
        scene.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_10"))
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--case", nargs="+", choices=tuple(f"O{i}" for i in range(1, 7)))
    parser.add_argument("--exercise", action="store_true", help="无窗口运行实际在线命令并录制视频")
    parser.add_argument("--self-test", action="store_true", help="短时自动操作真实窗口后退出")
    args = parser.parse_args()
    _software_backend()
    from .m3_10 import load_configuration, make_solver, safe_output, setup

    output = safe_output(args.output)
    cfg, shared, _ = load_configuration()
    if args.replay:
        replay(output, cfg, args.case)
        return
    robot, prior = setup(cfg, shared)
    live = LiveSession(make_solver(robot, shared, "C"), prior, cfg)
    dashboard = None
    captured = None
    try:
        if args.exercise:
            captured = capture_exercise(live)
        else:
            dashboard = Dashboard(robot)
            viewer(live, dashboard, self_test=args.self_test)
            if args.self_test:
                state = live.generated.buffer.current().foot.state
                if live.errors or live.generated.request.sequence < 3 or state.mode != "STANDING" or not all(state.contacts):
                    raise RuntimeError("交互窗口自检未通过")
                print(f"窗口自检完成：{live.generated.request.sequence} 条实际指令，停步双支撑，"
                      f"耗尽 {live.underrun}，求解失败 {live.failures}。", flush=True)
    finally:
        live.close()
        if dashboard is not None:
            dashboard.close()
    if captured is not None:
        dashboard = Dashboard(robot)
        try:
            render_exercise(captured, dashboard, output/"videos"/"interactive_demo.mp4")
        finally:
            dashboard.close()


if __name__ == "__main__":
    main()
