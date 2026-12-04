"""直接编码模拟器 RGB 画面，并通过 Newton GL 的真实 UI 控制逐帧回放。"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np


class VideoWriter:
    """RGB 管道直写 H.264 MP4；不生成逐帧图片、旁路日志或编码临时文件。"""

    def __init__(self, path, width, height, fps=25):
        self.path = Path(path)
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        if (
            self.width <= 0
            or self.height <= 0
            or not np.isfinite(self.fps)
            or self.fps <= 0
        ):
            raise ValueError("视频尺寸和帧率必须为正数")
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("视频输出必须使用 .mp4 后缀")
        if self.path.exists():
            raise FileExistsError(f"保留已有实验视频，不覆盖：{self.path}")
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("视频编码需要已有 ffmpeg，本模块不会自动安装")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr = bytearray()
        self._closed = False
        self.frames = 0
        self._process = subprocess.Popen(
            [
                executable,
                "-hide_banner",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{self.width}x{self.height}",
                "-framerate",
                f"{self.fps:g}",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                # 兼容奇数窗口大小，最多在右侧/底部补一个像素。
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-movflags",
                "+faststart",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        # 持续排空 stderr，避免编码器错误输出填满管道后阻塞 RGB 写入。
        self._reader = threading.Thread(target=self._collect_stderr, daemon=True)
        self._reader.start()

    def _collect_stderr(self):
        with self._process.stderr as stream:
            while chunk := stream.read(4096):
                self._stderr.extend(chunk)
                if len(self._stderr) > 65536:
                    del self._stderr[:-65536]

    @property
    def stderr(self):
        """错误文本仅驻留内存，交由实验入口纳入其已有失败记录。"""
        return self._stderr.decode("utf-8", errors="replace").strip()

    def write(self, rgb, label=""):
        """接收 [height,width,3] 的 uint8 RGB，可直接叠加模式和时间说明。"""
        if self._closed:
            raise RuntimeError("视频编码器已经关闭")
        frame = np.asarray(rgb)
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError("视频帧必须与声明尺寸相同，采用 uint8 RGB 三通道")
        if label:
            from PIL import Image, ImageDraw

            # 拷贝画面以免给渲染器共享缓冲区写入文字。
            picture = Image.fromarray(frame.copy())
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, self.width, 25), fill=(12, 16, 22))
            draw.text((8, 6), str(label).replace("\n", " | "), fill=(245, 245, 245))
            frame = np.asarray(picture)
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as error:
            try:
                self.close()
            except RuntimeError as encoder_error:
                raise encoder_error from error
            raise RuntimeError(f"ffmpeg RGB 写入失败：{self.stderr}") from error
        self.frames += 1

    def close(self):
        """结束管道并等待 MP4 索引写入；编码失败以异常形式返回。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            code = self._process.wait(timeout=30)
        except subprocess.TimeoutExpired as error:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
            self._reader.join(timeout=2)
            raise RuntimeError(f"ffmpeg 结束超时：{self.stderr}") from error
        self._reader.join(timeout=2)
        if code != 0:
            raise RuntimeError(f"ffmpeg 编码失败（退出码 {code}）：{self.stderr}")
        if self.frames == 0:
            raise RuntimeError("视频没有收到任何 RGB 帧")

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        try:
            self.close()
        except RuntimeError as error:
            if exception is None:
                raise
            exception.add_note(str(error))
        return False


def interactive_playback(simulation, references, speed=1):
    """Newton GL 场景选择、暂停/继续、重播和速度控制；每个 50 Hz 节点均显示。"""
    speed = float(speed)
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("回放速度必须为有限正数")
    if isinstance(references, Mapping):
        labels, loaded = list(references), list(references.values())
    else:
        loaded = list(references)
        labels = [reference.scenario for reference in loaded]
    if not loaded:
        raise ValueError("交互回放至少需要一个已加载参考")
    if len(set(labels)) != len(labels):
        raise ValueError("场景选择名称不能重复")
    for reference in loaded:
        if not np.isclose(reference.sample_rate_hz, 50):
            raise ValueError("交互回放要求已有的 50 Hz M2 参考")
        if tuple(reference.joint_names) != tuple(simulation.joint_names):
            raise ValueError("场景的具名关节顺序与已创建模拟器不符")
    sim = simulation.sim
    if not sim.visualizers:
        raise RuntimeError("交互回放需要启用 Newton GL 可视化")
    visualizer = sim.visualizers[0]
    if not hasattr(visualizer, "register_ui_callback") or getattr(
        visualizer.cfg, "headless", False
    ):
        raise RuntimeError("交互回放需要有窗口的 Newton GL UI")
    state = {
        "selected": 0,
        "frame": 0,
        "paused": False,
        "speed": speed,
        "reset": False,
        "clock_reset": False,
        "single_step": False,
        "exit": False,
        "active": True,
    }
    simulation.initialize(loaded[0].sample(loaded[0].time[0]))
    # 初始化真实 viewer 后才注册；源码在 viewer 尚未创建时会忽略注册调用。
    simulation.render()

    def controls(imgui):
        if not state["active"]:
            return
        imgui.separator()
        imgui.text("Roban Kinematic Playback")
        imgui.text("State playback only; no dynamic tracking")
        changed, selected = imgui.combo("Scenario", state["selected"], labels)
        if changed:
            state["selected"], state["reset"] = int(selected), True
        if imgui.button("Resume" if state["paused"] else "Pause"):
            state["paused"] = not state["paused"]
            state["clock_reset"] = True
        imgui.same_line()
        if imgui.button("Reset / Replay"):
            state["reset"] = True
        if state["paused"] and imgui.button("Next reference frame"):
            state["single_step"] = True
        changed, value = imgui.slider_float(
            "Playback speed", state["speed"], 0.1, max(4.0, speed), "%.2fx"
        )
        if changed:
            state["speed"] = float(value)
            state["clock_reset"] = True
        reference = loaded[state["selected"]]
        frame = min(state["frame"], len(reference.time) - 1)
        imgui.text(
            f"{labels[state['selected']]}  t={reference.time[frame]:.2f}s / "
            f"{reference.time[-1]:.2f}s  frame={frame + 1}/{len(reference.time)}"
        )
        if frame == len(reference.time) - 1:
            imgui.text("Reference complete. Select Reset / Replay to restart.")
        if imgui.button("Close playback"):
            state["exit"] = True
            visualizer.request_close()

    # 已检查本机 newton_visualizer.py 的 callback(imgui) 签名和 panel 插槽。
    visualizer.register_ui_callback(controls, position="panel")
    deadline = time.perf_counter() + 0.02 / speed
    try:
        while sim.is_running() and not state["exit"]:
            reference = loaded[state["selected"]]
            now = time.perf_counter()
            if state["reset"]:
                state["frame"] = 0
                state["paused"] = False
                state["reset"] = False
                state["single_step"] = False
                simulation.initialize(reference.sample(reference.time[0]))
                deadline = now + 0.02 / state["speed"]
            if state["clock_reset"]:
                deadline = now + 0.02 / state["speed"]
                state["clock_reset"] = False
            advance = state["single_step"] or (not state["paused"] and now >= deadline)
            if advance:
                state["single_step"] = False
                if state["frame"] < len(reference.time) - 1:
                    state["frame"] += 1
                    sample = reference.sample(reference.time[state["frame"]])
                    simulation.write_root(sample)
                    simulation.write_joints(sample)
                    simulation.forward()
                if state["frame"] == len(reference.time) - 1:
                    state["paused"] = True
                # 不按墙钟跳到后面的索引；渲染落后时宁可放慢，也不略过参考帧。
                deadline = now + 0.02 / state["speed"]
            # 暂停时仍泵送渲染事件，否则 Resume、场景选择和关闭按钮无法响应。
            simulation.render()
            time.sleep(0.001)
    finally:
        state["active"] = False
    return {
        "scenario": str(labels[state["selected"]]),
        "last_frame": int(state["frame"]),
        "completed": state["frame"] == len(loaded[state["selected"]].time) - 1,
    }
