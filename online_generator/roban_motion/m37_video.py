"""使用原 Roban 网格导出九条参考、源片段和十宫格 MP4。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from roban_newton_validation.media import VideoWriter

from .footstep import quaternion_yaw
from .reference import MotionReference
from .robot import RobanModel


CASES = (
    ("source", "SOURCE", "Source motion"),
    ("forward/F1", "F1", "Forward walking"), ("forward/F2", "F2", "Forward walking"),
    ("forward/F3", "F3", "Forward walking"), ("turning/T1", "T1", "Walking turn"),
    ("turning/T2", "T2", "Walking turn"), ("turning/T3", "T3", "Walking turn"),
    ("spin/S1", "S1", "Near-in-place turn"), ("spin/S2", "S2", "Near-in-place turn"),
    ("spin/S3", "S3", "Near-in-place turn"),
)
FPS = 25
WIDTH, HEIGHT, SCENE_HEIGHT = 720, 760, 544
GRID_WIDTH, GRID_HEIGHT = 1920, 960
TILE_WIDTH, TILE_HEIGHT = 380, 402
AUDIT_SIZE = (960, 960)
AUDIT_SCENE = (610, 668)
AUDIT_GRID = (2560, 1116)
AUDIT_TILE = (504, 504)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG = (15, 23, 34)
WHITE = (242, 247, 251)
MUTED = (175, 194, 211)
TEAL = (98, 223, 199)
AMBER = (250, 193, 114)
RED = (255, 132, 125)
FOOT_COLORS = (TEAL, AMBER)


@dataclass(frozen=True)
class VideoStep:
    side: int
    lift: int
    touchdown: int
    goal: np.ndarray | None
    forward_m: float
    swing_m: float


@dataclass(frozen=True)
class FootstepOverlay:
    feet: np.ndarray
    steps: tuple[VideoStep, ...]


@dataclass(frozen=True)
class Track:
    directory: Path
    case_id: str
    title: str
    parameters: dict
    time: np.ndarray
    root: np.ndarray
    quaternion: np.ndarray
    joints: np.ndarray
    contacts: np.ndarray
    masks: dict[str, np.ndarray]
    preview_index: int
    overlay: FootstepOverlay | None = None

    @property
    def source(self):
        return self.case_id == "SOURCE"

    @property
    def duration(self):
        return float(self.time[-1]-self.time[0])

    @property
    def frame_count(self):
        return int(np.ceil(self.duration*FPS-1e-8))+1


def _load_footstep_overlay(directory, reference, metadata, is_source):
    """使用独立 FK 的足底位置；源参考的足位姿已由原 MJCF 重算。"""
    if is_source:
        feet = np.stack((reference.left_foot_position, reference.right_foot_position), axis=1)
        events = metadata["events"]
        heading = np.unwrap(quaternion_yaw(reference.root_quaternion))
    else:
        feet = np.asarray(reference.diagnostics["independent_foot_position"])
        events = json.loads((directory/"footsteps.json").read_text())
        with np.load(directory/"foot_trajectory.npz", allow_pickle=False) as trajectory:
            heading = trajectory["heading_yaw_rad"]
    dt = float(reference.time[1]-reference.time[0])
    steps = []
    previous = 0
    for event in events:
        side = int(event["foot"] == "right")
        lift = int(round((event["lift_off_s" if is_source else "lift_off_time_s"]-reference.time[0])/dt))
        touchdown = int(round((event["touchdown_s" if is_source else "touchdown_time_s"]-reference.time[0])/dt))
        yaw = (heading[previous]+heading[touchdown])/2
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        land = feet[touchdown, side, :2]
        distance = float((land-feet[touchdown, 1-side, :2]) @ forward)
        swing = float(np.linalg.norm(land-feet[lift, side, :2]))
        goal = None if is_source else np.asarray(event["position_m"][:2])
        steps.append(VideoStep(side, lift, touchdown, goal, distance, swing))
        previous = touchdown
    return FootstepOverlay(feet, tuple(steps))


def _load_tracks(output, robot, footstep_audit=False):
    """读回实际参考、具名关节及三层验收掩码，单独读取原始先验。"""
    tracks = []
    for relative, case, title in CASES:
        directory = output/relative
        is_source = case == "SOURCE"
        file = directory/("source.npz" if is_source else "reference.npz")
        reference = MotionReference.load(file, allow_failures=True)
        data = reference.diagnostics
        metadata = json.loads((directory/("metadata.json" if is_source else "config.json")).read_text())
        parameters = {key: float(metadata[key]) for key in ("step_length_m", "step_frequency_hz", "yaw_rate_rad_s")}
        if not is_source:
            for key in ("step_width_m", "swing_ratio", "swing_clearance_m", "duration_s", "number_of_steps"):
                if key in metadata:
                    parameters[key] = metadata[key]
        if is_source:
            title = str(metadata["clip_id"])
        order = [list(reference.metadata["joint_names"]).index(name) for name in robot.joint_names]
        contacts = np.column_stack((reference.left_contact, reference.right_contact)).astype(bool)
        foot_z = np.column_stack((reference.left_foot_position[:, 2], reference.right_foot_position[:, 2]))
        swing_z = np.where(contacts | ~np.isfinite(foot_z), -np.inf, foot_z)
        preview = int(np.unravel_index(swing_z.argmax(), swing_z.shape)[0])
        masks = {} if is_source else {key: np.asarray(data[key], dtype=bool) for key in
                                     ("kinematic_valid", "optimization_converged", "dynamics_feasible", "ik_success")}
        if any(mask.shape != reference.time.shape for mask in masks.values()):
            raise ValueError(f"{case} 验收掩码与轨迹时间不匹配")
        overlay = _load_footstep_overlay(directory, reference, metadata, is_source) if footstep_audit else None
        tracks.append(Track(directory, case, title, parameters, reference.time, reference.root_position,
                            reference.root_quaternion, reference.joint_position[:, order], contacts, masks, preview, overlay))
    return tracks


class _Scene:
    """在同尺度、同方向的固定相机下回放原模型，保留地面参照。"""

    def __init__(self, robot, azimuth, center, size=(WIDTH, SCENE_HEIGHT), *, model=None):
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(
            str(robot.asset_root/robot.settings["scene"]))
        model = self.model
        model.geom_group[(model.geom_bodyid != 0) & (model.geom_group != 1)] = 2
        model.vis.quality.offsamples = 0
        model.vis.global_.offwidth, model.vis.global_.offheight = size
        model.mat_reflectance[:] = 0.
        model.vis.headlight.ambient[:] = .44
        model.vis.headlight.diffuse[:] = .67
        for index in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
            name = model.mesh(int(model.geom_dataid[index])).name
            rgba = (.44, .83, .78, 1.) if name.startswith("l_foot") else (.88, .71, .48, 1.) if name.startswith("r_foot") else (.82, .88, .94, 1.)
            model.geom_rgba[index] = rgba
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[:2] = 1
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 2.25, -16., azimuth
        self.camera.lookat[:] = [*center, .58]
        self.data = mujoco.MjData(model)
        self.addresses = [model.jnt_qposadr[model.joint(name).id] for name in robot.joint_names]
        self.renderer = mujoco.Renderer(model, height=size[1], width=size[0])

    def draw(self, root, quat, joints):
        self.data.qpos[:3], self.data.qpos[3:7], self.data.qpos[self.addresses] = root, quat, joints
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.option)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return Image.fromarray(self.renderer.render())


class _FootstepCard:
    """逐帧展示实际足底位置、触地记录与 Root 姿态，主画面保留原始网格。"""

    def __init__(self, track):
        self.track = track
        self.overlay = track.overlay
        self.backdrop = Image.new("RGB", AUDIT_SIZE, BG)
        self.caption = ImageFont.truetype(FONT, 25)
        self.normal = ImageFont.truetype(FONT, 29)
        self.bold = ImageFont.truetype(BOLD, 29)
        self.title = ImageFont.truetype(BOLD, 48)
        self.small = ImageFont.truetype(FONT, 22)
        pen = ImageDraw.Draw(self.backdrop)
        pen.text((25, 15), "ROBAN  /  M3.7.1", font=self.caption, fill=TEAL)
        if track.source:
            pen.text((935, 15), "MOTION LIBRARY · FORWARD", font=self.caption, fill=MUTED, anchor="ra")
        pen.text((25, 48), f"{track.case_id}  /  {track.title}", font=self.title, fill=WHITE)
        p = track.parameters
        step_label = "Source step" if track.source else "Step command"
        yaw_rate = p["yaw_rate_rad_s"] if abs(p["yaw_rate_rad_s"]) >= .005 else 0.
        pen.text((25, 115), f"{step_label} {p['step_length_m']:.3f} m   |   {p['step_frequency_hz']:.2f} Hz   |   Yaw {yaw_rate:+.2f} rad/s",
                 font=self.normal, fill=MUTED)
        bounds = np.vstack((self.overlay.feet[:, :, :2].reshape(-1, 2), track.root[:, :2]))
        bounds = bounds[np.isfinite(bounds).all(axis=1)]
        self.center = (bounds.min(axis=0)+bounds.max(axis=0))/2
        self.scale = 240.0
        self.map_center = np.array([783., 375.])
        pen.rounded_rectangle((625, 165, 940, 564), radius=14, fill=(22, 35, 49))
        pen.text((642, 180), "Top view · FK", font=self.bold, fill=WHITE)
        pen.text((644, 217), "World +X →   +Y ↑", font=self.small, fill=MUTED)
        pen.rectangle((639, 252, 926, 492), outline=(50, 68, 88), width=2)
        # 所有面板使用相同米制比例，左脚和右脚沿用实体网格的颜色。
        for axis in range(2):
            lo = self.center[axis]-.48
            first = np.ceil(lo/.10)*.10
            for value in np.arange(first, lo+.96, .10):
                world = self.center.copy()
                world[axis] = value
                x, y = self._project(world)
                points = ((x, 252), (x, 492)) if axis == 0 else ((639, y), (926, y))
                pen.line(points, fill=(45, 62, 79), width=1)
        pen.line(((644, 513), (644+.2*self.scale, 513)), width=3, fill=MUTED)
        pen.text((702, 501), "20 cm", font=self.small, fill=MUTED)
        pen.text((644, 532), "L", font=self.caption, fill=TEAL)
        pen.text((676, 532), "R", font=self.caption, fill=AMBER)
        pen.text((716, 532), "○ landing  □ goal" if not track.source else "○ landing",
                 font=self.small, fill=MUTED)
        self.root_euler = np.full((len(track.time), 3), np.nan)
        good = np.isfinite(track.quaternion).all(axis=1)
        self.root_euler[good] = Rotation.from_quat(track.quaternion[good], scalar_first=True).as_euler("xyz", degrees=True)

    def _project(self, world):
        return tuple(self.map_center+self.scale*(world-self.center)*np.array([1., -1.]))

    def _draw_map(self, pen, index, actual, step):
        if step is not None and step.goal is not None:
            x, y = self._project(step.goal)
            pen.rectangle((x-13, y-13, x+13, y+13), outline=FOOT_COLORS[step.side], width=2)
        for event in self.overlay.steps:
            if index < event.touchdown:
                break
            point = self.overlay.feet[event.touchdown, event.side, :2]
            if np.isfinite(point).all():
                x, y = self._project(point)
                pen.ellipse((x-10, y-10, x+10, y+10), outline=FOOT_COLORS[event.side], width=3)
        if step is not None:
            trail = self.overlay.feet[step.lift:min(actual, step.touchdown)+1, step.side, :2]
            points = [self._project(point) for point in trail if np.isfinite(point).all()]
            if len(points) > 1:
                pen.line(points, fill=FOOT_COLORS[step.side], width=2)
        yaw = np.deg2rad(self.root_euler[actual, 2])
        root = self.track.root[actual, :2]
        xy = np.asarray(self._project(root))
        direction = np.array([np.cos(yaw), -np.sin(yaw)])
        normal = np.array([-direction[1], direction[0]])
        tip = xy+31*direction
        pen.line((tuple(xy), tuple(tip)), fill=WHITE, width=3)
        pen.polygon((tuple(tip), tuple(tip-10*direction+5*normal), tuple(tip-10*direction-5*normal)), fill=WHITE)
        for side, point in enumerate(self.overlay.feet[actual, :, :2]):
            if np.isfinite(point).all():
                x, y = self._project(point)
                color = FOOT_COLORS[side]
                pen.ellipse((x-6, y-6, x+6, y+6), fill=color, outline=BG, width=1)
                point_label = "L" if side == 0 else "R"
                pen.text((x+9, y-20 if side == 0 else y+2), point_label, font=self.small, fill=color,
                         stroke_width=2, stroke_fill=BG)

    def draw(self, scene, index, actual):
        track = self.track
        image = self.backdrop.copy()
        image.paste(scene.draw(track.root[actual], track.quaternion[actual], track.joints[actual]), (0, 162))
        pen = ImageDraw.Draw(image)
        step_index = sum(index >= step.lift for step in self.overlay.steps)-1
        step = self.overlay.steps[step_index] if step_index >= 0 else None
        self._draw_map(pen, index, actual, step)
        if step is None:
            pen.text((642, 592), "INITIAL STANCE", font=self.bold, fill=WHITE)
        else:
            side = "L" if step.side == 0 else "R"
            stage = "STARTUP" if step_index == 0 else "GAIT"
            if step_index == len(self.overlay.steps)-1 and index >= step.touchdown:
                stage = "SETTLE"
            pen.text((642, 590), f"{stage} · step {step_index+1}", font=self.bold, fill=WHITE)
            phase = "Swing" if index < step.touchdown else "Touchdown"
            pen.text((642, 626), f"{phase} {side}", font=self.caption, fill=FOOT_COLORS[step.side])
            if np.isfinite(step.forward_m):
                pen.text((642, 664), f"Step fwd   {step.forward_m*100:+.1f} cm", font=self.caption, fill=WHITE)
            if np.isfinite(step.swing_m):
                pen.text((642, 697), f"Swing XY   {step.swing_m*100:.1f} cm", font=self.caption, fill=WHITE)
        roll, pitch, yaw = self.root_euler[actual]
        pen.text((642, 762), "Root roll / pitch / yaw", font=self.small, fill=MUTED)
        pen.text((642, 793), f"{roll:+.1f}° / {pitch:+.1f}° / {yaw:+.1f}°", font=self.caption, fill=WHITE)
        elapsed = track.time[index]-track.time[0]
        support = "+".join(side for side, flag in zip("LR", track.contacts[index]) if flag) or "—"
        pen.text((25, 855), f"{elapsed:.2f} / {track.duration:.2f} s  |  Support {support}", font=self.caption, fill=WHITE)
        if not track.source:
            fields = zip(("KIN", "SQP", "FORCE"), ("kinematic_valid", "optimization_converged", "dynamics_feasible"))
            for x, (label, key) in zip((526, 689, 935), fields):
                passed = track.masks[key][index]
                pen.text((x, 855), f"{label} {'OK' if passed else 'FAIL'}", font=self.caption,
                         fill=TEAL if passed else AMBER if label == "FORCE" else RED, anchor="ra")
            if index != actual or not track.masks["ik_success"][index]:
                pen.text((25, 895), "Fallback pose" if index != actual else "Diagnostic candidate",
                         font=self.caption, fill=RED)
        pen.line((25, 938, 935, 938), fill=(60, 79, 97), width=4)
        pen.line((25, 938, 25+910*elapsed/track.duration, 938), fill=TEAL, width=4)
        return image


def _render_track(track, azimuth):
    """按源秒表选择最近 50 Hz 节点，以 25 FPS 输出，输入构型不会被插值。"""
    destination, preview = track.directory/"video.mp4", track.directory/"preview.png"
    audit = track.overlay is not None
    width, height = AUDIT_SIZE if audit else (WIDTH, HEIGHT)
    if destination.is_file() and (audit or preview.is_file()):
        _check_video(destination, width, height, track.frame_count)
        return track.case_id
    robot = RobanModel()
    trajectories = (track.root, track.quaternion, track.joints)
    valid = np.logical_and.reduce([np.isfinite(item).all(axis=1) for item in trajectories])
    if not valid.any():
        raise ValueError(f"{track.case_id} 没有可渲染的有限构型")
    pose_indices = np.maximum.accumulate(np.where(valid, np.arange(len(valid)), -1))
    pose_indices[pose_indices < 0] = np.flatnonzero(valid)[0]
    roots = track.root[valid, :2]
    center = (roots.min(axis=0)+roots.max(axis=0))/2
    scene = _Scene(robot, azimuth, center, AUDIT_SCENE if audit else (WIDTH, SCENE_HEIGHT))
    audit_card = _FootstepCard(track) if audit else None
    regular = ImageFont.truetype(FONT, 24)
    small = ImageFont.truetype(FONT, 21)
    bold = ImageFont.truetype(BOLD, 41)
    backdrop = Image.new("RGB", (WIDTH, HEIGHT), BG)
    pen = ImageDraw.Draw(backdrop)
    pen.text((22, 15), "ROBAN  /  M3.7", fill=TEAL, font=small)
    if not track.source and not track.masks["ik_success"].all():
        pen.text((698, 15), "DIAGNOSTIC CLIP", fill=RED, font=small, anchor="ra")
    pen.text((22, 46), f"{track.case_id}  /  {track.title}", fill=WHITE, font=bold)
    p = track.parameters
    pen.text((22, 104), f"Step {p['step_length_m']:.3f} m  |  {p['step_frequency_hz']:.2f} Hz  |  Yaw {p['yaw_rate_rad_s']:+.2f} rad/s",
             fill=MUTED, font=regular)

    def frame(index):
        actual = pose_indices[index]
        if audit_card is not None:
            return audit_card.draw(scene, index, actual)
        result = backdrop.copy()
        result.paste(scene.draw(*(item[actual] for item in trajectories)), (0, 141))
        captions = ImageDraw.Draw(result)
        phase = "L+R" if track.contacts[index].all() else "L" if track.contacts[index, 0] else "R"
        captions.text((22, 697), f"{track.time[index]-track.time[0]:.2f} / {track.duration:.2f} s   |   Support {phase}",
                      fill=MUTED, font=small)
        if track.source:
            captions.text((698, 697), "Source prior", fill=TEAL, font=small, anchor="ra")
        else:
            fields = zip(("KIN", "SQP", "FORCE"), ("kinematic_valid", "optimization_converged", "dynamics_feasible"))
            for x, (label, key) in zip((435, 533, 698), fields):
                passed = bool(track.masks[key][index])
                captions.text((x, 697), f"{label} {'OK' if passed else 'FAIL'}", font=small,
                              fill=TEAL if passed else RED if label != "FORCE" else AMBER, anchor="ra")
            if not valid[index] or not track.masks["ik_success"][index]:
                captions.text((22, 648), "Diagnostic candidate" if valid[index] else "Pose unavailable",
                              fill=RED, font=regular, stroke_width=2, stroke_fill=BG)
        progress = (track.time[index]-track.time[0])/track.duration
        captions.line((22, 742, 698, 742), fill=(60, 79, 97), width=4)
        captions.line((22, 742, 22+676*progress, 742), fill=TEAL, width=4)
        return result

    dt = float(track.time[1]-track.time[0])
    elapsed = np.minimum(np.arange(track.frame_count)/FPS, track.duration)
    indices = np.clip(np.rint(elapsed/dt).astype(int), 0, len(track.time)-1)
    try:
        with TemporaryDirectory(prefix=".render_", dir=track.directory) as tmp:
            work = Path(tmp)
            if not destination.is_file():
                with VideoWriter(work/"video.mp4", width, height, FPS) as writer:
                    for index in indices:
                        writer.write(np.asarray(frame(index)))
                _check_video(work/"video.mp4", width, height, track.frame_count)
                (work/"video.mp4").replace(destination)
            if not audit and not preview.is_file():
                frame(track.preview_index).save(work/"preview.png")
                (work/"preview.png").replace(preview)
    finally:
        scene.renderer.close()
    return track.case_id


def _check_video(path, width, height, frame_count):
    """只读取编码、尺寸与帧数，不添加内容哈希或伴随文件。"""
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_frames", "-of", "json", str(path),
    ])
    track, = json.loads(result)["streams"]
    actual = track["codec_name"], track["width"], track["height"], track["r_frame_rate"], int(track["nb_frames"])
    if actual != ("h264", width, height, f"{FPS}/1", frame_count):
        raise ValueError(f"视频格式或长度与约定不符：{path} {actual}")


def _write_grid(output, tracks, footstep_audit=False):
    """从独立 MP4 拼接，沿真实播放时间同步，结束后保留最后一帧与原验收状态。"""
    folder = output/"grids"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder/("m3_7_1_all_references_grid.mp4" if footstep_audit else "m3_7_all_references_grid.mp4")
    width, height = AUDIT_GRID if footstep_audit else (GRID_WIDTH, GRID_HEIGHT)
    tile_width, tile_height = AUDIT_TILE if footstep_audit else (TILE_WIDTH, TILE_HEIGHT)
    column_stride, row_stride = (510, 510) if footstep_audit else (384, 413)
    pad_x, pad_y = (8, 63) if footstep_audit else (2, 83)
    count = max(track.frame_count for track in tracks)
    filters, positions = [], []
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-filter_complex_threads", "2"]
    for i, track in enumerate(tracks):
        command.extend(("-threads", "1", "-i", str(track.directory/"video.mp4")))
        remaining = count-track.frame_count
        sample = f"[{i}:v]scale={tile_width}:{tile_height},setsar=1,tpad=stop_mode=clone:stop={remaining}"
        if remaining:
            ended_y = 470 if footstep_audit else 333
            sample += (f",drawtext=fontfile={BOLD}:text=ENDED:x=w-tw-12:y={ended_y}:fontsize=17"
                       f":fontcolor=white:box=1:boxcolor=0x0f1722@0.95:boxborderw=5:enable='gte(n,{track.frame_count})'")
        filters.append(f"{sample}[v{i}]")
        positions.append(f"{i % 5*column_stride}_{i // 5*row_stride}")
    montage = f"xstack=inputs={len(tracks)}:layout={'|'.join(positions)}:fill=0x0f1722"
    title = "M3.7.1   FOOTSTEP SYMMETRY" if footstep_audit else "M3.7   INDEPENDENT FOOT PLANNING"
    head = f"drawtext=fontfile={BOLD}:text='ROBAN  /  {title}':x=14:y={16 if footstep_audit else 20}:fontsize=31:fontcolor=0xf2f7fb"
    footer = ("1x time  |  teal L  /  amber R  |  white arrow Root yaw  |  Step fwd opposite feet  /  Swing XY same foot"
              if footstep_audit else
              "1x original time  |  same camera scale  |  KIN geometry  /  SQP optimization  /  FORCE prescribed-motion QP")
    tail = f"drawtext=fontfile={FONT}:text='{footer}':x=14:y={height-(27 if footstep_audit else 43)}:fontsize=20:fontcolor=0xafc2d3"
    panels = "".join(f"[v{i}]" for i in range(len(tracks)))
    filters.append(f"{panels}{montage},pad={width}:{height}:{pad_x}:{pad_y}:0x0f1722,{head},{tail}[out]")
    if not file.is_file():
        with TemporaryDirectory(prefix=".grid_", dir=folder) as tmp:
            render = Path(tmp)/file.name
            command.extend(("-filter_complex", ";".join(filters), "-map", "[out]", "-an",
                            "-frames:v", str(count), "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p",
                            "-preset", "fast", "-crf", "20", "-movflags", "+faststart", str(render)))
            subprocess.run(command, check=True)
            _check_video(render, width, height, count)
            render.replace(file)
    _check_video(file, width, height, count)
    if footstep_audit:
        return file
    manifest = dict(
        grid_video=file.name, layout=dict(columns=5, rows=2, order="row_major"), resolution=[GRID_WIDTH, GRID_HEIGHT],
        fps=FPS, frames=count, alignment="wall_clock_1x_nearest_source_sample", tail="freeze_last_frame_mark_ENDED",
        camera=dict(distance_m=2.25, elevation_deg=-16, view="fixed_source_heading_centered_on_each_path"),
        panels=[dict(case_id=track.case_id, motion=track.title, row=i//5+1, column=i%5+1,
                     video=str((track.directory/"video.mp4").relative_to(output)),
                     parameters=track.parameters, source_duration_s=track.duration, video_frames=track.frame_count,
                     validation=({"kind": "source_motion_prior"} if track.source else
                                 {"frames": len(track.time), **{f"{k}_frames": int(v.sum()) for k, v in track.masks.items()},
                                  "formal_reference_valid": bool(track.masks["ik_success"].all())}))
                for i, track in enumerate(tracks)],
    )
    (folder/"grid_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    return file


def render_suite(output, workers=3, *, footstep_audit=False):
    """导出所有独立场景和 5×2 总览；M3.7 默认模式同时保留单帧预览。"""
    output = Path(output)
    if workers < 1:
        raise ValueError("渲染进程数须为正")
    robot = RobanModel()
    tracks = _load_tracks(output, robot, footstep_audit)
    azimuth = 132. + float(np.rad2deg(quaternion_yaw(tracks[0].quaternion[0])))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for completed in pool.map(_render_track, tracks, [azimuth]*len(tracks)):
            print(f"视频通过检查 {completed}", flush=True)
    file = _write_grid(output, tracks, footstep_audit)
    print(file, flush=True)
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--footstep-audit", action="store_true", help="使用 M3.7.1 的足步诊断画面与十宫格")
    args = parser.parse_args()
    output = args.output or Path("outputs/m3_7_1" if args.footstep_audit else "outputs/m3_7")
    render_suite(output, args.workers, footstep_audit=args.footstep_audit)


if __name__ == "__main__":
    main()
