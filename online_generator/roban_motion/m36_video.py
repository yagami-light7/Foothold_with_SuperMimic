"""以原 Roban 视觉网格回放源片段、M3.5 和 M3.6。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .footstep import quaternion_yaw
from .reference import MotionReference
from .robot import RobanModel
from roban_newton_validation.media import VideoWriter


CASES = {"E0": "Standing", "E3": "Forward walking", "E4": "Backward walking",
         "E5": "Turn in place left", "E5R": "Turn in place right", "E6": "Walking turn"}
VIEW_WIDTH, VIEW_HEIGHT = 406, 495
FPS = 25


def render_comparison(output, robot, baseline_dir=Path("outputs/m3_5/full_body")):
    """在同一画面播三种动作，M3.5 按相对片段进度显示。"""
    output = Path(output)
    destination = output/"motion_comparison.mp4"
    if destination.is_file():
        return
    clips = []
    for label in CASES:
        body = output/"full_body"/f"{label}_preview_preserve.npz"
        historical = baseline_dir/f"{label}.npz"
        if body.is_file() and historical.is_file():
            clips.append((label, MotionReference.load(body, allow_failures=True), MotionReference.load(historical)))
    if not clips:
        raise ValueError("需要至少一条包含源、M3.5 和 M3.6 的全身参考")

    model = mujoco.MjModel.from_xml_path(str(robot.asset_root/robot.settings["scene"]))
    model.geom_group[(model.geom_bodyid != 0) & (model.geom_group != 1)] = 2
    model.vis.quality.offsamples = 0
    model.vis.global_.offwidth, model.vis.global_.offheight = VIEW_WIDTH, VIEW_HEIGHT
    model.mat_reflectance[:] = 0.
    model.vis.headlight.ambient[:] = .44
    model.vis.headlight.diffuse[:] = .67
    for index in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
        mesh = model.mesh(int(model.geom_dataid[index])).name
        rgba = (.44, .83, .78, 1.) if mesh.startswith("l_foot") else (.88, .71, .48, 1.) if mesh.startswith("r_foot") else (.82, .88, .94, 1.)
        model.geom_rgba[index] = rgba
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[:2] = 1
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation = 2.23, -14
    data = mujoco.MjData(model)
    addresses = [model.jnt_qposadr[model.joint(name).id] for name in robot.joint_names]

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title = ImageFont.truetype(font_path, 32)
    text = ImageFont.truetype(font_path, 17)
    bg, mute, bright = (15, 23, 34), (165, 182, 199), (243, 248, 252)
    panels = (23, 437, 851)
    partial = destination.with_name(".motion_comparison.partial.mp4")
    try:
        with (mujoco.Renderer(model, height=VIEW_HEIGHT, width=VIEW_WIDTH) as renderer,
              VideoWriter(partial, 1280, 720, FPS) as writer):
            def draw_pose(root, quat, joints, azimuth):
                data.qpos[:3], data.qpos[3:7], data.qpos[addresses] = root, quat, joints
                mujoco.mj_kinematics(model, data)
                camera.azimuth = azimuth
                camera.lookat[:] = [*root[:2], .58]
                renderer.update_scene(data, camera=camera, scene_option=option)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                return Image.fromarray(renderer.render())

            for label, ref, baseline in clips:
                d = ref.diagnostics
                order = [list(baseline.metadata["joint_names"]).index(name) for name in robot.joint_names]
                tracks = ((d["source_root_position"], d["source_root_quaternion"], d["posture_prior"]),
                          (baseline.root_position, baseline.root_quaternion, baseline.joint_position[:, order]),
                          (ref.root_position, ref.root_quaternion, ref.joint_position))
                # 相机仅跟随位置，保持各轨迹起始视角，便于观察真实转身。
                azimuths = [135 + np.rad2deg(quaternion_yaw(track[1][0])) for track in tracks]
                base = Image.new("RGB", (1280, 720), bg)
                pen = ImageDraw.Draw(base)
                pen.text((23, 18), "ROBAN  /  M3.6  MOTION PRIOR", fill=(80, 222, 203), font=text)
                pen.text((23, 45), f"{label}   {CASES[label]}", fill=bright, font=title)
                names = (f"Source  /  {ref.metadata['source_clip_id']}", "M3.5  /  LIPM + SQP",
                         "M3.6  /  Preserved upper body")
                for x, name in zip(panels, names):
                    pen.text((x, 112), name, fill=bright, font=text)
                pen.text((23, 690), "Original Roban meshes   |   Kinematic replay   |   M3.5 shown at equal clip progress",
                         fill=mute, font=text)
                count = round((ref.time[-1]-ref.time[0])*FPS)+1
                for index in range(count):
                    progress = index/max(1, count-1)
                    i, j = round(progress*(len(ref.time)-1)), round(progress*(len(baseline.time)-1))
                    frame = base.copy()
                    for x, track, row, azimuth in zip(panels, tracks, (i, j, i), azimuths):
                        frame.paste(draw_pose(*(item[row] for item in track), azimuth), (x, 142))
                    pen = ImageDraw.Draw(frame)
                    pen.text((1256, 58), f"{ref.time[i]:.2f} / {ref.time[-1]:.2f} s", fill=mute, font=text, anchor="ra")
                    labels = tuple("L+R" if a and b else "L" if a else "R" if b else "none" for a, b in
                                   ((ref.left_contact[i], ref.right_contact[i]),
                                    (baseline.left_contact[j], baseline.right_contact[j]),
                                    (ref.left_contact[i], ref.right_contact[i])))
                    for x, phase in zip(panels, labels):
                        pen.text((x, 648), f"Planned support  {phase}", fill=mute, font=text)
                    if not d["reference_success"][i]:
                        pen.text((1256, 648), "Diagnostic candidate", fill=(255, 126, 112), font=text, anchor="ra")
                    pen.line((23, 680, 1257, 680), fill=(61, 76, 93), width=4)
                    pen.line((23, 680, 23+1234*progress, 680), fill=(80, 222, 203), width=4)
                    writer.write(np.asarray(frame))
                print(f"视频 {label} {count} 帧", flush=True)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/m3_6"))
    args = parser.parse_args()
    render_comparison(args.output, RobanModel())


if __name__ == "__main__":
    main()
