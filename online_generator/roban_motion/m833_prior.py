"""在已发布的 50 Hz 全身参考上对照两套先验，渲染不参与训练。"""

import mujoco
import numpy as np
import torch
from scipy.interpolate import PPoly
from scipy.spatial.transform import Rotation

from supermimic.roban import JOINT_NAMES, MODEL_ROOT
from .m3_11 import PROJECT, setup
from .m82_runtime import ProceduralMotionGenerator, configuration
from .m82_sampler import GaitCommandSpec
from .m82_validation import load_cfg, write_csv, _evaluate_track_kinematics
from .robot import RobanModel

CFG = PROJECT / "configs/roban/m8_3_3_dense.json"
OUT = PROJECT / "outputs/m8_3_3"
SCENES = {
    "标准直走": GaitCommandSpec("flat_straight", .17, 1.),
    "小步慢走": GaitCommandSpec("variable_gait", .15, .60),
    "大步快走": GaitCommandSpec("variable_gait", .25, 1.),
    "左转": GaitCommandSpec("turn_left", .18, .85, .15),
    "连续上行": GaitCommandSpec("continuous_up", .18, .8, 0., (.02, .035)),
    "连续下行": GaitCommandSpec("continuous_down", .18, .8, 0., (-.035, -.02)),
    "随机三维": GaitCommandSpec("random_height", .19, .8, .06, (-.04, .04), 5.),
    "动态改令": GaitCommandSpec("flat_straight", .18, .85),
}


def check_asset():
    with np.load(PROJECT / load_cfg(CFG)["prior"]) as a, np.load(PROJECT / configuration()["prior"]) as old:
        assert list(a["joint_names"]) == JOINT_NAMES and a["joint_position"].shape == (101, 21)
        assert a["arm_source_fps"] == 50
        np.testing.assert_allclose(np.diff(a["source_time"]), .02)
        np.testing.assert_allclose(np.linalg.norm(a["root_local_quaternion"], axis=-1), 1.)
        assert np.min(a["root_local_quaternion"][:, 0]) > .9
        for k in ("event_phase", "phase", "standing_joint_position", "root_local_quaternion",
                  "root_local_xy", "root_height", "standing_foot_position", "standing_foot_quaternion"):
            np.testing.assert_array_equal(a[k], old[k])
        np.testing.assert_array_equal(a["joint_position"][:, :13], old["joint_position"][:, :13])
        spline = PPoly(a["spline_coefficients"], a["phase"])
        np.testing.assert_allclose(spline.derivative().c, a["derivative_coefficients"], atol=1e-10)
        for order in range(3):
            np.testing.assert_allclose(spline(0., order), spline(2*np.pi, order), atol=1e-8)


def generate(prior):
    rng = np.random.default_rng(833)
    pmg = ProceduralMotionGenerator(setup()[2], len(SCENES), load_cfg() | {"prior": prior},
                                    device="cpu", use_cuda_graphs=False)
    g = pmg.generator
    pmg.reset_envs(g.envs, list(SCENES.values()), rng)
    rec = []
    for t in range(320):
        if t == 110:
            ids = g.envs[-1:]
            frames = g.ring.head[ids, None] + torch.arange(g.protect + 1)
            before = g.ring.frames.read(ids, frames).joint_position.clone()
            pmg.replan_envs(ids, [GaitCommandSpec("random_height", .18, .8, -.1, (-.02, .02), 5.)], rng)
            assert torch.equal(before, g.ring.frames.read(ids, frames).joint_position)
        assert not g.motion_failure.any() and (g.ring.head == t).all(), (t, g.failures())
        fr = g.ring.frames.read(g.envs, g.ring.head)
        ft = g.feet_history.read(g.envs, g.ring.head)
        q = g.trajectory.read(g.envs, g.ring.head).solution
        clearance = g.terrain_geometry.clearance(g.fk.configuration(q), g.envs)[0].amin(-1)
        names = ("center_x", "center_y", "top_z", "bottom_z", "radius", "active", "state")
        row = dict(root_position=fr.root_position, root_quaternion=fr.root_orientation,
                   joint_position=fr.joint_position, sole_position=fr.foot_position,
                   sole_quaternion=fr.foot_orientation, target_position=ft.sole,
                   target_quaternion=ft.sole_q, contact=ft.contacts, clearance=clearance,
                   pool=torch.stack([getattr(pmg.pool, k) for k in names], dim=1))
        rec.append({k: v.numpy().copy() for k, v in row.items()})
        if t < 319:
            pmg.step(torch.ones_like(g.envs, dtype=torch.bool))
    return [{k: np.stack([r[k][i] for r in rec]) for k in rec[0]} for i in range(len(SCENES))]


def coordination(robot, track):
    """按身体航向投影双腕、双足，排除世界系整体前移造成的伪正相关。"""
    data = mujoco.MjData(robot.mj)
    hands = [robot.mj.body(s + "_handball").id for s in "lr"]
    wrist = []
    q = track["joint_position"]
    for i, row in enumerate(q):
        data.qpos[:3] = track["root_position"][i]
        data.qpos[3:7] = track["root_quaternion"][i]
        data.qpos[robot.qpos_indices] = row
        mujoco.mj_kinematics(robot.mj, data)
        wrist.append(data.xpos[hands].copy())
    r = Rotation.from_quat(track["root_quaternion"][:, [1, 2, 3, 0]]).as_matrix()
    axis = r[:, :, 0].copy()
    axis[:, 2] = 0
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    w, f = [np.einsum("tki,ti->tk", x-track["root_position"][:, None], axis)
            for x in (np.asarray(wrist), track["sole_position"])]
    corr = np.corrcoef(np.diff(w, axis=1).ravel(), np.diff(f, axis=1).ravel())[0, 1]
    return dict(arm_leg_corr=round(float(corr), 4), left_cm=np.ptp(w[:, 0])*100,
                right_cm=np.ptp(w[:, 1])*100, tilt_deg=np.rad2deg(np.arccos(r[:, 2, 2].clip(-1, 1))).mean(),
                limit_violations=int(((q < robot.limits[:, 0]) | (q > robot.limits[:, 1])).sum()),
                arm_acc_p95=np.percentile(abs(np.diff(q[:, 13:], n=2, axis=0))*2500, 95))


def video(robot, tracks):
    from PIL import Image, ImageDraw
    from roban_newton_validation.media import VideoWriter
    from .m832_media import BG, label, _draw, _decorate_cylinders, _make_clean_mujoco_scene

    scene = _make_clean_mujoco_scene(robot, 112., (636, 544), distance=1.98, elevation=-13.)
    try:
        with VideoWriter(OUT / "videos/prior_comparison.mp4", 1280, 672, 25) as writer:
            for i, name in enumerate(SCENES):
                for t in range(80, 300, 2):
                    img = Image.new("RGB", (1280, 672), BG)
                    draw = ImageDraw.Draw(img)
                    label(draw, 24, 18, f"Roban    /    {i+1:02d}   {name}     ·     Hybrid IK", 28)
                    label(draw, 940, 22, f"50 Hz     {t/50:.2f} s     补窗 {t//20:02d}", 22)
                    for j, (title, group) in enumerate(tracks.items()):
                        tr = group[i]
                        def decorate(view):
                            _decorate_cylinders(view, *tr["pool"][t], sole=tr["sole_position"][t])
                        frame = _draw(scene, tr, t, (), decorate=decorate)
                        img.paste(Image.fromarray(frame), (j*644, 66))
                        label(draw, 24+j*644, 629, title, 24, ("#b3cdf2", "#52ddba")[j])
                    writer.write(np.asarray(img))
    finally:
        scene.renderer.close()


if __name__ == "__main__":
    check_asset()
    robot = RobanModel(asset_root=MODEL_ROOT)
    tracks = {}
    rows = []
    for title, prior in (("原先验  /  forward_012", configuration()["prior"]),
                         ("新先验  /  Neutral_FW 摆臂", load_cfg(CFG)["prior"])):
        print(title, flush=True)
        tracks[title] = generate(prior)
        for name, tr in zip(SCENES, tracks[title], strict=True):
            assert all(np.isfinite(v).all() for v in tr.values())
            rows.append(dict(prior=title, scene=name, frames=len(tr["contact"]),
                             **_evaluate_track_kinematics(tr, 0.),
                             **coordination(robot, {k: v[100:291] for k, v in tr.items()})))
    for old, new in zip(*tracks.values(), strict=True):
        for k in ("root_position", "root_quaternion", "sole_position", "sole_quaternion", "contact"):
            np.testing.assert_allclose(old[k], new[k], atol=1e-9)
        np.testing.assert_allclose(old["joint_position"][:, :13], new["joint_position"][:, :13], atol=1e-9)
    write_csv(OUT / "motion_prior_validation/reference.csv", rows)
    video(robot, tracks)
