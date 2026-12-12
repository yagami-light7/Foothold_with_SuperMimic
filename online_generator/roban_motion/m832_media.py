"""从正式权重与验证窗重建开环演示。仅推理，不依赖训练进程或已清理的临时轨迹。"""

import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from supermimic.kinematics import RobotKinematics
from supermimic.mdp import normalize_xi, unflatten_state
from supermimic.roban import FOOT_BODY_NAMES, MODEL_ROOT
from supermimic.rotations import mat_to_quat
from roban_newton_validation.media import VideoWriter
from .dynamics_model import RobanDynamics
from .m71_media import _draw
from .m82_media import _decorate_cylinders, _make_clean_mujoco_scene
from .m82_terrain import AnalyticCylinderTerrain, CylinderSnapshot
from .m83_networks import (DenseContactWorldModel, SparseContactWorldModel,
                           compute_tgi_unsupported_share, detect_contact_cut_events)
from .m832_review import GROUPS, LABELS, load
from .robot import RobanModel, PROJECT_ROOT

INK, MUTED, BG = "#f0f5fb", "#a8bdd0", "#101f30"
PALETTE = (INK, "#6caeff", "#44d7b4", "#ff9569")


@lru_cache(None)
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2)


def label(draw, x, y, value, size=24, color=INK):
    draw.text((x, y), value, font=font(size), fill=color, anchor="lt")


def predict(root, robot):
    """采用与独立评估一致的真实动作、每步地形和预测足姿，选用完整的 32 步窗口。"""
    data = load(root / "inputs/wm_validation/fixed_windows.pt")
    w = data["windows"]
    ids = torch.where(w["lengths"] >= 32)[0]
    spec = json.loads((PROJECT_ROOT / "configs/roban/m8_2.json").read_text())
    cfg = load(root / "training/C_sparse_cut/final.pt")["cfg"]
    kin = RobotKinematics()
    feet = [kin.tracked_names.index(k) for k in FOOT_BODY_NAMES]
    offset = torch.tensor(RobanDynamics(robot).sole_offsets, dtype=torch.float32)
    networks = [DenseContactWorldModel(), SparseContactWorldModel(), SparseContactWorldModel()]
    for name, net in zip(GROUPS, networks, strict=True):
        net.load_state_dict(load(root / "training" / name / "final.pt")["wm"])
        net.eval()

    def sole(s):
        p, r, *_ = kin.forward(*s)
        return p[:, feet] + (r[:, feet] @ offset[..., None]).squeeze(-1), r[:, feet]

    terrain, frames = [], []
    states = [unflatten_state(w["s"][ids, 0])] * 3
    for k in range(32):
        snap = CylinderSnapshot(**{key: val[k, ids] for key, val in data["terrain"].items()},
                                safety_floor_z=cfg["cylinder_pool"]["safety_floor_z_m"])
        terrain.append(snap)
        t = AnalyticCylinderTerrain(snap, dense_spec=spec["dense_heightmap"], sparse_spec=spec["sparse_terrain"])
        truth = unflatten_state(w["s1"][ids, k])
        probs = [w["contact_t1"][ids, k]]
        for j, (net, s) in enumerate(zip(networks, states, strict=True)):
            features = (t.query_dense_grid(s[:2]) if j == 0 else
                        t.query_sparse_grid(s[:2], sole(s), pose_source="predicted").features)
            states[j], logit = net.step_with_contact(s, w["a_exec"][ids, k], normalize_xi(w["xi"][ids, k]), features)
            probs.append(logit.sigmoid())
        poses = [truth, *states]
        fp = torch.stack([sole(s)[0] for s in poses])
        sp = t.query_sparse_grid(states[2][:2], sole(states[2]), pose_source="predicted")
        cut = cfg["gradient_cut_cfg"]
        u = compute_tgi_unsupported_share(sp.sole_grid, sp.sole_valid,
                                         height_diff_threshold_m=cut["height_diff_threshold_m"],
                                         smoothing_scale_m=cut["smoothing_scale_m"])
        frames.append(dict(root_position=torch.stack([s[0] for s in poses]),
                           root_quaternion=mat_to_quat(torch.stack([s[1] for s in poses])),
                           joint_position=torch.stack([s[4] for s in poses]), foot=fp, prob=torch.stack(probs),
                           error=(fp - fp[0]).norm(dim=-1).square().mean(-1).sqrt() * 1000,
                           root=sp.root_valid, grid=sp.sole_valid, gap=sp.sole_grid, unsupported=u))
    a = {key: torch.stack([r[key] for r in frames]) for key in frames[0]}
    c0 = w["contact_t"][ids, 0][None]
    cp = torch.cat([c0, a["prob"][:, 3]])
    u = a["unsupported"]
    # 检测器只使用下一状态的支撑不足比例，初始行不参与得分。
    threshold = cut["event_threshold"]
    event, score, _ = detect_contact_cut_events(cp, torch.cat([torch.zeros_like(c0), u]), event_threshold=threshold)
    a.update(score=score, event=event)
    gt = torch.cat([c0, a["prob"][:, 0]])
    touchdown = ((gt[1:] > .5) & (gt[:-1] < .5)).any(0)
    return {k: v.numpy() for k, v in a.items()}, terrain, ids.numpy(), touchdown.numpy(), threshold


def panel(scene, a, snap, step, track, sample):
    poses = {key: a[key][:, track, sample] for key in ("root_position", "root_quaternion", "joint_position")}
    scene.camera.lookat[:] = a["root_position"][step, 0, sample] + [.11, 0., -.25]

    def decorate(view):
        _decorate_cylinders(view, *(x[sample].numpy() for x in snap[:6]), snap.state[sample].numpy(),
                            sole=a["foot"][step, track, sample])

    return Image.fromarray(_draw(scene, poses, step, (), follow=False, decorate=decorate, shadows=True))


def chart(draw, x, y, width, height, curves, step, colors, maximum=1., threshold=None):
    """固定坐标范围，游标之前为已播放样本。"""
    draw.rounded_rectangle((x, y, x+width, y+height), 12, fill="#192d42")
    for frac in (0., .5, 1.):
        yy = y + 12 + frac * (height-24)
        draw.line((x+14, yy, x+width-14, yy), "#33485e", 1)
        label(draw, x-52, yy-9, f"{maximum*(1-frac):g}", 18, MUTED)
    if threshold is not None:
        yy = y + 12 + (height-24)*(1-threshold/maximum)
        draw.line((x+14, yy, x+width-14, yy), "#edb975", 2)
    for series, color in zip(curves, colors, strict=True):
        points = [(x+14+i*(width-28)/(len(series)-1), y+12+(1-v/maximum)*(height-24))
                  for i, v in enumerate(series[:step+1])]
        if len(points) > 1:
            draw.line(points, color, width=4)
        px, py = points[-1]
        draw.ellipse((px-5, py-5, px+5, py+5), fill=color)
    draw.line((px, y, px, y+height), "#a2b7ca", 1)
    for k in (1, len(series)//2, len(series)):
        label(draw, x+8+(k-1)*(width-28)/(len(series)-1), y+height+8, str(k), 18, MUTED)


def comparison(writer, scene, a, terrain, ids, touchdown):
    # 左右脚各取第一个有真实触地的完整窗，避免根据某组误差挑例子。
    for side in (0, 1):
        sample = np.flatnonzero(touchdown[:, side])[0]
        foot = ("左足", "右足")[side]
        top = max(50, 50*np.ceil(a["error"][:, :, sample].max()/50))
        print(foot, "触地验证窗", ids[sample], flush=True)
        for k in range(32):
            img = Image.new("RGB", (1920, 1080), BG)
            d = ImageDraw.Draw(img)
            label(d, 38, 28, "M8.3.2    /    真实动作下的 32 步开环预测", 36)
            label(d, 1140, 33, f"验证窗 {ids[sample]}    ·    {foot}触地    ·    第 {k+1:02d} / 32 步    ·    {(k+1)*20} ms", 26)
            for j, title in enumerate(("Newton 真实状态", *LABELS)):
                x = 36 + 468*j
                label(d, x, 96, title, 26, PALETTE[j])
                img.paste(panel(scene, a, terrain[k], k, j, sample), (x, 139))
                p = a["prob"][k, j, sample, side]
                err = a["error"][k, j, sample]
                label(d, x, 670, f"{foot}接触   {p:.2f}" + (f"      足端误差   {err:.1f} mm" if j else ""), 22, PALETTE[j])
            label(d, 90, 741, f"{foot}接触标签与预测概率", 25)
            label(d, 1020, 741, "双足位置 RMSE（mm）", 25)
            chart(d, 90, 790, 830, 186, a["prob"][:, :, sample, side].T, k, PALETTE)
            chart(d, 1020, 790, 830, 186, a["error"][:, 1:, sample].T, k, PALETTE[1:], maximum=top)
            label(d, 38, 1034, "每步 20 ms，慢放 12 倍。所有模型使用同一真实动作和地形，按各自预测姿态重新查询。", 21, MUTED)
            for _ in range(6):
                writer.write(np.asarray(img))


def cuts(writer, scene, a, terrain, ids, threshold):
    hit = a["event"][:16]
    boundary = np.where(hit.any(0), hit.argmax(0)+1, 17)
    choices = [next(i for i in np.argsort(abs(boundary-8), kind="stable") if boundary[i] <= 16),
               np.flatnonzero(boundary == 17)[0]]
    for sample in choices:
        end = boundary[sample]
        print("C 组事件验证窗", ids[sample], "首次事件步", end if end <= 16 else "无", flush=True)
        for k in range(16):
            img = Image.new("RGB", (1920, 1080), BG)
            d = ImageDraw.Draw(img)
            label(d, 40, 30, "M8.3.2    /    C 组接触事件与梯度截断", 38)
            label(d, 1230, 37, f"验证窗 {ids[sample]}     ·     第 {k+1:02d} / 16 步     ·     {(k+1)*20} ms", 27)
            img.paste(panel(scene, a, terrain[k], k, 3, sample), (40, 114))
            label(d, 40, 834, "C 组最终 WM    /    真实动作开环重放", 27, PALETTE[3])
            label(d, 40, 895, "这是固定窗的事件检测示例，未重跑策略或更新参数。", 22, MUTED)
            label(d, 40, 939, "首次事件保留该步奖励与下一状态的价值梯度。", 22, MUTED)
            label(d, 40, 983, "后续预测仅作展示，独立 LR 项仍使用完整窗口。", 22, MUTED)
            for j, (name, nx, ny) in enumerate((("根部有效网格", 7, 5), ("左足", 5, 3), ("右足", 5, 3))):
                x = 880 + j*342
                label(d, x, 121, name, 26)
                valid = a["root"][k, sample] if not j else a["grid"][k, sample, j-1]
                for m, ok in enumerate(valid):
                    xx, yy = x+(nx-1-m//ny)*40, 182+(ny-1-m%ny)*40
                    color = PALETTE[2] if ok else "#405368"
                    if j and ok and a["gap"][k, sample, j-1, m] > .03:
                        color = "#f5bb5a"
                    d.rounded_rectangle((xx, yy, xx+34, yy+34), 5, fill=color)
                if j:
                    label(d, x, 328, f"接触概率    {a['prob'][k,3,sample,j-1]:.3f}", 22)
                    label(d, x, 368, f"支撑不足    {a['unsupported'][k,sample,j-1]:.3f}", 22)
            label(d, 880, 436, "绿色为有效点，橙色为足底高差超过 3 cm，灰色为无柱顶支撑。", 22, MUTED)
            score = a["score"][k, sample]
            label(d, 880, 535, f"事件得分   {score:.3f}      /      触发阈值   > {threshold:.2f}", 28)
            chart(d, 900, 607, 930, 215, [a["score"][:16, sample]], k, PALETTE[3:], threshold=threshold)
            status = (f"首次触发于第 {end} 步，主目标有效长度为 {end}" if k+1 >= end else
                      "窗口结束，无触发，主目标保留 16 步" if k == 15 else "尚未触发，继续累积回报")
            label(d, 880, 915, status, 31, PALETTE[3] if k+1 >= end else PALETTE[2])
            label(d, 880, 987, "得分取双足最大值    ·    本步接触概率 × 上步未接触概率 × 本步支撑不足比例", 21, MUTED)
            for _ in range(12):
                writer.write(np.asarray(img))


@torch.inference_mode()
def videos(root):
    robot = RobanModel(asset_root=MODEL_ROOT)
    a, terrain, ids, touchdown, threshold = predict(root, robot)
    for name, size, render, arg in (
        ("wm_gt_vs_pred_contact", (444, 504), comparison, touchdown),
        ("gradient_cut_and_grids", (736, 682), cuts, threshold),
    ):
        scene = _make_clean_mujoco_scene(robot, 126., size, distance=2.12, elevation=-22.)
        try:
            with VideoWriter(root / "videos" / f"{name}.mp4", 1920, 1080, 25) as writer:
                render(writer, scene, a, terrain, ids, arg)
        finally:
            scene.renderer.close()
