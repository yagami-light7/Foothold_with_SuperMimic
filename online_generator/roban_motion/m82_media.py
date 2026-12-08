"""M8.2 1080p 验证视频与性能汇总图表渲染模块。

输出 4 个 1080p 25fps 视频：
1. goal_first_terrain.mp4 — 随机 Footstep、支撑柱生成、生命周期与循环复用
2. random_terrain_reference.mp4 — 直行/转向/连续上下/随机高度/动态改令全身 Reference（含失败案例）
3. terrain_query_comparison.mp4 — 真实圆柱 + Dense 41×31 + Sparse Root/Sole Grid 与支撑有效性同步对比
4. newton_validation.mp4 — 真实 Newton 圆柱碰撞体、足部接触力、接触标签与短时物理验证
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from roban_newton_validation.media import VideoWriter

from .m37_video import BOLD, FONT, _Scene
from .m71_media import _draw
from .m72_media import RenderStyle, _geom, _lit
from .m82_terrain import AnalyticCylinderTerrain, CylinderSnapshot, CylinderState
from .robot import RobanModel

W, H, FPS, DT = 1920, 1080, 25, 0.02
STYLE = RenderStyle()
# 生命周期配色（RGBA）：Planned=琥珀黄, Committed=青蓝, Supporting=翠绿, Released=灰
STATE_RGBA = {
    int(CylinderState.PLANNED): (0.95, 0.72, 0.16, 0.92),
    int(CylinderState.COMMITTED): (0.14, 0.68, 0.92, 0.95),
    int(CylinderState.SUPPORTING): (0.18, 0.80, 0.44, 0.98),
    int(CylinderState.RELEASED): (0.55, 0.60, 0.65, 0.55),
}
STATE_HEX = {
    int(CylinderState.AVAILABLE): "#334155",
    int(CylinderState.PLANNED): "#f2b829",
    int(CylinderState.COMMITTED): "#24adeb",
    int(CylinderState.SUPPORTING): "#2ecc71",
    int(CylinderState.RELEASED): "#8b98a6",
}
STATE_NAME = {
    int(CylinderState.AVAILABLE): "AVAIL",
    int(CylinderState.PLANNED): "PLAN",
    int(CylinderState.COMMITTED): "COMMIT",
    int(CylinderState.SUPPORTING): "SUPP",
    int(CylinderState.RELEASED): "REL",
}
FOOT_COLORS = ((0.12, 0.70, 0.96), (0.96, 0.47, 0.14))


def _fonts():
    return (
        ImageFont.truetype(BOLD, 34),
        ImageFont.truetype(BOLD, 22),
        ImageFont.truetype(FONT, 19),
        ImageFont.truetype(FONT, 16),
    )


def _fig_to_pil(fig) -> Image.Image:
    """将 Matplotlib Figure 转为 RGB PIL Image 并立即关闭释放内存。"""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    return img


def _make_clean_mujoco_scene(robot: RobanModel, azimuth: float, size: tuple[int, int], *, distance: float = 2.1, elevation: float = -24.0):
    """创建不含固定地面的空白 MuJoCo 渲染场景（支撑柱通过实时装饰几何逐帧绘制）。"""
    spec = mujoco.MjSpec.from_file(str(robot.mjcf))
    # 清除原场景中 z=0 的默认地板（保留机器人碰撞/视觉模型）
    for g in list(spec.worldbody.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.pos[2] = -2.0
    model = spec.compile()
    scene = _Scene(robot, azimuth, (0.0, 0.0), size, model=model)
    _lit(scene, STYLE)
    scene.camera.distance = distance
    scene.camera.elevation = elevation
    return scene


def _decorate_cylinders(view, cx, cy, tz, bz, r, act, st, sole=None, target=None):
    """在 MuJoCo 场景视图中逐帧绘制真实支撑圆柱、顶面边缘环与足底标记。"""
    for k in range(len(cx)):
        if not bool(act[k]):
            continue
        hh = max(0.02, 0.5 * float(tz[k] - bz[k]))
        cz = 0.5 * float(tz[k] + bz[k])
        rgba = STATE_RGBA.get(int(st[k]), (0.6, 0.7, 0.8, 0.9))
        _geom(view, mujoco.mjtGeom.mjGEOM_CYLINDER, [float(r[k]), hh, 0.0], [float(cx[k]), float(cy[k]), cz], rgba)
        # 顶面薄高亮圆片，清晰标示可站立高度
        _geom(view, mujoco.mjtGeom.mjGEOM_CYLINDER, [float(r[k]) * 0.96, 0.002, 0.0], [float(cx[k]), float(cy[k]), float(tz[k]) + 0.001], (0.95, 0.98, 1.0, 0.25))
    for pts, alpha, rad in ((sole, 0.95, 0.010), (target, 0.55, 0.014)):
        if pts is None:
            continue
        for p, c in zip(pts, FOOT_COLORS, strict=True):
            _geom(view, mujoco.mjtGeom.mjGEOM_SPHERE, [rad] * 3, [float(p[0]), float(p[1]), float(p[2]) + 0.006], (*c, alpha))


def _load_media_cases(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(npz_path, allow_pickle=False) as arc:
        for key in arc.files:
            case, field = key.split("/", 1)
            out.setdefault(case, {})[field] = arc[key]
    return out


# =============================================================================
# 视频 1：goal_first_terrain.mp4 — 随机 Footstep、支撑柱生命周期与循环复用
# =============================================================================

def render_video_1_goal_first(out_dir: Path, cases: dict[str, dict[str, np.ndarray]]):
    print("[MEDIA 1/4] 渲染 goal_first_terrain.mp4...", flush=True)
    robot = RobanModel()
    fonts = _fonts()
    path = out_dir / "videos/goal_first_terrain.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)

    pick = [k for k in ("rand_height_30mm", "dynamic_cmd_switch", "cont_up_3cm") if k in cases]
    scene = _make_clean_mujoco_scene(robot, 132.0, (1120, 880), distance=2.35, elevation=-32.0)

    with VideoWriter(path, W, H, FPS) as writer:
        for name in pick:
            d = cases[name]
            n = min(len(d["root_position"]), len(d["cyl_cx"]))
            meta = d["meta"].tolist()
            poses = dict(root_position=d["root_position"], root_quaternion=d["root_quaternion"], joint_position=d["joint_position"])
            for i in range(0, n, 2):
                img = Image.new("RGB", (W, H), "#0f172a")
                draw = ImageDraw.Draw(img)
                draw.text((28, 18), f"M8.2 Goal-first Procedural Support Cylinders | {name}", font=fonts[0], fill="#f1f5f9")
                draw.text(
                    (28, 62),
                    f"Mode: {meta[0]} | L={meta[2]}m f={meta[3]}Hz yaw={meta[4]}rad/s | "
                    f"TerrainVer={int(d['tv'][i])} RefVer={int(d['rv'][i])} | Status: {meta[1]} | t={i*DT:.2f}s",
                    font=fonts[2],
                    fill="#94a3b8",
                )

                center = d["root_position"][i]
                scene.camera.lookat[:] = center + np.array([0.22, 0.0, -0.32])
                deco = lambda v, idx=i: _decorate_cylinders(
                    v, d["cyl_cx"][idx], d["cyl_cy"][idx], d["cyl_tz"][idx], d["cyl_bz"][idx],
                    d["cyl_r"][idx], d["cyl_act"][idx], d["cyl_st"][idx],
                    sole=d["sole_position"][idx], target=d["target_position"][idx],
                )
                img.paste(Image.fromarray(_draw(scene, poses, i, (), shadows=True, decorate=deco, follow=False)), (28, 108))

                # 右侧面板：俯视 XY 柱分布 + 侧视 XZ 高程 + 12 槽生命周期看板
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.2), dpi=100, facecolor="#1e293b")
                for ax in (ax1, ax2):
                    ax.set_facecolor("#0f172a")
                    ax.tick_params(colors="#cbd5e1", labelsize=9)
                    for sp in ax.spines.values():
                        sp.set_color("#334155")

                cx, cy, tz, r, act, st, sid = (
                    d["cyl_cx"][i], d["cyl_cy"][i], d["cyl_tz"][i], d["cyl_r"][i],
                    d["cyl_act"][i], d["cyl_st"][i], d["cyl_sid"][i],
                )
                for k in range(len(cx)):
                    if not act[k]:
                        continue
                    col = STATE_HEX[int(st[k])]
                    ax1.add_patch(Circle((cx[k], cy[k]), r[k], facecolor=col, edgecolor="#f8fafc", alpha=0.55, lw=1.2))
                    ax1.text(cx[k], cy[k], f"#{int(sid[k])}\n{tz[k]*100:+.1f}cm", color="#f8fafc", fontsize=7.5, ha="center", va="center")
                    ax2.bar(cx[k], 0.12, width=2 * r[k], bottom=tz[k] - 0.12, color=col, edgecolor="#f8fafc", alpha=0.65)
                sole = d["sole_position"][i]
                ax1.scatter(sole[:, 0], sole[:, 1], c=["#38bdf8", "#fb923c"], s=55, zorder=5, edgecolors="white")
                ax2.scatter(sole[:, 0], sole[:, 2], c=["#38bdf8", "#fb923c"], s=55, zorder=5, edgecolors="white")
                ax1.set_xlim(center[0] - 0.7, center[0] + 1.3)
                ax1.set_ylim(center[1] - 0.85, center[1] + 0.85)
                ax1.set_aspect("equal", "box")
                ax1.set_title("Top-Down Support Cylinders (XY, colored by lifecycle)", color="#e2e8f0", fontsize=11)
                ax2.set_xlim(center[0] - 0.7, center[0] + 1.3)
                ax2.set_ylim(-0.22, 0.28)
                ax2.set_title("Side Elevation Profile (XZ)", color="#e2e8f0", fontsize=11)
                fig.tight_layout()
                img.paste(_fig_to_pil(fig), (1176, 108))

                # 右下角：12 槽生命周期状态网格
                draw.text((1176, 745), "Cylinder Pool Slots (K=12) Lifecycle:", font=fonts[1], fill="#f1f5f9")
                for k in range(len(st)):
                    col_x = 1176 + (k % 4) * 180
                    row_y = 782 + (k // 4) * 58
                    hex_c = STATE_HEX[int(st[k])]
                    draw.rectangle([col_x, row_y, col_x + 168, row_y + 46], fill=hex_c, outline="#e2e8f0", width=1)
                    lbl = f"S{k}: {STATE_NAME[int(st[k])]}" + (f" #{int(sid[k])}" if act[k] else "")
                    draw.text((col_x + 8, row_y + 13), lbl, font=fonts[3], fill="#0f172a" if act[k] else "#cbd5e1")
                # 图例
                draw.text((1176, 970), "Legend: PLAN(Amber) -> COMMIT(Cyan) -> SUPP(Green) -> REL(Gray) -> AVAIL", font=fonts[3], fill="#cbd5e1")
                writer.write(np.asarray(img))
    scene.renderer.close()


# =============================================================================
# 视频 2：random_terrain_reference.mp4 — 多工况全身 Motion Reference（含失败案例）
# =============================================================================

def render_video_2_reference(out_dir: Path, cases: dict[str, dict[str, np.ndarray]]):
    print("[MEDIA 2/4] 渲染 random_terrain_reference.mp4...", flush=True)
    robot = RobanModel()
    fonts = _fonts()
    path = out_dir / "videos/random_terrain_reference.mp4"

    order = [k for k in ("flat_straight_018_08", "cont_up_3cm", "cont_down_2cm", "rand_height_30mm", "turn_left_3d_up", "dynamic_cmd_switch", "stress_up_65mm", "stress_fast_turn_040") if k in cases]
    main_s = _make_clean_mujoco_scene(robot, 126.0, (1220, 860), distance=2.1, elevation=-25.0)
    side_s = _make_clean_mujoco_scene(robot, 90.0, (612, 480), distance=2.2, elevation=-8.0)

    with VideoWriter(path, W, H, FPS) as writer:
        for name in order:
            d = cases[name]
            n = min(len(d["root_position"]), len(d["cyl_cx"]))
            meta = d["meta"].tolist()
            is_fail = meta[1] != "PASS"
            poses = dict(root_position=d["root_position"], root_quaternion=d["root_quaternion"], joint_position=d["joint_position"])
            for i in range(0, n, 2):
                img = Image.new("RGB", (W, H), "#111827")
                draw = ImageDraw.Draw(img)
                hdr_col = "#fca5a5" if is_fail else "#eaf3f6"
                draw.text((28, 18), f"M8.2 Whole-Body Motion Reference | {name}", font=fonts[0], fill=hdr_col)
                draw.text(
                    (28, 62),
                    f"Mode={meta[0]} | Cmd(L={meta[2]}m, f={meta[3]}Hz, yaw={meta[4]}) | "
                    f"TV={int(d['tv'][i])} RV={int(d['rv'][i])} | t={i*DT:.2f}s | Status={meta[1]}",
                    font=fonts[2],
                    fill="#fca5a5" if is_fail else "#cbd5e1",
                )
                center = d["root_position"][i]
                main_s.camera.lookat[:] = center + np.array([0.12, 0.0, -0.25])
                side_s.camera.lookat[:] = center + np.array([0.12, 0.0, -0.28])
                deco = lambda v, idx=i: _decorate_cylinders(
                    v, d["cyl_cx"][idx], d["cyl_cy"][idx], d["cyl_tz"][idx], d["cyl_bz"][idx],
                    d["cyl_r"][idx], d["cyl_act"][idx], d["cyl_st"][idx],
                    sole=d["sole_position"][idx], target=d["target_position"][idx],
                )
                img.paste(Image.fromarray(_draw(main_s, poses, i, (), shadows=True, decorate=deco, follow=False)), (28, 110))
                img.paste(Image.fromarray(_draw(side_s, poses, i, (), shadows=True, decorate=deco, follow=False)), (1276, 110))

                c_str = " ".join(s for s, on in zip("LR", d["contact"][i], strict=True) if on) or "NONE"
                clr_mm = float(d["clearance"][i]) * 1000.0
                ik_lvl = int(d["level"][i])
                y0 = 616
                draw.text((1276, y0), "Side View & Kinematic Telemetry", font=fonts[1], fill="#f8fafc")
                lines = [
                    f"Scenario Mode: {meta[0]}",
                    f"Result Status: {meta[1]}",
                    f"Planned Contact: {c_str}",
                    f"Hybrid IK Level: L{ik_lvl}",
                    f"Min Terrain Clearance: {clr_mm:+.2f} mm",
                    f"Root XYZ: ({center[0]:+.2f}, {center[1]:+.2f}, {center[2]:+.2f}) m",
                    f"Terrain Version: {int(d['tv'][i])} | Ref Version: {int(d['rv'][i])}",
                ]
                for idx_l, txt in enumerate(lines):
                    draw.text((1276, y0 + 40 + idx_l * 34), txt, font=fonts[2], fill="#fca5a5" if (is_fail and idx_l == 1) else "#cbd5e1")
                writer.write(np.asarray(img))
    main_s.renderer.close()
    side_s.renderer.close()


# =============================================================================
# 视频 3：terrain_query_comparison.mp4 — 真实圆柱 + Dense 41×31 + Sparse Root/Sole Grid
# =============================================================================

def render_video_3_query_comparison(out_dir: Path, cases: dict[str, dict[str, np.ndarray]], cfg: dict[str, Any], device: str):
    print("[MEDIA 3/4] 渲染 terrain_query_comparison.mp4...", flush=True)
    robot = RobanModel()
    fonts = _fonts()
    path = out_dir / "videos/terrain_query_comparison.mp4"
    dev = torch.device(device)

    name = "rand_height_30mm" if "rand_height_30mm" in cases else next(iter(cases))
    d = cases[name]
    n = min(len(d["root_position"]), len(d["cyl_cx"]))
    meta = d["meta"].tolist()
    poses = dict(root_position=d["root_position"], root_quaternion=d["root_quaternion"], joint_position=d["joint_position"])
    scene = _make_clean_mujoco_scene(robot, 130.0, (920, 620), distance=2.05, elevation=-28.0)

    # 预计算每帧 Dense 41×31 与 Sparse 68D（使用统一 AnalyticCylinderTerrain）
    dense_list, sparse_root_list, sparse_sole_list, sole_valid_list, unsp_list, clear_list = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(n):
            snap = CylinderSnapshot(
                center_x=torch.tensor(d["cyl_cx"][i:i+1], device=dev, dtype=torch.float32),
                center_y=torch.tensor(d["cyl_cy"][i:i+1], device=dev, dtype=torch.float32),
                top_z=torch.tensor(d["cyl_tz"][i:i+1], device=dev, dtype=torch.float32),
                bottom_z=torch.tensor(d["cyl_bz"][i:i+1], device=dev, dtype=torch.float32),
                radius=torch.tensor(d["cyl_r"][i:i+1], device=dev, dtype=torch.float32),
                active=torch.tensor(d["cyl_act"][i:i+1], device=dev, dtype=torch.bool),
                support_id=torch.tensor(d["cyl_sid"][i:i+1], device=dev, dtype=torch.long),
                state=torch.tensor(d["cyl_st"][i:i+1], device=dev, dtype=torch.long),
                terrain_version=torch.tensor([int(d["tv"][i])], device=dev, dtype=torch.long),
                safety_floor_z=float(cfg["cylinder_pool"]["safety_floor_z_m"]),
            )
            terr = AnalyticCylinderTerrain(snap, dense_spec=cfg["dense_heightmap"], sparse_spec=cfg["sparse_terrain"])
            rp = torch.tensor(d["root_position"][i:i+1], device=dev, dtype=torch.float32)
            rq = torch.tensor(d["root_quaternion"][i:i+1], device=dev, dtype=torch.float32)
            fp = torch.tensor(d["sole_position"][i:i+1], device=dev, dtype=torch.float32)
            # 用 root 朝向近似或直接用 foot_pos 水平朝向构造 Sole Frame 展示
            fq = rq[:, None, :].expand(-1, 2, -1)
            dense_g = terr.query_dense_grid((rp, rq))[0].cpu().numpy()
            sp = terr.query_sparse_grid((rp, rq), (fp, fq), pose_source="reference")
            dense_list.append(dense_g)
            sparse_root_list.append((sp.root_grid[0].cpu().numpy().reshape(7, 5), sp.root_valid[0].cpu().numpy().reshape(7, 5)))
            sparse_sole_list.append(sp.sole_grid[0].cpu().numpy().reshape(2, 5, 3))
            sole_valid_list.append(sp.sole_valid[0].cpu().numpy().reshape(2, 5, 3))
            unsp_list.append(sp.unsupported_share[0].cpu().numpy())
            clear_list.append(sp.foot_clearance[0].cpu().numpy())

    unsp_arr = np.asarray(unsp_list)
    clear_arr = np.asarray(clear_list)

    with VideoWriter(path, W, H, FPS) as writer:
        for i in range(0, n, 2):
            img = Image.new("RGB", (W, H), "#0f172a")
            draw = ImageDraw.Draw(img)
            draw.text((24, 14), f"M8.2 Unified Analytic Terrain Query | Dense (41x31) vs TGI Sparse (68D)", font=fonts[0], fill="#f8fafc")
            draw.text(
                (24, 56),
                f"Case: {name} | TV={int(d['tv'][i])} RV={int(d['rv'][i])} | t={i*DT:.2f}s | "
                f"Unsupported Share: L={unsp_arr[i,0]*100:.0f}% R={unsp_arr[i,1]*100:.0f}% | "
                f"Clearance: L={clear_arr[i,0]*1000:+.1f}mm R={clear_arr[i,1]*1000:+.1f}mm",
                font=fonts[2],
                fill="#cbd5e1",
            )

            center = d["root_position"][i]
            scene.camera.lookat[:] = center + np.array([0.12, 0.0, -0.25])
            deco = lambda v, idx=i: _decorate_cylinders(
                v, d["cyl_cx"][idx], d["cyl_cy"][idx], d["cyl_tz"][idx], d["cyl_bz"][idx],
                d["cyl_r"][idx], d["cyl_act"][idx], d["cyl_st"][idx],
                sole=d["sole_position"][idx], target=d["target_position"][idx],
            )
            img.paste(Image.fromarray(_draw(scene, poses, i, (), shadows=True, decorate=deco, follow=False)), (24, 96))

            # 右上与下方：Dense 41×31 + Sparse Root 7×5 + L/R Sole 5×3 + 曲线
            fig = plt.figure(figsize=(9.4, 9.5), dpi=100, facecolor="#1e293b")
            gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 0.85])
            ax_d = fig.add_subplot(gs[0, 0])
            ax_r = fig.add_subplot(gs[0, 1])
            ax_sl = fig.add_subplot(gs[1, 0])
            ax_sr = fig.add_subplot(gs[1, 1])
            ax_ts = fig.add_subplot(gs[2, :])

            dg = dense_list[i]
            vis_d = np.where(dg[1] > 0.5, dg[0], np.nan)
            ax_d.imshow(vis_d.T, origin="lower", cmap="viridis", vmin=-0.5, vmax=0.5, aspect="auto")
            ax_d.set_title("Dense Heightmap (41x31, Valid Only)", color="#f1f5f9", fontsize=10)

            rg, rv = sparse_root_list[i]
            vis_r = np.where(rv, rg, np.nan)
            ax_r.imshow(vis_r.T, origin="lower", cmap="viridis", vmin=-0.15, vmax=0.15, aspect="auto")
            ax_r.set_title("TGI Sparse Root Grid (7x5 = 35)", color="#f1f5f9", fontsize=10)

            for ax_s, side_idx, title in ((ax_sl, 0, "Left Sole Grid (5x3, Roban)"), (ax_sr, 1, "Right Sole Grid (5x3, Roban)")):
                sg = sparse_sole_list[i][side_idx]
                sv = sole_valid_list[i][side_idx]
                ax_s.imshow(np.where(sv, sg * 100.0, np.nan).T, origin="lower", cmap="coolwarm", vmin=-2.0, vmax=12.0, aspect="auto")
                for ix in range(5):
                    for iy in range(3):
                        ax_s.text(ix, iy, "OK" if sv[ix, iy] else "GAP", color="white" if sv[ix, iy] else "#f87171", ha="center", va="center", fontsize=7.5, fontweight="bold")
                ax_s.set_title(f"{title} | Unsp={unsp_arr[i, side_idx]*100:.0f}%", color="#f1f5f9", fontsize=10)

            t_axis = np.arange(i + 1) * DT
            ax_ts.plot(t_axis, clear_arr[:i+1, 0] * 1000, color="#38bdf8", label="L Clearance (mm)")
            ax_ts.plot(t_axis, clear_arr[:i+1, 1] * 1000, color="#fb923c", label="R Clearance (mm)")
            ax_ts.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)
            ax_ts.set_xlim(0, n * DT)
            ax_ts.set_ylim(-10, 140)
            ax_ts.legend(loc="upper right", fontsize=8)
            ax_ts.set_title("Foot 3D Clearance vs Support Cylinders", color="#f1f5f9", fontsize=10)

            for ax in (ax_d, ax_r, ax_sl, ax_sr, ax_ts):
                ax.set_facecolor("#0f172a")
                ax.tick_params(colors="#cbd5e1", labelsize=8)
            fig.tight_layout()
            img.paste(_fig_to_pil(fig), (960, 96))

            draw.text((24, 740), "Single Authoritative Geometry Source:", font=fonts[1], fill="#f8fafc")
            draw.text((24, 778), "• Dense 41x31x2 (M7.5 spec) & TGI Sparse 68D query the exact same CylinderPool", font=fonts[2], fill="#cbd5e1")
            draw.text((24, 814), "• Roban Sole Grid adapted to real collision bounds: x=[-5.5, +15.0]cm, y=[-4.0, +4.0]cm", font=fonts[2], fill="#cbd5e1")
            draw.text((24, 850), "• Inter-cylinder gaps explicitly marked invalid (GAP) — never fabricated as support", font=fonts[2], fill="#cbd5e1")
            writer.write(np.asarray(img))
    scene.renderer.close()


# =============================================================================
# 视频 4：newton_validation.mp4 — 真实 Newton 碰撞体、足部接触与短时验证
# =============================================================================

def render_video_4_newton(out_dir: Path):
    print("[MEDIA 4/4] 渲染 newton_validation.mp4...", flush=True)
    npz_path = out_dir / "newton_smoke/newton_media.npz"
    if not npz_path.is_file():
        print("  [SKIP] 未找到 newton_media.npz，跳过视频 4", flush=True)
        return
    robot = RobanModel()
    fonts = _fonts()
    path = out_dir / "videos/newton_validation.mp4"
    scene = _make_clean_mujoco_scene(robot, 128.0, (1080, 860), distance=2.15, elevation=-24.0)

    with np.load(npz_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    n_steps = data["root_pos"].shape[0]
    env_names = ("Env 0: Flat Straight Cylinders", "Env 1: Continuous Up Cylinders (+2~2.5cm)")

    with VideoWriter(path, W, H, FPS) as writer:
        for e in range(min(2, data["root_pos"].shape[1])):
            poses = dict(
                root_position=data["root_pos"][:, e],
                root_quaternion=data["root_quat"][:, e],
                joint_position=data["joint_pos"][:, e],
            )
            tf = data["top_force"][:, e]
            sf = data["side_force"][:, e]
            ff = data["floor_force"][:, e]
            rc = data["real_contact"][:, e]
            hc = data["tgi_heur_contact"][:, e]
            unsp = data["unsupported_share"][:, e]

            for i in range(0, n_steps, 2):
                img = Image.new("RGB", (W, H), "#0f172a")
                draw = ImageDraw.Draw(img)
                draw.text((28, 18), f"M8.2 Newton Physics & Real Contact Validation | {env_names[e]}", font=fonts[0], fill="#f8fafc")
                draw.text(
                    (28, 62),
                    f"Real Top Contact: L={int(rc[i,0])} R={int(rc[i,1])} | TGI Height Heur: L={int(hc[i,0])} R={int(hc[i,1])} | "
                    f"TopForce=({tf[i,0]:.0f}N, {tf[i,1]:.0f}N) SideForce=({sf[i,0]:.0f}N, {sf[i,1]:.0f}N) | t={i*DT:.2f}s",
                    font=fonts[2],
                    fill="#cbd5e1",
                )
                center = poses["root_position"][i]
                scene.camera.lookat[:] = center + np.array([0.12, 0.0, -0.25])
                deco = lambda v, idx=i: _decorate_cylinders(
                    v, data["cyl_cx"][idx, e], data["cyl_cy"][idx, e], data["cyl_tz"][idx, e], data["cyl_bz"][idx, e],
                    data["cyl_r"][idx, e], data["cyl_act"][idx, e], data["cyl_st"][idx, e],
                    sole=data["foot_pos"][idx, e],
                )
                img.paste(Image.fromarray(_draw(scene, poses, i, (), shadows=True, decorate=deco, follow=False)), (28, 108))

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 8.4), dpi=100, facecolor="#1e293b")
                t_ax = np.arange(i + 1) * DT
                ax1.plot(t_ax, tf[:i+1, 0], color="#38bdf8", lw=1.6, label="L Cyl Top (N)")
                ax1.plot(t_ax, tf[:i+1, 1], color="#fb923c", lw=1.6, label="R Cyl Top (N)")
                ax1.plot(t_ax, sf[:i+1, :].max(axis=-1), color="#ef4444", ls="--", lw=1.2, label="Max Side Force (N)")
                ax1.plot(t_ax, ff[:i+1, :].max(axis=-1), color="#a855f7", ls=":", lw=1.2, label="Safety Floor (N)")
                ax1.set_xlim(0, n_steps * DT)
                ax1.set_ylim(0, max(350.0, float(tf.max()) * 1.15))
                ax1.legend(loc="upper right", fontsize=8.5)
                ax1.set_title("Newton Substep Peak Contact Forces (Top vs Side vs Floor)", color="#f1f5f9", fontsize=11)

                ax2.step(t_ax, rc[:i+1, 0].astype(float) + 2.2, where="post", color="#38bdf8", label="L Real Contact")
                ax2.step(t_ax, hc[:i+1, 0].astype(float) + 2.1, where="post", color="#93c5fd", ls="--", label="L TGI Height Heur")
                ax2.step(t_ax, rc[:i+1, 1].astype(float) + 0.2, where="post", color="#fb923c", label="R Real Contact")
                ax2.step(t_ax, hc[:i+1, 1].astype(float) + 0.1, where="post", color="#fdba74", ls="--", label="R TGI Height Heur")
                ax2.set_xlim(0, n_steps * DT)
                ax2.set_ylim(-0.2, 3.6)
                ax2.set_yticks([0.7, 2.7])
                ax2.set_yticklabels(["Right", "Left"])
                ax2.legend(loc="upper right", fontsize=8.5, ncol=2)
                ax2.set_title(f"Real Contact Label vs TGI Heuristic | Unsp=({unsp[i,0]*100:.0f}%, {unsp[i,1]*100:.0f}%)", color="#f1f5f9", fontsize=11)

                for ax in (ax1, ax2):
                    ax.set_facecolor("#0f172a")
                    ax.tick_params(colors="#cbd5e1", labelsize=9)
                fig.tight_layout()
                img.paste(_fig_to_pil(fig), (1132, 108))
                writer.write(np.asarray(img))
    scene.renderer.close()


# =============================================================================
# 汇总图表（outputs/m8_2/figures/）
# =============================================================================

def render_summary_figures(out_dir: Path):
    """基于验证 CSV 生成采样分布/可行域与 Dense/Sparse 查询/在线性能汇总图。"""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 图 1：Dense vs Sparse 查询延迟 & 在线生成吞吐/VRAM
    q_csv = out_dir / "terrain_query/terrain_query_benchmark.csv"
    b_csv = out_dir / "online_benchmark/online_benchmark.csv"
    if q_csv.is_file() and b_csv.is_file():
        with q_csv.open(encoding="utf-8") as f:
            q_rows = list(csv.DictReader(f))
        with b_csv.open(encoding="utf-8") as f:
            b_rows = [r for r in csv.DictReader(f) if r.get("status") == "OK"]

        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=160)
        xb = np.arange(len(q_rows))
        b_labels = [f"B{r['batch']}" for r in q_rows]
        d_ms = [float(r["dense_mean_ms"]) for r in q_rows]
        s_ms = [float(r["sparse_mean_ms"]) for r in q_rows]
        w = 0.36
        axes[0].bar(xb - w / 2, d_ms, w, label="Dense 41x31x2", color="#457b9d")
        axes[0].bar(xb + w / 2, s_ms, w, label="TGI Sparse 68D", color="#2a9d8f")
        axes[0].set_xticks(xb); axes[0].set_xticklabels(b_labels)
        axes[0].set_ylabel("Latency (ms / query)"); axes[0].set_title("Paired Query Latency", fontweight="bold")
        axes[0].legend(fontsize=8.5); axes[0].grid(axis="y", ls="--", alpha=0.35)

        x2 = np.arange(len(b_rows))
        l2 = [f"B{r['batch']}" for r in b_rows]
        fps = [float(r["valid_frames_per_s"]) for r in b_rows]
        vram = [float(r["peak_vram_mib"]) for r in b_rows]
        axes[1].bar(x2, fps, color="#e76f51", width=0.52)
        for i, v in enumerate(fps):
            axes[1].text(i, v + max(fps) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axes[1].set_xticks(x2); axes[1].set_xticklabels(l2)
        axes[1].set_ylabel("Valid Frames / s"); axes[1].set_title("Online Generation Throughput", fontweight="bold")
        axes[1].set_ylim(0, max(fps) * 1.18); axes[1].grid(axis="y", ls="--", alpha=0.35)

        axes[2].bar(x2, vram, color="#264653", width=0.52)
        axes[2].axhline(8188, color="#d62828", ls="--", lw=1.2, label="8 GB Limit")
        for i, v in enumerate(vram):
            axes[2].text(i, v + 120, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axes[2].set_xticks(x2); axes[2].set_xticklabels(l2)
        axes[2].set_ylabel("Peak VRAM (MiB)"); axes[2].set_title("Peak GPU VRAM", fontweight="bold")
        axes[2].set_ylim(0, 9000); axes[2].legend(loc="lower right", fontsize=8.5); axes[2].grid(axis="y", ls="--", alpha=0.35)

        fig.suptitle("M8.2 Paired Terrain Query & Online Generation Benchmark (RTX 4060)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "query_and_online_benchmark.png")
        plt.close(fig)

    # 图 2：E2 各工况通过情况与采样拒绝分布
    r_csv = out_dir / "reference_validation/reference_validation.csv"
    s_csv = out_dir / "sampling/sampling_distribution.csv"
    if r_csv.is_file() and s_csv.is_file():
        with r_csv.open(encoding="utf-8") as f:
            r_rows = list(csv.DictReader(f))
        with s_csv.open(encoding="utf-8") as f:
            s_rows = [r for r in csv.DictReader(f) if r["category"] == "rejection"]

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
        names = [r["case"] for r in r_rows]
        passed = [int(r["passed"]) for r in r_rows]
        colors = ["#2a9d8f" if p else "#e63946" for p in passed]
        y_pos = np.arange(len(names))
        ratios = [int(r["consumed_ticks"]) / max(int(r["expected_ticks"]), 1) * 100.0 for r in r_rows]
        axes[0].barh(y_pos, ratios, color=colors)
        axes[0].set_yticks(y_pos); axes[0].set_yticklabels(names, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Completed Reference Horizon (%)")
        axes[0].set_title("E2 Reference Generation Pass / Fail Breakdown", fontweight="bold")
        axes[0].set_xlim(0, 112); axes[0].grid(axis="x", ls="--", alpha=0.35)

        if s_rows:
            r_lbl = [r["metric"] for r in s_rows]
            r_cnt = [int(r["accepted_count"]) for r in s_rows]
            axes[1].bar(np.arange(len(r_lbl)), r_cnt, color="#f4a261", width=0.55)
            axes[1].set_xticks(np.arange(len(r_lbl))); axes[1].set_xticklabels(r_lbl, rotation=20, ha="right", fontsize=8.5)
            axes[1].set_ylabel("Rejection Count"); axes[1].set_title("Goal-first Sampler Rejection Reasons", fontweight="bold")
            axes[1].grid(axis="y", ls="--", alpha=0.35)
        else:
            axes[1].text(0.5, 0.5, "0 Sampler Rejections", ha="center", va="center", fontsize=12)
            axes[1].set_title("Goal-first Sampler Rejection Reasons", fontweight="bold")

        fig.tight_layout()
        fig.savefig(fig_dir / "sampling_and_feasibility.png")
        plt.close(fig)


def render_all_media(out_dir: Path, cfg: dict[str, Any], device: str):
    """一键渲染全部 4 个 1080p 验证视频与汇总图表。"""
    npz_ref = out_dir / "reference_validation/media_tracks.npz"
    if npz_ref.is_file():
        cases = _load_media_cases(npz_ref)
        render_video_1_goal_first(out_dir, cases)
        render_video_2_reference(out_dir, cases)
        render_video_3_query_comparison(out_dir, cases, cfg, device)
    render_video_4_newton(out_dir)
    render_summary_figures(out_dir)
    print("[MEDIA DONE] 全部 4 个 1080p 视频与汇总图表已渲染完成", flush=True)
