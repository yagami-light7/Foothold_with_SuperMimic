"""M8.3 1080p 25fps 对比视频与定量消融图表渲染模块。

输出图表（outputs/m8_3/figures/）：
1. wm_prediction_comparison.png — A (Dense) vs B (Sparse) 1/4/8/16/32 步多步预测误差与接触 F1 曲线
2. abc_learning_curves.png      — A/B/C 学习曲线（有效 Transition 横轴：Reward、WM Loss、Actor Grad Norm、Cut Rate / Effective Horizon）
3. eval_and_throughput.png      — 独立 Holdout 严格落脚率/跌倒率/生存步数 + B32–B512 训练耗时与显存对比

输出 1080p 25fps 视频（outputs/m8_3/videos/）：
1. abc_comparison.mp4           — A/B/C 同场景、同视角、同初始状态并排运动对比（含成功与失败案例）
2. wm_gt_vs_pred_contact.mp4    — Ground Truth vs A/B WM 多步开环预测 + 接触概率 vs 真实 Newton 接触对比
3. gradient_cut_and_grids.mp4   — Root Grid / Sole Grid 动态查询 + Contact-event Gradient Cut 触发可视化（标注触发时刻、Unsupported Share、有效 Horizon 与 Critic Bootstrap）
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from roban_newton_validation.media import VideoWriter

from .m37_video import BOLD, FONT
from .m71_media import _draw
from .m82_media import _decorate_cylinders, _fig_to_pil, _make_clean_mujoco_scene
from .m82_terrain import AnalyticCylinderTerrain, CylinderSnapshot
from .m83_networks import compute_tgi_unsupported_share, detect_contact_cut_events
from .robot import RobanModel

W, H, FPS, DT = 1920, 1080, 25, 0.02
GROUP_COLORS = {
    "A_dense": "#457b9d",
    "B_sparse": "#2a9d8f",
    "C_sparse_cut": "#e76f51",
    "C_sparse_delayed_cut": "#e76f51",
    "Init_M76_NoTerrain": "#94a3b8",
}
GROUP_LABELS = {
    "A_dense": "A: Dense CNN WM",
    "B_sparse": "B: TGI Sparse WM",
    "C_sparse_cut": "C: Sparse WM + GradCut",
    "C_sparse_delayed_cut": "C: Sparse + Delayed Cut",
    "Init_M76_NoTerrain": "Init (Zero-shot)",
}


def _fonts():
    return (
        ImageFont.truetype(BOLD, 32),
        ImageFont.truetype(BOLD, 21),
        ImageFont.truetype(FONT, 18),
        ImageFont.truetype(FONT, 15),
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# =============================================================================
# 1. 定量汇总图表（3 张清晰无重叠汇总图）
# =============================================================================

def render_m83_figures(out_dir: Path):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 图 1：WM 1/4/8/16/32 步多步预测误差与接触 F1 对比
    wm_h = _read_csv(out_dir / "wm_pretraining/wm_horizon_rmse.csv")
    if wm_h:
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=160)
        for wm_t, lbl, col in (("dense", "A: Dense 41x31 CNN WM", "#457b9d"), ("sparse", "B: TGI Sparse 68D WM", "#2a9d8f")):
            sub = [r for r in wm_h if r["wm_type"] == wm_t]
            hs = [int(r["horizon"]) for r in sub]
            axes[0].plot(hs, [float(r["foot_pos_rmse_mm"]) for r in sub], "o-", lw=2, color=col, label=lbl)
            axes[1].plot(hs, [float(r["root_pos_rmse_mm"]) for r in sub], "o-", lw=2, color=col, label=lbl)
            axes[2].plot(hs, [float(r["contact_f1"]) for r in sub], "s-", lw=2, color=col, label=lbl)
        axes[0].set_title("Open-Loop Foot Pos RMSE", fontweight="bold"); axes[0].set_ylabel("RMSE (mm)")
        axes[1].set_title("Open-Loop Root Pos RMSE", fontweight="bold"); axes[1].set_ylabel("RMSE (mm)")
        axes[2].set_title("Contact Prediction F1", fontweight="bold"); axes[2].set_ylabel("F1 Score"); axes[2].set_ylim(0, 1.05)
        for ax in axes:
            ax.set_xlabel("Rollout Horizon (steps)"); ax.set_xticks([1, 4, 8, 16, 32])
            ax.grid(ls="--", alpha=0.35); ax.legend(fontsize=8.5)
        fig.suptitle("M8.3 Phase 3: Fair Pretrained World Model Open-Loop Evaluation (A vs B)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "wm_prediction_comparison.png")
        plt.close(fig)

    # 图 2：A/B/C 联合 RL 学习曲线（有效 Transition 为横轴）
    groups = ("A_dense", "B_sparse", "C_sparse_cut")
    curves = {g: _read_csv(out_dir / "training" / g / "metrics.csv") for g in groups}
    if any(curves.values()):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
        for g in groups:
            rows = curves[g]
            if not rows:
                continue
            tx = [int(r["valid_transitions"]) / 1e3 for r in rows]
            col, lbl = GROUP_COLORS[g], GROUP_LABELS[g]
            axes[0, 0].plot(tx, [float(r["mean_reward"]) for r in rows], lw=1.8, color=col, label=lbl)
            axes[0, 1].plot(tx, [float(r["wm_loss"]) for r in rows], lw=1.8, color=col, label=lbl)
            axes[1, 0].plot(tx, [float(r["pi_gradnorm"]) for r in rows], lw=1.6, color=col, label=lbl)
            axes[1, 1].plot(tx, [float(r["mean_effective_horizon"]) for r in rows], lw=1.8, color=col, label=lbl)
        axes[0, 0].set_title("Mean Step Reward vs Valid Transitions", fontweight="bold"); axes[0, 0].set_ylabel("Reward")
        axes[0, 1].set_title("World Model Dual-Head Loss", fontweight="bold"); axes[0, 1].set_ylabel("WM Loss")
        axes[1, 0].set_title("Actor BPTT Gradient Norm (Log Scale)", fontweight="bold"); axes[1, 0].set_ylabel("Grad Norm"); axes[1, 0].set_yscale("log")
        axes[1, 1].set_title("Mean Effective BPTT Horizon (H_max=16)", fontweight="bold"); axes[1, 1].set_ylabel("Steps"); axes[1, 1].set_ylim(0, 17.5)
        for ax in axes.flat:
            ax.set_xlabel("Valid Real Transitions (×10³)"); ax.grid(ls="--", alpha=0.35); ax.legend(fontsize=8.5)
        fig.suptitle("M8.3 Paired A/B/C Joint Reinforcement Learning Curves", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "abc_learning_curves.png")
        plt.close(fig)

    # 图 3：独立 Holdout 严格落脚率/跌倒率 + Preflight 端到端单轮耗时对比
    ev_sum = _read_csv(out_dir / "evaluation/holdout_summary.csv")
    bench = [r for r in _read_csv(out_dir / "benchmarks/abc_timing_breakdown.csv") if r.get("status") == "OK"]
    if ev_sum or bench:
        if ev_sum:
            fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=160)
            names = [GROUP_LABELS.get(r["group"], r["group"]) for r in ev_sum]
            x = np.arange(len(names))
            cols = [GROUP_COLORS.get(r["group"], "#64748b") for r in ev_sum]
            strict = [float(r["strict_footstep_rate"]) * 100.0 if r["strict_footstep_rate"] else np.nan for r in ev_sum]
            falls = [float(r["episode_fall_rate"]) * 100.0 for r in ev_sum]
            surv_steps = [float(r["mean_survived_steps"]) for r in ev_sum]
            covs = [float(r["support_coverage"]) * 100.0 for r in ev_sum]
            if np.isfinite(strict).any():
                axes[0].bar(x, strict, color=cols, width=0.52)
                for i, v in enumerate(strict):
                    axes[0].text(i, v + 2 if np.isfinite(v) else 2,
                                 f"{v:.1f}%" if np.isfinite(v) else "N/A",
                                 ha="center", fontsize=8.5, fontweight="bold")
                axes[0].set_ylabel("Strict Footstep Rate (%)"); axes[0].set_ylim(0, 115); axes[0].set_title("Holdout Strict Footstep Success", fontweight="bold")

                axes[1].bar(x, falls, color=cols, width=0.52)
                for i, v in enumerate(falls):
                    axes[1].text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
                axes[1].set_ylabel("Episode Fall Rate (%)"); axes[1].set_ylim(0, 115); axes[1].set_title("Holdout Episode Fall Rate", fontweight="bold")
            else:
                # 160-iter 本地小预算阶段全部未完成整序列（Strict=0%, Fall=100%），展示更具区分度的生存步数与支撑覆盖率
                axes[0].bar(x, surv_steps, color=cols, width=0.52)
                for i, v in enumerate(surv_steps):
                    axes[0].text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
                axes[0].set_ylabel("Mean Survived Steps (max=240)"); axes[0].set_ylim(0, max(surv_steps) * 1.25 + 5)
                axes[0].set_title("Holdout Survival Steps (Strict=0%, Fall=100%)", fontweight="bold", fontsize=10)

                axes[1].bar(x, covs, color=cols, width=0.52)
                for i, v in enumerate(covs):
                    axes[1].text(i, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
                axes[1].set_ylabel("Mean Support Coverage (%)"); axes[1].set_ylim(0, 112)
                axes[1].set_title("Holdout Sole Support Coverage", fontweight="bold", fontsize=10)
            axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
            axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=15, ha="right", fontsize=8)

            if bench:
                batches = sorted({int(r["batch"]) for r in bench})
                xb = np.arange(len(batches))
                bw = 0.25
                for gi, g in enumerate(("A_dense", "B_sparse", "C_sparse_cut")):
                    vals = []
                    for b in batches:
                        match = [r for r in bench if int(r["batch"]) == b and r["group"] == g]
                        vals.append(float(match[0]["total_iter_ms"]) if match else 0.0)
                    axes[2].bar(xb + (gi - 1) * bw, vals, bw, label=GROUP_LABELS[g], color=GROUP_COLORS[g])
                axes[2].set_xticks(xb); axes[2].set_xticklabels([f"B{b}" for b in batches])
                axes[2].set_ylabel("Total Iteration Time (ms)"); axes[2].set_title("A/B/C Iteration Time (RTX 4060)", fontweight="bold")
                axes[2].legend(fontsize=8)
            for ax in axes:
                ax.grid(axis="y", ls="--", alpha=0.35)
            fig.suptitle("M8.3 Holdout Performance & End-to-End Training Efficiency", fontsize=12, fontweight="bold")
        else:
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
            batches = sorted({int(r["batch"]) for r in bench})
            xb = np.arange(len(batches))
            bw = 0.25
            for gi, g in enumerate(("A_dense", "B_sparse", "C_sparse_cut")):
                t_vals, m_vals = [], []
                for b in batches:
                    match = [r for r in bench if int(r["batch"]) == b and r["group"] == g]
                    t_vals.append(float(match[0]["total_iter_ms"]) if match else 0.0)
                    m_vals.append(float(match[0]["peak_vram_mib"]) if match else 0.0)
                axes[0].bar(xb + (gi - 1) * bw, t_vals, bw, label=GROUP_LABELS[g], color=GROUP_COLORS[g])
                axes[1].bar(xb + (gi - 1) * bw, m_vals, bw, label=GROUP_LABELS[g], color=GROUP_COLORS[g])
            axes[0].set_xticks(xb); axes[0].set_xticklabels([f"B{b}" for b in batches])
            axes[0].set_ylabel("Total Iteration Time (ms)"); axes[0].set_title("End-to-End Iteration Time (ms)", fontweight="bold")
            axes[1].set_xticks(xb); axes[1].set_xticklabels([f"B{b}" for b in batches])
            axes[1].set_ylabel("Peak VRAM (MiB)"); axes[1].set_title("Peak VRAM Footprint (RTX 4060 8 GB)", fontweight="bold")
            for ax in axes:
                ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=8.5)
            fig.suptitle("M8.3 Phase 6 Preflight: A / B / C Training Efficiency & VRAM (B32–B256)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "eval_and_throughput.png")
        plt.close(fig)


# =============================================================================
# 2. 视频 1：abc_comparison.mp4 — A/B/C 同场景并排运动对比
# =============================================================================

def render_video_abc_comparison(out_dir: Path, media_tracks: dict[str, dict[str, np.ndarray]], *,
                                milestone="M8.3", seed=83099, filename="abc_comparison.mp4", max_frames=200,
                                scenes=None):
    avail = list(media_tracks)
    if not avail:
        return
    # 子版本可能仅复用这一项，避免显示与实际任务无关的进度。
    print(f"[{milestone}] 开始渲染 {filename}", flush=True)
    robot = RobanModel()
    fonts = _fonts()
    v_path = out_dir / "videos" / filename
    v_path.parent.mkdir(parents=True, exist_ok=True)
    if v_path.is_file():
        v_path.unlink()

    panel_w, panel_h = 612, 860
    scene = _make_clean_mujoco_scene(robot, 128.0, (panel_w, panel_h), distance=2.25, elevation=-24.0)
    # 选取 3 个代表性 Holdout 场景：等高直行(0)、连续上升(1)、随机高度(3)
    sc_list = [(0, "Holdout 0: Flat Equal Cylinders"), (1, "Holdout 1: Continuous Up (+2~3.5cm)"), (3, "Holdout 3: Random Height (±4cm)")]

    with VideoWriter(v_path, W, H, FPS) as writer:
        for sc_idx, sc_title in (sc_list if scenes is None else scenes):
            # 取三组中最长有效帧数，已跌倒的组定格在末帧并显式标注，避免短命组截断其它组的完整演示
            n_frames = max(media_tracks[g]["root_pos"].shape[0] for g in avail)
            for i in range(0, min(n_frames, max_frames) if max_frames else n_frames, 2):
                img = Image.new("RGB", (W, H), "#0f172a")
                draw = ImageDraw.Draw(img)
                draw.text((28, 16), f"{milestone} Paired Holdout | {sc_title}", font=fonts[0], fill="#f8fafc")
                draw.text((28, 56), f"Same initial state, seed {seed}, same cylinders | t = {i * DT:.2f}s (step {i+1}/{n_frames})", font=fonts[2], fill="#94a3b8")

                for col_i, g in enumerate(avail):
                    d = media_tracks[g]
                    g_len = int(d["survived_steps"][sc_idx]) if "survived_steps" in d else len(d["root_pos"])
                    gi = min(i, max(g_len - 1, 0))
                    ended = i >= g_len
                    x0 = 24 + col_i * (panel_w + 18)
                    poses = dict(
                        root_position=d["root_pos"][:, sc_idx],
                        root_quaternion=d["root_quat"][:, sc_idx],
                        joint_position=d["joint_pos"][:, sc_idx],
                    )
                    center = poses["root_position"][gi]
                    scene.camera.lookat[:] = center + np.array([0.12, 0.0, -0.25])
                    deco = lambda v, dd=d, idx=gi, si=sc_idx: _decorate_cylinders(
                        v, dd["cyl_cx"][idx, si], dd["cyl_cy"][idx, si], dd["cyl_tz"][idx, si],
                        dd["cyl_bz"][idx, si], dd["cyl_r"][idx, si], dd["cyl_act"][idx, si],
                        dd["cyl_st"][idx, si], sole=dd["foot_pos"][idx, si],
                    )
                    frame_rgb = _draw(scene, poses, gi, (), shadows=True, decorate=deco, follow=False)
                    img.paste(Image.fromarray(frame_rgb), (x0, 130))
                    # 顶部标签栏
                    hdr_col = "#991b1b" if ended else GROUP_COLORS[g]
                    draw.rectangle([x0, 92, x0 + panel_w, 128], fill=hdr_col)
                    tf = d["top_force"][gi, sc_idx]
                    rc = d["real_contact"][gi, sc_idx]
                    suffix = f" [ENDED @{g_len}]" if ended else f" | F=({tf[0]:.0f},{tf[1]:.0f})N"
                    draw.text((x0 + 10, 98), f"{GROUP_LABELS[g]} | C=({int(rc[0])},{int(rc[1])}){suffix}", font=fonts[3], fill="#ffffff")
                    # 底部状态条
                    draw.text((x0 + 8, 1002), f"Root Z={center[2]:.2f}m | X={center[0]:.2f}m | Step {gi+1}/{g_len}", font=fonts[2], fill="#cbd5e1")
                arr = np.asarray(img)
                writer.write(arr)
    scene.renderer.close()


# =============================================================================
# 3. 视频 2：wm_gt_vs_pred_contact.mp4 — GT vs A/B WM 多步开环预测与接触对比
# =============================================================================

def render_video_wm_comparison(out_dir: Path):
    npz_p = out_dir / "wm_pretraining/wm_eval_rollout.npz"
    if not npz_p.is_file():
        return
    print("[M8.3 MEDIA 2/3] 渲染 wm_gt_vs_pred_contact.mp4...", flush=True)
    with np.load(npz_p, allow_pickle=False) as arc:
        raw = {k: arc[k] for k in arc.files}
    if "A_dense/pred_root_pos" not in raw or "B_sparse/pred_root_pos" not in raw:
        return

    robot = RobanModel()
    fonts = _fonts()
    v_path = out_dir / "videos/wm_gt_vs_pred_contact.mp4"
    v_path.parent.mkdir(parents=True, exist_ok=True)
    if v_path.is_file():
        v_path.unlink()
    scene = _make_clean_mujoco_scene(robot, 126.0, (580, 620), distance=2.1, elevation=-22.0)

    T = raw["A_dense/pred_root_pos"].shape[0]
    cx, cy, tz, bz, r, act = (raw[f"A_dense/{k}"][0] for k in ("cyl_cx", "cyl_cy", "cyl_tz", "cyl_bz", "cyl_r", "cyl_act"))
    st_dummy = np.full(len(cx), 2, dtype=np.int64)

    with VideoWriter(v_path, W, H, FPS) as writer:
        # 放慢播放（每步重复 4 帧），让 32 步开环轨迹与接触跳变清晰可见
        for i in range(T):
            img = Image.new("RGB", (W, H), "#0f172a")
            draw = ImageDraw.Draw(img)
            draw.text((28, 16), f"M8.3 Open-Loop World Model Prediction (H={T} steps) | GT vs A (Dense) vs B (Sparse)", font=fonts[0], fill="#f8fafc")
            draw.text((28, 56), f"Step {i+1}/{T} (t = {(i+1)*DT:.2f}s) | Terrain Re-queried from Predicted State at Every Step", font=fonts[2], fill="#94a3b8")

            panels = [
                ("Ground Truth (Newton)", raw["A_dense/gt_root_pos"][:, 0], raw["A_dense/gt_root_quat"][:, 0], raw["A_dense/gt_joint_pos"][:, 0], raw["A_dense/gt_foot_pos"][:, 0], "#22c55e"),
                ("A: Dense CNN WM Pred", raw["A_dense/pred_root_pos"][:, 0], raw["A_dense/pred_root_quat"][:, 0], raw["A_dense/pred_joint_pos"][:, 0], raw["A_dense/pred_foot_pos"][:, 0], "#457b9d"),
                ("B: TGI Sparse WM Pred", raw["B_sparse/pred_root_pos"][:, 0], raw["B_sparse/pred_root_quat"][:, 0], raw["B_sparse/pred_joint_pos"][:, 0], raw["B_sparse/pred_foot_pos"][:, 0], "#2a9d8f"),
            ]
            gt_center = raw["A_dense/gt_root_pos"][i, 0]
            for pi, (title, rp, rq, jq, fp, col) in enumerate(panels):
                x0 = 24 + pi * 628
                scene.camera.lookat[:] = gt_center + np.array([0.1, 0.0, -0.25])
                poses = dict(root_position=rp, root_quaternion=rq, joint_position=jq)
                deco = lambda v, fpt=fp[i]: _decorate_cylinders(v, cx, cy, tz, bz, r, act, st_dummy, sole=fpt)
                img.paste(Image.fromarray(_draw(scene, poses, i, (), shadows=True, decorate=deco, follow=False)), (x0, 128))
                draw.rectangle([x0, 92, x0 + 580, 126], fill=col)
                draw.text((x0 + 12, 98), title, font=fonts[2], fill="#ffffff")

            # 下方：真实 Newton Contact vs A/B WM Contact 预测概率曲线 + 足端误差曲线
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.6, 3.0), dpi=100, facecolor="#1e293b")
            t_ax = np.arange(1, i + 2)
            gt_c = raw["A_dense/gt_c_true"][: i + 1, 0]
            pa_c = raw["A_dense/pred_c_prob"][: i + 1, 0]
            pb_c = raw["B_sparse/pred_c_prob"][: i + 1, 0]
            ax1.step(t_ax, gt_c[:, 0], where="post", color="#22c55e", lw=2.2, label="GT Left Contact")
            ax1.plot(t_ax, pa_c[:, 0], "--", color="#60a5fa", lw=1.8, label="A (Dense) Pred Prob")
            ax1.plot(t_ax, pb_c[:, 0], "-", color="#2dd4bf", lw=1.8, label="B (Sparse) Pred Prob")
            ax1.set_xlim(1, T); ax1.set_ylim(-0.08, 1.15); ax1.set_title("Left Foot Contact: Newton GT vs WM Prediction", color="#f8fafc", fontsize=11)
            ax1.legend(loc="upper right", fontsize=8.5)

            err_a = np.linalg.norm(raw["A_dense/pred_foot_pos"][: i + 1, 0] - raw["A_dense/gt_foot_pos"][: i + 1, 0], axis=-1).mean(axis=-1) * 1000.0
            err_b = np.linalg.norm(raw["B_sparse/pred_foot_pos"][: i + 1, 0] - raw["B_sparse/gt_foot_pos"][: i + 1, 0], axis=-1).mean(axis=-1) * 1000.0
            ax2.plot(t_ax, err_a, "o-", color="#60a5fa", lw=1.8, label="A: Dense CNN Foot Error (mm)")
            ax2.plot(t_ax, err_b, "s-", color="#2dd4bf", lw=1.8, label="B: TGI Sparse Foot Error (mm)")
            ax2.set_xlim(1, T); ax2.set_ylim(0, max(60.0, float(max(err_a.max(), err_b.max())) * 1.2))
            ax2.set_title("Cumulative Open-Loop Foot Position Error (mm)", color="#f8fafc", fontsize=11)
            ax2.legend(loc="upper left", fontsize=8.5)
            for ax in (ax1, ax2):
                ax.set_facecolor("#0f172a"); ax.tick_params(colors="#cbd5e1")
                ax.grid(ls="--", alpha=0.25)
            fig.tight_layout()
            img.paste(_fig_to_pil(fig), (24, 764))
            arr = np.asarray(img)
            for _ in range(4):
                writer.write(arr)
    scene.renderer.close()


# =============================================================================
# 4. 视频 3：gradient_cut_and_grids.mp4 — Root/Sole Grid + Contact-event Gradient Cut 可视化
# =============================================================================

def render_video_gradient_cut(out_dir: Path, cfg: dict[str, Any], m82_cfg: dict[str, Any], media_tracks: dict[str, dict[str, np.ndarray]], device: str):
    # 优先选轨迹足够长（>=25步）的 Sparse 策略以完整展示步态周期内 Root/Sole Grid 与 Cut 事件演化
    candidates = [g for g in ("C_sparse_cut", "B_sparse", "A_dense") if g in media_tracks]
    if not candidates:
        return
    key = max(candidates, key=lambda g: media_tracks[g]["root_pos"].shape[0])
    if "C_sparse_cut" in media_tracks and media_tracks["C_sparse_cut"]["root_pos"].shape[0] >= 25:
        key = "C_sparse_cut"
    print(f"[M8.3 MEDIA 3/3] 渲染 gradient_cut_and_grids.mp4 (轨迹来源={key})...", flush=True)
    d = media_tracks[key]
    sc_idx = 3  # holdout_random_height（含高低圆柱边缘与潜在悬空触地）
    n = min(140, d["root_pos"].shape[0])
    dev = torch.device(device)
    robot = RobanModel()
    fonts = _fonts()
    v_path = out_dir / "videos/gradient_cut_and_grids.mp4"
    v_path.parent.mkdir(parents=True, exist_ok=True)
    if v_path.is_file():
        v_path.unlink()
    scene = _make_clean_mujoco_scene(robot, 130.0, (920, 620), distance=2.1, elevation=-26.0)

    # 逐帧计算 Root Grid、Sole Grid、Unsupported Share 与 Contact-event Cut 得分
    rg_list, rv_list, sg_list, sv_list, unsp_list, c_list = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(n):
            snap = CylinderSnapshot(
                center_x=torch.tensor(d["cyl_cx"][i:i+1, sc_idx], device=dev, dtype=torch.float32),
                center_y=torch.tensor(d["cyl_cy"][i:i+1, sc_idx], device=dev, dtype=torch.float32),
                top_z=torch.tensor(d["cyl_tz"][i:i+1, sc_idx], device=dev, dtype=torch.float32),
                bottom_z=torch.tensor(d["cyl_bz"][i:i+1, sc_idx], device=dev, dtype=torch.float32),
                radius=torch.tensor(d["cyl_r"][i:i+1, sc_idx], device=dev, dtype=torch.float32),
                active=torch.tensor(d["cyl_act"][i:i+1, sc_idx], device=dev, dtype=torch.bool),
                support_id=torch.arange(d["cyl_cx"].shape[-1], device=dev, dtype=torch.long)[None],
                state=torch.tensor(d["cyl_st"][i:i+1, sc_idx], device=dev, dtype=torch.long),
                terrain_version=torch.zeros((1,), device=dev, dtype=torch.long),
                safety_floor_z=float(cfg["cylinder_pool"]["safety_floor_z_m"]),
            )
            terr = AnalyticCylinderTerrain(snap, dense_spec=m82_cfg["dense_heightmap"], sparse_spec=m82_cfg["sparse_terrain"])
            rp = torch.tensor(d["root_pos"][i:i+1, sc_idx], device=dev, dtype=torch.float32)
            rq = torch.tensor(d["root_quat"][i:i+1, sc_idx], device=dev, dtype=torch.float32)
            fp = torch.tensor(d["foot_pos"][i:i+1, sc_idx], device=dev, dtype=torch.float32)
            fq = rq[:, None, :].expand(-1, 2, -1)
            sp = terr.query_sparse_grid((rp, rq), (fp, fq), pose_source="actual")
            u = compute_tgi_unsupported_share(sp.sole_grid, sp.sole_valid)
            rg_list.append(sp.root_grid[0].cpu().numpy().reshape(7, 5))
            rv_list.append(sp.root_valid[0].cpu().numpy().reshape(7, 5))
            sg_list.append(sp.sole_grid[0].cpu().numpy().reshape(2, 5, 3))
            sv_list.append(sp.sole_valid[0].cpu().numpy().reshape(2, 5, 3))
            unsp_list.append(u[0].cpu().numpy())
            c_list.append(d["real_contact"][i, sc_idx].astype(np.float32))

    unsp_arr = np.stack(unsp_list, axis=0)  # [n, 2]
    c_arr = np.stack(c_list, axis=0)        # [n, 2]
    c_t = torch.tensor(c_arr[:, None, :], device=dev)
    u_t = torch.tensor(unsp_arr[:, None, :], device=dev)
    ev_m, sc_m, _ = detect_contact_cut_events(c_t, u_t, event_threshold=float(cfg["gradient_cut_cfg"]["event_threshold"]))
    ev_np = ev_m[:, 0].cpu().numpy()
    sc_np = sc_m[:, 0].cpu().numpy()
    poses = dict(root_position=d["root_pos"][:, sc_idx], root_quaternion=d["root_quat"][:, sc_idx], joint_position=d["joint_pos"][:, sc_idx])

    with VideoWriter(v_path, W, H, FPS) as writer:
        stride = 1 if n <= 75 else 2
        rep = 2 if n <= 75 else 1
        for i in range(0, n - 1, stride):
            # 计算以当前帧为起点的 16 步 BPTT 窗口是否触发截断及有效 Horizon
            win_ev = ev_np[i : min(i + 16, n - 1)]
            trig = bool(win_ev.any())
            h_eff = int(np.argmax(win_ev)) if trig else len(win_ev)

            img = Image.new("RGB", (W, H), "#0f172a")
            draw = ImageDraw.Draw(img)
            hdr_c = "#fb7185" if trig else "#f8fafc"
            draw.text((24, 14), "M8.3 Dynamic Root/Sole Grid & Contact-event Gradient Cut Visualization", font=fonts[0], fill=hdr_c)
            draw.text(
                (24, 54),
                f"t={i*DT:.2f}s | Unsupported Share: L={unsp_arr[i,0]*100:.0f}% R={unsp_arr[i,1]*100:.0f}% | "
                f"Cut Triggered={trig} | Effective BPTT Horizon={h_eff}/16 | Critic Bootstrap at s_{h_eff}",
                font=fonts[2],
                fill="#fda4af" if trig else "#cbd5e1",
            )

            center = poses["root_position"][i]
            scene.camera.lookat[:] = center + np.array([0.12, 0.0, -0.25])
            deco = lambda v, idx=i: _decorate_cylinders(
                v, d["cyl_cx"][idx, sc_idx], d["cyl_cy"][idx, sc_idx], d["cyl_tz"][idx, sc_idx],
                d["cyl_bz"][idx, sc_idx], d["cyl_r"][idx, sc_idx], d["cyl_act"][idx, sc_idx],
                d["cyl_st"][idx, sc_idx], sole=d["foot_pos"][idx, sc_idx],
            )
            img.paste(Image.fromarray(_draw(scene, poses, i, (), shadows=True, decorate=deco, follow=False)), (24, 96))

            fig = plt.figure(figsize=(9.3, 9.4), dpi=100, facecolor="#1e293b")
            gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.0])
            ax_r = fig.add_subplot(gs[0, :])
            ax_sl = fig.add_subplot(gs[1, 0])
            ax_sr = fig.add_subplot(gs[1, 1])
            ax_ev = fig.add_subplot(gs[2, :])

            ax_r.imshow(np.where(rv_list[i], rg_list[i], np.nan).T, origin="lower", cmap="viridis", vmin=-0.15, vmax=0.15, aspect="auto")
            ax_r.set_title("TGI Root Grid (7x5 = 35, Heading-Aligned)", color="#f8fafc", fontsize=10.5)
            for ax_s, s_i, title in ((ax_sl, 0, "Left Sole Grid (5x3)"), (ax_sr, 1, "Right Sole Grid (5x3)")):
                ax_s.imshow(np.where(sv_list[i][s_i], sg_list[i][s_i] * 100, np.nan).T, origin="lower", cmap="coolwarm", vmin=-2, vmax=12, aspect="auto")
                for ix in range(5):
                    for iy in range(3):
                        ax_s.text(ix, iy, "OK" if sv_list[i][s_i, ix, iy] else "UNSP", color="white" if sv_list[i][s_i, ix, iy] else "#f87171", ha="center", va="center", fontsize=7.5, fontweight="bold")
                ax_s.set_title(f"{title} | Unsp={unsp_arr[i, s_i]*100:.0f}%", color="#f8fafc", fontsize=10)

            t_ax = np.arange(i + 1) * DT
            ax_ev.plot(t_ax, sc_np[: i + 1], color="#f97316", lw=1.8, label="Event Score = max(new_contact * unsp)")
            ax_ev.axhline(float(cfg["gradient_cut_cfg"]["event_threshold"]), color="#ef4444", ls="--", lw=1.2, label="Cut Threshold (0.30)")
            trig_idx = np.flatnonzero(ev_np[: i + 1])
            if len(trig_idx):
                ax_ev.scatter(trig_idx * DT, sc_np[trig_idx], color="#ef4444", s=45, zorder=5, label="Gradient Cut + Critic Bootstrap")
            ax_ev.set_xlim(0, n * DT); ax_ev.set_ylim(-0.05, 1.05)
            ax_ev.set_title(f"Contact-event Gradient Cut Monitor | Window H_eff = {h_eff}/16", color="#f8fafc", fontsize=10.5)
            ax_ev.legend(loc="upper right", fontsize=8)

            for ax in (ax_r, ax_sl, ax_sr, ax_ev):
                ax.set_facecolor("#0f172a"); ax.tick_params(colors="#cbd5e1", labelsize=8)
            fig.tight_layout()
            img.paste(_fig_to_pil(fig), (964, 96))

            draw.text((24, 748), "TGI-inspired Gradient Cut Semantics:", font=fonts[1], fill="#f8fafc")
            draw.text((24, 786), "• Cut boundary placed BEFORE unreliable transition k* (at state s_k*)", font=fonts[2], fill="#cbd5e1")
            draw.text((24, 822), "• Rewards j >= k* masked out — zero unreliable contact dynamics gradient", font=fonts[2], fill="#cbd5e1")
            draw.text((24, 858), "• Frozen Critic(s_k*) provides continuing Value-to-State bootstrap gradient", font=fonts[2], fill="#cbd5e1")
            arr = np.asarray(img)
            for _ in range(rep):
                writer.write(arr)
    scene.renderer.close()


def render_all_m83_media(out_dir: Path, cfg: dict[str, Any], m82_cfg: dict[str, Any], media_tracks: dict[str, dict[str, np.ndarray]], device: str = "cuda:0"):
    """一键渲染 M8.3 全部 3 张汇总图与 3 部 1080p 25fps 视频，并清理临时 npz 缓存。"""
    render_m83_figures(out_dir)
    render_video_abc_comparison(out_dir, media_tracks)
    render_video_wm_comparison(out_dir)
    render_video_gradient_cut(out_dir, cfg, m82_cfg, media_tracks, device)
    # 渲染完成后清理临时 WM rollout npz，遵守不保留多余中间产物要求
    tmp_npz = out_dir / "wm_pretraining/wm_eval_rollout.npz"
    if tmp_npz.is_file():
        tmp_npz.unlink()
    print("[M8.3 MEDIA DONE] 全部图表与 1080p 视频已渲染完成", flush=True)


def render_pretrain_media(out_dir: Path):
    """仅渲染 Phase 3/6 预训练与 Preflight 图表及 GT vs WM 对比视频，并清理临时 npz 缓存。"""
    render_m83_figures(out_dir)
    render_video_wm_comparison(out_dir)
    tmp_npz = out_dir / "wm_pretraining/wm_eval_rollout.npz"
    if tmp_npz.is_file():
        tmp_npz.unlink()
    print("[M8.3 PRETRAIN MEDIA DONE] Phase 3/6 图表与 WM 对比视频已渲染完成", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="M8.3 图表与视频渲染入口")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pretrain-only", action="store_true")
    a = p.parse_args()
    if a.pretrain_only:
        render_pretrain_media(a.output)
    else:
        render_m83_figures(a.output)
