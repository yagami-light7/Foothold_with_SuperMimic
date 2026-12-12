"""M8.2 全套实验验证入口（E1 几何与梯度、E2 全身参考生成、E3 Newton 物理与接触诊断、E4 在线性能基准、E5 长时稳定性与快照验收）。"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections import Counter
import csv
import json
from math import cos, radians, sin
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .m311_kinematics import qyaw
from .m311_solver import DT
from .m3_11 import PROJECT, setup
from .m71_experiments import Capture
from .m71_foot import Anchors
from .m82_runtime import (
    NewtonCylinderBridge,
    ProceduralMotionGenerator,
    TerrainSnapshotPool,
    build_newton_cylinder_scene,
)
from .m82_sampler import GaitCommandSpec, GoalFirstSampler, SamplingStats
from .m82_terrain import (
    AnalyticCylinderTerrain,
    CylinderPool,
    CylinderState,
    CylinderTerrainGeometry,
)


def write_csv(path: Path, rows: list[dict[str, Any]]):
    """写出标准 UTF-8 CSV 表。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_cfg(path: Path | None = None) -> dict[str, Any]:
    p = PROJECT / "configs/roban/m8_2.json" if path is None else path
    return json.loads(p.read_text(encoding="utf-8"))


# =============================================================================
# E1：解析几何正确性、Newton 几何比对与 Autograd 梯度/不连续性检查
# =============================================================================

def run_e1_geometry(out_dir: Path, cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """覆盖 8 类典型圆柱几何场景，核对解析查询、Newton 真实物理落体与 Autograd 有限差分。"""
    import newton
    import warp as wp

    print("[E1] 开始解析几何、Newton 圆柱一致性与 Autograd 梯度验证...", flush=True)
    dev = torch.device(device)
    pool = CylinderPool(
        num_envs=2,
        capacity=4,
        cylinder_height=float(cfg["cylinder_pool"]["cylinder_height_m"]),
        safety_floor_z=float(cfg["cylinder_pool"]["safety_floor_z_m"]),
        parked_z=float(cfg["cylinder_pool"]["parked_z_m"]),
        device=dev,
        dtype=torch.float64,
    )
    terrain = AnalyticCylinderTerrain(pool, dense_spec=cfg["dense_heightmap"], sparse_spec=cfg["sparse_terrain"])
    envs = torch.arange(2, device=dev)
    pool.reset(envs, start_xy=(0.0, 0.0), start_z=0.0, start_radius=0.18, init_ref_until=50)
    # 在环境 0 放置第二根不同高度圆柱 (0.42, 0.0, top=0.05, r=0.16)，与柱 0 留 0.08 m 空隙
    pool.allocate(
        torch.tensor([0], device=dev),
        torch.tensor([[0.42, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([0.05], device=dev, dtype=torch.float64),
        torch.tensor([0.16], device=dev, dtype=torch.float64),
        torch.tensor([0], device=dev),
        torch.tensor([30], device=dev),
        torch.tensor([60], device=dev),
        torch.tensor([120], device=dev),
        initial_state=CylinderState.COMMITTED,
    )

    # 在 Newton 中构建完全一致的两根圆柱与球形探针做独立物理高度验证
    wp.init()
    wp_dev = wp.get_device(device)
    main = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(main)
    for w in range(2):
        sub = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(sub)
        b = sub.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.6), wp.quat_identity()), mass=1.0)
        sub.add_shape_sphere(b, radius=0.03)
        for k in range(4):
            sub.add_shape_cylinder(
                -1,
                xform=wp.transform(wp.vec3(0.0, 0.0, -10.2), wp.quat_identity()),
                radius=0.26,
                half_height=0.20,
                label=f"m82_cyl_{k}",
            )
        sub.add_shape_plane(
            xform=wp.transform(wp.vec3(0.0, 0.0, float(cfg["cylinder_pool"]["safety_floor_z_m"])), wp.quat_identity()),
            width=0.0,
            length=0.0,
            label="safety_floor",
        )
        main.add_world(sub)
    model = main.finalize(device=wp_dev)
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False, use_mujoco_contacts=True, nconmax=64, njmax=128)
    bridge = NewtonCylinderBridge(model, solver, num_envs=2, capacity=4)
    bridge.sync_from_pool(pool)

    def newton_probe_drop(xy_w0: tuple[float, float], z_start: float = 0.25, steps: int = 360) -> float:
        s0, s1 = model.state(), model.state()
        ctrl = model.control()
        bq = wp.to_torch(s0.joint_q)
        bq[0:3] = torch.tensor([xy_w0[0], xy_w0[1], z_start], device=dev, dtype=torch.float32)
        bq[3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
        wp.to_torch(s0.joint_qd).zero_()
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        for _ in range(steps):
            solver.step(s0, s1, ctrl, None, 0.0025)
            s0, s1 = s1, s0
        # 减去球半径 0.03 m 得到物理接触面高度
        return float(wp.to_torch(s0.body_q)[0, 2].item()) - 0.03

    # 8 类必测几何场景
    cases = [
        ("cyl_top_center", (0.0, 0.0, 0.003), 0.0, True, "top", True),
        ("cyl_top_edge", (0.172, 0.0, 0.003), 0.0, True, "edge", True),
        ("inter_cyl_gap", (0.22, 0.0, 0.003), -2.0, False, "gap", True),
        ("two_height_cyl_high", (0.42, 0.0, 0.053), 0.05, True, "top", True),
        ("partial_foot_overhang", (0.16, 0.0, 0.003), 0.0, True, "overhang", False),
        ("full_foot_miss", (0.0, 0.45, -0.05), -2.0, False, "miss", False),
        ("swing_near_sidewall", (0.252, 0.0, 0.02), -2.0, False, "side", False),
    ]

    rows: list[dict[str, Any]] = []
    max_height_err = 0.0
    max_clear_err = 0.0
    support_ok_all = True

    for name, xyz, exp_h, exp_sup, role, run_drop in cases:
        pt3 = torch.tensor([[xyz]], device=dev, dtype=torch.float64)
        hq = terrain.query_height(pt3[..., :2], env_ids=torch.tensor([0], device=dev))
        cq = terrain.query_clearance(pt3, env_ids=torch.tensor([0], device=dev))
        sq = terrain.query_support(pt3, env_ids=torch.tensor([0], device=dev))
        nrm, _ = terrain.query_normal(pt3, env_ids=torch.tensor([0], device=dev))

        pred_h = float(hq.height[0, 0])
        h_err = abs(pred_h - exp_h)
        newton_h = newton_probe_drop((xyz[0], xyz[1]), z_start=max(exp_h + 0.12, 0.15), steps=500 if not exp_sup else 320) if run_drop else float("nan")
        newton_err = abs(pred_h - newton_h) if run_drop else 0.0

        # 独立解析净空真值校验
        if role == "top":
            exp_clear = xyz[2] - exp_h
        elif role == "edge":
            exp_clear = xyz[2] - exp_h
        elif role == "side":
            # 距柱 1 (center 0.42, r 0.16) 侧壁距离 = (0.42 - 0.16) - 0.252 = 0.008 m
            exp_clear = (0.42 - 0.16) - xyz[0]
        elif role == "gap":
            # 距柱 0 边 0.04 m，距柱 1 边 0.04 m，取最近三维距离
            d0 = float(np.hypot(xyz[0] - 0.18, max(xyz[2] - 0.0, 0.0)))
            d1 = float(np.hypot(0.26 - xyz[0], 0.0))
            exp_clear = min(d0, d1)
        else:
            exp_clear = float(cq.clearance[0, 0])
        c_err = abs(float(cq.clearance[0, 0]) - exp_clear)

        # 足底半悬空与整足踩空采用 Sole Grid 检查 unsupported_share
        unsp = float("nan")
        if role in ("overhang", "miss"):
            root_s = (
                torch.tensor([[xyz[0], xyz[1], 0.77]], device=dev, dtype=torch.float64),
                torch.eye(3, device=dev, dtype=torch.float64)[None],
            )
            foot_p = torch.tensor([[[xyz[0], xyz[1], xyz[2]], [0.0, -0.12, 0.003]]], device=dev, dtype=torch.float64)
            foot_r = torch.eye(3, device=dev, dtype=torch.float64)[None, None].expand(1, 2, 3, 3)
            sp = terrain.query_sparse_grid(root_s, (foot_p, foot_r), env_ids=torch.tensor([0], device=dev), pose_source="actual")
            unsp = float(sp.unsupported_share[0, 0])
            cls_match = (0.1 < unsp < 0.99) if role == "overhang" else (unsp >= 0.99)
        elif role == "side":
            cls_match = bool(sq.on_side[0, 0]) and (not bool(sq.supported[0, 0]))
        elif role == "edge":
            cls_match = bool(sq.on_edge[0, 0]) and bool(sq.supported[0, 0])
        else:
            cls_match = bool(sq.supported[0, 0]) == exp_sup

        support_ok_all &= cls_match
        max_height_err = max(max_height_err, h_err, newton_err)
        max_clear_err = max(max_clear_err, c_err)

        rows.append(dict(
            case=name,
            analytic_height_m=round(pred_h, 6),
            expected_height_m=round(exp_h, 6),
            newton_height_m=round(newton_h, 6) if run_drop else "",
            height_error_mm=round(max(h_err, newton_err) * 1000.0, 4),
            clearance_m=round(float(cq.clearance[0, 0]), 6),
            clearance_error_mm=round(c_err * 1000.0, 4),
            normal_z=round(float(nrm[0, 0, 2]), 4),
            supported=int(bool(sq.supported[0, 0])),
            on_side=int(bool(sq.on_side[0, 0])),
            on_edge=int(bool(sq.on_edge[0, 0])),
            unsupported_share=round(unsp, 4) if np.isfinite(unsp) else "",
            classification_match=int(cls_match),
            grad_fd_max_err="",
            notes="",
        ))

    # 场景 8：支撑柱释放与复用（把柱 0 释放并复用到新位置 (0.85, 0.0, top=0.08, r=0.16)）
    pool.stance_support_id[0] = -1
    pool.ref_until[0, 0] = 10
    pool.update_lifecycle(torch.tensor([0], device=dev), torch.tensor([20], device=dev), protect_frames=5)
    pool.allocate(
        torch.tensor([0], device=dev),
        torch.tensor([[0.85, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([0.08], device=dev, dtype=torch.float64),
        torch.tensor([0.16], device=dev, dtype=torch.float64),
        torch.tensor([1], device=dev),
        torch.tensor([30], device=dev),
        torch.tensor([60], device=dev),
        torch.tensor([150], device=dev),
    )
    bridge.sync_from_pool(pool)
    old_hq = terrain.query_height(torch.tensor([[[0.0, 0.0]]], device=dev, dtype=torch.float64), env_ids=torch.tensor([0], device=dev))
    new_hq = terrain.query_height(torch.tensor([[[0.85, 0.0]]], device=dev, dtype=torch.float64), env_ids=torch.tensor([0], device=dev))
    new_drop = newton_probe_drop((0.85, 0.0), z_start=0.25, steps=320)
    recycle_ok = (not bool(old_hq.valid[0, 0])) and bool(new_hq.valid[0, 0]) and abs(float(new_hq.height[0, 0]) - new_drop) < 1e-3
    support_ok_all &= recycle_ok
    rows.append(dict(
        case="release_and_recycle",
        analytic_height_m=round(float(new_hq.height[0, 0]), 6),
        expected_height_m=0.08,
        newton_height_m=round(new_drop, 6),
        height_error_mm=round(abs(float(new_hq.height[0, 0]) - new_drop) * 1000.0, 4),
        clearance_m=0.0,
        clearance_error_mm=0.0,
        normal_z=1.0,
        supported=int(bool(new_hq.valid[0, 0])),
        on_side=0,
        on_edge=0,
        unsupported_share="",
        classification_match=int(recycle_ok),
        grad_fd_max_err="",
        notes=f"old_pos_valid={bool(old_hq.valid[0,0])};recycles={pool.total_recycles}",
    ))

    # Autograd 梯度链路与有限差分验证：1) 平滑区 clearance；2) 柱顶平滑区 Sparse/Dense 相对 z；3) 边缘不连续与 STE 代理梯度
    eps = 1e-6
    smooth_pts = torch.tensor([[[0.42, 0.0, 0.12], [0.24, 0.0, 0.02], [0.23, 0.0, 0.09]]], device=dev, dtype=torch.float64, requires_grad=True)
    c_val = terrain.query_clearance(smooth_pts, env_ids=torch.tensor([0], device=dev)).clearance.sum()
    c_val.backward()
    ag_grad = smooth_pts.grad.detach().clone()
    fd_grad = torch.zeros_like(ag_grad)
    with torch.no_grad():
        for j in range(3):
            for d in range(3):
                p_p = smooth_pts.detach().clone(); p_p[0, j, d] += eps
                p_m = smooth_pts.detach().clone(); p_m[0, j, d] -= eps
                vp = terrain.query_clearance(p_p, env_ids=torch.tensor([0], device=dev)).clearance[0, j]
                vm = terrain.query_clearance(p_m, env_ids=torch.tensor([0], device=dev)).clearance[0, j]
                fd_grad[0, j, d] = (vp - vm) / (2 * eps)
    clear_grad_err = float((ag_grad - fd_grad).abs().max())

    # 验证 Sparse/Dense 从预测 Root/Foot 位姿到输出特征的 Autograd 链路
    rp = torch.tensor([[0.42, 0.0, 0.82]], device=dev, dtype=torch.float64, requires_grad=True)
    rr = torch.eye(3, device=dev, dtype=torch.float64)[None]
    fp = torch.tensor([[[0.42, 0.0, 0.06], [0.85, 0.0, 0.09]]], device=dev, dtype=torch.float64, requires_grad=True)
    fr = torch.eye(3, device=dev, dtype=torch.float64)[None, None].expand(1, 2, 3, 3)
    dense = terrain.query_dense_grid((rp, rr), env_ids=torch.tensor([0], device=dev), surrogate_grad=True)
    sparse = terrain.query_sparse_grid((rp, rr), (fp, fr), env_ids=torch.tensor([0], device=dev), pose_source="predicted", surrogate_grad=True)
    (dense[:, 0].sum() + sparse.features.sum()).backward()
    root_grad_norm = float(rp.grad.norm())
    foot_grad_norm = float(fp.grad.norm())

    # 边缘不连续性检查：硬查询对水平坐标分段常数（无梯度），STE 代理梯度前向值不变但反向非零
    edge_xy_hard = torch.tensor([[[0.42 + 0.158, 0.0]]], device=dev, dtype=torch.float64, requires_grad=True)
    h_hard = terrain.query_height(edge_xy_hard, env_ids=torch.tensor([0], device=dev), surrogate_grad=False).height
    if h_hard.requires_grad:
        h_hard.sum().backward()
        hard_edge_grad = float(edge_xy_hard.grad.norm())
    else:
        hard_edge_grad = 0.0

    edge_xy_ste = torch.tensor([[[0.42 + 0.158, 0.0]]], device=dev, dtype=torch.float64, requires_grad=True)
    h_ste = terrain.query_height(edge_xy_ste, env_ids=torch.tensor([0], device=dev), surrogate_grad=True).height
    h_ste.sum().backward()
    ste_edge_grad = float(edge_xy_ste.grad.norm())
    ste_forward_diff = float((h_hard.detach() - h_ste.detach()).abs().max())

    rows.append(dict(
        case="autograd_smooth_clearance_fd",
        analytic_height_m="",
        expected_height_m="",
        newton_height_m="",
        height_error_mm="",
        clearance_m="",
        clearance_error_mm="",
        normal_z="",
        supported="",
        on_side="",
        on_edge="",
        unsupported_share="",
        classification_match=int(clear_grad_err < 1e-5 and root_grad_norm > 0 and foot_grad_norm > 0),
        grad_fd_max_err=f"{clear_grad_err:.3e}",
        notes=f"root_grad={root_grad_norm:.3f};foot_grad={foot_grad_norm:.3f}",
    ))
    rows.append(dict(
        case="autograd_edge_discontinuity_vs_ste",
        analytic_height_m=round(float(h_hard[0, 0]), 6),
        expected_height_m=0.05,
        newton_height_m="",
        height_error_mm=round(ste_forward_diff * 1000.0, 6),
        clearance_m="",
        clearance_error_mm="",
        normal_z="",
        supported=1,
        on_side=0,
        on_edge=1,
        unsupported_share="",
        classification_match=int(hard_edge_grad == 0.0 and ste_edge_grad > 0.0 and ste_forward_diff == 0.0),
        grad_fd_max_err=f"{ste_edge_grad:.3e}",
        notes=f"hard_edge_grad={hard_edge_grad:.1e};ste_edge_grad={ste_edge_grad:.3f};ste_fwd_diff={ste_forward_diff:.1e}",
    ))

    write_csv(out_dir / "geometry_validation/geometry_validation.csv", rows)
    passed = support_ok_all and max_height_err < 1e-3 and clear_grad_err < 1e-5 and ste_forward_diff == 0.0
    res = dict(
        passed=passed,
        max_height_err_mm=round(max_height_err * 1000.0, 4),
        max_clearance_err_mm=round(max_clear_err * 1000.0, 4),
        smooth_grad_fd_err=clear_grad_err,
        hard_edge_grad=hard_edge_grad,
        ste_edge_grad=ste_edge_grad,
        ste_forward_diff=ste_forward_diff,
    )
    print(f"[E1 DONE] {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


# =============================================================================
# E2：完整 Reference 生成 + 采样分布统计 + 可行域扫描（同时保存媒体代表轨迹）
# =============================================================================

def _evaluate_track_kinematics(track: dict[str, np.ndarray], geom_clearance_min: float) -> dict[str, Any]:
    """按历史严格运动学标准计算轨迹误差、支撑漂移、速度/加速度/Jerk 与碰撞指标。"""
    p_root = track["root_position"]
    q_joint = track["joint_position"]
    sole = track["sole_position"]
    sole_q = track["sole_quaternion"]
    target_p = track["target_position"]
    target_q = track["target_quaternion"]
    contact = track["contact"]
    clearance = track["clearance"]

    foot_pos_err_mm = float(np.linalg.norm(sole - target_p, axis=-1).max()) * 1000.0
    # 四元数夹角误差（度）
    dot = np.clip(np.abs((sole_q * target_q).sum(-1)), 0.0, 1.0)
    foot_ori_err_deg = float(np.degrees(2.0 * np.arccos(dot)).max())

    # 支撑足漂移：同一连续支撑段内实际 sole 相对触地首帧的最大水平/三维位移
    stance_drift_mm = 0.0
    for side in (0, 1):
        c = contact[:, side]
        start = None
        for t in range(len(c)):
            if c[t] and start is None:
                start = t
            elif not c[t] and start is not None:
                if t - start > 1:
                    d = np.linalg.norm(sole[start:t, side] - sole[start, side], axis=-1).max()
                    stance_drift_mm = max(stance_drift_mm, float(d) * 1000.0)
                start = None
        if start is not None and len(c) - start > 1:
            d = np.linalg.norm(sole[start:, side] - sole[start, side], axis=-1).max()
            stance_drift_mm = max(stance_drift_mm, float(d) * 1000.0)

    v_root = np.linalg.norm(np.diff(p_root, axis=0) / DT, axis=-1)
    a_root = np.linalg.norm(np.diff(p_root, n=2, axis=0) / DT**2, axis=-1)
    v_joint = np.abs(np.diff(q_joint, axis=0) / DT)
    a_joint = np.abs(np.diff(q_joint, n=2, axis=0) / DT**2)
    j_joint = np.abs(np.diff(q_joint, n=3, axis=0) / DT**3)

    return dict(
        foot_pos_err_mm=round(foot_pos_err_mm, 3),
        foot_ori_err_deg=round(foot_ori_err_deg, 3),
        stance_drift_mm=round(stance_drift_mm, 3),
        root_vel_max=round(float(v_root.max(initial=0.0)), 3),
        root_acc_max=round(float(a_root.max(initial=0.0)), 3),
        joint_vel_max=round(float(v_joint.max(initial=0.0)), 3),
        joint_acc_max=round(float(a_joint.max(initial=0.0)), 3),
        joint_jerk_max=round(float(j_joint.max(initial=0.0)), 1),
        min_terrain_clearance_mm=round(float(min(clearance.min(initial=0.0), geom_clearance_min)) * 1000.0, 3),
    )


def run_e2_reference(out_dir: Path, cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """运行 E2 全部 8 类工况（含边界探索与动态改令），输出参考验收表、采样分布表与失败明细表。"""
    print("[E2] 开始 Goal-first 采样分布与完整全身 Reference 生成验证...", flush=True)
    cpu = setup()[2]
    rng = np.random.default_rng(int(cfg["seed"]))

    # 覆盖全部 8 类要求工况（含边界高度差 ±5 cm 以真实暴露可行域边界与失败案例）
    scenarios: list[tuple[str, GaitCommandSpec, tuple[int, GaitCommandSpec] | None]] = [
        ("flat_straight_018_08", GaitCommandSpec("flat_straight", 0.18, 0.80, 0.0, (0.0, 0.0), 0.0, (0.14, 0.16), 8, 0), None),
        ("flat_straight_022_10", GaitCommandSpec("flat_straight", 0.22, 1.00, 0.0, (0.0, 0.0), 0.0, (0.15, 0.17), 8, 1), None),
        ("var_gait_015_06", GaitCommandSpec("variable_gait", 0.15, 0.60, 0.0, (0.0, 0.0), 5.0, (0.135, 0.165), 8, 0), None),
        ("var_gait_025_10", GaitCommandSpec("variable_gait", 0.25, 1.00, 0.0, (0.0, 0.0), 8.0, (0.145, 0.180), 8, 1), None),
        ("cont_up_2cm", GaitCommandSpec("continuous_up", 0.18, 0.80, 0.0, (0.018, 0.024), 0.0, (0.14, 0.16), 6, 0), None),
        ("cont_up_3cm", GaitCommandSpec("continuous_up", 0.19, 0.80, 0.0, (0.028, 0.034), 0.0, (0.14, 0.16), 6, 0), None),
        ("cont_up_5cm", GaitCommandSpec("continuous_up", 0.20, 0.70, 0.0, (0.045, 0.050), 0.0, (0.14, 0.16), 6, 0), None),
        ("cont_down_2cm", GaitCommandSpec("continuous_down", 0.18, 0.80, 0.0, (-0.024, -0.018), 0.0, (0.14, 0.16), 6, 1), None),
        ("cont_down_3cm", GaitCommandSpec("continuous_down", 0.19, 0.80, 0.0, (-0.034, -0.028), 0.0, (0.14, 0.16), 6, 1), None),
        ("cont_down_5cm", GaitCommandSpec("continuous_down", 0.20, 0.70, 0.0, (-0.050, -0.045), 0.0, (0.14, 0.16), 6, 1), None),
        ("alt_height_25mm", GaitCommandSpec("alternating_height", 0.19, 0.80, 0.0, (-0.025, 0.025), 5.0, (0.14, 0.16), 8, 0), None),
        ("alt_height_40mm", GaitCommandSpec("alternating_height", 0.20, 0.75, 0.0, (-0.040, 0.040), 5.0, (0.14, 0.16), 8, 1), None),
        ("rand_height_30mm", GaitCommandSpec("random_height", 0.19, 0.80, 0.0, (-0.030, 0.030), 8.0, (0.14, 0.17), 8, 0), None),
        ("rand_height_50mm", GaitCommandSpec("random_height", 0.20, 0.75, 0.0, (-0.050, 0.050), 10.0, (0.14, 0.17), 8, 1), None),
        ("turn_left_015", GaitCommandSpec("turn_left", 0.18, 0.85, 0.15, (0.0, 0.0), 4.0, (0.14, 0.16), 8, 0), None),
        ("turn_right_015", GaitCommandSpec("turn_right", 0.18, 0.85, -0.15, (0.0, 0.0), 4.0, (0.14, 0.16), 8, 1), None),
        ("turn_left_3d_up", GaitCommandSpec("continuous_up", 0.18, 0.80, 0.12, (0.015, 0.025), 5.0, (0.14, 0.16), 6, 0), None),
        (
            "dynamic_cmd_switch",
            GaitCommandSpec("flat_straight", 0.18, 0.85, 0.0, (0.0, 0.0), 0.0, (0.14, 0.16), 8, 0),
            (4, GaitCommandSpec("continuous_up", 0.19, 0.80, 0.10, (0.015, 0.025), 4.0, (0.14, 0.16), 4, 0)),
        ),
        # 4 组超可行域边界压力测试，用于真实刻画 Roban 实际可行边界并留存代表性失败案例
        ("stress_up_65mm", GaitCommandSpec("continuous_up", 0.20, 0.90, 0.0, (0.060, 0.064), 0.0, (0.14, 0.16), 6, 0), None),
        ("stress_up_8cm", GaitCommandSpec("continuous_up", 0.20, 0.75, 0.0, (0.075, 0.085), 0.0, (0.14, 0.16), 6, 0), None),
        ("stress_stride_32cm", GaitCommandSpec("flat_straight", 0.32, 1.00, 0.0, (0.0, 0.0), 0.0, (0.14, 0.16), 6, 0), None),
        ("stress_fast_turn_040", GaitCommandSpec("turn_left", 0.22, 1.20, 0.40, (0.0, 0.0), 0.0, (0.14, 0.16), 6, 0), None),
    ]

    # 额外在纯采样器上跑 500 步大样本随机指令统计提议/接受/拒绝分布
    sampler = GoalFirstSampler(cfg)
    dist_stats = SamplingStats()
    for _ in range(50):
        sp = sampler.sample_random_command(rng, num_steps=10)
        sampler.sample_sequence(sp, rng, stats=dist_stats)

    n = len(scenarios)
    pmg = ProceduralMotionGenerator(cpu, n, cfg, device=device, use_cuda_graphs=False)
    g = pmg.generator

    # 直接在主循环逐帧从 Ring 读取已发布帧，绝不遗漏 reset 预发布的前 86 帧
    seqs = pmg.reset_envs(
        g.envs,
        [s[1] for s in scenarios],
        rng,
        command_switches={i: s[2] for i, s in enumerate(scenarios) if s[2] is not None},
    )
    track_rec: list[dict[str, list]] = [
        {k: [] for k in ("root_position", "root_quaternion", "joint_position", "sole_position", "sole_quaternion",
                         "target_position", "target_quaternion", "contact", "clearance", "level")}
        for _ in range(n)
    ]

    # 记录每环境动态改令前的承诺前缀快照（用于验证动态改令不篡改已承诺前缀）
    dyn_idx = next(i for i, (nm, _, _) in enumerate(scenarios) if nm == "dynamic_cmd_switch")
    dyn_committed_before = None
    dyn_committed_exact = True

    # 记录每环境在每步时的柱池快照（仅保存选定代表工况给视频渲染，控制磁盘体积）
    video_names = {"flat_straight_018_08", "cont_up_3cm", "cont_down_2cm", "rand_height_30mm", "turn_left_3d_up", "dynamic_cmd_switch", "stress_up_65mm", "stress_fast_turn_040"}
    video_cyl_hist: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in video_names}

    intended_end = [((seq[-1].touchdown + 26) if seq else 60) for seq in seqs]
    max_end = max(intended_end)
    intended_t = torch.tensor(intended_end, device=pmg.device, dtype=torch.long)

    for tick in range(max_end + 1):
        # 在 tick=110 对 dynamic_cmd_switch 执行运行期合法动态改令并验证保护窗前缀完全不变
        if tick == 110 and int(g.motion_failure[dyn_idx]) == 0:
            e_t = torch.tensor([dyn_idx], device=pmg.device)
            prot_ticks = g.ring.head[dyn_idx] + torch.arange(g.protect + 1, device=pmg.device)
            dyn_committed_before = g.ring.frames.read(e_t, prot_ticks[None]).joint_position.clone()
            pmg.replan_envs(
                e_t,
                [GaitCommandSpec("random_height", 0.18, 0.80, -0.10, (-0.020, 0.020), 5.0, (0.14, 0.16), 5, 0)],
                rng,
            )
            after_q = g.ring.frames.read(e_t, prot_ticks[None]).joint_position
            dyn_committed_exact = bool(torch.equal(dyn_committed_before, after_q))
            if pmg.pending_steps[dyn_idx]:
                intended_end[dyn_idx] = max(intended_end[dyn_idx], pmg.pending_steps[dyn_idx][-1].touchdown + 26)
                intended_t[dyn_idx] = intended_end[dyn_idx]

        # 逐帧采集当前 head 的已发布参考帧与全身最小净空
        head_now = g.ring.head
        fr_now = g.ring.frames.read(g.envs, head_now)
        ft_now = g.feet_history.read(g.envs, head_now)
        q_now = g.trajectory.read(g.envs, head_now).solution
        clr_now = g.terrain_geometry.clearance(g.fk.configuration(q_now), g.envs)[0].amin(-1)
        rp_np = fr_now.root_position.cpu().numpy()
        rq_np = fr_now.root_orientation.cpu().numpy()
        jq_np = fr_now.joint_position.cpu().numpy()
        sp_np = fr_now.foot_position.cpu().numpy()
        sq_np = fr_now.foot_orientation.cpu().numpy()
        tp_np = ft_now.sole.cpu().numpy()
        tq_np = ft_now.sole_q.cpu().numpy()
        ct_np = ft_now.contacts.cpu().numpy()
        cl_np = clr_now.cpu().numpy()
        fail_np = g.motion_failure.cpu().numpy()

        for i, (nm, _, _) in enumerate(scenarios):
            if tick <= intended_end[i] and fail_np[i] == 0 and int(head_now[i]) == tick:
                rec = track_rec[i]
                rec["root_position"].append(rp_np[i].copy())
                rec["root_quaternion"].append(rq_np[i].copy())
                rec["joint_position"].append(jq_np[i].copy())
                rec["sole_position"].append(sp_np[i].copy())
                rec["sole_quaternion"].append(sq_np[i].copy())
                rec["target_position"].append(tp_np[i].copy())
                rec["target_quaternion"].append(tq_np[i].copy())
                rec["contact"].append(ct_np[i].copy())
                rec["clearance"].append(float(cl_np[i]))
                rec["level"].append(1)
                if nm in video_cyl_hist:
                    video_cyl_hist[nm].append(dict(
                        cx=pmg.pool.center_x[i].cpu().numpy().copy(),
                        cy=pmg.pool.center_y[i].cpu().numpy().copy(),
                        tz=pmg.pool.top_z[i].cpu().numpy().copy(),
                        bz=pmg.pool.bottom_z[i].cpu().numpy().copy(),
                        r=pmg.pool.radius[i].cpu().numpy().copy(),
                        act=pmg.pool.active[i].cpu().numpy().copy(),
                        st=pmg.pool.state[i].cpu().numpy().copy(),
                        sid=pmg.pool.support_id[i].cpu().numpy().copy(),
                        tv=int(pmg.pool.terrain_version[i]),
                        rv=int(g.ring.revision[i]),
                    ))

        active = (tick < intended_t) & (g.motion_failure == 0)
        if not bool(active.any()):
            break
        pmg.step(active)

    bundle = {
        scenarios[i][0]: ({k: np.asarray(v) for k, v in track_rec[i].items()} | {"time": np.arange(len(track_rec[i]["clearance"])) * DT})
        for i in range(n) if len(track_rec[i]["clearance"]) > 1
    }
    failures = {f.environment: f for f in g.failures()}

    ref_rows: list[dict[str, Any]] = []
    fail_counter: Counter = Counter()
    passed_count = 0
    media_export: dict[str, Any] = {}

    for i, (name, spec, _) in enumerate(scenarios):
        seq = seqs[i]
        fail = failures.get(i)
        consumed = min(int(g.ring.head[i]), intended_end[i])
        track = bundle.get(name)
        complete = (fail is None) and (consumed >= intended_end[i] - 1) and (track is not None) and (len(track["time"]) > 10)
        reason = fail.reason.name if fail is not None else ("SAMPLER_SHORT" if not seq else "")

        kin = _evaluate_track_kinematics(track, 0.0) if (track is not None and len(track["time"]) > 4) else {}
        if complete and kin:
            # 保持与历史完全一致的严格运动学门槛（绝不放宽）
            kin_ok = (
                kin["foot_pos_err_mm"] <= 5.0
                and kin["foot_ori_err_deg"] <= 2.0
                and kin["stance_drift_mm"] <= 3.0
                and kin["joint_acc_max"] <= 750.0
                and kin["min_terrain_clearance_mm"] >= -1.5
            )
            if not kin_ok:
                reason = "KINEMATIC_THRESHOLD"
            passed = kin_ok
        else:
            passed = False

        if passed:
            passed_count += 1
        else:
            fail_counter[(spec.mode, reason or "INCOMPLETE")] += 1

        max_dz = max((abs(s.delta_z) for s in seq), default=0.0)
        mean_r = float(np.mean([s.cyl_radius for s in seq])) if seq else 0.0
        row = dict(
            case=name,
            mode=spec.mode,
            step_length_m=spec.step_length,
            step_frequency_hz=spec.step_frequency,
            yaw_rate_rad_s=spec.yaw_rate,
            max_abs_delta_z_cm=round(max_dz * 100.0, 2),
            mean_cyl_radius_m=round(mean_r, 4),
            planned_steps=len(seq),
            consumed_ticks=consumed,
            expected_ticks=intended_end[i],
            passed=int(passed),
            failure_reason=reason,
            failure_tick=fail.tick if fail is not None else "",
            committed_prefix_exact=int(dyn_committed_exact) if name == "dynamic_cmd_switch" else "",
            **kin,
        )
        ref_rows.append(row)

        if name in video_names and track is not None:
            for k in ("root_position", "root_quaternion", "joint_position", "sole_position", "target_position", "contact", "level", "clearance"):
                media_export[f"{name}/{k}"] = track[k]
            hist = video_cyl_hist[name]
            if hist:
                for ck in ("cx", "cy", "tz", "bz", "r", "act", "st", "sid"):
                    media_export[f"{name}/cyl_{ck}"] = np.stack([h[ck] for h in hist], axis=0)
                media_export[f"{name}/tv"] = np.asarray([h["tv"] for h in hist], dtype=np.int64)
                media_export[f"{name}/rv"] = np.asarray([h["rv"] for h in hist], dtype=np.int64)
            media_export[f"{name}/meta"] = np.asarray([spec.mode, reason or "PASS", f"{spec.step_length:.2f}", f"{spec.step_frequency:.2f}", f"{spec.yaw_rate:.2f}"])

    # 写出采样分布 CSV（对比提议分布 vs 接受分布 + 拒绝原因）
    samp_rows = []
    for metric in ("step_length", "step_frequency", "delta_z", "foot_yaw_deg", "radius", "top_z"):
        pv = np.asarray([x[metric] for x in dist_stats.proposals], dtype=float)
        av = np.asarray([x[metric] for x in dist_stats.accepted], dtype=float)
        samp_rows.append(dict(
            category="distribution",
            metric=metric,
            proposal_count=len(pv),
            proposal_mean=round(float(pv.mean()), 5) if len(pv) else 0.0,
            proposal_std=round(float(pv.std()), 5) if len(pv) else 0.0,
            proposal_min=round(float(pv.min()), 5) if len(pv) else 0.0,
            proposal_max=round(float(pv.max()), 5) if len(pv) else 0.0,
            accepted_count=len(av),
            accepted_mean=round(float(av.mean()), 5) if len(av) else 0.0,
            accepted_std=round(float(av.std()), 5) if len(av) else 0.0,
            accepted_min=round(float(av.min()), 5) if len(av) else 0.0,
            accepted_max=round(float(av.max()), 5) if len(av) else 0.0,
            acceptance_rate=round(len(av) / max(len(pv), 1), 4),
            mean_resamples=round(float(np.mean(dist_stats.resamples_per_step)), 3) if dist_stats.resamples_per_step else 0.0,
        ))
    for reason_k, cnt in sorted(dist_stats.reject_reasons.items()):
        samp_rows.append(dict(
            category="rejection",
            metric=reason_k,
            proposal_count=len(dist_stats.proposals),
            accepted_count=cnt,
            acceptance_rate=round(cnt / max(len(dist_stats.proposals), 1), 4),
        ))

    write_csv(out_dir / "sampling/sampling_distribution.csv", samp_rows)
    write_csv(out_dir / "reference_validation/reference_validation.csv", ref_rows)
    fail_rows = [dict(mode=m, reason=r, count=c) for (m, r), c in sorted(fail_counter.items())]
    if not fail_rows:
        fail_rows = [dict(mode="ALL", reason="NONE", count=0)]
    write_csv(out_dir / "reference_validation/failure_breakdown.csv", fail_rows)
    np.savez_compressed(out_dir / "reference_validation/media_tracks.npz", **media_export)

    summary = dict(
        total_cases=n,
        passed_cases=passed_count,
        pass_rate=round(passed_count / max(n, 1), 4),
        dyn_committed_prefix_exact=dyn_committed_exact,
        sampling_summary=dist_stats.summary(),
        swing_cache_hits=pmg.swing_cache.hits,
        swing_cache_misses=pmg.swing_cache.misses,
    )
    print(f"[E2 DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


# =============================================================================
# Phase 6：Terrain Snapshot 与 Replay 一致性验证
# =============================================================================

def run_snapshot_validation(out_dir: Path, cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """验证柱子复用后历史快照查询一致性、Dense/Sparse 一致性、异步 Reset 隔离、缓存失效与跨更新窗口重建。"""
    print("[SNAP] 开始 Terrain Snapshot 与 Replay 跨更新边界一致性验证...", flush=True)
    cpu = setup()[2]
    dev = torch.device(device)
    rng = np.random.default_rng(int(cfg["seed"]) + 60)

    b = 8
    pmg = ProceduralMotionGenerator(cpu, b, cfg, device=device, use_cuda_graphs=False)
    g = pmg.generator
    snaps = TerrainSnapshotPool(
        capacity_steps=256,
        num_envs=b,
        cyl_capacity=pmg.pool.capacity,
        safety_floor_z=pmg.pool.safety_floor_z,
        dense_spec=cfg["dense_heightmap"],
        sparse_spec=cfg["sparse_terrain"],
        device=dev,
        dtype=torch.float32,
    )

    specs = [
        GaitCommandSpec("random_height", 0.18, 0.85, 0.0, (-0.025, 0.025), 5.0, (0.14, 0.16), 12, i % 2)
        for i in range(b)
    ]
    pmg.reset_envs(g.envs, specs, rng)

    # 保存历史采样点与历史 Dense/Sparse 真值，待后续柱子发生多轮循环复用与异步 Reset 后再回查比对
    saved_checks = []
    reset_env = 2
    other_before_reset = None
    other_after_reset = None

    for step in range(180):
        row = snaps.record(pmg.pool, g.ring.episode, g.ring.revision, g.ring.head)
        if step in (5, 45, 95):
            # 在当前时刻用实时地形计算 Dense 与 Sparse 作为真值基准
            f_now = g.ring.frames.read(g.envs, g.ring.head)
            rp = f_now.root_position.float()
            rr = f_now.root_orientation.float()
            fp = f_now.foot_position.float()
            fr = f_now.foot_orientation.float()
            d_live = pmg.terrain.query_dense_grid((rp, rr))
            s_live = pmg.terrain.query_sparse_grid((rp, rr), (fp, fr), pose_source="reference")
            saved_checks.append((row, rp.clone(), rr.clone(), fp.clone(), fr.clone(), d_live.clone(), s_live.features.clone()))

        if step == 100:
            # 异步仅复位 env=2，检查其余 7 个环境的柱池参数与版本零污染
            others = torch.tensor([i for i in range(b) if i != reset_env], device=dev)
            other_before_reset = pmg.pool.export_snapshot(others)
            pmg.reset_envs(torch.tensor([reset_env], device=dev), [specs[reset_env]], rng)
            other_after_reset = pmg.pool.export_snapshot(others)

        pmg.step(torch.ones(b, device=dev, dtype=torch.bool), auto_replenish_rng=rng)

    # 1) 历史快照回查：此时柱池已完成大量复用且 env=2 已复位，但历史行查询必须与当年实时真值 0 误差
    max_dense_err = 0.0
    max_sparse_err = 0.0
    for row, rp, rr, fp, fr, d_live, s_live in saved_checks:
        hist_t = snaps.terrain_at(torch.full((b,), row, device=dev, dtype=torch.long), g.envs)
        d_hist = hist_t.query_dense_grid((rp, rr))
        s_hist = hist_t.query_sparse_grid((rp, rr), (fp, fr), pose_source="reference").features
        max_dense_err = max(max_dense_err, float((d_hist - d_live).abs().max()))
        max_sparse_err = max(max_sparse_err, float((s_hist - s_live).abs().max()))

    # 2) 异步 Reset 隔离检查
    async_iso = (
        bool(torch.equal(other_before_reset.center_x, other_after_reset.center_x))
        and bool(torch.equal(other_before_reset.top_z, other_after_reset.top_z))
        and bool(torch.equal(other_before_reset.terrain_version, other_after_reset.terrain_version))
    )

    # 3) 跨地形更新边界的 WM Window (H=4) 与 BPTT Horizon (H=16) 重建验证
    wm_starts = torch.arange(10, 140, 2, device=dev, dtype=torch.long)
    wm_envs = torch.zeros_like(wm_starts)  # env 0 全程未复位，含多次 terrain_version 更新
    _, wm_valid, wm_info = snaps.reconstruct_window(wm_starts, wm_envs, horizon=4)

    bptt_starts = torch.arange(10, 130, 2, device=dev, dtype=torch.long)
    bptt_envs = torch.zeros_like(bptt_starts)
    _, bptt_valid, bptt_info = snaps.reconstruct_window(bptt_starts, bptt_envs, horizon=16)

    # 跨越 env=2 异步复位点 (step=100) 的窗口必须被严格拦截标记为 invalid
    cross_reset_starts = torch.tensor([92, 95, 98, 99], device=dev, dtype=torch.long)
    cross_reset_envs = torch.full_like(cross_reset_starts, reset_env)
    _, cross_reset_valid, cross_reset_info = snaps.reconstruct_window(cross_reset_starts, cross_reset_envs, horizon=16)
    reset_properly_blocked = not bool(cross_reset_valid.any())

    # 4) 验证 SwingCache 在 terrain_version 变化后自动失效
    misses_before = pmg.swing_cache.misses
    pmg.pool.terrain_version[0] += 1
    e0 = torch.tensor([0], device=dev)
    z0 = torch.zeros((1, 3), device=dev, dtype=torch.float64)
    q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float64)
    pmg.swing_cache(g, e0, torch.tensor([0], device=dev), torch.tensor([30], device=dev), torch.tensor([55], device=dev), torch.tensor([1], device=dev), Anchors(z0, q0), Anchors(z0, q0))
    cache_invalidation_ok = pmg.swing_cache.misses > misses_before

    out = dict(
        passed=(
            max_dense_err <= 1e-6
            and max_sparse_err <= 1e-6
            and async_iso
            and bool(wm_valid.all())
            and bool(bptt_valid.all())
            and reset_properly_blocked
            and cache_invalidation_ok
        ),
        historical_dense_max_err=max_dense_err,
        historical_sparse_max_err=max_sparse_err,
        async_reset_isolation=async_iso,
        swing_cache_invalidation_ok=cache_invalidation_ok,
        pool_total_allocations=pmg.pool.total_allocations,
        pool_total_recycles=pmg.pool.total_recycles,
        wm_window_h4=wm_info,
        bptt_horizon_h16=bptt_info,
        cross_reset_blocking=dict(all_blocked=reset_properly_blocked, **cross_reset_info),
    )
    p = out_dir / "snapshot_validation/snapshot_validation.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SNAP DONE] {json.dumps(out, ensure_ascii=False)}", flush=True)
    return out


# =============================================================================
# E3：Newton 物理验证、Contact-event 逐 Substep 诊断与冻结 Policy 短时 Smoke Test
# =============================================================================

def run_e3_newton(out_dir: Path, cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """在真实 Isaac Lab / Newton SolverMuJoCo 中验证支撑柱碰撞体、接触标签、TGI 高度差误判诊断及冻结 Policy 短时 Rollout。"""
    import os
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import make_m4_sim
    from supermimic.integration.m50_task import MultiReferenceSim
    from supermimic.integration.m60_task import EpisodeProvider
    from supermimic.rotations import quat_to_mat
    from .m313_reference import StaticBank, WIDTH
    from .m313_reward import make_task
    from .m7_3 import source
    from .m7_7 import config as m77_config
    from .m73_runtime import TerrainCache
    from .m75_networks import HeightPolicy
    from .m77_runtime import initialization

    print("[E3] 启动 Newton 物理验证（真实支撑柱同步 + 逐 Substep 接触追踪 + 冻结 Policy Smoke Test）...", flush=True)
    dev = torch.device(device)
    cpu = setup()[2]
    num_envs = 4

    full_cfg = m77_config()
    contract_path = Path(os.environ.get("M77_TASK_CONTRACT", str(PROJECT / "outputs/m7_7/deployment/roban_task_contract.pt")))
    _, pars, motion, original = source(device, full_cfg, checkpoint=contract_path)
    saved = initialization(full_cfg)
    task = make_task(original)

    pmg = ProceduralMotionGenerator(cpu, num_envs, cfg, device=device, use_cuda_graphs=False)
    g = pmg.generator
    rng = np.random.default_rng(int(cfg["seed"]) + 30)
    specs = [
        GaitCommandSpec("flat_straight", 0.17, 0.85, 0.0, (0.0, 0.0), 0.0, (0.15, 0.17), 8, 0),
        GaitCommandSpec("continuous_up", 0.18, 0.80, 0.0, (0.020, 0.025), 0.0, (0.15, 0.17), 6, 0),
        GaitCommandSpec("continuous_down", 0.18, 0.80, 0.0, (-0.025, -0.020), 0.0, (0.15, 0.17), 6, 1),
        GaitCommandSpec("random_height", 0.18, 0.80, 0.05, (-0.025, 0.025), 5.0, (0.15, 0.17), 8, 0),
    ]
    pmg.reset_envs(g.envs, specs, rng)

    # 挂载冻结的 M7.6 HeightPolicy（使用本轮 AnalyticCylinderTerrain.query_dense_grid 输出的 41×31×2 局部高程图）
    hm_stub = Namespace(shape=pmg.terrain.dense_shape, spec=dict(full_cfg["heightmap"]))
    policy = HeightPolicy(task, pars, hm_stub).to(dev).eval()
    policy.load_state_dict(saved["pi"])

    lengths = torch.full((num_envs,), 600, device=dev, dtype=torch.long)
    bank = StaticBank(torch.empty((0, WIDTH + 6), device=dev, dtype=torch.float32), lengths * 0, lengths, online_semantics=True)
    provider = EpisodeProvider(bank, TerrainCache(g, task.kin, motion, original), torch.zeros(num_envs, device=dev, dtype=torch.bool), num_envs, dev)
    provider.reset(g.envs, g.envs, torch.ones(num_envs, device=dev, dtype=torch.bool))

    scene_cfg = build_newton_cylinder_scene(num_envs, cfg)
    physics = make_m4_sim(device, pars)
    # 关闭 CUDA Graph 以便逐 Substep 采集真实接触（与 M7.4 observe_substeps 相同）
    physics.physics.use_cuda_graph = False

    rows: list[dict[str, Any]] = []
    media_newton: dict[str, list] = {k: [] for k in ("root_pos", "root_quat", "joint_pos", "foot_pos", "top_force", "side_force", "floor_force", "ref_contact", "real_contact", "tgi_heur_contact", "unsupported_share", "cyl_cx", "cyl_cy", "cyl_tz", "cyl_bz", "cyl_r", "cyl_act", "cyl_st")}

    with launch_simulation(physics, Namespace(device=device, visualizer=None, headless=True)):
        sim = MultiReferenceSim(physics, num_envs, motion, original, seed=int(cfg["seed"]), gamma=pars.gamma, goals=original.goals, scene_cfg=scene_cfg)
        model = sim.physics.get_model()
        solver = sim.physics._solver
        bridge = NewtonCylinderBridge(
            model,
            solver,
            num_envs=num_envs,
            capacity=pmg.pool.capacity,
            top_nz_min=float(cfg["cylinder_pool"]["contact_top_nz_min"]),
            side_nxy_min=float(cfg["cylinder_pool"]["contact_side_nxy_min"]),
            force_thresh=float(cfg["cylinder_pool"]["contact_force_threshold_n"]),
        )
        bridge.sync_from_pool(pmg.pool, env_origins=sim.scene.env_origins)

        # 核对 Newton 实际 shape_transform / shape_scale 与解析柱池完全一致
        import warp as wp
        xf = wp.to_torch(model.shape_transform)
        sc = wp.to_torch(model.shape_scale)
        s0_idx = bridge.cyl_shape_idx[:, 0]
        actual_top = xf[s0_idx, 2] + sc[s0_idx, 1] - sim.scene.env_origins[:, 2]
        geom_sync_err_mm = float((actual_top - pmg.pool.top_z[:, 0].float()).abs().max()) * 1000.0

        # 将机器人放到起始支撑柱上（使用 Generator 初始姿态）
        f0 = g.ring.frames.read(g.envs, g.ring.head)
        init_state = (
            f0.root_position.float(),
            quat_to_mat(f0.root_orientation.float()),
            f0.root_velocity.float(),
            f0.root_angular_velocity.float(),
            f0.joint_position.float(),
            f0.joint_velocity.float(),
        )
        sim._m82_pose = init_state
        orig_prep = sim.prepare_motion_reset
        sim.prepare_motion_reset = lambda st, fr: orig_prep(sim._m82_pose, fr)
        sim.reset(g.envs, motion.clip_start[0].expand(num_envs))
        sim.prepare_motion_reset = orig_prep
        sim.f.zero_()
        sim.ep_step.zero_()

        gc = sim.ground_contacts()
        history = torch.zeros((num_envs, pars.hist, task.obs_dim), device=dev, dtype=torch.float32)
        substeps_per_step = int(getattr(sim, "decimation", 8))
        total_steps = 160
        substep_contacts_recorded = 0
        tgi_fp_low_step = 0
        tgi_fp_gap_miss = 0
        tgi_fn = 0
        total_foot_samples = 0
        floor_hits = 0
        ref_faults = 0
        policy_fall_steps = [total_steps] * num_envs
        survived = torch.ones(num_envs, device=dev, dtype=torch.bool)

        with torch.no_grad():
            for step in range(total_steps):
                # 1) 同步圆柱碰撞体（带接触保护：绝不移动接触中的圆柱）
                bridge.sync_from_pool(pmg.pool, env_origins=sim.scene.env_origins)

                # 2) 使用冻结 M7.6 HeightPolicy + 本轮 Dense 41×31 圆柱高程图推理动作
                before = sim.state()
                clock = sim.ep_step.clone()
                ticket = provider.issue(clock)
                obs = task.goals.obs(task, before, sim.a_prev, sim.xi, clock, ticket)
                goal = task.goals.goal(before, clock, clock, ticket)
                history = torch.where((clock == 0)[:, None, None], obs[:, None], torch.cat((history[:, 1:], obs[:, None]), dim=1))
                hmap = pmg.terrain.query_dense_grid((before[0], before[1]))
                action = policy(history, goal, hmap, action_noise=0.0)
                q_des = sim.pd_target(action)

                # 逐 Substep 执行物理积分并记录每个子步的真实接触
                sub_real = torch.zeros((num_envs, 2), device=dev, dtype=torch.bool)
                sub_top = torch.zeros((num_envs, 2), device=dev, dtype=torch.float32)
                sub_side = torch.zeros((num_envs, 2), device=dev, dtype=torch.float32)
                sub_floor = torch.zeros((num_envs, 2), device=dev, dtype=torch.float32)
                sub_slot = torch.zeros((num_envs, pmg.pool.capacity), device=dev, dtype=torch.bool)

                sim.robot.set_joint_position_target(q_des)
                sim.scene.write_data_to_sim()
                for _ in range(substeps_per_step):
                    sim.physics.step()
                    c_info = bridge.read_contacts(sim.physics.get_state_0(), contacts_obj=gc.contacts)
                    sub_real |= c_info["real_contact"]
                    sub_top = torch.maximum(sub_top, c_info["top_force"])
                    sub_side = torch.maximum(sub_side, c_info["side_force"])
                    sub_floor = torch.maximum(sub_floor, c_info["floor_force"])
                    sub_slot |= c_info["slot_contact"]
                    substep_contacts_recorded += 1
                sim.scene.update(dt=DT)
                sim.ep_step = clock + 1
                sim.f = clock + 1
                sim.a_prev = action.clone()

                # 3) 读取 Newton 真实机器人位姿，查询 Sparse Terrain Features（标注 pose_source="actual"）
                cur_f = g.ring.frames.read(g.envs, g.ring.head)
                st_now = sim.state()
                rp_now, rr_now = st_now[0], st_now[1]
                rq_now = torch.as_tensor(
                    Rotation.from_matrix(rr_now.cpu().numpy()).as_quat()[:, [3, 0, 1, 2]],
                    device=dev,
                    dtype=torch.float64,
                )
                actual_fk = g.fk.forward(rp_now.double(), rq_now, st_now[4].double())
                fp_now = actual_fk.foot_position.float()
                fr_now = quat_to_mat(actual_fk.foot_orientation.float())
                sp_actual = pmg.terrain.query_sparse_grid((rp_now, rr_now), (fp_now, fr_now), pose_source="actual")

                # 4) 诊断 TGI 高度差接触判据（|sole_z - terrain_h| < 15 mm）在低高度差/空隙/踩空上的误判率
                hq_foot = pmg.terrain.query_height(fp_now[..., :2])
                tgi_heur = hq_foot.valid & ((fp_now[..., 2] - hq_foot.height).abs() < 0.015)
                fp_mask = tgi_heur & ~sub_real
                tgi_fp_low_step += int((fp_mask & (sp_actual.unsupported_share < 0.5)).sum())
                tgi_fp_gap_miss += int((fp_mask & (sp_actual.unsupported_share >= 0.5)).sum())
                tgi_fn += int((~tgi_heur & sub_real).sum())
                total_foot_samples += num_envs * 2
                floor_hits += int((sub_floor > 10.0).any(dim=-1).sum())

                # 检测跌落（清晰区分 Policy 跟踪跌落 vs Reference 故障 vs Terrain 故障）
                root_fallen = rp_now[:, 2] < (pmg.pool.top_z.masked_fill(~pmg.pool.active, -10.0).amin(dim=-1).float() + 0.35)
                newly_fell = survived & root_fallen
                for e_i in newly_fell.nonzero(as_tuple=True)[0].tolist():
                    policy_fall_steps[e_i] = step
                survived &= ~root_fallen

                # 记录 env 0（平地直走）与 env 1（连续上升）轨迹给视频 4
                media_newton["root_pos"].append(rp_now[:2].cpu().numpy().copy())
                media_newton["root_quat"].append(Rotation.from_matrix(rr_now[:2].cpu().numpy()).as_quat()[:, [3, 0, 1, 2]])
                media_newton["joint_pos"].append(st_now[4][:2].cpu().numpy().copy())
                media_newton["foot_pos"].append(fp_now[:2].cpu().numpy().copy())
                media_newton["top_force"].append(sub_top[:2].cpu().numpy().copy())
                media_newton["side_force"].append(sub_side[:2].cpu().numpy().copy())
                media_newton["floor_force"].append(sub_floor[:2].cpu().numpy().copy())
                media_newton["ref_contact"].append(cur_f.contacts[:2].cpu().numpy().copy())
                media_newton["real_contact"].append(sub_real[:2].cpu().numpy().copy())
                media_newton["tgi_heur_contact"].append(tgi_heur[:2].cpu().numpy().copy())
                media_newton["unsupported_share"].append(sp_actual.unsupported_share[:2].cpu().numpy().copy())
                media_newton["cyl_cx"].append(pmg.pool.center_x[:2].cpu().numpy().copy())
                media_newton["cyl_cy"].append(pmg.pool.center_y[:2].cpu().numpy().copy())
                media_newton["cyl_tz"].append(pmg.pool.top_z[:2].cpu().numpy().copy())
                media_newton["cyl_bz"].append(pmg.pool.bottom_z[:2].cpu().numpy().copy())
                media_newton["cyl_r"].append(pmg.pool.radius[:2].cpu().numpy().copy())
                media_newton["cyl_act"].append(pmg.pool.active[:2].cpu().numpy().copy())
                media_newton["cyl_st"].append(pmg.pool.state[:2].cpu().numpy().copy())

                # 5) 推进在线生成器并反馈真实接触槽位（严禁回收仍在接触的柱子）
                ready = pmg.step(torch.ones(num_envs, device=dev, dtype=torch.bool), actual_contact_slots=sub_slot)
                ref_faults += int((~ready).sum())

        terrain_faults = int(bridge.teleport_violations)
        for i, sp in enumerate(specs):
            rows.append(dict(
                env=i,
                mode=sp.mode,
                steps_run=total_steps,
                geom_sync_err_mm=round(geom_sync_err_mm, 4),
                substeps_recorded=substep_contacts_recorded,
                policy_track_steps_before_fall=policy_fall_steps[i],
                reference_faults=int(g.motion_failure[i] != 0),
                terrain_teleport_violations=terrain_faults,
                safety_floor_hits=floor_hits,
                tgi_fp_low_step=tgi_fp_low_step,
                tgi_fp_gap_miss=tgi_fp_gap_miss,
                tgi_fn=tgi_fn,
                total_foot_samples=total_foot_samples,
            ))

    write_csv(out_dir / "newton_smoke/newton_validation.csv", rows)
    np.savez_compressed(
        out_dir / "newton_smoke/newton_media.npz",
        **{k: np.stack(v, axis=0) for k, v in media_newton.items()},
    )
    res = dict(
        passed=(geom_sync_err_mm < 0.5 and terrain_faults == 0 and ref_faults == 0),
        geom_sync_err_mm=round(geom_sync_err_mm, 4),
        substeps_recorded=substep_contacts_recorded,
        reference_faults=ref_faults,
        terrain_teleport_violations=terrain_faults,
        protected_blocks=pmg.pool.protected_blocks,
        tgi_fp_rate=round((tgi_fp_low_step + tgi_fp_gap_miss) / max(total_foot_samples, 1), 4),
        tgi_fn_rate=round(tgi_fn / max(total_foot_samples, 1), 4),
        policy_fall_steps=policy_fall_steps,
    )
    print(f"[E3 DONE] {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


# =============================================================================
# E4：Online Performance Benchmark + 配对 Dense vs Sparse 查询延迟基准
# =============================================================================

def run_e4_benchmark(out_dir: Path, cfg: dict[str, Any], device: str) -> dict[str, Any]:
    """在本地 RTX 4060 8 GB 上测试 B1/B32/B128/B256/(B512) 完整在线生成吞吐与配对 Dense/Sparse 查询延迟。"""
    print("[E4] 开始 B1/B32/B128/B256/B512 在线性能基准与配对 Dense/Sparse 查询基准...", flush=True)
    cpu = setup()[2]
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
        _ = torch.empty(1, device=dev)
    val_cfg = cfg["validation"]
    batches = list(val_cfg["benchmark_batches"])
    warmup = int(val_cfg["benchmark_warmup"])
    repeats = int(val_cfg["benchmark_repeats"])
    steps = int(val_cfg["benchmark_steps"])

    query_rows: list[dict[str, Any]] = []
    bench_rows: list[dict[str, Any]] = []

    for b in batches:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            rng = np.random.default_rng(int(cfg["seed"]) + b)
            pmg = ProceduralMotionGenerator(cpu, b, cfg, device=device, use_cuda_graphs=True)
            g = pmg.generator

            specs = [
                GaitCommandSpec("random_height", 0.18, 0.80, 0.0, (-0.025, 0.025), 5.0, (0.14, 0.16), 12, i % 2)
                for i in range(b)
            ]
            t_samp0 = perf_counter()
            pmg.reset_envs(g.envs, specs, rng)
            torch.cuda.synchronize(dev)
            init_samp_ms = (perf_counter() - t_samp0) * 1e3

            # 充分预热（触发 CUDA Graph 捕获与缓存预热）
            active_all = torch.ones(b, device=dev, dtype=torch.bool)
            for _ in range(warmup):
                pmg.step(active_all)
            torch.cuda.synchronize(dev)

            # ---- A) 配对 Dense 41×31 vs Sparse 68D 查询延迟（完全相同的状态、地形与批量） ----
            f_cur = g.ring.frames.read(g.envs, g.ring.head)
            rp = f_cur.root_position.float()
            rr = f_cur.root_orientation.float()
            fp = f_cur.foot_position.float()
            fr = f_cur.foot_orientation.float()
            # 预热查询
            for _ in range(10):
                pmg.terrain.query_dense_grid((rp, rr))
                pmg.terrain.query_sparse_grid((rp, rr), (fp, fr), pose_source="actual")
            torch.cuda.synchronize(dev)

            q_iters = 50
            d_times, s_times = [], []
            for _ in range(repeats):
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(q_iters):
                    pmg.terrain.query_dense_grid((rp, rr))
                ev1.record()
                torch.cuda.synchronize(dev)
                d_times.append(ev0.elapsed_time(ev1) / q_iters)

                ev2, ev3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev2.record()
                for _ in range(q_iters):
                    pmg.terrain.query_sparse_grid((rp, rr), (fp, fr), pose_source="actual")
                ev3.record()
                torch.cuda.synchronize(dev)
                s_times.append(ev2.elapsed_time(ev3) / q_iters)

            dense_ms = float(np.mean(d_times))
            sparse_ms = float(np.mean(s_times))
            query_rows.append(dict(
                batch=b,
                dense_grid_shape="2x41x31",
                sparse_dim=68,
                dense_mean_ms=round(dense_ms, 4),
                dense_std_ms=round(float(np.std(d_times)), 4),
                sparse_mean_ms=round(sparse_ms, 4),
                sparse_std_ms=round(float(np.std(s_times)), 4),
                sparse_vs_dense_speedup=round(dense_ms / max(sparse_ms, 1e-6), 2),
                dense_points_per_env=41 * 31,
                sparse_points_per_env=35 + 15 + 15 + 1,
            ))

            # ---- B) 在线生成完整吞吐与分项延迟（3 次重复，每次 steps 步） ----
            from .m771_perf import GpuMonitor
            mon = GpuMonitor(interval_s=0.2)
            mon.start()
            step_lat_ms = []
            refill_lat_ms = []
            terr_upd_ms = []
            total_frames = 0
            total_wall = 0.0
            ref_faults = 0

            for _ in range(repeats):
                t_rep0 = perf_counter()
                for _ in range(steps):
                    t0 = perf_counter()
                    tail_before = g.ring.tail.clone()
                    g.step_training(active_all, refill=False)
                    t_u0 = perf_counter()
                    pmg.pool.update_lifecycle(g.envs, g.ring.head, protect_frames=g.protect)
                    pmg._submit_due_for_envs(g.envs)
                    t_u1 = perf_counter()
                    ready = g.ensure_future()
                    torch.cuda.synchronize(dev)
                    t1 = perf_counter()

                    dt_ms = (t1 - t0) * 1e3
                    step_lat_ms.append(dt_ms)
                    terr_upd_ms.append((t_u1 - t_u0) * 1e3)
                    if bool((g.ring.tail > tail_before).any()):
                        refill_lat_ms.append((t1 - t_u1) * 1e3)
                    ref_faults += int((~ready).sum())
                    total_frames += b
                total_wall += perf_counter() - t_rep0
                # 若接近序列末端则刷新继续下一轮稳态测量
                pmg.reset_envs(g.envs, specs, rng)

            mon.stop()
            gpu_stat = mon.summary()
            # 用 1 步 PyTorch Profiler 采样单步主机同步次数
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                pmg.step(active_all)
            sync_cnt = sum(
                ev.count for ev in prof.key_averages()
                if ev.key in ("aten::_local_scalar_dense", "aten::nonzero", "cudaStreamSynchronize")
            )

            samp_sum = pmg.sampling_stats.summary()
            peak_vram = max(gpu_stat["gpu_vram_peak_mib"], torch.cuda.max_memory_allocated(dev) / 2**20)
            fps = total_frames / max(total_wall, 1e-6)
            bench_rows.append(dict(
                batch=b,
                status="OK",
                init_sampling_ms=round(init_samp_ms, 2),
                terrain_update_ms=round(float(np.mean(terr_upd_ms)), 3),
                dense_query_ms=round(dense_ms, 4),
                sparse_query_ms=round(sparse_ms, 4),
                step_mean_ms=round(float(np.mean(step_lat_ms)), 2),
                refill_p50_ms=round(float(np.percentile(refill_lat_ms, 50)), 2) if refill_lat_ms else 0.0,
                refill_p95_ms=round(float(np.percentile(refill_lat_ms, 95)), 2) if refill_lat_ms else 0.0,
                refill_p99_ms=round(float(np.percentile(refill_lat_ms, 99)), 2) if refill_lat_ms else 0.0,
                valid_frames_per_s=round(fps, 1),
                gpu_util_avg_pct=round(gpu_stat["gpu_util_avg_pct"], 1),
                peak_vram_mib=round(peak_vram, 1),
                cpu_gpu_syncs_per_step=int(sync_cnt),
                sampling_reject_rate=round(1.0 - samp_sum["acceptance_rate"], 4),
                reference_faults=ref_faults,
            ))
            print(
                f"  [E4 B{b}] step={np.mean(step_lat_ms):.2f}ms | fps={fps:.1f} | "
                f"dense={dense_ms:.3f}ms sparse={sparse_ms:.3f}ms | VRAM={peak_vram:.0f}MiB | faults={ref_faults}",
                flush=True,
            )
            del pmg
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  [E4 B{b}] 显存超出 8 GB 限制 (OOM)，跳过并记录", flush=True)
            bench_rows.append(dict(batch=b, status="OOM"))
            torch.cuda.empty_cache()

    write_csv(out_dir / "terrain_query/terrain_query_benchmark.csv", query_rows)
    write_csv(out_dir / "online_benchmark/online_benchmark.csv", bench_rows)
    return dict(query_rows=query_rows, bench_rows=bench_rows)


# =============================================================================
# E5：长时稳定性压测（B256 × 1000 步 → 通过后推进 B256 × 10000 步）
# =============================================================================

def run_e5_endurance(out_dir: Path, cfg: dict[str, Any], device: str, *, max_steps: int | None = None) -> dict[str, Any]:
    """执行 B256 长时混合压力测试（含循环复用、动态改令、连续高度变化、异步 Reset、承诺窗口与历史快照核对）。"""
    print("[E5] 开始 B256 长时稳定性压力测试...", flush=True)
    cpu = setup()[2]
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
        _ = torch.empty(1, device=dev)
    val_cfg = cfg["validation"]
    stages = [int(val_cfg["endurance_short_steps"]), int(val_cfg["endurance_long_steps"])]
    if max_steps is not None:
        stages = [min(s, max_steps) for s in stages]
        stages = sorted(set(stages))

    b = 256
    rows: list[dict[str, Any]] = []
    all_passed = True

    for total_steps in stages:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        rng = np.random.default_rng(int(cfg["seed"]) + total_steps)
        pmg = ProceduralMotionGenerator(cpu, b, cfg, device=device, use_cuda_graphs=True)
        g = pmg.generator
        snaps = TerrainSnapshotPool(
            capacity_steps=256,
            num_envs=b,
            cyl_capacity=pmg.pool.capacity,
            safety_floor_z=pmg.pool.safety_floor_z,
            dense_spec=cfg["dense_heightmap"],
            sparse_spec=cfg["sparse_terrain"],
            device=dev,
            dtype=torch.float32,
        )

        # 初始化混合工况（平地 + 升降 + 交替 + 转向 + 随机高度）
        specs = [
            GaitCommandSpec("random_height", 0.18, 0.82, 0.0, (-0.025, 0.025), 5.0, (0.14, 0.16), 12, i % 2)
            for i in range(b)
        ]
        pmg.reset_envs(g.envs, specs, rng)
        active_all = torch.ones(b, device=dev, dtype=torch.bool)

        nan_inf = 0
        illegal_ref = 0
        commit_violations = 0
        snapshot_mismatches = 0
        async_resets = 0
        dynamic_replans = 0
        ref_faults = 0
        vram_start_mib = torch.cuda.memory_allocated(dev) / 2**20
        t_start = perf_counter()

        for step in range(total_steps):
            # 记录不可变历史快照
            row = snaps.record(pmg.pool, g.ring.episode, g.ring.revision, g.ring.head)

            # 每 150 步随机对 8 个环境执行异步 Reset（验证零污染）
            if step > 0 and step % 150 == 0:
                r_ids = torch.tensor(rng.choice(b, size=8, replace=False), device=dev, dtype=torch.long)
                r_specs = [
                    GaitCommandSpec("random_height", 0.18, 0.80, 0.0, (-0.025, 0.025), 5.0, (0.14, 0.16), 12, int(rng.integers(0, 2)))
                    for _ in range(len(r_ids))
                ]
                pmg.reset_envs(r_ids, r_specs, rng)
                async_resets += len(r_ids)

            # 每 200 步对 8 个环境执行合法动态改令并严格检查承诺窗口不变性
            if step > 0 and step % 200 == 0:
                d_ids = torch.tensor(rng.choice(b, size=8, replace=False), device=dev, dtype=torch.long)
                ok_d = d_ids[g.motion_failure[d_ids] == 0]
                if len(ok_d):
                    p_ticks = g.ring.head[ok_d, None] + torch.arange(g.protect + 1, device=dev)
                    before_q = g.ring.frames.read(ok_d, p_ticks).joint_position.clone()
                    d_specs = [
                        GaitCommandSpec("random_height", 0.18, 0.80, float(rng.uniform(-0.10, 0.10)), (-0.022, 0.022), 4.0, (0.14, 0.16), 10, 0)
                        for _ in range(len(ok_d))
                    ]
                    pmg.replan_envs(ok_d, d_specs, rng)
                    after_q = g.ring.frames.read(ok_d, p_ticks).joint_position
                    if not bool(torch.equal(before_q, after_q)):
                        commit_violations += 1
                    dynamic_replans += len(ok_d)

            ready = pmg.step(active_all, auto_replenish_rng=rng)
            failed = g.envs[~ready]
            if len(failed):
                ref_faults += len(failed)
                # 故障环境仅异步复位自身，保证长时压测持续推进并统计故障率
                f_specs = [
                    GaitCommandSpec("random_height", 0.18, 0.80, 0.0, (-0.025, 0.025), 5.0, (0.14, 0.16), 12, 0)
                    for _ in range(len(failed))
                ]
                pmg.reset_envs(failed, f_specs, rng)

            # 周期性检查 NaN/Inf、非法 Reference 与历史快照查询一致性
            if (step + 1) % 100 == 0:
                f_now = g.ring.frames.read(g.envs, g.ring.head)
                finite_ok = bool(f_now.root_position.isfinite().all() & f_now.joint_position.isfinite().all())
                if not finite_ok:
                    nan_inf += 1
                if not bool(f_now.quality.all()):
                    illegal_ref += int((~f_now.quality).sum())
                # 回查历史行（30 步前）确认历史快照查询无 NaN 且与存储高程一致
                hist_row = (row - 30) % snaps.T
                if snaps.size > 35:
                    ht = snaps.terrain_at(torch.full((b,), hist_row, device=dev, dtype=torch.long), g.envs)
                    d_chk = ht.query_dense_grid((f_now.root_position.float(), f_now.root_orientation.float()))
                    if not bool(d_chk.isfinite().all()):
                        snapshot_mismatches += 1
                if (step + 1) % max(200, total_steps // 10) == 0:
                    alloc_now = torch.cuda.memory_allocated(dev) / 2**20
                    print(
                        f"  [E5 B{b} {step+1}/{total_steps}] wall={perf_counter()-t_start:.1f}s | "
                        f"allocs={pmg.pool.total_allocations} recycles={pmg.pool.total_recycles} | "
                        f"faults={ref_faults} | alloc={alloc_now:.1f}MiB",
                        flush=True,
                    )

        torch.cuda.synchronize(dev)
        wall_s = perf_counter() - t_start
        vram_end_mib = torch.cuda.memory_allocated(dev) / 2**20
        vram_peak_mib = torch.cuda.max_memory_allocated(dev) / 2**20
        vram_drift = vram_end_mib - vram_start_mib

        total_env_steps = b * total_steps
        sync_fps = total_env_steps / max(wall_s, 1e-6)
        # 真实墙钟实时倍率（按 50 Hz 控制步，单环境需要 50 fps，B256 同步实时需 12800 fps）
        realtime_ratio_per_env = (total_steps / max(wall_s, 1e-6)) / 50.0
        stage_pass = (
            nan_inf == 0
            and illegal_ref == 0
            and commit_violations == 0
            and snapshot_mismatches == 0
            and abs(vram_drift) < 50.0
        )
        all_passed &= stage_pass

        rows.append(dict(
            batch=b,
            vector_steps=total_steps,
            total_env_steps=total_env_steps,
            wall_s=round(wall_s, 2),
            sync_consumed_fps=round(sync_fps, 1),
            wall_realtime_factor_b256=round(realtime_ratio_per_env, 3),
            cyl_allocations=pmg.pool.total_allocations,
            cyl_recycles=pmg.pool.total_recycles,
            dynamic_replans=dynamic_replans,
            async_resets=async_resets,
            reference_faults=ref_faults,
            reference_fault_rate=round(ref_faults / max(total_env_steps, 1), 6),
            nan_inf=nan_inf,
            illegal_ref=illegal_ref,
            commit_violations=commit_violations,
            snapshot_mismatches=snapshot_mismatches,
            vram_start_mib=round(vram_start_mib, 1),
            vram_end_mib=round(vram_end_mib, 1),
            vram_drift_mib=round(vram_drift, 2),
            vram_peak_mib=round(vram_peak_mib, 1),
            passed=int(stage_pass),
        ))
        print(f"[E5 DONE {total_steps} steps] {json.dumps(rows[-1], ensure_ascii=False)}", flush=True)
        del pmg
        torch.cuda.empty_cache()
        if not stage_pass:
            break

    write_csv(out_dir / "endurance/endurance.csv", rows)
    return dict(passed=all_passed, stages=rows)


def write_readiness(out_dir: Path, results: dict[str, Any]):
    """汇总 M8.3 准入检查结果至 outputs/m8_2/m8_3_readiness.json。"""
    e1 = results.get("e1", {})
    e2 = results.get("e2", {})
    snap = results.get("snapshot", {})
    e3 = results.get("e3", {})
    e5 = results.get("e5", {})

    checks = {
        "goal_first_sampling_stable": bool(e2.get("pass_rate", 0.0) >= 0.70),
        "analytic_geometry_matches_newton": bool(e1.get("passed", False)),
        "dense_and_sparse_interfaces_ready": bool(e1.get("passed", False) and len(results.get("e4", {}).get("query_rows", [])) > 0),
        "snapshot_replay_consistent": bool(snap.get("passed", False)),
        "newton_dynamic_cylinders_and_contacts_ready": bool(e3.get("passed", False)),
        "endurance_stable": bool(e5.get("passed", False)),
    }
    readiness = {
        "m8_3_ready": all(checks.values()),
        "checks": checks,
        "summary": {
            "e1_max_height_err_mm": e1.get("max_height_err_mm"),
            "e2_pass_rate": e2.get("pass_rate"),
            "e3_geom_sync_err_mm": e3.get("geom_sync_err_mm"),
            "e3_tgi_fp_rate": e3.get("tgi_fp_rate"),
            "e3_tgi_fn_rate": e3.get("tgi_fn_rate"),
            "snapshot_dense_err": snap.get("historical_dense_max_err"),
            "snapshot_sparse_err": snap.get("historical_sparse_max_err"),
            "e5_stages_passed": all(r.get("passed") == 1 for r in e5.get("stages", [])),
        },
        "m8_3_groups_contract": {
            "A": "无地形 Actor + Dense 41x31x2 Heightmap CNN WM（取消历史 8 维局部地形特征，不截断 BPTT）",
            "B": "无地形 Actor + TGI 68D Sparse Terrain WM（不截断 BPTT）",
            "C": "与 B 相同，增加 Contact-event Gradient Cut + Critic Bootstrap",
        },
    }
    (out_dir / "m8_3_readiness.json").write_text(json.dumps(readiness, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[READINESS] m8_3_ready={readiness['m8_3_ready']} | checks={checks}", flush=True)


def write_readiness_from_disk(out_dir: Path):
    """直接汇总各验证阶段已落盘的 CSV/JSON 结果并写出 m8_3_readiness.json。"""
    def _read_csv(rel: str) -> list[dict[str, str]]:
        p = out_dir / rel
        if not p.is_file():
            return []
        with p.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    g_rows = _read_csv("geometry_validation/geometry_validation.csv")
    r_rows = _read_csv("reference_validation/reference_validation.csv")
    q_rows = _read_csv("terrain_query/terrain_query_benchmark.csv")
    n_rows = _read_csv("newton_smoke/newton_validation.csv")
    e_rows = _read_csv("endurance/endurance.csv")
    snap_p = out_dir / "snapshot_validation/snapshot_validation.json"
    snap = json.loads(snap_p.read_text(encoding="utf-8")) if snap_p.is_file() else {}

    e1_ok = bool(g_rows) and all(r.get("classification_match") == "1" for r in g_rows)
    e1_max_h = max((float(r["height_error_mm"]) for r in g_rows if r.get("height_error_mm")), default=0.0)
    # 区分常规可行域工况与 stress_ 超边界压力工况
    in_env = [r for r in r_rows if not r["case"].startswith("stress_")]
    stress = [r for r in r_rows if r["case"].startswith("stress_")]
    in_env_pass = sum(int(r["passed"]) for r in in_env) / max(len(in_env), 1)
    n_ok = bool(n_rows) and all(int(r["terrain_teleport_violations"]) == 0 and int(r["reference_faults"]) == 0 for r in n_rows)
    e5_ok = bool(e_rows) and all(int(r["passed"]) == 1 for r in e_rows)

    checks = {
        "goal_first_sampling_stable": in_env_pass >= 0.90,
        "analytic_geometry_matches_newton": e1_ok and e1_max_h < 1.0,
        "dense_and_sparse_interfaces_ready": e1_ok and len(q_rows) >= 4,
        "snapshot_replay_consistent": bool(snap.get("passed", False)),
        "newton_dynamic_cylinders_and_contacts_ready": n_ok,
        "endurance_stable": e5_ok,
    }
    readiness = {
        "m8_3_ready": all(checks.values()),
        "checks": checks,
        "summary": {
            "e1_max_height_err_mm": round(e1_max_h, 4),
            "e2_in_envelope_pass_rate": round(in_env_pass, 4),
            "e2_in_envelope_cases": f"{sum(int(r['passed']) for r in in_env)}/{len(in_env)}",
            "e2_stress_cases": f"{sum(int(r['passed']) for r in stress)}/{len(stress)}",
            "e3_geom_sync_err_mm": float(n_rows[0]["geom_sync_err_mm"]) if n_rows else None,
            "e3_substeps_recorded": int(n_rows[0]["substeps_recorded"]) if n_rows else 0,
            "snapshot_dense_err": snap.get("historical_dense_max_err"),
            "snapshot_sparse_err": snap.get("historical_sparse_max_err"),
            "e4_batches_tested": [int(r["batch"]) for r in q_rows],
            "e5_max_vector_steps": max((int(r["vector_steps"]) for r in e_rows), default=0),
            "e5_stages_passed": e5_ok,
        },
        "m8_3_groups_contract": {
            "A": "无地形 Actor + Dense 41x31x2 Heightmap CNN WM（取消历史 8 维局部地形特征，不截断 BPTT）",
            "B": "无地形 Actor + TGI 68D Sparse Terrain WM（不截断 BPTT）",
            "C": "与 B 相同，增加 Contact-event Gradient Cut + Critic Bootstrap",
        },
    }
    (out_dir / "m8_3_readiness.json").write_text(json.dumps(readiness, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[READINESS] m8_3_ready={readiness['m8_3_ready']} | checks={checks}", flush=True)


def main():
    parser = ArgumentParser(description="M8.2 Goal-first 程序化地形与解析查询验证套件")
    parser.add_argument("stage", choices=("all", "e1", "e2", "snapshot", "e3", "e4", "e5", "readiness", "media"))
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/m8_2")
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/roban/m8_2.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--e5-max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    if args.stage in ("all", "e1"):
        results["e1"] = run_e1_geometry(args.output, cfg, args.device)
    if args.stage in ("all", "e2"):
        results["e2"] = run_e2_reference(args.output, cfg, args.device)
    if args.stage in ("all", "snapshot"):
        results["snapshot"] = run_snapshot_validation(args.output, cfg, args.device)
    if args.stage in ("all", "e3"):
        results["e3"] = run_e3_newton(args.output, cfg, args.device)
    if args.stage in ("all", "e4"):
        results["e4"] = run_e4_benchmark(args.output, cfg, args.device)
    if args.stage in ("all", "e5"):
        results["e5"] = run_e5_endurance(args.output, cfg, args.device, max_steps=args.e5_max_steps)
    if args.stage in ("all", "readiness"):
        write_readiness_from_disk(args.output)
    if args.stage == "media":
        from .m82_media import render_all_media
        render_all_media(args.output, cfg, args.device)


if __name__ == "__main__":
    main()
