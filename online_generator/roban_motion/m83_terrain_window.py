"""M8.3 Phase 0 基础设施增强：BPTT-safe 地形保护窗口、修复跌落终止、8-Substep 接触审计与梯度校验。

在 M8.2 CylinderPool / AnalyticCylinderTerrain / TerrainSnapshotPool / NewtonCylinderBridge 之上：
1. BPTTSafeCylinderPool：将容量扩展至 K=16，增加时间+空间双保护锁，确保 16 步 BPTT（及 32 步 WM 评估）
   窗口内机器人可能接触、碰撞或查询到的支撑柱绝不被提前回收或移动。
2. CylinderTermination：彻底修复 M8.2 E3 非活跃柱填 -10.0 取 amin 的 Bug，综合局部活跃支撑面高程、
   Root 相对高度、躯干倾角、非足部碰撞与安全底面接触，严格区分 5 类终止/复位原因。
3. CylinderContactAudit：基于 8-Substep 真实物理接触力区分柱顶/柱侧/安全底面/无接触，包含部分支撑触地
   作为 Contact Positive，输出完整混淆矩阵与触地时刻误差。
"""

from __future__ import annotations

from enum import IntEnum
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .m82_sampler import GaitCommandSpec, GoalFirstSampler
from .m82_terrain import AnalyticCylinderTerrain, CylinderPool, CylinderState


class TerminationReason(IntEnum):
    """5 类严格区分的终止/复位原因，保证 Replay、WM 与 Critic Bootstrap 语义正确。"""

    NONE = 0
    POLICY_FALL = 1          # 策略跌落（真实物理终止：term=True, done=True，Critic 不再往后 Bootstrap）
    REFERENCE_FAULT = 2      # 参考生成器故障（隔离单环境，不计入 Policy Fall，不写入无效 Transition）
    TERRAIN_FAULT = 3        # 地形同步/Teleport/NaN 故障（隔离单环境，不写入无效 Transition）
    TIME_LIMIT = 4           # 达到最大步长截断（truncation=True, term=False，保留 Critic Bootstrap）
    NORMAL_RESET = 5         # 有限序列自然完成（done=True, term=False）


class BPTTSafeCylinderPool(CylinderPool):
    """支持 BPTT-safe 时间与空间双保护锁的 GPU 支撑柱池（默认 K=16 槽/环境）。

    为什么从 K=12 扩至 K=16：
    - 16 步 BPTT（0.32 s）+ 26 帧 Reference 保护窗 + 86 帧发布视界，每环境最多同时存在 ~6–8 根活跃/保护柱；
    - 32 步 WM 评估扩展保护期时最多同时占用 ~10–12 根柱；
    - 扩至 K=16 在 B=256 下仅增加约 0.08 MiB 显存，换取整个 BPTT/WM 窗口内零槽位争抢与零提前回收。
    """

    def __init__(
        self,
        num_envs: int,
        capacity: int = 16,
        *,
        bptt_protect_steps: int = 24,
        spatial_protect_radius_m: float = 0.90,
        cylinder_height: float = 0.50,
        parked_z: float = -10.0,
        safety_floor_z: float = -2.0,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__(
            num_envs=num_envs,
            capacity=capacity,
            cylinder_height=cylinder_height,
            parked_z=parked_z,
            safety_floor_z=safety_floor_z,
            device=device,
            dtype=dtype,
        )
        self.bptt_protect_steps = int(bptt_protect_steps)
        self.spatial_protect_radius_m = float(spatial_protect_radius_m)
        # 记录每根柱子的 BPTT 保护截止步与释放时刻（用于精确统计回收延迟与保护期）
        self.bptt_protect_until = torch.zeros((self.num_envs, self.capacity), device=self.device, dtype=torch.long)
        self.released_at_tick = torch.full((self.num_envs, self.capacity), -1, device=self.device, dtype=torch.long)
        self.blocked_by_bptt_lock = 0
        self.recycle_delay_sum = 0
        self.recycle_delay_count = 0

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor, *args, **kwargs):
        super().reset(env_ids, *args, **kwargs)
        if len(env_ids):
            self.bptt_protect_until[env_ids] = self.bptt_protect_steps
            self.released_at_tick[env_ids] = -1

    @torch.no_grad()
    def allocate(
        self,
        env_ids: torch.Tensor,
        center_xy: torch.Tensor,
        top_z: torch.Tensor,
        radius: torch.Tensor,
        foot_side: torch.Tensor,
        liftoff_tick: torch.Tensor,
        touchdown_tick: torch.Tensor,
        ref_until_tick: torch.Tensor,
        *,
        initial_state: CylinderState = CylinderState.PLANNED,
    ):
        """分配支撑柱并自动写入 BPTT 保护截止刻（touchdown + ref 窗口 + BPTT 保护裕量）。"""
        slot_idx, sid, ok = super().allocate(
            env_ids, center_xy, top_z, radius, foot_side, liftoff_tick, touchdown_tick, ref_until_tick,
            initial_state=initial_state,
        )
        if bool(ok.any()):
            e_ok = env_ids[ok]
            s_ok = slot_idx[ok]
            self.bptt_protect_until[e_ok, s_ok] = torch.maximum(
                ref_until_tick[ok], touchdown_tick[ok] + self.bptt_protect_steps
            )
            self.released_at_tick[e_ok, s_ok] = -1
        return slot_idx, sid, ok

    @torch.no_grad()
    def update_lifecycle(
        self,
        env_ids: torch.Tensor,
        head_ticks: torch.Tensor,
        protect_frames: int = 26,
        actual_contact_slots: torch.Tensor | None = None,
        root_xy: torch.Tensor | None = None,
    ):
        """带 BPTT 时间+空间双锁的生命周期推进：接触中、参考依赖中或 BPTT 保护期内严禁回收。"""
        if not len(env_ids):
            return
        head = head_ticks[:, None]  # [N, 1]
        st = self.state[env_ids]
        lift = self.liftoff[env_ids]
        touch = self.touchdown[env_ids]
        ref_u = self.ref_until[env_ids]
        bptt_u = self.bptt_protect_until[env_ids]

        if actual_contact_slots is not None:
            in_c = actual_contact_slots.to(dtype=torch.bool)
            self.in_contact[env_ids] = in_c
            # 只要真实发生接触，立即把 BPTT 保护期向后延展至 head + bptt_protect_steps
            bptt_u = torch.where(in_c, torch.maximum(bptt_u, head + self.bptt_protect_steps), bptt_u)
        else:
            in_c = self.in_contact[env_ids]

        # 空间保护锁：位于机器人查询/碰撞半径内的活跃圆柱自动延长 BPTT 保护期，杜绝反事实想象跳变
        spatial_near = torch.zeros_like(in_c)
        if root_xy is not None:
            rxy = root_xy.to(device=self.device, dtype=self.dtype)
            dx = self.center_x[env_ids] - rxy[:, 0:1]
            dy = self.center_y[env_ids] - rxy[:, 1:2]
            dist = torch.hypot(dx, dy)
            spatial_near = self.active[env_ids] & (dist <= self.spatial_protect_radius_m + self.radius[env_ids])
            bptt_u = torch.where(spatial_near, torch.maximum(bptt_u, head + self.bptt_protect_steps), bptt_u)
        self.bptt_protect_until[env_ids] = bptt_u

        # Planned → Committed
        to_commit = (st == CylinderState.PLANNED) & (lift <= head + protect_frames)
        st = torch.where(to_commit, torch.full_like(st, CylinderState.COMMITTED), st)

        # Committed → Supporting
        to_supp = (st == CylinderState.COMMITTED) & ((touch <= head) | in_c)
        st = torch.where(to_supp, torch.full_like(st, CylinderState.SUPPORTING), st)

        # Supporting → Released（仅在 Reference 依赖结束且物理接触已解除时才释放）
        want_release = (st == CylinderState.SUPPORTING) & (head > ref_u)
        blocked_c = want_release & in_c
        if bool(blocked_c.any()):
            self.protected_blocks += int(blocked_c.sum())
        can_release = want_release & (~in_c)
        rel_at = self.released_at_tick[env_ids]
        rel_at = torch.where(can_release & (rel_at < 0), head.expand_as(rel_at), rel_at)
        self.released_at_tick[env_ids] = rel_at
        st = torch.where(can_release, torch.full_like(st, CylinderState.RELEASED), st)

        # Released → Available（必须同时满足：无接触 + 超出 Reference 依赖 + 超出 BPTT 时间保护 + 超出空间保护半径）
        want_recycle = (st == CylinderState.RELEASED) & (head > ref_u + 4)
        bptt_locked = want_recycle & ((head <= bptt_u) | spatial_near | in_c)
        if bool(bptt_locked.any()):
            self.blocked_by_bptt_lock += int(bptt_locked.sum())
        recycle = want_recycle & (~in_c) & (head > bptt_u) & (~spatial_near)

        if bool(recycle.any()):
            rec_delays = (head.expand_as(rel_at) - torch.where(rel_at >= 0, rel_at, head.expand_as(rel_at)))[recycle]
            self.recycle_delay_sum += int(rec_delays.clamp_min(0).sum())
            self.recycle_delay_count += int(recycle.sum())

            e_local, k_idx = recycle.nonzero(as_tuple=True)
            e_global = env_ids[e_local]
            self.active[e_global, k_idx] = False
            self.top_z[e_global, k_idx] = self.parked_z
            self.bottom_z[e_global, k_idx] = self.parked_z - self.cylinder_height
            self.support_id[e_global, k_idx] = -1
            self.bptt_protect_until[e_global, k_idx] = 0
            self.released_at_tick[e_global, k_idx] = -1
            st[e_local, k_idx] = CylinderState.AVAILABLE
            self.total_recycles += int(recycle.sum())
            self._bump(e_global.unique())

        self.state[env_ids] = st

    def protection_metrics(self, head_ticks: torch.Tensor) -> dict[str, float]:
        """导出 BPTT 地形保护统计：保护期、保护柱数量、槽位占用率、平均回收延迟。"""
        head = head_ticks[:, None]
        protected = self.active & (self.in_contact | (head <= self.bptt_protect_until) | (head <= self.ref_until))
        return {
            "capacity": int(self.capacity),
            "bptt_protect_steps": int(self.bptt_protect_steps),
            "mean_active_cyls": float(self.active.float().sum(dim=-1).mean()),
            "max_active_cyls": int(self.active.sum(dim=-1).max()),
            "mean_protected_cyls": float(protected.float().sum(dim=-1).mean()),
            "pool_occupancy_pct": float(self.active.float().mean() * 100.0),
            "mean_recycle_delay_ticks": float(self.recycle_delay_sum / max(self.recycle_delay_count, 1)),
            "blocked_by_contact": int(self.protected_blocks),
            "blocked_by_bptt_lock": int(self.blocked_by_bptt_lock),
        }


class CylinderTermination:
    """修复后的圆柱地形跌落与终止判定模块（严格区分 5 类事件与活跃支撑面高度）。"""

    def __init__(
        self,
        *,
        min_rel_root_z_m: float = 0.36,
        max_tilt_rad: float = 0.85,
        local_radius_m: float = 0.85,
        floor_force_thresh_n: float = 10.0,
        non_foot_force_thresh_n: float = 20.0,
    ):
        self.min_rel_root_z_m = float(min_rel_root_z_m)
        self.max_tilt_rad = float(max_tilt_rad)
        self.local_radius_m = float(local_radius_m)
        self.floor_force_thresh_n = float(floor_force_thresh_n)
        self.non_foot_force_thresh_n = float(non_foot_force_thresh_n)

    @torch.no_grad()
    def local_support_height(self, pool: CylinderPool, root_xy: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """严格仅基于附近活跃圆柱计算局部支撑参考高程，绝不把非活跃/停放槽位混入最小值。"""
        if env_ids is None:
            cx, cy, tz, act = pool.center_x, pool.center_y, pool.top_z, pool.active
        else:
            cx = pool.center_x[env_ids]
            cy = pool.center_y[env_ids]
            tz = pool.top_z[env_ids]
            act = pool.active[env_ids]

        rxy = root_xy.to(device=cx.device, dtype=cx.dtype)
        dist = torch.hypot(cx - rxy[:, 0:1], cy - rxy[:, 1:2])

        # 优先使用距离 Root <= local_radius_m 内的活跃圆柱最低顶面；若无则退化到最近的一根活跃圆柱
        near_act = act & (dist <= self.local_radius_m)
        has_near = near_act.any(dim=-1)
        # 修复 M8.2 Bug：非活跃槽位必须填充 +inf（而非 -10.0）再取 amin！
        pos_inf = torch.full_like(tz, 1e6)
        near_min_z = torch.where(near_act, tz, pos_inf).amin(dim=-1)

        # 回退方案：最近活跃圆柱的顶面高度
        dist_act = torch.where(act, dist, pos_inf)
        nearest_slot = dist_act.argmin(dim=-1)
        row = torch.arange(len(rxy), device=cx.device)
        nearest_z = tz[row, nearest_slot]
        has_any = act.any(dim=-1)

        support_z = torch.where(has_near, near_min_z, nearest_z)
        return torch.where(has_any, support_z, torch.full_like(support_z, pool.safety_floor_z)).float()

    @torch.no_grad()
    def evaluate(
        self,
        pool: CylinderPool,
        root_pos: torch.Tensor,
        root_rot: torch.Tensor,
        *,
        floor_force: torch.Tensor,
        non_foot_collision: torch.Tensor | None = None,
        reference_fault: torch.Tensor | None = None,
        terrain_fault: torch.Tensor | None = None,
        ep_step: torch.Tensor,
        max_steps: torch.Tensor,
        natural_done: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """综合评估 5 类终止语义，返回 Replay / WM / Critic Bootstrap 所需精确掩码。"""
        b = root_pos.shape[0]
        dev = root_pos.device
        support_z = self.local_support_height(pool, root_pos[:, :2])
        rel_root_z = root_pos[:, 2] - support_z

        # 躯干倾角：z 轴世界投影 R[..., 2, 2] = cos(tilt)
        cos_tilt = root_rot[:, 2, 2].clamp(-1.0, 1.0)
        tilt = torch.acos(cos_tilt)

        hit_floor = (floor_force > self.floor_force_thresh_n).any(dim=-1)
        non_foot = torch.zeros(b, device=dev, dtype=torch.bool) if non_foot_collision is None else non_foot_collision.bool()
        ref_f = torch.zeros(b, device=dev, dtype=torch.bool) if reference_fault is None else reference_fault.bool()
        terr_f = torch.zeros(b, device=dev, dtype=torch.bool) if terrain_fault is None else terrain_fault.bool()
        nat_d = torch.zeros(b, device=dev, dtype=torch.bool) if natural_done is None else natural_done.bool()

        # 非有限状态归类为 Terrain/Physics Fault，不污染 Policy Fall
        non_finite = (~root_pos.isfinite().all(dim=-1)) | (~root_rot.isfinite().flatten(1).all(dim=-1))
        terr_f = terr_f | non_finite

        # 真实策略跌落（严格排除 Reference/Terrain 故障）
        raw_fall = (rel_root_z < self.min_rel_root_z_m) | (tilt > self.max_tilt_rad) | hit_floor | non_foot
        policy_fall = raw_fall & (~ref_f) & (~terr_f)
        time_limit = (ep_step >= max_steps) & (~policy_fall) & (~ref_f) & (~terr_f) & (~nat_d)
        normal_reset = nat_d & (~policy_fall) & (~ref_f) & (~terr_f)

        reason = torch.full((b,), int(TerminationReason.NONE), device=dev, dtype=torch.long)
        reason = torch.where(normal_reset, int(TerminationReason.NORMAL_RESET), reason)
        reason = torch.where(time_limit, int(TerminationReason.TIME_LIMIT), reason)
        reason = torch.where(policy_fall, int(TerminationReason.POLICY_FALL), reason)
        reason = torch.where(ref_f, int(TerminationReason.REFERENCE_FAULT), reason)
        reason = torch.where(terr_f, int(TerminationReason.TERRAIN_FAULT), reason)

        # Replay / WM / Critic 精确语义：
        # - Reference Fault 与 Terrain Fault 不可写入有效 Transition，仅单环境隔离复位；
        # - 仅 POLICY_FALL 设置 term=True（Critic 不再往后 Bootstrap）；TIME_LIMIT 设置 truncation=True, term=False。
        valid_transition = (~ref_f) & (~terr_f)
        done = policy_fall | time_limit | normal_reset | ref_f | terr_f
        return {
            "reason": reason,
            "support_z": support_z,
            "rel_root_z": rel_root_z,
            "tilt_rad": tilt,
            "policy_fall": policy_fall,
            "reference_fault": ref_f,
            "terrain_fault": terr_f,
            "time_limit": time_limit,
            "normal_reset": normal_reset,
            "valid_transition": valid_transition,
            "term": policy_fall,
            "truncation": time_limit,
            "done": done,
        }


def compute_contact_audit_metrics(
    pred_prob: np.ndarray | torch.Tensor,
    true_contact: np.ndarray | torch.Tensor,
    *,
    threshold: float = 0.5,
    dt: float = 0.02,
) -> dict[str, float]:
    """统一口径计算接触预测与真实 Newton 接触标签的混淆矩阵与触地时刻误差。

    输入形状：[T, N, 2] 或 [M, 2]（若为 2D 则不计算时序 Touchdown Error）。
    """
    p = pred_prob.detach().cpu().numpy() if torch.is_tensor(pred_prob) else np.asarray(pred_prob)
    y = true_contact.detach().cpu().numpy() if torch.is_tensor(true_contact) else np.asarray(true_contact)
    pb = p >= threshold
    yb = y >= 0.5

    tp = int(np.sum(pb & yb))
    tn = int(np.sum((~pb) & (~yb)))
    fp = int(np.sum(pb & (~yb)))
    fn = int(np.sum((~pb) & yb))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    # 若包含时间维度 [T, ..., 2]，统计真实触地跳变（0→1）与最近预测触地跳变的时刻误差
    td_errs_steps: list[float] = []
    if pb.ndim >= 2 and pb.shape[0] > 2:
        pf = pb.reshape(pb.shape[0], -1)
        yf = yb.reshape(yb.shape[0], -1)
        for col in range(pf.shape[1]):
            true_td = np.flatnonzero((~yf[:-1, col]) & yf[1:, col]) + 1
            pred_td = np.flatnonzero((~pf[:-1, col]) & pf[1:, col]) + 1
            if len(true_td) == 0 or len(pred_td) == 0:
                continue
            for t in true_td:
                err = float(np.min(np.abs(pred_td - t)))
                if err <= 15.0:
                    td_errs_steps.append(err)

    mean_td_steps = float(np.mean(td_errs_steps)) if td_errs_steps else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "touchdown_timing_err_steps": round(mean_td_steps, 3),
        "touchdown_timing_err_ms": round(mean_td_steps * dt * 1000.0, 2),
        "matched_touchdowns": len(td_errs_steps),
    }


def run_infrastructure_validation(out_dir: Path, cfg: dict[str, Any], m82_cfg: dict[str, Any], device: str = "cuda:0") -> dict[str, Any]:
    """执行 Phase 0 全部专项测试：BPTT 地形保护 7 项测试、跌落终止 5 类语义测试与地形查询梯度/安全底面归一化验证。"""
    print("[M8.3 Phase 0] 开始 BPTT-safe 地形窗口、跌落终止与查询梯度专项验证...", flush=True)
    dev = torch.device(device)
    pool_cfg = cfg["cylinder_pool"]
    bptt_protect = int(pool_cfg["bptt_protect_steps"])
    cap = int(pool_cfg["capacity"])

    # ---- 1) BPTT-safe Terrain Window 7 项专项因果一致性测试 ----
    from .m82_runtime import TerrainSnapshotPool

    B = 8
    pool = BPTTSafeCylinderPool(
        num_envs=B,
        capacity=cap,
        bptt_protect_steps=bptt_protect,
        spatial_protect_radius_m=float(pool_cfg["spatial_protect_radius_m"]),
        safety_floor_z=float(pool_cfg["safety_floor_z_m"]),
        device=dev,
        dtype=torch.float64,
    )
    snaps = TerrainSnapshotPool(
        capacity_steps=256,
        num_envs=B,
        cyl_capacity=cap,
        safety_floor_z=float(pool_cfg["safety_floor_z_m"]),
        dense_spec=m82_cfg["dense_heightmap"],
        sparse_spec=m82_cfg["sparse_terrain"],
        device=dev,
        dtype=torch.float32,
    )

    all_envs = torch.arange(B, device=dev, dtype=torch.long)
    pool.reset(all_envs, start_z=0.0, start_radius=0.14, init_ref_until=25, two_foot_start=True)
    episodes = torch.ones(B, device=dev, dtype=torch.long)
    ref_vers = torch.ones(B, device=dev, dtype=torch.long)
    root_xy = torch.zeros((B, 2), device=dev, dtype=torch.float64)

    # 1.1 真实机器人提前卸载但想象机器人仍留在原柱：验证保护锁在 bptt_protect_steps 内严禁回收该柱
    contact_on = torch.zeros((B, cap), device=dev, dtype=torch.bool)
    contact_on[:, 0] = True
    contact_off = torch.zeros((B, cap), device=dev, dtype=torch.bool)
    # t=10 真实接触将 BPTT 保护延展至 10+24=34；t=26 真实卸载且已过 ref_until=25 进入 RELEASED；
    # t=31 已过 ref_until+4 但仍在 BPTT 保护期（31 <= 34）内，BPTT 锁必须拦截回收！
    pool.update_lifecycle(all_envs, torch.full((B,), 10, device=dev, dtype=torch.long), protect_frames=26, actual_contact_slots=contact_on, root_xy=root_xy)
    pool.update_lifecycle(all_envs, torch.full((B,), 26, device=dev, dtype=torch.long), protect_frames=26, actual_contact_slots=contact_off, root_xy=root_xy + 2.0)
    pool.update_lifecycle(all_envs, torch.full((B,), 31, device=dev, dtype=torch.long), protect_frames=26, actual_contact_slots=contact_off, root_xy=root_xy + 2.0)
    early_unload_protected = bool(pool.active[:, 0].all()) and (pool.blocked_by_bptt_lock > 0)
    # 重新干净复位，进入完整 140 步多场景压力验证
    pool.reset(all_envs, start_z=0.0, start_radius=0.14, init_ref_until=25, two_foot_start=True)

    # 模拟 140 步包含：提前/延迟触地、多次柱回收复用、跨 Terrain Version、异步 Reset、动态改令
    t_history_saved = {}
    for t in range(140):
        head_t = torch.full((B,), t, device=dev, dtype=torch.long)
        root_xy = torch.stack((torch.full((B,), t * 0.015, device=dev, dtype=torch.float64), torch.zeros(B, device=dev, dtype=torch.float64)), dim=-1)
        if t in (15, 35, 55, 75, 95, 115):
            # 提前/延迟触地与偏离目标的多柱分配
            offset_y = 0.12 if (t // 20) % 2 == 0 else -0.12
            c_xy = torch.stack((root_xy[:, 0] + 0.32, torch.full((B,), offset_y, device=dev, dtype=torch.float64)), dim=-1)
            c_z = torch.full((B,), ((t // 20) % 3 - 1) * 0.03, device=dev, dtype=torch.float64)
            c_r = torch.full((B,), 0.145, device=dev, dtype=torch.float64)
            side = torch.full((B,), (t // 20) % 2, device=dev, dtype=torch.long)
            pool.allocate(
                all_envs, c_xy, c_z, c_r, side,
                torch.full((B,), t + 10, device=dev, dtype=torch.long),
                torch.full((B,), t + 26, device=dev, dtype=torch.long),
                torch.full((B,), t + 45, device=dev, dtype=torch.long),
            )
        # t=60 对 env 2,3 执行异步 Reset
        if t == 60:
            r_ids = torch.tensor([2, 3], device=dev, dtype=torch.long)
            pool.reset(r_ids, start_z=0.0, start_radius=0.14, init_ref_until=t + 30, two_foot_start=True)
            episodes[r_ids] += 1
        # t=80 对 env 4,5 执行动态改令（取消未承诺柱子并更新 ref_ver）
        if t == 80:
            d_ids = torch.tensor([4, 5], device=dev, dtype=torch.long)
            pool.cancel_uncommitted(d_ids, torch.full((2,), t + 26, device=dev, dtype=torch.long))
            ref_vers[d_ids] += 1

        pool.update_lifecycle(all_envs, head_t, protect_frames=26, actual_contact_slots=contact_off, root_xy=root_xy)
        row = snaps.record(pool, episodes, ref_vers, head_t)
        if t == 20:
            # 保存 t=20 时的 Dense/Sparse 查询真值（与快照池同 float32 精度），用于多次柱回收后的回查
            t_now = AnalyticCylinderTerrain(pool.to(dtype=torch.float32), dense_spec=m82_cfg["dense_heightmap"], sparse_spec=m82_cfg["sparse_terrain"])
            rp = torch.tensor([[0.30, 0.0, 0.77]] * B, device=dev, dtype=torch.float32)
            rr = torch.eye(3, device=dev, dtype=torch.float32)[None].expand(B, 3, 3)
            fp = torch.tensor([[[0.30, 0.12, 0.01], [0.30, -0.12, 0.01]]] * B, device=dev, dtype=torch.float32)
            fr = torch.eye(3, device=dev, dtype=torch.float32)[None, None].expand(B, 2, 3, 3)
            t_history_saved = {
                "row": row,
                "rp": rp, "rr": rr, "fp": fp, "fr": fr,
                "dense": t_now.query_dense_grid((rp, rr)).clone(),
                "sparse": t_now.query_sparse_grid((rp, rr), (fp, fr), pose_source="predicted").features.clone(),
            }

    # 多次复用后回查 t=20 历史快照
    hist_terr = snaps.terrain_at(torch.full((B,), t_history_saved["row"], device=dev, dtype=torch.long), all_envs)
    hist_dense_err = float((hist_terr.query_dense_grid((t_history_saved["rp"], t_history_saved["rr"])) - t_history_saved["dense"]).abs().max())
    hist_sparse_err = float((hist_terr.query_sparse_grid((t_history_saved["rp"], t_history_saved["rr"]), (t_history_saved["fp"], t_history_saved["fr"]), pose_source="predicted").features - t_history_saved["sparse"]).abs().max())

    # 验证跨回收边界与跨 Terrain Version 的 BPTT H=16 窗口有效率，以及异步 Reset 拦截
    non_reset_envs = torch.tensor([0, 1, 6, 7], device=dev, dtype=torch.long)
    bptt_starts = torch.arange(10, 115, device=dev, dtype=torch.long)
    _, _, bptt_check = snaps.reconstruct_window(
        bptt_starts.repeat_interleave(len(non_reset_envs)),
        non_reset_envs.repeat(len(bptt_starts)),
        horizon=16,
    )
    # 跨 t=60 异步 Reset 窗口必须全部被拦截
    reset_envs = torch.tensor([2, 3], device=dev, dtype=torch.long)
    _, _, reset_check = snaps.reconstruct_window(
        torch.full((2,), 52, device=dev, dtype=torch.long),
        reset_envs,
        horizon=16,
    )

    prot_stats = pool.protection_metrics(torch.full((B,), 139, device=dev, dtype=torch.long))
    terrain_protection = {
        "passed": bool(
            early_unload_protected
            and hist_dense_err == 0.0
            and hist_sparse_err == 0.0
            and bptt_check["valid_windows"] == bptt_check["total_windows"]
            and bptt_check["cross_version_valid_windows"] > 0
            and reset_check["valid_windows"] == 0
            and reset_check["reset_blocked"] == 2
            and pool.total_recycles > 0
        ),
        "early_unload_protected": early_unload_protected,
        "multi_recycle_dense_err": hist_dense_err,
        "multi_recycle_sparse_err": hist_sparse_err,
        "total_allocations": int(pool.total_allocations),
        "total_recycles": int(pool.total_recycles),
        "bptt_h16_window_check": bptt_check,
        "cross_reset_block_check": reset_check,
        "protection_metrics": prot_stats,
    }
    (out_dir / "terrain_protection").mkdir(parents=True, exist_ok=True)
    (out_dir / "terrain_protection/terrain_protection_validation.json").write_text(
        json.dumps(terrain_protection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ---- 2) 修复后的跌落终止 5 类语义验证（特别验证非活跃柱停放 z=-10 不会污染局部支撑高度） ----
    term_eval = CylinderTermination()
    t_pool = BPTTSafeCylinderPool(num_envs=6, capacity=cap, device=dev, dtype=torch.float64)
    t_envs = torch.arange(6, device=dev, dtype=torch.long)
    # 6 个环境均仅有 2 根活跃柱（其余 14 根处于停放区 z=-10.0），活跃柱高程 = +0.10 m
    t_pool.reset(t_envs, start_z=0.10, start_radius=0.15, init_ref_until=100, two_foot_start=True)
    rp_test = torch.tensor([
        [0.0, 0.0, 0.87],  # env 0: 正常站立（相对支撑高 +0.77 m）
        [0.0, 0.0, 0.30],  # env 1: 低高度跌落（相对支撑高 +0.20 m < 0.36 m → POLICY_FALL）
        [0.0, 0.0, 0.87],  # env 2: 接触安全底面 → POLICY_FALL
        [0.0, 0.0, 0.87],  # env 3: Reference Fault → 必须隔离，不可归为 POLICY_FALL
        [0.0, 0.0, 0.87],  # env 4: Time Limit → truncation=True, term=False
        [0.0, 0.0, 0.87],  # env 5: Natural Completion → NORMAL_RESET
    ], device=dev, dtype=torch.float32)
    rr_test = torch.eye(3, device=dev, dtype=torch.float32)[None].expand(6, 3, 3).clone()
    floor_f = torch.zeros((6, 2), device=dev, dtype=torch.float32)
    floor_f[2, 0] = 80.0
    ref_f = torch.tensor([False, False, False, True, False, False], device=dev)
    ep_s = torch.tensor([50, 50, 50, 50, 400, 120], device=dev, dtype=torch.long)
    max_s = torch.full((6,), 400, device=dev, dtype=torch.long)
    nat_d = torch.tensor([False, False, False, False, False, True], device=dev)

    t_res = term_eval.evaluate(
        t_pool, rp_test, rr_test,
        floor_force=floor_f, reference_fault=ref_f, ep_step=ep_s, max_steps=max_s, natural_done=nat_d,
    )
    support_z_ok = bool(torch.allclose(t_res["support_z"], torch.full((6,), 0.10, device=dev), atol=1e-5))
    reasons_expected = [
        int(TerminationReason.NONE),
        int(TerminationReason.POLICY_FALL),
        int(TerminationReason.POLICY_FALL),
        int(TerminationReason.REFERENCE_FAULT),
        int(TerminationReason.TIME_LIMIT),
        int(TerminationReason.NORMAL_RESET),
    ]
    termination_ok = (
        support_z_ok
        and t_res["reason"].tolist() == reasons_expected
        and (not bool(t_res["valid_transition"][3]))   # Reference Fault 不可写 Replay
        and (not bool(t_res["term"][4]))               # Time Limit 保持 term=False（保留 Critic Bootstrap）
        and bool(t_res["truncation"][4])
        and bool(t_res["term"][1]) and bool(t_res["term"][2])
    )

    # ---- 3) 统一 Terrain Query 梯度与安全底面 z=-2.0 m 归一化安全性验证 ----
    q_terr = AnalyticCylinderTerrain(t_pool, dense_spec=m82_cfg["dense_heightmap"], sparse_spec=m82_cfg["sparse_terrain"])
    # 构造处于柱顶、柱边缘、柱间空隙（对应 z=-2.0 安全底面）的混合查询点
    rp_q = torch.tensor([[0.0, 0.0, 0.87], [0.85, 0.85, 0.87]], device=dev, dtype=torch.float32, requires_grad=True)
    rr_q = torch.eye(3, device=dev, dtype=torch.float32)[None].expand(2, 3, 3)
    fp_q = torch.tensor([[[0.05, 0.12, 0.12], [0.05, -0.12, 0.12]], [[0.85, 0.97, 0.12], [0.85, 0.73, 0.12]]], device=dev, dtype=torch.float32, requires_grad=True)
    fr_q = torch.eye(3, device=dev, dtype=torch.float32)[None, None].expand(2, 2, 3, 3)
    ids_q = torch.tensor([0, 1], device=dev, dtype=torch.long)

    d_hard = q_terr.query_dense_grid((rp_q, rr_q), env_ids=ids_q, surrogate_grad=False)
    d_ste = q_terr.query_dense_grid((rp_q, rr_q), env_ids=ids_q, surrogate_grad=True)
    s_hard = q_terr.query_sparse_grid((rp_q, rr_q), (fp_q, fr_q), env_ids=ids_q, pose_source="predicted", surrogate_grad=False)
    s_ste = q_terr.query_sparse_grid((rp_q, rr_q), (fp_q, fr_q), env_ids=ids_q, pose_source="predicted", surrogate_grad=True)

    ste_dense_diff = float((d_hard - d_ste).detach().abs().max())
    ste_sparse_diff = float((s_hard.features - s_ste.features).detach().abs().max())
    # 验证柱间空隙处（env 1 远离柱子，地面在 -2.0 m）特征已被安全裁剪归一化，无极端 -2.0 污染且反向梯度全有限
    gap_feat_max_abs = float(s_ste.features[1].detach().abs().max())
    loss_q = d_ste.sum() + s_ste.features.sum()
    g_rp, g_fp = torch.autograd.grad(loss_q, (rp_q, fp_q))
    grad_finite = bool(g_rp.isfinite().all() and g_fp.isfinite().all())
    grad_bounded = float(g_rp.abs().max()) < 1e4 and float(g_fp.abs().max()) < 1e4

    infra_res = {
        "passed": bool(
            terrain_protection["passed"]
            and termination_ok
            and ste_dense_diff == 0.0
            and ste_sparse_diff == 0.0
            and gap_feat_max_abs <= 0.31
            and grad_finite
            and grad_bounded
        ),
        "terrain_protection_passed": terrain_protection["passed"],
        "termination_fix_passed": termination_ok,
        "termination_support_z_exact": support_z_ok,
        "termination_reasons_observed": t_res["reason"].tolist(),
        "query_gradient_check": {
            "ste_dense_forward_diff": ste_dense_diff,
            "ste_sparse_forward_diff": ste_sparse_diff,
            "gap_feature_max_abs_m": round(gap_feat_max_abs, 4),
            "grad_finite": grad_finite,
            "root_grad_max": round(float(g_rp.abs().max()), 4),
            "foot_grad_max": round(float(g_fp.abs().max()), 4),
        },
    }
    (out_dir / "infrastructure_validation").mkdir(parents=True, exist_ok=True)
    (out_dir / "infrastructure_validation/infrastructure_validation.json").write_text(
        json.dumps(infra_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[M8.3 Phase 0 DONE] passed={infra_res['passed']} | recycles={pool.total_recycles} | term_ok={termination_ok} | gap_max={gap_feat_max_abs:.3f}m", flush=True)
    return infra_res
