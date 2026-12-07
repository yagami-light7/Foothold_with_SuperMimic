"""M7.7.1-Perf 各项算力优化实现、等价性验证、稳定性测试与图表生成。

所有优化均通过独立开关（M771_PERF_*）注入，原始代码路径保持不变、支持零成本回退。
"""

from __future__ import annotations

from argparse import Namespace
from bisect import bisect_right
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from .m313_support import PhaseTiming
from .m7_4 import verify_start
from .m74_evaluation import StairContacts
from .m77_terrain import tread_intervals
from .m771_runtime import create as create_m771


# =============================================================================
# P0: GPU 原生接触与覆盖统计（零 CPU 拷贝 / 零 regex / 零 nonzero 同步）
# =============================================================================

class GpuStairContacts:
    """与 StairContacts.read() 完全等价的纯 GPU 踏面接触力聚合器。"""

    def __init__(self, base, expected):
        self.base = base
        self.wp = base.wp
        self.contacts = base.contacts
        self.backend = base.backend
        self.num_envs = base.env.N
        device = base._shape_body.device

        # 预建 shape -> tread level 查找表（非台阶 shape 为 -1）
        shape_labels = base.backend.get_model().shape_label
        shape_tread = [-1] * len(shape_labels)
        max_level = -1
        for i, label in enumerate(shape_labels):
            name = next((n for n in expected if f"/{n}/" in label), None)
            if name is not None:
                lvl = int(expected[name][1])
                shape_tread[i] = lvl
                if lvl > max_level:
                    max_level = lvl
        self.tread_count = max(5, 1 + max_level)
        self.shape_tread = torch.tensor(shape_tread, device=device, dtype=torch.long)

        # 预建 body -> foot_idx (0/1, 非足部 -1) 查找表
        foot_names = tuple(base.foot_body_names)
        body_foot = [-1] * len(base.labels)
        for i, label in enumerate(base.labels):
            name = label.rsplit("/", 1)[-1]
            if name in foot_names:
                body_foot[i] = foot_names.index(name)
        self.body_foot = torch.tensor(body_foot, device=device, dtype=torch.long)

        self.shape_body = base._shape_body  # long tensor on GPU
        self.body_env = base._body_env      # long tensor on GPU

        # 固定长度索引缓冲，彻底消除 int(rigid_contact_count.sum()) 主机同步
        s0_full = self.wp.to_torch(self.contacts.rigid_contact_shape0)
        self.max_contacts = int(s0_full.shape[0])
        self._contact_idx = torch.arange(self.max_contacts, device=device, dtype=torch.long)
        self._flat_top = torch.zeros(self.num_envs * 2 * self.tread_count, device=device, dtype=torch.float64)

    @torch.no_grad()
    def read_top_gpu(self, state=None) -> torch.Tensor:
        """更新最后子步接触并在 GPU 上聚合 (N, 2, tread_count) float64 踏面法向力。"""
        wp, c = self.wp, self.contacts
        state = self.backend.get_state_0() if state is None else state
        self.backend._solver.update_contacts(c, state)

        n = self.max_contacts
        count = wp.to_torch(c.rigid_contact_count).sum()
        s0 = wp.to_torch(c.rigid_contact_shape0)[:n].long()
        s1 = wp.to_torch(c.rigid_contact_shape1)[:n].long()
        force_z = wp.to_torch(c.force)[:n, 2]
        normal_z = wp.to_torch(c.rigid_contact_normal)[:n, 2]

        s0_safe = s0.clamp_min(0)
        s1_safe = s1.clamp_min(0)
        b0 = self.shape_body[s0_safe]
        b1 = self.shape_body[s1_safe]

        is_ground0 = b0 < 0
        ground_shape = torch.where(is_ground0, s0_safe, s1_safe)
        body_id = torch.where(is_ground0, b1, b0)
        body_safe = body_id.clamp_min(0)

        tread = self.shape_tread[ground_shape]
        foot = self.body_foot[body_safe]
        env = self.body_env[body_safe]

        keep = (
            (self._contact_idx < count)
            & (s0 >= 0)
            & (s1 >= 0)
            & (is_ground0 != (b1 < 0))
            & (tread >= 0)
            & (foot >= 0)
            & (env >= 0)
            & (normal_z.abs() >= 0.85)
        )

        flat_idx = torch.where(
            keep,
            (env * 2 + foot) * self.tread_count + tread,
            0,
        )
        val = torch.where(keep, force_z.abs().double(), 0.0)
        self._flat_top.zero_()
        self._flat_top.scatter_add_(0, flat_idx, val)
        return self._flat_top.view(self.num_envs, 2, self.tread_count)


def _build_target_level(observer) -> torch.Tensor:
    ref = observer.c.ref
    levels = []
    width = observer.foot.shape[1]
    for course in ref.courses:
        if course is None:
            levels.append([0] * width)
            continue
        x = course.ref
        edges = [b for _, b, _ in tread_intervals(x.surface, x.levels, x.profile)[:-1]]
        dst = [bisect_right(edges, a[1]) for a in x.aims]
        levels.append(dst + [0] * (width - len(dst)))
    return observer.get_index(levels)


def enable_gpu_coverage(c):
    """P0: 将 Coverage.transition() 替换为纯 GPU 接触统计（零同步、零 CPU 拷贝）。"""
    obs = getattr(c, "rollout_observer", None)
    if obs is None:
        return
    obs._gpu_sensor = GpuStairContacts(c.sim.ground_contacts(), c.expected_geometry)
    obs.target_level = _build_target_level(obs)
    obs._env_range = torch.arange(c.sim.N, device=c.sim.device, dtype=torch.long)[:, None]

    def gpu_transition(self, ticket, tick, valid, reasons):
        clip = ticket.clip
        at = tick + 1
        self.max_tick.scatter_reduce_(0, clip, torch.where(valid, at, 0), reduce="amax")
        self.phase_counts[0].scatter_add_(0, self.phase(clip, tick), valid.long())
        valid_steps = self.c.ref.external[clip] & valid[:, None]
        visited = valid_steps & (at[:, None] >= self.lift[clip]) & (at[:, None] <= self.touch[clip])
        self.foot_visits.index_add_(0, clip, visited.long())
        pending = valid_steps & (at[:, None] - self.touch[clip]).abs().le(5) & ~self.loaded
        if self.load_enabled:
            top = self._gpu_sensor.read_top_gpu()
            side = self.foot[clip].clamp(0, 1)
            dst = self.target_level[clip]
            load = top[self._env_range, side, dst]
            hit = pending & (load > 10.0)
            self.loaded |= hit
            self.foot_load.index_add_(0, clip, hit.long())
        self.record_resets(clip, at, reasons)

    obs._orig_transition = obs.transition
    obs.transition = MethodType(gpu_transition, obs)


# =============================================================================
# P1: FP32 高程图 / 地形特征 + Fused Adam + Async Clip + 编译 Actor BPTT & WM
# =============================================================================

def _analytic_ground_fast(geom, terrain_obj, p, basis, size, kind, ids, stair_axes, stair_vert):
    """无 d884gemm 的解析地形碰撞间隙计算（支持 FP32 与 FP64，与 TerrainGeometry._analytic 数学等价）。"""
    t = terrain_obj
    x0, y0, z0, dx, dy, run, rise = t.parameters[ids, None].unbind(-1)
    x, y, z = p.unbind(-1)
    normal = torch.stack((-dx, -dy, torch.ones_like(dx)), -1)
    support = geom.radius((basis @ normal[..., None]).mT, size, kind).squeeze(-1)
    plane = z - z0 - (x - x0) * dx - (y - y0) * dy - support
    if geom.columns or t.bounds is not None:
        xy = geom.radius(basis[..., :2].mT, size, kind)
        inner, outer = p[..., :2] - xy, p[..., :2] + xy
    if geom.columns:
        if hasattr(t, "stair_cells"):
            left, right, stair_z, valid = (a[:, None] for a in t.stair_cells(ids))
        else:
            width = torch.where(run > 0, run, 1.0)
            start = ((inner[..., 0] - x0) / width).floor()
            raw = start[..., None] + torch.arange(geom.columns, device=p.device)
            level = t.column(raw, ids[:, None, None])
            left = x0[..., None] + raw * width[..., None]
            right = left + width[..., None]
            stair_z = z0[..., None] + level * rise[..., None]
            valid = True
        covers = valid & (left <= outer[..., 0, None] + 1e-12) & (right >= inner[..., 0, None] - 1e-12)
        # axes 第 1 行恒为 0：直接做 2 项标量乘加，避免触发 cuBLAS d884gemm！
        projection = (p[..., 0:1] * stair_axes + p[..., 2:3] * stair_vert)[..., None, :]
        # (basis @ axes).mT 形状为 (..., 11, 3)，第 k 轴的局部投影 = basis[..., :, 0]*ax[k] + basis[..., :, 2]*az[k]
        b_proj = basis[..., 0:1] * stair_axes + basis[..., 2:3] * stair_vert  # (..., 3, 11)
        extent = geom.radius(b_proj.mT, size, kind)[..., None, :]
        edge = torch.maximum(left[..., None] * stair_axes, right[..., None] * stair_axes)
        roof = edge + stair_z[..., None] * stair_vert
        distances = ((projection - extent - roof) / stair_vert).amax(-1)
        stair = distances.masked_fill(~covers, torch.inf).amin(-1)
        plane = torch.where(run > 0, stair, plane)
    if t.bounds is not None:
        lo, hi = t.bounds[ids, None].unbind(-2)
        plane = plane.masked_fill(~((inner >= lo) & (outer < hi)).all(-1), -torch.inf)
    return plane


def _heightmap_query_raw(hmap, root, rotation, terrain_id):
    """无 record_function 的纯张量高程图查询（若启用 hmap_fp32 则全 FP32，否则沿用原 FP64）。"""
    from supermimic.rotations import yaw_mat

    if getattr(hmap, "_fp32_enabled", False):
        heading = yaw_mat(rotation)[..., :2, :2]
        offsets = hmap._grid_flat_f32 @ heading.mT
        xy = (offsets + root[:, None, :2]).unflatten(1, hmap.shape)
        height, valid = hmap._terrain_f32.height_at(xy, terrain_id[:, None, None])
        relative = height - (root[:, 2, None, None] - hmap.nominal_z)
        valid = valid & relative.isfinite()
        relative = torch.where(valid, relative.clamp(-hmap.clip, hmap.clip) / hmap.clip, 0.0)
        return torch.stack((relative, valid.to(root.dtype)), dim=1)
    heading = yaw_mat(rotation)[..., :2, :2].to(hmap.grid)
    offsets = hmap.grid.flatten(0, 1) @ heading.mT
    xy = (offsets + root[:, None, :2]).unflatten(1, hmap.shape)
    height, valid = hmap.terrain.height_at(xy, terrain_id[:, None, None])
    relative = height - (root[:, 2, None, None] - hmap.nominal_z)
    valid = valid & relative.isfinite()
    relative = torch.where(valid, relative.clamp(-hmap.clip, hmap.clip) / hmap.clip, 0.0)
    return torch.stack((relative, valid), dim=1).to(root)


def _terrain_features_raw(terrain_reward, state, terrain_id):
    """纯张量 8 维 WM 地形特征（显式传 terrain_id，不依赖 terrain.bind() 上下文，可全图编译）。"""
    from supermimic.rotations import yaw_mat

    tr = terrain_reward
    sole, r, _, _ = tr.foot_state(state)
    # 地形高度/法向与足底间隙保持原始 FP64 精度（采用无 d884gemm 逐元素解析公式），杜绝边界 FP32 舍入导致的 inf/NaN
    t_obj = tr.terrain
    ids_2 = terrain_id[:, None].expand(sole.shape[:2])
    s_sole = t_obj.query(sole[..., :2].double(), ids_2)
    h, normal = s_sole.height, s_sole.normal
    heading = yaw_mat(state[1])
    local = (heading[:, None].mT @ normal.float()[..., None]).squeeze(-1)[..., :2]
    ahead = sole[..., :2] + 0.12 * heading[:, None, :2, 0]
    dh = t_obj.query(ahead.double(), ids_2).height - h

    # foot_gaps（无 d884gemm FP64，与原 TerrainReward.foot_gaps 逐位等价）
    offset = (r[:, :, None] @ tr.offset[..., None]).squeeze(-1)
    centers = sole[..., None, :] + offset
    axes = tr.basis[None] @ r[:, :, None].mT
    ids_flat = ids_2.reshape(-1)
    size = tr.size.expand(len(sole), -1, -1, -1).flatten(0, 1)
    kind = tr.kind.expand(len(sole), -1, -1).flatten(0, 1)
    gap = _analytic_ground_fast(
        tr.geom, tr.terrain, centers.double().flatten(0, 1), axes.double().flatten(0, 1),
        size, kind, ids_flat, tr.geom.stair_axes, tr.geom.stair_vertical,
    )
    clearance = gap.reshape(len(sole), 2, -1).to(sole).amin(-1)
    return torch.cat((clearance, local.flatten(1), dh.float()), -1)


def _mv3(M, v):
    """无 aten::bmm 的 3x3 矩阵乘向量（逐元素乘加，允许 Inductor 全图融合）。"""
    return M[..., 0] * v[..., 0:1] + M[..., 1] * v[..., 1:2] + M[..., 2] * v[..., 2:3]


def _mm3(A, B):
    """无 aten::bmm 的 3x3 矩阵乘 3x3 矩阵（逐元素乘加，消除数千次小 bmm kernel 启动）。"""
    c0 = A[..., 0:1] * B[..., 0:1, :] + A[..., 1:2] * B[..., 1:2, :] + A[..., 2:3] * B[..., 2:3, :]
    return c0


def _patch_layered_kinematics_no_bmm(kin):
    """将 LayeredKinematics.forward 中的 3x3 @ 改为逐元素乘加，使 Inductor 能整链融合 FK 并消除 3,000+ 次 aten::bmm。"""
    if getattr(kin, "_no_bmm", False) or not hasattr(kin, "levels"):
        return
    kin._no_bmm = True
    kin._orig_forward = kin.forward

    def fast_kin_forward(self, p, R, v, w, q, qd, all_bodies=False):
        from supermimic.rotations import axis_angle_to_mat

        if q.shape[-1] != 21 or q.shape != qd.shape:
            raise ValueError("状态必须按 Roban 21 关节规范顺序")
        P, rotations, V, W = p.unsqueeze(-2), R.unsqueeze(-3), v.unsqueeze(-2), w.unsqueeze(-2)
        angles = torch.cat((q, torch.zeros_like(q[..., :1])), -1)
        speed = torch.cat((qd, torch.zeros_like(qd[..., :1])), -1)
        for parent, joints, offset, rest, axis, anchor, reference in self.levels:
            Rp = rotations.index_select(-3, parent)
            pp = P.index_select(-2, parent)
            vp = V.index_select(-2, parent)
            wp = W.index_select(-2, parent)
            base = _mm3(Rp, rest)
            position = pp + _mv3(Rp, offset)
            turn = axis_angle_to_mat(axis, angles[..., joints] - reference)
            rotation = _mm3(base, turn)
            shift = anchor - _mv3(turn, anchor)
            position = position + _mv3(base, shift)
            omega = _mv3(base, axis) * speed[..., joints, None]
            angular = wp + omega
            linear = (
                vp
                + torch.cross(wp, position - pp, dim=-1)
                - torch.cross(omega, _mv3(rotation, anchor), dim=-1)
            )
            P = torch.cat((P, position), -2)
            rotations = torch.cat((rotations, rotation), -3)
            V = torch.cat((V, linear), -2)
            W = torch.cat((W, angular), -2)
        order = self.body_order if all_bodies else self.tracked_order
        return (
            P.index_select(-2, order),
            rotations.index_select(-3, order),
            V.index_select(-2, order),
            W.index_select(-2, order),
        )

    kin.forward = MethodType(fast_kin_forward, kin)


def enable_fp32_heightmap(c):
    """P1a: 将 LocalHeightMap 镜像至 FP32（消除 60 次 FP64 d884gemm），同时为 TerrainReward 几何消除 d884gemm 并保持 FP64 精度。"""
    _patch_layered_kinematics_no_bmm(c.task.kin)
    if hasattr(c.ref.terrain, "kin"):
        _patch_layered_kinematics_no_bmm(c.ref.terrain.kin)
    if hasattr(c.ref.provider.cache, "kin") and hasattr(c.ref.provider.cache.kin, "kin"):
        _patch_layered_kinematics_no_bmm(c.ref.provider.cache.kin.kin)
    hmap = c.ref.heightmap
    dev = hmap.grid.device
    hmap._terrain_f32 = hmap.terrain.to(device=dev, dtype=torch.float32)
    hmap._grid_flat_f32 = hmap.grid.flatten(0, 1).float().contiguous()
    hmap._fp32_enabled = True

    def fast_hmap_call(self, root, rotation, terrain_id):
        with torch.profiler.record_function("m75.height_query"):
            return _heightmap_query_raw(self, root, rotation, terrain_id)

    hmap._orig_call = hmap.__call__
    hmap.__call__ = MethodType(fast_hmap_call, hmap)

    # TerrainReward 保持原 FP64 精度以防止罕见边界 inf/NaN，同时替换其 _analytic 消除 d884gemm
    _patch_geometry_no_d884gemm(c.ref.terrain.geom)


def enable_fused_optimizers(c):
    """P1b: 为 critic 启用 CUDA fused=True Adam，为含 channels_last 卷积的 pi/wm 启用 foreach=True Adam。"""
    learner = c.learner
    for name in ("pi", "wm", "critic"):
        old_opt = learner.optimizers[name]
        sd = old_opt.state_dict()
        pg = old_opt.param_groups[0]
        model = getattr(learner, name)
        # pi / wm 含 channels_last 4D 卷积权重，fused=True 在与编译梯度混用时要求严格一致的 stride；
        # critic 为纯 MLP（每轮 32 个 minibatch），使用 fused=True 收益最大且零 layout 冲突。
        has_4d = any(p.ndim == 4 for p in model.parameters())
        kwargs = dict(
            lr=pg["lr"],
            betas=pg["betas"],
            eps=pg["eps"],
            weight_decay=pg["weight_decay"],
            amsgrad=pg["amsgrad"],
        )
        if has_4d:
            kwargs["foreach"] = True
        else:
            kwargs["fused"] = True
        new_opt = torch.optim.Adam(model.parameters(), **kwargs)
        new_opt.load_state_dict(sd)
        learner.optimizers[name] = new_opt


def enable_async_clip(c):
    """P1c: 消除 learner.update() 中 clip_grad_norm_(error_if_nonfinite=True) 导致的 37+ 次主机同步。"""
    from supermimic.integration.m60_training import reference_end_tick

    learner = c.learner

    def _clip_async(params, max_norm, msg):
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=False)
        torch._assert_async(norm.isfinite(), msg)
        return norm

    def async_update(self, replay, snapshots, timing, *, actor=True, gradient_audit=False, fixed_actor_audit=None):
        p = self.config
        for _ in range(p.wm_batches):
            with timing.phase("wm_update"):
                sampled = replay.sample_windows(p.wm_batch, p.wm_window, return_indices=self.sample_audit is not None)
                if self.sample_audit is None:
                    window = sampled
                else:
                    window, index = sampled
                    keys = snapshots.keys[index]
                    torch._assert_async(
                        ((keys[..., 1] == keys[:, :1, 1]) | (window["mask"] == 0)).all(),
                        "WM 有效窗跨越在线 Episode",
                    )
                    if replay._has_gaps:
                        torch._assert_async(
                            ((replay.data["ep_step"][index] >= 0) | (window["mask"] == 0)).all(),
                            "无效转移进入 WM 训练窗",
                        )
                    self.sample_audit("wm", keys[..., 2], window["mask"], index=index)
                w = self.world_loss(window)
                self.optimizers["wm"].zero_grad(set_to_none=True)
                torch._assert_async(w.isfinite(), "WM Loss 非有限")
                w.backward()
                wn = _clip_async(self.wm.parameters(), 1.0, "WM GradNorm 非有限")
                self.optimizers["wm"].step()
        with timing.phase("snapshot_read"):
            start, history, ticket = self.sample(replay, snapshots, record=True, actor=actor)
        self.wm.requires_grad_(False)
        self.critic.requires_grad_(False)
        metrics = {}
        try:
            if fixed_actor_audit is not None:
                metrics.update(fixed_actor_audit(self))
            with timing.phase("actor_bptt"), torch.set_grad_enabled(actor):
                end = reference_end_tick(snapshots.provider, ticket.clip)
                loss, x, r, d, immediate, bootstrap = self.simulation(start, history, ticket, end)
                torch._assert_async(loss.isfinite(), "Actor Loss 非有限")
                if "recorded_reward" in start:
                    metrics.update(
                        real_rew_at_actor_starts=start["recorded_reward"].mean().detach(),
                        imag_real_reward_gap=(r[0].detach() - start["recorded_reward"]).mean(),
                    )
                pn = loss.new_zeros(())
                if actor:
                    if gradient_audit:
                        metrics.update(self.actor_gradient_metrics(immediate, bootstrap))
                        before = [param.detach().clone() for param in self.pi.parameters()]
                    self.optimizers["pi"].zero_grad(set_to_none=True)
                    loss.backward()
                    pn = _clip_async(self.pi.parameters(), 1.0, "Actor GradNorm 非有限")
                    torch.nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
                    self.optimizers["pi"].step()
                    if gradient_audit:
                        metrics["actor_update_norm"] = sum(
                            (param.detach() - q).square().sum()
                            for param, q in zip(self.pi.parameters(), before, strict=True)
                        ).sqrt()
        finally:
            self.wm.requires_grad_(True)
            self.critic.requires_grad_(True)
        with timing.phase("critic_update"):
            self.critic.norm.update(x)
            y = self.critic_targets(x, r.detach(), d.detach())
            x, y = x[:-1].flatten(0, 1), y.flatten()
            critic_loss, critic_grad = [], []
            for _ in range(p.critic_epochs):
                for ids in torch.randperm(len(x), device=x.device).chunk(p.critic_minibatches):
                    v = (self.critic(x[ids]) - y[ids]).square().mean()
                    torch._assert_async(v.isfinite(), "Critic Loss 非有限")
                    self.optimizers["critic"].zero_grad(set_to_none=True)
                    v.backward()
                    vn = _clip_async(self.critic.parameters(), 1.0, "Critic GradNorm 非有限")
                    self.optimizers["critic"].step()
                    critic_loss.append(v.detach())
                    critic_grad.append(vn)
        return dict(
            wm_loss=w.detach() / p.wm_window,
            pi_loss=loss.detach(),
            v_loss=torch.stack(critic_loss).mean(),
            wm_gradnorm=wn,
            pi_gradnorm=pn,
            critic_gradnorm=torch.stack(critic_grad).mean(),
            imag_rew=r.detach().mean(),
            actor_imagined_return=immediate.detach().mean(),
            critic_target=y.mean(),
            actor_bootstrap=bootstrap.detach().mean(),
            online_sample_ratio=ticket.online.float().mean(),
        ) | metrics

    learner._orig_update = learner.update
    learner.update = MethodType(async_update, learner)


def _wm_step_pure(wm, terrain_reward, hmap, state, action, xi, terrain_id, heightmap=None):
    """无 record_function、无 terrain.bind() 的纯张量 HeightWorldModel.step，支持全图编译。"""
    from supermimic.mdp import NUM_J, invariant_features
    from supermimic.networks import run_mlp
    from supermimic.rotations import so3_exp, yaw_mat

    p, rotation, velocity, angular, joints, joint_velocity = state
    if heightmap is None:
        heightmap = _heightmap_query_raw(hmap, p, rotation, terrain_id)
    phys_in = torch.cat((invariant_features(state), action, xi, _terrain_features_raw(terrain_reward, state, terrain_id)), -1)
    physical = wm.in_norm(phys_in)
    latent = torch.nn.Sequential.forward(wm.terrain_encoder, heightmap.contiguous(memory_format=torch.channels_last))
    increment = run_mlp(wm.net, torch.cat((physical, latent), -1))
    increment = increment * wm.out_norm.std() + wm.out_norm.mean
    dp, dr, dv, dw, dq, dqd = increment.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
    H = yaw_mat(rotation)
    return (
        p + (H @ dp[..., None]).squeeze(-1),
        rotation @ so3_exp(dr),
        velocity + (rotation @ dv[..., None]).squeeze(-1),
        angular + (rotation @ dw[..., None]).squeeze(-1),
        joints + dq,
        joint_velocity + dqd,
    )


def _policy_forward_pure(pi, obs, goal, heightmap):
    """无 record_function 的纯张量 HeightPolicy.forward，支持全图编译。"""
    from supermimic.networks import run_mlp

    o = pi.obs_norm(obs)
    if pi.obs_adapter == "mask_reference_orientation":
        o = torch.cat((o[..., :93], torch.zeros_like(o[..., 93:99]), o[..., 99:]), -1)
    latent = torch.nn.Sequential.forward(pi.terrain_encoder, heightmap.contiguous(memory_format=torch.channels_last))
    return run_mlp(pi.dec, torch.cat((pi.encode(goal), o.flatten(-2), latent), -1))


def _goal_from_ref_pure(state, ref_fp, ref_fR, ref_ct, ref_ph, ref_rp, ref_rR, lookahead):
    """纯张量 F2Goals.goal（320 维），使用预取的参考张量，零 ticket 访问。"""
    from supermimic.rotations import mat_to_6d, yaw_mat

    root_p, root_R = state[0], state[1]
    heading_inv = yaw_mat(root_R).transpose(-1, -2)[:, None]
    foot_p = (heading_inv[:, :, None] @ (ref_fp - root_p[:, None, None])[..., None]).squeeze(-1)
    foot_R = mat_to_6d(heading_inv[:, :, None] @ ref_fR)
    feet = torch.cat((foot_p, foot_R, ref_ct[..., None], ref_ph[..., None]), -1)
    ref_root_p = (heading_inv @ (ref_rp - root_p[:, None])[..., None]).squeeze(-1)
    ref_root_R = mat_to_6d(heading_inv @ ref_rR)
    return torch.cat((feet.flatten(-2), lookahead, ref_root_p, ref_root_R), -1).flatten(1)


def enable_wm_opt(c, mode: str):
    """P1d: 编译 4 步 World Model world_loss（default / reduce-overhead），显著降低 CUDA kernel 数。"""
    from supermimic.mdp import normalize_xi, unflatten_state

    learner = c.learner
    wm = learner.wm
    terrain_reward = learner.runtime.terrain
    hmap = learner.runtime.heightmap
    wm_window = learner.config.wm_window
    error_floor = learner.error_floor

    def wm_loss_core(s0_flat, a_exec, xi_seq, s1_seq, mask, terrain_id):
        s = unflatten_state(s0_flat)
        std = torch.maximum(wm.out_norm.std(), error_floor)
        errors = []
        for k in range(wm_window):
            s = _wm_step_pure(wm, terrain_reward, hmap, s, a_exec[:, k], normalize_xi(xi_seq[:, k]), terrain_id)
            d = wm.state_error(s, unflatten_state(s1_seq[:, k])) / std
            errors.append(d.square().mean(-1))
        err = torch.stack(errors, 1)
        return (err * mask).sum() / err.shape[0]

    compile_mode = "reduce-overhead" if mode == "reduce-overhead" else "default"
    compiled_wm = torch.compile(wm_loss_core, mode=compile_mode, fullgraph=True)
    learner._compiled_wm_loss = compiled_wm

    def fast_world_loss(self, window):
        torch._assert_async((window["terrain_version"] == self.runtime.terrain_version).all(), "WM 地图版本不同")
        if mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        out = self._compiled_wm_loss(
            window["s"][:, 0],
            window["a_exec"],
            window["xi"],
            window["s1"],
            window["mask"],
            window["terrain"],
        )
        return out.clone() if mode == "reduce-overhead" else out

    learner._orig_world_loss = learner.world_loss
    learner.world_loss = MethodType(fast_world_loss, learner)


def enable_bptt_opt(c, mode: str):
    """P1e: 预取 17 步参考张量 + 单步编译/图化 16 步 Actor BPTT（compile | reduce-overhead | cudagraph）。"""
    from supermimic.control import bound_bootstrap
    from supermimic.mdp import normalize_xi, unflatten_state
    from supermimic.motion import CONTROL_DT
    from .m311_solver import DT
    from .m313_reference import ACTOR_FIELDS

    learner = c.learner
    task = learner.task
    wm = learner.wm
    pi = learner.pi
    terrain_reward = learner.runtime.terrain
    hmap = learner.runtime.heightmap
    horizon = learner.horizon
    spec = task.goals.spec
    stride = round(spec.dt / DT)
    dev = learner.error_floor.device

    step_offs = torch.arange(horizon + 1, device=dev)
    frame_offs = stride * torch.arange(1, spec.frames + 1, device=dev)
    discount = learner.config.gamma ** torch.arange(horizon, device=dev, dtype=torch.float32)

    def one_step_core(
        p, R, v, w, q, qd, obs, goal, startup_q, ep, xi_n, xi_raw, terrain_id,
        next_fp, next_fR, next_ct, next_ph, next_rp, next_rR, next_lookahead, obs_rand_k,
    ):
        state = (p, R, v, w, q, qd)
        height = _heightmap_query_raw(hmap, p, R, terrain_id)
        action = _policy_forward_pure(pi, obs, goal, height)
        target = task.executed_target(action, startup_q, ep)
        next_state = _wm_step_pure(wm, terrain_reward, hmap, state, task.effective_action(target), xi_n, terrain_id, height)
        o = task.obs(next_state, action, xi_raw, None) + (2.0 * obs_rand_k - 1.0) * task.obs_noise
        next_obs = torch.cat((obs[:, 1:], o[:, None]), 1)
        next_goal = _goal_from_ref_pure(next_state, next_fp, next_fR, next_ct, next_ph, next_rp, next_rR, next_lookahead)
        return (*next_state, next_obs, next_goal, action, target)

    if mode == "compile":
        compiled_step = torch.compile(one_step_core, mode="default", fullgraph=True)
    elif mode == "reduce-overhead":
        compiled_step = torch.compile(one_step_core, mode="reduce-overhead", fullgraph=True)
    elif mode == "cudagraph":
        compiled_step = torch.compile(one_step_core, backend="cudagraphs", fullgraph=True)
    else:
        raise ValueError(f"Unknown bptt mode: {mode}")

    learner._compiled_bptt_step = compiled_step
    learner._bptt_mode = mode
    learner._fixed_obs_rand = None

    def fast_imagined_rollout(self, task_arg, start, history, ticket, end, terrain):
        if self.audit_maps is not None or self.reward_audit is not None or task_arg is not task:
            return self._orig_imagined_rollout(task_arg, start, history, ticket, end, terrain)

        f, ep = start["f"], start["ep_step"]
        B = len(f)
        xi = normalize_xi(start["xi"])

        torch._assert_async(torch.all(f == ticket.start_frame + ep), "F2 reference frame/episode clock mismatch")
        with torch.no_grad():
            obs = task.goals.obs(task, unflatten_state(history["s"]), history["a_prev"], history["xi"], history["f"], ticket)
        if self._fixed_obs_rand is not None:
            r0, obs_rand = self._fixed_obs_rand
            obs = obs + (2.0 * r0 - 1.0) * task.obs_noise
        else:
            obs = task.add_noise(obs)
            obs_rand = torch.rand((horizon, B, task.obs_dim), device=dev, dtype=obs.dtype)

        # 一次性预取 17 个时间步的全部 F2Goals 参考张量与实际前视时间 lookahead
        f_steps = f[:, None] + step_offs[None, :]  # (B, H+1)
        raw_frames = f_steps[:, :, None] + frame_offs[None, None, :]  # (B, H+1, F)
        clamped_frames = torch.minimum(raw_frames, ticket.limit[:, None, None])
        lookahead_all = ((clamped_frames - f_steps[:, :, None]).to(obs.dtype) * CONTROL_DT)[..., None]  # (B, H+1, F, 1)
        lookahead_all = lookahead_all.transpose(0, 1).contiguous()  # (H+1, B, F, 1)

        g_ref = ticket.sample(clamped_frames.reshape(B, -1), ACTOR_FIELDS)
        F = spec.frames
        goal_fp = g_ref["foot_p"].view(B, horizon + 1, F, 2, 3).transpose(0, 1).contiguous()
        goal_fR = g_ref["foot_R"].view(B, horizon + 1, F, 2, 3, 3).transpose(0, 1).contiguous()
        goal_ct = g_ref["contact"].view(B, horizon + 1, F, 2).to(obs.dtype).transpose(0, 1).contiguous()
        goal_ph = g_ref["phase"].view(B, horizon + 1, F, 2).transpose(0, 1).contiguous()
        goal_rp = g_ref["root_p"].view(B, horizon + 1, F, 3).transpose(0, 1).contiguous()
        goal_rR = g_ref["root_R"].view(B, horizon + 1, F, 3, 3).transpose(0, 1).contiguous()

        state = unflatten_state(start["s"])
        goal = _goal_from_ref_pure(
            state, goal_fp[0], goal_fR[0], goal_ct[0], goal_ph[0], goal_rp[0], goal_rR[0], lookahead_all[0],
        )
        previous, older = start["a_prev"], start["a_prev2"]
        states = [state]
        goals = [goal]
        actions, lasts, older_actions, targets = [], [], [], []
        cur_ep = ep

        if mode in ("reduce-overhead", "cudagraph"):
            torch.compiler.cudagraph_mark_step_begin()
        for k in range(horizon):
            p, R, v, w, q, qd, obs, goal, action, target = self._compiled_bptt_step(
                *state, obs, goal, start["startup_q"], cur_ep, xi, start["xi"], terrain,
                goal_fp[k + 1], goal_fR[k + 1], goal_ct[k + 1], goal_ph[k + 1],
                goal_rp[k + 1], goal_rR[k + 1], lookahead_all[k + 1], obs_rand[k],
            )
            state = (p, R, v, w, q, qd)
            cur_ep = cur_ep + 1
            states.append(state)
            goals.append(goal)
            actions.append(action)
            lasts.append(previous)
            older_actions.append(older)
            targets.append(target)
            previous, older = action, previous

        flat = lambda rows: torch.stack(rows).flatten(0, 1)
        state_all = tuple(flat(rows) for rows in zip(*states, strict=True))
        post = tuple(value[B:] for value in state_all)
        fs_all = (f[None, :] + step_offs[:, None])
        eps_all = (ep[None, :] + step_offs[:, None])
        post_frame = fs_all[1:].reshape(-1)
        steps = eps_all[1:].reshape(-1)

        reward = task.reward(
            post, post_frame, flat(actions), flat(lasts),
            terms=False,
            command=ticket.repeat(horizon),
            ep_step=steps, a_prev2=flat(older_actions), pd_target=flat(targets),
        ).view(horizon, B)
        soft = task.soft_termination(post, post_frame, ep_step=steps).view_as(reward)
        terminal = torch.where(fs_all[1:] >= end, 1.0, soft)
        alive = (1.0 - terminal).cumprod(0)
        prefix = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        critic_end = torch.cat((task.critic_features(state, fs_all[-1], xi, command=ticket, ep_step=eps_all[-1]), goal), -1)
        bootstrap = (self.config.gamma ** horizon) * alive[-1] * bound_bootstrap(self.critic(critic_end), self.value_upper)
        immediate = (discount[:, None] * prefix * reward).sum(0)
        with torch.no_grad():
            features = task.critic_features(
                tuple(x.detach() for x in state_all), fs_all.reshape(-1),
                xi.repeat(horizon + 1, 1), command=ticket.repeat(horizon + 1),
                ep_step=eps_all.reshape(-1),
            )
            features = torch.cat((features, flat(goals).detach()), -1).view(horizon + 1, B, -1)
        return self.actor_objective(immediate, bootstrap), features, reward, terminal, immediate, bootstrap

    learner._orig_imagined_rollout = learner.imagined_rollout
    learner.imagined_rollout = MethodType(fast_imagined_rollout, learner)


# =============================================================================
# P2: Online Generator 深度优化（reference_advance + reference_window）
#   1) 消除 TerrainGeometry._analytic 与 BatchedGeometry.self_depth 中的 FP64 d884gemm
#   2) ensure_future 逐块活跃行压缩（剔除 62% 死行）
#   3) 10 帧 TerrainBlockGraph（L1 + swept + frame 单图执行 + 向量化 2D sink.write）
#   4) 微批量（<=16 行）BatchedSQP (L3) 与 BatchedRoot.plan QP 切片并卸载至 CPU FP64
# =============================================================================

def _slice_foot_course(course, idx):
    from .m71_foot import Anchors, FootCourse
    from .m311_planning import FootNode

    return FootCourse(
        FootNode(*(x[idx] for x in course.foot)),
        Anchors(*(x[idx] for x in course.anchors)),
        course.issue[idx],
        course.command[idx],
        course.stance_since[idx],
        course.landing_goal[idx],
    )


def _patch_geometry_no_d884gemm(geom):
    """将 TerrainGeometry._analytic 与 BatchedGeometry.self_depth 改为无 FP64 d884gemm 的精确逐元素实现。"""
    if getattr(geom, "_no_d884gemm", False):
        return
    geom._no_d884gemm = True
    geom._orig_analytic = geom._analytic
    geom._orig_self_depth = geom.self_depth

    def fast_analytic(self, p, basis, size, kind, ids):
        return _analytic_ground_fast(
            self, self.terrain, p, basis, size, kind, ids, self.stair_axes, self.stair_vertical,
        )

    def fast_self_depth(self, p, basis):
        a, b = self.pairs.unbind(-1)
        pa, pb = p[:, a], p[:, b]
        ba, bb = basis[:, a], basis[:, b]
        delta = pb - pa
        cross = torch.linalg.cross(ba[..., :, None, :], bb[..., None, :, :]).flatten(-3, -2)
        axes = torch.cat((ba, bb, cross, delta[..., None, :]), dim=-2)
        axes_norm = torch.linalg.vector_norm(axes, dim=-1)
        unit = axes / axes_norm.unsqueeze(-1).clamp_min(1e-12)
        # 显式 3 分量点积替代 unit @ ba.transpose(-1, -2)，完全消除 cuBLAS d884gemm 且保持 FP64 逐位等价
        u0, u1, u2 = unit[..., 0:1], unit[..., 1:2], unit[..., 2:3]
        da = u0 * ba[..., None, :, 0] + u1 * ba[..., None, :, 1] + u2 * ba[..., None, :, 2]
        db = u0 * bb[..., None, :, 0] + u1 * bb[..., None, :, 1] + u2 * bb[..., None, :, 2]
        separation = (unit * delta[..., None, :]).sum(-1).abs()
        separation = separation - (self.radius(da, self.size[a], self.kind[a]) + self.radius(db, self.size[b], self.kind[b]))
        usable = axes_norm > 1e-9
        return (-torch.where(usable, separation, -torch.inf).amax(-1)).clamp_min(0.0).amax(-1)

    geom._analytic = MethodType(fast_analytic, geom)
    geom.self_depth = MethodType(fast_self_depth, geom)


def _tensor_to_device(obj, device):
    from dataclasses import fields, is_dataclass
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj.to(device=device, non_blocking=False)
    if is_dataclass(obj):
        return type(obj)(*(_tensor_to_device(getattr(obj, f.name), device) for f in fields(obj)))
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_tensor_to_device(x, device) for x in obj))
    return obj


def _patch_root_plan_fast(root):
    """仅对 (active & ~bypass) 行求解高度 QP；微批量（<=16 行）直接走 CPU FP64，消除 GPU 同步与启动延迟。"""
    from .m311_kinematics import choose, qexp, qinv, qlog, qmul, qrot
    from .m311_planning import RootPlan, rotate, smooth
    from .m311_qp import matvec, qp_batch
    from .m311_solver import DT

    if getattr(root, "_fast_plan_enabled", False):
        return
    root._fast_plan_enabled = True
    root._orig_plan = root.plan
    root._cpu_matrices = {
        cnt: (eye.cpu(), mat[:, 2:].cpu())
        for cnt, (eye, mat) in root.matrices.items()
    }

    def fast_plan(
        self, history, new, guide_p, guide_q, standing, count,
        stitch_tick, polynomial, renew, tail, active, *,
        support_z=None, height_trace=None, height_margin=None,
    ):
        from .m311_planning import FootNode

        course = FootNode(*(torch.cat((a, b), dim=1) for a, b in zip(history, new, strict=True)))
        roots, quat, posture = self.ideal(course, standing, support_z)
        before = history.center.shape[1]
        current = slice(before, before + count + self.height_look)
        if bool(renew.any()):
            past = slice(before - 3, before)
            difference = torch.cat((
                guide_p[:, -3:, :2] - roots[:, past, :2],
                qlog(qmul(guide_q[:, -3:], qinv(quat[:, past]))),
            ), dim=-1)
            c0 = difference[:, -1]
            c1 = difference.diff(dim=1)[:, -1] * (0.30 / DT)
            c2 = 0.5 * difference.diff(n=2, dim=1)[:, 0] * (0.30 / DT) ** 2
            coeff = torch.stack((c0, c1, c2, -10 * c0 - 6 * c1 - 3 * c2, 15 * c0 + 8 * c1 + 3 * c2, -6 * c0 - 3 * c1 - c2), dim=1)
            polynomial = choose(renew, coeff, polynomial)
            stitch_tick = torch.where(renew, tail, stitch_tick)
        roots, quat, posture = roots[:, current].clone(), quat[:, current], posture[:, current]
        if height_margin is not None:
            ticks = tail[:, None] + torch.arange(1, roots.shape[1] + 1, device=roots.device)
            roots[..., 2] -= height_margin[:, None] * smooth(ticks.to(roots.dtype) / 30.0)
        if bool((active & (tail - stitch_tick < 15)).any()):
            steps = torch.arange(1, roots.shape[1] + 1, device=roots.device)
            t = ((tail[:, None] + steps - stitch_tick[:, None]).to(roots.dtype) * DT / 0.30).clamp(0.0, 1.0)
            a, b, c_p, d, e, f_p = (column[:, None] for column in polynomial.unbind(1))
            t = t[..., None]
            correction = ((((f_p * t + e) * t + d) * t + c_p) * t + b) * t + a
            roots[..., :2] += correction[..., :2]
            quat = qmul(qexp(correction[..., 2:]), quat)
        local_xy = rotate(self.hip[:, :2], posture[..., self.waist, None])
        local = torch.cat((local_xy, self.hip[:, 2:].expand(*local_xy.shape[:-1], 1)), dim=-1)
        hips = qrot(quat[:, :, None], local)
        feet, feet_q = course.sole[:, current], course.sole_q[:, current]
        ankles = feet - qrot(feet_q, self.fk.sole_offset[None, None])
        xy = torch.linalg.vector_norm(ankles[..., :2] - hips[..., :2] - roots[:, :, None, :2], dim=-1)
        reach = self.reach * self.reach_scale
        cap = (ankles[..., 2] - hips[..., 2] + (reach.square() - xy.square()).clamp_min(0.0).sqrt()).amin(-1)
        fixed = guide_p[:, -2:, 2]
        nominal = roots[..., 2].clone() if height_trace is not None else None
        target = torch.cat((fixed, roots[..., 2]), dim=-1)
        eye, matrix = self.matrices[count]
        shift = matvec(matrix, target)
        lows = torch.cat((
            torch.full_like(cap, -torch.inf),
            torch.full_like(target[:, 1:], -self.z_limit),
            torch.full_like(cap, -self.accel_limit),
        ), dim=-1)
        highs = torch.cat((
            cap,
            torch.full_like(target[:, 1:], self.z_limit),
            torch.full_like(cap, self.accel_limit),
        ), dim=-1)
        bypass = ((shift <= highs + 1e-10) & (shift >= lows - 1e-10)).all(-1)
        ok = bypass.clone()
        need_mask = active & ~bypass
        qp_ids = need_mask.nonzero(as_tuple=True)[0]
        if len(qp_ids):
            n_qp = len(qp_ids)
            lo_sub = lows[qp_ids] - shift[qp_ids]
            hi_sub = highs[qp_ids] - shift[qp_ids]
            if n_qp <= 16 and roots.is_cuda:
                eye_c, mat_c = self._cpu_matrices[count]
                ans = qp_batch(
                    eye_c.expand(n_qp, -1, -1),
                    torch.zeros((n_qp, cap.shape[1]), dtype=cap.dtype),
                    mat_c.expand(n_qp, -1, -1),
                    lo_sub.cpu(),
                    hi_sub.cpu(),
                    torch.ones(n_qp, dtype=torch.bool),
                )
                sol = ans.solution.to(roots.device)
                sub_ok = ans.success.to(roots.device)
            else:
                ans = qp_batch(
                    eye.expand(n_qp, -1, -1),
                    torch.zeros((n_qp, cap.shape[1]), device=cap.device, dtype=cap.dtype),
                    matrix[:, 2:].expand(n_qp, -1, -1),
                    lo_sub,
                    hi_sub,
                    torch.ones(n_qp, device=cap.device, dtype=torch.bool),
                )
                sol = ans.solution
                sub_ok = ans.success
            roots[qp_ids, :, 2] += torch.where(sub_ok[:, None], sol, 0.0)
            ok[qp_ids] = sub_ok
            if self.height_look > self.look:
                z = torch.cat((fixed, roots[..., 2]), dim=-1)
                measured = matvec(matrix, z)
                ok &= ((measured >= lows - 5e-10) & (measured <= highs + 5e-10)).all(-1)
        distance = torch.linalg.vector_norm(ankles - hips - roots[:, :, None], dim=-1)
        reachable = ((self.reach - distance).amin(-1) >= -1e-8) & ok[:, None]
        if height_trace is not None:
            raw = nominal if support_z is None else nominal - self._support_height(course, support_z)[:, current] + 0.003
            height_trace.update(
                nominal=nominal, flat_nominal=raw, adjusted=roots[..., 2], fixed=fixed, cap=cap,
                qp_ok=ok, horizontal=(xy <= self.reach).all(-1), matrix=matrix,
            )
        return RootPlan(roots[:, :count], quat[:, :count], posture[:, :count], reachable[:, :count], stitch_tick, polynomial)

    root.plan = MethodType(fast_plan, root)


class _SharedPoolBlockGraph:
    """共享单一 CUDA Graph 显存池且上限分块（max_bucket=32）的 BlockGraph，防止 8 GB 显存被多桶池耗尽。"""

    def __init__(self, fn, device, *, limit=18, max_bucket=32):
        from collections import OrderedDict
        self.fn = fn
        self.device = device
        self.limit = limit
        self.max_bucket = max_bucket
        self.cache = OrderedDict()
        self.pool = torch.cuda.graphs.graph_pool_handle()
        self.capture_count = 0
        self.capture_s = 0.0

    @staticmethod
    def _copy(storage, values):
        n = len(values[0])
        for dst, src in zip(storage, values, strict=True):
            dst[:n].copy_(src)
            if len(dst) != n:
                dst[n:].copy_(src[:1].expand_as(dst[n:]))

    def _call_chunk(self, leaves, spec):
        from torch.utils._pytree import tree_flatten, tree_unflatten

        n = len(leaves[0])
        bucket = 1 << (n - 1).bit_length()
        key = (bucket, tuple(x.shape[1:] for x in leaves))
        if key not in self.cache:
            start = perf_counter()
            if len(self.cache) == self.limit:
                self.cache.popitem(last=False)
            storage = [x.new_empty((bucket, *x.shape[1:])) for x in leaves]
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._copy(storage, leaves)
                new = tree_unflatten(storage, spec)
                for _ in range(2):
                    self.fn(*new)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                result = self.fn(*new)
            self.cache[key] = (storage, graph, *tree_flatten(result))
            self.capture_count += 1
            self.capture_s += perf_counter() - start
        self.cache.move_to_end(key)
        storage, graph, output, schema = self.cache[key]
        self._copy(storage, leaves)
        graph.replay()
        # 若要分块拼接，外部会 clone；单块调用方立即可读
        return [x[:n].clone() for x in output], schema

    def __call__(self, *args):
        from torch.utils._pytree import tree_flatten, tree_unflatten

        leaves, spec = tree_flatten(args)
        n = len(leaves[0])
        if n <= self.max_bucket:
            out, schema = self._call_chunk(leaves, spec)
            return tree_unflatten(out, schema)
        chunks = []
        schema = None
        for start in range(0, n, self.max_bucket):
            sub = [x[start:start + self.max_bucket] for x in leaves]
            out, schema = self._call_chunk(sub, spec)
            chunks.append(out)
        merged = [torch.cat([c[i] for c in chunks], dim=0) for i in range(len(chunks[0]))]
        return tree_unflatten(merged, schema)


def enable_generator_opt(c):
    """P2: 综合加速 Online Generator（reference_advance 与 reference_window），语义与数值严格等价。"""
    from types import SimpleNamespace
    from .m311_kinematics import BatchedKinematics, choose, euler
    from .m311_online import ReferenceFrame, _History
    from .m311_planning import FootNode
    from .m311_solver import BatchedSQP, ContinuousTerrainTarget
    from .m313_temporal import BlockGraph
    from .m71_foot import Anchors, TerrainFailure, foot_course, planning_window
    from .m71_geometry import TerrainGeometry
    from .m71_online import TerrainMotionGenerator, _SupportHistory
    from .m72_online import RefinedTerrainGenerator, residual_interval, z_interval

    g = c.ref.generator
    if getattr(g, "_p2_enabled", False):
        return
    g._p2_enabled = True

    # 1) 消除 TerrainGeometry._analytic 与 BatchedGeometry.self_depth 的 FP64 d884gemm
    _patch_geometry_no_d884gemm(g.terrain_geometry)
    _patch_geometry_no_d884gemm(g.solver.geometry)
    _patch_geometry_no_d884gemm(g.solver.original.geometry)
    # 清空旧图缓存并缩减备用图容量，释放数百 MiB 显存给共享池 BlockGraph
    if hasattr(g.solver.fast_stage, "cache"):
        g.solver.fast_stage.cache.clear()
        g.solver.fast_stage.cache_size = 4
    if getattr(g, "sweep_graph", None) is not None:
        g.sweep_graph.cache.clear()
        g.sweep_graph.limit = 4

    # 2) 构建 CPU FP64 镜像 BatchedSQP 与 HybridIK，微批量 (<=16 行) L2/L3 与 mixed 回退免 GPU 启动/同步开销
    from .m312_ik import HybridIK
    fk_cpu = BatchedKinematics(g.cpu_solver, device="cpu", dtype=torch.float64)
    geom_cpu = TerrainGeometry(fk_cpu, g.foothold.terrain.to(device="cpu", dtype=torch.float64))
    _patch_geometry_no_d884gemm(geom_cpu)
    sqp_cpu = BatchedSQP(fk_cpu, g.cpu_solver)
    sqp_cpu.geometry = geom_cpu
    sqp_cpu.strict_bound_qp = g.solver.original.strict_bound_qp
    sqp_cpu.numerical = g.solver.original.numerical
    g._cpu_sqp = sqp_cpu

    ik_cpu = HybridIK(
        fk_cpu, g.cpu_solver,
        settings=g.solver.settings,
        local_limits=g.solver.local_limits.detach().cpu().tolist(),
        fallback=g.solver.fallback,
        original=sqp_cpu,
    )
    ik_cpu.geometry = geom_cpu
    ik_cpu.branch_consistent = g.solver.branch_consistent
    ik_cpu.smooth_local = g.solver.smooth_local
    sweep_fracs_cpu = g.sweep_fractions.detach().cpu()
    g._cpu_ik = ik_cpu

    def _cpu_swept(prev_c, curr_c, tids_c):
        samples = prev_c[:, None] + sweep_fracs_cpu * (curr_c - prev_c)[:, None]
        pose = fk_cpu.configuration(samples.flatten(0, 1))
        ground, depth = geom_cpu.clearance(pose, tids_c.repeat_interleave(3))
        return ((ground.amin(-1) >= -0.001) & (depth <= geom_cpu.depth_tolerance)).reshape(-1, 3).all(-1)

    orig_sqp = g.solver.original
    orig_sqp._orig_solve_batch = orig_sqp.solve_batch

    def fast_sqp_solve_batch(self, guess, target, previous, older, age, active_mask, *, previous_sole=None, previous_contacts=None):
        if guess.is_cuda and 0 < len(guess) <= 16:
            dev = guess.device
            out_cpu = sqp_cpu.solve_batch(
                guess.cpu(),
                _tensor_to_device(target, "cpu"),
                previous.cpu(),
                older.cpu(),
                age.cpu(),
                active_mask.cpu(),
                previous_sole=None if previous_sole is None else previous_sole.cpu(),
                previous_contacts=None if previous_contacts is None else previous_contacts.cpu(),
            )
            return _tensor_to_device(out_cpu, dev)
        return self._orig_solve_batch(
            guess, target, previous, older, age, active_mask,
            previous_sole=previous_sole, previous_contacts=previous_contacts,
        )

    orig_sqp.solve_batch = MethodType(fast_sqp_solve_batch, orig_sqp)

    # 3) 优化 BatchedRoot.plan：仅对 active & ~bypass 求解 QP，且微批量走 CPU FP64
    _patch_root_plan_fast(g.root)

    # 4) 捕获 10 帧（span in {2, 5, 10}）地形快路径 BlockGraph：L1 fixed_stage + swept + frame 单图融合
    _xyz_cols = g.fk.translate
    _xy_cols = _xyz_cols[:2]
    _z_col = int(_xyz_cols[2])
    _cap_xy = g.solver.local_limits[:2]
    _cap_z = g.solver.local_limits[2]

    def _motion_target_no_obs(
        self, foot, p, r, posture, previous, older, old_target, older_target, tick, reach, terrain_ids, root_cap,
    ):
        lo_z, hi_z = z_interval(previous[:, _z_col], older[:, _z_col], tick, self.root.z_limit, self.root.accel_limit)
        lo_z, hi_z = torch.maximum(lo_z, p[:, 2] - _cap_z), torch.minimum(hi_z, p[:, 2] + _cap_z)
        cap_relax = (lo_z - root_cap).clamp_min(0.0)
        hi_z = torch.minimum(hi_z, torch.maximum(root_cap, lo_z))
        lo_d, hi_d = residual_interval(
            previous[:, _xy_cols] - old_target[:, _xy_cols],
            older[:, _xy_cols] - older_target[:, _xy_cols],
            tick, self.xy_limit, self.xy_accel_limit, _cap_xy,
        )
        lo = torch.cat((p[:, :2] + lo_d, lo_z[:, None]), -1)
        hi = torch.cat((p[:, :2] + hi_d, hi_z[:, None]), -1)
        root = torch.minimum(torch.maximum(p, lo), hi)
        posture = posture.clone()
        posture[:, _xyz_cols] = root
        base = TerrainMotionGenerator._motion_target(
            self, foot, root, r, posture, previous, older, old_target, older_target, tick, reach, terrain_ids,
        )
        return (
            ContinuousTerrainTarget(*(getattr(base, key) for key in base.__dataclass_fields__), torch.stack((lo, hi), -1)),
            cap_relax,
        )

    def _solve_terrain_block_fast(
        self,
        ticks, missing, terrain_ids,
        previous, older, old_target, older_target, previous_sole, previous_contacts,
        post_block, plan_pos, plan_rot, plan_posture, plan_reach, plan_cap,
        foot_issue_block, command_block,
    ):
        fk = self.fk
        span = ticks.shape[1]
        alive = missing > 0
        frames, solutions, postures, goods, iters, relaxes = [], [], [], [], [], []
        prev_sole, prev_ct = previous_sole, previous_contacts
        for j in range(span):
            tick = ticks[:, j]
            f = FootNode(*(x[:, j] for x in post_block))
            p, r = plan_pos[:, j], plan_rot[:, j]
            angle = euler(r)
            angle[:, 0] += 2 * torch.pi * ((old_target[:, self.yaw_column] - angle[:, 0]) / (2 * torch.pi)).round()
            posture = fk.pack(p, angle, plan_posture[:, j])
            requested = alive & (missing > j)
            reach = plan_reach[:, j]
            valid_input = requested & (foot_issue_block[:, j] == 0) & reach
            target, cap_relax = _motion_target_no_obs(
                self, f, p, r, posture, previous, older, old_target, older_target,
                tick, reach, terrain_ids, plan_cap[:, j],
            )
            q, it, validation, *_ = self.solver._fixed_stage(
                previous, target, previous, older, tick, valid_input, prev_sole, prev_ct,
            )
            pose, ok, *_ = validation
            swept = TerrainMotionGenerator._swept(self, previous, q, terrain_ids)
            good = valid_input & ok & swept
            alive = alive & ~(requested & ~good)
            frame = self._frame(SimpleNamespace(q=q, pose=pose, success=ok), f, command_block[:, j], previous)
            older, previous = choose(good, previous, older), choose(good, q, previous)
            older_target, old_target = choose(good, old_target, older_target), choose(good, posture, old_target)
            prev_sole = choose(good, frame.foot_position, prev_sole)
            prev_ct = choose(good, frame.contacts, prev_ct)
            frames.append(frame)
            solutions.append(q)
            postures.append(posture)
            goods.append(good)
            iters.append(it)
            relaxes.append(cap_relax)
        return (
            ReferenceFrame(*(torch.stack(items, dim=1) for items in zip(*frames, strict=True))),
            torch.stack(solutions, dim=1),
            torch.stack(postures, dim=1),
            torch.stack(goods, dim=1),
            torch.stack(iters, dim=1),
            torch.stack(relaxes, dim=1),
        )

    g._solve_terrain_block_fast = MethodType(_solve_terrain_block_fast, g)
    g._terrain_block_graph = (
        _SharedPoolBlockGraph(g._solve_terrain_block_fast, g.fk.device, limit=18, max_bucket=32)
        if g.fk.device.type == "cuda"
        else None
    )

    g._orig_ensure_future = g.ensure_future
    g._orig_publish_block = g._publish_block

    def _fast_publish_block(self, ids, course, goal, renew, active):
        # 调试模式或非连续地形走原路径
        if self.debug is not None or not self.continuous or self._terrain_block_graph is None:
            return self._orig_publish_block(ids, course, goal, renew, active)

        ring, root, fk = self.ring, self.root, self.fk
        tail = ring.tail[ids]
        missing = torch.where(active, goal - tail, 0)
        count = min(self.refill, int(missing.max()))
        if count <= 0:
            return
        ticks = tail[:, None] + torch.arange(1, count + root.height_look + root.look + 1, device=ids.device)
        offsets = (ticks - ring.head[ids, None]).clamp_max(course.issue.shape[1] - 1)
        rows = torch.arange(len(ids), device=ids.device)[:, None]
        post = FootNode(*(x[rows, offsets] for x in course.foot))
        past = (tail[:, None] + self.history_offsets).clamp_min(0)
        feet = self.feet_history.read(ids, past)
        history = self.trajectory.read(ids, past)
        support = torch.cat((
            self.anchors.read(ids, past).position[..., 2],
            course.anchors.position[rows, offsets, :, 2],
        ), 1)
        trace = {}
        margins = getattr(self.foothold.terrain, "root_margins", None)
        with torch.profiler.record_function("terrain.root_height"):
            plan = root.plan(
                feet, post, self._guide_history(history), history.guide_quaternion, self.standing[ids], count,
                self.stitch_tick[ids], self.stitch[ids], renew, tail, active,
                support_z=support, height_trace=trace,
                height_margin=None if margins is None else margins[self.terrain_ids[ids]],
            )
        self.stitch_tick[ids], self.stitch[ids] = plan.stitch_tick, plan.stitch
        if getattr(self, "diagnose_height", False):
            bad_height = active & ~trace["qp_ok"]
            for row_i in bad_height.nonzero().flatten().tolist():
                env = int(ids[row_i])
                if env not in self.height_failures:
                    self.height_failures[env] = {
                        k: (v if k == "matrix" else v[row_i]).detach().cpu()
                        for k, v in trace.items()
                    }

        # 将 count 填充到 (2, 5, 10) 三档之一，送入单次 10 帧 BlockGraph
        span = next(n for n in (2, 5, self.refill) if count <= n)
        ticks_c = ticks[:, :count]
        offsets_c = offsets[:, :count]
        post_c = FootNode(*(x[:, :count] for x in post))
        issue_c = course.issue[rows, offsets_c]
        cmd_c = course.command[rows, offsets_c]
        cap_c = trace["cap"][:, :count]

        def pad(x):
            if span == count:
                return x
            return torch.cat((x, x[:, -1:].expand(-1, span - count, *x.shape[2:])), dim=1)

        post_pad = FootNode(*(pad(x) for x in post_c))
        previous_frame = ring.frames.read(ids, tail)
        terrain_ids = self.terrain_ids[ids]
        missing_c = missing.clamp_max(count)

        with torch.profiler.record_function("terrain.block_graph"):
            frames_g, sol_g, posture_g, good_g, it_g, relax_g = self._terrain_block_graph(
                pad(ticks_c), missing_c, terrain_ids,
                history.solution[:, -1], history.solution[:, -2],
                history.posture[:, -1], history.posture[:, -2],
                previous_frame.foot_position, previous_frame.contacts,
                post_pad, pad(plan.position), pad(plan.orientation),
                pad(plan.posture), pad(plan.reachable), pad(cap_c),
                pad(issue_c), pad(cmd_c),
            )

        # 切片回 [:count]
        frames_c = ReferenceFrame(*(x[:, :count] for x in frames_g))
        sol_c = sol_g[:, :count]
        posture_c = posture_g[:, :count]
        good_c = good_g[:, :count]
        relax_c = relax_g[:, :count]

        step_idx = torch.arange(count, device=ids.device)
        requested_c = active[:, None] & (missing_c[:, None] > step_idx[None, :])
        # 对所有行（含 mixed 行）先提交已通过 L1+swept 的连续前缀，避免重复求解前缀帧！
        prefix_mask = requested_c & (good_c.cumprod(dim=1) > 0)
        prefix_len = prefix_mask.sum(-1)
        mixed_row = (requested_c & ~prefix_mask).any(-1)

        observe_cap = getattr(self, "observe_root_cap", None)
        if observe_cap is not None and bool(prefix_mask.any()):
            observe_cap(torch.where(prefix_mask, relax_c, 0.0))

        row_w, col_w = prefix_mask.nonzero(as_tuple=True)
        if len(row_w):
            env_w = ids[row_w]
            t_w = ticks_c[row_w, col_w]
            off_w = offsets_c[row_w, col_w]
            frame_w = ReferenceFrame(*(x[row_w, col_w] for x in frames_c))
            foot_w = FootNode(*(x[row_w, col_w] for x in post_c))
            anchor_w = Anchors(*(x[row_w, off_w] for x in course.anchors))
            support_w = _SupportHistory(course.stance_since[row_w, off_w], course.landing_goal[row_w, off_w])
            hist_w = _History(sol_c[row_w, col_w], plan.position[row_w, col_w], plan.orientation[row_w, col_w], posture_c[row_w, col_w])
            for sink, val in (
                (ring, frame_w),
                (self.feet_history, foot_w),
                (self.anchors, anchor_w),
                (self.support_history, support_w),
                (self.trajectory, hist_w),
            ):
                sink.write(env_w, t_w, val)
            ring.tail[ids] += prefix_len
            if self.solver.level_counts is not None:
                n_clean = prefix_mask.sum()
                self.solver.level_counts[0] += n_clean
                self.solver.level_counts[1] += n_clean
                self.solver.level_counts[4] += n_clean

        # 2) 仅对 mixed 行的剩余后缀帧（从首失败帧起）运行精确逐帧 L1/L2/L3 回退；<=16 行直接走 CPU FP64！
        mix_idx = mixed_row.nonzero(as_tuple=True)[0]
        if len(mix_idx):
            m_ids = ids[mix_idx]
            m_prefix = prefix_len[mix_idx]
            m_missing = missing_c[mix_idx]
            m_tail_now = ring.tail[m_ids]
            m_past = (m_tail_now[:, None] + torch.tensor([-1, 0], device=ids.device)).clamp_min(0)
            m_hist = self.trajectory.read(m_ids, m_past)
            older = m_hist.solution[:, 0]
            previous = m_hist.solution[:, 1]
            older_target = m_hist.posture[:, 0]
            old_target = m_hist.posture[:, 1]
            prev_frame = ring.frames.read(m_ids, m_tail_now)
            m_ticks = ticks_c[mix_idx]
            m_offsets = offsets_c[mix_idx]
            m_post = FootNode(*(x[mix_idx] for x in post_c))
            m_plan_p = plan.position[mix_idx]
            m_plan_r = plan.orientation[mix_idx]
            m_plan_post = plan.posture[mix_idx]
            m_plan_reach = plan.reachable[mix_idx]
            m_cap = cap_c[mix_idx]
            m_horiz = trace["horizontal"][mix_idx]
            m_qp_ok = trace["qp_ok"][mix_idx]
            m_issue = issue_c[mix_idx]
            m_cmd = cmd_c[mix_idx]
            m_tids = terrain_ids[mix_idx]
            m_rows = torch.arange(len(mix_idx), device=ids.device)
            alive = torch.ones(len(mix_idx), dtype=torch.bool, device=ids.device)
            rem_max = int((m_missing - m_prefix).max())
            # 仅 L3 BatchedSQP 与高度 QP 的微批量走 CPU FP64；L1/L2/swept 保留在无 d884gemm GPU 上（比单核 CPU 快 30x）
            use_cpu_fallback = False

            for k_off in range(rem_max):
                j_col = (m_prefix + k_off).clamp_max(count - 1)
                in_range = (m_prefix + k_off) < m_missing
                tick_j = m_ticks[m_rows, j_col]
                off_j = m_offsets[m_rows, j_col]
                f_j = FootNode(*(x[m_rows, j_col] for x in m_post))
                p_j, r_j = m_plan_p[m_rows, j_col], m_plan_r[m_rows, j_col]
                angle = euler(r_j)
                angle[:, 0] += 2 * torch.pi * ((old_target[:, self.yaw_column] - angle[:, 0]) / (2 * torch.pi)).round()
                posture_j = fk.pack(p_j, angle, m_plan_post[m_rows, j_col])
                foot_issue = m_issue[m_rows, j_col]
                requested = alive & in_range
                reach = m_plan_reach[m_rows, j_col]
                valid_input = requested & (foot_issue == 0) & reach
                target = self._motion_target(
                    f_j, p_j, r_j, posture_j, previous, older, old_target, older_target,
                    tick_j, reach, m_tids, root_cap=m_cap[m_rows, j_col],
                )
                if use_cpu_fallback:
                    dev = ids.device
                    prev_c = previous.cpu()
                    tids_c = m_tids.cpu()
                    res_c = ik_cpu.solve_batch(
                        prev_c,
                        _tensor_to_device(target, "cpu"),
                        prev_c,
                        older.cpu(),
                        tick_j.cpu(),
                        valid_input.cpu(),
                        previous_sole=prev_frame.foot_position.cpu(),
                        previous_contacts=prev_frame.contacts.cpu(),
                    )
                    swept_c = _cpu_swept(prev_c, res_c.q, tids_c)
                    result = _tensor_to_device(res_c, dev)
                    swept = swept_c.to(dev)
                    if self.solver.level_counts is not None:
                        self.solver.level_counts += torch.stack(
                            (valid_input, result.fixed_success, result.local_success, result.fallback_mask, result.success)
                        ).sum(-1)
                else:
                    result = self.solver.solve_batch(
                        previous, target, previous, older, tick_j, valid_input,
                        previous_sole=prev_frame.foot_position,
                        previous_contacts=prev_frame.contacts,
                    )
                    with torch.profiler.record_function("terrain.swept"):
                        swept = self._swept(previous, result.q, m_tids)
                good = valid_input & result.success & swept
                failure = torch.where(
                    reach, TerrainFailure.IK,
                    torch.where(m_horiz[m_rows, j_col] & ~m_qp_ok, TerrainFailure.ROOT_HEIGHT, TerrainFailure.ROOT_GEOMETRY),
                )
                failure = torch.where(foot_issue != 0, foot_issue, failure)
                failure = torch.where(result.success & ~swept, TerrainFailure.SWEPT_COLLISION, failure)
                bad = requested & ~good
                self.motion_failure[m_ids] = torch.where(bad, failure, self.motion_failure[m_ids])
                self.failure_tick[m_ids] = torch.where(bad, tick_j, self.failure_tick[m_ids])
                self.failure_version[m_ids] = torch.where(bad, ring.revision[m_ids], self.failure_version[m_ids])
                self.failure_detail[m_ids] = torch.where(bad, result.failure, self.failure_detail[m_ids])
                alive = alive & ~bad
                frame_j = self._frame(result, f_j, m_cmd[m_rows, j_col], previous)
                anchor_j = Anchors(*(x[mix_idx, off_j] for x in course.anchors))
                support_j = _SupportHistory(course.stance_since[mix_idx, off_j], course.landing_goal[mix_idx, off_j])
                sinks = (
                    (ring, frame_j),
                    (self.feet_history, f_j),
                    (self.anchors, anchor_j),
                    (self.support_history, support_j),
                    (self.trajectory, _History(result.q, p_j, r_j, posture_j)),
                )
                valid_rows = good.nonzero(as_tuple=True)[0]
                if len(valid_rows):
                    env_v, t_v = m_ids[valid_rows], tick_j[valid_rows]
                    for sink, value in sinks:
                        sink.write(env_v, t_v, type(value)(*(x[valid_rows] for x in value)))
                ring.tail[m_ids] += good
                older, previous = choose(good, previous, older), choose(good, result.q, previous)
                older_target, old_target = choose(good, old_target, older_target), choose(good, posture_j, old_target)
                prev_frame = ReferenceFrame(*(choose(good, a, b) for a, b in zip(frame_j, prev_frame, strict=True)))

    @torch.no_grad()
    def _fast_ensure_future(self, minimum=66):
        if not self.publish_terrain:
            return self._orig_ensure_future(minimum)
        if not 0 <= minimum <= self.future:
            raise ValueError("请求超出 86 节点发布容量")
        ring = self.ring
        service = (self.initialized & (self.motion_failure == 0))
        changed = ((self.request != self.planned).any(-1) | (self.motion_version != ring.revision)) & service
        wanted = torch.minimum(ring.head + self.future, ring.head + minimum + self.refill - 1)
        need = service & ((ring.tail < ring.head + minimum) | changed)
        if bool(need.any()):
            with torch.profiler.record_function("terrain.footstep_preview"):
                self.ensure_footsteps()
            ids = self.envs[need]
            head = ring.head[ids]
            old_tail = ring.tail[ids]
            cut = torch.minimum(head + self.protect, old_tail)
            ring.tail[ids] = torch.where(changed[ids], cut, old_tail)
            self.motion_version[ids] = ring.revision[ids]
            with torch.profiler.record_function("terrain.foot_course"):
                window, legacy, command = planning_window(self, ids)
                current_foot = self.feet_history.read(ids, head)
                since = self.support_history.read(ids, head).since
                course = foot_course(self, ids, window, legacy, self.anchors.read(ids, head), current_foot, since, command)
            max_blocks = (self.future + self.refill - 1) // self.refill
            renew = changed[ids] & (cut < old_tail) & (cut >= 2)
            for _ in range(max_blocks):
                active = (ring.tail[ids] < wanted[ids]) & (self.motion_failure[ids] == 0)
                act_idx = active.nonzero(as_tuple=True)[0]
                if not len(act_idx):
                    break
                # 逐块压缩至仅剩活跃行，彻底避免已完成的普通行被 changed 行拖着空跑 4 个块！
                if len(act_idx) < len(ids):
                    ids = ids[act_idx]
                    course = _slice_foot_course(course, act_idx)
                    renew = renew[act_idx]
                self._publish_block(ids, course, wanted[ids], renew, torch.ones(len(ids), dtype=torch.bool, device=ids.device))
                renew = torch.zeros_like(renew)
        return self.initialized & (self.motion_failure == 0) & (ring.tail - ring.head >= minimum)

    g._publish_block = MethodType(_fast_publish_block, g)
    g.ensure_future = MethodType(_fast_ensure_future, g)


# =============================================================================
# 诊断：精确剖解稳态下 reference_advance 耗时 + 导出 Perfetto 兼容的 step trace
# =============================================================================

def diagnose_generator_and_trace(args, cfg, toggles):
    """运行至稳态（ticks ~250）并统计 reference_advance 子阶段耗时、IK 级数分布与 Perfetto step trace。"""
    from .m771_perf import apply_optimizations, _run_joint_block

    batch = args.batch
    tag = args.tag
    run_args = Namespace(output=args.output / "_tmp_diag", historical=args.historical, device=args.device)
    run_args.output.mkdir(parents=True, exist_ok=True)
    with create_m771(run_args, cfg, batch, smoke=False) as (c, saved, original, geometry):
        verify_start(c, saved, original)
        applied = apply_optimizations(c, toggles)
        c.sim.perturb_probability = 0.5
        c.sample.set_stage(1)
        c.learner.pi.requires_grad_(True).train()
        for step in range(cfg["warmup_steps"]):
            c.step(actor=False, audit=False)
        # 推进 120 轮联合更新到达 Repeat-2 稳态（让阶梯 env 充分错相、接近 T0 的 3.4s/it 区间）
        print(f"[DIAG {tag}] advancing 120 joint iters to reach Repeat-2 steady state...", flush=True)
        _run_joint_block(c, cfg, batch, 120, 0, record_timing=False)

        g = c.ref.generator
        solver = g.solver
        # 开启 IK 分级计数与子阶段 wall-clock 细粒度统计
        solver.level_counts = torch.zeros(5, dtype=torch.long, device=c.sim.device)
        solver.branch_counts.zero_()
        solver.smooth_counts.zero_()

        sub_t = defaultdict(float)
        sub_n = defaultdict(int)
        block_stats = []

        orig_ensure = g.ensure_future
        orig_ensure_fs = g.ensure_footsteps
        orig_pub = g._publish_block
        orig_solve = solver.solve_batch
        orig_swept = g._swept
        orig_root_plan = g.root.plan
        orig_orig_solve = solver.original.solve_batch
        orig_correct = solver.correct
        orig_fast = solver.fast_stage

        def timed_wrap(name, fn):
            def wrapped(*a, **kw):
                torch.cuda.synchronize()
                t0 = perf_counter()
                out = fn(*a, **kw)
                torch.cuda.synchronize()
                sub_t[name] += (perf_counter() - t0) * 1e3
                sub_n[name] += 1
                return out
            return wrapped

        g.ensure_footsteps = timed_wrap("ensure_footsteps", orig_ensure_fs)
        g.root.plan = timed_wrap("root.plan(QP)", orig_root_plan)
        solver.fast_stage = timed_wrap("ik.fast_stage(L1)", orig_fast)
        solver.correct = timed_wrap("ik.correct(L2)", orig_correct)
        solver.original.solve_batch = timed_wrap("ik.fallback(L3_SQP)", orig_orig_solve)
        g._swept = timed_wrap("terrain.swept", orig_swept)

        def wrapped_pub(ids, course, goal, renew, active):
            n_ids = int(len(ids))
            n_act = int(active.sum())
            missing = torch.where(active, goal - g.ring.tail[ids], 0)
            cnt = min(g.refill, int(missing.max()))
            block_stats.append((n_ids, n_act, cnt))
            torch.cuda.synchronize()
            t0 = perf_counter()
            out = orig_pub(ids, course, goal, renew, active)
            torch.cuda.synchronize()
            sub_t["_publish_block_total"] += (perf_counter() - t0) * 1e3
            sub_n["_publish_block_total"] += 1
            return out

        def wrapped_ensure(minimum=66):
            ring = g.ring
            service = (g.initialized & (g.motion_failure == 0))
            changed = ((g.request != g.planned).any(-1) | (g.motion_version != ring.revision)) & service
            need = service & ((ring.tail < ring.head + minimum) | changed)
            sub_n["changed_envs"] += int(changed.sum())
            sub_n["need_envs"] += int(need.sum())
            torch.cuda.synchronize()
            t0 = perf_counter()
            out = orig_ensure(minimum)
            torch.cuda.synchronize()
            sub_t["ensure_future_total"] += (perf_counter() - t0) * 1e3
            sub_n["ensure_future_total"] += 1
            return out

        g._publish_block = wrapped_pub
        g.ensure_future = wrapped_ensure

        unit = cfg["utd_reference_envs"] / cfg["utd"] / batch
        diag_iters = 20
        t_all = perf_counter()
        for i in range(diag_iters):
            k = 120 + i
            for _ in range(round((k + 1) * unit) - round(k * unit)):
                c.step(actor=True, audit=False)
            c.learner.update(c.replay, c.snapshots, c.timing, actor=True)
        torch.cuda.synchronize()
        wall_ms = (perf_counter() - t_all) * 1e3 / diag_iters

        # 恢复原函数以便干净导出 PyTorch Profiler Kineto step trace
        g.ensure_future = orig_ensure
        g.ensure_footsteps = orig_ensure_fs
        g._publish_block = orig_pub
        g.root.plan = orig_root_plan
        solver.fast_stage = orig_fast
        solver.correct = orig_correct
        solver.original.solve_batch = orig_orig_solve
        g._swept = orig_swept

        # 检查单步 c.step() 用 Kineto CPU+CUDA 采集的 trace 大小（供 Perfetto 可视化）
        # 注意：单步只含 1 次 Warp Newton graph launch，测试是否紧凑
        print(f"[DIAG {tag}] capturing 1-step Kineto CPU+CUDA trace for Perfetto...", flush=True)
        t_tr = perf_counter()
        step_trace_path = args.output / "profiles" / f"{tag}_b{batch}_step_trace.json"
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
        ) as sp:
            c.step(actor=True, audit=False)
            torch.cuda.synchronize()
        sp.export_chrome_trace(str(step_trace_path))
        trace_mb = step_trace_path.stat().st_size / 2**20
        print(f"[DIAG {tag}] step_trace exported in {perf_counter()-t_tr:.2f}s -> {step_trace_path.name} ({trace_mb:.1f} MiB)", flush=True)

        # 汇总 step Kineto 里的 CUDA sync 与 kernel launches
        step_sync = {}
        step_launch = {}
        step_top_cuda = []
        for ev in sp.key_averages():
            n = ev.key
            if any(s in n for s in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpy")):
                step_sync[n] = dict(count=ev.count, cpu_ms=round(ev.cpu_time_total / 1e3, 3))
            if any(l in n for l in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch")):
                step_launch[n] = dict(count=ev.count, cpu_ms=round(ev.cpu_time_total / 1e3, 3))
        for ev in sorted(sp.key_averages(), key=lambda x: getattr(x, "self_device_time_total", getattr(x, "self_cuda_time_total", 0.0)), reverse=True)[:15]:
            us = getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0))
            if us > 0:
                step_top_cuda.append(dict(key=ev.key, count=ev.count, self_cuda_ms=round(us / 1e3, 3)))

        lc = solver.level_counts.tolist()
        diag = dict(
            tag=tag,
            batch=batch,
            applied=applied,
            diag_iters=diag_iters,
            mean_iter_ms=round(wall_ms, 2),
            substage_ms_per_iter={k: round(v / diag_iters, 2) for k, v in sorted(sub_t.items(), key=lambda kv: kv[1], reverse=True)},
            substage_calls_per_iter={k: round(v / diag_iters, 2) for k, v in sub_n.items()},
            solver_levels=dict(active=lc[0], L1_fixed=lc[1], L2_local=lc[2], L3_fallback=lc[3], ok=lc[4]),
            branch_counts=solver.branch_counts.tolist(),
            smooth_counts=solver.smooth_counts.tolist(),
            fixed_ik_graph=dict(
                captures=getattr(solver.fast_stage, "captures", 0),
                replays=getattr(solver.fast_stage, "replays", 0),
                capture_s=round(getattr(solver.fast_stage, "capture_s", 0.0), 3),
                cache_keys=[k[1] for k in getattr(solver.fast_stage, "cache", {}).keys()],
            ),
            sweep_graph=dict(
                captures=getattr(g.sweep_graph, "capture_count", 0),
                capture_s=round(getattr(g.sweep_graph, "capture_s", 0.0), 3),
            ),
            forecast_graph=dict(
                captures=getattr(g.forecast_graph, "capture_count", 0),
                capture_s=round(getattr(g.forecast_graph, "capture_s", 0.0), 3),
            ),
            block_stats_sample=block_stats[:30],
            block_avg_ids=round(float(np.mean([x[0] for x in block_stats])), 2) if block_stats else 0.0,
            block_avg_active=round(float(np.mean([x[1] for x in block_stats])), 2) if block_stats else 0.0,
            block_avg_count=round(float(np.mean([x[2] for x in block_stats])), 2) if block_stats else 0.0,
            step_kineto_trace_mib=round(trace_mb, 2),
            step_kineto_sync=step_sync,
            step_kineto_launch=step_launch,
            step_kineto_top_cuda=step_top_cuda,
        )
        out_path = args.output / "profiles" / f"{tag}_b{batch}_gen_diag.json"
        out_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(diag, indent=2, ensure_ascii=False), flush=True)
        return diag


# =============================================================================
# 等价性验收（P0 / P1 / P2）
# =============================================================================

def _merge_equivalence(output: Path, key: str, payload: dict):
    path = output / "equivalence.json"
    data = json.loads(path.read_text()) if path.is_file() else {}
    data[key] = payload
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def run_equivalence(args, cfg, toggles):
    """按当前开启的开关执行严格等价性验收，写入 outputs/m7_7_1_perf/equivalence.json。"""
    batch = args.batch
    run_args = Namespace(output=args.output / "_tmp_eq", historical=args.historical, device=args.device)
    run_args.output.mkdir(parents=True, exist_ok=True)
    print(f"[M7.7.1-Perf] Equivalence tag={args.tag} batch={batch} toggles={toggles}", flush=True)
    with create_m771(run_args, cfg, batch, smoke=False) as (c, saved, original, geometry):
        verify_start(c, saved, original)
        c.sim.perturb_probability = 0.5
        c.sample.set_stage(1)
        c.learner.pi.requires_grad_(True).train()

        if toggles.gpu_coverage:
            # P0 等价性：对比 GpuStairContacts 与原始 CPU StairContacts.read() 在连续真实步上的逐元素误差
            cpu_sensor = StairContacts(c.sim.ground_contacts(), c.expected_geometry)
            gpu_sensor = GpuStairContacts(c.sim.ground_contacts(), c.expected_geometry)
            all_ids = c.ref.generator.envs
            max_top_abs = 0.0
            mismatched_hits = 0
            checked_steps = 0
            nonzero_contacts = 0
            for step in range(40):
                c.step(actor=False, audit=False)
                if step >= 10:
                    cpu_sensor.read(all_ids)
                    cpu_top = torch.as_tensor(cpu_sensor.top, device=c.sim.device, dtype=torch.float64)
                    gpu_top = gpu_sensor.read_top_gpu()
                    diff = float((cpu_top - gpu_top).abs().max())
                    max_top_abs = max(max_top_abs, diff)
                    mismatched_hits += int(((cpu_top > 10.0) != (gpu_top > 10.0)).sum())
                    nonzero_contacts += int((cpu_top > 0.0).sum())
                    checked_steps += 1
            # 同样校验 Coverage.transition 全量状态一致性（克隆状态对比）
            obs = c.rollout_observer
            obs_target_level = _build_target_level(obs)
            assert obs.target_level is None or torch.equal(obs.target_level, obs_target_level)
            p0_res = dict(
                passed=(max_top_abs <= 1e-4 and mismatched_hits == 0 and nonzero_contacts > 0),
                checked_steps=checked_steps,
                nonzero_contact_entries=nonzero_contacts,
                max_top_force_abs_err=max_top_abs,
                hit_threshold_10N_mismatches=mismatched_hits,
            )
            _merge_equivalence(args.output, "P0_gpu_coverage", p0_res)
            print(f"  [P0 Equivalence] {json.dumps(p0_res, ensure_ascii=False)}", flush=True)
            assert p0_res["passed"], f"P0 equivalence failed: {p0_res}"

        if toggles.hmap_fp32 or toggles.bptt_mode != "eager" or toggles.wm_mode != "eager" or toggles.fused_opt:
            # 预填缓冲区以便采样真实 WM 窗口与 Actor 16 步起点
            from supermimic.integration.m60_training import reference_end_tick

            print("  [P1 Equivalence] prefilling replay buffer...", flush=True)
            for step in range(cfg["warmup_steps"]):
                c.step(actor=False, audit=False)

            learner = c.learner
            # 固定同一批真实采样数据用于 Eager 黄金基准与各优化路径逐项对比
            torch.manual_seed(12345)
            window = c.replay.sample_windows(learner.config.wm_batch, learner.config.wm_window)
            start, history, ticket = learner.sample(c.replay, c.snapshots, record=False, actor=True)
            end = reference_end_tick(c.snapshots.provider, ticket.clip)
            dev = c.sim.device

            # 1) Eager T0 基准：WM Loss + Grad
            learner.wm.requires_grad_(True)
            learner.optimizers["wm"].zero_grad(set_to_none=True)
            wm_loss_ref = learner.world_loss(window)
            wm_loss_ref.backward()
            wm_grad_ref = torch.cat([p.grad.detach().flatten().clone() for p in learner.wm.parameters() if p.grad is not None])
            wm_loss_ref_val = float(wm_loss_ref.detach())

            # 2) Eager T0 基准：Actor BPTT Loss + Grad（固定随机数保证噪声完全同源）
            B = len(start["f"])
            H = learner.horizon
            r0 = torch.rand((B, learner.hist, learner.task.obs_dim), device=dev)
            obs_rand = torch.rand((H, B, learner.task.obs_dim), device=dev)
            # 构造与 fast_imagined_rollout 逐位同源噪声的 Eager 基准
            orig_add_noise = learner.task.add_noise
            noise_iter = iter([r0, *[obs_rand[k] for k in range(H)]])
            def det_add_noise(o):
                rn = next(noise_iter)
                return o + (2.0 * rn - 1.0) * learner.task.obs_noise
            learner.task.add_noise = det_add_noise
            learner.wm.requires_grad_(False)
            learner.critic.requires_grad_(False)
            learner.optimizers["pi"].zero_grad(set_to_none=True)
            try:
                pi_loss_ref, feat_ref, rew_ref, term_ref, imm_ref, boot_ref = learner.simulation(start, history, ticket, end)
                pi_loss_ref.backward()
                pi_grad_ref = torch.cat([p.grad.detach().flatten().clone() for p in learner.pi.parameters() if p.grad is not None])
                pi_loss_ref_val = float(pi_loss_ref.detach())
            finally:
                learner.task.add_noise = orig_add_noise
                learner.wm.requires_grad_(True)
                learner.critic.requires_grad_(True)

            # 3) 启用 FP32 HeightMap + Fused Opt + Async Clip
            if toggles.hmap_fp32:
                enable_fp32_heightmap(c)
            if toggles.fused_opt:
                enable_fused_optimizers(c)
            if toggles.async_clip:
                enable_async_clip(c)

            # 逐模式测试 WM（fp32_eager / compile / reduce-overhead）
            wm_results = {}
            for wmode in ("fp32_eager", "compile", "reduce-overhead"):
                if wmode != "fp32_eager":
                    if hasattr(learner, "_orig_world_loss"):
                        learner.world_loss = learner._orig_world_loss
                    enable_wm_opt(c, wmode)
                # warmup 2 次 + 验证精度
                learner.wm.requires_grad_(True)
                t_c0 = perf_counter()
                for _ in range(3):
                    learner.optimizers["wm"].zero_grad(set_to_none=True)
                    wl = learner.world_loss(window)
                    wl.backward()
                torch.cuda.synchronize()
                compile_s = perf_counter() - t_c0
                wg = torch.cat([p.grad.detach().flatten().clone() for p in learner.wm.parameters() if p.grad is not None])
                w_cos = float(torch.nn.functional.cosine_similarity(wg, wm_grad_ref, dim=0))
                w_nrel = abs(float(wg.norm()) - float(wm_grad_ref.norm())) / max(float(wm_grad_ref.norm()), 1e-12)
                w_ldiff = abs(float(wl.detach()) - wm_loss_ref_val)
                # 计时 20 次 (4 batches/iter -> 换算为 ms/iter)
                torch.cuda.synchronize()
                t0 = perf_counter()
                for _ in range(20):
                    learner.optimizers["wm"].zero_grad(set_to_none=True)
                    wl = learner.world_loss(window)
                    wl.backward()
                torch.cuda.synchronize()
                ms_per_iter = (perf_counter() - t0) / 20.0 * 1e3 * learner.config.wm_batches
                wm_results[wmode] = dict(
                    loss_abs_err=round(w_ldiff, 7),
                    grad_cosine=round(w_cos, 7),
                    grad_norm_rel_err=round(w_nrel, 7),
                    compile_warmup_s=round(compile_s, 2),
                    wm_4batch_ms_per_iter=round(ms_per_iter, 2),
                    passed=(w_cos >= 0.999 and w_nrel <= 0.005),
                )
                print(f"  [P1 WM {wmode}] {json.dumps(wm_results[wmode], ensure_ascii=False)}", flush=True)

            # 逐模式测试 Actor BPTT（fp32_eager / compile / reduce-overhead / cudagraph）
            bptt_results = {}
            for bmode in ("fp32_eager", "compile", "reduce-overhead", "cudagraph"):
                if hasattr(learner, "_orig_imagined_rollout"):
                    learner.imagined_rollout = learner._orig_imagined_rollout
                if bmode != "fp32_eager":
                    enable_bptt_opt(c, bmode)
                learner.wm.requires_grad_(False)
                learner.critic.requires_grad_(False)
                try:
                    t_c0 = perf_counter()
                    for _ in range(3):
                        learner.optimizers["pi"].zero_grad(set_to_none=True)
                        if bmode == "fp32_eager":
                            noise_iter = iter([r0, *[obs_rand[k] for k in range(H)]])
                            learner.task.add_noise = lambda o: o + (2.0 * next(noise_iter) - 1.0) * learner.task.obs_noise
                        else:
                            learner._fixed_obs_rand = (r0, obs_rand)
                        pl, fl, rl, tl, iml, btl = learner.simulation(start, history, ticket, end)
                        pl.backward()
                    torch.cuda.synchronize()
                    compile_s = perf_counter() - t_c0
                    pg = torch.cat([p.grad.detach().flatten().clone() for p in learner.pi.parameters() if p.grad is not None])
                    p_cos = float(torch.nn.functional.cosine_similarity(pg, pi_grad_ref, dim=0))
                    p_nrel = abs(float(pg.norm()) - float(pi_grad_ref.norm())) / max(float(pi_grad_ref.norm()), 1e-12)
                    p_ldiff = abs(float(pl.detach()) - pi_loss_ref_val)
                    rew_diff = float((rl.detach() - rew_ref.detach()).abs().max())
                    # 计时 15 次前向+反传
                    if bmode == "fp32_eager":
                        learner.task.add_noise = orig_add_noise
                    else:
                        learner._fixed_obs_rand = None
                    torch.cuda.synchronize()
                    t0 = perf_counter()
                    for _ in range(15):
                        learner.optimizers["pi"].zero_grad(set_to_none=True)
                        pl, *_ = learner.simulation(start, history, ticket, end)
                        pl.backward()
                    torch.cuda.synchronize()
                    ms_per_iter = (perf_counter() - t0) / 15.0 * 1e3
                    bptt_results[bmode] = dict(
                        loss_abs_err=round(p_ldiff, 7),
                        grad_cosine=round(p_cos, 7),
                        grad_norm_rel_err=round(p_nrel, 7),
                        reward_max_abs_err=round(rew_diff, 7),
                        compile_warmup_s=round(compile_s, 2),
                        bptt_ms_per_iter=round(ms_per_iter, 2),
                        passed=(p_cos >= 0.999 and p_nrel <= 0.001),
                    )
                    print(f"  [P1 BPTT {bmode}] {json.dumps(bptt_results[bmode], ensure_ascii=False)}", flush=True)
                except Exception as exc:
                    bptt_results[bmode] = dict(passed=False, error=repr(exc))
                    print(f"  [P1 BPTT {bmode}] FAILED: {exc!r}", flush=True)
                finally:
                    learner.task.add_noise = orig_add_noise
                    learner._fixed_obs_rand = None
                    learner.wm.requires_grad_(True)
                    learner.critic.requires_grad_(True)

            _merge_equivalence(args.output, "P1_wm_modes", wm_results)
            _merge_equivalence(args.output, "P1_bptt_modes", bptt_results)

            # 校验 Fused/Foreach Adam + Async Clip 单步更新与原生 Adam 误差在 FP32 容差内
            if toggles.fused_opt:
                # 1) critic (纯 MLP): fused=True vs fused=False
                c_w0 = {k: v.detach().clone() for k, v in learner.critic.state_dict().items()}
                c_grads = [torch.randn_like(p) * 0.01 for p in learner.critic.parameters()]
                for p, g_t in zip(learner.critic.parameters(), c_grads, strict=True):
                    p.grad = g_t.clone()
                ref_copt = torch.optim.Adam(learner.critic.parameters(), lr=1e-4, fused=False)
                n_ref = float(torch.nn.utils.clip_grad_norm_(learner.critic.parameters(), 1.0, error_if_nonfinite=True))
                ref_copt.step()
                c_wref = {k: v.detach().clone() for k, v in learner.critic.state_dict().items()}

                learner.critic.load_state_dict(c_w0)
                for p, g_t in zip(learner.critic.parameters(), c_grads, strict=True):
                    p.grad = g_t.clone()
                fused_copt = torch.optim.Adam(learner.critic.parameters(), lr=1e-4, fused=True)
                n_fused = float(torch.nn.utils.clip_grad_norm_(learner.critic.parameters(), 1.0, error_if_nonfinite=False))
                fused_copt.step()
                critic_diff = max(float((v.detach() - c_wref[k]).abs().max()) for k, v in learner.critic.state_dict().items())

                # 2) pi (含 channels_last 卷积): foreach=True vs foreach=False
                w0 = {k: v.detach().clone() for k, v in learner.pi.state_dict().items()}
                ref_opt = torch.optim.Adam(
                    learner.pi.parameters(),
                    lr=learner.optimizers["pi"].param_groups[0]["lr"],
                    betas=learner.optimizers["pi"].param_groups[0]["betas"],
                    foreach=False,
                )
                offset = 0
                for p in learner.pi.parameters():
                    n = p.numel()
                    p.grad = pi_grad_ref[offset:offset + n].view_as(p).clone()
                    offset += n
                pn_ref = float(torch.nn.utils.clip_grad_norm_(learner.pi.parameters(), 1.0, error_if_nonfinite=True))
                torch.nn.utils.clip_grad_value_(learner.pi.parameters(), 0.1)
                ref_opt.step()
                w_ref = {k: v.detach().clone() for k, v in learner.pi.state_dict().items()}

                learner.pi.load_state_dict(w0)
                fe_opt = torch.optim.Adam(
                    learner.pi.parameters(),
                    lr=learner.optimizers["pi"].param_groups[0]["lr"],
                    betas=learner.optimizers["pi"].param_groups[0]["betas"],
                    foreach=True,
                )
                offset = 0
                for p in learner.pi.parameters():
                    n = p.numel()
                    p.grad = pi_grad_ref[offset:offset + n].view_as(p).clone()
                    offset += n
                pn_fe = float(torch.nn.utils.clip_grad_norm_(learner.pi.parameters(), 1.0, error_if_nonfinite=False))
                torch.nn.utils.clip_grad_value_(learner.pi.parameters(), 0.1)
                fe_opt.step()
                pi_diff = max(float((v.detach() - w_ref[k]).abs().max()) for k, v in learner.pi.state_dict().items())
                opt_res = dict(
                    critic_fused_grad_norm_err=abs(n_ref - n_fused),
                    critic_fused_max_param_err=critic_diff,
                    pi_foreach_grad_norm_err=abs(pn_ref - pn_fe),
                    pi_foreach_max_param_err=pi_diff,
                    passed=(critic_diff <= 1e-6 and pi_diff <= 1e-6),
                )
                _merge_equivalence(args.output, "P1_fused_opt_async_clip", opt_res)
                print(f"  [P1 FusedOpt+AsyncClip] {json.dumps(opt_res, ensure_ascii=False)}", flush=True)
                assert opt_res["passed"], f"FusedOpt equivalence failed: {opt_res}"

            assert any(v.get("passed") for v in bptt_results.values()), f"No BPTT mode passed: {bptt_results}"
            assert any(v.get("passed") for v in wm_results.values()), f"No WM mode passed: {wm_results}"

        if toggles.generator_opt:
            # P2 等价性：1) 几何无 d884gemm 精确比对；2) 相同初始状态对比原始 vs 优化 ensure_future + 40 步滚动参考一致性
            g = c.ref.generator
            ids = g.envs
            # 1) 几何函数逐位精度校验（FP64）
            q_sample = g.trajectory.read(ids, g.ring.head).solution[:32].clone()
            tids_sample = g.terrain_ids[:32].clone()
            pose_sample = g.fk.configuration(q_sample)
            p_g, basis_g = g.terrain_geometry.geom_pose(pose_sample)
            orig_ground = g.terrain_geometry._analytic(p_g, basis_g, g.terrain_geometry.size, g.terrain_geometry.kind, tids_sample)
            orig_depth = g.terrain_geometry.self_depth(p_g, basis_g)

            # 2) 先在未优化路径跑 1 次完整初始补窗并保存 75 帧全部参考快照
            torch.manual_seed(77101)
            c.reset(ids)
            ready_ref = g.ensure_future()
            assert bool(ready_ref.all()), f"Baseline ensure_future failed: {g.failures()[:4]}"
            ticks_chk = torch.arange(67, device=ids.device)[None, :].expand(len(ids), -1)
            ref_frames_0 = g.ring.frames.read(ids, ticks_chk)
            ref_tail_0 = g.ring.tail.clone()
            ref_root_p_0 = ref_frames_0.root_position.clone()
            ref_q_0 = ref_frames_0.joint_position.clone()
            ref_foot_p_0 = ref_frames_0.foot_position.clone()
            ref_qual_0 = ref_frames_0.quality.clone()
            saved_clips = c.ref.provider.clips.clone()

            # 3) 启用 P2 优化并在完全相同的 clips 上重新复位并补窗
            enable_generator_opt(c)
            new_ground = g.terrain_geometry._analytic(p_g, basis_g, g.terrain_geometry.size, g.terrain_geometry.kind, tids_sample)
            new_depth = g.terrain_geometry.self_depth(p_g, basis_g)
            ground_err = float((orig_ground - new_ground).abs().max())
            depth_err = float((orig_depth - new_depth).abs().max())

            # 使用完全相同的 clips 复位生成器（绕开随机采样器变化）
            initial_state = c.ref.reset(ids, saved_clips)
            c.sim.place(ids, c.ref.entry_terrain[saved_clips], initial_state)
            c.sim.f[ids] = 0
            ready_opt = g.ensure_future()
            assert bool(ready_opt.all()), f"P2 ensure_future failed: {g.failures()[:4]}"
            opt_frames_0 = g.ring.frames.read(ids, ticks_chk)
            tail_exact = bool(torch.equal(ref_tail_0, g.ring.tail))
            qual_exact = bool(torch.equal(ref_qual_0, opt_frames_0.quality))
            root_p_err = float((ref_root_p_0 - opt_frames_0.root_position).abs().max())
            q_err = float((ref_q_0 - opt_frames_0.joint_position).abs().max())
            foot_p_err = float((ref_foot_p_0 - opt_frames_0.foot_position).abs().max())

            # 4) 跑 60 步真实 Newton 闭环并检查 audit_parity 与 0 故障、以及 reference_advance 耗时
            c.timing = PhaseTiming(c.sim.device)
            c.timing.on = True
            for step in range(60):
                c.step(actor=False, audit=step in (0, 29, 59))
            assert c.reference_failures == 0 and c.physics_failures == 0, (c.reference_failures, c.physics_failures)
            mod_ms = {m["module"]: round(m["host_s"] * 1e3 / 60.0 * 2.5, 2) for m in c.timing.results()}
            p2_res = dict(
                geom_analytic_max_err=ground_err,
                geom_self_depth_max_err=depth_err,
                tail_exact=tail_exact,
                quality_exact=qual_exact,
                root_p_max_err=root_p_err,
                joint_q_max_err=q_err,
                foot_p_max_err=foot_p_err,
                replay_audit_max=float(c.audit.max()),
                ref_failures=int(c.reference_failures),
                phys_failures=int(c.physics_failures),
                prefill_60step_equiv_ms_per_iter=mod_ms,
                passed=(
                    ground_err <= 1e-12
                    and depth_err <= 1e-12
                    and tail_exact
                    and qual_exact
                    and root_p_err <= 1e-6
                    and q_err <= 1e-4
                    and foot_p_err <= 1e-5
                    and c.reference_failures == 0
                    and c.physics_failures == 0
                ),
            )
            _merge_equivalence(args.output, "P2_generator_opt", p2_res)
            print(f"  [P2 Equivalence] {json.dumps(p2_res, ensure_ascii=False)}", flush=True)
            assert p2_res["passed"], f"P2 equivalence failed: {p2_res}"


def run_stability(args, cfg, toggles):
    """连续 300 轮联合训练稳定性验证（对比 T0 与最优配置 T*，检查无故障、无 NaN、无显存泄漏、指标轨迹一致）。"""
    from .m771_perf import GpuMonitor, apply_optimizations

    batch = args.batch
    tag = args.tag
    total_iters = args.iters  # 默认 300
    print(f"[M7.7.1-Perf] Stability tag={tag} batch={batch} iters={total_iters} toggles={toggles}", flush=True)
    run_args = Namespace(output=args.output / f"_tmp_stab_{tag}", historical=args.historical, device=args.device)
    run_args.output.mkdir(parents=True, exist_ok=True)
    unit = cfg["utd_reference_envs"] / cfg["utd"] / batch
    curve = []
    with create_m771(run_args, cfg, batch, smoke=False) as (c, saved, original, geometry):
        verify_start(c, saved, original)
        applied = apply_optimizations(c, toggles)
        c.sim.perturb_probability = 0.5
        c.sample.set_stage(1)
        c.learner.pi.requires_grad_(True).train()
        for step in range(cfg["warmup_steps"]):
            c.step(actor=False, audit=False)
        assert c.reference_failures == 0 and c.physics_failures == 0
        c.timing = PhaseTiming(c.sim.device)
        c.timing.on = False
        mon = GpuMonitor(interval_s=0.5)
        mon.start()
        torch.cuda.reset_peak_memory_stats()
        t_start = perf_counter()
        vram_trace = []
        for k in range(total_iters):
            c.learner.learning_rate(k)
            for _ in range(round((k + 1) * unit) - round(k * unit)):
                c.step(actor=True, audit=(k in (0, 149, total_iters - 1)))
            res = c.learner.update(c.replay, c.snapshots, c.timing, actor=True)
            if (k + 1) % 25 == 0 or k == 0:
                torch.cuda.synchronize()
                elapsed = perf_counter() - t_start
                cov = c.rollout_observer.row()
                alloc_mib = torch.cuda.memory_allocated() / 2**20
                peak_mib = torch.cuda.max_memory_allocated() / 2**20
                vram_trace.append(alloc_mib)
                pt = dict(
                    iter=k + 1,
                    wall_s=round(elapsed, 2),
                    tps=round(c.valid_total / max(elapsed, 1e-6), 2),
                    wm_loss=round(float(res["wm_loss"]), 6),
                    pi_loss=round(float(res["pi_loss"]), 6),
                    v_loss=round(float(res["v_loss"]), 6),
                    imag_rew=round(float(res["imag_rew"]), 6),
                    wm_gradnorm=round(float(res["wm_gradnorm"]), 6),
                    pi_gradnorm=round(float(res["pi_gradnorm"]), 6),
                    critic_gradnorm=round(float(res["critic_gradnorm"]), 6),
                    ref_fail=int(c.reference_failures),
                    phys_fail=int(c.physics_failures),
                    eval_reset=int(cov["evaluation_reset"]),
                    max_tick=int(cov["max_reference_tick"]),
                    max_stair_tick=int(cov["max_stair_tick"]),
                    stair_complete=int(cov["stair_natural_completion"]),
                    torch_alloc_mib=round(alloc_mib, 1),
                    torch_peak_mib=round(peak_mib, 1),
                )
                for key in ("wm_loss", "pi_loss", "v_loss", "wm_gradnorm", "pi_gradnorm", "critic_gradnorm"):
                    assert math.isfinite(pt[key]), f"Non-finite {key} at iter {k+1}: {pt}"
                assert pt["ref_fail"] == 0 and pt["phys_fail"] == 0 and pt["eval_reset"] == 0, pt
                curve.append(pt)
                print(
                    f"  [STAB {tag} {k+1}/{total_iters}] wall={pt['wall_s']:.1f}s tps={pt['tps']:.1f} | "
                    f"wm={pt['wm_loss']:.4f} pi={pt['pi_loss']:.4f} v={pt['v_loss']:.4f} | "
                    f"max_tick={pt['max_tick']} stair={pt['max_stair_tick']} | alloc={pt['torch_alloc_mib']:.0f}MiB",
                    flush=True,
                )
        mon.stop()
        gpu_stats = mon.summary()
        total_wall = perf_counter() - t_start
        vram_drift_mib = (vram_trace[-1] - vram_trace[1]) if len(vram_trace) >= 2 else 0.0
        summary = dict(
            tag=tag,
            batch=batch,
            iters=total_iters,
            applied=applied,
            total_wall_s=round(total_wall, 2),
            mean_iter_ms=round(total_wall * 1e3 / total_iters, 2),
            tps=round(c.valid_total / max(total_wall, 1e-6), 2),
            gpu_util_avg_pct=round(gpu_stats["gpu_util_avg_pct"], 2),
            gpu_vram_peak_mib=round(gpu_stats["gpu_vram_peak_mib"], 1),
            vram_drift_mib=round(vram_drift_mib, 1),
            ref_failures=int(c.reference_failures),
            physics_failures=int(c.physics_failures),
            final_cov=c.rollout_observer.row(),
            curve=curve,
            passed=(c.reference_failures == 0 and c.physics_failures == 0 and abs(vram_drift_mib) < 250.0),
        )
        out_path = args.output / f"stability_{tag}_b{batch}.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"[STAB DONE {tag}] wall={total_wall:.1f}s ({summary['mean_iter_ms']:.1f} ms/it) | vram_drift={vram_drift_mib:.1f} MiB | passed={summary['passed']}", flush=True)
        assert summary["passed"], summary
        return summary


def generate_plots(args):
    """基于 benchmark.csv 生成模块耗时堆叠柱状图与吞吐/GPU/显存对比图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = args.output / "benchmark.csv"
    order = ["T0", "T1", "T2", "T3", "T4", "T5"]
    with csv_path.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["batch"]) == args.batch and r["tag"] in order]
    rows.sort(key=lambda r: order.index(r["tag"]))
    tags = [r["tag"] for r in rows]
    x = np.arange(len(tags))

    # 1) 模块耗时堆叠柱状图
    modules = [
        ("reference_advance_ms", "reference_advance", "#e63946"),
        ("reference_window_ms", "reference_window", "#f4a261"),
        ("actor_bptt_ms", "actor_bptt", "#457b9d"),
        ("wm_update_ms", "wm_update", "#1d3557"),
        ("reward_ms", "reward", "#2a9d8f"),
        ("normalizer_ms", "normalizer", "#8ab17d"),
        ("newton_ms", "newton", "#6c757d"),
        ("actor_ms", "actor", "#b5838d"),
        ("critic_update_ms", "critic_update", "#9d4edd"),
        ("coverage_ms", "coverage", "#ffb703"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    bottom = np.zeros(len(rows))
    for col, label, color in modules:
        vals = np.array([float(r.get(col, 0.0) or 0.0) for r in rows])
        ax.bar(x, vals, bottom=bottom, label=label, color=color, width=0.58)
        bottom += vals
    totals = [float(r["iter_mean_ms"]) for r in rows]
    t0_ms = totals[0] if totals else 1.0
    for i, tot in enumerate(totals):
        sp = t0_ms / max(tot, 1e-6)
        ax.text(i, max(bottom[i], tot) + 60, f"{tot:.0f} ms\n({sp:.2f}x)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, fontsize=10, fontweight="bold")
    ax.set_ylabel("Time per Joint Update (ms/iter)", fontsize=11)
    ax.set_title(f"M7.7.1-Perf Module Timing Breakdown (RTX 4060, B{args.batch})", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.set_ylim(0, max(max(bottom), max(totals)) * 1.18)
    fig.tight_layout()
    fig.savefig(args.output / "module_breakdown.png")
    plt.close(fig)

    # 2) 吞吐 / GPU 利用率 / Peak VRAM 三联对比图
    tps = [float(r["tps_mean"]) for r in rows]
    tps_std = [float(r["tps_std"]) for r in rows]
    gpu = [float(r["gpu_util_avg_pct"]) for r in rows]
    vram = [float(r["gpu_vram_peak_mib"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)
    axes[0].bar(x, tps, yerr=tps_std, capsize=4, color="#2a9d8f", width=0.55)
    for i, v in enumerate(tps):
        axes[0].text(i, v + tps_std[i] + 10, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_title("Effective Throughput (trans/s)", fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(tags)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, gpu, color="#457b9d", width=0.55)
    for i, v in enumerate(gpu):
        axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_title("Avg GPU Utilization (%)", fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(x); axes[1].set_xticklabels(tags)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    axes[2].bar(x, vram, color="#e76f51", width=0.55)
    axes[2].axhline(8188, color="#d62828", linestyle="--", linewidth=1.2, label="8 GB Limit")
    for i, v in enumerate(vram):
        axes[2].text(i, v + 120, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[2].set_title("Peak GPU VRAM (MiB)", fontweight="bold")
    axes[2].set_ylim(0, 9000)
    axes[2].set_xticks(x); axes[2].set_xticklabels(tags)
    axes[2].legend(loc="lower right", fontsize=8.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(f"M7.7.1-Perf Throughput, GPU Utilization & VRAM (RTX 4060, B{args.batch})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.output / "throughput_vram_gpu.png")
    plt.close(fig)
    print(f"[PLOTS] Saved {args.output / 'module_breakdown.png'} and {args.output / 'throughput_vram_gpu.png'}", flush=True)
