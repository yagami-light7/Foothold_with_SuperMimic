"""M8.3 统一训练、WM 专项预训练、Preflight 基准与独立 Holdout 评估入口。

支持四个主子命令（分别对应 tools/run_m83_*.sh）：
1. preflight   — Phase 0 基础设施验证 + Phase 4 12 项梯度单测 + Phase 6 A/B/C 分项耗时/显存基准
2. wm_pretrain — Phase 3 公共 Newton 数据集采集 + A/B 公平预训练 + 1/4/8/16/32 步开环与分层接触评估
3. train       — Phase 7 A/B/C 配对联合强化学习（支持本地 RTX 4060 与服务器大预算训练）
4. eval        — Phase 8 独立 7 场景 Holdout 评估 + 1080p 视频与汇总图表渲染
"""

from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from supermimic.control import bound_bootstrap, return_upper_bound
from supermimic.integration.m60_training import reference_end_tick, state_error_floor
from supermimic.mdp import flatten_state, normalize_xi, unflatten_state
from supermimic.networks import Critic
from supermimic.rotations import mat_to_quat, rot_angle_sq

from .m3_11 import PROJECT
from .m3141_validation import write_csv
from .m7_3 import source as m73_source
from .m7_7 import config as m77_config
from .m771_perf import GpuMonitor
from .m82_runtime import TerrainSnapshotPool
from .m83_env import CylinderTrainingEnv, run_holdout_evaluation
from .m83_networks import (
    DenseContactWorldModel,
    M83Actor,
    SparseContactWorldModel,
    compute_cut_actor_return,
    compute_tgi_unsupported_share,
    detect_contact_cut_events,
    fair_init_ab_world_models,
    run_gradient_cut_unit_tests,
)
from .m83_terrain_window import run_infrastructure_validation
from .m831_validation import replay_coverage, summarize_horizon, validation_windows


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_m83_cfg(group: str) -> tuple[dict[str, Any], dict[str, Any]]:
    mapping = {
        "A_dense": PROJECT / "configs/roban/m8_3_a_dense.json",
        "B_sparse": PROJECT / "configs/roban/m8_3_b_sparse.json",
        "C_sparse_cut": PROJECT / "configs/roban/m8_3_c_sparse_cut.json",
    }
    cfg = load_json(mapping[group])
    m82_cfg = load_json(PROJECT / cfg["m82_config"])
    return cfg, m82_cfg


def resolve_source_checkpoint(cfg: dict[str, Any]) -> Path:
    """定位公共历史 M7.6/M7.7 checkpoint（兼容容器 /m76 挂载与本地路径）。"""
    override = os.environ.get("M77_M76_OUTPUT")
    candidates = [
        *([Path(override) / "checkpoints/best_unified_final.pt"] if override else []),
        Path("/m76/checkpoints/best_unified_final.pt"),
        PROJECT / cfg["source_checkpoint"],
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"未找到初始 checkpoint: {candidates}")


def load_shared_actor_and_critic(
    cfg: dict[str, Any],
    original_task,
    pars,
    device: str | torch.device,
) -> tuple[M83Actor, Critic, dict[str, Any]]:
    """从同一历史 checkpoint 构造 A/B/C 完全相同的无地形 Actor 与特权 Critic 初始权重。"""
    ck_path = resolve_source_checkpoint(cfg)
    saved = torch.load(ck_path, map_location="cpu", weights_only=False)
    actor = M83Actor.from_m76_checkpoint(
        saved["pi"],
        obs_dim=original_task.obs_dim,
        goal_dim=original_task.goals.spec.dim,
        hist=pars.hist,
        obs_adapter=pars.obs_adapter,
    ).to(device)
    critic_dim = int(saved["critic"]["norm.mean"].numel())
    critic = Critic(critic_dim).to(device)
    critic.load_state_dict(saved["critic"], strict=True)
    return actor, critic, actor.audit_no_terrain()


# =============================================================================
# 1. M8.3 统一学习器（A/B/C 共享训练管线，仅地形编码与 Gradient Cut 受控变化）
# =============================================================================

class M83Learner:
    """A/B/C 统一学习器：支持 Dense/Sparse 双头 WM、公共无地形 Actor、公共 Critic 与可选 Gradient Cut。"""

    def __init__(
        self,
        env: CylinderTrainingEnv,
        actor: M83Actor,
        wm: DenseContactWorldModel | SparseContactWorldModel,
        critic: Critic,
        cfg: dict[str, Any],
    ):
        self.env = env
        self.task = env.task
        self.pi = actor
        self.wm = wm
        self.critic = critic
        self.cfg = cfg
        self.tcfg = cfg["training"]
        self.device = env.device

        self.perf = frozenset(cfg.get("perf", ()))
        self.wm_type = cfg["wm_type"]
        self.gradient_cut = bool(cfg["gradient_cut"])
        self.cut_cfg = cfg["gradient_cut_cfg"]
        self.lambda_contact = float(cfg["contact_head"]["lambda_contact"])
        self.wm_window = int(self.tcfg["wm_window"])
        self.horizon = int(self.tcfg["horizon"])
        self.gamma = float(self.tcfg["gamma"])
        self.lam = float(self.tcfg["lam"])
        self.beta = float(self.tcfg["actor_bootstrap_beta"])
        self.error_floor = state_error_floor(self.device)
        self.value_upper = return_upper_bound(self.task.max_step_reward, self.gamma)

        # 继承 M7.7.1-Perf 的 Fused Adam 优化器以减少 Kernel 启动开销
        use_fused = self.device.type == "cuda"
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=float(self.tcfg["wm_lr"]), fused=use_fused)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=float(self.tcfg["actor_lr"]), betas=(0.9, 0.95), fused=use_fused)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=float(self.tcfg["critic_lr"]), fused=use_fused)

    def set_lr(self, update_idx: int):
        """与原 SuperMimic 一致的余弦学习率衰减（Actor 固定，WM/Critic 衰减）。"""
        prog = min(1.0, update_idx / max(int(self.tcfg["lr_decay_iters"]), 1))
        scale = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
        self.opt_wm.param_groups[0]["lr"] = float(self.tcfg["wm_lr"]) * scale
        self.opt_critic.param_groups[0]["lr"] = float(self.tcfg["critic_lr"]) * scale
        self.opt_pi.param_groups[0]["lr"] = float(self.tcfg["actor_lr"])

    def query_wm_terrain(
        self,
        state: tuple[torch.Tensor, ...],
        terr_obj,
        *,
        surrogate_grad: bool = False,
        need_sole_diag: bool = False,
    ):
        """根据预测/当前状态查询统一解析地形：A 组返回 Dense 2×41×31，B/C 组返回 Sparse 68D 与足底诊断。"""
        if self.wm_type == "dense":
            # 只控制圆柱边缘的水平位置与航向代理导数，真实柱顶、Root 相对高度和时间链不变。
            edge = surrogate_grad and self.cfg.get("dense_edge_surrogate", True)
            dense = terr_obj.query_dense_grid((state[0], state[1]), surrogate_grad=edge)
            if not need_sole_diag:
                return dense, None
            fp, fr, _, _ = self.env.terrain_reward.foot_state(state)
            sp = terr_obj.query_sparse_grid((state[0], state[1]), (fp, fr), pose_source="predicted", surrogate_grad=False)
            return dense, sp
        fp, fr, _, _ = self.env.terrain_reward.foot_state(state)
        sp = terr_obj.query_sparse_grid((state[0], state[1]), (fp, fr), pose_source="predicted", surrogate_grad=surrogate_grad)
        return sp.features, sp

    def world_frame(self, state, terrain, action, xi, target, contact, std):
        """单帧纯张量计算。整段自回归保留同一条反向链。"""
        features, _ = self.query_wm_terrain(state, terrain, surrogate_grad=True)
        state, logits = self.wm.step_with_contact(state, action, normalize_xi(xi), features)
        err = self.wm.state_error(state, unflatten_state(target)) / std
        bce = F.binary_cross_entropy_with_logits(logits, contact, reduction="none")
        return state, err.square().mean(dim=-1), bce.mean(dim=-1), logits

    def world_loss(self, window, terrain_snapshots, *, probes=None):
        """按配置展开 W 步，始终重查起点的不可变历史快照。"""
        s = unflatten_state(window["s"][:, 0])
        terr = terrain_snapshots.terrain_at(window["snap_row"][:, 0], window["env_id"])
        std = torch.maximum(self.wm.out_norm.std(), self.error_floor)
        state_losses, contact_losses = [], []
        for k in range(self.wm_window):
            # 首帧是无梯度的 Replay 切片，余下帧是稠密预测状态，分开避免形状和梯度守卫重编译。
            frame = self.compiled_world if k and "wm" in self.perf else self.world_frame
            s, ls, lc, logits = frame(s, terr, window["a_exec"][:, k], window["xi"][:, k],
                                      window["s1"][:, k], window["contact_t1"][:, k], std)
            state_losses.append(ls)
            contact_losses.append(lc)
            if probes is not None:
                probes.append((tuple(x.detach() for x in s), logits.detach()))

        mask = window["mask"]  # [B, k]
        denom = mask.sum().clamp_min(1.0)
        l_state = (torch.stack(state_losses, dim=1) * mask).sum() / denom
        l_contact = (torch.stack(contact_losses, dim=1) * mask).sum() / denom
        return l_state + self.lambda_contact * l_contact, l_state.detach(), l_contact.detach()

    def sample_actor_starts(self, batch_size: int):
        """采样完整 16 步在同一 Episode 内的想象起点及其不可变 Reference / Terrain 快照。"""
        replay = self.env.replay
        ref_snaps = self.env.ref_snapshots
        starts, histories, idxs = [], [], []
        have = 0
        for _ in range(40):
            s, h, (rows, envs, hrows) = replay.sample_starts(2 * batch_size, self.env.hist_len, return_indices=True)
            ends = ref_snaps.provider.bank.final_tick(ref_snaps.keys[rows, envs, 2])
            allowed = (s["f"] + self.horizon <= ends)
            chosen = allowed.nonzero(as_tuple=True)[0][: batch_size - have]
            if len(chosen):
                starts.append({k: v[chosen] for k, v in s.items()})
                histories.append({k: v[chosen] for k, v in h.items()})
                idxs.append(torch.stack((rows[chosen], envs[chosen]), dim=0))
                have += len(chosen)
            if have == batch_size:
                cat = lambda lst: {k: torch.cat([x[k] for x in lst], dim=0) for k in lst[0]}
                row, env_i = torch.cat(idxs, dim=1)
                ticket = ref_snaps.load(row, env_i)
                return cat(starts), cat(histories), ticket
        raise RuntimeError("Replay 中没有足够的有效 16 步想象起点")

    def imagined_rollout(self, start, history, ticket, end, *, timing_split: dict[str, float] | None = None,
                         probes=None):
        """执行 H=16 步想象展开：仅读起点不可变地形快照、按预测状态重查地形、C 组应用 Contact-event Gradient Cut。"""
        f, ep = start["f"], start["ep_step"]
        state = unflatten_state(start["s"])
        xi = normalize_xi(start["xi"])
        B = len(f)

        # 读取起点不可变历史地形快照（BPTT-safe 保护窗口保证 16 步内相关柱子零移动、零泄漏）
        terr_start = self.env.terrain_snapshots.terrain_at(start["snap_row"], start["env_id"])

        with torch.no_grad():
            obs = self.task.goals.obs(self.task, unflatten_state(history["s"]), history["a_prev"], history["xi"], history["f"], ticket)
        obs = self.task.add_noise(obs)
        refs = self.prepare_goals(ticket, f, ep, obs.dtype) if "ticket" in self.perf else None

        def goal_at(k):
            if refs is not None:
                return self.prefetched_goal(state, refs, k)
            return self.task.goals.goal(state, f, ep, ticket)

        goal = goal_at(0)
        previous, older = start["a_prev"], start["a_prev2"]

        states, goals, fs, eps = [state], [goal], [f], [ep]
        actions, lasts, older_actions, targets = [], [], [], []
        # 接触概率序列（0 时刻取当前已知真实接触，1..H 时刻严格使用 WM 预测接触概率，绝不读取真实未来接触！）
        c_probs = [start["contact_t"]]
        unsp_shares, scores = [], []

        reuse = "reuse" in self.perf
        shared_sparse = reuse and self.wm_type == "sparse"
        fk_rows, sparse_rows = [], []
        t_q_total = 0.0

        def cache_geometry(k):
            # s0 无需梯度，s1..H 共享同一计算图。只有事件判定读取分离后的足底网格。
            query = self.compiled_geometry if k and hasattr(self, "compiled_geometry") else self.geometry
            fk, features, sole, valid = query(state, terr_start)
            if k:
                fk_rows.append(fk)
            sparse_rows.append(features)
            if self.gradient_cut:
                unsp_shares.append(compute_tgi_unsupported_share(
                    sole, valid, height_diff_threshold_m=float(self.cut_cfg["height_diff_threshold_m"]),
                    smoothing_scale_m=float(self.cut_cfg["smoothing_scale_m"])))
            return features

        for step_k in range(self.horizon):
            compiled = step_k > 0 and "bptt" in self.perf
            if not compiled:
                action, score = self.imagine_action(obs, goal)
                target = self.task.executed_target(action, start["startup_q"], ep)
                a_exec = self.task.effective_action(target)

            t_q0 = perf_counter() if timing_split is not None else 0.0
            if shared_sparse:
                terr_in = cache_geometry(step_k)
            else:
                terr_in, sp_now = self.query_wm_terrain(state, terr_start, surrogate_grad=True, need_sole_diag=self.gradient_cut)
            if timing_split is not None:
                t_q_total += perf_counter() - t_q0
            if step_k == 0 and self.gradient_cut and not shared_sparse:
                u0 = compute_tgi_unsupported_share(
                    sp_now.sole_grid.detach(), sp_now.sole_valid.detach(),
                    height_diff_threshold_m=float(self.cut_cfg["height_diff_threshold_m"]),
                    smoothing_scale_m=float(self.cut_cfg["smoothing_scale_m"]),
                )
                unsp_shares.append(u0)

            old_state = state
            if compiled:
                state, c_logits, action, score, target, obs = self.compiled_actor(
                    state, obs, goal, start["startup_q"], ep, xi, terr_in,
                    torch.randn_like(previous), torch.rand((B, obs.shape[-1]), device=obs.device, dtype=obs.dtype))
            else:
                state, c_logits = self.wm.step_with_contact(state, a_exec, xi, terr_in)
            if score is not None:
                scores.append(score)
            if probes is not None:
                probes["states"].append((old_state, state))
            c_probs.append(torch.sigmoid(c_logits).detach())

            if self.gradient_cut and not shared_sparse:
                with torch.no_grad():
                    fp_n, fr_n, _, _ = self.env.terrain_reward.foot_state(state)
                    sp_next = terr_start.query_sparse_grid((state[0], state[1]), (fp_n, fr_n), pose_source="predicted", surrogate_grad=False)
                    unsp_next = compute_tgi_unsupported_share(
                        sp_next.sole_grid, sp_next.sole_valid,
                        height_diff_threshold_m=float(self.cut_cfg["height_diff_threshold_m"]),
                        smoothing_scale_m=float(self.cut_cfg["smoothing_scale_m"]),
                    )
                    unsp_shares.append(unsp_next)

            f, ep = f + 1, ep + 1
            if not compiled:
                o = self.task.add_noise(self.task.goals.obs(self.task, state, action, start["xi"], f, ticket))
                obs = torch.cat((obs[:, 1:], o[:, None]), dim=1)
            goal = goal_at(step_k + 1)
            states.append(state)
            goals.append(goal)
            fs.append(f)
            eps.append(ep)
            actions.append(action)
            lasts.append(previous)
            older_actions.append(older)
            targets.append(target)
            previous, older = action, previous

        if timing_split is not None:
            timing_split["terrain_query_s"] = timing_split.get("terrain_query_s", 0.0) + t_q_total

        flat = lambda rows: torch.stack(rows).flatten(0, 1)
        state_all = tuple(flat(rows) for rows in zip(*states, strict=True))
        post = tuple(val[B:] for val in state_all)
        post_f, post_ep = flat(fs[1:]), flat(eps[1:])

        sparse, post_fk = None, None
        if shared_sparse:
            cache_geometry(self.horizon)
            sparse = flat(sparse_rows)
            post_fk = tuple(flat(rows) for rows in zip(*fk_rows, strict=True))
        elif reuse:
            # Dense WM 的格点不同，整批计算 Critic 的稀疏输入，只复用全身 FK。
            ids = torch.arange(B, device=self.device).repeat(self.horizon + 1)
            fk, sparse, _, _ = self.geometry(state_all, terr_start, ids)
            post_fk = tuple(x[B:] for x in fk)

        with self.env.terrain_reward.bind_terrain(terr_start):
            reward = self.task.reward(
                post, post_f, flat(actions), flat(lasts),
                command=ticket.repeat(self.horizon), ep_step=post_ep,
                a_prev2=flat(older_actions), pd_target=flat(targets),
                **({"fk_results": post_fk} if reuse else {}),
            ).view(self.horizon, B)
        soft = self.task.soft_termination(post, post_f, ep_step=post_ep).view_as(reward)
        terminal = torch.where(torch.stack(fs[1:]) >= end, 1.0, soft)

        # 构造全部 H+1 步的 Critic 特征与价值（保留 Value-to-State 梯度链路，Critic 参数保持冻结！）
        feat_all_grad = self.critic_inputs(state_all, flat(fs), xi.repeat(self.horizon + 1, 1),
                                          ticket.repeat(self.horizon + 1), flat(eps), flat(goals),
                                          terr_start, **({"sparse": sparse} if reuse else {})).view(self.horizon + 1, B, -1)
        values_all = self.critic(feat_all_grad)  # [H+1, B]

        cut_events = None
        mean_unsp = torch.zeros((), device=self.device)
        if self.gradient_cut:
            c_seq = torch.stack(c_probs, dim=0)     # [H+1, B, 2]
            u_seq = torch.stack(unsp_shares, dim=0) # [H+1, B, 2]
            cut_events, event_scores, _ = detect_contact_cut_events(
                c_seq, u_seq, event_threshold=float(self.cut_cfg["event_threshold"])
            )
            mean_unsp = u_seq[1:].mean()

        actor_loss, immediate, bootstrap, diag = self.actor_objective(reward, terminal, values_all, cut_events, scores)
        diag["mean_unsupported_share"] = mean_unsp
        if probes is not None:
            probes.update(immediate=immediate, bootstrap=bootstrap, rewards=reward, actions=actions,
                          cut_events=cut_events, contacts=torch.stack(c_probs),
                          event_scores=event_scores if self.gradient_cut else None)
        return actor_loss, feat_all_grad.detach(), reward.detach(), terminal.detach(), diag

    def imagine_action(self, obs, goal):
        return self.pi(obs, goal), None

    def critic_inputs(self, state, f, xi, ticket, ep, goal, terrain):
        return torch.cat((self.task.critic_features(state, f, xi, command=ticket, ep_step=ep), goal), dim=-1)

    def actor_objective(self, reward, terminal, values, events, scores):
        immediate, bootstrap, diag = compute_cut_actor_return(
            reward, terminal, values, events, gamma=self.gamma, value_upper=self.value_upper)
        return -(immediate + self.beta * bootstrap).mean(), immediate, bootstrap, diag

    @torch.no_grad()
    def critic_targets(self, features: torch.Tensor, reward: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """A/B/C 完全一致的 λ-return Critic 目标。"""
        values = bound_bootstrap(self.critic(features), self.value_upper)
        last = values[-1]
        out = []
        for k in range(self.horizon - 1, -1, -1):
            last = reward[k] + self.gamma * (1.0 - done[k]) * ((1.0 - self.lam) * values[k + 1] + self.lam * last)
            out.append(last)
        return torch.stack(out[::-1], dim=0)

    def update_critic_norm(self, features):
        self.critic.norm.update(features)

    def _clip(self, module):
        strict = self.cfg.get("strict_finite", False)
        deferred = strict and "async" in self.perf
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=strict and not deferred)
        if deferred:
            # 断言排在同一流的优化器写入之前，不吞掉非有限梯度。
            torch._assert_async(torch.isfinite(norm), "梯度范数非有限")
        return norm

    def update(self, *, actor: bool = True, measure_split: bool = False) -> dict[str, float]:
        """执行 1 轮联合更新（WM Update → Actor BPTT → Critic Update），可选细粒度前向/反向计时。"""
        replay = self.env.replay
        t_snaps = self.env.terrain_snapshots
        timing: dict[str, float] = {}

        deferred = "async" in self.perf
        value = torch.Tensor.detach if deferred else float

        # ---- 1) WM Update ----
        wm_losses, wm_s_losses, wm_c_losses = [], [], []
        wm_fwd_s = wm_bwd_s = 0.0
        replay_counts = torch.zeros(4, dtype=torch.long, device=self.device)
        for _ in range(int(self.tcfg["wm_batches"])):
            win = replay.sample_windows(int(self.tcfg["wm_batch"]), self.wm_window)
            if self.cfg.get("mixed_curriculum", False):
                replay_counts.scatter_add_(0, win["task_category"].flatten(), win["mask"].long().flatten())
            if measure_split:
                torch.cuda.synchronize(self.device)
                t0 = perf_counter()
            loss_w, ls, lc = self.world_loss(win, t_snaps)
            if measure_split:
                torch.cuda.synchronize(self.device)
                wm_fwd_s += perf_counter() - t0
                t1 = perf_counter()
            self.opt_wm.zero_grad(set_to_none=True)
            loss_w.backward()
            self._clip(self.wm)
            self.opt_wm.step()
            if measure_split:
                torch.cuda.synchronize(self.device)
                wm_bwd_s += perf_counter() - t1
            wm_losses.append(value(loss_w.detach()))
            wm_s_losses.append(value(ls))
            wm_c_losses.append(value(lc))

        # ---- 2) Actor BPTT ----
        start, history, ticket = self.sample_actor_starts(int(self.tcfg["pi_batch"]))
        self.wm.requires_grad_(False)
        self.critic.requires_grad_(False)
        pi_loss_val = 0.0
        pi_gn_val = 0.0
        grad_clipped = 0.0
        actor_fwd_s = actor_bwd_s = 0.0
        try:
            with torch.set_grad_enabled(actor):
                if measure_split:
                    torch.cuda.synchronize(self.device)
                    t0 = perf_counter()
                end = reference_end_tick(self.env.provider, ticket.clip)
                loss_pi, feat_det, rew_det, term_det, diag = self.imagined_rollout(
                    start, history, ticket, end, timing_split=timing if measure_split else None
                )
                if measure_split:
                    torch.cuda.synchronize(self.device)
                    actor_fwd_s = perf_counter() - t0
                pi_loss_val = value(loss_pi.detach())
                if actor:
                    before_params = [p.detach().clone() for p in self.pi.parameters()] if measure_split else None
                    if measure_split:
                        t1 = perf_counter()
                    self.opt_pi.zero_grad(set_to_none=True)
                    loss_pi.backward()
                    gn = self._clip(self.pi)
                    torch.nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
                    self.opt_pi.step()
                    if before_params is not None:
                        timing["actor_update_norm"] = value(torch.stack([
                            (p.detach()-old).square().sum() for p,old in zip(self.pi.parameters(),before_params,strict=True)
                        ]).sum().sqrt())
                    if measure_split:
                        torch.cuda.synchronize(self.device)
                        actor_bwd_s = perf_counter() - t1
                    pi_gn_val = value(gn.detach())
                    grad_clipped = (pi_gn_val > 1.0).float() if deferred else float(pi_gn_val > 1.0)
        finally:
            self.wm.requires_grad_(True)
            self.critic.requires_grad_(True)

        # ---- 3) Critic Update ----
        if measure_split:
            torch.cuda.synchronize(self.device)
            tc0 = perf_counter()
        self.update_critic_norm(feat_det)
        y = self.critic_targets(feat_det, rew_det, term_det)
        x_flat = feat_det[:-1].flatten(0, 1)
        y_flat = y.flatten()
        v_losses = []
        for _ in range(int(self.tcfg["critic_epochs"])):
            for idx in torch.randperm(len(x_flat), device=self.device).chunk(int(self.tcfg["critic_minibatches"])):
                v_loss = (self.critic(x_flat[idx]) - y_flat[idx]).square().mean()
                self.opt_critic.zero_grad(set_to_none=True)
                v_loss.backward()
                self._clip(self.critic)
                self.opt_critic.step()
                v_losses.append(value(v_loss.detach()))
        if measure_split:
            torch.cuda.synchronize(self.device)
            critic_s = perf_counter() - tc0
        else:
            critic_s = 0.0

        if deferred:
            # 日志和计数只在一轮结束时统一回传。保留原先 Python 双精度均值。
            avg = lambda xs: torch.stack(xs).double().mean()
            if self.cfg.get("command_mix"):
                timing["imagined_reward"] = rew_det.mean()
            stats = dict(wm_loss=avg(wm_losses), wm_state_loss=avg(wm_s_losses), wm_contact_loss=avg(wm_c_losses),
                         v_loss=avg(v_losses), pi_loss=pi_loss_val, pi_gradnorm=pi_gn_val, grad_clipped=grad_clipped,
                         k0_cut_ratio=(diag["effective_horizons"] == 0).float().mean())
            for key in ("cut_trigger_rate", "mean_effective_horizon", "mean_unsupported_share", "mean_bootstrap_value",
                        "first_event_ratio", "pathwise_loss", "score_loss", "score_ms"):
                if key in diag:
                    stats[key] = diag[key].detach()
            if "imagined_reward" in timing:
                stats["imagined_reward"] = timing["imagined_reward"]
            if "actor_update_norm" in timing:
                stats["actor_update_norm"] = timing["actor_update_norm"]
            counts = {}
            if "event_steps" in diag:
                bins = torch.arange(self.horizon, device=self.device)
                counts.update({f"cut_at_{k}": n for k, n in enumerate((diag["event_steps"][:, None] == bins).sum(0))})
            if self.cfg.get("mixed_curriculum", False):
                counts.update({f"wm_task_{k}": n for k, n in enumerate(replay_counts)})
            packed = stats | counts
            host = torch.stack([torch.as_tensor(v, device=self.device, dtype=torch.float64)
                                for v in packed.values()]).tolist()
            metrics = {k: int(v) if k in counts else v for k, v in zip(packed, host, strict=True)}
            metrics.setdefault("actor_update_norm", "")
            return metrics | dict(wm_fwd_ms=wm_fwd_s * 1e3, wm_bwd_ms=wm_bwd_s * 1e3,
                                  actor_fwd_ms=actor_fwd_s * 1e3, actor_bwd_ms=actor_bwd_s * 1e3,
                                  critic_ms=critic_s * 1e3, terrain_query_ms=timing.get("terrain_query_s", 0.) * 1e3)

        return {
            "wm_loss": float(np.mean(wm_losses)),
            "wm_state_loss": float(np.mean(wm_s_losses)),
            "wm_contact_loss": float(np.mean(wm_c_losses)),
            "pi_loss": pi_loss_val,
            "v_loss": float(np.mean(v_losses)),
            "pi_gradnorm": pi_gn_val,
            "grad_clipped": grad_clipped,
            "cut_trigger_rate": float(diag["cut_trigger_rate"].detach()),
            "mean_effective_horizon": float(diag["mean_effective_horizon"].detach()),
            "k0_cut_ratio": float((diag["effective_horizons"] == 0).float().mean()),
            "actor_update_norm": timing.get("actor_update_norm", ""),
            "mean_unsupported_share": float(diag["mean_unsupported_share"].detach()),
            "mean_bootstrap_value": float(diag["mean_bootstrap_value"].detach()),
            "wm_fwd_ms": wm_fwd_s * 1e3,
            "wm_bwd_ms": wm_bwd_s * 1e3,
            "actor_fwd_ms": actor_fwd_s * 1e3,
            "actor_bwd_ms": actor_bwd_s * 1e3,
            "critic_ms": critic_s * 1e3,
            "terrain_query_ms": timing.get("terrain_query_s", 0.0) * 1e3,
            **{k: float(diag[k].detach()) for k in ("first_event_ratio", "pathwise_loss", "score_loss", "score_ms") if k in diag},
            **({f"cut_at_{k}": int((diag["event_steps"] == k).sum()) for k in range(self.horizon)} if "event_steps" in diag else {}),
            **{f"wm_task_{k}": int(n) for k, n in enumerate(replay_counts.tolist()) if self.cfg.get("mixed_curriculum", False)},
        }


# =============================================================================
# 2. Stage 1: Preflight（Phase 0 + Phase 4 + Phase 6 A/B/C 分项基准）
# =============================================================================

def _load_task_source(device: str):
    """加载 Roban 任务契约与参考 motion（兼容容器 M77_TASK_CONTRACT 挂载）。"""
    contract_path = Path(os.environ.get("M77_TASK_CONTRACT", str(PROJECT / "outputs/m7_7/deployment/roban_task_contract.pt")))
    return m73_source(device, m77_config(), checkpoint=contract_path)


def run_preflight(out_dir: Path, device: str, *, batches: tuple[int, ...] = (32, 128, 256, 512),
                  fair=False, physical_gpu=None):
    cfg_a, m82_cfg = load_m83_cfg("A_dense")
    dev = torch.device(device)
    torch.cuda.init()
    _ = torch.empty(1, device=dev)

    # 1) Phase 0 基础设施与 BPTT 地形保护专项验证
    infra = run_infrastructure_validation(out_dir, cfg_a, m82_cfg, device=device)
    # 2) Phase 4 Contact-event Gradient Cut 12 项梯度单测
    grad_res = run_gradient_cut_unit_tests(out_dir, device=device)
    # 3) Phase 1/2 Actor 无地形审计与 A/B WM 参数量审计
    _, pars, motion, original = _load_task_source(device)
    actor0, critic0, actor_audit = load_shared_actor_and_critic(cfg_a, original, pars, dev)
    wm_a0, wm_b0 = fair_init_ab_world_models(int(cfg_a["seed"]), dev)
    arch_summary = {
        "actor": actor_audit,
        "critic": {"in_dim": int(critic0.norm.mean.numel()), "num_params": sum(p.numel() for p in critic0.parameters())},
        "wm_A_dense": wm_a0.param_summary(),
        "wm_B_C_sparse": wm_b0.param_summary(),
    }
    (out_dir / "preflight").mkdir(parents=True, exist_ok=True)
    (out_dir / "preflight/architecture_audit.json").write_text(json.dumps(arch_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del actor0, critic0, wm_a0, wm_b0
    torch.cuda.empty_cache()

    # 4) Phase 6 A/B/C 分批全链路前向/反向耗时与显存基准（同 batch 内复用同一 Newton 环境保证严格配对）
    bench_rows: list[dict[str, Any]] = []
    for batch in batches:
        env = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            base_cfg, _ = load_m83_cfg("A_dense")
            if not fair:
                base_cfg["training"]["buffer_steps"] = 64
            env = CylinderTrainingEnv(batch, base_cfg, m82_cfg, original, motion, pars, device=device, seed=183)
            actor_fill, _, _ = load_shared_actor_and_critic(base_cfg, original, pars, dev)
            for _ in range(24):
                env.step(actor_fill, action_noise=0.05)
            del actor_fill

            for group in ("A_dense", "B_sparse", "C_sparse_cut"):
                g_cfg, _ = load_m83_cfg(group)
                g_cfg["training"]["buffer_steps"] = base_cfg["training"]["buffer_steps"]
                if not fair:
                    g_cfg["training"]["wm_batch"] = min(256, max(32, batch))
                    g_cfg["training"]["pi_batch"] = min(256, max(32, batch))
                    g_cfg["training"]["wm_batches"] = 2
                torch.cuda.reset_peak_memory_stats(dev)
                actor, critic, _ = load_shared_actor_and_critic(g_cfg, original, pars, dev)
                wm_a, wm_b = fair_init_ab_world_models(183, dev)
                wm = wm_a if group == "A_dense" else wm_b
                del wm_a, wm_b
                learner = M83Learner(env, actor, wm, critic, g_cfg)

                for _ in range(2):
                    learner.update(actor=True, measure_split=False)

                mon = GpuMonitor(interval_s=0.2, device_index=physical_gpu)
                mon.start()
                torch.cuda.synchronize(dev)
                n_rep = 5
                roll_ms, upd_list, roll_parts = [], [], {}
                valid_before = env.valid_transitions
                t_wall0 = perf_counter()
                for _ in range(n_rep):
                    t_r0 = perf_counter()
                    for _ in range(2):
                        env.step(actor, action_noise=0.05, timing=roll_parts)
                    torch.cuda.synchronize(dev)
                    roll_ms.append((perf_counter() - t_r0) * 1e3)
                    upd_list.append(learner.update(actor=True, measure_split=True))
                torch.cuda.synchronize(dev)
                wall_s = perf_counter() - t_wall0
                mon.stop()
                g_stat = mon.summary()
                peak_mib = max(g_stat["gpu_vram_peak_mib"], torch.cuda.max_memory_allocated(dev) / 2**20)
                valid_tps = (env.valid_transitions - valid_before) / max(wall_s, 1e-6)

                row = {
                    "batch": batch,
                    "group": group,
                    "status": "OK",
                    "rollout_2steps_ms": round(float(np.mean(roll_ms)), 2),
                    "terrain_query_ms": round(float(np.mean([u["terrain_query_ms"] for u in upd_list])), 2),
                    "wm_fwd_ms": round(float(np.mean([u["wm_fwd_ms"] for u in upd_list])), 2),
                    "wm_bwd_ms": round(float(np.mean([u["wm_bwd_ms"] for u in upd_list])), 2),
                    "actor_bptt_fwd_ms": round(float(np.mean([u["actor_fwd_ms"] for u in upd_list])), 2),
                    "actor_bptt_bwd_ms": round(float(np.mean([u["actor_bwd_ms"] for u in upd_list])), 2),
                    "critic_ms": round(float(np.mean([u["critic_ms"] for u in upd_list])), 2),
                    "total_iter_ms": round(wall_s * 1e3 / n_rep, 2),
                    "valid_tps": round(valid_tps, 1),
                    "gpu_util_pct": round(g_stat["gpu_util_avg_pct"], 1),
                    "peak_vram_mib": round(peak_mib, 1),
                    "cut_trigger_rate": round(float(np.mean([u["cut_trigger_rate"] for u in upd_list])), 4),
                    "mean_eff_horizon": round(float(np.mean([u["mean_effective_horizon"] for u in upd_list])), 2),
                    **{name+"_ms": round(1e3*value/(2*n_rep),2) for name,value in roll_parts.items()},
                }
                bench_rows.append(row)
                print(
                    f"  [PREFLIGHT B{batch} {group}] total={row['total_iter_ms']}ms | roll={row['rollout_2steps_ms']}ms | "
                    f"wm={row['wm_fwd_ms']}+{row['wm_bwd_ms']}ms | bptt={row['actor_bptt_fwd_ms']}+{row['actor_bptt_bwd_ms']}ms | "
                    f"VRAM={row['peak_vram_mib']:.0f}MiB",
                    flush=True,
                )
                del learner, actor, critic, wm
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  [PREFLIGHT B{batch}] 设备显存不足", flush=True)
            for group in ("A_dense", "B_sparse", "C_sparse_cut"):
                if not any(r["batch"] == batch and r["group"] == group for r in bench_rows):
                    bench_rows.append({"batch": batch, "group": group, "status": "OOM"})
        finally:
            if env is not None:
                env.close()
                del env
            torch.cuda.empty_cache()

    write_csv(out_dir / "preflight/preflight_benchmark.csv", bench_rows)
    if not fair:
        write_csv(out_dir / "benchmarks/abc_timing_breakdown.csv", bench_rows)
    print(f"[PREFLIGHT DONE] infra={infra['passed']} | grad_tests={grad_res['passed_tests']}/{grad_res['total_tests']} | rows={len(bench_rows)}", flush=True)


# =============================================================================
# 3. Stage 2: Phase 3 公共 Newton 数据采集与 A/B World Model 公平专项预训练
# =============================================================================

@torch.no_grad()
def _collect_shared_wm_dataset(cfg: dict[str, Any], m82_cfg: dict[str, Any], original, motion, pars, device: str):
    """在统一 Goal-first 圆柱环境中采集 A/B 共用的真实 Newton 轨迹数据集（按 Episode 划分 Train/Val）。"""
    wp = cfg["wm_pretrain"]
    n_envs = int(wp["collect_envs"])
    n_steps = int(wp["collect_steps"])
    seed = int(cfg["seed"])

    # 使用 40 步保护期确保 32 步开环预测评估窗口内零柱子提前回收
    cfg_col = json.loads(json.dumps(cfg))
    cfg_col["training"]["buffer_steps"] = n_steps + 8
    env = CylinderTrainingEnv(
        n_envs, cfg_col, m82_cfg, original, motion, pars,
        device=device, seed=seed, max_episode_steps=n_steps,
        bptt_protect_steps=int(cfg["cylinder_pool"]["eval32_protect_steps"]),
    )
    # 强迫混合覆盖 Stage 1/2/3 多工况（含升降、交替、随机高度、转向、窄柱）+ 探索噪声制造正常/异常接触
    actor, _, _ = load_shared_actor_and_critic(cfg, original, pars, device)
    actor.eval()

    print(f"[WM PRETRAIN] 开始采集公共真实 Newton 数据集 ({n_envs} envs × {n_steps} steps)...", flush=True)
    t0 = perf_counter()
    # 分段重建地形。固定采集课程，避免 step 内的训练进度覆盖指定阶段。
    env.curriculum.update_stage = lambda _: env.curriculum.stage
    original_sample = env.curriculum.sample_spec
    stages = {i*n_steps//4: i for i in range(4)}
    for step_i in range(n_steps):
        if step_i in stages:
            stage = stages[step_i]
            env.curriculum.stage = max(1, stage)
            env.curriculum.sample_spec = original_sample if stage else lambda *a, **kw: None
            env.reset_envs(env.pmg.generator.envs)
        noise = 0.04 if (step_i % 3 == 0) else 0.14
        env.step(actor, action_noise=noise, record_replay=True, allow_dynamic_replan=True)
        if (step_i + 1) % 80 == 0:
            print(
                f"  [COLLECT {step_i+1}/{n_steps}] wall={perf_counter()-t0:.1f}s | valid={env.valid_transitions} | "
                f"falls={env.reason_counts['POLICY_FALL']} ref_faults={env.reason_counts['REFERENCE_FAULT']}",
                flush=True,
            )

    # 提取按环境划分的 Train / Val（严格按独立环境+Episode 隔离，零相邻 Transition 泄漏）
    n_val_envs = max(4, int(round(n_envs * float(wp["val_episode_fraction"]))))
    train_env_ids = torch.arange(0, n_envs - n_val_envs, device=env.device, dtype=torch.long)
    val_env_ids = torch.arange(n_envs - n_val_envs, n_envs, device=env.device, dtype=torch.long)
    print(
        f"[COLLECT DONE] wall={perf_counter()-t0:.1f}s | train_envs={len(train_env_ids)} val_envs={len(val_env_ids)} | "
        f"falls={env.reason_counts['POLICY_FALL']} | active_contact_ratio={float(env.replay.data['contact_t1'][:n_steps].mean()):.3f}",
        flush=True,
    )
    return env, train_env_ids, val_env_ids


def _sample_split_windows(env: CylinderTrainingEnv, env_pool: torch.Tensor, batch_size: int, k: int, gen: torch.Generator):
    """仅从指定环境集合（Train 或 Val）中采样连续无跨 Episode 的 k 步窗口。"""
    rep = env.replay
    max_t = rep.size - k + 1
    idx_e = torch.randint(0, len(env_pool), (batch_size,), generator=gen, device=env.device)
    envs = env_pool[idx_e]
    t0 = torch.randint(0, max_t, (batch_size,), generator=gen, device=env.device)
    rows = rep._row(t0[:, None] + torch.arange(k, device=env.device)[None, :])
    e2 = envs[:, None].expand_as(rows)

    ep = rep.data["episode"][rows, e2]
    ticks = rep.data["ep_step"][rows, e2]
    done = rep.data["done"][rows, e2]
    valid_row = ticks >= 0
    cont = valid_row[:, :1] & (ticks[:, 0:1] >= 0)
    step_ok = valid_row[:, 1:] & (~done[:, :-1]) & (ticks[:, 1:] == ticks[:, :-1] + 1) & (ep[:, 1:] == ep[:, :-1]) & (ticks[:, 1:] >= 0)
    mask = torch.cumprod(torch.cat((cont.float(), step_ok.float()), dim=-1), dim=-1)
    valid = mask.bool()

    out = {
        "s": rep.data["s"][rows, e2],
        "s1": torch.where(valid[..., None], rep.data["s1"][rows, e2], rep.data["s1"][rows, e2][:, :1]),
        "a_exec": torch.where(valid[..., None], rep.data["a_exec"][rows, e2], rep.data["a_exec"][rows, e2][:, :1]),
        "xi": torch.where(valid[..., None], rep.data["xi"][rows, e2], rep.data["xi"][rows, e2][:, :1]),
        "contact_t": torch.where(valid[..., None], rep.data["contact_t"][rows, e2], torch.zeros_like(rep.data["contact_t"][rows, e2])),
        "contact_t1": torch.where(valid[..., None], rep.data["contact_t1"][rows, e2], torch.zeros_like(rep.data["contact_t1"][rows, e2])),
        "side_force": rep.data["side_force"][rows, e2],
        "floor_force": rep.data["floor_force"][rows, e2],
        "snap_row": rep.data["snap_row"][rows, e2],
        "env_id": envs,
        "mask": mask,
    }
    return out


@torch.no_grad()
def _evaluate_wm_horizons(
    wm,
    wm_type: str,
    env: CylinderTrainingEnv,
    val_env_ids: torch.Tensor,
    horizons: list[int],
    *,
    num_windows: int = 128,
    save_rollout: bool = False,
    fixed_windows=None,
    terrain=None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray] | None]:
    """在独立验证集上执行 1/4/8/16/32 步纯开环预测评估（每步基于预测状态重查不可变历史地形），含正常 vs 异常接触分层误差。"""
    wm.eval()
    max_h = max(horizons)
    w = validation_windows(env, val_env_ids, horizons, num_windows) if fixed_windows is None else fixed_windows
    B = len(w["env_id"])
    if not B:
        return [dict(wm_type=wm_type, horizon=h, val_windows=0, actual_predicted_steps="") for h in horizons], {}, None

    def terrain_at(k):
        if terrain is not None:
            return terrain[k]
        # 历史现场每个转移使用当步地形。无效后缀不进入统计，查询最后合法地形以避免越界。
        offset = torch.minimum(w["lengths"] - 1, torch.full_like(w["lengths"], k)).clamp_min(0)
        return env.terrain_snapshots.terrain_at((w["snap_row"] + offset) % env.terrain_snapshots.T, w["env_id"])
    s_pred = unflatten_state(w["s"][:, 0])

    # 逐帧记录预测状态、真实状态、接触概率与异常接触掩码
    root_p_err_sq, root_r_err_sq, q_err_sq, qd_err_sq = [], [], [], []
    foot_p_err_sq, foot_r_err_sq, clear_err_sq, state_norm_sq = [], [], [], []
    c_prob_seq, c_true_seq, abn_mask_seq = [], [], []
    pred_track = {"root_pos": [], "root_quat": [], "joint_pos": [], "foot_pos": [], "c_prob": []}
    gt_track = {"root_pos": [], "root_quat": [], "joint_pos": [], "foot_pos": [], "c_true": []}

    std = torch.maximum(wm.out_norm.std(), state_error_floor(env.device))
    t_q_ms = 0.0
    for k in range(max_h):
        terr = terrain_at(k)
        tq0 = perf_counter()
        fp_p, fr_p, _, _ = env.terrain_reward.foot_state(s_pred)
        if wm_type == "dense":
            t_in = terr.query_dense_grid((s_pred[0], s_pred[1]), surrogate_grad=False)
        else:
            t_in = terr.query_sparse_grid((s_pred[0], s_pred[1]), (fp_p, fr_p), pose_source="predicted", surrogate_grad=False).features
        if env.device.type == "cuda":
            torch.cuda.synchronize(env.device)
        t_q_ms += (perf_counter() - tq0) * 1e3

        s_pred, c_logits = wm.step_with_contact(s_pred, w["a_exec"][:, k], normalize_xi(w["xi"][:, k]), t_in)
        c_prob = torch.sigmoid(c_logits)
        s_gt = unflatten_state(w["s1"][:, k])

        # 计算足部运动学与精确三维地形净空误差
        fp_pred, fr_pred, _, _ = env.terrain_reward.foot_state(s_pred)
        fp_gt, fr_gt, _, _ = env.terrain_reward.foot_state(s_gt)
        sp_gt = terr.query_sparse_grid((s_gt[0], s_gt[1]), (fp_gt, fr_gt), pose_source="actual", surrogate_grad=False)
        sp_pr = terr.query_sparse_grid((s_pred[0], s_pred[1]), (fp_pred, fr_pred), pose_source="predicted", surrogate_grad=False)

        # 异常接触定义：部分支撑悬空（unsupported_share > 0.2 且有接触）、侧壁碰撞或安全底面接触
        abn = (
            ((w["contact_t1"][:, k] > 0.5) & (sp_gt.unsupported_share > 0.20)).any(dim=-1)
            | (w["side_force"][:, k] > 10.0).any(dim=-1)
            | (w["floor_force"][:, k] > 10.0).any(dim=-1)
        )

        root_p_err_sq.append((s_pred[0] - s_gt[0]).square().sum(dim=-1))
        root_r_err_sq.append(rot_angle_sq(s_pred[1], s_gt[1]))
        q_err_sq.append((s_pred[4] - s_gt[4]).square().mean(dim=-1))
        qd_err_sq.append((s_pred[5] - s_gt[5]).square().mean(dim=-1))
        foot_p_err_sq.append((fp_pred - fp_gt).square().sum(dim=-1).mean(dim=-1))
        foot_r_err_sq.append(rot_angle_sq(fr_pred, fr_gt).mean(dim=-1))
        clear_err_sq.append((sp_pr.foot_clearance - sp_gt.foot_clearance).square().mean(dim=-1))
        state_norm_sq.append((wm.state_error(s_pred, s_gt) / std).square().mean(dim=-1))
        c_prob_seq.append(c_prob)
        c_true_seq.append(w["contact_t1"][:, k])
        abn_mask_seq.append(abn)

        if save_rollout:
            pred_track["root_pos"].append(s_pred[0][:2].cpu().numpy())
            pred_track["root_quat"].append(mat_to_quat(s_pred[1][:2]).cpu().numpy())
            pred_track["joint_pos"].append(s_pred[4][:2].cpu().numpy())
            pred_track["foot_pos"].append(fp_pred[:2].cpu().numpy())
            pred_track["c_prob"].append(c_prob[:2].cpu().numpy())
            gt_track["root_pos"].append(s_gt[0][:2].cpu().numpy())
            gt_track["root_quat"].append(mat_to_quat(s_gt[1][:2]).cpu().numpy())
            gt_track["joint_pos"].append(s_gt[4][:2].cpu().numpy())
            gt_track["foot_pos"].append(fp_gt[:2].cpu().numpy())
            gt_track["c_true"].append(w["contact_t1"][:2, k].cpu().numpy())

    errs = {key: torch.stack(values)*scale**2 for key, values, scale in (
        ("root_pos_rmse_mm", root_p_err_sq, 1000.), ("root_ori_rmse_deg", root_r_err_sq, 180/math.pi),
        ("joint_pos_rmse_rad", q_err_sq, 1.), ("joint_vel_rmse_rad_s", qd_err_sq, 1.),
        ("foot_pos_rmse_mm", foot_p_err_sq, 1000.), ("foot_ori_rmse_deg", foot_r_err_sq, 180/math.pi),
        ("foot_clear_rmse_mm", clear_err_sq, 1000.), ("state_norm_rmse", state_norm_sq, 1.))}
    horizon_rows = [
        dict(wm_type=wm_type, **summarize_horizon(
            h, w["lengths"], errs, torch.stack(c_prob_seq), torch.stack(c_true_seq), w["contact_t"][:, 0],
            torch.stack(abn_mask_seq), w["term"].T, w["timeout"].T))
        for h in horizons
    ]
    rollout_dump = None
    if save_rollout:
        terr = terrain_at(0)
        rollout_dump = {
            **{f"pred_{k}": np.stack(v, axis=0) for k, v in pred_track.items()},
            **{f"gt_{k}": np.stack(v, axis=0) for k, v in gt_track.items()},
            "cyl_cx": terr.source.center_x[:2].cpu().numpy(),
            "cyl_cy": terr.source.center_y[:2].cpu().numpy(),
            "cyl_tz": terr.source.top_z[:2].cpu().numpy(),
            "cyl_bz": terr.source.bottom_z[:2].cpu().numpy(),
            "cyl_r": terr.source.radius[:2].cpu().numpy(),
            "cyl_act": terr.source.active[:2].cpu().numpy(),
        }
    return horizon_rows, {"query_ms_per_step": round(t_q_ms / max_h, 3)}, rollout_dump


def run_wm_pretraining(out_dir: Path, device: str, *, updates_override: int | None = None):
    """Phase 3：采集公共 Newton 数据集，对 A (Dense) 与 B (Sparse) 公平等预算预训练并输出 1/4/8/16/32 步评估。"""
    cfg_a, m82_cfg = load_m83_cfg("A_dense")
    wp = cfg_a["wm_pretrain"]
    updates = int(updates_override or wp["updates"])
    wm_win = int(wp["wm_window"])
    batch_size = int(wp["batch_size"])
    lam_c = float(cfg_a["contact_head"]["lambda_contact"])
    lr = float(wp["lr"])
    dev = torch.device(device)

    _, pars, motion, original = _load_task_source(device)
    env, train_envs, val_envs = _collect_shared_wm_dataset(cfg_a, m82_cfg, original, motion, pars, device)

    try:
        pre_dir = out_dir / "wm_pretraining"
        pre_dir.mkdir(parents=True, exist_ok=True)
        write_csv(pre_dir / "replay_coverage.csv",
                  [dict(split=split, **replay_coverage(env, ids))
                   for split, ids in (("train", train_envs), ("validation", val_envs))])
        # 1) 公平初始化 A/B，并在同一训练集上预先拟合各自的物理/稀疏输入归一化与共享目标归一化
        wm_a, wm_b = fair_init_ab_world_models(int(cfg_a["seed"]), dev)
        gen_norm = torch.Generator(device=dev).manual_seed(int(cfg_a["seed"]) + 11)
        with torch.no_grad():
            for _ in range(32):
                w_n = _sample_split_windows(env, train_envs, batch_size, 1, gen_norm)
                valid = w_n["mask"][:, 0].bool()
                s0 = unflatten_state(w_n["s"][valid, 0])
                s1 = unflatten_state(w_n["s1"][valid, 0])
                a0 = w_n["a_exec"][valid, 0]
                xi0 = normalize_xi(w_n["xi"][valid, 0])
                phys0 = wm_a.physical_inputs(s0, a0, xi0)
                tgt0 = wm_a.targets(s0, s1)
                wm_a.in_norm.update(phys0)
                wm_a.out_norm.update(tgt0)
                wm_b.in_norm.update(phys0)
                wm_b.out_norm.update(tgt0)

        # 2) 使用完全相同的采样序列与训练预算分别训练 A (Dense) 与 B (Sparse)
        summary_rows: list[dict[str, Any]] = []
        horizon_all: list[dict[str, Any]] = []
        rollout_dumps: dict[str, dict[str, np.ndarray]] = {}

        for name, wm, wm_type in (("A_dense", wm_a, "dense"), ("B_sparse", wm_b, "sparse")):
            print(f"[WM PRETRAIN] 开始训练 {name} ({updates} updates, batch={batch_size}, window={wm_win})...", flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            opt = torch.optim.Adam(wm.parameters(), lr=lr, fused=True)
            std = torch.maximum(wm.out_norm.std(), state_error_floor(dev))
            # 严格固定相同随机种子，确保 A/B 看到逐批完全一致的训练样本顺序！
            gen_tr = torch.Generator(device=dev).manual_seed(int(cfg_a["seed"]) + 777)

            t_all0 = perf_counter()
            fwd_ms_sum = bwd_ms_sum = q_ms_sum = 0.0
            last_s = last_c = 0.0
            for u in range(updates):
                win = _sample_split_windows(env, train_envs, batch_size, wm_win, gen_tr)
                terr = env.terrain_snapshots.terrain_at(win["snap_row"][:, 0], win["env_id"])
                s = unflatten_state(win["s"][:, 0])

                torch.cuda.synchronize(dev)
                tf0 = perf_counter()
                s_losses, c_losses = [], []
                for k in range(wm_win):
                    tq0 = perf_counter()
                    if wm_type == "dense":
                        t_in = terr.query_dense_grid((s[0], s[1]), surrogate_grad=True)
                    else:
                        fp_k, fr_k, _, _ = env.terrain_reward.foot_state(s)
                        t_in = terr.query_sparse_grid((s[0], s[1]), (fp_k, fr_k), pose_source="predicted", surrogate_grad=True).features
                    q_ms_sum += (perf_counter() - tq0) * 1e3

                    s, c_logits = wm.step_with_contact(s, win["a_exec"][:, k], normalize_xi(win["xi"][:, k]), t_in)
                    err = wm.state_error(s, unflatten_state(win["s1"][:, k])) / std
                    s_losses.append(err.square().mean(dim=-1))
                    c_losses.append(F.binary_cross_entropy_with_logits(c_logits, win["contact_t1"][:, k], reduction="none").mean(dim=-1))

                denom = win["mask"].sum().clamp_min(1.0)
                ls = (torch.stack(s_losses, 1) * win["mask"]).sum() / denom
                lc = (torch.stack(c_losses, 1) * win["mask"]).sum() / denom
                loss = ls + lam_c * lc
                torch.cuda.synchronize(dev)
                fwd_ms_sum += (perf_counter() - tf0) * 1e3

                tb0 = perf_counter()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                opt.step()
                torch.cuda.synchronize(dev)
                bwd_ms_sum += (perf_counter() - tb0) * 1e3
                last_s, last_c = float(ls.detach()), float(lc.detach())

                if (u + 1) % max(100, updates // 4) == 0:
                    print(
                        f"  [{name} {u+1}/{updates}] state_loss={last_s:.4f} contact_bce={last_c:.4f} | "
                        f"wall={perf_counter()-t_all0:.1f}s",
                        flush=True,
                    )

            train_wall_s = perf_counter() - t_all0
            peak_mib = torch.cuda.max_memory_allocated(dev) / 2**20
            ckpt_path = pre_dir / (f"wm_a_dense.pt" if wm_type == "dense" else "wm_b_sparse.pt")
            torch.save({"wm": wm.state_dict(), "wm_type": wm_type, "updates": updates, "seed": int(cfg_a["seed"]),
                        "physics_clock": "8x2.5ms"}, ckpt_path)

            h_rows, q_eval, dump = _evaluate_wm_horizons(
                wm, wm_type, env, val_envs, list(wp["eval_horizons"]), num_windows=96, save_rollout=True
            )
            horizon_all.extend(h_rows)
            rollout_dumps[name] = dump
            h16 = next(r for r in h_rows if r["horizon"] == 16)
            h32 = next(r for r in h_rows if r["horizon"] == 32)
            summary_rows.append({
                "group": name,
                "wm_type": wm_type,
                "total_params": wm.param_summary()["total_params"],
                "updates": updates,
                "train_wall_s": round(train_wall_s, 2),
                "update_ms": round(train_wall_s * 1e3 / updates, 2),
                "query_ms_per_update": round(q_ms_sum / updates, 2),
                "fwd_ms_per_update": round(fwd_ms_sum / updates, 2),
                "bwd_ms_per_update": round(bwd_ms_sum / updates, 2),
                "peak_vram_mib": round(peak_mib, 1),
                "final_state_loss": round(last_s, 4),
                "final_contact_bce": round(last_c, 4),
                "h16_root_pos_mm": h16["root_pos_rmse_mm"],
                "h16_foot_pos_mm": h16["foot_pos_rmse_mm"],
                "h16_contact_f1": h16["contact_f1"],
                "h16_td_err_ms": h16["td_timing_err_ms"],
                "h32_foot_pos_mm": h32["foot_pos_rmse_mm"],
                "h32_contact_f1": h32["contact_f1"],
            })
            print(f"[WM EVAL {name}] h16_foot={h16['foot_pos_rmse_mm']}mm F1={h16['contact_f1']} | h32_foot={h32['foot_pos_rmse_mm']}mm | upd={train_wall_s*1e3/updates:.2f}ms", flush=True)

        write_csv(pre_dir / "wm_ab_comparison.csv", summary_rows)
        write_csv(pre_dir / "wm_horizon_rmse.csv", horizon_all)
        # 仅保留紧致评估轨迹供 GT vs WM 可视化视频使用（渲染后自动清理）
        np.savez_compressed(
            pre_dir / "wm_eval_rollout.npz",
            **{f"{g}/{k}": v for g, d in rollout_dumps.items() for k, v in d.items()},
        )
    finally:
        env.close()


# =============================================================================
# 4. Stage 3: Phase 7 A/B/C 配对联合强化学习训练
# =============================================================================

def run_joint_training(
    out_dir: Path,
    device: str,
    *,
    groups: list[str],
    num_envs_override: int | None = None,
    iters_override: int | None = None,
    seed_override: int | None = None,
):
    """按严格配对条件运行 A/B/C 联合强化学习（相同 Actor/Critic 初始权重、相同课程与预算、C 继承 B 的 WM）。"""
    _, pars, motion, original = _load_task_source(device)
    dev = torch.device(device)
    pre_dir = out_dir / "wm_pretraining"

    for group in groups:
        cfg, m82_cfg = load_m83_cfg(group)
        if num_envs_override is not None:
            cfg["training"]["num_envs"] = int(num_envs_override)
        if seed_override is not None:
            cfg["seed"] = int(seed_override)
        seed = int(cfg["seed"])
        num_envs = int(cfg["training"]["num_envs"])
        total_iters = int(iters_override or cfg["training"]["local_joint_iters"])

        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        print(f"[TRAIN {group}] 启动配对联合 RL | envs={num_envs} iters={total_iters} seed={seed} cut={cfg['gradient_cut']}", flush=True)
        env = CylinderTrainingEnv(num_envs, cfg, m82_cfg, original, motion, pars, device=device, seed=seed)
        actor, critic, _ = load_shared_actor_and_critic(cfg, original, pars, dev)
        wm_a, wm_b = fair_init_ab_world_models(seed, dev)
        wm = wm_a if group == "A_dense" else wm_b
        del wm_a, wm_b

        # 加载等预算预训练 WM checkpoint（C 严格继承与 B 相同的预训练 Sparse WM）
        wm_ckpt = pre_dir / ("wm_a_dense.pt" if group == "A_dense" else "wm_b_sparse.pt")
        if wm_ckpt.is_file():
            wm.load_state_dict(torch.load(wm_ckpt, map_location=dev, weights_only=False)["wm"], strict=True)
            print(f"  [TRAIN {group}] 已加载预训练 WM: {wm_ckpt.name}", flush=True)
        else:
            print(f"  [TRAIN {group}] 警告：未找到 {wm_ckpt}，使用公平随机初始化", flush=True)

        learner = M83Learner(env, actor, wm, critic, cfg)
        t_dir = out_dir / "training" / group
        t_dir.mkdir(parents=True, exist_ok=True)

        # Warmup 采集初始 Replay
        warmup_steps = int(cfg["training"]["warmup_steps"])
        explore_noise = float(cfg["training"]["action_noise_explore"])
        for _ in range(warmup_steps):
            env.step(actor, action_noise=explore_noise, record_replay=True)

        unit = float(cfg["training"]["utd_reference_envs"]) / float(cfg["training"]["utd"]) / num_envs
        metrics_rows: list[dict[str, Any]] = []
        t0 = perf_counter()
        mon = GpuMonitor(interval_s=0.5)
        mon.start()

        try:
            for it in range(1, total_iters + 1):
                learner.set_lr(it - 1)
                n_col = max(1, round(it * unit) - round((it - 1) * unit))
                step_rews = []
                falls_it = 0
                ref_faults_it = 0
                for _ in range(n_col):
                    st_info = env.step(actor, action_noise=explore_noise, record_replay=True)
                    step_rews.append(st_info["mean_reward"])
                    falls_it += st_info["n_fall"]
                    ref_faults_it += st_info["n_ref_fault"]

                upd = learner.update(actor=True, measure_split=False)
                wall_s = perf_counter() - t0
                peak_mib = torch.cuda.max_memory_allocated(dev) / 2**20
                row = {
                    "iter": it,
                    "group": group,
                    "seed": seed,
                    "valid_transitions": env.valid_transitions,
                    "wall_s": round(wall_s, 2),
                    "curriculum_stage": env.curriculum.stage,
                    "mean_reward": round(float(np.mean(step_rews)), 5),
                    "wm_loss": round(upd["wm_loss"], 5),
                    "wm_state_loss": round(upd["wm_state_loss"], 5),
                    "wm_contact_loss": round(upd["wm_contact_loss"], 5),
                    "pi_loss": round(upd["pi_loss"], 5),
                    "v_loss": round(upd["v_loss"], 5),
                    "pi_gradnorm": round(upd["pi_gradnorm"], 4),
                    "grad_clipped": int(upd["grad_clipped"]),
                    "cut_trigger_rate": round(upd["cut_trigger_rate"], 4),
                    "mean_effective_horizon": round(upd["mean_effective_horizon"], 2),
                    "mean_unsupported_share": round(upd["mean_unsupported_share"], 4),
                    "mean_bootstrap_value": round(upd["mean_bootstrap_value"], 4),
                    "falls_in_iter": falls_it,
                    "total_policy_falls": env.reason_counts["POLICY_FALL"],
                    "total_ref_faults": env.reason_counts["REFERENCE_FAULT"],
                    "total_time_limits": env.reason_counts["TIME_LIMIT"],
                    "vram_peak_mib": round(peak_mib, 1),
                }
                metrics_rows.append(row)
                if it % max(20, total_iters // 8) == 0 or it == total_iters:
                    print(
                        f"  [{group} {it}/{total_iters}] trans={env.valid_transitions} stg={env.curriculum.stage} | "
                        f"rew={row['mean_reward']:.4f} wm={row['wm_loss']:.4f} gn={row['pi_gradnorm']:.3f} | "
                        f"cut={row['cut_trigger_rate']:.2f} H_eff={row['mean_effective_horizon']:.1f} | "
                        f"falls={env.reason_counts['POLICY_FALL']} wall={wall_s:.1f}s",
                        flush=True,
                    )
        finally:
            mon.stop()
            g_stat = mon.summary()
            write_csv(t_dir / "metrics.csv", metrics_rows)
            torch.save(
                {
                    "group": group,
                    "seed": seed,
                    "iters": len(metrics_rows),
                    "valid_transitions": env.valid_transitions,
                    "wall_s": round(perf_counter() - t0, 2),
                    "gpu_util_avg_pct": round(g_stat["gpu_util_avg_pct"], 1),
                    "vram_peak_mib": round(max(g_stat["gpu_vram_peak_mib"], torch.cuda.max_memory_allocated(dev) / 2**20), 1),
                    "curriculum_actual": env.curriculum.summary(),
                    "protection_metrics": env.pmg.pool.protection_metrics(env.pmg.generator.ring.head),
                    "pi": actor.state_dict(),
                    "wm": wm.state_dict(),
                    "critic": critic.state_dict(),
                },
                t_dir / "final_checkpoint.pt",
            )
            env.close()
            del env, learner, actor, critic, wm
            torch.cuda.empty_cache()


# =============================================================================
# 5. Stage 4: Phase 8 独立 7 场景 Holdout 评估与媒体生成
# =============================================================================

def run_evaluation_and_media(out_dir: Path, device: str, *, render_media: bool = True):
    """在完全独立的 7 场景 Holdout 圆柱测试集上评估 A/B/C（含初始基线对照），并渲染全部视频与图表。"""
    cfg_a, m82_cfg = load_m83_cfg("A_dense")
    _, pars, motion, original = _load_task_source(device)
    dev = torch.device(device)

    actors: dict[str, torch.nn.Module] = {}
    init_actor, _, _ = load_shared_actor_and_critic(cfg_a, original, pars, dev)
    actors["Init_M76_NoTerrain"] = init_actor

    for group in ("A_dense", "B_sparse", "C_sparse_cut"):
        ckpt_p = out_dir / "training" / group / "final_checkpoint.pt"
        if ckpt_p.is_file():
            ck = torch.load(ckpt_p, map_location=dev, weights_only=False)
            print(
                f"  [CKPT {group}] iters={ck.get('iters')} trans={ck.get('valid_transitions')} wall={ck.get('wall_s')}s "
                f"gpu_util={ck.get('gpu_util_avg_pct')}% vram={ck.get('vram_peak_mib')}MiB | "
                f"curriculum={ck.get('curriculum_actual')} | pool={ck.get('protection_metrics')}",
                flush=True,
            )
            a, _, _ = load_shared_actor_and_critic(cfg_a, original, pars, dev)
            a.load_state_dict(ck["pi"], strict=True)
            actors[group] = a

    print(f"[EVAL] 在 7 组未参与训练的 Holdout 圆柱场景上评估 {list(actors.keys())}...", flush=True)
    eval_rows, media_tracks = run_holdout_evaluation(
        actors, cfg_a, m82_cfg, original, motion, pars,
        device=device, eval_seed=83099, max_steps=240, record_media=render_media,
    )
    eval_dir = out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_csv(eval_dir / "holdout_eval.csv", eval_rows)

    # 汇总各组整体指标（跌倒率以独立 Episode 为分母，绝不用安全底面接触帧数代替）
    summary: list[dict[str, Any]] = []
    for gname in actors:
        sub = [r for r in eval_rows if r["group"] == gname]
        n_ep = max(len(sub), 1)
        tot_st = sum(r["strict_steps_total"] for r in sub)
        ok_st = sum(r["strict_steps_ok"] for r in sub)
        summary.append({
            "group": gname,
            "episodes": n_ep,
            "episode_survival_rate": round(sum(r["survived"] for r in sub) / n_ep, 4),
            "episode_fall_rate": round(sum(r["fell"] for r in sub) / n_ep, 4),
            "full_completion_rate": round(sum(r["completed"] for r in sub) / n_ep, 4),
            "mean_survived_steps": round(float(np.mean([r["survived_steps"] for r in sub])), 1),
            "strict_footstep_rate": round(ok_st / tot_st, 4) if tot_st else "",
            "foot_pos_rmse_mm": round(float(np.mean([r["foot_pos_rmse_mm"] for r in sub])), 2),
            "foot_ori_rmse_deg": round(float(np.mean([r["foot_ori_rmse_deg"] for r in sub])), 2),
            "support_coverage": round(float(np.mean([r["support_coverage"] for r in sub])), 4),
            "stance_drift_mm": round(float(np.mean([r["stance_drift_mm"] for r in sub])), 3),
            "td_timing_err_ms": round(float(np.mean([r["td_timing_err_ms"] for r in sub])), 2),
            "premature_contact_steps": sum(r["premature_contact_steps"] for r in sub),
            "loaded_scuff_steps": sum(r["loaded_scuff_steps"] for r in sub),
            "sidewall_collision_steps": sum(r["sidewall_collision_steps"] for r in sub),
            "safety_floor_contact_steps": sum(r["safety_floor_contact_steps"] for r in sub),
            "reference_faults": sum(r["reference_fault"] for r in sub),
        })
    write_csv(eval_dir / "holdout_summary.csv", summary)
    for row in summary:
        print(
            f"  [EVAL {row['group']}] surv={row['episode_survival_rate']:.2f} fall={row['episode_fall_rate']:.2f} "
            f"strict_step={row['strict_footstep_rate'] if row['strict_footstep_rate'] != '' else 'N/A'} foot_rmse={row['foot_pos_rmse_mm']}mm cov={row['support_coverage']:.3f}",
            flush=True,
        )

    if render_media:
        from .m83_media import render_all_m83_media
        render_all_m83_media(out_dir, cfg_a, m82_cfg, media_tracks, device=device)


def main():
    parser = ArgumentParser(description="M8.3 Terrain-Grounded SuperMimic 消融实验统一入口")
    parser.add_argument("stage", choices=("preflight", "wm_pretrain", "train", "eval"))
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/m8_3")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--groups", nargs="+", default=["A_dense", "B_sparse", "C_sparse_cut"])
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 128, 256, 512])
    parser.add_argument("--no-media", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "preflight":
        run_preflight(args.output, args.device, batches=tuple(args.batches))
    elif args.stage == "wm_pretrain":
        run_wm_pretraining(args.output, args.device, updates_override=args.updates)
    elif args.stage == "train":
        run_joint_training(
            args.output, args.device,
            groups=args.groups, num_envs_override=args.num_envs,
            iters_override=args.iters, seed_override=args.seed,
        )
    elif args.stage == "eval":
        run_evaluation_and_media(args.output, args.device, render_media=not args.no_media)


if __name__ == "__main__":
    main()
