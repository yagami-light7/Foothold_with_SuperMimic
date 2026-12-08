"""M8.3 Phase 1/2/4 核心网络与 Contact-event Gradient Cut 实现。

包含：
1. M83Actor：完全移除显式地形输入（69×10=690D 本体历史 + 320→32D 轨迹编码 → 722D→21D 解码器），
   支持从 M7.6/M7.7 checkpoint 裁剪 dec.0 后 32 列并去除 terrain_encoder。
2. DenseContactWorldModel（Group A）：101D 物理输入 + 32D Heightmap CNN = 133D，双头（54D 动力学 + 2D 接触）。
3. SparseContactWorldModel（Group B/C）：101D 物理输入 + 68D TGI Sparse = 169D，无额外 Terrain Encoder，双头。
4. ContactEventGradientCut：TGI-inspired 支撑不足触地事件检测 + 截断回报与 Critic Bootstrap，
   以及满足 M8.3 §7.3 全部 12 项要求的梯度正确性单测套件。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from supermimic.control import bound_bootstrap
from supermimic.mdp import INV_DIM, NUM_J, XI_DIM, invariant_features
from supermimic.networks import Critic, Policy, RunningNorm, WM_OUT, mlp, run_mlp
from supermimic.rotations import so3_exp, so3_log, yaw_mat

from .m75_networks import TerrainEncoder

PHYS_IN_DIM = INV_DIM + NUM_J + XI_DIM  # Roban 实测：55 + 21 + 25 = 101D
SPARSE_DIM = 68                         # TGI 适配 68D：Root 35 + L Sole 15 + R Sole 15 + Base 1 + Clearance 2
DENSE_LATENT_DIM = 32                   # M7.5 Heightmap CNN 隐变量维度


# =============================================================================
# 1. 无显式地形输入的公共 Actor（A/B/C 完全共用）
# =============================================================================

class M83Actor(Policy):
    """完全移除地形编码器与地形隐变量的公共 Actor（obs=69×10=690D, goal=320→32D, dec=722→21D）。"""

    def __init__(self, obs_dim: int = 69, goal_dim: int = 320, hist: int = 10, obs_adapter: str = "identity"):
        super().__init__(obs_dim, goal_dim, hist=hist, obs_adapter=obs_adapter, squash_action=False)
        self.expected_dec_in = 32 + obs_dim * hist  # 32 + 690 = 722

    @classmethod
    def from_m76_checkpoint(
        cls,
        saved_pi: dict[str, torch.Tensor],
        *,
        obs_dim: int = 69,
        goal_dim: int = 320,
        hist: int = 10,
        obs_adapter: str = "identity",
    ) -> "M83Actor":
        """从历史 M7.6/M7.7 HeightPolicy checkpoint 裁剪地形列，构造三组共用初始 Actor。"""
        actor = cls(obs_dim=obs_dim, goal_dim=goal_dim, hist=hist, obs_adapter=obs_adapter)
        clean: dict[str, torch.Tensor] = {}
        for k, v in saved_pi.items():
            # 彻底剔除所有 terrain_encoder 权重
            if k.startswith("terrain_encoder."):
                continue
            if k == "dec.0.weight":
                # 原 HeightPolicy dec.0.weight 为 (2048, 754)，后 32 列对应已移除的 Terrain Latent
                if v.shape[1] == actor.expected_dec_in + DENSE_LATENT_DIM:
                    clean[k] = v[:, :actor.expected_dec_in].clone()
                elif v.shape[1] == actor.expected_dec_in:
                    clean[k] = v.clone()
                else:
                    raise ValueError(f"无法适配 dec.0.weight 形状 {tuple(v.shape)} 至 {actor.expected_dec_in}")
            else:
                clean[k] = v.clone()
        actor.load_state_dict(clean, strict=True)
        return actor

    def audit_no_terrain(self) -> dict[str, Any]:
        """校验 Actor 不含任何地形编码模块且输入维度严格为 722D。"""
        has_terrain_mod = any("terrain" in n.lower() or "height" in n.lower() for n, _ in self.named_modules())
        dec_in = int(self.dec[0].in_features)
        dec_out = int(self.dec[-1].out_features)
        enc_in = int(self.enc[0].in_features)
        n_params = sum(p.numel() for p in self.parameters())
        ok = (not has_terrain_mod) and (dec_in == self.expected_dec_in) and (dec_out == NUM_J)
        return {
            "passed": ok,
            "has_terrain_module": has_terrain_mod,
            "obs_dim": int(self.obs_norm.mean.numel()),
            "hist": int(self.hist),
            "goal_dim": enc_in,
            "dec_in_dim": dec_in,
            "action_dim": dec_out,
            "num_params": n_params,
        }


# =============================================================================
# 2. 共享双头 World Model 基类 + A 组 Dense CNN WM + B/C 组 Sparse TGI WM
# =============================================================================

class SplitRunningNorm(nn.Module):
    """分段在线归一化器：分别维护 101D 物理量与地形特征统计，避免统计量互相污染。"""

    def __init__(self, phys_dim: int, extra_dim: int = 0, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.phys_dim = int(phys_dim)
        self.extra_dim = int(extra_dim)
        self.phys_norm = RunningNorm(self.phys_dim, max_count=max_count, eps=eps)
        self.extra_norm = RunningNorm(self.extra_dim, max_count=max_count, eps=eps) if self.extra_dim > 0 else None

    @torch.no_grad()
    def update(self, phys: torch.Tensor, extra: torch.Tensor | None = None):
        self.phys_norm.update(phys)
        if self.extra_norm is not None and extra is not None:
            self.extra_norm.update(extra)

    def normalize_phys(self, phys: torch.Tensor) -> torch.Tensor:
        return self.phys_norm(phys)

    def normalize_extra(self, extra: torch.Tensor) -> torch.Tensor:
        return self.extra_norm(extra) if self.extra_norm is not None else extra


class DualHeadWorldModelBase(nn.Module):
    """A/B/C 共用主干与双头设计：共享 [2048,2048,2048] SiLU+LN 主干 + 54D 动力学头 + 2D 接触头。"""

    def __init__(self, mlp_in_dim: int, hidden: tuple[int, ...] = (2048, 2048, 2048)):
        super().__init__()
        self.mlp_in_dim = int(mlp_in_dim)
        # 构建共享主干（保留最后一层激活与 LayerNorm，再分叉出动力学头与接触头）
        layers: list[nn.Module] = []
        d = self.mlp_in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            d = h
        self.backbone = nn.Sequential(*layers)
        self.dynamics_head = nn.Linear(d, WM_OUT)
        self.contact_head = nn.Linear(d, 2)
        nn.init.zeros_(self.dynamics_head.weight)
        nn.init.zeros_(self.dynamics_head.bias)
        nn.init.zeros_(self.contact_head.bias)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)

    @staticmethod
    def physical_inputs(state: tuple[torch.Tensor, ...], action: torch.Tensor, xi_n: torch.Tensor) -> torch.Tensor:
        """构造 101D 无地形物理输入（55D invariant_features + 21D a_exec + 25D xi_n）。"""
        return torch.cat((invariant_features(state), action, xi_n), dim=-1)

    @staticmethod
    def targets(S: tuple[torch.Tensor, ...], S1: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """与原 SuperMimic WorldModel 严格一致的局部坐标系状态增量回归目标（54D）。"""
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            dim=-1,
        )

    @staticmethod
    def state_error(S_hat: tuple[torch.Tensor, ...], S: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """与原 SuperMimic WorldModel 严格一致的 54D 局部误差。"""
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            dim=-1,
        )

    def _integrate(self, state: tuple[torch.Tensor, ...], norm_delta: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """保持原 SuperMimic 状态积分与 SO(3) 指数映射更新方式。"""
        p, R, v, w, q, qd = state
        d = norm_delta * self.out_norm.std() + self.out_norm.mean
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), dim=-1)
        H = yaw_mat(R)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w1, q + dq, qd + dqd)

    def _forward_heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = run_mlp(self.backbone, x)
        return self.dynamics_head(h), self.contact_head(h)

    def param_summary(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        enc = sum(p.numel() for p in self.terrain_encoder.parameters()) if hasattr(self, "terrain_encoder") else 0
        return {
            "wm_type": self.wm_type,
            "mlp_in_dim": self.mlp_in_dim,
            "dynamics_out_dim": WM_OUT,
            "contact_out_dim": 2,
            "terrain_encoder_params": enc,
            "total_params": total,
        }


class DenseContactWorldModel(DualHeadWorldModelBase):
    """Group A：101D 物理 + Dense 2×41×31 Heightmap CNN(32D) = 133D，取消旧 8 维局部地形特征。"""

    wm_type = "dense"

    def __init__(self, grid_shape: tuple[int, int] = (41, 31), latent_dim: int = DENSE_LATENT_DIM, hidden=(2048, 2048, 2048)):
        super().__init__(PHYS_IN_DIM + latent_dim, hidden=hidden)
        self.grid_shape = tuple(grid_shape)
        self.latent_dim = int(latent_dim)
        self.in_norm = SplitRunningNorm(PHYS_IN_DIM, extra_dim=0)
        self.terrain_encoder = TerrainEncoder(self.grid_shape, self.latent_dim)

    def step_with_contact(
        self,
        state: tuple[torch.Tensor, ...],
        action: torch.Tensor,
        xi_n: torch.Tensor,
        dense_heightmap: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """单步预测：返回 (next_state, contact_logits [B,2])。"""
        phys = self.in_norm.normalize_phys(self.physical_inputs(state, action, xi_n))
        latent = self.terrain_encoder(dense_heightmap)
        norm_delta, contact_logits = self._forward_heads(torch.cat((phys, latent), dim=-1))
        return self._integrate(state, norm_delta), contact_logits

    def step(self, state, action, xi_n, terrain_obs):
        return self.step_with_contact(state, action, xi_n, terrain_obs)[0]


class SparseContactWorldModel(DualHeadWorldModelBase):
    """Group B & C：101D 物理 + 68D TGI Sparse 地形特征 = 169D，移除 CNN 且无额外 Terrain Encoder。"""

    wm_type = "sparse"

    def __init__(self, sparse_dim: int = SPARSE_DIM, sparse_scale: float = 0.30, hidden=(2048, 2048, 2048)):
        super().__init__(PHYS_IN_DIM + sparse_dim, hidden=hidden)
        self.sparse_dim = int(sparse_dim)
        # 68D 稀疏地形特征已由解析查询裁剪至 [-0.30, +0.30] m，采用与 Dense 高程图一致的固定物理尺度 /0.30 映射至 [-1, +1]，
        # 避免低方差足底通道在边缘/空隙处经 RunningNorm 产生 30σ 输入尖峰。
        self.sparse_scale = float(sparse_scale)
        self.in_norm = SplitRunningNorm(PHYS_IN_DIM, extra_dim=0)

    def step_with_contact(
        self,
        state: tuple[torch.Tensor, ...],
        action: torch.Tensor,
        xi_n: torch.Tensor,
        sparse_features: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """单步预测：物理输入走 RunningNorm(101)，68D 稀疏地形按固定物理尺度映射至 [-1,+1] 后直接拼接。"""
        phys = self.in_norm.normalize_phys(self.physical_inputs(state, action, xi_n))
        terr = (sparse_features / self.sparse_scale).clamp(-1.0, 1.0)
        norm_delta, contact_logits = self._forward_heads(torch.cat((phys, terr), dim=-1))
        return self._integrate(state, norm_delta), contact_logits

    def step(self, state, action, xi_n, terrain_obs):
        return self.step_with_contact(state, action, xi_n, terrain_obs)[0]


def fair_init_ab_world_models(seed: int, device: str | torch.device = "cuda") -> tuple[DenseContactWorldModel, SparseContactWorldModel]:
    """统一公平初始化规则：A/B 均从同种子随机初始化出发，共享隐藏层与双头初始权重完全一致。"""
    dev = torch.device(device)
    torch.manual_seed(seed)
    wm_a = DenseContactWorldModel().to(dev)
    torch.manual_seed(seed)
    wm_b = SparseContactWorldModel().to(dev)
    # 将共享隐藏层（backbone 第 2、3 层线性与 LayerNorm）及双头对齐为逐元素一致，消除初始化噪声
    with torch.no_grad():
        for idx in (1, 3, 4, 6, 7):
            wm_b.backbone[idx].load_state_dict(wm_a.backbone[idx].state_dict())
        # 第一层物理前 101 列同样保持逐元素一致
        wm_b.backbone[0].weight[:, :PHYS_IN_DIM].copy_(wm_a.backbone[0].weight[:, :PHYS_IN_DIM])
        wm_b.backbone[0].bias.copy_(wm_a.backbone[0].bias)
        wm_b.dynamics_head.load_state_dict(wm_a.dynamics_head.state_dict())
        wm_b.contact_head.load_state_dict(wm_a.contact_head.state_dict())
    return wm_a, wm_b


# =============================================================================
# 3. TGI-inspired Contact-event Gradient Cut + Critic Bootstrap
# =============================================================================

def compute_tgi_unsupported_share(
    sole_rel_z: torch.Tensor,
    sole_valid: torch.Tensor,
    *,
    height_diff_threshold_m: float = 0.03,
    smoothing_scale_m: float = 0.01,
) -> torch.Tensor:
    """结合 TGI 高度差平滑判据与 M8.2 圆柱有效掩码计算每只脚的 Unsupported Share [..., 2]。

    与 TGI 原版对比的圆柱适配要点：
    - 对落在有效柱顶上方的足底采样点：使用 σ((z_rel - 0.03) / 0.01) 衡量局部高度脱离；
    - 对落在柱间空隙、柱外或安全底面上方的采样点（~sole_valid）：强制置为 1.0（完全无支撑），
      避免低高度差圆柱间隙或整足踩空时因高度差较小发生漏判。
    """
    smooth_unsp = torch.sigmoid((sole_rel_z - height_diff_threshold_m) / max(smoothing_scale_m, 1e-4))
    point_unsp = torch.where(sole_valid, smooth_unsp, torch.ones_like(smooth_unsp))
    return point_unsp.mean(dim=-1)


def detect_contact_cut_events(
    contact_prob_seq: torch.Tensor,
    unsupported_share_seq: torch.Tensor,
    *,
    event_threshold: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """基于想象状态与 WM 预测接触概率检测支撑不足的新触地事件。

    参数：
    - contact_prob_seq: [H+1, B, 2]（索引 0 为起点预测/估计接触概率，1..H 为各步 WM 预测接触概率）
    - unsupported_share_seq: [H+1, B, 2]（各想象状态足底 Sole Grid 计算出的支撑不足比例）
    返回：
    - cut_events: [H, B] bool，第 k 步（跃迁 s_k → s_{k+1}）是否触发截断
    - event_scores: [H, B] float，每步最大事件得分
    - new_contact: [H, B, 2] float，每只脚新触地强度 c_{k+1} * (1 - c_k)
    """
    c_prev = contact_prob_seq[:-1]  # [H, B, 2]
    c_next = contact_prob_seq[1:]   # [H, B, 2]
    unsp_next = unsupported_share_seq[1:]  # [H, B, 2]

    new_contact = c_next * (1.0 - c_prev)
    event_scores = (new_contact * unsp_next).amax(dim=-1)  # [H, B]
    cut_events = event_scores > event_threshold
    return cut_events, event_scores, new_contact


def compute_cut_actor_return(
    rewards: torch.Tensor,
    terminals: torch.Tensor,
    critic_values_all: torch.Tensor,
    cut_events: torch.Tensor | None,
    *,
    gamma: float,
    value_upper: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """计算带 Contact-event Gradient Cut + Critic Bootstrap 的 Actor 回报。

    精确截断边界语义（彻底杜绝通过不可靠接触动力学反传与 Off-by-one 误差）：
    - 设某样本首次触发有效接触事件的步号为 k* ∈ {0, ..., H-1}（若无事件则 k* = H）；
    - 截断边界位于触发跃迁 (s_{k*} → s_{k*+1}) **之前**，即状态 s_{k*}：
      * 仅累加跃迁 j = 0 .. k*-1 的折扣奖励 ∑_{j=0}^{k*-1} γ^j * alive_before_j * r_j；
      * 跃迁 j >= k* 的奖励全部置零，因此**绝不通过不可靠接触动力学 WM(s_{k*}, a_{k*}) 反传**；
      * 在边界状态 s_{k*} 接入 γ^{k*} * alive_before_{k*} * bound_bootstrap(Critic(s_{k*}), value_upper)；
    - 真实物理终止优先于 Event Cut：若在 t < k* 已发生真实终止（terminals[t]=1），alive_before_{k*} 自动为 0；
    - Event Cut 绝不等价于 Episode Terminal：截断时不将 alive 置零，而是由 Critic(s_{k*}) 接管后续价值估计；
    - 无事件（cut_events=None 或全 False）时，与 Group B 完整 H 步 BPTT 回报逐位数学等价。
    """
    H, B = rewards.shape
    dev = rewards.device
    dt = rewards.dtype

    # 原 SuperMimic 存活前缀：alive[j] = ∏_{m=0..j} (1 - terminal[m])，prefix[j] = alive[j-1]（prefix[0] = 1）
    alive = (1.0 - terminals).cumprod(dim=0)                           # [H, B]
    alive_all = torch.cat((torch.ones((1, B), device=dev, dtype=dt), alive), dim=0)  # [H+1, B]
    prefix = alive_all[:-1]                                            # [H, B]
    discounts_all = gamma ** torch.arange(H + 1, device=dev, dtype=dt) # [H+1]

    if cut_events is None:
        # 完整 H 步 BPTT（与 Group A/B 严格一致）
        immediate = (discounts_all[:-1, None] * prefix * rewards).sum(dim=0)
        bootstrap = discounts_all[H] * alive_all[H] * bound_bootstrap(critic_values_all[H], value_upper)
        diag = {
            "cut_trigger_rate": torch.zeros((), device=dev, dtype=dt),
            "mean_effective_horizon": torch.full((), float(H), device=dev, dtype=dt),
            "effective_horizons": torch.full((B,), H, device=dev, dtype=torch.long),
            "mean_bootstrap_value": bootstrap.detach().mean(),
        }
        return immediate, bootstrap, diag

    # 截断事件掩码本身不传梯度（纯结构边界决策），保留奖励与 Critic(s_{k*}) 的合法状态梯度
    ev = cut_events.detach().bool()  # [H, B]
    # 仅真实终止之前（alive_before_j > 0.5）的事件才计为有效截断事件
    valid_ev = ev & (prefix.detach() > 0.5)
    has_cut = valid_ev.any(dim=0)  # [B]
    # 首次有效事件索引 k* ∈ [0, H]；无事件取 H
    first_idx = valid_ev.to(torch.long).argmax(dim=0)
    cut_step = torch.where(has_cut, first_idx, torch.full_like(first_idx, H))  # [B]

    # 奖励掩码：仅保留 j < cut_step（严格剔除不可靠跃迁 k* 及其之后全部奖励）
    step_grid = torch.arange(H, device=dev, dtype=torch.long)[:, None]  # [H, 1]
    keep_reward = (step_grid < cut_step[None, :]).to(dt)                # [H, B]
    immediate = (discounts_all[:-1, None] * prefix * rewards * keep_reward).sum(dim=0)

    # 在边界状态 s_{k*}（k* = cut_step）处提取 Critic Value 并乘以精确折扣 γ^{k*} 与存活系数 alive_before_{k*}
    # 使用 one-hot 加权求和而非原地索引，确保所有静态形状下与 torch.compile / Autograd 完美兼容
    boundary_oh = F.one_hot(cut_step, num_classes=H + 1).to(dt).transpose(0, 1)  # [H+1, B]
    bounded_v = bound_bootstrap(critic_values_all, value_upper)                  # [H+1, B]
    v_at_boundary = (boundary_oh * bounded_v).sum(dim=0)                         # [B]
    alive_at_boundary = (boundary_oh * alive_all).sum(dim=0)                     # [B]
    gamma_at_boundary = discounts_all[cut_step]                                  # [B]
    bootstrap = gamma_at_boundary * alive_at_boundary * v_at_boundary

    diag = {
        "cut_trigger_rate": has_cut.to(dt).mean(),
        "mean_effective_horizon": cut_step.to(dt).mean(),
        "effective_horizons": cut_step,
        "mean_bootstrap_value": bootstrap.detach().mean(),
    }
    return immediate, bootstrap, diag


# =============================================================================
# 4. M8.3 §7.3 Contact-event Gradient Cut 12 项梯度正确性单测套件
# =============================================================================

def run_gradient_cut_unit_tests(out_dir: Path, device: str = "cuda:0") -> dict[str, Any]:
    """执行 M8.3 §7.3 规定的全部 12 项 Contact-event Gradient Cut 梯度正确性单测。"""
    print("[M8.3 Phase 4] 开始 Contact-event Gradient Cut 12 项梯度正确性单测...", flush=True)
    dev = torch.device(device)
    torch.manual_seed(183)
    H, B, D = 16, 8, 12
    gamma = 0.99
    value_upper = 5.0

    # 构造轻量可微玩具 Actor、WM（冻结参数但保留对输入状态/动作梯度）、Critic（冻结参数但保留 Value-to-State 梯度）
    actor = nn.Linear(D, D).to(dev)
    wm_lin = nn.Linear(D * 2, D).to(dev)
    critic = nn.Sequential(nn.Linear(D, 32), nn.ELU(), nn.Linear(32, 1)).to(dev)
    for p in wm_lin.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    def rollout_and_loss(s0: torch.Tensor, cut_events: torch.Tensor | None, terms: torch.Tensor, *, reward_bias: torch.Tensor | None = None):
        states = [s0]
        rews = []
        s = s0
        for k in range(H):
            a = actor(s)
            s_next = s + 0.1 * torch.tanh(wm_lin(torch.cat((s, a), dim=-1)))
            r = -(s_next.square().mean(dim=-1))
            if reward_bias is not None:
                r = r + reward_bias[k]
            states.append(s_next)
            rews.append(r)
            s = s_next
        r_mat = torch.stack(rews, dim=0)                              # [H, B]
        s_all = torch.stack(states, dim=0)                            # [H+1, B, D]
        v_all = critic(s_all).squeeze(-1)                             # [H+1, B]
        imm, boot, diag = compute_cut_actor_return(
            r_mat, terms, v_all, cut_events, gamma=gamma, value_upper=value_upper
        )
        loss = -(imm + boot).mean()
        return loss, imm, boot, diag, r_mat, s_all

    s0 = torch.randn(B, D, device=dev)
    zeros_term = torch.zeros(H, B, device=dev)
    tests: dict[str, bool] = {}

    # 1. 无事件：C 的 Actor Loss 与梯度和 B 逐位一致
    l_b, _, _, _, _, _ = rollout_and_loss(s0, None, zeros_term)
    g_b = torch.autograd.grad(l_b, actor.parameters())
    l_c0, _, _, d_c0, _, _ = rollout_and_loss(s0, torch.zeros(H, B, device=dev, dtype=torch.bool), zeros_term)
    g_c0 = torch.autograd.grad(l_c0, actor.parameters())
    tests["01_no_event_matches_B"] = bool(
        torch.allclose(l_b, l_c0, atol=1e-6)
        and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g_b, g_c0, strict=True))
    )

    # 2. 第一步（k=0）触发事件：截断在 s_0，不通过不可靠跃迁 k=0 反传（对 actor 梯度应为 0，回报等于 V(s_0)）
    ev_first = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_first[0, :] = True
    l_f, imm_f, boot_f, d_f, _, _ = rollout_and_loss(s0, ev_first, zeros_term)
    g_f = torch.autograd.grad(l_f, actor.parameters(), allow_unused=True)
    tests["02_first_step_trigger"] = bool(
        float(imm_f.detach().abs().max()) == 0.0
        and float(d_f["mean_effective_horizon"]) == 0.0
        and all((g is None or float(g.detach().abs().max()) == 0.0) for g in g_f)
    )

    # 3. 中间时刻（k=6）触发事件：有效 Horizon 精确为 6，且有非零合法梯度
    ev_mid = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_mid[6, :] = True
    l_m, _, boot_m, d_m, _, _ = rollout_and_loss(s0, ev_mid, zeros_term)
    g_m = torch.autograd.grad(l_m, actor.parameters())
    tests["03_middle_step_trigger"] = bool(
        float(d_m["mean_effective_horizon"]) == 6.0
        and float(g_m[0].norm()) > 1e-6
        and l_m.isfinite()
    )

    # 4. 最后一步（k=15）触发事件：有效 Horizon 精确为 15（不含第 15 步不可靠奖励，在 s_15 Bootstrap）
    ev_last = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_last[H - 1, :] = True
    l_l, _, _, d_l, _, _ = rollout_and_loss(s0, ev_last, zeros_term)
    tests["04_last_step_trigger"] = bool(float(d_l["mean_effective_horizon"]) == float(H - 1) and l_l.isfinite())

    # 5. 同批样本在不同时间触发事件（混合无事件、k=2、k=7、k=14）
    ev_mix = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_mix[2, 0] = True
    ev_mix[7, 1] = True
    ev_mix[14, 2] = True
    ev_mix[5, 3] = True
    l_x, _, _, d_x, _, _ = rollout_and_loss(s0, ev_mix, zeros_term)
    expected_h = [2, 7, 14, 5, 16, 16, 16, 16]
    tests["05_heterogeneous_batch_triggers"] = bool(d_x["effective_horizons"].tolist() == expected_h and l_x.isfinite())

    # 6. 单样本多次触发事件：仅首次有效事件（k=4）决定截断边界，后续 k=9, 12 必须忽略
    ev_multi = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_multi[4, :] = True
    ev_multi[9, :] = True
    ev_multi[12, :] = True
    ev_only4 = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_only4[4, :] = True
    l_mu, _, _, d_mu, _, _ = rollout_and_loss(s0, ev_multi, zeros_term)
    l_o4, _, _, _, _, _ = rollout_and_loss(s0, ev_only4, zeros_term)
    tests["06_multiple_events_first_wins"] = bool(
        float(d_mu["mean_effective_horizon"]) == 4.0 and torch.allclose(l_mu, l_o4, atol=1e-7)
    )

    # 7. Cut 与真实 Terminal 同时出现：若 t=3 已发生真实终止，即使 k=6 有 Cut 事件，bootstrap 仍必须为 0
    terms_early = torch.zeros(H, B, device=dev)
    terms_early[3, :4] = 1.0
    ev_after = torch.zeros(H, B, device=dev, dtype=torch.bool)
    ev_after[6, :4] = True     # 位于真实终止之后，应被真实终止屏蔽
    ev_after[6, 4:] = True     # 无真实终止，应正常 Bootstrap（非零）
    _, _, boot_t, _, _, _ = rollout_and_loss(s0, ev_after, terms_early)
    tests["07_terminal_priority_over_cut"] = bool(
        float(boot_t[:4].detach().abs().max()) == 0.0 and float(boot_t[4:].detach().abs().min()) > 1e-6
    )

    # 8. 截断后（j >= k*）的奖励变动绝不影响截断前 Actor 梯度
    rb1 = torch.zeros(H, B, device=dev)
    rb2 = torch.zeros(H, B, device=dev)
    rb2[6:, :] = 100.0 * torch.randn(H - 6, B, device=dev)
    l_r1, _, _, _, _, _ = rollout_and_loss(s0, ev_mid, zeros_term, reward_bias=rb1)
    l_r2, _, _, _, _, _ = rollout_and_loss(s0, ev_mid, zeros_term, reward_bias=rb2)
    g_r1 = torch.autograd.grad(l_r1, actor.parameters())
    g_r2 = torch.autograd.grad(l_r2, actor.parameters())
    tests["08_post_cut_rewards_blocked"] = bool(
        torch.allclose(l_r1, l_r2, atol=1e-6)
        and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g_r1, g_r2, strict=True))
    )

    # 9. Critic 参数在 Actor Update 中保持冻结、不被 Actor Optimizer 更新
    opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
    critic_before = [p.detach().clone() for p in critic.parameters()]
    wm_before = [p.detach().clone() for p in wm_lin.parameters()]
    l_step, _, _, _, _, _ = rollout_and_loss(s0, ev_mid, zeros_term)
    opt.zero_grad()
    l_step.backward()
    opt.step()
    critic_unchanged = all(torch.equal(a, b) and a.grad is None for a, b in zip(critic.parameters(), critic_before, strict=True))
    tests["09_critic_params_frozen_in_actor_update"] = bool(critic_unchanged)

    # 10. Critic Bootstrap 提供预期 Value-to-State 梯度（纯 Bootstrap 项对 actor 参数存在非零梯度）
    _, _, boot_only, _, _, _ = rollout_and_loss(s0, ev_mid, zeros_term)
    g_boot = torch.autograd.grad(-boot_only.mean(), actor.parameters())
    tests["10_critic_bootstrap_provides_state_grad"] = bool(float(g_boot[0].norm()) > 1e-6)

    # 11. WM 参数保持冻结（grad 为 None 且权重不变），但仍保留 State/Action 反传链路
    wm_unchanged = all(torch.equal(a, b) and a.grad is None for a, b in zip(wm_lin.parameters(), wm_before, strict=True))
    tests["11_wm_frozen_preserves_state_action_grad"] = bool(wm_unchanged and float(g_boot[0].norm()) > 1e-6)

    # 12. 完整 Unsupported Share + Event Detection + Cut 全流程无 NaN/Inf（覆盖空隙/部分悬空/正常触地）
    sole_rel = torch.tensor([[[[0.005] * 15, [0.05] * 15]]] * (H + 1), device=dev).expand(H + 1, B, 2, 15)
    sole_val = torch.ones((H + 1, B, 2, 15), device=dev, dtype=torch.bool)
    sole_val[5:, :, 1, :8] = False  # 右足第 5 步起有 8/15 采样点悬空于柱间空隙
    unsp = compute_tgi_unsupported_share(sole_rel, sole_val)
    c_prob = torch.full((H + 1, B, 2), 0.05, device=dev)
    c_prob[5:, :, 1] = 0.92         # 右足在第 5 步发生新触地
    c_ev, c_sc, _ = detect_contact_cut_events(c_prob, unsp, event_threshold=0.30)
    l_full, _, _, d_full, _, _ = rollout_and_loss(s0, c_ev, zeros_term)
    g_full = torch.autograd.grad(l_full, actor.parameters())
    tests["12_end_to_end_finite_no_nan_inf"] = bool(
        bool(c_ev[4].all())  # 跃迁 s_4 → s_5 触发
        and float(d_full["mean_effective_horizon"]) == 4.0
        and l_full.isfinite()
        and all(g.isfinite().all() for g in g_full)
    )

    all_ok = all(tests.values())
    res = {
        "passed": all_ok,
        "total_tests": len(tests),
        "passed_tests": sum(int(v) for v in tests.values()),
        "tests": tests,
        "cut_boundary_semantics": "cut_before_unreliable_transition_k_star (rewards j < k*, bootstrap at s_{k*} with gamma^{k*})",
    }
    (out_dir / "gradient_validation").mkdir(parents=True, exist_ok=True)
    (out_dir / "gradient_validation/gradient_cut_tests.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[M8.3 Phase 4 DONE] {res['passed_tests']}/{res['total_tests']} 项梯度单测通过 | passed={all_ok}", flush=True)
    return res
