"""M8.3.2 的公共 Critic、课程及训练目标。"""

from pathlib import Path
from time import perf_counter

import torch

from supermimic.networks import Critic

from .m3_11 import PROJECT
from .m83_env import UnifiedCylinderCurriculum
from .m83_networks import DenseContactWorldModel, SparseContactWorldModel
from .m83_trainer import M83Learner, load_json, load_m83_cfg, load_shared_actor_and_critic
from .m832_objective import event_return, gaussian_action, score_loss


GROUPS = ("A_dense", "B_sparse", "C_sparse_cut")
CONFIG_SUFFIX = dict(zip(GROUPS, ("a_dense", "b_sparse", "c_sparse_cut"), strict=True))


def config(group):
    cfg, terrain = load_m83_cfg(group)
    folder = PROJECT / "configs/roban"
    revision = load_json(folder / f"m8_3_2_{CONFIG_SUFFIX[group]}.json")
    if revision.pop("base", None) == "A_dense":
        revision = load_json(folder / "m8_3_2_a_dense.json") | revision
    cfg["training"].update(revision.pop("training"))
    cfg.update(revision)
    cfg["mixed_curriculum"] = True
    cfg["gradient_cut_cfg"]["enabled"] = cfg["gradient_cut"]
    return cfg, terrain


def expand_critic(original):
    critic = Critic(1038).to(original.norm.mean.device)
    expanded = critic.state_dict()
    with torch.no_grad():
        for key, old in original.state_dict().items():
            if key == "net.0.weight":
                expanded[key].zero_()
                expanded[key][:, :970].copy_(old)
            elif key in ("norm.mean", "norm.var"):
                expanded[key][:970].copy_(old)
            else:
                expanded[key].copy_(old)
    critic.load_state_dict(expanded)
    return critic


def models(cfg, task, pars, device, wm_path: Path):
    actor, original, _ = load_shared_actor_and_critic(cfg, task, pars, device)
    assert original.norm.mean.numel() == 970
    critic = expand_critic(original)
    gen = torch.Generator(device=device).manual_seed(832)
    probe = torch.randn(16, 1038, device=device, generator=gen)
    with torch.no_grad():
        torch.testing.assert_close(critic(probe), original(probe[:, :970]), atol=2e-6, rtol=2e-6)
    wm = (DenseContactWorldModel() if cfg["wm_type"] == "dense" else SparseContactWorldModel()).to(device)
    saved = torch.load(wm_path, map_location="cpu", weights_only=True, mmap=True)
    if saved.get("physics_clock") != "8x2.5ms":
        raise ValueError("WM 初值必须使用修正后的 50 Hz 数据")
    wm.load_state_dict(saved["wm"])
    return actor, wm, critic


class MixedCurriculum(UnifiedCylinderCurriculum):
    """按真实转移数选择任务混合，记录每个复位及续采的实际分布。"""

    def __init__(self, cfg, sampler):
        super().__init__(cfg, sampler)
        self.adaptation = cfg["adaptation_transitions"]
        self.joint = cfg["joint_transitions"]
        self.update_stage(0)

    def update_stage(self, valid_transitions):
        progress = (valid_transitions - self.adaptation) / self.joint
        self.stage = 1 + int(progress >= .25) + int(progress >= .55)
        return self.stage

    def sample_spec(self, rng, *, num_steps=10, current_z=0.):
        fractions = ((.25, .75, 0., 0.), (.15, .35, .50, 0.), (.10, .20, .30, .40))
        requested = self.stage
        category = int(rng.choice(4, p=fractions[requested - 1]))
        self.actual_counts[f"phase{requested}_mix{category}"] += 1
        # 复用原课程的合法步幅、步频、圆柱尺寸和高度约束。
        self.stage = category
        try:
            if category == 2:
                # 低高度差类别不重复计入等高样本；限次拒绝保持原采样支持域。
                for _ in range(24):
                    spec = super().sample_spec(rng, num_steps=num_steps, current_z=current_z)
                    if spec.delta_z_range != (0., 0.):
                        break
                    self.actual_counts["s2_flat_straight"] -= 1
                    self.actual_params.pop()
                else:
                    raise RuntimeError("无法采样低高度差课程")
                return spec
            return super().sample_spec(rng, num_steps=num_steps, current_z=current_z)
        finally:
            self.stage = requested


class TgiLearner(M83Learner):
    def __init__(self, env, actor, wm, critic, cfg):
        super().__init__(env, actor, wm, critic, cfg)
        self.sigma = float(cfg["imag_noise"])
        self.lr_weight = float(cfg["lr_weight"])

    def imagine_action(self, obs, goal):
        mean = self.pi(obs, goal)
        return gaussian_action(mean, torch.randn_like(mean), self.sigma)

    def terrain_critic(self, features, state, terrain, *, predicted):
        foot_p, foot_R, _, _ = self.env.terrain_reward.foot_state(state)
        # 展平的想象张量按时间块排列，各块查询对应起点的历史柱池。
        ids = torch.arange(terrain.count, device=self.device).repeat(len(features) // terrain.count)
        sparse = terrain.query_sparse_grid(state[:2], (foot_p, foot_R), ids,
                                           pose_source="predicted" if predicted else "actual",
                                           surrogate_grad=predicted).features
        return torch.cat((features, (sparse / 0.30).clamp(-1., 1.)), dim=-1)

    def critic_inputs(self, state, f, xi, ticket, ep, goal, terrain):
        features = super().critic_inputs(state, f, xi, ticket, ep, goal, terrain)
        return self.terrain_critic(features, state, terrain, predicted=True)

    def actor_objective(self, reward, terminal, values, events, scores):
        immediate, bootstrap, diag = event_return(reward, terminal, values, events, self.gamma)
        pathwise = -(immediate + bootstrap).mean()
        started = perf_counter()
        lr = score_loss(reward, terminal, values, torch.stack(scores), self.gamma, self.lam)
        diag.update(pathwise_loss=pathwise, score_loss=lr, score_ms=reward.new_tensor(1000 * (perf_counter() - started)))
        if events is None:
            diag["event_steps"] = torch.full_like(diag["effective_horizons"], -1)
        else:
            valid = events & ((1 - terminal.detach()).cumprod(0) > 0)
            diag["event_steps"] = torch.where(valid.any(0), valid.long().argmax(0), -1)
        return pathwise + self.lr_weight * lr, immediate, bootstrap, diag
