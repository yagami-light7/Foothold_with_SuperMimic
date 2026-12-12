"""M8.3.2 的公共 Critic、课程及训练目标。"""

import os
from pathlib import Path
from time import perf_counter

import torch

from supermimic.networks import Critic

from .m3_11 import PROJECT
from .m313_reference import ACTOR_FIELDS
from .m771_perf_ops import _goal_from_ref_pure
from .m83_env import UnifiedCylinderCurriculum
from .m83_networks import DenseContactWorldModel, SparseContactWorldModel
from .m83_trainer import M83Learner, load_json, load_m83_cfg, load_shared_actor_and_critic
from .m832_objective import event_return, gaussian_action, score_loss


GROUPS = ("A_dense", "B_sparse", "C_sparse_cut")
CONFIG_SUFFIX = dict(zip(GROUPS, ("a_dense", "b_sparse", "c_sparse_cut"), strict=True))


P0 = ("reuse", "ticket", "async", "wm", "bptt")


def perf_flags(value):
    flags = set(filter(None, value.split(",")))
    if "p0" in flags:
        flags.remove("p0")
        flags.update(P0)
    unknown = flags.difference(P0, ("fk", "contacts", "dirty", "graph"))
    if "graph" in flags and "contacts" not in flags:
        raise ValueError("Newton 图要求启用固定容量 contacts")
    if "fk" in flags and "reuse" not in flags:
        raise ValueError("编译共享 FK 需要启用 reuse")
    if unknown:
        raise ValueError(f"未知 M832_PERF 选项 {sorted(unknown)}")
    return sorted(flags)


def config(group):
    cfg, terrain = load_m83_cfg(group)
    folder = PROJECT / "configs/roban"
    revision = load_json(folder / f"m8_3_2_{CONFIG_SUFFIX[group]}.json")
    if revision.pop("base", None) == "A_dense":
        revision = load_json(folder / "m8_3_2_a_dense.json") | revision
    cfg["training"].update(revision.pop("training"))
    cfg.update(revision)
    cfg["mixed_curriculum"] = True
    cfg["perf"] = perf_flags(os.getenv("M832_PERF", ""))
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

        # 只编译形状固定的递推单元，保持随机数、Replay 和动态课程在图外。
        if "wm" in self.perf:
            self.compiled_world = torch.compile(self.world_frame, fullgraph=True, dynamic=False, mode="default")
        if "bptt" in self.perf:
            self.compiled_actor = torch.compile(self.actor_frame, fullgraph=True, dynamic=False, mode="default")
        if "fk" in self.perf or "bptt" in self.perf:
            self.compiled_geometry = torch.compile(self.geometry, fullgraph=True, dynamic=False, mode="default")

    def prepare_goals(self, ticket, f, ep, dtype):
        """一次查询全部 H+1 帧。封顶后的实际前视时间与 F2Goals 一致。"""
        from supermimic.motion import CONTROL_DT

        torch._assert_async((f == ticket.start_frame + ep).all(), "F2 参考时钟不一致")
        spec = self.task.goals.spec
        ticks = f[:, None] + torch.arange(self.horizon + 1, device=f.device)
        offsets = round(spec.dt / CONTROL_DT) * torch.arange(1, spec.frames + 1, device=f.device)
        frames = torch.minimum(ticks[..., None] + offsets, ticket.limit[:, None, None])
        lookahead = ((frames - ticks[..., None]).to(dtype) * CONTROL_DT)[..., None]
        ref = ticket.sample(frames.flatten(1), ACTOR_FIELDS)
        rows = [ref[key].to(dtype).unflatten(1, (self.horizon + 1, spec.frames)) for key in ACTOR_FIELDS]
        return tuple(x.transpose(0, 1).contiguous() for x in (*rows, lookahead))

    def prefetched_goal(self, state, rows, k):
        return _goal_from_ref_pure(state, *(x[k] for x in rows))

    def actor_frame(self, state, obs, goal, startup, ep, xi, features, noise, obs_noise):
        # 两次噪声在图外按原顺序逐帧抽取，避免 Inductor 替换随机数生成器。
        action, score = gaussian_action(self.pi(obs, goal), noise, self.sigma)
        target = self.task.executed_target(action, startup, ep)
        state, logits = self.wm.step_with_contact(state, self.task.effective_action(target), xi, features)
        o = self.task.obs(state, action) + (2 * obs_noise - 1) * self.task.obs_noise
        return state, logits, action, score, target, torch.cat((obs[:, 1:], o[:, None]), 1)

    def geometry(self, state, terrain, ids=None):
        fk = self.task.kin.forward(*state)
        fp, fr, _, _ = self.env.terrain_reward.foot_state_from_fk(fk)
        sparse = terrain.query_sparse_grid(state[:2], (fp, fr), ids, pose_source="predicted", surrogate_grad=True)
        return fk, sparse.features, sparse.sole_grid.detach(), sparse.sole_valid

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

    def critic_inputs(self, state, f, xi, ticket, ep, goal, terrain, sparse=None):
        features = super().critic_inputs(state, f, xi, ticket, ep, goal, terrain)
        if sparse is not None:
            return torch.cat((features, (sparse / 0.30).clamp(-1., 1.)), dim=-1)
        return self.terrain_critic(features, state, terrain, predicted=True)

    def actor_objective(self, reward, terminal, values, events, scores):
        immediate, bootstrap, diag = event_return(reward, terminal, values, events, self.gamma)
        pathwise = -(immediate + bootstrap).mean()
        started = perf_counter()
        lr = score_loss(reward, terminal, values, torch.stack(scores), self.gamma, self.lam,
                        getattr(self, "standardize", None))
        diag.update(pathwise_loss=pathwise, score_loss=lr, score_ms=reward.new_tensor(1000 * (perf_counter() - started)))
        if events is None:
            diag["event_steps"] = torch.full_like(diag["effective_horizons"], -1)
        else:
            valid = events & ((1 - terminal.detach()).cumprod(0) > 0)
            diag["event_steps"] = torch.where(valid.any(0), valid.long().argmax(0), -1)
        return pathwise + self.lr_weight * lr, immediate, bootstrap, diag
