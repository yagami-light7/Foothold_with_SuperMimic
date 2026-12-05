"""复用旧训练目标，每个想象控制步按预测 Root 查询高程图。"""

import torch

from supermimic.control import bound_bootstrap
from supermimic.mdp import normalize_xi, unflatten_state

from .m73_runtime import Learner, TerrainNorm
from .m75_networks import HeightPolicy, HeightWorldModel, load_legacy


class HeightLearner(Learner):
    def __init__(self, runtime, saved, pars, cfg, *, conditioned=False):
        device = runtime.commands.device
        heightmap = runtime.heightmap
        latent = heightmap.spec["latent_dim"]
        inputs = {"pi": "dec.0.weight", "wm": "net.0.weight"}
        if conditioned:
            # 复用旧值函数与调度器初始化，随后严格恢复同构高程网络的全部权重与统计。
            legacy = {name: {k: v for k, v in saved[name].items() if not k.startswith("terrain_encoder.")}
                      for name in inputs}
            for name, key in inputs.items():
                legacy[name][key] = legacy[name][key][:, :-latent]
        else:
            legacy = {}
        super().__init__(runtime, saved | legacy, pars, cfg)
        self.pi = HeightPolicy(runtime.task, pars, heightmap).to(device=device, memory_format=torch.channels_last)
        self.wm = HeightWorldModel(runtime.terrain, heightmap).to(device=device, memory_format=torch.channels_last)
        self.wm.in_norm = TerrainNorm(self.wm.in_norm)
        for name, key in inputs.items():
            model = getattr(self, name)
            if conditioned:
                model.load_state_dict(saved[name])
            else:
                load_legacy(model, saved[name], key, latent)
        self.optimizers["pi"] = torch.optim.Adam(self.pi.parameters(), lr=pars.actor_lr, betas=(.9, .95))
        self.optimizers["wm"] = torch.optim.Adam(self.wm.parameters(), lr=pars.lr)
        self.audit_maps = None
        self.reward_audit = None

    def simulation(self, start, history, ticket, end, *, task=None):
        task = task or self.task
        terrain = start["terrain"]
        torch._assert_async((terrain == self.runtime.entry_terrain[ticket.clip]).all(), "想象起点与快照地形不同")
        torch._assert_async((start["terrain_version"] == self.runtime.terrain_version).all(), "想象地图版本不同")
        with self.runtime.terrain.bind(terrain):
            return self.imagined_rollout(task, start, history, ticket, end, terrain)

    def world_loss(self, window):
        torch._assert_async((window["terrain_version"] == self.runtime.terrain_version).all(), "WM 地图版本不同")
        return super().world_loss(window)

    def imagined_rollout(self, task, start, history, ticket, end, terrain):
        # 沿用原 16 步价值目标。下一步地图查询使用刚积分出的预测 Root。
        f, ep = start["f"], start["ep_step"]
        state, xi = unflatten_state(start["s"]), normalize_xi(start["xi"])
        with torch.no_grad():
            obs = task.goals.obs(task, unflatten_state(history["s"]), history["a_prev"], history["xi"], history["f"], ticket)
        obs = task.add_noise(obs)
        goal = task.goals.goal(state, f, ep, ticket)
        previous, older = start["a_prev"], start["a_prev2"]
        states, goals, fs, eps = [state], [goal], [f], [ep]
        actions, lasts, older_actions, targets = [], [], [], []
        for _ in range(self.horizon):
            height = self.runtime.heightmap(*state[:2], terrain)
            if self.audit_maps is not None:
                self.audit_maps.append((state[0].detach(), state[1].detach(), height.detach(), terrain))
            action = self.pi(obs, goal, height)
            target = task.executed_target(action, start["startup_q"], ep)
            state = self.wm.step(state, task.effective_action(target), xi, height)
            f, ep = f + 1, ep + 1
            o = task.add_noise(task.goals.obs(task, state, action, start["xi"], f, ticket))
            obs = torch.cat((obs[:, 1:], o[:, None]), 1)
            goal = task.goals.goal(state, f, ep, ticket)
            states.append(state)
            goals.append(goal)
            fs.append(f)
            eps.append(ep)
            actions.append(action)
            lasts.append(previous)
            older_actions.append(older)
            targets.append(target)
            previous, older = action, previous
        flat = lambda rows: torch.stack(rows).flatten(0, 1)
        state_all = tuple(flat(rows) for rows in zip(*states, strict=True))
        post = tuple(value[len(f):] for value in state_all)
        post_frame, steps = flat(fs[1:]), flat(eps[1:])
        reward = task.reward(post, post_frame, flat(actions), flat(lasts), terms=self.reward_audit is not None,
                             command=ticket.repeat(self.horizon),
                             ep_step=steps, a_prev2=flat(older_actions), pd_target=flat(targets))
        if self.reward_audit is not None:
            reward, details = reward
        reward = reward.view(self.horizon, -1)
        soft = task.soft_termination(post, post_frame, ep_step=steps).view_as(reward)
        terminal = torch.where(torch.stack(fs[1:]) >= end, 1., soft)
        alive = (1. - terminal).cumprod(0)
        prefix = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        discount = self.config.gamma ** torch.arange(self.horizon, device=f.device, dtype=torch.float32)
        critic_end = torch.cat((task.critic_features(state, f, xi, command=ticket, ep_step=ep), goal), -1)
        bootstrap = (self.config.gamma ** self.horizon) * alive[-1] * bound_bootstrap(self.critic(critic_end), self.value_upper)
        immediate = (discount[:, None] * prefix * reward).sum(0)
        if self.reward_audit is not None:
            for key in ("m75_reward", "contact_tilt_contribution", "contact_heading_contribution", "contact_height_contribution"):
                self.reward_audit[key] = (discount[:, None] * prefix * details[key].view_as(reward)).sum(0).mean()
        with torch.no_grad():
            features = task.critic_features(tuple(x.detach() for x in state_all), flat(fs),
                                            xi.repeat(self.horizon + 1, 1), command=ticket.repeat(self.horizon + 1),
                                            ep_step=flat(eps))
            features = torch.cat((features, flat(goals).detach()), -1).view(self.horizon + 1, len(f), -1)
        return self.actor_objective(immediate, bootstrap), features, reward, terminal, immediate, bootstrap
