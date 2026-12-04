"""用真实 SuperMimic 网络和同一预算执行 WM、BPTT 与 Critic 更新。"""

from __future__ import annotations

from contextlib import nullcontext

import torch


class Learner:
    def __init__(self, task, checkpoint, config, device):
        from supermimic.networks import Critic, Policy, WorldModel

        self.task, self.config = task, config
        self.horizon, self.hist = config.horizon, config.hist
        self.pi = Policy(task.obs_dim, task.goals.spec.dim, hist=config.hist,
                         obs_adapter=config.obs_adapter).to(device)
        self.wm = WorldModel(terrain_provider=task.terrain).to(device)
        self.critic = Critic(task.critic_dim+task.goals.spec.dim).to(device)
        for name in ("pi", "wm", "critic"):
            getattr(self, name).load_state_dict(checkpoint[name])
        self.optimizers = dict(pi=torch.optim.Adam(self.pi.parameters(), lr=config.actor_lr or config.lr),
                               wm=torch.optim.Adam(self.wm.parameters(), lr=config.lr),
                               critic=torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr or config.lr))

    def world_loss(self, window):
        from supermimic.mdp import normalize_xi, unflatten_state

        state = unflatten_state(window["s"][:, 0])
        terms = []
        for i in range(window["s"].shape[1]):
            state = self.wm.step(state, window["a_exec"][:, i], normalize_xi(window["xi"][:, i]))
            diff = self.wm.state_error(state, unflatten_state(window["s1"][:, i]))
            terms.append((diff.square().mean(-1)*window["mask"][:, i]).mean())
        return torch.stack(terms).sum()

    def imagination(self, start, history, anchor):
        from supermimic.mdp import normalize_xi, unflatten_state

        task = self.task
        xi = normalize_xi(start["xi"])
        state = unflatten_state(start["s"])
        obs = task.obs(unflatten_state(history["s"]), history["a_prev"])
        f, ep = start["f"], start["ep_step"]
        previous, older = start["a_prev"], start["a_prev2"]
        reward, term, inputs = [], [], []
        for i in range(self.horizon+1):
            goal = task.goals.goal(state, f, ep, anchor)
            with torch.profiler.record_function("m313.critic_goal"):
                critic = task.critic_features(state, f, xi, command=anchor, ep_step=ep)
            inputs.append(torch.cat((critic, goal), -1))
            if i == self.horizon:
                break
            action = self.pi(obs, goal)
            target = task.executed_target(action, start["startup_q"], ep)
            state = self.wm.step(state, task.effective_action(target), xi)
            f, ep = f+1, ep+1
            reward.append(task.reward(state, f, action, previous, command=anchor, ep_step=ep,
                                      a_prev2=older, pd_target=target))
            term.append(task.soft_termination(state, f, command=anchor, ep_step=ep))
            obs = torch.cat((obs[:, 1:], task.obs(state, action)[:, None]), 1)
            previous, older = action, previous
        r, t = torch.stack(reward), torch.stack(term)
        discount = self.config.gamma**torch.arange(self.horizon, device=r.device)
        alive = (1-t).cumprod(0)
        prefix = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        bootstrap = self.critic(inputs[-1]).clamp(0., task.max_step_reward/(1-self.config.gamma))
        loss = -((discount[:, None]*prefix*r).sum(0)+self.config.gamma**self.horizon*alive[-1]*bootstrap).mean()
        return loss, torch.stack(inputs).detach(), r.detach(), t.detach()

    @torch.no_grad()
    def critic_targets(self, features, rewards, term):
        gamma = self.config.gamma
        mixing = getattr(self.config, "lam", .95)
        values = self.critic(features).clamp(0., self.task.max_step_reward/(1-gamma))
        carry, targets = values[-1], []
        for i in range(self.horizon-1, -1, -1):
            carry = rewards[i]+gamma*(1-term[i])*((1-mixing)*values[i+1]+mixing*carry)
            targets.append(carry)
        return torch.stack(targets[::-1])

    def update(self, replay, snapshots, timer=None, *, actor=True):
        phase = timer.phase if timer is not None else lambda _: nullcontext()
        with phase("replay_sample"):
            b = min(self.config.pi_batch, max(4, replay.size*replay.N))
            age, env = replay._sample_indices(b, 0, replay.size)
            row = replay._row(age)
            start = {key: replay.data[key][row, env] for key in
                     ("s", "a_prev", "a_prev2", "xi", "f", "ep_step", "startup_q")}
            index = torch.arange(self.hist-1, -1, -1, device=row.device)
            back = torch.minimum(index, torch.minimum(start["ep_step"], age)[:, None])
            rows = replay._row(age[:, None]-back)
            expected = start["ep_step"][:, None]-back
            # Replay 的计数和历史均以实际 Episode 内时钟确认，覆盖环回和提前终止。
            torch._assert_async((replay.data["ep_step"][rows, env[:, None]] == expected).all(),
                                "训练历史越过 Episode 边界或含无效转移")
            hist = {key: replay.data[key][rows, env[:, None]] for key in ("s", "a_prev")}
            anchor = snapshots.load(row, env)
            online = anchor.online.sum() if hasattr(anchor, "online") else row.new_tensor(b)
            offline = b-online
            sources = torch.stack((online, offline, ((online > 0) & (offline > 0)).long()))
            window = replay.sample_windows(min(self.config.wm_batch, max(4, replay.size*replay.N)), self.config.wm_window)
        with phase("wm_update"):
            w = self.world_loss(window)
            self.optimizers["wm"].zero_grad(set_to_none=True)
            w.backward()
            wm_norm = torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1., error_if_nonfinite=True)
            self.optimizers["wm"].step()
        with phase("actor_bptt"):
            self.wm.requires_grad_(False)
            self.critic.requires_grad_(False)
            try:
                with torch.set_grad_enabled(actor):
                    policy, features, r, term = self.imagination(start, hist, anchor)
                    grad = w.new_zeros(())
                    if actor:
                        self.optimizers["pi"].zero_grad(set_to_none=True)
                        policy.backward()
                        grad = torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 1., error_if_nonfinite=True)
                        self.optimizers["pi"].step()
            finally:
                self.wm.requires_grad_(True)
                self.critic.requires_grad_(True)
        with phase("critic_update"):
            wanted = self.critic_targets(features, r, term)
            critic, critic_norm = [], []
            for _ in range(self.config.critic_epochs):
                for indices in torch.randperm(b, device=age.device).tensor_split(min(b, self.config.critic_minibatches)):
                    error = (self.critic(features[:-1, indices])-wanted[:, indices]).square().mean()
                    self.optimizers["critic"].zero_grad(set_to_none=True)
                    error.backward()
                    norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
                    self.optimizers["critic"].step()
                    critic.append(error.detach())
                    critic_norm.append(norm)
        stats = torch.stack((w.detach(), policy.detach(), torch.stack(critic).mean(), grad,
                             wm_norm, torch.stack(critic_norm).mean()))
        torch._assert_async(stats.isfinite().all(), "训练更新出现非有限损失或梯度")
        torch._assert_async((grad > 0.) | (not actor), "Actor 未接收世界模型奖励梯度")
        return dict(zip(("wm_loss", "actor_loss", "critic_loss", "actor_gradient", "wm_gradient", "critic_gradient"), stats)), sources

    def save(self, path, iteration):
        path.parent.mkdir(parents=True, exist_ok=True)
        # 训练参数和 Adam 状态一并保存，CPU 载入检查无需访问当前设备。
        torch.save(dict(iteration=iteration, **{n: getattr(self, n).state_dict() for n in self.optimizers},
                        optimizer={n: op.state_dict() for n, op in self.optimizers.items()}), path)

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        for name, optimizer in self.optimizers.items():
            getattr(self, name).load_state_dict(state[name])
            optimizer.load_state_dict(state["optimizer"][name])
        return state["iteration"]
