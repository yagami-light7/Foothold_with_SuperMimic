"""M6.0 在线训练和 CUDA 前置验收，复用原 M5 的学习目标。"""

from argparse import ArgumentParser, Namespace
from contextlib import contextmanager
import csv
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import numpy as np
import torch

from roban_motion.m313_learning import Learner
from roban_motion.m313_reference import FUTURE, REWARD_FIELDS, StaticBank
from roban_motion.m313_reward import make_task
from roban_motion.m313_support import PhaseTiming
from roban_motion.m313_training import OfflineHistory, checked_physics

from ..buffer import ReplayBuffer
from ..control import bound_bootstrap, return_upper_bound
from ..mdp import flatten_state, normalize_xi, unflatten_state
from ..motion import CONTROL_DT
from ..roban import JOINT_NAMES
from .m4_task import make_m4_sim
from .m48_evaluation import save_archive
from .m50_reference import REFERENCE_ROOT, REPO
from .m52_orientation import tilt_angle
from .m411_hand import torso_local_points
from .m53_task import ArmKeypoints
from .m60_task import (ELBOW, GROUPS, OUTPUT, EpisodeSnapshots, OnlineReference, TrainingScene, clip_parameters,
                       config_for, effective_config, load_source, solver, training_clips)


DEVICE = 'cuda:0'
TRAIN_NAMES = ('F1', 'F2', 'F3')
PROGRESS_EXIT = 75
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch)/path.name
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        tmp.replace(path)


def update_info(path, key, value):
    contents = json.loads(path.read_text()) if path.exists() else {}
    contents[key] = value
    write_json(path, contents)


class StaticSnapshots(OfflineHistory):
    @property
    def provider(self):
        return self.p


def state_error_floor(device):
    return torch.tensor([.003]*3+[.005]*3+[.02]*3+[.05]*3+
                        [.003]*len(JOINT_NAMES)+[.05]*len(JOINT_NAMES), device=device)


def episode_flags(frame, limit, finite, fall, manual):
    reached = frame >= limit
    natural = reached & finite & ~fall
    truncated = ((reached & ~finite) | manual) & ~fall & ~natural
    return natural, truncated, fall | natural | truncated


def reference_end_tick(provider, clips):
    end = provider.bank.final_tick(clips)
    # 连续行走的时限只用于限制真实采样窗口，价值目标仍从末状态 Bootstrap。
    return torch.where(provider.finite[clips], end, torch.iinfo(end.dtype).max)


class OnlineLearner(Learner):
    def __init__(self, task, ck, pars, config):
        pars.lr, pars.critic_lr, pars.actor_lr = config['wm_lr'], config['critic_lr'], config['actor_lr']
        super().__init__(task, ck, pars, task.default_q.device)
        self.optimizers['pi'] = torch.optim.Adam(self.pi.parameters(), lr=pars.actor_lr, betas=(.9, .95))
        device = task.default_q.device
        self.error_floor = state_error_floor(device)
        self.value_upper = return_upper_bound(task.max_step_reward, pars.gamma)
        self.actor_bootstrap_beta = float(config.get('actor_bootstrap_beta', 1.))
        if not math.isfinite(self.actor_bootstrap_beta) or self.actor_bootstrap_beta < 0.:
            raise ValueError('Actor Bootstrap 系数必须是有限非负数')
        self.sample_audit = None

    def learning_rate(self, update):
        progress = min(1., update/self.config.lr_decay_iters)
        scale = .03 + .97*.5*(1+math.cos(math.pi*progress))
        for name, start in (('pi', self.config.actor_lr), ('wm', self.config.lr), ('critic', self.config.critic_lr)):
            self.optimizers[name].param_groups[0]['lr'] = start if name == 'pi' else start*scale

    def world_loss(self, window):
        s = unflatten_state(window['s'][:, 0])
        std = torch.maximum(self.wm.out_norm.std(), self.error_floor)
        errors = []
        for k in range(self.config.wm_window):
            s = self.wm.step(s, window['a_exec'][:, k], normalize_xi(window['xi'][:, k]))
            d = self.wm.state_error(s, unflatten_state(window['s1'][:, k])) / std
            errors.append(d.square().mean(-1))
        err = torch.stack(errors, 1)
        return (err*window['mask']).sum()/len(err)

    def sample(self, replay, snapshots, batch=None, *, record=False, actor=True):
        goal_count = batch or self.config.pi_batch
        starts, histories, tickets = [], [], []
        have = 0
        for _ in range(100):
            s, h, (rows, envs, history_rows) = replay.sample_starts(2*goal_count, self.hist, return_indices=True)
            ends = snapshots.provider.bank.final_tick(snapshots.keys[rows, envs, 2])
            allowed = s['f']+self.horizon <= ends
            if hasattr(replay, 'imagination_allowed'):
                allowed &= replay.imagination_allowed[rows, envs]
            chosen = allowed.nonzero(as_tuple=True)[0][:goal_count-have]
            if len(chosen):
                replay_episodes = snapshots.keys[history_rows[chosen], envs[chosen, None], 1]
                episode = snapshots.keys[rows[chosen], envs[chosen], 1]
                torch._assert_async((replay_episodes == episode[:, None]).all(), 'Actor 历史跨越在线 Episode')
                starts.append({k: x[chosen] for k, x in s.items()})
                histories.append({k: x[chosen] for k, x in h.items()})
                tickets.append(torch.stack((rows[chosen], envs[chosen])))
                have += len(chosen)
            if have == goal_count:
                cat = lambda rows: {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
                row, env = torch.cat(tickets, 1)
                ticket = snapshots.load(row, env)
                s, h = cat(starts), cat(histories)
                torch._assert_async((ticket.first == s['f']).all(), 'Replay 采集时钟与快照不符')
                if record and self.sample_audit is not None:
                    self.sample_audit('actor', ticket.clip, index=(row, env), actor=actor)
                if record and getattr(self, 'measure_reward_gap', False):
                    s['recorded_reward'] = replay.data['r'][row, env]
                return s, h, ticket
        raise RuntimeError('没有足够的本 Episode 内 16 步想象起点')

    def simulation(self, start, history, ticket, end, *, task=None):
        task = task or self.task
        f, ep = start['f'], start['ep_step']
        state, xi = unflatten_state(start['s']), normalize_xi(start['xi'])
        with torch.no_grad():
            obs = task.goals.obs(task, unflatten_state(history['s']), history['a_prev'], history['xi'], history['f'], ticket)
        obs = task.add_noise(obs)
        goal = task.goals.goal(state, f, ep, ticket)
        previous, older = start['a_prev'], start['a_prev2']
        states, goals, fs, eps = [state], [goal], [f], [ep]
        actions, lasts, older_actions, targets = [], [], [], []
        for _ in range(self.horizon):
            action = self.pi(obs, goal)
            target = task.executed_target(action, start['startup_q'], ep)
            state = self.wm.step(state, task.effective_action(target), xi)
            f, ep = f+1, ep+1
            o = task.add_noise(task.goals.obs(task, state, action, start['xi'], f, ticket))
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
        flat = lambda x: torch.stack(x).flatten(0, 1)
        state_all = tuple(flat(s) for s in zip(*states, strict=True))
        post = tuple(x[len(f):] for x in state_all)
        post_frame, steps = flat(fs[1:]), flat(eps[1:])
        reward = task.reward(post, post_frame, flat(actions), flat(lasts), command=ticket.repeat(self.horizon),
                             ep_step=steps, a_prev2=flat(older_actions), pd_target=flat(targets)).view(self.horizon, -1)
        soft = task.soft_termination(post, post_frame, ep_step=steps).view_as(reward)
        terminal = torch.where(torch.stack(fs[1:]) >= end, 1., soft)
        alive = (1.-terminal).cumprod(0)
        prefix = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        discount = self.config.gamma**torch.arange(self.horizon, device=f.device, dtype=torch.float32)
        critic_end = torch.cat((task.critic_features(state, f, xi, command=ticket, ep_step=ep), goal), -1)
        bootstrap = (self.config.gamma**self.horizon)*alive[-1]*bound_bootstrap(self.critic(critic_end), self.value_upper)
        immediate = (discount[:, None]*prefix*reward).sum(0)
        with torch.no_grad():
            features = task.critic_features(tuple(x.detach() for x in state_all), flat(fs),
                                            xi.repeat(self.horizon+1, 1), command=ticket.repeat(self.horizon+1),
                                            ep_step=flat(eps))
            features = torch.cat((features, flat(goals).detach()), -1).view(self.horizon+1, len(f), -1)
        return self.actor_objective(immediate, bootstrap), features, reward, terminal, immediate, bootstrap

    def actor_objective(self, immediate, bootstrap):
        # 保留原系数下的运算顺序。零系数时省去末端价值的反传。
        if self.actor_bootstrap_beta == 1.:
            return -(immediate+bootstrap).mean()
        if self.actor_bootstrap_beta == 0.:
            return -immediate.mean()
        return -(immediate+self.actor_bootstrap_beta*bootstrap).mean()

    def actor_gradient_metrics(self, immediate, bootstrap):
        parameters = tuple(self.pi.parameters())
        reward = torch.autograd.grad(-immediate.mean(), parameters, retain_graph=True, allow_unused=True)
        terminal = torch.autograd.grad(-bootstrap.mean(), parameters, retain_graph=True, allow_unused=True)
        zero = immediate.new_zeros(())
        rn = sum((v.square().sum() for v in reward if v is not None), zero).sqrt()
        bn = sum((v.square().sum() for v in terminal if v is not None), zero).sqrt()
        dot = sum(((a*b).sum() for a, b in zip(reward, terminal, strict=True)
                   if a is not None and b is not None), zero)
        weighted = self.actor_bootstrap_beta*bn
        return dict(actor_reward_gradnorm=rn.detach(), actor_bootstrap_gradnorm=bn.detach(),
                    actor_weighted_bootstrap_gradnorm=weighted.detach(),
                    actor_bootstrap_reward_ratio=(weighted/rn.clamp_min(1e-20)).detach(),
                    actor_raw_bootstrap_reward_ratio=(bn/rn.clamp_min(1e-20)).detach(),
                    actor_grad_cosine=(dot/(rn*bn).clamp_min(1e-20)).detach())

    @torch.no_grad()
    def critic_targets(self, features, reward, done):
        # 沿用 M5 的单侧 Bootstrap 上界，负价值仍参与 λ-return。
        values = bound_bootstrap(self.critic(features), self.value_upper)
        gamma, lam = self.config.gamma, self.config.lam
        last, result = values[-1], []
        for k in range(self.horizon-1, -1, -1):
            last = reward[k]+gamma*(1-done[k])*((1-lam)*values[k+1]+lam*last)
            result.append(last)
        return torch.stack(result[::-1])

    def update(self, replay, snapshots, timing, *, actor=True, gradient_audit=False, fixed_actor_audit=None):
        p = self.config
        for _ in range(p.wm_batches):
            with timing.phase('wm_update'):
                sampled = replay.sample_windows(p.wm_batch, p.wm_window, return_indices=self.sample_audit is not None)
                if self.sample_audit is None:
                    window = sampled
                else:
                    window, index = sampled
                    keys = snapshots.keys[index]
                    torch._assert_async(((keys[..., 1] == keys[:, :1, 1]) | (window['mask'] == 0)).all(),
                                        'WM 有效窗跨越在线 Episode')
                    if replay._has_gaps:
                        torch._assert_async(((replay.data['ep_step'][index] >= 0) | (window['mask'] == 0)).all(),
                                            '无效转移进入 WM 训练窗')
                    self.sample_audit('wm', keys[..., 2], window['mask'], index=index)
                w = self.world_loss(window)
                self.optimizers['wm'].zero_grad(set_to_none=True)
                torch._assert_async(w.isfinite(), 'WM Loss 非有限')
                w.backward()
                wn = torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1., error_if_nonfinite=True)
                self.optimizers['wm'].step()
        with timing.phase('snapshot_read'):
            start, history, ticket = self.sample(replay, snapshots, record=True, actor=actor)
        self.wm.requires_grad_(False)
        self.critic.requires_grad_(False)
        metrics = {}
        try:
            if fixed_actor_audit is not None:
                metrics.update(fixed_actor_audit(self))
            with timing.phase('actor_bptt'), torch.set_grad_enabled(actor):
                end = reference_end_tick(snapshots.provider, ticket.clip)
                loss, x, r, d, immediate, bootstrap = self.simulation(start, history, ticket, end)
                torch._assert_async(loss.isfinite(), 'Actor Loss 非有限')
                if 'recorded_reward' in start:
                    metrics.update(real_rew_at_actor_starts=start['recorded_reward'].mean().detach(),
                                   imag_real_reward_gap=(r[0].detach()-start['recorded_reward']).mean())
                pn = loss.new_zeros(())
                if actor:
                    if gradient_audit:
                        metrics.update(self.actor_gradient_metrics(immediate, bootstrap))
                        before = [p.detach().clone() for p in self.pi.parameters()]
                    self.optimizers['pi'].zero_grad(set_to_none=True)
                    loss.backward()
                    pn = torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 1., error_if_nonfinite=True)
                    torch.nn.utils.clip_grad_value_(self.pi.parameters(), .1)
                    self.optimizers['pi'].step()
                    if gradient_audit:
                        metrics['actor_update_norm'] = sum(
                            (p.detach()-q).square().sum() for p, q in zip(self.pi.parameters(), before, strict=True)
                        ).sqrt()
        finally:
            self.wm.requires_grad_(True)
            self.critic.requires_grad_(True)
        with timing.phase('critic_update'):
            self.critic.norm.update(x)
            y = self.critic_targets(x, r.detach(), d.detach())
            x, y = x[:-1].flatten(0, 1), y.flatten()
            critic_loss, critic_grad = [], []
            for _ in range(p.critic_epochs):
                for ids in torch.randperm(len(x), device=x.device).chunk(p.critic_minibatches):
                    v = (self.critic(x[ids])-y[ids]).square().mean()
                    torch._assert_async(v.isfinite(), 'Critic Loss 非有限')
                    self.optimizers['critic'].zero_grad(set_to_none=True)
                    v.backward()
                    vn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
                    self.optimizers['critic'].step()
                    critic_loss.append(v.detach())
                    critic_grad.append(vn)
        return dict(wm_loss=w.detach()/p.wm_window, pi_loss=loss.detach(), v_loss=torch.stack(critic_loss).mean(),
                    wm_gradnorm=wn, pi_gradnorm=pn, critic_gradnorm=torch.stack(critic_grad).mean(),
                    imag_rew=r.detach().mean(), actor_imagined_return=immediate.detach().mean(),
                    critic_target=y.mean(), actor_bootstrap=bootstrap.detach().mean(),
                    online_sample_ratio=ticket.online.float().mean()) | metrics


@torch.no_grad()
def make_bank(source, motion, cpu, commands, lengths, *, initial=None):
    """静态库与 R2 的派生节点逐帧同源并驻留内存。"""
    runtime = OnlineReference(source, motion, cpu, len(lengths), motion.q.device, commands, lengths,
                              [True]*len(lengths))
    ids, g = runtime.provider.envs, runtime.generator
    frames = motion.clip_start if initial is None else motion.clip_start[initial]
    runtime.reset(ids, ids, motion.ref_state(frames))
    samples = []
    limits = runtime.lengths
    for k in range(max(lengths)+1):
        ticket = runtime.provider.issue(g.ring.head.clone())
        tick = ticket.first[:, None]
        samples.append(ticket.reader(ticket, tick, torch.zeros_like(tick))[:, 0])
        if k < max(lengths):
            runtime.advance(k < limits)
    tracks = torch.stack(samples, 1)
    records = torch.cat([tracks[i, :n+1] for i, n in enumerate(lengths)])
    first = torch.tensor([0, *(np.cumsum([n+1 for n in lengths[:-1]]).tolist())], device=records.device)
    return StaticBank(records, first, first+limits, online_semantics=True)


class Collector:
    isolate_reference = False
    isolate_physics = False
    collection_stop = None

    def __init__(self, sim, runtime, original, learner, pars, timing, fault, *, solver_torque=False):
        self.sim, self.ref, self.original = sim, runtime, original
        self.task, self.learner, self.timing, self.fault = runtime.task, learner, timing, fault
        devices = sim.device
        self.replay = ReplayBuffer(pars.buffer_steps, sim.N, devices, action_context=True)
        self.snapshots = (EpisodeSnapshots(runtime.provider, pars.buffer_steps) if runtime.generator is not None
                          else StaticSnapshots(runtime.provider, pars.buffer_steps))
        self.history = torch.zeros(sim.N, pars.hist, self.task.obs_dim, device=devices)
        self.pars = pars
        self.counts = torch.zeros(3, dtype=torch.long, device=devices)
        self.totals = torch.zeros(10, dtype=torch.float64, device=devices)
        self.audits = torch.zeros(3, device=devices)
        self.steps = 0
        self.valid_total = 0
        self.last_valid_count = sim.N
        if self.isolate_reference:
            self.replay.imagination_allowed = torch.ones_like(self.replay.data['done'])
        self.episode_lengths = torch.zeros(2, dtype=torch.float64, device=devices)
        self.torque_probe = None
        if solver_torque:
            from .m4_dynamics import SolverReadback
            self.torque_probe = SolverReadback(sim)
        self.reset(runtime.provider.envs)

    def record_transition(self, ticket, f, end, fall, terms, *, timeout=None):
        self.counts.scatter_add_(0, ticket.clip, torch.ones_like(f))

    @torch.no_grad()
    def reset(self, ids):
        f, clips = self.sim.sample_frames(len(ids))
        self.sim.reset(ids, f)
        nominal = self.sim.motion.ref_state(f)
        self.ref.reset(ids, clips, nominal)
        self.sim.f[ids] = 0

    @torch.no_grad()
    def step(self, *, actor, audit=False, force_reset=False):
        sim, task, t = self.sim, self.task, self.timing
        with t.phase('state'):
            before = sim.state()
            f, xi, previous = sim.ep_step.clone(), sim.xi, sim.a_prev.clone()
        with t.phase('reference_query_cache'):
            ticket = self.ref.provider.issue(f)
        with t.phase('actor_goal_policy'):
            obs = task.add_noise(task.goals.obs(task, before, previous, xi, f, ticket))
            goal = task.goals.goal(before, f, f, ticket)
            self.history = torch.where((f == 0)[:, None, None], obs[:, None],
                                       torch.cat((self.history[:, 1:], obs[:, None]), 1))
            if actor:
                self.learner.pi.obs_norm.update(obs)
                self.learner.pi.goal_norm.update(goal)
            raw = self.learner.pi(self.history, goal, action_noise=self.pars.action_noise)
            pd = sim.pd_target(raw)
        with t.phase('newton_physics'):
            physical_bad = ticket.envs[:0]
            try:
                options = {'isolate_recoverable': True} if self.isolate_physics else {}
                after, valid = checked_physics(sim, before, pd, **options)
            except FloatingPointError as exc:
                self.save_fault(before, sim.state(), raw, pd, ticket, str(exc), phase='physics')
                raise
        if valid is not None and not bool(valid.all()):
            physical_bad = (~valid).nonzero().flatten()
            if not self.isolate_physics:
                self.save_fault(before, after, raw, pd, ticket, '物理守卫拒绝转移',
                                invalid=physical_bad.tolist(), phase='physics')
                raise FloatingPointError('M6.0 物理转移无效，已在 Replay 写入前拦截')
            self.record_isolated_physics(before, after, raw, pd, ticket, physical_bad)
            # 占位状态仅供批量张量运算，失效行从采集、回放及归一化中剔除。
            after = tuple(torch.where(valid.view(-1, *([1]*(x.ndim-1))), x, old)
                          for x,old in zip(after,before,strict=True))
        with t.phase('reward'):
            context, fields = sim.action_context(pd, previous)
            saved = flatten_state(after)
            af = unflatten_state(saved)
            reward, terms = task.reward(af, f+1, raw, previous, terms=True, command=ticket, ep_step=f+1, **context)
            torch._assert_async(saved.isfinite().all() & reward.isfinite().all(), 'M6.0 状态或真实 Reward 非有限')
            fall = task.termination(after, f+1)
            manual = (ticket.envs == 0) & force_reset
            end, timeout, reset = episode_flags(f+1, self.ref.lengths[ticket.clip],
                                               self.ref.finite[ticket.clip], fall, manual)
            reset[physical_bad] = True
            fall[physical_bad] = False
            end[physical_bad] = False
            timeout[physical_bad] = False
        with t.phase('snapshot_publish'):
            row = self.replay.ptr
            self.snapshots.add(ticket)
        if audit:
            with t.phase('independent_replay_audit'):
                restored = self.snapshots.load(torch.full_like(f, row), ticket.envs)
                a = task.goals.goal(before, f, f, restored)
                b = task.reward(af, f+1, raw, previous, command=restored, ep_step=f+1, **context)
                c = task.critic_features(before, f, normalize_xi(xi), command=ticket, ep_step=f)
                d = task.critic_features(before, f, normalize_xi(xi), command=restored, ep_step=f)
                err = torch.stack(((a-goal).abs().max(), (b-reward).abs().max(), (c-d).abs().max()))
                torch._assert_async((err <= 2e-6).all(), '同状态在线与 Replay 参考不一致')
                self.audits = torch.maximum(self.audits, err)
        usable = None
        self.last_valid_count = sim.N
        if self.isolate_reference:
            # 先冻结合法历史节点，再补下一窗口。被拒绝的转移在提交前标成不可采样。
            with t.phase('reference_generation'):
                failed = self.ref.advance(~reset)
            if len(physical_bad):
                # 两组环境互斥，物理拒绝行不会推进到下一参考窗。
                failed = torch.cat((failed, physical_bad))
            self.replay.imagination_allowed[row].fill_(True)
            if len(failed):
                usable = torch.ones_like(reset)
                usable[failed] = False
                self.last_valid_count -= len(failed)
                reset |= ~usable
                recent = (row-torch.arange(self.pars.horizon, device=f.device)) % self.pars.buffer_steps
                same = self.snapshots.keys[recent[:, None], failed, 1] == ticket.episode[failed]
                self.replay.imagination_allowed[recent[:, None], failed] &= ~same
                self.replay.imagination_allowed[row, failed] = False
        mask = {} if usable is None else {'valid': usable}
        self.replay.add(dict(s=flatten_state(before), s1=saved, f=f, ep_step=f, xi=xi, a=raw,
                             a_prev=previous, r=reward, term=fall, done=reset, timeout=timeout, **fields, **mask))
        self.valid_total += self.last_valid_count
        with t.phase('normalizer_stats'):
            take = (lambda x: x) if usable is None else (lambda x: x[usable])
            wm = self.learner.wm
            if self.last_valid_count:
                wm.in_norm.update(wm.inputs(tuple(map(take, before)), take(fields['a_exec']), normalize_xi(take(xi))))
                wm.out_norm.update(wm.targets(tuple(map(take, before)), tuple(map(take, af))))
            self.record_transition(ticket, f, end, fall, terms, timeout=timeout, **mask)
            if self.torque_probe is None:
                torque = (task.kp*(pd-after[4])-task.kd*after[5]).abs() >= task.effort
            else:
                probe = self.torque_probe
                torque = probe.torque[:, probe.dofs].abs() >= .98*task.effort
            dq = torch.maximum(task.kin.q_lo-after[4], after[4]-task.kin.q_hi)
            self.totals += torch.stack((take(fall).sum(), take(end).sum(), take(timeout).sum(), take(reward).sum(),
                                       task.target_clip_mask(raw).float().mean(), torque.float().mean(),
                                       (dq > 1e-5).any(-1).float().mean(), take(ticket.online).sum(),
                                       take(terms['foot_rmse']).square().sum(),
                                       take(terms['root_position_error']).square().sum()))
            self.episode_lengths += torch.stack((take((f+1)*reset).sum(), take(reset).sum()))
        sim.ep_step, sim.f, sim.a_prev = f+1, f+1, raw.clone()
        ids = ticket.envs[reset]
        try:
            if not self.isolate_reference:
                with t.phase('reference_generation'):
                    self.ref.advance(~reset)
            if len(ids):
                with t.phase('reset_refill'):
                    self.reset(ids)
        except FloatingPointError as exc:
            self.save_fault(before, after, raw, pd, ticket, str(exc), phase='reference')
            raise
        self.steps += 1
        return self.replay

    def save_fault(self, before, after, action, target, ticket, reason, *, rows=None, **details):
        if self.fault is not None:
            arrays = dict(state=flatten_state(before), next=flatten_state(after), pd=target, action=action,
                          clip=ticket.clip, frame=ticket.first, episode=ticket.episode, version=ticket.versions)
            save_archive(self.fault, dict(step=self.steps, reason=reason, **details),
                         {key: (x if rows is None else x[rows]).detach().cpu().numpy()
                          for key, x in arrays.items() if x is not None})

    def metrics(self):
        falls, ends, manual, total_reward, clamp, torque, over, online, fsum, rsum = self.totals.tolist()
        n = self.valid_total
        lengths = self.episode_lengths.tolist()
        return dict(valid_transitions=n, online_transitions=int(online), reset_counts=self.sim.reset_counts.tolist(),
                    perturbed_resets=self.sim.perturbed_counts.tolist(), transition_counts=self.counts.tolist(),
                    falls=int(falls), reference_ends=int(ends), timeout=int(manual),
                    reward=total_reward/max(n, 1)/self.task.max_step_reward,
                    episode_len=lengths[0]/max(lengths[1], 1), pd_target_clamp=clamp/max(self.steps, 1),
                    **{('torque_saturation' if self.torque_probe else 'pd_request_saturation'):
                       torque/max(self.steps, 1)}, limit_frames=over/max(self.steps, 1),
                    foot_rmse_m=math.sqrt(fsum/max(n, 1)), root_rmse_m=math.sqrt(rsum/max(n, 1)),
                    replay_parity=self.audits.tolist())


@contextmanager
def scene(group, cfg, root, cpu, *, bank=None, fault=None, timing=None, solver_torque=False, setup=None):
    from isaaclab.app import launch_simulation
    from roban_motion.m312_rollout import _warmup

    timing = timing or PhaseTiming(DEVICE)
    ck, pars, motion, original = load_source(group, cfg, DEVICE, root)
    commands, lengths = clip_parameters(training_clips())
    physics = make_m4_sim(DEVICE, pars)
    args = Namespace(device=DEVICE, visualizer=None, headless=True)
    with launch_simulation(physics, args):
        start = perf_counter()
        torch.manual_seed(cfg['seed'])
        sim = TrainingScene(physics, cfg['num_envs'], motion, original, gamma=pars.gamma, seed=cfg['seed'],
                            goals=original.goals)
        warm = _warmup(sim, DEVICE)
        if setup is None:
            runtime = OnlineReference(original, motion, cpu, sim.N, DEVICE, commands, lengths,
                                      [True]*len(lengths), bank=bank)
            learner = OnlineLearner(runtime.task, ck, pars, cfg)
            collector = Collector(sim, runtime, original, learner, pars, timing, fault, solver_torque=solver_torque)
        else:
            collector = setup(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque)
        torch.cuda.synchronize()
        yield collector, ck, perf_counter()-start, warm


def training_state(learner):
    return {name: getattr(learner, name).state_dict() for name in ('pi', 'wm', 'critic')}


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch)/path.name
        torch.save(payload, tmp)
        tmp.replace(path)


def link_checkpoint(source, dest):
    with TemporaryDirectory(dir=dest.parent) as scratch:
        tmp = Path(scratch)/dest.name
        tmp.hardlink_to(source)
        tmp.replace(dest)


def restore_models(learner, saved):
    for key in ('pi', 'wm', 'critic'):
        getattr(learner, key).load_state_dict(saved[key])
        learner.optimizers[key].load_state_dict(saved['optimizer'][key])


def restore_training(collector, saved):
    restore_models(collector.learner, saved)
    torch.set_rng_state(saved['rng_cpu'])
    torch.cuda.set_rng_state(saved['rng_cuda'])
    collector.sim.restore_curriculum(saved['reset_rng'])
    if 'sampling_state' in saved['progress']:
        collector.restore_sampling(saved['progress']['sampling_state'])
    collector.reset(collector.ref.provider.envs)


def dependencies():
    result = dict(torch=torch.__version__)
    for pkg in ('warp-lang', 'newton', 'mujoco', 'isaaclab', 'isaaclab-newton'):
        try:
            result[pkg] = version(pkg)
        except PackageNotFoundError:
            result[pkg] = None
    return result


def telemetry():
    import warp as wp

    query = ('memory.used', 'memory.total', 'utilization.gpu')
    raw = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu='+','.join(query),
                                   '--format=csv,noheader,nounits'], text=True)
    memory, total, usage = (float(x) for x in raw.strip().split(','))
    reserved = torch.cuda.memory_reserved()/2**20
    get_warp = getattr(wp, 'get_mempool_used_mem_current', None)
    return dict(gpu_used_mib=memory, gpu_total_mib=total, gpu_util_percent=usage,
                torch_allocated_mib=torch.cuda.memory_allocated()/2**20, torch_reserved_mib=reserved,
                torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                non_torch_mib=max(0., memory-reserved),
                warp_pool_mib=None if get_warp is None else float(get_warp(DEVICE))/2**20)


def snapshot_stats(collector):
    snap = collector.snapshots
    result = dict(replay_bytes=sum(x.numel()*x.element_size() for x in collector.replay.data.values()),
                  snapshot_bytes=snap.nbytes)
    if hasattr(snap, 'counts'):
        result.update(snap.counts())
    if collector.ref.generator is not None:
        g = collector.ref.generator
        result.update(reference_metrics=g.metrics.sum(0).tolist(),
                      solver_levels=g.solver.level_counts.tolist(),
                      reference_cache_computed=int(collector.ref.provider.cache.computed))
    return result


@torch.no_grad()
def prediction_metrics(collector):
    """在连续真实动作上抽样审计多步误差与同快照奖励差。"""
    learner, replay, snapshots = collector.learner, collector.replay, collector.snapshots
    task = learner.task
    device = replay.data['s'].device
    width = 16
    with torch.random.fork_rng(devices=[device]):
        if replay.size < width:
            return {}
        age, env = replay._sample_indices(128, 0, replay.size-width+1)
        rows = replay._row(age[:, None]+torch.arange(width, device=device))
        keys = snapshots.keys[rows, env[:, None]]
        keep = (keys[:, :, 1] == keys[:, :1, 1]).all(1)
        if replay._has_gaps:
            keep &= (replay.data['ep_step'][rows, env[:, None]] >= 0).all(1)
        if not bool(keep.any()):
            raise RuntimeError('WM 诊断没有完整的 16 步真实窗口')
        rows, env = rows[keep], env[keep]
        idx = rows, env[:, None]
        fields = ('s', 's1', 'a', 'a_exec', 'a_prev', 'a_prev2', 'pd_target', 'xi', 'f', 'r')
        window = {key: replay.data[key][idx] for key in fields}
        ticket = snapshots.load(rows[:, 0], env)
        state = unflatten_state(window['s'][:, 0])
        values = {}
        parameter_bins = collector.requested_bins(ticket.clip) if hasattr(collector, 'requested_bins') else None
        arm = ArmKeypoints(task.kin)
        def kinematics(x):
            bp, br, _, omega = task.kin.forward(*x)
            foot_r = br[:, task.motion.foot_indices]
            foot = bp[:, task.motion.foot_indices]+(foot_r@task.motion.sole_offsets[..., None]).squeeze(-1)
            hand = torso_local_points(x[0], x[1], bp[:, task.hand_ids])
            elbow = torso_local_points(x[0], x[1], arm.elbows(bp, br))
            return foot, foot_r, omega[:, task.motion.foot_indices], hand, elbow

        rms = lambda x: float(x.square().mean().sqrt())
        for i in range(width):
            ix = i+1
            state = learner.wm.step(state, window['a_exec'][:, i], normalize_xi(window['xi'][:, i]))
            if ix not in (1, 4, 8, 16):
                continue
            observed = unflatten_state(window['s1'][:, i])
            norm = torch.maximum(learner.wm.out_norm.std(), learner.error_floor)
            error = learner.wm.state_error(state, observed)/norm
            foot, rotation, angular, hand, elbow = kinematics(state)
            rf, rr, rw, rh, re = kinematics(observed)
            yaw = lambda r: torch.atan2(r[..., 1, 0], r[..., 0, 0])
            angle = yaw(rotation)-yaw(rr)
            f = window['f'][:, i]+1
            predicted = task.reward(state, f, window['a'][:, i], window['a_prev'][:, i], command=ticket,
                                    ep_step=f, a_prev2=window['a_prev2'][:, i], pd_target=window['pd_target'][:, i])
            values[f'step{ix}'] = dict(normalized=rms(error), root_m=rms((state[0]-observed[0]).norm(dim=-1)),
                                       root_orientation_deg=rms(torch.acos(((state[1]*observed[1]).sum((-1,-2))-1)
                                                                           .mul(.5).clamp(-1, 1)).rad2deg()),
                                       root_tilt_deg=rms(tilt_angle(state[1], observed[1]).rad2deg()),
                                       q_rad=rms(state[4]-observed[4]), qd_rad_s=rms(state[5]-observed[5]),
                                       foot_m=rms((foot-rf).norm(dim=-1)),
                                       foot_yaw_deg=rms(torch.atan2(angle.sin(), angle.cos()).rad2deg()),
                                       foot_angular_rad_s=rms((angular-rw).norm(dim=-1)),
                                       hand_m=rms((hand-rh).norm(dim=-1)), elbow_m=rms((elbow-re).norm(dim=-1)),
                                       reward_gap=rms(predicted-window['r'][:, i]))
            if parameter_bins is not None:
                energy = error.square().mean(-1)
                count = torch.zeros(collector.bin_count, device=device)
                sums = torch.zeros_like(count)
                count.index_add_(0, parameter_bins, torch.ones_like(energy))
                sums.index_add_(0, parameter_bins, energy)
                values[f'step{ix}']['parameter_bins'] = [
                    dict(count=int(n), normalized=math.sqrt(e/n) if n else None)
                    for n, e in zip(count.tolist(), sums.tolist(), strict=True)]
        return values


def parity(collector):
    learner, replay, snapshots = collector.learner, collector.replay, collector.snapshots
    fast, raw = learner.task, make_task(collector.original, layered=False, shared=False)
    start, hist, ticket = learner.sample(replay, snapshots, batch=8)
    f, state = start['f'], unflatten_state(start['s'])
    xi = normalize_xi(start['xi'])
    goals = lambda task: (task.goals.goal(state, f, f, ticket),
                          task.critic_features(state, f, xi, command=ticket, ep_step=f))
    lhs, rhs = goals(fast), goals(raw)
    goal_errors = [float((a-b).abs().max()) for a, b in zip(lhs, rhs, strict=True)]
    for a, b in zip(lhs, rhs, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-6)
    fields = (*REWARD_FIELDS, 'root_v', 'root_w', 'qd')
    node = ticket.sample(f[:, None], fields)
    ref = [node[key][:, 0] for key in ('root_p', 'root_R', 'root_v', 'root_w', 'q', 'qd')]
    kinematics = raw.kin.forward(*ref)
    arm = ArmKeypoints(raw.kin)
    elbow = torso_local_points(ref[0], ref[1], arm.elbows(*kinematics[:2]))
    hand = torso_local_points(ref[0], ref[1], kinematics[0][:, raw.hand_ids])
    omega = kinematics[3][:, raw.motion.foot_indices]
    derived = ((elbow, node[ELBOW][:, 0]), (hand, node['hand'][:, 0]), (omega, node['foot_w'][:, 0]))
    for a, b in derived:
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
    _, _, (rows, envs, _) = replay.sample_starts(8, learner.hist, return_indices=True)
    recorded = {k: replay.data[k][rows, envs] for k in
                ('s1', 'f', 'a', 'a_prev', 'a_prev2', 'pd_target', 'r')}
    snapshot = snapshots.load(rows, envs)
    step = recorded['f']+1
    with torch.no_grad():
        candidate, ref_terms = (task.reward(unflatten_state(recorded['s1']), step, recorded['a'],
                                            recorded['a_prev'], True, command=snapshot, ep_step=step,
                                            a_prev2=recorded['a_prev2'], pd_target=recorded['pd_target'])
                                for task in (fast, raw))
    torch.testing.assert_close(candidate[0], ref_terms[0], atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(candidate[0], recorded['r'], atol=3e-6, rtol=3e-5)
    component = max(float((candidate[1][k]-ref_terms[1][k]).abs().max())
                    for k in candidate[1] if k.endswith('_contribution'))
    end = reference_end_tick(snapshots.provider, ticket.clip)
    grad = []
    for task in (fast, raw):
        with torch.random.fork_rng(devices=[f.device]):
            objective, _, reward, done, _, _ = learner.simulation(start, hist, ticket, end, task=task)
            coefficients = torch.autograd.grad(objective, tuple(learner.pi.parameters()), allow_unused=True)
            vector = torch.cat([x.flatten() for x in coefficients if x is not None])
            grad.append((objective.detach(), reward.detach(), done.detach(), vector.detach()))
    for a, b in zip(grad[0], grad[1], strict=True):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)
    return dict(
        actor_goal_max=goal_errors[0], critic_goal_max=goal_errors[1],
        reference_elbow_max=float((elbow-node[ELBOW][:, 0]).abs().max()),
        reference_hand_max=float((hand-node['hand'][:, 0]).abs().max()),
        reference_foot_w_max=float((omega-node['foot_w'][:, 0]).abs().max()),
        reward_max=float((candidate[0]-ref_terms[0]).abs().max()), reward_component_max=component,
        bptt_loss_diff=float((grad[0][0]-grad[1][0]).abs()), bptt_grad_max=float((grad[0][3]-grad[1][3]).abs().max()),
        bptt_grad_cosine=float(torch.nn.functional.cosine_similarity(grad[0][3], grad[1][3], dim=0)),
        bptt_grad_norm=float(grad[0][3].norm()), real_replay_max=collector.audits.tolist())


def test_snapshot_reuse(collector):
    old = collector.replay.ptr
    provider, snap = collector.ref.provider, collector.snapshots
    ids = provider.envs
    f = collector.sim.ep_step.clone()
    live = provider.issue(f)
    ticks = f[:, None] + torch.arange(FUTURE+1, device=f.device)
    before = live.sample(ticks, (*REWARD_FIELDS, ELBOW))
    collector.step(actor=False, audit=True, force_reset=True)
    replay = snap.load(torch.full_like(ids, old), ids)
    later = replay.sample(ticks, (*REWARD_FIELDS, ELBOW))
    for name in before:
        torch.testing.assert_close(before[name], later[name], atol=0, rtol=0)
    torch._assert_async((provider.episode[0] == live.episode[0]+1) &
                        (provider.episode[1:] >= live.episode[1:]).all(), '独立 Reset 未推进 Episode')
    torch._assert_async((later['q'].isfinite() & later['foot_p'].isfinite().all()).all(), '历史节点非有限')
    return dict(nodes=FUTURE+1, fields=len(later), after_reset_exact=True)


def checkpoint_roundtrip(collector, directory=None):
    learner = collector.learner
    with TemporaryDirectory(dir=directory) as scratch:
        path = Path(scratch)/'validation.pt'
        at = perf_counter()
        save_checkpoint(path, training_state(learner) | dict(optimizer={n: x.state_dict()
                                                                      for n, x in learner.optimizers.items()}))
        write_seconds = perf_counter()-at
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        restored = OnlineLearner(learner.task, state, collector.pars,
                                 dict(wm_lr=collector.pars.lr, critic_lr=collector.pars.critic_lr,
                                      actor_lr=collector.pars.actor_lr))
        restore_models(restored, state)
        for key, model in training_state(restored).items():
            for name, value in model.items():
                torch.testing.assert_close(value.cpu(), state[key][name], atol=0, rtol=0)
        return write_seconds


def smoke(group, cfg, root, cpu, out, *, correct=False, setup=None, describe=effective_config, exercise=None):
    from .m60_evaluation import cast_audit

    audit = []
    with cast_audit(audit), scene(group, cfg, root, cpu, fault=out/f'{group}_fault.npz', setup=setup) as (
            collector, ck, init, warm):
        learner, timing = collector.learner, collector.timing
        timing.on = False
        versions = {key: value._version for key, value in learner.pi.state_dict().items()}
        for k in range(collector.pars.warmup_steps):
            collector.step(actor=False, audit=k in (0, collector.pars.warmup_steps-1))
        archive = test_snapshot_reuse(collector)
        adaptation = [learner.update(collector.replay, collector.snapshots, timing, actor=False) for _ in range(2)]
        if any(learner.pi.state_dict()[key]._version != v for key, v in versions.items()):
            raise RuntimeError('前置适应期间 Actor 或 Normalizer 被更新')
        torch._assert_async((adaptation[-1]['wm_gradnorm'] > 0) & (adaptation[-1]['critic_gradnorm'] > 0),
                            '适应阶段需要有效 WM/Critic 更新')
        verification = {} if exercise is None else exercise(collector)
        audit_data = parity(collector) if correct else None
        joint = []
        for k in range(2):
            for _ in range(3 if k else 2):
                collector.step(actor=True)
            joint.append(learner.update(collector.replay, collector.snapshots, timing, gradient_audit=correct and k == 0))
        torch.cuda.synchronize()
        record = {key: float(value) for key, value in joint[-1].items()}
        if not record['pi_gradnorm'] > 0. or not all(math.isfinite(v) for v in record.values()):
            raise RuntimeError('冒烟联合更新未得到有效 Actor 梯度')
        details = collector.metrics()
        if details['valid_transitions'] != details['online_transitions'] or (
                setup is None and any(n == 0 for n in details['reset_counts'])):
            raise RuntimeError('冒烟未覆盖合法的 100% 在线 F1/F2/F3')
        write_s = checkpoint_roundtrip(collector, out)
        return dict(group=group, envs=cfg['num_envs'], init_s=init, physics_warmup_s=warm,
                    config=describe(group, cfg, ck, collector.pars) if correct else None,
                    weights_frozen=True, snapshot=archive, updates=record, optimizer_restore=True,
                    checkpoint_write_s=write_s,
                    world_prediction=prediction_metrics(collector) if correct else None,
                    parity=audit_data, cast_warnings=audit, **verification, **details, **snapshot_stats(collector),
                    **telemetry())


def measure(group, cfg, root, cpu, out, *, online, bank=None, steps=320, lifecycle=False, setup=None, verify=None,
            solver_torque=False):
    from .m60_evaluation import cast_audit

    timing = PhaseTiming(DEVICE)
    timing.on = False
    audit, memory = [], []
    with cast_audit(audit), scene(group, cfg, root, cpu, bank=bank, fault=out/f'{group}_fault.npz', timing=timing,
                                setup=setup, solver_torque=solver_torque) as (
            collector, _, init, warm):
        learner, p = collector.learner, collector.pars
        warm_at = perf_counter()
        for k in range(p.warmup_steps):
            collector.step(actor=False, audit=k == 0)
        torch.cuda.synchronize()
        prefill = perf_counter()-warm_at
        debt, done, updates = 0., 0, 0
        total_collection, total_update, cpu_time = 0., 0., 0.
        timing.on = not lifecycle
        torch.cuda.reset_peak_memory_stats()
        while done < steps:
            learner.learning_rate(updates)
            # 环境规模改变时允许保留每次更新对应的真实转移数。
            debt += cfg.get('utd_reference_envs', collector.sim.N)/(p.utd*collector.sim.N)
            count = min(int(debt), steps-done)
            debt -= count
            at, cpu_at = perf_counter(), process_time()
            for k in range(count):
                collector.step(actor=True, audit=(done+k) % 256 == 0, force_reset=(done+k) % 257 == 113)
            torch.cuda.synchronize()
            total_collection += perf_counter()-at
            at = perf_counter()
            last = learner.update(collector.replay, collector.snapshots, timing)
            torch._assert_async(last['online_sample_ratio'] == float(online), '采样来源与性能对照组不符')
            torch.cuda.synchronize()
            total_update += perf_counter()-at
            cpu_time += process_time()-cpu_at
            done += count
            updates += 1
            capacity_crossed = collector.steps//p.buffer_steps > (collector.steps-count)//p.buffer_steps
            if lifecycle and (capacity_crossed or done == steps):
                memory.append(dict(steps=collector.steps, updates=updates, **snapshot_stats(collector), **telemetry()))
                print(f'{group.upper()} 生命周期 {collector.steps} 步、{updates} 次联合更新', flush=True)
        elapsed = total_collection+total_update
        result = dict(group=group, envs=cfg['num_envs'], source='online' if online else 'offline',
                      warmup_steps=p.warmup_steps, init_s=init, physics_warmup_s=warm, prefill_s=prefill,
                      measured_steps=done, updates=updates, policy_samples=updates*p.pi_batch,
                      online_sample_ratio=float(last['online_sample_ratio']),
                      collection_fps=done*cfg['num_envs']/total_collection,
                      total_fps=done*cfg['num_envs']/elapsed, cpu_core_percent=100*cpu_time/elapsed,
                      phases=timing.results(), memory_samples=memory, **collector.metrics(),
                      **snapshot_stats(collector), **telemetry(), cast_warnings=audit)
        if online and result['valid_transitions'] != result['online_transitions']:
            raise RuntimeError('正式契约不允许离线样本进入在线 Replay')
        if not all(math.isfinite(float(v)) for v in last.values()):
            raise FloatingPointError('稳态更新出现非有限值')
        if lifecycle:
            result['wraps'] = max(0, collector.steps//p.buffer_steps-1)
            if result['wraps'] < 2:
                raise RuntimeError('长测必须覆盖回放容量并完成两次回绕')
            if len({m['snapshot_bytes'] for m in memory}) != 1 or not result['reclaimed_nodes']:
                raise RuntimeError('长测快照预留或引用回收不符合固定容量契约')
        if verify is not None:
            result['time_limit_audit'] = verify(collector)
        return result


def overflow_regression(args, cpu):
    import warp as wp
    from .m60_evaluation import cast_audit

    results, warning = [], []
    cfg = config_for('b', envs=8)
    # 加一个重复的零工作区对照，量化独立 Newton 场景本身的末位波动。
    for injected in (0., 0., float('inf')):
        with cast_audit(warning), scene('b', cfg, args.reference_root, cpu) as (collector, _, _, _):
            collector.timing.on = False
            solver = collector.sim.physics._solver
            model = solver.mjw_model
            integrator = solver.mj_model.opt.integrator
            import mujoco
            contract = dict(density=float(solver.mj_model.opt.density), viscosity=float(solver.mj_model.opt.viscosity),
                            wind=solver.mj_model.opt.wind.tolist(), has_fluid=bool(model.has_fluid),
                            integrator=int(integrator))
            if (model.has_fluid or contract['density'] != 0 or contract['viscosity'] != 0
                    or any(contract['wind']) or integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
                raise ValueError('只有无流体的当前 IMPLICITFAST 配置适用该工作区复测')
            fluid = wp.to_torch(solver.mjw_data.efm_fluid)
            values = []
            sensor = collector.sim.ground_contacts()
            for k in range(24):
                fluid.fill_(injected)
                collector.step(actor=False, audit=True, force_reset=k == 11)
                _, force, _ = sensor.read()
                values.append(force.copy())
            replay = collector.replay
            fields = {key: replay.data[key][:collector.steps].cpu().numpy() for key in
                      ('s', 's1', 'a', 'r', 'a_exec', 'f', 'ep_step')}
            snap = collector.snapshots
            row, env = snap.provider.envs.new_zeros(1), snap.provider.envs[:1]
            ticket = snap.load(row, env)
            reference = ticket.sample(ticket.first[:, None]+torch.arange(FUTURE+1, device=DEVICE), REWARD_FIELDS)
            fields.update({f'ref_{k}': value.cpu().numpy() for k, value in reference.items()}, ground_force=np.stack(values))
            for key, value in fields.items():
                if not np.isfinite(value).all():
                    raise FloatingPointError(f'工作区对照出现非有限 {key}')
            results.append(fields)
    observed, repeat = {}, {}
    state_floor = np.array([1e-4]*7+[1e-3]*6+[1e-4]*len(JOINT_NAMES)+[1e-3]*len(JOINT_NAMES))
    floors = dict(s=state_floor, s1=state_floor, a=1e-3, a_exec=1e-3, r=2e-5, ground_force=1.)
    np.testing.assert_allclose(results[0]['s'][0], results[2]['s'][0], atol=1e-7, rtol=0.)
    for key in results[0]:
        a, b, c = (trial[key].astype(np.float64) for trial in results)
        err, fluctuation = np.abs(a-c), np.abs(a-b)
        if key in floors:
            bound = np.maximum(floors[key], 3.*fluctuation.max(axis=(0, 1), keepdims=True))
            if (err > bound).any():
                raise AssertionError(f'{key} 工作区引入的变化超出零工作区波动，'
                                     f'0/0 最大差 {fluctuation.max():.3g}，0/Inf 最大差 {err.max():.3g}')
        else:
            np.testing.assert_allclose(a, c, rtol=0., atol=1e-7, err_msg=key)
        observed[key], repeat[key] = float(err.max()), float(fluctuation.max())
    np.testing.assert_array_equal(results[0]['ground_force'][..., 2] >= 10.,
                                  results[2]['ground_force'][..., 2] >= 10.)
    return dict(safe=True, work_array='efm_fluid', contract=contract, control_steps=24, envs=8,
                compared=('zero', 'zero_repeat', 'positive_infinity'), zero_repeat_max_abs=repeat,
                max_abs=observed, contact_10n_exact=True, cast_warnings=warning)


def check_release(out):
    ledger = out/'preflight.json'
    data = json.loads(ledger.read_text()) if ledger.is_file() else {}
    expected = {(g, n) for g in GROUPS for n in (8, 32, 256)}
    smoke_rows = {(r['group'], r['envs']) for r in data.get('smoke', [])}
    if {r['group'] for r in data.get('preflight', [])} != set(GROUPS) or not expected <= smoke_rows:
        raise RuntimeError('正式启动需要完成 A/B 正确性检查和 8／32／256 冒烟')
    if not (out/'frozen_baseline/diagnostics.npz').is_file():
        raise RuntimeError('正式启动需要已完成冻结配对基线')
    if {(r['group'], r['source']) for r in data.get('benchmark', []) if r['envs'] == 256
            and 'total_fps' in r} != {(g, mode) for g in GROUPS for mode in ('offline', 'online')}:
        raise RuntimeError('正式启动需要 A/B 256 环境配对性能实测')
    if {r['group'] for r in data.get('lifecycle', []) if r['wraps'] >= 2} != set(GROUPS):
        raise RuntimeError('正式启动需要 A/B 实际容量两次回绕验收')
    overflow = data.get('overflow', {})
    if not overflow.get('safe') or overflow.get('work_array') != 'efm_fluid':
        raise RuntimeError('正式启动需要 Warp 初始化工作区复测')
    for stage in ('preflight', 'smoke', 'benchmark', 'lifecycle'):
        for row in data.get(stage, []):
            if any(w.get('field') != overflow['work_array'] for w in row.get('cast_warnings', [])):
                raise RuntimeError('预检出现尚未定位的浮点转换警告')
    return data


def training_payload(collector, source, effective, progress, schema='m6.0'):
    learner = collector.learner
    keys = ('physical_contract', 'task_contract', 'goal_contract', 'data_contract', 'policy_contract',
            'imagination_contract', 'robot', 'robot_contract', 'terrain_contract')
    legacy = {key: source[key] for key in keys if key in source}
    knobs = {key: effective[key] for key in ('num_envs', 'seed', 'actor_lr', 'critic_lr')}
    knobs.update(lr=effective['wm_lr'], iterations=effective['joint_iterations'], ckpt_every=effective['checkpoint_every'])
    return legacy | training_state(learner) | dict(
        schema=schema, iteration=progress['joint'], group=effective['group'], args=source['args'] | knobs,
        effective=effective, progress=progress, optimizer={n: o.state_dict() for n, o in learner.optimizers.items()},
        replay_restore='重建在线 Episode、Replay 和 Snapshot，延续网络、Adam 和学习率进度',
        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), reset_rng=collector.sim.curriculum_state())


TRAIN_COLUMNS = (
    'iteration', 'wall_h', 'sim_steps', 'stage', 'stage_iteration', 'joint_iteration', 'wm_loss', 'pi_loss',
    'v_loss', 'wm_gradnorm', 'pi_gradnorm', 'critic_gradnorm', 'imag_rew', 'actor_reward_gradnorm',
    'actor_bootstrap_gradnorm', 'actor_grad_cosine', 'actor_bootstrap', 'critic_target', 'online_sample_ratio',
    'sim_rew', 'ep_len', 'falls', 'reference_ends', 'time_limit', 'foot_rmse_m', 'root_rmse_m', 'pd_target_clamp',
    'torque_saturation', 'limit_frames', 'gpu_used_mib', 'warp_pool_mib', 'torch_allocated_mib',
    'collection_fps', 'total_fps', 'it_per_s', 'lr', 'actor_lr_effective',
    'snapshot_live', 'snapshot_free', 'snapshot_reclaimed', 'snapshot_copied', 'ik_fallback',
    *(f'{clip}/{key}' for clip in TRAIN_NAMES for key in ('resets', 'perturbed_resets', 'transitions')),
)


def train(args, *, cfg=None, directory=None, setup=None, release=check_release, describe=effective_config,
          schema='m6.0', evaluation='m60_evaluation', metadata=None, extra_columns=(), fixed_diagnostic=None,
          adaptation_check=None, joint_wm_guard=True, extra_short_eval=(100,), initial_aliases=(),
          update_fault=None, initialize=None, gradient_audit_at=None, fixed_actor_audit=None,
          on_phase=None, on_assessment=None):
    if cfg is None:
        cfg = config_for(args.group, envs=args.num_envs, adaptation=args.adaptation, joint=args.joint)
    release(args.out)
    if directory is None:
        directory = args.out/GROUPS[args.group]
    ckpt_dir = directory/'checkpoints'
    last = ckpt_dir/'last.pt'
    if last.exists() != args.resume:
        raise ValueError('新训练和恢复需要分别使用空目录或本组 last.pt')
    source = torch.load(REPO/cfg['source'], map_location='cpu', weights_only=False, mmap=True)
    # 资源探测在真实物理初始化前完成。
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]/2**20
    if free < 2000:
        raise RuntimeError(f'CUDA 可用显存仅 {free:.0f} MiB')
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    cpu = solver()
    with scene(args.group, cfg, args.reference_root, cpu, fault=directory/'physics_fault.npz', solver_torque=True,
               setup=setup) as (collector, _, init, warm):
        learner, timing = collector.learner, collector.timing
        timing.on = False
        if extra_columns:
            timing.events.clear()
            timing.host.clear()
            timing.calls.clear()
        effective = describe(args.group, cfg, source, collector.pars)
        progress = dict(adapt=0, joint=0, transitions=0, debt=0., time_s=0.)
        finished = False
        if args.resume:
            saved = torch.load(last, map_location='cpu', weights_only=False, mmap=True)
            if saved.get('schema') != schema or saved.get('group') != args.group:
                raise ValueError(f'只可恢复同组 {schema} 检查点')
            budget_keys = ('joint_iterations', 'wall_seconds')
            expected = saved['effective'] | {k: effective[k] for k in budget_keys if k in effective}
            if effective != expected:
                raise ValueError('恢复要求原任务、物理、环境规模和适应预算一致')
            progress = saved['progress'].copy()
            if progress['joint'] > cfg['joint_iterations']:
                raise ValueError('恢复预算早于已完成的联合轮次')
            if progress.get('adaptation_accepted') is False:
                raise RuntimeError('适应阶段误差未通过验收，请先查看保存的 WM 诊断')
            restore_training(collector, saved)
            del saved
            print('已恢复权重、Normalizer、Adam 和轮次，重新建立 Episode、Replay 和 Snapshot。', flush=True)
        else:
            if initialize is not None:
                saved = initialize()
                restore_training(collector, saved)
                progress.update(adapt=saved['progress']['adapt'], debt=saved['progress']['debt'],
                                transitions=saved['progress']['transitions'],
                                adaptation_accepted=True)
                del saved
            if metadata is None:
                worktree_dirty = os.getenv('M60_WORKTREE_DIRTY')
                provenance = dict(git_commit=os.getenv('M60_SOURCE_COMMIT') or None,
                                  worktree_dirty=None if worktree_dirty is None else worktree_dirty == '1',
                                  generator_commit=os.getenv('M60_GENERATOR_COMMIT') or None,
                                  selection_seeds=selection_meta())
            else:
                provenance = metadata(directory, effective, collector)
            write_json(directory/'config.json', effective | provenance | dict(
                dependencies=dependencies(), init_s=init, physics_warmup_s=warm))
        console = effective if on_phase is None else {k: v for k, v in effective.items() if not k.endswith('_contract')}
        print(json.dumps(console, ensure_ascii=False), flush=True)
        frozen = {key: value._version for key, value in learner.pi.state_dict().items()}
        at = perf_counter()-progress['time_s']

        def record_time(operation, elapsed, *, joint_iteration=None):
            if fixed_diagnostic is None:
                return
            with (directory/'timing.csv').open('a', newline='') as stream:
                writer = csv.writer(stream)
                if stream.tell() == 0:
                    writer.writerow(('adaptation_iteration', 'joint_iteration', 'operation', 'seconds'))
                joint = progress['joint'] if joint_iteration is None else joint_iteration
                writer.writerow((progress['adapt'], joint, operation, elapsed))

        fixed_audit_time = 0.

        def audit_after_wm(model):
            nonlocal fixed_audit_time
            began = perf_counter()
            with timing.phase('fixed_actor_diagnostic'):
                values = fixed_actor_audit(model)
            elapsed = perf_counter()-began
            fixed_audit_time += elapsed
            record_time('fixed_actor_diagnostic', elapsed, joint_iteration=progress['joint']+1)
            return values

        def persist(name=None):
            progress['time_s'] = perf_counter()-at
            if setup is not None:
                readings = collector.metrics()
                progress['sampling'] = readings['gait_distribution']
                progress['sampling_state'] = collector.sampling_state()
                progress['control_diagnostics'] = {k: readings[k] for k in ('offline_bank', 'reference_reuse')
                                                   if k in readings}
            payload = training_payload(collector, source, effective, progress, schema)
            write_start = perf_counter()
            save_checkpoint(last, payload)
            if name:
                link_checkpoint(last, ckpt_dir/name)
            record_time('checkpoint', perf_counter()-write_start)

        def diagnose():
            clock = perf_counter()
            if fixed_diagnostic is None:
                return prediction_metrics(collector)
            value = fixed_diagnostic(args.out, learner.wm, collector.task)
            record_time('fixed_wm_diagnostic', perf_counter()-clock)
            return value

        def assess(iteration, *, end=False):
            command = [sys.executable, '-u', '-m', f'supermimic.integration.{evaluation}', 'periodic',
                       '--group', args.group, '--iteration', str(iteration), '--out', str(args.out),
                       '--reference-root', str(args.reference_root)]
            clock = perf_counter()
            subprocess.run(command+(['--last'] if end else []), check=True)
            record_time('periodic_evaluation', perf_counter()-clock)
            data = json.loads((directory/'evaluation.json').read_text())
            result = data['cycles'].get(str(iteration), {})
            if on_assessment is not None and on_assessment(collector, iteration, result):
                persist()
            return result

        def short_boundary(iteration):
            return (iteration % cfg['short_evaluation_every'] == 0 or iteration == joint_budget or
                    (fixed_diagnostic is not None and iteration in extra_short_eval))

        if not args.resume:
            persist('initial.pt')
            for alias in initial_aliases:
                link_checkpoint(ckpt_dir/'initial.pt', ckpt_dir/f'{alias}.pt')
        prefill_at = perf_counter()
        for k in range(collector.pars.warmup_steps):
            if STOP or collector.collection_stop:
                if collector.collection_stop:
                    progress['stop_reason'] = collector.collection_stop
                    print(collector.collection_stop, flush=True)
                persist()
                return PROGRESS_EXIT
            collector.step(actor=False, audit=k in (0, collector.pars.warmup_steps-1))
            progress['transitions'] += collector.last_valid_count
            if collector.collection_stop:
                progress['stop_reason'] = collector.collection_stop
                print(collector.collection_stop, flush=True)
                persist()
                return PROGRESS_EXIT
        if fixed_actor_audit is not None:
            record_time('replay_prefill', perf_counter()-prefill_at)
        if not args.resume or 'initial_prediction' not in progress:
            progress['initial_prediction'] = diagnose()
        adapt_budget, joint_budget = cfg['adaptation_iterations'], cfg['joint_iterations']
        if progress['joint'] and short_boundary(progress['joint']):
            index = progress['joint']
            milestone = ckpt_dir/f'iter_{index:04d}.pt'
            if milestone.exists():
                old = assess(index, end=index == joint_budget)
                if old.get('stop'):
                    return 0
        with (directory/'train.csv').open('a', newline='') as log:
            columns = TRAIN_COLUMNS if not extra_columns else tuple(k for k in TRAIN_COLUMNS if k != 'ik_fallback') + extra_columns
            stream = csv.DictWriter(log, columns, extrasaction='ignore')
            if log.tell() == 0:
                stream.writeheader()
            collect_time, total_time, collected, logged_updates = 0., 0., 0, 0
            started = perf_counter()
            while progress['adapt'] < adapt_budget or progress['joint'] < joint_budget:
                if STOP:
                    persist()
                    return PROGRESS_EXIT
                actor = progress['adapt'] >= adapt_budget
                if on_phase is not None:
                    on_phase(collector, progress['joint'], actor)
                stage = 'joint' if actor else 'adaptation'
                key = 'joint' if actor else 'adapt'
                index = progress[key]+1
                update = progress['adapt']+progress['joint']
                learner.learning_rate(update)
                progress['debt'] += cfg.get('utd_reference_envs', collector.sim.N)/(collector.pars.utd*collector.sim.N)
                steps = int(progress['debt'])
                progress['debt'] -= steps
                time_sample = bool(extra_columns) and (index == 1 or index % 25 == 0)
                timing.on = time_sample
                clock = perf_counter()
                usable = 0
                for k in range(steps):
                    collector.step(actor=actor, audit=k == 0 and index % 250 == 0)
                    usable += collector.last_valid_count
                    if collector.collection_stop:
                        progress.update(stop_reason=collector.collection_stop,
                                        transitions=progress['transitions']+usable)
                        print(collector.collection_stop, flush=True)
                        persist()
                        return PROGRESS_EXIT
                if collector.isolate_reference:
                    # 被隔离的行不占有效采样预算，余量延续到后续更新。
                    progress['debt'] += steps-usable/collector.sim.N
                if update % 25 == 0:
                    torch.cuda.synchronize()
                collect_time += perf_counter()-clock
                try:
                    audit = actor and (index in gradient_audit_at if gradient_audit_at is not None else index % 250 == 0)
                    stats = learner.update(collector.replay, collector.snapshots, timing, actor=actor, gradient_audit=audit,
                                           fixed_actor_audit=audit_after_wm if audit and fixed_actor_audit is not None else None)
                except (RuntimeError, FloatingPointError) as exc:
                    if update_fault is not None:
                        update_fault(collector, exc, stage, index)
                    raise
                timing.on = False
                progress['transitions'] += usable
                progress[key] = index
                collected += usable
                logged_updates += 1
                total_time += perf_counter()-clock
                milestone = index % cfg['checkpoint_every'] == 0 or (actor and (index == 100 or short_boundary(index)))
                adaptation_end = not actor and index == adapt_budget
                if not actor and (milestone or adaptation_end):
                    if any(learner.pi.state_dict()[name]._version != version for name, version in frozen.items()):
                        raise RuntimeError('适应阶段 Actor 或 Normalizer 发生变化')
                if index == 1 or index % 25 == 0 or milestone or adaptation_end:
                    if fixed_actor_audit is not None:
                        record_time('training_window', total_time-fixed_audit_time)
                        fixed_audit_time = 0.
                    timing_now = telemetry()
                    readings = collector.metrics()
                    snapshot = snapshot_stats(collector)
                    numbers = {k: float(v) for k, v in stats.items()}
                    state = dict(iteration=update+1, wall_h=(perf_counter()-at)/3600, sim_steps=progress['transitions'],
                                 stage=stage, stage_iteration=index, joint_iteration=progress['joint'],
                                 sim_rew=readings['reward'], ep_len=readings['episode_len'], time_limit=readings['timeout'],
                                 collection_fps=collected/max(collect_time, 1e-9), total_fps=collected/max(total_time, 1e-9),
                                 it_per_s=logged_updates/max(perf_counter()-started, 1e-9),
                                 lr=learner.optimizers['wm'].param_groups[0]['lr'], actor_lr_effective=cfg['actor_lr'],
                                 snapshot_live=snapshot.get('live_nodes', 0), snapshot_free=snapshot.get('free_nodes', 0),
                                 snapshot_reclaimed=snapshot.get('reclaimed_nodes', 0),
                                 snapshot_copied=snapshot.get('copied_nodes', 0),
                                 ik_fallback=snapshot.get('solver_levels', [None])[-1])
                    for i, clip in enumerate(TRAIN_NAMES):
                        for name, src in (('resets', 'reset_counts'), ('perturbed_resets', 'perturbed_resets'),
                                          ('transitions', 'transition_counts')):
                            state[f'{clip}/{name}'] = readings[src][i]
                    if time_sample:
                        sampled = {'reference_generation': 'reference_ready_ms', 'reset_refill': 'reset_refill_ms',
                                   'snapshot_publish': 'snapshot_publish_ms', 'command_replan': 'command_replan_ms'}
                        state.update({sampled[p['module']]: p['host_s']*1000/p['calls']
                                      for p in timing.results() if p['module'] in sampled})
                        timing.events.clear()
                        timing.host.clear()
                        timing.calls.clear()
                    stream.writerow(readings | numbers | timing_now | state)
                    log.flush()
                    print(f'{stage} {index} 有效转移 {progress["transitions"]}，'
                          f'WM {numbers["wm_loss"]:.5f}，FPS {state["total_fps"]:.0f}', flush=True)
                    if timing_now['gpu_used_mib'] > collector.pars.max_device_memory_mib:
                        persist()
                        return PROGRESS_EXIT
                    collect_time, total_time, collected, logged_updates = 0., 0., 0, 0
                    started = perf_counter()
                if adaptation_end or milestone:
                    prediction = diagnose()
                    progress['prediction'] = prediction
                    if adaptation_end:
                        initial = progress['initial_prediction']['step16']['normalized']
                        later = prediction['step16']['normalized']
                        if adaptation_check is None:
                            progress['adaptation_accepted'] = math.isfinite(later) and later <= max(2., 1.5*initial)
                        else:
                            progress['adaptation_accepted'] = adaptation_check(
                                progress['initial_prediction'], prediction, stats)
                    name = f'iter_{index:04d}.pt' if actor else f'adapt_{index:04d}.pt'
                    persist(name)
                    if adaptation_end and not progress['adaptation_accepted']:
                        print('适应后 16 步 WM 误差超过预检阈值，已保存诊断', flush=True)
                        return PROGRESS_EXIT
                    if actor and short_boundary(index):
                        decision = assess(index, end=index == joint_budget)
                        if decision.get('stop'):
                            finished = True
                            break
                        if joint_wm_guard and index % cfg['long_evaluation_every'] == 0 and index < joint_budget:
                            base = progress['initial_prediction']['step16']['normalized']
                            if prediction['step16']['normalized'] > max(2., 1.5*base):
                                print('联合轮次边界处 16 步 WM 误差异常，已保存检查点及诊断', flush=True)
                                return PROGRESS_EXIT
                if cfg.get('wall_seconds') and perf_counter()-at >= cfg['wall_seconds']:
                    progress['stop_reason'] = 'wall_clock'
                    persist()
                    return 0
        finished |= progress['joint'] >= joint_budget
        persist()
        return 0 if finished else PROGRESS_EXIT


def selection_meta():
    from .m60_evaluation import (HOLDOUT_LONG_SEEDS, HOLDOUT_RESET_SEEDS, HOLDOUT_SEEDS, SELECTION_LONG_SEEDS,
                                 SELECTION_RESET_SEEDS, SELECTION_SEEDS)
    return dict(selection=[SELECTION_SEEDS, SELECTION_RESET_SEEDS, SELECTION_LONG_SEEDS],
                holdout=[HOLDOUT_SEEDS, HOLDOUT_RESET_SEEDS, HOLDOUT_LONG_SEEDS])


def run_checks(args):
    selections = tuple(GROUPS) if args.group is None else (args.group,)
    if args.mode == 'ready':
        data = check_release(args.out)
        configurations = {}
        for group in GROUPS:
            cfg = config_for(group)
            ck, pars, _, _ = load_source(group, cfg, 'cpu', args.reference_root)
            configurations[group] = effective_config(group, cfg, ck, pars)
        data['formal_config'] = configurations
        write_json(args.out/'preflight.json', data)
        print('M6.0 A/B 训练前验收通过，正式预算由训练命令启动', flush=True)
        return
    if args.mode == '--dry-run':
        for group in selections:
            cfg = config_for(group, envs=args.num_envs, adaptation=args.adaptation, joint=args.joint)
            ck, p, _, _ = load_source(group, cfg, 'cpu', args.reference_root)
            print(json.dumps(effective_config(group, cfg, ck, p), ensure_ascii=False, indent=2), flush=True)
        return
    out, stage = args.out, args.mode
    ledger = out/'preflight.json'
    cpu = solver()
    if stage == 'overflow':
        result = overflow_regression(args, cpu)
        update_info(ledger, 'overflow', result)
        print(json.dumps(result | {'cast_warnings': len(result['cast_warnings'])}, ensure_ascii=False), flush=True)
        return
    previous = json.loads(ledger.read_text()).get(stage, []) if ledger.exists() else []
    results = {(r['group'], r['envs'], r.get('source')): r for r in previous
               if not (args.repeat and r['group'] in selections and args.num_envs in (None, r['envs']))}
    scales = dict(preflight=(8,), smoke=(8, 32, 256), benchmark=(8, 32, 256, 512, 1024), lifecycle=(256,))
    sizes = (args.num_envs,) if args.num_envs is not None else scales[stage]
    for size in sizes:
        for group in selections:
            cfg = config_for(group, envs=size)
            torch.cuda.reset_peak_memory_stats()
            key = group, size, None
            if stage in ('preflight', 'smoke'):
                if key not in results:
                    results[key] = smoke(group, cfg, args.reference_root, cpu, out, correct=stage == 'preflight')
                    print(f'{stage} {group.upper()} B{size} 通过', flush=True)
            elif stage == 'lifecycle':
                key = group, size, 'online'
                if key not in results:
                    results[key] = measure(group, cfg, args.reference_root, cpu, out, online=True, steps=1536, lifecycle=True)
            else:
                if all((group, size, mode) in results for mode in ('offline', 'online')):
                    continue
                ck, _, motion, task = load_source(group, cfg, DEVICE, args.reference_root)
                bank = make_bank(task, motion, cpu, *clip_parameters(training_clips()))
                del ck, motion, task
                for mode in ('offline', 'online'):
                    key = group, size, mode
                    if key in results:
                        continue
                    try:
                        result = measure(group, cfg, args.reference_root, cpu, out, online=mode == 'online',
                                         bank=None if mode == 'online' else bank)
                    except torch.cuda.OutOfMemoryError as exc:
                        if size < 512:
                            raise
                        result = dict(group=group, envs=size, source=mode, skipped='CUDA OOM', detail=str(exc))
                    results[key] = result
                    update_info(ledger, stage, list(results.values()))
                    print(f'{group.upper()} B{size} {mode} FPS {result.get("total_fps", result.get("skipped"))}', flush=True)
                    torch.cuda.empty_cache()
                off = results[group, size, 'offline'].get('total_fps')
                on = results[group, size, 'online'].get('total_fps')
                if off is not None and on is not None:
                    results[group, size, 'online']['efficiency'] = on/off
            update_info(ledger, stage, list(results.values()))
    update_info(ledger, 'versions', dependencies())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'smoke', 'benchmark', 'lifecycle', 'overflow', 'ready', 'train'), nargs='?')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--adaptation', type=int)
    parser.add_argument('--joint', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--repeat', action='store_true', help='重新测量显式选择的验收项')
    args = parser.parse_args()
    args.mode = '--dry-run' if args.dry_run else args.mode
    if args.mode is None:
        parser.error('请指定 M6.0 操作')
    torch.set_num_threads(2)
    if args.mode == 'train':
        if args.group is None:
            parser.error('训练须指定 A 或 B')
        raise SystemExit(train(args))
    run_checks(args)


if __name__ == '__main__':
    main()
