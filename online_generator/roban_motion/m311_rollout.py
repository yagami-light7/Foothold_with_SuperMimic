"""独立的 SuperMimic 参考适配、真 Newton 采集和一轮网络更新。"""

from __future__ import annotations

import argparse
from copy import copy
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from .m3_7 import _write_table
from .m3_11 import PROJECT, check_cuda, generator, pick_commands, setup, sync
from .m311_kinematics import euler
from .m311_replay import ReferenceSnapshot, SnapshotValues, VersionedSnapshotReplay, capture_reference
from .m311_solver import DT


class OnlineMotionView:
    """复用 SuperMimic 的 F2 Goal 和 Body Goal，只提供不同的时间索引和取样来源。"""

    def __init__(self, offline):
        self.offline = offline
        self.num_frames = 2**31-1

    def __getattr__(self, name):
        return getattr(self.offline, name)

    def indices(self, f, frames=1, dt=DT):
        steps = round(dt/DT)
        if frames < 1 or steps < 1 or abs(steps*DT-dt) > 1e-8:
            raise ValueError("未来目标必须对齐 50 Hz 参考格")
        return f[:, None]+torch.arange(1, frames+1, device=f.device)*steps

    def sample(self, frames, anchor):
        from supermimic.rotations import quat_to_mat

        x = anchor.lookup(frames)
        earlier = anchor.lookup(torch.maximum(frames-1, anchor.first[:, None]))
        return dict(root_p=x.root_position, root_R=quat_to_mat(x.root_orientation), root_v=x.root_velocity,
                    root_w=x.root_angular_velocity, q=x.joint_position, qd=x.joint_velocity,
                    quality=torch.ones_like(x.progress[..., 0]), foot_p=x.foot_position, stance_p=x.stance,
                    foot_R=quat_to_mat(x.foot_orientation), foot_v=(x.foot_position-earlier.foot_position)/DT,
                    contact=x.contact, contact_valid=torch.ones_like(x.contact), phase=x.progress)

    def body_goal(self, state, frame, anchor, frames, dt):
        from supermimic.motion_reference import MotionReferenceProvider

        return MotionReferenceProvider.body_goal(self, state, frame, anchor, frames, dt)


def _online_reward(mdp, offline):
    from supermimic.integration.m4_task import F2TrackingMDP
    from supermimic.roban_task import smoothstep

    class OnlineTask(F2TrackingMDP):
        def _foot_reward_terms(self, fp, fR, fv, ref, f, command):
            values = command.lookup(f[:, None])
            progress = values.progress[:, 0]
            contact = values.contact[:, 0]
            after = (f[:, None]-values.stance_since[:, 0]).to(progress.dtype)*DT
            support_window = (1-smoothstep(after/self.cfg.landing_hold_s))*contact
            support_window *= values.stance_since[:, 0] >= 0
            swing_window = smoothstep((progress-.5)*2)*(~contact)
            # 原重载使用自己的索引读四个常量数组；仅为当前行绑定实际步态事件，复用原评分。
            local = copy(self)
            local.swing_envelope = smoothstep(progress/.15)*smoothstep((1-progress)/.15)*(~contact)
            local.landing_window = support_window+swing_window
            local.landing_foot_target = torch.where(contact[..., None], values.stance[:, 0], values.landing_goal[:, 0])
            local.landing_contact_blend = smoothstep(after/(self.cfg.landing_hold_s*.5))*(support_window > 0.)
            return F2TrackingMDP._foot_reward_terms(local, fp, fR, fv, ref, torch.arange(len(f), device=f.device), None)

    online = OnlineTask.__new__(OnlineTask)
    online.__dict__.update(mdp.__dict__)
    online.motion = OnlineMotionView(offline)
    online.goals = copy(mdp.goals)
    online.goals.motion = online.motion
    if not online.cfg.swing_aware:
        raise ValueError("该原型使用带事件窗口的 F2 摆动奖励")
    return online


def _f2_assets(path):
    # 分开导入纯张量模块与仿真模块，契约审计可以在原主机 Python 上复现。
    os.environ["SUPERMIMIC_ROBOT"] = "roban"
    from supermimic.kinematics import RobotKinematics
    from supermimic.integration.m4_reference import F2MotionReference

    kin = RobotKinematics("cpu")
    return kin, F2MotionReference(str(path), kin, "cpu")


def audit_features(path, destination):
    """与原 Offline Provider 比较相同 F2 波形，覆盖任意实时根朝向。"""
    kin, legacy = _f2_assets(path)
    from supermimic.rotations import mat_to_quat, yaw_mat

    f = torch.arange(0, 180, 3)
    offsets = torch.arange(67)
    anchor = legacy.anchor(torch.zeros_like(f))
    old = legacy.sample(f[:, None]+offsets, anchor)
    y = torch.linspace(-2., 2., len(f))
    qyaw = torch.stack(((y*.5).cos(), y*0, y*0, (y*.5).sin()), -1)
    from supermimic.rotations import quat_to_mat, mat_to_6d

    reference = SnapshotValues(old["root_p"], mat_to_quat(old["root_R"]), old["root_v"], old["root_w"],
                               old["q"], old["qd"], old["foot_p"], mat_to_quat(old["foot_R"]), old["contact"],
                               old["phase"], old["stance_p"], torch.zeros_like(old["contact"], dtype=torch.long),
                               old["foot_p"])
    snap = ReferenceSnapshot(f, torch.ones_like(f), torch.ones_like(f[:, None]+offsets), reference)
    live = OnlineMotionView(legacy)
    measured_p = old["root_p"][:, 0]+torch.tensor([.2, -.1, .02])
    measured_q = quat_to_mat(qyaw) @ old["root_R"][:, 0]
    s = measured_p, measured_q
    goal_frames = legacy.indices(f, 10, .1)

    def actor(motion, index, command):
        # 逐值对照原 F2Goals.goal 使用的变换，仿真入口再调用实际类。
        target = motion.sample(index, command)
        heading = yaw_mat(s[1]).mT[:, None]
        feet = (heading[:, :, None] @ (target["foot_p"]-s[0][:, None, None])[..., None]).squeeze(-1)
        foot_R = mat_to_6d(heading[:, :, None] @ target["foot_R"])
        observation = torch.cat((feet, foot_R, target["contact"][..., None].float(),
                                 target["phase"][..., None]), -1).flatten(-2)
        root = (heading @ (target["root_p"]-s[0][:, None])[..., None]).squeeze(-1)
        return torch.cat((observation, (index-f[:, None]).float()[..., None]*DT, root,
                          mat_to_6d(heading @ target["root_R"])), -1).flatten(1)

    old_actor, online_actor = actor(legacy, goal_frames, anchor), actor(live, goal_frames, snap)
    old_body = legacy.body_goal(s, f+16, anchor, 10, .1)
    new_body = live.body_goal(s, f+16, snap, 10, .1)
    torch.testing.assert_close(old_actor, online_actor, atol=2e-6, rtol=0.)
    torch.testing.assert_close(old_body, new_body, atol=2e-6, rtol=0.)
    _write_table(destination, [dict(samples=len(f), actor_goal=old_actor.shape[-1], privileged_body=old_body.shape[-1],
                                    actor_max_abs=(old_actor-online_actor).abs().max().item(),
                                    bootstrap_max_abs=(old_body-new_body).abs().max().item(),
                                    last_offset=int(16+round(10*.1/DT)), joints=len(kin.joint_names))])


class _ClockedTimers:
    def __init__(self, device):
        self.device = device
        self.seconds = {}

    def mark(self):
        sync(self.device)
        return perf_counter()

    def end(self, key, mark):
        self.seconds[key] = self.seconds.get(key, 0.)+self.mark()-mark


def _learn(pi, wm, critic, task, replay, snapshots, horizon, hist, device, *, timing=None):
    """一次真实 Replay 上的 WM 校准、16 步 BPTT、Critic lambda-return 更新。"""
    from supermimic.mdp import normalize_xi, unflatten_state

    start = timing.mark() if timing else None
    optimizer = [torch.optim.Adam(net.parameters(), lr=2e-4) for net in (wm, pi, critic)]
    sample = replay.sample_windows(min(24, replay.N), 4)
    S = unflatten_state(sample["s"][:, 0])
    loss = S[0].new_zeros(())
    for t in range(4):
        S = wm.step(S, sample["a_exec"][:, t], normalize_xi(sample["xi"][:, t]))
        error = wm.state_error(S, unflatten_state(sample["s1"][:, t])).square().mean(-1)
        loss = loss+(error*sample["mask"][:, t]).mean()
    optimizer[0].zero_grad(set_to_none=True)
    loss.backward()
    optimizer[0].step()
    if timing:
        timing.end("world_model", start)
        start = timing.mark()

    eligible = (replay.data["ep_step"] >= 0).nonzero()
    if len(eligible) == 0:
        raise RuntimeError("Replay 没有可用于 BPTT 的真实转移")
    b = min(16, len(eligible))
    row, env = eligible[torch.linspace(0, len(eligible)-1, b, device=device).long()].unbind(-1)
    data = {k: val[row, env] for k, val in replay.data.items()}
    f, ep = data["f"], data["ep_step"].long()
    anchor = task.motion.anchor(f-ep) if snapshots is None else snapshots.load(row, env)
    S = unflatten_state(data["s"])
    xi = normalize_xi(data["xi"])
    history_index = row[:, None]-torch.minimum(torch.arange(hist-1, -1, -1, device=device)[None], ep[:, None])
    hs = unflatten_state(replay.data["s"][history_index, env[:, None]])
    observation = task.obs(hs, replay.data["a_prev"][history_index, env[:, None]])
    previous, prev2 = data["a_prev"], data["a_prev2"]
    for net in (wm, critic):
        net.requires_grad_(False)
        net.zero_grad(set_to_none=True)
    reward, term, critic_inputs = [], [], []
    for t in range(horizon+1):
        g = task.goals.goal(S, f, ep, anchor)
        value_input = torch.cat((task.critic_features(S, f, xi, command=anchor, ep_step=ep), g), -1)
        critic_inputs.append(value_input)
        if t == horizon:
            break
        a = pi(observation, g)
        target = task.executed_target(a, data["startup_q"], ep)
        S = wm.step(S, task.effective_action(target), xi)
        f, ep = f+1, ep+1
        observation = torch.cat((observation[:, 1:], task.obs(S, a)[:, None]), 1)
        reward.append(task.reward(S, f, a, previous, command=anchor, ep_step=ep, a_prev2=prev2, pd_target=target))
        term.append(task.soft_termination(S, f, command=anchor, ep_step=ep))
        previous, prev2 = a, previous
    reward, term = torch.stack(reward), torch.stack(term)
    discount = .99**torch.arange(horizon, device=device)
    alive = (1-term).cumprod(0)
    prefix = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
    bootstrap = critic(critic_inputs[-1]).clamp(0., task.max_step_reward/(1-.99))
    actor_loss = -((discount[:, None]*prefix*reward).sum(0)+(.99**horizon)*alive[-1]*bootstrap).mean()
    optimizer[1].zero_grad(set_to_none=True)
    actor_loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(pi.parameters(), 1., error_if_nonfinite=True)
    if gn <= 0.:
        raise RuntimeError("BPTT 没有得到非零 Actor 梯度")
    optimizer[1].step()
    if timing:
        timing.end("actor_update", start)
        start = timing.mark()
    for net in (wm, critic):
        net.requires_grad_(True)

    X = torch.stack(critic_inputs).detach()
    with torch.no_grad():
        values = critic(X).clamp(0., task.max_step_reward/(1-.99))
        nxt, returns = values[-1], []
        for i in range(horizon-1, -1, -1):
            nxt = reward[i]+.99*(1-term[i])*(.05*values[i+1]+.95*nxt)
            returns.append(nxt)
        target = torch.stack(returns[::-1])
    critic_loss = (critic(X[:-1])-target).square().mean()
    optimizer[2].zero_grad(set_to_none=True)
    critic_loss.backward()
    optimizer[2].step()
    if timing:
        timing.end("critic_update", start)
    if not bool(torch.stack((loss, actor_loss, critic_loss, gn)).isfinite().all()):
        raise RuntimeError("网络更新出现非有限值")
    return dict(wm_loss=float(loss.detach()), actor_loss=float(actor_loss.detach()),
                critic_loss=float(critic_loss.detach()), actor_grad=float(gn), bptt_horizon=horizon)


def experiment(env, offline, task, conf, solver, args, *, online, generator_factory=generator,
               checkpoint=None, initial_policy=None, additional_audit=False, audit_stride=1):
    from supermimic.buffer import ReplayBuffer
    from supermimic.mdp import flatten_state, unflatten_state
    from supermimic.networks import Critic, Policy, WorldModel
    from supermimic.rotations import mat_to_quat

    device, b = torch.device(args.device), env.N
    clock = _ClockedTimers(device)
    env_ids = torch.arange(b, device=device)
    env.reset(env_ids)
    torch.manual_seed(conf["seed"])
    pi = Policy(task.obs_dim, task.goals.spec.dim, hist=args.hist,
                **({} if initial_policy is None else dict(obs_adapter=getattr(args, "obs_adapter", None)))).to(device)
    if initial_policy is not None:
        pi.load_state_dict(initial_policy)
    wm = WorldModel(terrain_provider=task.terrain).to(device)
    critic = Critic(task.critic_dim+task.goals.spec.dim).to(device)
    replay = ReplayBuffer(args.steps, b, str(device), action_context=True)
    active = generator_factory(conf, solver, b, device) if online else None
    snapshots, before_reset = None, None
    goal_checks, reward_checks, invalid, resets = 0., 0., 0, 0
    critic_checks, audited, timeouts, terminations = 0., 0, 0, 0
    warmup = clock.mark()

    def reset_reference(ids):
        s = env.state()
        fk = active.fk
        initial = fk.pack(s[0][ids].to(fk.dtype), euler(mat_to_quat(s[1][ids]).to(fk.dtype)), s[4][ids].to(fk.dtype))
        active.reset(ids, initial, pick_commands(fk, ids, args.task))
        if not bool(active.ensure_future().all()):
            raise RuntimeError(f"复位后的参考失败 {active.failure.tolist()}")

    with torch.no_grad():
        if online:
            reset_reference(env_ids)
            snapshots = VersionedSnapshotReplay(capture_reference(active), args.steps, active.ring.capacity)
        initial_state, f, ep = env.state(), env.f, env.ep_step
        initial_ref = capture_reference(active) if online else offline.anchor(f-ep)
        observation = task.obs(initial_state, env.a_prev, env.xi, f)
        warm_goal = task.goals.goal(initial_state, f, ep, initial_ref)
        pi(observation[:, None].expand(-1, args.hist, -1), warm_goal)
        clock.end("warmup", warmup)
        start_collect = clock.mark()
        hist = torch.zeros((b, args.hist, task.obs_dim), device=device)
        for i in range(args.steps):
            if online and args.task == "G3" and i == args.steps//3:
                start = clock.mark()
                ids = env_ids[::3]
                active.set_commands(ids, pick_commands(active.fk, ids+1, "G3"))
                if not bool(active.ensure_future().all()):
                    raise RuntimeError("在线变指令后没有获得完整的参考")
                clock.end("generation", start)
            start = clock.mark()
            S, f, ep, xi = env.state(), env.f.clone(), env.ep_step.clone(), env.xi.clone()
            anchor = offline.anchor(f-ep)
            if active:
                snapshot_at = clock.mark() if additional_audit else None
                anchor = capture_reference(active)
                torch.testing.assert_close(anchor.first, f)
                if additional_audit:
                    clock.end("snapshot_read", snapshot_at)
            clock.end("reference_query", start)
            start = clock.mark()
            g = task.goals.goal(S, f, ep, anchor)
            o = task.obs(S, env.a_prev, xi, f)
            hist = torch.where((ep == 0)[:, None, None], o[:, None],
                               torch.cat((hist[:, 1:], o[:, None]), 1))
            a = pi(hist, g)
            target = env.pd_target(a)
            pa = env.a_prev.clone()
            clock.end("actor", start)
            start = clock.mark()
            S1 = env.advance_physics(target)
            usable = env.validate_physics_step(S, S1, target)
            clock.end("physics", start)
            if usable is None:
                usable = torch.ones(b, dtype=torch.bool, device=device)
            invalid += int((~usable).sum())
            if not bool(usable.all()):
                S1 = tuple(torch.where(usable.reshape((b,)+(1,)*(x.ndim-1)), x, y) for x, y in zip(S1, S, strict=True))
            start = clock.mark()
            context, action_fields = env.action_context(target, pa)
            # 真实与回放统一使用原状态编码解码后的步后状态。
            flat = flatten_state(S1)
            S1 = unflatten_state(flat)
            r = task.reward(S1, f+1, a, pa, command=anchor, ep_step=ep+1, **context)
            term = task.termination(S1, f+1)
            timeout = ep+1 >= env.max_episode_steps
            done = term | timeout
            if additional_audit:
                timeouts += int((timeout & ~term).sum())
                terminations += int(term.sum())
            clock.end("reward", start)
            start = clock.mark()
            row = replay.ptr
            replay.add(dict(s=flatten_state(S), a=a, a_prev=pa, f=f, s1=flat, r=r, ep_step=ep, xi=xi,
                            term=term, done=done, timeout=timeout, valid=usable, **action_fields))
            if snapshots is not None:
                snapshot_at = clock.mark() if additional_audit else None
                snapshots.add(anchor)
                if additional_audit:
                    clock.end("snapshot_write", snapshot_at)
            clock.end("replay", start)
            if snapshots is not None and (i % audit_stride == 0 or i == args.steps-1):
                start = clock.mark()
                restored = snapshots.load(torch.full_like(env_ids, row), env_ids)
                replay_goal = task.goals.goal(S, f, ep, restored)
                replay_reward = task.reward(S1, f+1, a, pa, command=restored, ep_step=ep+1, **context)
                goal_checks = max(goal_checks, float((g-replay_goal).abs().max()))
                reward_checks = max(reward_checks, float((r-replay_reward).abs().max()))
                if additional_audit:
                    original_critic = task.critic_features(S, f, xi, command=anchor, ep_step=ep)
                    replay_critic = task.critic_features(S, f, xi, command=restored, ep_step=ep)
                    critic_checks = max(critic_checks, float((original_critic-replay_critic).abs().max()))
                    audited += len(f)
                clock.end("replay_audit", start)
            env.f, env.ep_step, env.a_prev = f+1, ep+1, a.clone()
            reset = done | ~usable | ((i == args.steps//2) & (env_ids == 0))
            reset_ids = env_ids[reset]
            if active:
                start = clock.mark()
                observed = active.advance()
                if not bool(observed.valid.all()):
                    raise RuntimeError("采集端没有下一参考节点")
                clock.end("generation", start)
            if len(reset_ids):
                start = clock.mark()
                if online and before_reset is None:
                    before_reset = (row, anchor.index(reset_ids), reset_ids.clone())
                env.reset(reset_ids)
                if active:
                    reset_reference(reset_ids)
                resets += len(reset_ids)
                clock.end("reset", start)
        clock.end("collection", start_collect)
    if before_reset is not None:
        row, held, ids = before_reset
        frozen = snapshots.load(torch.full_like(ids, row), ids)
        torch.testing.assert_close(frozen.values, held.values, rtol=0., atol=0.)
        assert bool((frozen.episode != active.ring.episode[ids]).all())
    begin = clock.mark()
    learned = _learn(pi, wm, critic, task, replay, snapshots, args.horizon, args.hist, device,
                     timing=clock if additional_audit else None)
    clock.end("learning", begin)
    if max(goal_checks, reward_checks, critic_checks) > 1e-6:
        raise RuntimeError("Replay 的 Goal、Critic 或 Reward 与采集不一致")
    extra = {}
    if additional_audit:
        extra = dict(critic_replay_error=critic_checks, audited_transitions=audited, timeouts=timeouts,
                     early_terminations=terminations, **{key+"_s": clock.seconds.get(key, 0.) for key in
                         ("world_model", "actor_update", "critic_update", "snapshot_read", "snapshot_write")})
        if active is not None:
            extra.update(generated=int(active.metrics[:, 1].sum()), replan_waste=int(active.metrics[:, 4].sum()),
                         generator_ring_bytes=active.storage_bytes)
            if hasattr(active, "accounting"):
                extra.update(reset_waste=int(active.accounting[0]), computed_goal_nodes=int(active.accounting[4]),
                             reused_goal_nodes=int(active.accounting[5]), sqp_fallback=int(active.solver.level_counts[3]))
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(pi=pi.state_dict(), wm=wm.state_dict(), critic=critic.state_dict(),
                        control_dt=DT, envs=b, learned=learned), checkpoint)
    count = b*args.steps-invalid
    card_utilization = None
    if device.type == "cuda":
        measured = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu",
                                             "--format=csv,noheader,nounits"], text=True).strip()
        card_utilization = int(measured) if measured.isdigit() else None
    return dict(device=str(device), source="R1" if online else "R0", envs=b, valid_transitions=count,
                invalid_transitions=invalid, resets=resets, actor_goal_dim=task.goals.spec.dim,
                obs_dim=task.obs_dim, critic_goal_dim=task.critic_dim+task.goals.spec.dim,
                collection_fps=count/clock.seconds["collection"],
                training_fps=count/(clock.seconds["collection"]+clock.seconds["learning"]),
                collection_s=clock.seconds["collection"], learning_s=clock.seconds["learning"],
                warmup_s=clock.seconds["warmup"], physics_s=clock.seconds.get("physics", 0.),
                actor_s=clock.seconds.get("actor", 0.), reward_s=clock.seconds.get("reward", 0.),
                reference_s=clock.seconds.get("reference_query", 0.)+clock.seconds.get("generation", 0.),
                reset_s=clock.seconds.get("reset", 0.), replay_s=clock.seconds.get("replay", 0.),
                replay_audit_s=clock.seconds.get("replay_audit", 0.),
                goal_replay_error=goal_checks, reward_replay_error=reward_checks,
                snapshot_bytes=snapshots.nbytes if online else 0,
                requested_reference_frames=int(snapshots.requested) if online else 0,
                copied_reference_frames=int(snapshots.copied) if online else 0,
                gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None,
                gpu_utilization_at_end_percent=card_utilization,
                **learned, **extra)


def main():
    os.environ["SUPERMIMIC_ROBOT"] = "roban"
    default = PROJECT/"outputs/m3_7_1/forward/F2/reference.npz"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--m4_reference", type=Path, default=default)
    parser.add_argument("--roban-config", type=Path, default=PROJECT/"../MySupermimic/configs/roban/m4_10_a.json")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--task", choices=("G1", "G3"), default="G1")
    parser.add_argument("--source", choices=("both", "online", "offline"), default="both")
    if "--audit" in __import__("sys").argv:
        args = parser.parse_args()
        config, _, _ = setup()
        audit_features(args.m4_reference, PROJECT/config["output"]/"rollout_integration"/"feature_parity.csv")
        return

    from isaaclab.app import add_launcher_args, launch_simulation
    from supermimic.integration.m4_task import M4TrackingSim, build_m4_task, make_m4_sim
    from supermimic.kinematics import RobotKinematics

    add_launcher_args(parser)
    args = parser.parse_args()
    config, _, solver = setup()
    task_config = json.loads(args.roban_config.read_text())
    for k, v in task_config.items():
        # 仅借用原任务与物理参数；训练规模、实验路径由本入口独立指定。
        if k not in vars(args) and k not in ("num_envs", "iterations"):
            setattr(args, k, v)
    args.reference_fps = None
    args.body_prior_weight = getattr(args, "body_prior_weight", 0.)
    args.wm_use_terrain = getattr(args, "wm_use_terrain", False)
    device = torch.device(args.device or "cuda:0")
    if device.type == "cuda" and not os.getenv("M311_CONTAINER_GPU_IDLE_CHECKED"):
        check_cuda(device)
    if args.steps < 4 or (args.goal_frames, args.goal_dt, args.horizon) != (10, .1, 16):
        parser.error("原型需至少四步真实采集，F2 合同为 10×0.1 s，BPTT 为 16 步")
    torch.set_num_threads(1)
    motion, goals, mdp, _ = build_m4_task(args, RobotKinematics(str(device)), [str(args.m4_reference)], str(device))
    reference_task = _online_reward(mdp, motion)
    cfg = make_m4_sim(str(device), args)
    with launch_simulation(cfg, args):
        env = M4TrackingSim(cfg, args.num_envs, motion, mdp, goals=goals, max_episode_steps=180)
        warmup_at = perf_counter()
        with torch.no_grad():
            for _ in range(4):
                env.advance_physics(env.pd_target(torch.zeros_like(env.a_prev)))
            sync(device)
        physics_warmup = perf_counter()-warmup_at
        rows = []
        modes = (False, True) if args.source == "both" else (args.source == "online",)
        for online in modes:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            rows.append(experiment(env, motion, reference_task if online else mdp, config, solver, args, online=online))
            rows[-1]["physics_warmup_s"] = physics_warmup
            suffix = f"_{args.task}" if args.task != "G1" else ""
            if args.source != "both":
                suffix += "_R1" if online else "_R0"
            output = PROJECT/config["output"]/"rollout_integration"/f"{device.type}_{args.num_envs}{suffix}.csv"
            _write_table(output, rows)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
