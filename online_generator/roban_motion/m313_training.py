"""真实 Newton 配对采集、混合 Episode、同步版本 Replay 和学习更新。"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import resource
import subprocess

import numpy as np
import torch

from .m3_11 import PROJECT, pick_commands, sync
from .m3_7 import _write_table
from .m311_kinematics import euler
from .m311_replay import VersionedSnapshotReplay, capture_reference
from .m311_solver import Failure
from .m312_rollout import _checkpoint, _reward_with_hands, _task, _warmup
from .m313_learning import Learner
from .m313_reference import FUTURE, HybridReference, LiveCache, SnapshotPool, StaticBank
from .m313_reward import LayeredKinematics, make_task
from .m313_support import PhaseTiming, engine, profile_reward_sections


F2 = PROJECT/"outputs/m3_7_1/forward/F2/reference.npz"


def load_task(config, device, *, mixed=False, source=None):
    ck = _checkpoint(source or PROJECT/config["policy"]["source"])
    if source is None and ck["iteration"] != config["policy"]["expect_iteration"]:
        raise ValueError("实验检查点轮次与已经选定的 M5.0 基线不同")
    if not mixed and not ck["args"].get("m51_group"):
        params, motion, _, task = _task(ck, F2, device)
        return ck, params, motion, task
    from supermimic.integration.m4_task import build_reference_tracking
    from supermimic.integration.m50_reference import MultiReferenceProvider, read_manifest
    from supermimic.integration.m50_task import MultiReferenceGoalSpec, MultiReferenceMDP
    from supermimic.integration.m51_task import StanceFootMDP
    from supermimic.kinematics import RobotKinematics
    from supermimic.transfer import assert_policy_checkpoint

    params = SimpleNamespace(**ck["args"])
    kin = RobotKinematics(device)
    lib = read_manifest(PROJECT/config["policy"]["manifest"])
    motion = MultiReferenceProvider(lib["train"], kin, device, root=PROJECT/"outputs", version=lib["reference_version"])
    spec = MultiReferenceGoalSpec("roban_foot", params.goal_frames, params.goal_dt)
    mdp = StanceFootMDP if ck["args"].get("m51_group") else MultiReferenceMDP
    _, _, task, _ = build_reference_tracking(params, kin, motion, spec, mdp)
    saved = ck["task_contract"]
    if (task.physics_contract(params) != ck["physical_contract"] or spec.contract() != ck["goal_contract"]
            or saved != task.contract()):
        raise ValueError("混合实验与冻结检查点的奖励、物理或目标契约不同")
    assert_policy_checkpoint(ck, params.hist, params.obs_adapter, not params.freeze_decoder,
                             obs_dim=task.obs_dim, observation_mode=task.observation_mode)
    return ck, params, motion, task


def pack_initial(g, state, ids, quat):
    p, R, _, _, q, _ = state
    return g.fk.pack(p[ids].to(g.fk.dtype), euler(quat(R[ids]).to(g.fk.dtype)), q[ids].to(g.fk.dtype))


@torch.no_grad()
def paired_bank(cpu, device, task, initial, steps=180):
    """仅用于配对实验的冻结离线基线，从与 R1 相同的真实复位起姿生成。"""
    from supermimic.rotations import mat_to_quat

    g = engine(cpu, 1, device, temporal=False)
    start = pack_initial(g, initial, g.envs, mat_to_quat)
    g.reset(g.envs, start, pick_commands(g.fk, g.envs, "G1"))
    if not bool(g.ensure_future().all()):
        raise RuntimeError("同源离线基线无法生成足够的参考")
    cache = LiveCache(g, LayeredKinematics(task.kin), task.motion, task)
    values = []
    # BPTT 仍能从最后一次采集节点查询至实际的第 66 个节点。
    for _ in range(steps+FUTURE+1):
        cache.prepare(g.envs)
        values.append(cache.data[0, int(g.ring.head[0]) % g.ring.capacity].clone())
        if len(values) < steps+FUTURE+1:
            g.advance()
    return StaticBank(torch.stack(values), g.envs.new_zeros(1), g.envs.new_full((1,), len(values)-1),
                      online_semantics=True)


class OfflineHistory:
    """旧 Episode 的静态参考数据由片段 IDs 重建。"""

    def __init__(self, provider, replay_steps):
        self.p = provider
        self.keys = provider.envs.new_zeros((replay_steps, len(provider.envs), 3))
        self.ptr = 0

    def add(self, ticket):
        self.keys[self.ptr] = torch.stack((ticket.first, ticket.episode, ticket.clip), -1)
        self.ptr = (self.ptr+1) % len(self.keys)

    def load(self, rows, envs):
        first, episode, clip = self.keys[rows, envs].unbind(-1)
        return self.p.ticket(envs, first, episode, clip, torch.zeros_like(first, dtype=torch.bool),
                             None, self._read)

    def _read(self, ticket, ticks, _):
        return self.p.bank.read(ticket.clip, ticks)

    @property
    def nbytes(self):
        return self.keys.numel()*self.keys.element_size()


class Collection:
    def __init__(self, sim, motion, original, bank, cpu, config, args, mode):
        self.sim, self.motion, self.config, self.args, self.mode = sim, motion, config, args, mode
        b, dev = sim.N, args.device
        self.device = torch.device(dev)
        self.probability = 0. if mode == "R0" else args.probability
        self.g = engine(cpu, b, dev, temporal=mode == "R2", capture=not args.disable_graph) if self.probability else None
        cache = None
        if mode == "R1":
            if self.probability != 1. or original.stance_foot_terms:
                raise ValueError("历史 R1 使用整批在线和 M5.0 原奖励")
            self.task = _reward_with_hands(original, motion)
        else:
            self.task = make_task(original, shared=not args.raw_reward, layered=not args.raw_reward)
            if self.g:
                cache = LiveCache(self.g, self.task.kin, motion, original)
        self.provider = HybridReference(bank, cache, b, dev)
        self.rng = torch.Generator(device=dev).manual_seed(config["seed"])
        self.resets = 0
        self.resample_count = 0
        self.counted = torch.zeros(6, device=dev, dtype=torch.long)
        self.observed_commands = []
        self.changes = 0
        limits = config["reference"]
        self.command_low = torch.tensor((limits["step_length"][0], limits["step_frequency"][0], limits["yaw_rate"]),
                                        device=dev, dtype=torch.float64)
        self.command_high = torch.tensor((limits["step_length"][1], limits["step_frequency"][1], limits["yaw_rate"]),
                                         device=dev, dtype=torch.float64)

    def draw(self, size):
        k = torch.rand((size, 3), device=self.device, dtype=torch.float64, generator=self.rng)
        return torch.lerp(self.command_low, self.command_high, k)

    @torch.no_grad()
    def reset(self, ids):
        from supermimic.rotations import mat_to_quat

        sim, g, controller = self.sim, self.g, self.provider
        if self.args.mixed:
            clips = torch.randint(len(self.motion.clip_start), (len(ids),), device=self.device, generator=self.rng)
            frames = self.motion.clip_start[clips]
        else:
            clips = torch.zeros_like(ids)
            frames = None
        if self.probability in (0., 1.):
            source = torch.full_like(ids, self.probability == 1., dtype=torch.bool)
        else:
            source = torch.rand(len(ids), device=self.device, generator=self.rng) < self.probability
        sim.reset(ids, frames)
        controller.reset(ids, clips, source)
        self.resets += len(ids)
        if g is None:
            return
        g.failure[ids[~source]] = Failure.INACTIVE
        enabled = ids[source]
        if not len(enabled):
            return
        initial = pack_initial(g, sim.state(), enabled, mat_to_quat)
        command = self.draw(len(enabled)) if self.args.mixed else pick_commands(g.fk, enabled, "G1")
        for _ in range(4):
            g.reset(enabled, initial_states=initial, gait_commands=command)
            served = g.ensure_future()
            bad = ~served[enabled]
            if not bool(bad.any()):
                break
            if not self.args.mixed:
                raise RuntimeError(f"配对复位未能生成完整参考，失败码 {g.failure[enabled[bad]].tolist()}")
            enabled, initial = enabled[bad], initial[bad]
            self.resample_count += len(enabled)
            command = self.draw(len(enabled))
        else:
            raise RuntimeError(f"连续指令多次无法生成参考，失败节点 {g.failure_tick[enabled].tolist()}")
        self.observed_commands.append(g.request[ids[source]].clone())

    def issue(self, f):
        if self.mode == "R1":
            snap = capture_reference(self.g)
            torch._assert_async((snap.first == f).all(), "基线参考时钟与物理 Episode 不一致")
            return snap
        return self.provider.issue(f)

    def new_replay(self, sample, steps):
        if self.mode == "R1":
            return VersionedSnapshotReplay(sample, steps, self.g.ring.capacity)
        if self.g is None:
            return OfflineHistory(self.provider, steps)
        return SnapshotPool(self.provider, steps)

    def advance(self, reset):
        if self.mode == "R1":
            torch._assert_async(self.g.advance().valid.all(), "原版 R1 参考未发布")
        elif self.g is not None:
            mask = self.provider.online & ~reset
            if self.mode == "R2":
                self.g.step_training(mask)
            else:
                result = self.g.advance(mask)
                torch._assert_async((result.valid | ~mask).all(), "参考发布无效")

    def replan(self, step):
        if self.g is None:
            return
        live = self.provider.online_envs
        ids = live[(live+step//250).remainder(5) == 0]
        if len(ids):
            self.g.set_commands(ids, self.draw(len(ids)))
            ok = self.g.ensure_future()
            torch._assert_async(ok[ids].all(), "动态命令后缺失训练窗口")
            self.changes += len(ids)


def _allocation(device):
    if torch.device(device).type != "cuda":
        return dict(rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    card = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    used, load = map(float, card.split(","))
    reserved = torch.cuda.memory_reserved(device)/2**20
    return dict(gpu_total_mib=used, gpu_utilization_percent=load, torch_reserved_mib=reserved,
                torch_allocated_mib=torch.cuda.memory_allocated(device)/2**20,
                non_torch_mib=max(0., used-reserved))


def checked_physics(sim, before, target, *, isolate_recoverable=False, validator=None):
    # 沿用 M4.2 原 Step 的 EPA 迭代位生命周期，再执行独立校验。
    if sim.mdp.action_mapping == "standing_offset" and sim._solver_overflow is not None:
        sim._solver_overflow.bitwise_and_(~int(sim._overflow_type.ITERATIONS))
    after = sim.advance_physics(target)
    evaluation = sim.eval_mode
    try:
        if isolate_recoverable:
            # 批量闭环按试次终止，保留原检查并继续其余环境。
            sim.eval_mode = False
        guard = sim.validate_physics_step if validator is None else validator
        return after, guard(before, after, target)
    finally:
        sim.eval_mode = evaluation


@torch.no_grad()
def _record_audit(task, chosen, restored, s, s1, f, ep, xi, action, previous, context, goal, reward):
    reference = task.goals.goal(s, f, ep, restored)
    recomputed = task.reward(s1, f+1, action, previous, command=restored, ep_step=ep+1, **context)
    critic = task.critic_features(s, f, xi, command=chosen, ep_step=ep)
    replay_critic = task.critic_features(s, f, xi, command=restored, ep_step=ep)
    errors = torch.stack(((goal-reference).abs().amax(), (reward-recomputed).abs().amax(),
                          (critic-replay_critic).abs().amax()))
    torch._assert_async((errors <= 2e-6).all(), "Replay 的 Goal、Reward 或 Critic 与采集不一致")
    return errors


def experiment(sim, motion, original, bank, cpu, ck, params, config, args, mode):
    from supermimic.buffer import ReplayBuffer
    from supermimic.mdp import flatten_state, unflatten_state

    device = torch.device(args.device)
    steps, count = args.steps, sim.N
    args.probability = args.probability if args.mixed else 1.
    torch.manual_seed(config["seed"])
    timing = PhaseTiming(device)
    t = perf_counter()
    m = Collection(sim, motion, original, bank, cpu, config, args, mode)
    task = m.task
    env = m.provider.envs
    network = Learner(task, ck, params, device)
    replay = ReplayBuffer(args.capacity, count, str(device), action_context=True)
    history = torch.zeros((count, params.hist, task.obs_dim), device=device)
    m.reset(env)
    with torch.no_grad():
        snap = m.issue(sim.ep_step.clone())
        with timing.phase("snapshot_allocation"):
            snapshots = m.new_replay(snap, args.capacity)
        s = sim.state()
        goal = task.goals.goal(s, sim.ep_step, sim.ep_step, snap)
        network.pi(task.obs(s, sim.a_prev)[:, None].expand_as(history), goal)
    sync(device)
    prefill = perf_counter()-t
    m.resets = 0
    reset_lengths, audited = [], 0
    memory = []
    max_error = torch.zeros(3, device=device)
    collector_elapsed = learning_elapsed = 0.
    last = {}
    updates = 0
    sampled = torch.zeros(3, device=device, dtype=torch.long)
    trace = None
    kernels = []
    trace_first = min(8, max(1, steps-args.trace_steps))
    trace_last = min(steps-1, trace_first+args.trace_steps-1)
    if args.trace_steps:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        trace = torch.profiler.profile(activities=activities)
    collector_start = perf_counter()
    for i in range(steps):
        if trace and i == trace_first:
            trace.start()
        timing.on = (i < 420 and args.profile) or i % args.audit_stride == 0
        phase = timing.phase
        with torch.no_grad():
            if args.dynamic and i and i % 250 == 0:
                with phase("replanning"):
                    m.replan(i)
            with phase("state_and_current_reference"):
                S, f, xi = sim.state(), sim.ep_step.clone(), sim.xi
            with phase("snapshot_gather"):
                anchor = m.issue(f)
            with phase("future_goal"):
                goal = task.goals.goal(S, f, f, anchor)
            with phase("actor_observation"):
                observation = task.obs(S, sim.a_prev, xi, f)
                history = torch.where((f == 0)[:, None, None], observation[:, None],
                                      torch.cat((history[:, 1:], observation[:, None]), 1))
            with phase("actor_forward"):
                action = network.pi(history, goal)
                target = sim.pd_target(action)
                previous = sim.a_prev.clone()
            with phase("physics"):
                nxt, usable = checked_physics(sim, S, target)
            if usable is not None:
                nxt = tuple(torch.where(usable.reshape((count,)+(1,)*(x.ndim-1)), x, y)
                            for x, y in zip(nxt, S, strict=True))
            with phase("reward"):
                context, fields = sim.action_context(target, previous)
                flat = flatten_state(nxt)
                state_after = unflatten_state(flat)
                section = profile_reward_sections(timing) if trace_first <= i <= trace_last else nullcontext()
                with section:
                    reward = task.reward(state_after, f+1, action, previous, command=anchor, ep_step=f+1, **context)
                term = task.termination(state_after, f+1)
                timeout = f+1 >= sim.max_episode_steps
                if args.mixed:
                    lengths = motion.clip_len[m.provider.clips]-1
                    timeout = torch.where(m.provider.online, timeout, f+1 >= lengths)
                invalid = torch.zeros_like(term) if usable is None else ~usable
                manual = (i == steps//2) & (env == 0)
                reset = term | timeout | invalid | manual
            with phase("snapshot_copy"):
                slot = replay.ptr
                snapshots.add(anchor)
            with phase("replay_write"):
                transition = dict(s=flatten_state(S), s1=flat, f=f, ep_step=f, xi=xi, a=action, a_prev=previous,
                                  r=reward, term=term, done=reset, timeout=timeout, **fields)
                if usable is not None:
                    transition["valid"] = usable
                replay.add(transition)
            audit = args.mode == "debug" or i % args.audit_stride == 0 or i == steps-1
            if audit:
                with phase("independent_audit"):
                    restore = snapshots.load(torch.full_like(env, slot), env)
                    err = _record_audit(task, anchor, restore, S, state_after, f, f, xi, action, previous, context, goal, reward)
                    max_error = torch.maximum(max_error, err)
                    audited += count
            sim.f, sim.ep_step, sim.a_prev = sim.f+1, f+1, action.clone()
            m.counted += torch.stack((invalid.sum(), (term & ~invalid).sum(), (timeout & ~term & ~invalid).sum(),
                                     (manual & ~(term | timeout | invalid)).sum(),
                                     (m.provider.online & ~invalid).sum(), (~invalid).sum()))
            with phase("reference_generation"):
                m.advance(reset)
            ids = env[reset]
            if len(ids):
                with phase("reset_refill"):
                    reset_lengths.append((f[ids]+1).clone())
                    m.reset(ids)
        if args.stress and ((i+1) % args.capacity == 0 or i == steps-1):
            sync(device)
            sample = snapshots.counts() if hasattr(snapshots, "counts") else dict(snapshot_bytes=snapshots.nbytes)
            memory.append(dict(step=i+1, source=mode, wraps=max(0, (i+1)//args.capacity-1),
                               replay_bytes=sum(x.numel()*x.element_size() for x in replay.data.values()),
                               **sample, **_allocation(device)))
            print(mode, "长期采集", i+1, "/", steps, "已有学习更新", updates, flush=True)
        if i+1 == steps or (args.update_stride and (i+1) % args.update_stride == 0):
            sync(device)
            collector_elapsed += perf_counter()-collector_start
            t = perf_counter()
            if args.warm_learner is not None and not updates:
                network.load(args.warm_learner)
            timing.on = True
            last, sources = network.update(replay, snapshots, timing, actor=not args.adapt)
            sampled += sources
            updates += 1
            sync(device)
            learning_elapsed += perf_counter()-t
            collector_start = perf_counter()
        if trace and i == trace_last:
            trace.stop()
            kernels = [dict(operation=x.key, calls=x.count, self_cpu_us=x.self_cpu_time_total,
                            self_device_us=x.self_device_time_total) for x in trace.key_averages()
                       if x.key.startswith(("m313.", "cuda", "aten::")) or x.self_device_time_total]
    invalid, early, timeout, forced, online, transitions = m.counted.tolist()
    reloaded = False
    if mode == "R2" and (args.save or args.verify_save):
        with TemporaryDirectory(prefix="m313_checkpoint_") as temp:
            path = args.save or Path(temp)/"smoke.pt"
            network.save(path, updates)
            if network.load(path) != updates:
                raise RuntimeError("冒烟检查点轮次错误")
            reloaded = True
    actor_online, actor_offline, mixed_batches = sampled.tolist()
    stats = dict(source=mode, mode=args.mode, device=str(device), envs=count, steps=steps,
                 nominal_online=m.probability, observed_online=online/max(1, transitions), valid=transitions,
                 invalid=invalid, early_stops=early, timeouts=timeout, forced_resets=forced, resets=m.resets,
                 replans=m.changes, resampled_gaits=m.resample_count, initialization_s=prefill,
                 collection_s=collector_elapsed, update_s=learning_elapsed, updates=updates,
                 checkpoint_reloaded=reloaded, actor_samples_online=actor_online,
                 actor_samples_offline=actor_offline, actor_batches_mixed=mixed_batches,
                 collection_fps=transitions/collector_elapsed, total_fps=transitions/(collector_elapsed+learning_elapsed),
                 audited=audited, goal_error=float(max_error[0]), reward_error=float(max_error[1]),
                 critic_error=float(max_error[2]), snapshot_bytes=snapshots.nbytes,
                 replay_bytes=sum(x.numel()*x.element_size() for x in replay.data.values()),
                 **{k: float(v) for k, v in last.items()}, **_allocation(device))
    if isinstance(snapshots, SnapshotPool):
        stats.update(snapshots.counts(), cached_nodes=int(m.provider.cache.computed),
                     cache_requested=m.provider.cache.requested, cache_bytes=m.provider.cache.nbytes)
    if reset_lengths:
        length = torch.cat(reset_lengths)
        stats.update(episode_min_steps=int(length.min()), episode_max_steps=int(length.max()),
                     episode_mean_steps=float(length.float().mean()))
    if m.observed_commands:
        commands = torch.cat(m.observed_commands)
        stats.update(step_length_min_m=float(commands[:, 0].min()), step_length_max_m=float(commands[:, 0].max()),
                     frequency_min_hz=float(commands[:, 1].min()), frequency_max_hz=float(commands[:, 1].max()))
    if m.g is not None:
        stats.update(generated=int(m.g.metrics[:, 1].sum()), replanned_nodes=int(m.g.metrics[:, 4].sum()),
                     duplicate_nodes=int(getattr(m.g, "duplicates", 0)),
                     fallbacks=int(m.g.solver.level_counts[3]))
    return stats, timing.results(), memory, kernels


def run(config, cpu, args, output):
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import M4TrackingSim, make_m4_sim

    ck, params, motion, task = load_task(config, args.device, mixed=args.mixed, source=args.checkpoint)
    if args.learning_batch:
        params.pi_batch, params.wm_batch = args.learning_batch, args.learning_batch
    if params.horizon != 16 or params.goal_frames != 10 or params.goal_dt != .1:
        raise ValueError("Checkpoint 必须使用原始 67 节点训练契约")
    cfg = make_m4_sim(args.device, params)
    rows, profile, mem, operators = [], [], [], []
    with launch_simulation(cfg, args):
        sim = M4TrackingSim(cfg, args.envs, motion, task, goals=task.goals, max_episode_steps=None if args.mixed else 180)
        warm = _warmup(sim, args.device)
        sim.reset(torch.arange(args.envs, device=args.device))
        start = perf_counter()
        bank = StaticBank.from_motion(motion, task) if args.mixed else paired_bank(cpu, args.device, task, sim.state())
        sync(args.device)
        offline_bank_s = perf_counter()-start
        for mode in args.groups:
            row, costs, memory, kernels = experiment(sim, motion, task, bank, cpu, ck, params, config, args, mode)
            rows.append(row | dict(physics_warmup_s=warm, policy_iteration=ck["iteration"],
                                   offline_bank_s=offline_bank_s, offline_bank_bytes=bank.nbytes,
                                   learning_batch=params.pi_batch, critic_updates=params.critic_epochs*params.critic_minibatches))
            profile.extend(dict(source=mode, mode=args.mode, **r) for r in costs)
            mem.extend(memory)
            operators.extend(dict(source=mode, mode=args.mode, **r) for r in kernels)
            base = next((r for r in rows if r["source"] == "R0"), None)
            if base:
                for r in rows:
                    r["collection_efficiency"] = r["collection_fps"]/base["collection_fps"]
                    r["training_efficiency"] = r["total_fps"]/base["total_fps"]
            _write_table(output, rows)
            if args.profile:
                _write_table(output.with_name(output.stem+"_modules.csv"), profile)
            if mem:
                _write_table(output.with_name(output.stem+"_memory.csv"), mem)
            if operators:
                _write_table(output.with_name(output.stem+"_operators.csv"), operators)
            print(mode, args.envs, round(row["collection_fps"], 2), row["valid"], row["updates"], flush=True)
    return rows
