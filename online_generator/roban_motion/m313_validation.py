"""对照试验、独立 FK 验收和版本回放寿命检查。"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .m3_11 import _bench_event, pick_commands, sync
from .m3_7 import _write_table
from .m310_experiment import random_commands, scripted_commands
from .m311_solver import DT, Failure
from .m312_audit import metrics
from .m312_bench import configuration as configuration312
from .m312_media import archive, dynamics, snapshot as frame_snapshot, validate
from .m313_support import engine


def _served(g):
    if not bool(g.ensure_future().all()):
        raise RuntimeError(f"未来窗口失败，节点 {g.failure_tick.tolist()}，失败码 {g.failure.tolist()}")


def _new(cpu, count, args, source, command="G3"):
    g = engine(cpu, count, args.device, temporal=source == "R2", capture=not args.disable_graph)
    g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, command))
    return g


def _sample_ms(device, fn):
    start = perf_counter()
    cuda = torch.device(device).type == "cuda"
    if cuda:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
    result = fn()
    if cuda:
        b.record()
        b.synchronize()
    return result, 1e3*(perf_counter()-start), a.elapsed_time(b) if cuda else None


@torch.no_grad()
def benchmark(cfg, old, cpu, args, output):
    import csv

    controls = args.steps
    repeats = args.repetitions or cfg["benchmark"]["repetitions"]
    rng_seed = configuration312()["seed"]
    tag = torch.device(args.device).type+("_eager" if args.disable_graph else "")
    path = output/"generator"/f"{tag}_benchmark.csv"
    sizes = args.batches or cfg["benchmark"]["batch_sizes"]
    rows = []
    if path.is_file():
        with path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if int(r["batch"]) not in sizes]
    for count in sizes:
        for workload in ("W1", "W2", "W3"):
            for source in ("R1", "R2"):
                start = perf_counter()
                g = _new(cpu, count, args, source, "G1" if workload == "W1" else "G3")
                sync(args.device)
                init = perf_counter()-start
                _, prefill, prefill_cuda = _sample_ms(args.device, lambda: _served(g))
                for _ in range(10):
                    g.advance()
                sync(args.device)
                for repeat in range(1, repeats+1):
                    prior, levels = g.metrics.clone(), g.solver.level_counts.clone()
                    duplicate0 = int(getattr(g, "duplicates", 0))
                    if torch.device(args.device).type == "cuda":
                        torch.cuda.reset_peak_memory_stats(args.device)
                    rng = np.random.default_rng(rng_seed)
                    events, wall, stream = [], [], []
                    start = perf_counter()
                    for i in range(controls):
                        def control():
                            e = _bench_event(g, rng, i, workload)
                            if e is not None:
                                events.append(e)
                            g.provider.get_current(g.envs)
                            return g.advance().valid
                        valid, ms, cu = _sample_ms(args.device, control)
                        if not bool(valid.all()) or bool((g.failure != Failure.OK).any()):
                            raise RuntimeError(f"{source} {workload} B{count} 第 {i} 步丢失发布节点")
                        wall.append(ms)
                        if cu is not None:
                            stream.append(cu)
                    elapsed = perf_counter()-start
                    attempted, valid, it, fail, obsolete, replan = (g.metrics-prior).sum(0).tolist()
                    _, fixed, local, sqp, succeeded = (g.solver.level_counts-levels).tolist()
                    graph = getattr(g, "block_graph", None)
                    duplicate = int(getattr(g, "duplicates", 0))-duplicate0
                    row = dict(workload=workload, source=source, device=args.device, batch=count, repeat=repeat,
                               controls=controls, consumed=count*controls, published=valid, attempted=attempted+duplicate,
                               duplicate=duplicate, failed=fail, invalidated=obsolete, replanned_envs=replan,
                               fixed_success=fixed, local_success=local, sqp_fallback=sqp, solver_success=succeeded,
                               initialize_s=init, prefill_ms=prefill, prefill_stream_ms=prefill_cuda,
                               steady_s=elapsed, useful_fps=count*controls/elapsed, generated_fps=valid/elapsed,
                               mean_iterations=it/max(1, attempted), ring_mib=g.storage_bytes/2**20,
                               graph_captures=graph.capture_count if graph else 0,
                               graph_capture_s=graph.capture_s if graph else 0.,
                               peak_mib=torch.cuda.max_memory_allocated(args.device)/2**20 if stream else None,
                               **metrics("wall_ms", wall), **metrics("stream_ms", stream))
                    for name in ("reset", "replan"):
                        row.update(metrics(name+"_ms", [1000*t for what, t, _ in events if what == name]))
                    rows.append(row)
                    _write_table(path, rows)
                    print(workload, source, count, repeat, f"{row['useful_fps']:.1f}", flush=True)
                del g


@torch.no_grad()
def temporal(cfg, old, cpu, args, output):
    count = (args.batches or ([256] if torch.device(args.device).type == "cuda" else [6]))[0]
    turns = args.repetitions or cfg["benchmark"]["repetitions"]
    ratios = [1/count, *cfg["benchmark"]["reset_ratios"]]
    rows, parity = [], []
    pair = [_new(cpu, count, args, source) for source in ("R1", "R2")]
    for g in pair:
        _served(g)
    for i in range(max(100, args.steps)):
        if i in (15, 45):
            for g in pair:
                ids = g.envs[::3]
                commands = g.fk.tensor((.18, 1., .08)).expand(len(ids), 3)
                if i == 15:
                    g.set_commands(ids, commands)
                else:
                    g.reset(ids, gait_commands=commands)
                _served(g)
        a, b = (frame_snapshot(g) for g in pair)
        err = [np.abs(x-y).max(initial=0.) for x, y in zip(a, b, strict=True)
               if x.dtype != np.bool_]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=0.)
        parity.append(max(err))
        for g in pair:
            if not bool(g.advance().valid.all()):
                raise RuntimeError("部分复位后未连续发布")
    for source, g in zip(("R1", "R2"), pair, strict=True):
        for ratio in ratios:
            ids = g.envs[:max(1, round(count*ratio))]
            for repeat in range(1, turns+1):
                before = g.metrics.clone()
                _, ms, cu = _sample_ms(args.device, lambda: (g.reset(ids, gait_commands=pick_commands(g.fk, ids, "G3")),
                                                            _served(g)))
                tick = g.ring.head[ids]
                assert bool((tick == 0).all())
                rows.append(dict(source=source, batch=count, event="reset", ratio=ratio, envs=len(ids), repeat=repeat,
                                 wall_ms=ms, stream_ms=cu, published=int((g.metrics-before)[:, 1].sum()),
                                 reference_max_abs=max(parity)))
        for i in range(30):
            g.advance()
        ids = g.envs[::max(1, count//4)]
        before = g.ring.head[ids].clone()
        old = g.provider.get_current(ids).frame.active_command
        requested = g.fk.tensor((.19, 1., 0.)).expand_as(old).clone()
        requested[:, 0] = torch.where(old[:, 0] == .19, .16, .19)
        request_begin = perf_counter()
        start = torch.cuda.Event(enable_timing=True) if torch.device(args.device).type == "cuda" else None
        if start is not None:
            start.record()
        _, receive, receive_cuda = _sample_ms(args.device, lambda: g.set_commands(ids, requested))
        plan = g.root.plan
        submitted = []
        ready = []

        def measured_plan(*a, **kw):
            result = plan(*a, **kw)
            submitted.append(1e3*(perf_counter()-request_begin))
            if start is not None:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                ready.append(event)
            return result

        g.root.plan = measured_plan
        try:
            _, publish, publish_cuda = _sample_ms(args.device, lambda: _served(g))
        finally:
            g.root.plan = plan
        first = before.new_full(before.shape, -1)
        for i in range(230):
            changed = (g.provider.get_current(ids).frame.active_command == requested).all(-1)
            first = torch.where(changed & (first < 0), g.ring.head[ids]-before, first)
            if bool((first >= 0).all()):
                break
            g.advance()
        rows.append(dict(source=source, batch=count, event="replan", ratio=len(ids)/count, envs=len(ids),
                         receive_ms=receive, receive_stream_ms=receive_cuda, plan_publish_ms=publish,
                         command_to_plan_submit_ms=submitted[-1] if submitted else None,
                         command_to_plan_ready_stream_ms=start.elapsed_time(ready[-1]) if ready else None,
                         command_to_publish_ms=receive+publish,
                         plan_publish_stream_ms=publish_cuda, command_effect_min_steps=int(first.min()),
                         command_effect_max_steps=int(first.max()), reference_max_abs=max(parity)))
    path = output/"generator"/f"{torch.device(args.device).type}_temporal_B{count}.csv"
    _write_table(path, rows)


def _trajectory(cfg, old, cpu, args, source, lengths):
    cases = tuple(old["cases"].values())
    emits = [scripted_commands(case["commands"]) if "commands" in case else random_commands(case) for case in cases]
    g = _new(cpu, len(cases), args, source)
    g.reset(g.envs, gait_commands=g.fk.tensor([emit(0) for emit in emits]))
    _served(g)
    records = []
    masks = g.fk.index(lengths)
    for i in range(max(lengths)+1):
        changes = [(j, value) for j, (end, emit) in enumerate(zip(lengths, emits, strict=True))
                   if 0 < i <= end and (value := emit(i)) is not None]
        if changes:
            ids, commands = zip(*changes, strict=True)
            g.set_commands(g.fk.index(ids), g.fk.tensor(commands))
            _served(g)
        records.append(frame_snapshot(g))
        if i < max(lengths) and not bool(g.advance(masks > i).valid.all()):
            raise RuntimeError(f"{source} 第 {i} 步没有可用参考")
    return archive(records), g.solver.level_counts.tolist(), int(getattr(g, "duplicates", 0))


@torch.no_grad()
def quality(cfg, old, cpu, args, output):
    labels = tuple(old["cases"])
    lengths = [round(min(c["duration_s"], args.seconds or np.inf)/DT) for c in old["cases"].values()]
    orig, old_levels, _ = _trajectory(cfg, old, cpu, args, "R1", lengths)
    improved, new_levels, dup = _trajectory(cfg, old, cpu, args, "R2", lengths)
    out = output/"quality"
    tag = torch.device(args.device).type+("_short" if args.seconds else "")
    rows = []
    for i, (label, length) in enumerate(zip(labels, lengths, strict=True)):
        a = {k: x[:length+1, i] for k, x in orig.items()}
        b = {k: x[:length+1, i] for k, x in improved.items()}
        for key, x in a.items():
            np.testing.assert_allclose(x, b[key], atol=1e-10, rtol=0., err_msg=f"{label}.{key}")
        delta = {key+"_difference": np.abs(a[key]-b[key]).max() for key in
                 ("root_position", "root_quaternion", "joints", "joint_velocity", "target_feet", "actual_feet")}
        delta["joint_accelerations_difference"] = np.abs(
            np.diff(a["joints"], n=2, axis=0)-np.diff(b["joints"], n=2, axis=0)).max()/DT**2
        for name, data in (("R1", a), ("R2", b)):
            row = dict(case=label, source=name, **delta, **validate(cpu, data, configuration312()))
            rows.append(row)
            print(row["case"], name, row["frames"], row["foot_m_max"], row["stance_drift_m"], flush=True)
    assert old_levels == new_levels
    for row in rows:
        row.update(total_fixed=old_levels[1], total_local=old_levels[2], total_sqp=old_levels[3],
                   duplicates=dup if row["source"] == "R2" else 0)
    _write_table(out/f"reference_{tag}.csv", rows)
    if not args.seconds:
        # 用首条直走的完整接触段独立复核相内逆动力学。
        n = lengths[0]+1
        sample = {k: np.concatenate((x[:n, :1], improved[k][:n, :1]), axis=1) for k, x in orig.items()}
        sample.update(names=("R1", "R2"), time=np.arange(n)*DT)
        dynamics(cpu, sample, out/f"dynamics_{tag}.csv")
        _reference_figure(orig, improved, labels, rows, output/"figures"/"reference_regression.png")


def _reference_figure(orig, improved, labels, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = (orig, improved)
    styles = (("M3.12", "-", "tab:blue"), ("M3.13", "--", "tab:orange"))
    segment = slice(0, 751)
    t = np.arange(751)*DT
    j = labels.index("O5")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for a in axes.flat:
        a.grid(alpha=.22)
    for data, (name, style, color) in zip(paths, styles, strict=True):
        root = data["root_position"][segment, j]
        foot = data["actual_feet"][segment, j, 0]
        axes[0, 0].plot(root[:, 0], root[:, 1], style, color=color, label=name)
        axes[0, 1].plot(t, foot[:, 2]*1000, style, color=color, label=name)
        axes[0, 2].plot(t, data["joints"][segment, j, 4], style, color=color, label=name)
        axes[1, 0].plot(t, data["joint_velocity"][segment, j, 4], style, color=color, label=name)
        axes[1, 1].plot(t[1:-1], np.diff(data["joints"][segment, j, 4], n=2)/DT**2,
                        style, color=color, label=name)
    for side, color in ((0, "tab:blue"), (1, "tab:orange")):
        active = improved["contacts"][segment, j, side]
        axes[0, 1].fill_between(t, 0, 1.1, where=active, step="pre", color=color, alpha=.18)
    axes[0, 0].set(xlabel="Root x (m)", ylabel="Root y (m)", title="O5 root trajectory")
    axes[0, 0].set_aspect("equal", adjustable="datalim")
    axes[0, 1].set(xlabel="Time (s)", ylabel="Left sole z (mm)", title="O5 sole and support windows")
    axes[0, 2].set(xlabel="Time (s)", ylabel="Joint angle (rad)", title="O5 left knee")
    axes[1, 0].set(xlabel="Time (s)", ylabel="Velocity (rad/s)", title="O5 left knee")
    axes[1, 1].set(xlabel="Time (s)", ylabel="Acceleration (rad/s²)", title="O5 left knee")
    select = [r for r in rows if r["source"] == "R2"]
    axes[1, 2].plot(labels, [r["foot_m_max"]*1000 for r in select], "o-", label="Foot position")
    axes[1, 2].plot(labels, [r["stance_drift_m"]*1000 for r in select], "s-", label="Stance drift")
    axes[1, 2].set(ylabel="Independent FK error (mm)", title="O1–O6 peak errors")
    for ax in (axes[0, 0], axes[1, 2]):
        ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _state(node, *, noisy=False):
    state = [node[k][:, 0] for k in ("root_p", "root_R", "root_v", "root_w", "q", "qd")]
    if noisy:
        rng = torch.Generator(device=state[0].device).manual_seed(313)
        state = [x+(.004 if j < 4 else .04)*torch.randn(x.shape, device=x.device, generator=rng)
                 if j != 1 else x for j, x in enumerate(state)]
    return tuple(state)


def _reward_parity(reference, candidate, old_ticket, new_ticket, s, old_f, new_f, params, ck, label):
    from supermimic.mdp import flatten_state
    from supermimic.robot_contract import XI_DIM

    from .m313_learning import Learner

    action = .15*torch.sin(s[4])
    previous, older = action*.9, action*.75
    startup_q = s[4].detach().clone()
    kwargs = dict(a_prev2=older, pd_target=candidate.executed_target(action, startup_q, new_f))
    xi = s[0].new_zeros((len(old_f), XI_DIM))
    xi[:, 0] = .75
    rows = []

    def measure(key, a, b, tolerance=2e-6):
        difference = float((a.detach()-b.detach()).abs().max())
        torch.testing.assert_close(a, b, rtol=tolerance, atol=tolerance, msg=f"{label}/{key}: {difference:.3g}")
        rows.append(dict(experiment=label, metric=key, samples=a.numel(), max_abs_difference=difference))
        return difference

    differentiable = []
    for name, task, anchor, f in (("original", reference, old_ticket, old_f), ("cached", candidate, new_ticket, new_f)):
        state = tuple(x.detach().clone().requires_grad_() for x in s)
        act = action.detach().clone().requires_grad_()
        r, terms = task.reward(state, f, act, previous, terms=True, command=anchor, ep_step=new_f, **kwargs)
        goal = task.goals.goal(state, f, new_f, anchor)
        crit = task.critic_features(state, f, xi, command=anchor, ep_step=new_f)
        gradients = torch.autograd.grad(r.sum() + .001*goal.sum() + .001*crit.sum(), (*state, act))
        differentiable.append((r, terms, goal, crit, gradients))
        if ck is not None:
            learner = Learner(task, ck, params, s[0].device)
            flat = flatten_state(s).detach()
            start = dict(s=flat, xi=xi, f=f, ep_step=new_f, a_prev=previous, a_prev2=older, startup_q=startup_q)
            history = dict(s=flat[:, None].expand(-1, params.hist, -1),
                           a_prev=previous[:, None].expand(-1, params.hist, -1))
            loss, features, reward, termination = learner.imagination(start, history, anchor)
            grad = torch.autograd.grad(loss, (*learner.pi.parameters(), *learner.wm.parameters()), allow_unused=True)
            targets = learner.critic_targets(features, reward, termination)
            critic_loss = (learner.critic(features[:-1])-targets).square().mean()
            critic_grad = torch.autograd.grad(critic_loss, tuple(learner.critic.parameters()))
            # 从连续参考状态构造监督对，沿用实际 WM 的状态、控制及目标定义。
            fields = ("root_p", "root_R", "root_v", "root_w", "q", "qd")
            ticks = f[:, None]+torch.arange(params.wm_window+1, device=f.device)
            node = task.motion.sample(ticks, anchor) if name == "original" else anchor.sample(ticks, fields)
            before = tuple(node[k][:, :-1] for k in fields)
            after = tuple(node[k][:, 1:] for k in fields)
            target = learner.wm.targets(before, after)
            executed = task.effective_action(kwargs["pd_target"])
            window = dict(s=flatten_state(before), s1=flatten_state(after),
                          a_exec=executed[:, None].expand(-1, params.wm_window, -1),
                          xi=xi[:, None].expand(-1, params.wm_window, -1),
                          mask=xi.new_ones((len(f), params.wm_window)))
            wm_loss = learner.world_loss(window)
            wm_grad = torch.autograd.grad(wm_loss, tuple(learner.wm.parameters()))
            differentiable[-1] += (loss.detach(), features, reward, termination, grad,
                                   targets, critic_loss.detach(), critic_grad, target, wm_loss.detach(), wm_grad)
    a, b = differentiable
    for key, x, y in zip(("reward", "terms", "actor_goal", "critic_goal", "state_and_action_gradient",
                          "bptt_loss", "bptt_features", "bptt_reward", "bptt_termination", "bptt_actor_wm_gradient",
                          "critic_targets", "critic_loss", "critic_gradient", "wm_targets", "wm_loss", "wm_training_gradient"),
                         a, b, strict=True):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for term in x:
                measure(term, x[term], y[term])
        elif isinstance(x, tuple):
            peak, total, dot, squared_a, squared_b = 0., 0, 0., 0., 0.
            for i, (v, w) in enumerate(zip(x, y, strict=True)):
                if v is None:
                    assert w is None
                    continue
                total += v.numel()
                peak = max(peak, float((v.detach()-w.detach()).abs().max()))
                torch.testing.assert_close(v, w, rtol=3e-5, atol=2e-6, msg=f"{label}/{key}/{i}")
                va, wb = v.detach().flatten().double(), w.detach().flatten().double()
                dot += float(va.dot(wb))
                squared_a += float(va.dot(va))
                squared_b += float(wb.dot(wb))
            norm_a, norm_b = squared_a**.5, squared_b**.5
            assert bool(norm_a) == bool(norm_b)
            cosine = min(1., dot/(norm_a*norm_b)) if norm_a else 1.
            assert cosine >= 1.-1e-6
            rows.append(dict(experiment=label, metric=key, samples=total, max_abs_difference=peak,
                             gradient_cosine=cosine, gradient_norm_delta=abs(norm_a-norm_b)))
        else:
            measure(key, x, y)
    return rows


def cache(cfg, old, cpu, args, output):
    from copy import copy
    import json

    from supermimic.integration.m4_task import build_reference_tracking
    from supermimic.integration.m51_task import StanceFootMDP, CONFIGS

    from .m311_replay import capture_reference
    from .m312_rollout import _reward_with_hands
    from .m313_reference import HybridReference, LiveCache, REWARD_FIELDS, StaticBank, WIDTH
    from .m313_reward import LayeredKinematics, make_task
    from .m313_training import load_task

    ck, params, motion, original = load_task(cfg, args.device)
    g = _new(cpu, args.envs, args, "R1", "G2")
    _served(g)
    for i in range(44):
        g.advance(g.envs <= i%7)
    offline = StaticBank(g.request.new_zeros((200, WIDTH)).float(), g.envs.new_zeros(1), g.envs.new_full((1,), 199))
    live = LiveCache(g, LayeredKinematics(original.kin), motion, original)
    provider = HybridReference(offline, live, g.batch, args.device)
    provider.reset(g.envs, g.envs*0, g.envs >= 0)
    _, cold, _ = _sample_ms(args.device, lambda: provider.issue(g.ring.head.clone()))
    ticket, hot, _ = _sample_ms(args.device, lambda: provider.issue(g.ring.head.clone()))
    base, f = capture_reference(g), ticket.first
    s = _state(ticket.sample(f[:, None], (*REWARD_FIELDS, "root_v", "root_w", "qd")), noisy=True)
    reference = _reward_with_hands(original, motion)
    optimized = make_task(original)
    rows = _reward_parity(reference, optimized, base, ticket, s, f, f, params, ck, "M5.0 在线")
    exact = ticket.sample((f+2)[:, None], (*REWARD_FIELDS, "root_v", "root_w", "qd"))
    omega = original.kin.forward(*_state(exact))[-1][:, motion.foot_indices]
    omega_difference = float((omega-exact["foot_w"][:, 0]).abs().max())
    torch.testing.assert_close(omega, exact["foot_w"][:, 0], rtol=1e-6, atol=1e-6)
    rows.append(dict(experiment="M5.1 在线参考", metric="foot_w_full_world_fk", samples=omega.numel(),
                     max_abs_difference=omega_difference))
    rows.extend([dict(experiment="M5.0 在线", metric=key, samples=live.requested, ms=value)
                 for key, value in (("首次缓存填充", cold), ("窗口全命中", hot))])
    action, earlier = s[4]*.05, s[4]*.052
    pd = original.executed_target(action, s[4], f+1)
    kw = dict(ep_step=f+1, a_prev2=earlier*.9, pd_target=pd)
    variants = (("原参考和原 FK", reference, base),
                ("缓存参考和原 FK", make_task(original, shared=False, layered=False), ticket),
                ("缓存参考和共享 FK", make_task(original, shared=True, layered=False), ticket),
                ("缓存参考和共享分层 FK", optimized, ticket))
    with torch.no_grad():
        for name, task, anchor in variants:
            fn = lambda: task.reward(s, f+1, action, earlier, command=anchor, **kw)
            fn()
            samples = [_sample_ms(args.device, fn)[1] for _ in range(21)]
            rows.append(dict(experiment="M5.0 在线", metric=name, samples=len(samples), **metrics("ms", samples)))

    _, params, clips, mixed_task = load_task(cfg, args.device, mixed=True)
    ids = g.envs.remainder(len(clips.clip_start))
    bank = StaticBank.from_motion(clips, mixed_task)
    hybrid = HybridReference(bank, None, len(ids), args.device)
    hybrid.reset(g.envs, ids, g.envs < 0)
    local = f+40
    old_f = clips.clip_start[ids]+local
    old_anchor = clips.anchor(clips.clip_start[ids])
    tick = hybrid.issue(local)
    state = _state(tick.sample(local[:, None], (*REWARD_FIELDS, "root_v", "root_w", "qd")), noisy=True)
    rows += _reward_parity(mixed_task, make_task(mixed_task), old_anchor, tick, state, old_f, local, params, ck, "M5.0 离线库")
    _write_table(output/"validation"/"reward_cache.csv", rows)

    # 读取已登记的 M5.1 C 奖励，只做等价性检查，无需挑选或写回策略。
    payload = json.loads(CONFIGS["c"].read_text())
    probe = copy(params)
    probe.m51_group = "c"
    probe.roban_reward_config = dict(params.roban_reward_config)
    probe.roban_reward_config.update({k: v for k, v in payload["roban_reward_config"].items()
                                     if k.startswith(("stance_yaw_", "stance_angular_"))})
    _, _, stance, _ = build_reference_tracking(probe, mixed_task.kin, clips, mixed_task.goals.spec, StanceFootMDP)
    if not stance.cfg.stance_yaw_huber or not stance.cfg.stance_angular_slip:
        raise ValueError("M5.1 两项支撑奖励必须实际启用")
    rows += _reward_parity(stance, make_task(stance), old_anchor, tick, state, old_f, local, probe, ck, "M5.1 C 离线库")
    _write_table(output/"validation"/"reward_cache.csv", rows)
    print(len(rows), "项差分已验证。奖励与梯度数据", output/"validation"/"reward_cache.csv", flush=True)


@torch.no_grad()
def snapshot(cfg, old, cpu, args, output):
    from supermimic.buffer import ReplayBuffer
    from supermimic.mdp import flatten_state
    from supermimic.robot_contract import XI_DIM

    from .m313_learning import Learner
    from .m313_reference import HybridReference, LiveCache, SnapshotPool, StaticBank
    from .m313_reward import LayeredKinematics, make_task
    from .m313_training import _allocation, load_task

    checkpoint, params, motion, original = load_task(cfg, args.device, mixed=True)
    g = _new(cpu, args.envs, args, "R2", "G1")
    rng = torch.Generator(device=args.device).manual_seed(cfg["seed"])
    bank = StaticBank.from_motion(motion, original)
    provider = HybridReference(bank, LiveCache(g, LayeredKinematics(original.kin), motion, original), g.batch, args.device)
    pool = SnapshotPool(provider, args.capacity)
    env = g.envs
    offline_tick = torch.zeros_like(env)
    history = {}
    rows = []
    retained = None
    statistics = ("q", "foot_p", "foot_w", "contact", "hand", "landing_goal")
    n_steps = max(args.steps, 3*args.capacity)
    updates, counts, gradients = 0, env.new_zeros(3), {}
    learner = None
    if args.update_stride:
        params.pi_batch = params.wm_batch = args.learning_batch or 16
        task = make_task(original)
        learner = Learner(task, checkpoint, params, args.device)
        replay = ReplayBuffer(args.capacity, len(env), args.device, action_context=True)
        action = task.default_q.new_zeros((len(env), 21))
        xi = action.new_zeros((len(env), XI_DIM))
        xi[:, 0] = .75
        startup = action.clone()
        torch.manual_seed(cfg["seed"])
    for i in range(n_steps):
        ids = env if i == 0 else env[(env*17+i).remainder(137) == 0]
        if len(ids):
            clips = torch.randint(len(bank.first), (len(ids),), device=env.device, generator=rng)
            online = ((i+ids) % 4) != 0
            provider.reset(ids, clips, online)
            offline_tick[ids] = 0
            g.failure[ids[~online]] = Failure.INACTIVE
            if bool(online.any()):
                g.reset(ids[online], gait_commands=pick_commands(g.fk, ids[online], "G1"))
        if i and i % 101 == 0 and len(provider.online_envs):
            chosen = provider.online_envs[::2]
            g.set_commands(chosen, g.fk.tensor((.19, 1., 0.)).expand(len(chosen), -1))
        served = g.ensure_future()
        torch._assert_async((served | ~provider.online).all(), "回绕压力测试缺失参考")
        f = torch.where(provider.online, g.ring.head, offline_tick)
        ticket = provider.issue(f)
        current_slot = pool.ptr
        pool.add(ticket)
        if learner is not None:
            # 使用生成和离线参考的相邻真实节点驱动独立 Replay 试验。Newton 训练另行实测。
            fields = ("root_p", "root_R", "root_v", "root_w", "q", "qd")
            nodes = ticket.sample(f[:, None]+torch.arange(2, device=env.device), fields)
            before = tuple(nodes[k][:, 0] for k in fields)
            after = tuple(nodes[k][:, 1] for k in fields)
            startup[ids] = before[4][ids]
            pd_target = task.executed_target(action, startup, f)
            reward = task.reward(after, f+1, action, action, command=ticket, ep_step=f+1,
                                 a_prev2=action, pd_target=pd_target)
            due = (env*17+i+1).remainder(137) == 0
            replay.add(dict(s=flatten_state(before), s1=flatten_state(after), f=f, ep_step=f, xi=xi,
                            a=action, a_prev=action, a_prev2=action, pd_target=pd_target, startup_q=startup,
                            a_exec=task.effective_action(pd_target), r=reward, done=due, timeout=due,
                            term=torch.zeros_like(due)))
            if replay.size >= params.wm_window and ((i+1) % args.update_stride == 0 or i+1 == n_steps):
                with torch.enable_grad():
                    losses, sampled = learner.update(replay, pool)
                updates += 1
                counts += sampled
                gradients = {k: float(v) for k, v in losses.items() if k.endswith("gradient")}
        expected = ticket.sample(f[:, None]+pool.offsets, statistics)
        history[current_slot] = (f.clone(), expected, ticket.reference_id.clone(), ticket.versions.clone())
        if i == 0:
            retained = pool.load(torch.full_like(env, current_slot), env)
            retained_expected = expected
        if i % 47 == 0 or (i+1) % args.capacity == 0:
            relearned = int(torch.randint(pool.size, (), device=env.device, generator=rng))
            slot = (pool.ptr-pool.size+relearned) % pool.steps
            old_f, target, ids_at_record, version = history[slot]
            restored = pool.load(torch.full_like(env, slot), env)
            evidence = restored.sample(old_f[:, None]+pool.offsets, statistics)
            assert torch.equal(ids_at_record, restored.reference_id) and torch.equal(version, restored.versions)
            assert all(torch.equal(target[k], evidence[k]) for k in statistics)
            remembered = retained.sample(retained.first[:, None]+pool.offsets, statistics)
            assert all(torch.equal(retained_expected[k], remembered[k]) for k in statistics)
        if (i+1) % args.capacity == 0 or i+1 == n_steps:
            online, offline, mixed = counts.tolist()
            rows.append(dict(step=i+1, wraps=(i+1)//args.capacity-1, device=args.device,
                             envs=len(env), state_source="reference_fk", updates=updates, actor_samples_online=online,
                             actor_samples_offline=offline, actor_batches_mixed=mixed, **gradients,
                             cache_bytes=provider.cache.nbytes, **pool.counts(), **_allocation(args.device)))
            _write_table(output/"validation"/"snapshot_lifetime.csv", rows)
            print("Replay", i+1, rows[-1]["live_nodes"], rows[-1]["reclaimed_nodes"], flush=True)
        g.step_training(provider.online, refill=False)
        offline_tick += ~provider.online
    if learner is not None:
        torch._assert_async((counts[2] > 0) & (counts[:2] > 0).all(), "混合 Replay 批次需要实际采到两种来源")


def pilot(cfg, cpu, args, output):
    """只有真实规模质量、长测和相对吞吐全部达标才运行有限更新。"""
    import csv

    import yaml

    from .m3_11 import PROJECT
    from .m313_training import run

    def table(path):
        if not path.is_file():
            raise RuntimeError(f"Pilot 缺少已验收产物 {path}")
        with path.open() as f:
            return list(csv.DictReader(f))

    if torch.device(args.device).type != "cuda":
        raise RuntimeError("Pilot 需要实际 CUDA Newton 数据")
    measured = table(output/"training"/"rollout_cuda_B256_420_training.csv")
    measured = next(r for r in measured if r["source"] == "R2")
    if min(float(measured[k]) for k in ("collection_efficiency", "training_efficiency")) < .60:
        raise RuntimeError("真实 B256 采集或训练速度低于 Level A 的 60%，暂停 Pilot")
    long = table(output/"training"/"rollout_cuda_B256_10000_training_dynamic.csv")
    online = next(r for r in long if r["source"] == "R2")
    if int(online["invalid"]) or float(online["reward_error"]) > 2e-6:
        raise RuntimeError("长期训练出现无效物理转移或参考一致性异常")
    if len(table(output/"quality"/"reference_cuda.csv")) != 12:
        raise RuntimeError("CUDA O1–O6 回归不完整")
    if any(float(r["max_abs_difference"]) > 2e-5 for r in table(output/"validation"/"reward_cache.csv")
           if r["max_abs_difference"]):
        raise RuntimeError("Reward Cache 差分超出测试范围")
    closed = table(output/"closed"/f"frozen_{cfg['policy']['expect_iteration']}.csv")
    success = lambda group: sum(r["task_success"] == "True" for r in closed if r["source"] == group and r["run"] != "动态连续")
    if not success("R1") or success("R2") < success("R1"):
        raise RuntimeError("冻结策略的完整足步回归未达到放行条件")
    for n in (8, 32, 64, 256):
        status = table(output/"hybrid"/f"B{n}_32_online050.csv")
        if any(float(status[0][k]) <= 0. for k in ("actor_gradient", "critic_gradient", "wm_gradient")):
            raise RuntimeError(f"B{n} 冒烟梯度失败")
    spec = yaml.safe_load((PROJECT/"configs/m6_online_pilot.yaml").read_text())
    pilot = spec["pilot"]
    budget = pilot["adaptation_iterations"]+pilot["joint_iterations_per_stage"]*len(pilot["online_probabilities"])
    if budget > min(200, pilot["iteration_budget"]):
        raise ValueError("Pilot 更新次数超过有限预算")
    args.envs = spec["num_envs"]
    args.groups, args.dynamic = ("R2",), False
    args.checkpoint = PROJECT/spec["checkpoint"]
    args.update_stride = pilot["collection_steps_per_iteration"]
    args.learning_batch = 16
    stages = [(True, pilot["online_probabilities"][0], pilot["adaptation_iterations"])]
    stages += [(False, p, pilot["joint_iterations_per_stage"]) for p in pilot["online_probabilities"]]
    for i, (adapt, ratio, iterations) in enumerate(stages):
        args.steps, args.probability, args.adapt = iterations*args.update_stride, ratio, adapt
        args.save = output/"pilot"/"latest.pt"
        run(cfg, cpu, args, output/"pilot"/f"stage_{i}_online{ratio*100:03.0f}.csv")
        args.warm_learner = args.save


def figures(output):
    """从实际 CSV 绘图；可分别使用 CPU 和 CUDA 的现有结果。"""
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    output.joinpath("figures").mkdir(parents=True, exist_ok=True)
    pipelines = sorted(output.glob("training/rollout_cuda_B*_420_training.csv"))
    speeds = sorted(output.glob("generator/cuda*_benchmark.csv")) or sorted(output.glob("generator/cpu*_benchmark.csv"))
    qualified = sorted(output.glob("quality/reference_*.csv"))
    ref = [r for f in qualified for r in read(f) if r["source"] == "R2"]
    cache = output/"validation"/"reward_cache.csv"
    fixed = output/"validation"/"snapshot_lifetime.csv"
    reset = sorted(output.glob("generator/*_temporal_B*.csv"))
    hybrid = sorted(output.glob("hybrid/B64_420_online*.csv"))
    fig, axes = plt.subplots(3, 3, figsize=(16, 12.4), constrained_layout=True)
    for ax in axes.flat:
        ax.grid(alpha=.21)
    ax = axes[0, 0]
    for case in ("W1", "W2", "W3"):
        for path in speeds:
            table = read(path)
            for name, marker in (("R1", "o"), ("R2", "s")):
                groups = sorted({int(r["batch"]) for r in table if r["source"] == name and r["workload"] == case})
                if groups:
                    medians = [np.median([float(r["useful_fps"]) for r in table if int(r["batch"]) == n
                                          and r["source"] == name and r["workload"] == case]) for n in groups]
                    ax.plot(groups, medians, marker, linestyle="-" if name == "R2" else "--",
                            label=f"{path.name.split('_')[0]} {case} {name}")
    if ax.lines:
        ax.set_xscale("log", base=2)
        ax.legend(fontsize=6, ncols=2)
    else:
        ax.text(.5, .5, "Awaiting generator measurements", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Environments", ylabel="Consumed reference frames/s")
    ax = axes[0, 1]
    for name, c in (("R0", "tab:gray"), ("R1", "tab:blue"), ("R2", "tab:green")):
        group = sorted([r for path in pipelines for r in read(path) if r["source"] == name], key=lambda r: int(r["envs"]))
        if group:
            for key, marker in (("collection_fps", "o"), ("total_fps", "s")):
                ax.plot([int(r["envs"]) for r in group], [float(r[key]) for r in group], marker, linestyle="-",
                        color=c, alpha=1 if key == "collection_fps" else .55, label=f"{name} {key.split('_')[0]}")
    if ax.lines:
        ax.legend(fontsize=7)
    else:
        ax.text(.5, .5, "Awaiting Newton capture", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Environments", ylabel="Valid transitions/s")
    ax = axes[0, 2]
    if reset:
        table = read(reset[-1])
        for name in ("R1", "R2"):
            group = [r for r in table if r["source"] == name and r["event"] == "reset"]
            ax.scatter([100*float(r["ratio"]) for r in group], [float(r["wall_ms"]) for r in group], label=name)
        ax.legend()
    ax.set(xlabel="Reset fraction (%)", ylabel="Reset + refill (ms)")
    ax = axes[1, 0]
    if cache.is_file():
        names = ("Legacy", "Cached", "Shared FK", "Layered FK")
        sample = [r for r in read(cache) if r.get("ms_p50")]
        ax.bar(names[:len(sample)], [float(r["ms_p50"]) for r in sample], color="tab:green")
    ax.set(ylabel="Reward median wall time (ms)")
    ax = axes[1, 1]
    if fixed.is_file():
        table = read(fixed)
        for key in ("live_nodes", "free_nodes", "reclaimed_nodes"):
            ax.plot([int(r["step"]) for r in table], [int(r[key]) for r in table], "o-", label=key.split("_")[0])
        ax.legend()
    ax.set(xlabel="Replay controls", ylabel="Nodes")
    ax = axes[1, 2]
    if hybrid:
        data = [r for p in hybrid for r in read(p)]
        ax.plot([100*float(r["observed_online"]) for r in data], [float(r["total_fps"]) for r in data], "o-")
        ax.set(xlabel="Measured online share (%)", ylabel="Total training transitions/s")
    elif ref:
        rows = ref[-6:]
        ax.plot([r["case"] for r in rows], [1e3*float(r["foot_m_max"]) for r in rows], "o-", label="Foot-position error")
        ax.plot([r["case"] for r in rows], [1e3*float(r["stance_drift_m"]) for r in rows], "s-", label="Stance drift")
        ax.set(xlabel="Continuous case", ylabel="Independent FK maxima (mm)")
        ax.legend()
    ax = axes[2, 0]
    module_file = output/"training"/"rollout_cuda_B256_420_training_modules.csv"
    if module_file.is_file():
        groups = ("R0", "R1", "R2")
        modules = ("physics", "reward", "reference_generation", "reset_refill", "snapshot_gather", "snapshot_copy")
        rows = {(r["source"], r["module"]): float(r["host_s"]) for r in read(module_file)}
        bottom = np.zeros(3)
        for m in modules:
            values = np.array([rows.get((g, m), 0.) for g in groups])
            ax.bar(groups, values, bottom=bottom, label=m.replace("_", " "))
            bottom += values
        ax.legend(fontsize=7)
        ops = output/"training"/"rollout_cuda_B256_30_debug_operators.csv"
        if ops.is_file():
            launches = {r["source"]: int(r["calls"]) for r in read(ops) if r["operation"] == "cudaLaunchKernel"}
            if "R1" in launches and "R2" in launches:
                ax.set_title(f"Direct kernel launches over 3 controls: {launches['R1']:,} → {launches['R2']:,}", fontsize=10)
    ax.set(ylabel="420-control host time (s)")
    ax = axes[2, 1]
    long = output/"training"/"rollout_cuda_B256_10000_training_dynamic_memory.csv"
    if long.is_file():
        rows = read(long)
        for group in ("R0", "R2"):
            data = [r for r in rows if r["source"] == group]
            if data:
                ax.plot([int(r["step"]) for r in data], [float(r["gpu_total_mib"]) for r in data], label=group)
        ax.legend()
    ax.set(xlabel="Real Newton controls", ylabel="Total GPU memory (MiB)")
    ax = axes[2, 2]
    if reset:
        table = [r for r in read(reset[-1]) if r["event"] == "replan"]
        if table:
            x = np.arange(len(table))
            ready = [float(r.get("command_to_plan_ready_stream_ms") or r.get("command_to_plan_submit_ms") or 0.) for r in table]
            published = [float(r.get("command_to_publish_ms") or r["plan_publish_ms"]) for r in table]
            ax.bar(x-.17, ready, width=.34, label="Plan ready")
            ax.bar(x+.17, published, width=.34, color="tab:green", label="Published")
            motion = ax.twinx()
            motion.scatter(x, [int(r["command_effect_max_steps"]) for r in table], color="tab:orange",
                           label="Gait takes effect")
            motion.set(ylabel="Simulation control cycles", ylim=(0., 65.))
            ax.set_xticks(x, [r["source"] for r in table])
            lines, labels = ax.get_legend_handles_labels()
            line, label = motion.get_legend_handles_labels()
            ax.legend(lines+line, labels+label, fontsize=7, loc="upper left")
    ax.set(ylabel="Replan computation (ms)")
    fig.savefig(output/"figures"/"m3.13.png", dpi=145)
    plt.close(fig)
