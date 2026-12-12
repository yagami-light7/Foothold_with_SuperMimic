"""同一 Newton Replay 的配对校验与独立稳态计时，结果只写汇总表。"""

from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch._dynamo import utils

from supermimic.integration.m60_training import reference_end_tick
from supermimic.mdp import unflatten_state

from .m3141_validation import read_csv, write_csv
from .m771_perf import GpuMonitor
from .m832_learner import GROUPS, P0, TgiLearner, perf_flags
from .m832_training import setup
from .m83_env import HOLDOUT_SCENARIOS


def record(args, name, row):
    path = args.output / f"{name}.csv"
    meta = dict(group=args.group, batch=args.batch, seed=args.seed, gpu=torch.cuda.get_device_name(),
                cpus=" ".join(map(str, sorted(os.sched_getaffinity(0)))), flags=args.flags or "baseline")
    entry = meta | row | {"commit": os.getenv("M832_COMMIT", "")}
    write_csv(path, read_csv(path) + [entry])
    print(name, entry, flush=True)


def gradients(loss, model):
    grads = torch.autograd.grad(loss, tuple(model.parameters()))
    return torch.cat([g.flatten() for g in grads])


def snapshot(learner, win, starts):
    env = learner.env
    start, _, ticket = starts
    terrain = env.terrain_snapshots.terrain_at(start["snap_row"], start["env_id"])
    steps = []
    loss, ls, lc = learner.world_loss(win, env.terrain_snapshots, probes=steps)
    # 分开量纲不同的位姿和速度，并对照真正的局部状态增量。
    previous = unflatten_state(win["s"][:, 0])
    deltas = []
    for st, _ in steps:
        deltas.append(learner.wm.targets(previous, st))
        previous = st
    result = dict(wm=torch.stack((loss.detach(), ls, lc)),
                  delta=torch.stack(deltas),
                  pose=torch.cat([st[i].flatten() for st, _ in steps for i in (0, 1, 4)]),
                  speed=torch.cat([st[i].flatten() for st, _ in steps for i in (2, 3, 5)]),
                  logits=torch.stack([c for _, c in steps]), wm_grad=gradients(loss, learner.wm))
    probes = {"states": []}
    end = reference_end_tick(env.provider, ticket.clip)
    learner.wm.requires_grad_(False)
    learner.critic.requires_grad_(False)
    try:
        rng = torch.cuda.get_rng_state()
        loss, feat, rew, terminal, diag = learner.imagined_rollout(*starts, end, probes=probes)
        # s0 是无梯度 Replay 切片。用首次预测的 s1 检查实际启用的可微几何路径。
        state = probes["states"][0][1]
        if "reuse" in learner.perf:
            query = learner.compiled_geometry if learner.wm_type == "sparse" and hasattr(
                learner, "compiled_geometry") else learner.geometry
            fk, sparse, _, _ = query(state, terrain)
        else:
            fp, fr, *_ = env.terrain_reward.foot_state(state)
            sparse = terrain.query_sparse_grid(state[:2], (fp, fr), pose_source="predicted").features
            fk = learner.task.kin.forward(*state)
        result.update(fk=torch.cat([v.detach().flatten() for v in fk]), sparse=sparse.detach())
        result.update(actor=loss.detach(), score=diag["score_loss"].detach(), reward=rew, terminal=terminal,
                      bootstrap=probes["bootstrap"].detach(), features=feat[..., :970], terrain=feat[..., 970:], contact=probes["contacts"],
                      hard=terminal == 1, boundary=diag["event_steps"], actor_grad=gradients(loss, learner.pi))
        torch.cuda.set_rng_state(rng)
        score = learner.imagined_rollout(*starts, end)[-1]["score_loss"]
        result["score_grad"] = gradients(score, learner.pi)
        if probes["cut_events"] is not None:
            result["cut"] = probes["cut_events"]
    finally:
        learner.wm.requires_grad_(True)
        learner.critic.requires_grad_(True)
    # 另算 Critic 自身梯度，保持 Actor 目标中的 Critic 冻结语义。
    targets = learner.critic_targets(feat, rew, terminal)
    v_loss = (learner.critic(feat[:-1]) - targets).square().mean()
    result["critic_grad"] = gradients(v_loss, learner.critic)
    return result


def paired(args, learner):
    # 模型、优化器初态和采样流独立，起点、标签和地形快照逐张量共享。
    env = learner.env
    base = TgiLearner(env, deepcopy(learner.pi), deepcopy(learner.wm), deepcopy(learner.critic),
                      learner.cfg | {"perf": []})
    win = env.replay.sample_windows(learner.tcfg["wm_batch"], learner.wm_window)
    starts = learner.sample_actor_starts(learner.tcfg["pi_batch"])
    with torch.random.fork_rng(devices=[0]):
        ref = snapshot(base, win, starts)
    opt = snapshot(learner, win, starts)
    row, failures = {}, []
    for key, x in ref.items():
        y = opt[key]
        if not x.is_floating_point():
            row[key + "_mismatch"] = int((x != y).sum())
            if row[key + "_mismatch"]:
                failures.append(key)
        elif key.endswith("_grad"):
            cosine = float(torch.nn.functional.cosine_similarity(x, y, dim=0))
            rel = float((x - y).norm() / x.norm().clamp_min(1e-8))
            row[key + "_cos"], row[key + "_rel"] = cosine, rel
            if not (cosine >= .9999 and rel < .01):
                failures.append(key)
        else:
            row[key + "_max"] = float((x - y).abs().amax())
            if key in ("delta", "speed", "logits"):
                row[key + "_rmse"] = float((x - y).square().mean().sqrt())
            if key == "terrain":
                row["terrain_outliers"] = int(((x - y).abs() > 5e-4).sum())
                row["terrain_rmse"] = float((x - y).square().mean().sqrt())
            if not torch.allclose(x, y, atol=5e-4, rtol=5e-4):
                failures.append(key)
    del ref, opt
    with torch.random.fork_rng(devices=[0]):
        baseline = base.update()
    current = learner.update()
    for key in ("wm_loss", "pi_loss", "score_loss", "v_loss"):
        row[key + "_diff"] = abs(current[key] - baseline[key])
        if not np.isclose(current[key], baseline[key], rtol=5e-4, atol=5e-4):
            failures.append(key)
    for name in ("pi", "wm", "critic"):
        pairs = zip(getattr(base, name).parameters(), getattr(learner, name).parameters(), strict=True)
        delta = torch.stack([(p.detach() - q.detach()).abs().max() for p, q in pairs]).max()
        row[name + "_update_max"] = float(delta)
        if not delta < 5e-4:
            failures.append(name)
    record(args, "paired", row | dict(failures=" ".join(failures)))
    if failures:
        raise AssertionError(f"配对差异超出容差 {failures}")


def graph_stats():
    return dict(graphs=utils.counters["stats"]["unique_graphs"],
                breaks=sum(utils.counters["graph_break"].values()),
                recompiles=sum(map(len, utils.guard_failures.values())),
                compile_s=sum(utils.compilation_time_metrics.get("_compile.compile_inner", ())))


def sweep(args, learner):
    """只计更新，复用固定 Replay，逐项从同一份模型和随机流开始。"""
    for flag in ("", *P0, "reuse,fk", "reuse,ticket,async,wm,fk", "p0"):
        args.flags = flag
        candidate = TgiLearner(learner.env, deepcopy(learner.pi), deepcopy(learner.wm), deepcopy(learner.critic),
                               learner.cfg | {"perf": perf_flags(flag)})
        with torch.random.fork_rng(devices=[0]):
            t0 = perf_counter()
            for _ in range(args.warmup):
                candidate.update()
            torch.cuda.synchronize()
            warm = perf_counter() - t0
            rows = []
            before = graph_stats()
            for _ in range(args.iters):
                t0 = perf_counter()
                candidate.update()
                torch.cuda.synchronize()
                rows.append(1000 * (perf_counter() - t0))
            split = candidate.update(measure_split=True)
            record(args, "updates", dict(warmup=args.warmup, iters=args.iters, warm_s=warm,
                   mean_ms=np.mean(rows), p50_ms=np.median(rows),
                   wm_ms=split["wm_fwd_ms"] + split["wm_bwd_ms"],
                   actor_ms=split["actor_fwd_ms"] + split["actor_bwd_ms"], critic_ms=split["critic_ms"],
                   new_graphs=graph_stats()["graphs"] - before["graphs"]))
        del candidate


def benchmark(args, learner):
    env = learner.env
    idx = 0

    def iteration(parts=None):
        nonlocal idx
        ratio = 640 / args.batch
        steps = max(1, round((idx + 1) * ratio) - round(idx * ratio))
        idx += 1
        for _ in range(steps):
            info = env.step(learner.pi, action_noise=learner.tcfg["action_noise_explore"], timing=parts)
            if info["n_ref_fault"] + info["n_terrain_fault"] > max(8, args.batch // 10):
                raise RuntimeError("真实采集故障过多")
        learner.set_lr(idx - 1)
        return learner.update(measure_split=parts is not None)

    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(args.warmup):
        iteration()
    torch.cuda.synchronize()
    warm_s = perf_counter() - start
    stats = graph_stats()
    print("预热完成", warm_s, stats, flush=True)
    for rep in range(args.repeats):
        monitor = GpuMonitor(interval_s=.25, device_index=os.getenv("CUDA_VISIBLE_DEVICES"))
        monitor.start()
        valid = env.valid_transitions
        begin = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        try:
            for _ in range(args.iters):
                start = perf_counter()
                metrics = iteration()
                torch.cuda.synchronize()
                samples.append((perf_counter() - start) * 1000)
                if not all(np.isfinite(metrics[key]) for key in ("wm_loss", "pi_loss", "v_loss", "pi_gradnorm")):
                    raise RuntimeError("检测到非有限训练指标")
        finally:
            monitor.stop()
        tx = env.valid_transitions - valid
        p50, p95, p99 = np.percentile(samples, (50, 95, 99))
        record(args, "benchmark", dict(rep=rep + 1, iters=args.iters, warmup=args.warmup, warm_s=warm_s,
               valid=tx, tps=1000 * tx / sum(samples), mean_ms=np.mean(samples), p50_ms=p50, p95_ms=p95,
               p99_ms=p99, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
               gpu_peak_mib=max(monitor.mems, default=""), util_pct=np.mean(monitor.utils) if monitor.utils else "",
               reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
               drift_mib=(torch.cuda.memory_allocated() - begin) / 2**20,
               new_graphs=graph_stats()["graphs"] - stats["graphs"], **graph_stats()))
    # 分项同步、Profiler 与稳态墙钟隔离，避免诊断开销进入吞吐。
    parts = {}
    rows = [iteration(parts) for _ in range(4)]
    times = {k: 1000 * v / 4 for k, v in parts.items()}
    times.update({k: np.mean([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms")})
    if env.substep_graph is None:
        times["physics_ms"] = times["physics_including_contact"] - times["contact"]
    else:
        times["graph_launches"] = env.substep_graph.launches
        if not env.substep_graph.launches:
            raise RuntimeError("未进入 Newton 图重放")
    times["geometry_updates"] = env.bridge.geometry_updates
    if args.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
            iteration()
            torch.cuda.synchronize()
        events = trace.key_averages()
        for key, prefix in (("launch", ("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch", "cuGraphLaunch")),
                            ("sync", ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"))):
            selected = [e for e in events if e.key.startswith(prefix)]
            times[key + "_calls"] = sum(e.count for e in selected)
            times[key + "_ms"] = sum(e.self_cpu_time_total for e in selected) / 1000
    record(args, "phases", dict(warmup=args.warmup, iters=args.iters, repeats=args.repeats, **times))


@torch.no_grad()
def physics(args, factory=setup):
    """在真实子步复制接触数据，图重放结束后用原版分类器逐行对照，避免两条物理轨迹自由漂移。"""
    from types import SimpleNamespace

    learner = factory(args, args.group)
    env = learner.env
    manager, acc, bridge = env.sim.physics, env.accumulator, env.bridge
    try:
        if acc is None or args.iters < 12:
            raise ValueError("物理配对验证需要 contacts 和至少 12 步")
        wp = bridge.wp
        names = ("rigid_contact_count", "rigid_contact_shape0", "rigid_contact_shape1",
                 "rigid_contact_normal", "force")
        buffers = [SimpleNamespace(**{k: wp.empty_like(getattr(acc.contacts, k)) for k in names}) for _ in range(8)]
        observe = acc.observe

        def audit(state, step):
            observe(state, step)
            for k in names:
                wp.copy(getattr(buffers[step], k), getattr(acc.contacts, k))

        acc.observe = audit
        error = 0.
        count = 0
        graph = env.substep_graph
        clock = wp.to_torch(bridge.solver.mjw_data.time)
        clock_error = 0.
        for i in range(args.iters):
            if i == 3:
                env.reset_envs(env.pmg.generator.envs[:2], specs=[HOLDOUT_SCENARIOS[0][1], None])
            if i == 6:
                env.pmg.replan_envs(env.pmg.generator.envs[:1], [HOLDOUT_SCENARIOS[1][1]], env.rng)
            if i == 8:
                # 只在独立物理测试内注入一次参考失败，检查无效行和异步复位。
                pmg_step = env.pmg.step

                def fault(*a, **kw):
                    ready = pmg_step(*a, **kw).clone()
                    ready[1] = False
                    return ready

                env.pmg.step = fault
            if i == 9:
                # 在真实求解前置位，检查图外的原物理守卫是否隔离并清理故障环境。
                epa_before = env.sim.epa_resets
                env.sim._solver_overflow[2] |= env.sim._epa_overflow
            if i == 10 and graph is not None:
                # 更换一个由图写入的地址，要求先逐步执行，再重新捕获。
                previous_launches = graph.launches
                acc.status = wp.zeros_like(acc.status)
                acc.checks = wp.to_torch(acc.status)
            t0 = manager._sim_time
            solver_step = bridge.solver._step
            t_device, episodes = clock.clone(), env.episodes.clone()
            info = env.step(learner.pi, action_noise=learner.tcfg["action_noise_explore"])
            if abs(manager._sim_time - t0 - .02) > 1e-8 or bridge.solver._step - solver_step != 8:
                raise AssertionError("控制步物理时间偏移")
            # 异步复位可能重置单个世界的设备时钟，核对本步未复位的世界。
            elapsed = (clock - t_device)[env.episodes == episodes]
            torch.testing.assert_close(elapsed, torch.full_like(elapsed, .02), atol=2e-6, rtol=0.)
            clock_error = max(clock_error, float((elapsed - .02).abs().max()))
            if i == 8:
                env.pmg.step = pmg_step
                assert info["n_ref_fault"] and env.ep_step[1] == 0 and env.replay.data["ep_step"][env.replay.ptr-1, 1] == -1
            if i == 9:
                assert env.sim.epa_resets > epa_before and info["n_terrain_fault"]
                assert env.ep_step[2] == 0 and env.replay.data["ep_step"][env.replay.ptr-1, 2] == -1
                assert not (env.sim._solver_overflow[2] & env.sim._epa_overflow)
            if i == 10 and graph is not None:
                assert graph.graph is None and graph.launches == previous_launches
            if i == 11 and graph is not None:
                assert graph.launches == previous_launches + 1
            readings = [bridge.reduce_contacts(c) for c in buffers]
            forces = torch.stack([torch.stack([r[k] for k in ("top_force", "side_force", "floor_force")])
                                  for r in readings])
            slots = torch.stack([r["slot_contact"] for r in readings])
            torch.testing.assert_close(acc.sub_forces, forces, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(acc.sub_slots.bool(), slots)
            label = torch.stack([r["real_contact"] for r in readings]).any(0)
            torch.testing.assert_close(info["real_contact"], label)
            torch.testing.assert_close(env.replay.data["contact_t1"][env.replay.ptr - 1], label.float())
            for actual, key in zip(forces.amax(0), ("top_force", "side_force", "floor_force"), strict=True):
                torch.testing.assert_close(info[key], actual, rtol=2e-5, atol=2e-5)
            error = max(error, float((acc.sub_forces - forces).abs().max()))
            count += int(label.sum())
            # 参考环可能已经补柱。先同步下一步几何，再检查真实形状与宽相半径。
            bridge.sync_from_pool(env.pmg.pool, env.sim.scene.env_origins)
            xf = wp.to_torch(bridge.model.shape_transform)[bridge.cyl_shape_idx]
            scale = wp.to_torch(bridge.model.shape_scale)[bridge.cyl_shape_idx]
            torch.testing.assert_close(xf[..., :3], bridge.prev_pos)
            pool = env.pmg.pool
            torch.testing.assert_close(scale[..., 0], pool.radius.float())
            torch.testing.assert_close(scale[..., 1], ((pool.top_z - pool.bottom_z) * .5).float())
            radii = wp.to_torch(bridge.solver.mjw_model.geom_rbound).gather(1, bridge.cyl_mjw_geom)
            torch.testing.assert_close(radii, torch.hypot(scale[..., 0], scale[..., 1]))
        launches = graph.launches if graph else 0
        if "graph" in learner.perf and not launches:
            raise RuntimeError("未实际重放 Newton 图")
        record(args, "physics", dict(steps=args.iters, graph_launches=launches, positive_labels=count,
               geometry_updates=bridge.geometry_updates, force_max=error, label_mismatch=0, slot_mismatch=0,
               epa_resets=env.sim.epa_resets, recapture_checked=graph is not None,
               device_clock_error_s=clock_error))
    finally:
        env.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paired", "bench", "sweep", "physics"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flags", default="")
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--batch", type=int, choices=(128, 256, 512), default=128)
    parser.add_argument("--seed", type=int, default=183)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.set_defaults(device="cuda:0", smoke=False)
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1 or torch.cuda.device_count() != 1:
        parser.error("请只暴露一张空闲的授权卡，预热和重复次数需为正")
    os.environ["M832_PERF"] = ",".join(perf_flags(args.flags))
    torch.set_num_threads(1)
    if args.mode == "physics":
        return physics(args)
    learner = setup(args, args.group)
    try:
        for _ in range(learner.tcfg["warmup_steps"]):
            learner.env.step(learner.pi, action_noise=learner.tcfg["action_noise_explore"])
        {"paired": paired, "bench": benchmark, "sweep": sweep}[args.mode](args, learner)
    finally:
        learner.env.close()


if __name__ == "__main__":
    main()
