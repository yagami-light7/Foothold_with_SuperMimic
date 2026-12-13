"""单机同步训练。Torchrun 在两张授权卡上启动同一个逻辑策略。"""

import argparse
from collections import deque
import csv
import os
from pathlib import Path
import tempfile
from time import perf_counter, process_time

# 必须先限制设备可见性，再让 Torch、Warp 及物理插件初始化。
if __name__ == "__main__":
    rank = int(os.getenv("LOCAL_RANK", "0"))
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
    start_cpu = int(os.environ.get("M833_RANK1_CPU", "8")) if rank else 0
    os.sched_setaffinity(0, range(start_cpu, start_cpu+8))

import numpy as np
import torch
import torch.distributed as dist

from supermimic.integration.m60_training import save_checkpoint
from .m771_perf import GpuMonitor
from .m82_validation import write_csv
from .m831_training import capture, restore
from .m832_perf import graph_stats, physics
from .m833_learner import FLAGS, PHASES, SPEC, setup
from .m833_sync import rollout_steps, shrink_replay, validate_j12791


COMMIT = os.environ["M832_COMMIT"]
ORIGINAL = "fb036534e0dcf378b1113968650cb5390234239a"
RANK = int(os.getenv("RANK", "0"))
WORLD = int(os.getenv("WORLD_SIZE", "1"))
BUDGET = SPEC["hours"] * 3600 - SPEC["reserve_seconds"]
ENDS = np.cumsum(SPEC["stage_fractions"]) * BUDGET
TIMERS = ("actor_inference", "terrain_update", "physics_including_contact", "reward", "snapshot",
          "online_generator", "goal_first_sampling", "submission", "ensure", "refill", "replay", "reset")


def barrier():
    if WORLD > 1:
        dist.barrier(device_ids=[0])


def gather(row):
    if WORLD == 1:
        return [row]
    local = torch.tensor(list(row.values()), dtype=torch.float64, device="cuda")
    both = torch.empty(WORLD * len(row), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(both, local)
    return [dict(zip(row, vals, strict=True)) for vals in both.view(WORLD, -1).tolist()]


@torch.no_grad()
def verify(learner):
    # 对三网及归一化缓冲逐值对照，独立随机流只影响本地采样。
    for net in (learner.pi, learner.wm, learner.critic):
        local = torch.cat([x.flatten().float() for x in net.state_dict().values()])
        assert torch.isfinite(local).all()
        if WORLD > 1:
            other = local.clone()
            dist.broadcast(other, 0)
            torch.testing.assert_close(local, other, atol=0, rtol=0)


def snapshot(learner, folder, iteration, wall, phase, slot):
    env = learner.env
    tag = dict(commit=COMMIT, world=WORLD, phase=phase, slot=slot, iteration=iteration)
    payload = capture(learner, iteration, env.rng.bit_generator.state, wall)
    save_checkpoint(folder/f"rank{RANK}_{slot}.pt", payload | tag | dict(rank=RANK))
    barrier()
    # 两个分片都原子落盘后才切换索引，任一进程被打断时上一对仍可用。
    if RANK == 0:
        save_checkpoint(folder/"last.pt", tag)
    barrier()


def resume(learner, folder, *, migrate=False, recover=False):
    if recover:
        saved = torch.load(folder/f"rank{RANK}_0.pt", mmap=True, map_location="cpu", weights_only=False)
        validate_j12791(saved, learner.cfg, RANK)
        tag = saved
        print(f"rank {RANK} 导入 {saved['commit']} J12791 槽 0，关闭 Dense 边缘代理梯度", flush=True)
    else:
        tag = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
        expected = ORIGINAL if migrate else COMMIT
        if tag["commit"] != expected or tag["world"] != WORLD:
            raise RuntimeError("恢复要求相同训练版本及卡数")
        path = folder/f"rank{RANK}_{tag['slot']}.pt"
        saved = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        if (any(saved[k] != v for k, v in tag.items()) or saved["rank"] != RANK
                or saved["cfg"]["prior"] != SPEC["prior"] or saved["cfg"]["seed"] != SPEC["seed"]+RANK
                or (not migrate and saved["cfg"] != learner.cfg)):
            raise RuntimeError("训练分片与恢复索引或配置不一致")
    env = learner.env
    if migrate:
        # 仅允许从本次已核验的中断点导入，后续恢复仍要求本轮提交完全匹配。
        if (WORLD, env.num_envs, tag["iteration"], tag["phase"], saved["iter"]) != (2, 512, 8153, 1, 8153):
            raise RuntimeError("迁移仅限 M8.3.3 双卡 J8153 到每卡 512 环境")
        saved = shrink_replay(saved, env.num_envs)
        if saved["cfg"] | {"dense_edge_surrogate": False} != learner.cfg or saved["valid_transitions"] != 5267446:
            raise RuntimeError("除并行环境数外，配置和原始累计计数必须保持一致")
    env.curriculum.stage = min(4, tag["phase"] + 1)
    env.curriculum.actual_counts.clear()
    restore(learner, saved, 4)
    env.pmg._step_counter = env.total_steps
    verify(learner)
    if migrate:
        for opt, n in ((learner.opt_pi, 2059), (learner.opt_wm, 32612), (learner.opt_critic, 130448)):
            if not opt.state or any(int(state["step"]) != n for state in opt.state.values()):
                raise RuntimeError("迁移后 Adam 步数不匹配")
        print(f"rank {RANK} 迁移自 {expected} J8153，B512 回放 {env.replay.size} 行，"
              f"有效 {env.valid_transitions}，已用 {saved['wall_s']:.3f}s，优化器步数通过", flush=True)
    return saved["iter"], saved["wall_s"], tag["phase"], tag["slot"]


def collect(learner, n, timing=None):
    env = learner.env
    return [env.step(learner.pi, action_noise=learner.tcfg["action_noise_explore"], timing=timing) for _ in range(n)]


def update(learner, train_actor, profile):
    learner.reduce.profile = profile
    learner.reduce.events.clear()
    learner.gradients.clear()
    learner.sources.zero_()
    result = learner.update(actor=train_actor, measure_split=profile)
    comm = sum(a.elapsed_time(b) for a, b in learner.reduce.events)
    assert len(learner.gradients[learner.wm]) == 4 and len(learner.gradients[learner.critic]) == 16
    assert len(learner.gradients.get(learner.pi, [])) == int(train_actor)
    return dict(wm_loss=result["wm_loss"], contact_bce=result["wm_contact_loss"],
                pi_loss=result["pi_loss"], critic_loss=result["v_loss"], imagined_reward=result["imagined_reward"],
                pi_gradnorm=result["pi_gradnorm"], wm_gradnorm=float(torch.stack(learner.gradients[learner.wm]).mean()),
                critic_gradnorm=float(torch.stack(learner.gradients[learner.critic]).mean()),
                wm_ms=result["wm_fwd_ms"] + result["wm_bwd_ms"],
                actor_ms=result["actor_fwd_ms"] + result["actor_bwd_ms"], critic_ms=result["critic_ms"],
                comm_ms=comm, **{f"wm_geo{k}": result[f"wm_task_{k}"] for k in range(4)},
                **{f"wm_src{k}": v for k, v in enumerate(learner.sources.tolist())})


def step(learner, i, phase, elapsed, profile, bench):
    learner.iteration = i
    env = learner.env
    started = perf_counter()
    timers = {} if profile else None
    steps = rollout_steps(i, env.num_envs)
    # 短测在采集时强制小批异步复位，另有独立故障注入检查。
    if bench and i == 12:
        env.reset_envs(env.pmg.generator.envs[:4])
    data = collect(learner, steps, timers)
    rollout = 1000 * (perf_counter()-started)
    learner.set_lr(int(elapsed))
    metrics = update(learner, phase > 0, profile)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("训练指标非有限")
    raw = sum((d["source_valid"] for d in data), torch.zeros(5, dtype=torch.long, device=env.device))
    counts = {k: sum(d[k] for d in data) for k in
              ("n_valid", "n_fall", "n_ref_fault", "n_terrain_fault", "episodes", "episode_steps")}
    if counts["n_ref_fault"] + counts["n_terrain_fault"] > max(8, steps*env.num_envs//10):
        raise RuntimeError("真实采集出现大量参考或物理故障")
    row = dict(valid=env.valid_transitions, rollout_ms=rollout,
               reward_sum=sum(d["mean_reward"]*d["n_valid"] for d in data), **counts, **metrics,
               **{f"real_geo{k}": sum(d[f"task_valid_{k}"] for d in data) for k in range(4)},
               **{f"real_src{k}": v for k, v in enumerate(raw.tolist())},
               **{f"cmd{k}": env.curriculum.actual_counts[k] for k in range(5)},
               **{k+"_ms": (timers or {}).get(k, 0.)*1000 for k in TIMERS})
    assert sum(row[f"real_src{k}"] for k in range(5)) == row["n_valid"]
    assert sum(row[f"wm_src{k}"] for k in range(5)) == sum(row[f"wm_geo{k}"] for k in range(4))
    return row


def check_stability(history, row):
    # 两卡只依据已同步的数据停机。连续失稳时保护上一对断点，允许单批尖峰。
    history.append(row["wm_loss"] >= 1.0 or row["pi_gradnorm"] >= 1e5 or row["critic_loss"] >= 10.)
    if len(history) == history.maxlen and all(history):
        raise FloatingPointError(f"连续 {len(history)} 轮异常，停止更新并保留上次断点")


def trial(learner, args, monitor):
    env = learner.env
    folder = args.output/"dual_gpu_preflight"
    learner.audit = True
    extra = {}
    if args.recover:
        from .m833_reset_bench import paired
        # 两卡分别完成相同输入下的复位对照，随后导入真实断点，不将试验写入正式回放。
        results = paired(env, 10, rank=RANK)
        for key, name in (("课程", "course"), ("即时提交", "immediate"), ("双行", "two")):
            times, _ = results[key]
            for label, values in zip(("old", "new"), times, strict=True):
                extra[f"{name}_{label}_ms"] = np.mean(values)
                extra[f"{name}_{label}_p95_ms"] = np.percentile(values, 95)
        extra["reset_max_error"] = max(error for _, error in results.values())
        if extra["course_new_ms"] >= extra["course_old_ms"]:
            raise RuntimeError("单环境复位未提速")
        index, wall, phase, _ = resume(learner, args.output.parent/"m8_3_3_b512/training", recover=True)
    elif args.migrate:
        index, wall, phase, _ = resume(learner, args.output.parent/"m8_3_3/training", migrate=True)
    else:
        index, wall, phase = 2, 0., 1
        initial = [p.detach().clone() for p in learner.pi.parameters()]
        update(learner, False, False)
        for p, before in zip(learner.pi.parameters(), initial, strict=True):
            torch.testing.assert_close(p, before, rtol=0, atol=0)
        del initial
        update(learner, True, False)
        verify(learner)
    # 每卡一次真实文件往返，恢复后继续采样和训练，临时分片自动释放。
    if WORLD == 2:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            paths = [tmp, None]
            dist.broadcast_object_list(paths, src=0)
            snapshot(learner, Path(paths[0]), index, wall, phase, 0)
            resume(learner, Path(paths[0]))
            barrier()
    env.curriculum.stage = 2 if args.migrate or args.recover else 4
    learner.set_lr(int(wall))
    update(learner, True, False)
    learner.audit = False
    verify(learner)
    if args.recover:
        # 丢弃图编译与规约审计所用的更新，计时区从真实 J12791 开始。
        resume(learner, args.output.parent/"m8_3_3_b512/training", recover=True)
    start_graphs = graph_stats()
    initial_memory = torch.cuda.memory_allocated()
    before = env.valid_transitions
    first_step = env.total_steps
    first_reset = env.episodes.clone()
    rows = []
    monitor.start()
    barrier()
    start = perf_counter()
    rounds = 640 if args.recover else 80
    history = deque(maxlen=20)
    for i in range(1, rounds+1):
        j = index+i if args.recover else i
        scheduled = wall + (perf_counter()-start if args.recover else i)
        if args.recover:
            # 预检两卡必须按同一个时钟调学习率。
            scheduled = max(r["elapsed"] for r in gather(dict(elapsed=scheduled)))
        row = step(learner, j, env.curriculum.stage-1, scheduled, True, True)
        rows.append(row)
        if args.recover:
            both = gather({k: row[k] for k in ("wm_loss", "critic_loss", "pi_gradnorm")})
            check_stability(history, {k: np.mean([r[k] for r in both]) for k in both[0]})
            if RANK == 0 and i % 40 == 0:
                print(f"预检 J{j} WM {row['wm_loss']:.5g} Actor 梯度 {row['pi_gradnorm']:.5g} "
                      f"Critic {row['critic_loss']:.5g}", flush=True)
    barrier()
    wall = perf_counter()-start
    monitor.stop()
    verify(learner)
    stats = graph_stats()
    delta = env.valid_transitions-before
    cycles = env.total_steps//20 - first_step//20
    resets = int((env.episodes-first_reset).sum())
    assert cycles >= 2 and resets > 0 and env.substep_graph.launches > 0
    if args.recover:
        for key in ("wm_loss", "pi_gradnorm", "critic_loss", "wm_gradnorm", "critic_gradnorm"):
            values = np.array([r[key] for r in rows])
            extra.update({key+"_max": values.max(), key+"_median": np.median(values),
                          key+"_tail": np.median(values[-80:])})
        if (extra["wm_loss_tail"] >= 1 or extra["pi_gradnorm_tail"] >= 1e5
                or extra["critic_loss_tail"] >= 10 or not torch.equal(env.pmg.generator.ring.head, env.ep_step)
                or sum(r["n_ref_fault"]+r["n_terrain_fault"] for r in rows) > .001*delta):
            raise RuntimeError(f"J12791 稳定性预检未通过 {extra}")
    gpu = monitor.summary()
    sample = dict(seconds=wall, valid=delta, cycles=cycles, resets=resets, **extra,
                  peak_mib=max(gpu["gpu_vram_peak_mib"], torch.cuda.max_memory_allocated()/2**20),
                  gpu_pct=gpu["gpu_util_avg_pct"], growth_mib=(torch.cuda.memory_allocated()-initial_memory)/2**20,
                  recompiles=stats["recompiles"]-start_graphs["recompiles"], graphs=stats["graphs"]-start_graphs["graphs"],
                  **{k: np.mean([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms")},
                  **{k: sum(r[k] for r in rows) for k in ("n_ref_fault", "n_terrain_fault", "n_fall")})
    samples = gather(sample)
    if RANK == 0:
        tps = sum(r["valid"] for r in samples)/max(r["seconds"] for r in samples)
        meta = dict(commit=COMMIT, batch=args.batch, cards=WORLD, iterations=rounds, global_tps=tps,
                    devices=os.environ.get("M833_CARDS"), source_iter=index if args.migrate or args.recover else 0)
        write_csv(folder/f"{WORLD}x{args.batch}.csv", [dict(rank=k, **meta, **r) for k, r in enumerate(samples)])
        print("预检完成", meta, "峰值 MiB", max(r["peak_mib"] for r in samples), flush=True)


def train(learner, args, monitor):
    out = args.output/"training"
    pre = args.output/"dual_gpu_preflight"
    with (pre/f"2x{args.batch}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2 or any(r["commit"] != COMMIT or float(r["peak_mib"]) >= 22500 for r in rows):
        raise ValueError("需要当前版本的双卡预检及足够显存余量")
    if any(r["devices"] != os.environ["M833_CARDS"] or
           (args.migrate and (r["source_iter"] != "8153" or float(r["peak_mib"]) >= 20000)) for r in rows):
        raise ValueError("请核对预检物理卡、迁移起点及显存余量")
    estimate = float(rows[0]["global_tps"])
    env = learner.env
    iteration = phase = slot = 0
    elapsed = 0.
    if args.recover:
        if any(r["source_iter"] != "12791" or int(r["iterations"]) < 640 for r in rows):
            raise ValueError("需要从 J12791 完成稳定性和复位预检")
        iteration, elapsed, phase, slot = resume(learner, args.output.parent/"m8_3_3_b512/training", recover=True)
    elif args.migrate:
        iteration, elapsed, phase, slot = resume(learner, args.output.parent/"m8_3_3/training", migrate=True)
    elif args.resume:
        iteration, elapsed, phase, slot = resume(learner, out)
        if RANK == 0:
            # 上次中断时 CSV 可能领先于已提交的双卡断点。仅回滚本次实验未提交的尾部。
            path = out/"metrics.csv"
            with path.open() as f:
                valid_rows = [r for r in csv.DictReader(f) if int(r["iteration"]) <= iteration]
            write_csv(path, valid_rows)
            (out/"pause").unlink(missing_ok=True)
    initial_iter, initial_wall = iteration, elapsed
    initial_valid = int(sum(x["valid"] for x in gather(dict(valid=env.valid_transitions))))
    if RANK == 0:
        print("训练版本", COMMIT, "起始有效转移", initial_valid, "预计新增有效转移", round(estimate*(BUDGET-elapsed)),
              "剩余各阶段", np.rint(estimate*np.diff(np.maximum(np.r_[0, ENDS], elapsed))).astype(int), flush=True)
    monitor.start()
    barrier()
    origin = perf_counter()-elapsed
    last_save = elapsed
    last_wall = elapsed
    last_cpu = process_time()
    writer = None
    history = deque(maxlen=20)
    while phase < len(PHASES):
        iteration += 1
        env.curriculum.stage = phase+1
        profile = (iteration % 17 == 0 or iteration <= 3)
        row = step(learner, iteration, phase, elapsed, profile, False)
        row.update(gpu=monitor.utils[-1] if monitor.utils else -1,
                   vram=monitor.mems[-1] if monitor.mems else torch.cuda.memory_reserved()/2**20,
                   cpu_s=process_time()-last_cpu, wall=perf_counter()-origin,
                   pause=int(RANK == 0 and (out/"pause").exists()))
        both = gather(row)
        # 所有进程读取相同的墙钟，避免分支或学习率不同步。
        elapsed = max(r["wall"] for r in both)
        total = int(sum(r["valid"] for r in both))
        paused = bool(both[0]["pause"])
        boundary = elapsed >= ENDS[phase]
        save = boundary or paused or elapsed-last_save >= 600 or iteration == initial_iter+20
        metrics = {k: sum(r[k] for r in both)/WORLD for k in ("wm_loss", "critic_loss", "pi_gradnorm")}
        if args.output.name == "m8_3_3_stable":
            try:
                check_stability(history, metrics)
            except FloatingPointError:
                if writer is not None:
                    stream.flush()
                print(f"J{iteration} {metrics}", flush=True)
                raise
        if RANK == 0:
            count_keys = ("n_", "episodes", "episode_steps", "cmd", "wm_src", "wm_geo", "real_src", "real_geo")
            merged = {k: int(sum(r[k] for r in both)) for k in row if k.startswith(count_keys)}
            n = merged["n_valid"]
            record = dict(iteration=iteration, phase=PHASES[phase], wall_s=round(elapsed, 4), valid=total,
                          iter_ms=round((elapsed-last_wall)*1000, 3), control_steps=env.total_steps,
                          tps=round(n/(elapsed-last_wall), 2), profile=int(profile),
                          reward=sum(r["reward_sum"] for r in both)/n if n else "",
                          lr=learner.opt_wm.param_groups[0]["lr"], **merged)
            for k in ("wm_loss", "contact_bce", "pi_loss", "critic_loss", "imagined_reward",
                      "wm_gradnorm", "critic_gradnorm", "pi_gradnorm"):
                record[k] = round(sum(r[k] for r in both)/WORLD, 7)
            for rank, values in enumerate(both):
                for k, v in values.items():
                    if k in ("valid", "gpu", "vram", "rollout_ms", "cpu_s") or profile and k.endswith("_ms"):
                        record[f"{k}_{rank}"] = round(v, 5)
                    elif k.endswith("_ms"):
                        record[f"{k}_{rank}"] = ""
            if writer is None:
                stream = (out/"metrics.csv").open("a" if args.resume else "x", newline="")
                writer = csv.DictWriter(stream, fieldnames=record)
                if not args.resume:
                    writer.writeheader()
            writer.writerow(record)
            if iteration % 20 == 0 or save:
                stream.flush()
                print(f"{PHASES[phase]} J{iteration} 有效 {total} 用时 {elapsed:.1f}s "
                      f"本段 {(total-initial_valid)/(elapsed-initial_wall):.1f} TPS，"
                      f"WM {record['wm_loss']}，Actor {record['pi_loss']}", flush=True)
        last_wall, last_cpu = elapsed, process_time()
        if boundary:
            verify(learner)
            if RANK == 0:
                weights = {k: getattr(learner, k).state_dict() for k in ("pi", "wm", "critic")}
                save_checkpoint(out/f"{PHASES[phase]}.pt", weights | dict(cfg=learner.cfg, iter=iteration,
                                commit=COMMIT, world=WORLD, valid_transitions=total, wall_s=elapsed))
            phase += 1
        if save:
            slot = 1-slot
            started = perf_counter()
            snapshot(learner, out, iteration, elapsed, phase, slot)
            if RANK == 0:
                print(f"恢复点 J{iteration} 落盘 {perf_counter()-started:.2f}s", flush=True)
            last_save = elapsed
        if paused:
            break
    if RANK == 0 and writer is not None:
        stream.close()
        print("已暂停" if paused else "正式训练结束", iteration, total, elapsed, flush=True)


def run(args):
    if args.recover and (args.batch != 512 or WORLD != 2 or args.output.name != "m8_3_3_stable"
                         or args.physics or args.resume or args.migrate or os.environ.get("M833_CARDS") != "0,7"):
        raise ValueError("J12791 仅允许在独立目录使用 GPU 0、7 双卡 B512")
    if args.migrate and (args.batch != 512 or WORLD != 2 or args.output.name != "m8_3_3_b512"
                         or args.physics or args.resume or os.environ.get("M833_CARDS") != "0,7"):
        raise ValueError("B512 迁移仅限 GPU 0、7 及独立输出目录")
    if args.physics:
        args.group, args.seed, args.flags, args.iters, args.batch = "A_dense", SPEC["seed"], FLAGS, 16, 32
        root = args.output
        args.output = root/"dual_gpu_preflight"
        physics(args, lambda a, _: setup(root, a.batch, physics=True))
        return
    if WORLD != 2 and not args.bench:
        raise ValueError("正式任务要求两卡")
    if WORLD > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
    monitor = GpuMonitor(interval_s=1., device_index=os.environ["CUDA_VISIBLE_DEVICES"])
    learner = setup(args.output, args.batch, RANK)
    try:
        learner.tcfg["lr_decay_iters"] = BUDGET
        verify(learner)
        if not (args.resume or args.migrate or args.recover):
            collect(learner, learner.tcfg["warmup_steps"])
        print(f"rank {RANK} B{args.batch} 已完成初始加载，准备更新", flush=True)
        if args.bench:
            trial(learner, args, monitor)
        else:
            train(learner, args, monitor)
    finally:
        monitor.stop()
        learner.env.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--migrate", action="store_true")
    parser.add_argument("--recover", action="store_true")
    run(parser.parse_args())
