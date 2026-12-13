"""独立测量 M8.3.3 并行环境数，只读 J12791，不写训练目录或保存更新。"""

import argparse
from collections import deque
import csv
import fcntl
import os
from pathlib import Path
import subprocess
from threading import Thread
from time import perf_counter


def snapshot_rollout(learner):
    """只在基准进程内让软终止也读取起点柱池。原版的内层绑定只覆盖奖励。"""
    original = learner.imagined_rollout

    def rollout(start, *args, **kwargs):
        terrain = learner.env.terrain_snapshots.terrain_at(start["snap_row"], start["env_id"])
        with learner.env.terrain_reward.bind_terrain(terrain):
            return original(start, *args, **kwargs)

    return rollout


def compare_terminal(learner):
    """在原版可运行的批量上，计时后用同一历史窗、网络及动作噪声核对终止概率。"""
    import torch
    from supermimic.integration.m60_training import reference_end_tick

    learner.wm.requires_grad_(False)
    learner.critic.requires_grad_(False)
    diffs, gradients = [], []
    for _ in range(4):
        start, history, ticket = learner.sample_actor_starts(learner.tcfg["pi_batch"])
        end = reference_end_tick(learner.env.provider, ticket.clip)
        outputs = []
        for rollout in (learner.imagined_rollout, snapshot_rollout(learner)):
            with torch.random.fork_rng(devices=[0]):
                loss, _, reward, done, _ = rollout(start, history, ticket, end)
                grad = torch.autograd.grad(loss, tuple(learner.pi.parameters()))
                outputs.append((reward, done, torch.cat([g.flatten() for g in grad])))
        old, new = outputs
        torch.testing.assert_close(old[0], new[0], atol=1e-6, rtol=1e-6)
        diffs.append((old[1] - new[1]).abs().flatten())
        gradients.append((old[2] - new[2]).norm() / new[2].norm().clamp_min(1e-12))
    d = torch.cat(diffs)
    return dict(probes=len(d), changed=int((d > 1e-6).sum()), max_delta=float(d.max()),
                mean_delta=float(d.mean()), relative_grad=float(torch.stack(gradients).mean()))


def record(args, train, results):
    """每组只保存各卡汇总，续跑时保留之前完成的行。"""
    seconds = max(r["seconds"] for r in results)
    tps = sum(r["valid"] for r in results) / seconds
    rounds = args.steps * args.batch // 640
    rows = []
    for rank, result in enumerate(results):
        data = dict(commit=train.COMMIT, batch=args.batch, cards=train.WORLD, rank=rank,
                    devices=os.environ.get("M833_CARDS", ""), phase=args.phase, snapshot=int(args.snapshot),
                    steps=args.steps, rounds=rounds, global_tps=tps, ips=rounds / seconds, **result)
        print("RESULT", " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in data.items()), flush=True)
        rows.append(data)
    if args.save:
        path = args.results / "m8_3_3_stable" / "perf_benchmark" / "batch.csv"
        with path.open("a+", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            header = next(csv.reader(f), None)
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            if header is None:
                writer.writeheader()
            elif header != list(rows[0]):
                raise ValueError("已有结果表列名不同，禁止混写")
            writer.writerows(rows)
            f.flush()


def sample(device):
    """每半秒读取整卡计数，持续排空管道以支持长测。"""
    fields = "utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu"
    process = subprocess.Popen(
        ["nvidia-smi", "-i", device, "--query-gpu=" + fields, "--format=csv,noheader,nounits", "-lms", "500"],
        stdout=subprocess.PIPE, text=True,
    )
    readings = []

    def read():
        for line in process.stdout:
            if line.endswith("\n"):
                readings.append(tuple(map(float, line.split(","))))

    worker = Thread(target=read, daemon=True)
    worker.start()

    def stop():
        process.terminate()
        process.wait(timeout=5)
        worker.join(timeout=5)
        return readings

    return stop


def measure(learner, args, train, clock):
    import numpy as np
    import torch

    env = learner.env
    rounds = args.steps * args.batch // 640
    phase = train.PHASES.index(args.phase)
    rows, durations, period = [], [], []
    history = deque(maxlen=20)
    graphs = train.graph_stats()
    initial, control = env.valid_transitions, env.total_steps
    torch.cuda.reset_peak_memory_stats()
    train.barrier()
    torch.cuda.synchronize()
    stop = sample(os.environ["CUDA_VISIBLE_DEVICES"])
    origin = clock
    start = last = perf_counter()
    try:
        for i in range(1, rounds + 1):
            cycle = env.total_steps // 20
            row = train.step(learner, i, phase, clock, i % 17 == 0, False)
            period.append(env.total_steps // 20 > cycle)
            row["wall"] = perf_counter() - start
            both = train.gather(row)
            clock = origin + max(r["wall"] for r in both)
            train.check_stability(history, {k: np.mean([r[k] for r in both])
                                            for k in ("wm_loss", "critic_loss", "pi_gradnorm")})
            rows.append(row)
            now = perf_counter()
            durations.append((now - last) * 1000)
            last = now
        train.barrier()
        torch.cuda.synchronize()
        wall = perf_counter() - start
    finally:
        telemetry = np.asarray(stop())
    train.verify(learner)
    valid = env.valid_transitions - initial
    assert env.total_steps - control == args.steps and valid == sum(r["n_valid"] for r in rows)
    assert len(telemetry) >= wall and torch.equal(env.pmg.generator.ring.head, env.ep_step)
    util, mem, vram, watts, mhz, temp = telemetry.T
    stats = dict(seconds=wall, valid=valid, samples=len(util), gpu=util.mean(), mem_busy=mem.mean(),
                 peak_mib=vram.max(), reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                 watts=watts.mean(), sm_mhz=mhz.mean(), temp_max=temp.max(),
                 p50_ms=np.median(durations), p95_ms=np.percentile(durations, 95),
                 p99_ms=np.percentile(durations, 99), max_ms=max(durations),
                 period_ms=np.mean(np.asarray(durations)[period]),
                 rollout_ms=np.mean([r["rollout_ms"] for r in rows]),
                 recompiles=train.graph_stats()["recompiles"] - graphs["recompiles"])
    for key in ("wm_ms", "actor_ms", "critic_ms", "comm_ms", "online_generator_ms",
                "physics_including_contact_ms", "reset_ms"):
        stats[key] = np.mean([r[key] for r in rows[16::17]])
    for key in ("n_ref_fault", "n_terrain_fault", "n_fall", "episodes"):
        stats[key] = sum(r[key] for r in rows)
    # 计时后再做配对诊断，避免额外前反传影响吞吐和峰值。
    if not args.snapshot:
        stats.update(compare_terminal(learner))
    results = train.gather(stats)
    if train.RANK == 0:
        if args.snapshot:
            for result in results:
                result.update(dict.fromkeys(("probes", "changed", "max_delta", "mean_delta", "relative_grad"), ""))
        record(args, train, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--phase", choices=("basic", "mixed", "final"), default="basic")
    parser.add_argument("--save", action="store_true", help="追加至独立的 perf_benchmark/batch.csv")
    parser.add_argument("--snapshot", action="store_true", help="仅在基准进程中扩展历史地形的绑定范围")
    parser.add_argument("--cpus", type=int, nargs="+", required=True, help="每个进程绑定的首个 CPU 编号")
    args = parser.parse_args()
    rounds, extra = divmod(args.steps * args.batch, 640)
    if args.batch <= 0 or args.steps % 20 or extra or rounds < 17:
        parser.error("计时区必须覆盖完整补窗周期、整数次更新，且至少 17 轮")
    if not args.snapshot and 4096 % args.batch:
        parser.error("原版软终止要求环境数整除 256 × 16。请用 --snapshot 做独立的历史地形实验")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if (len(devices) != int(os.getenv("WORLD_SIZE", "1")) or len(devices) not in (1, 2)
            or len(set(devices)) != len(devices) or len(args.cpus) != len(devices)):
        raise ValueError("请为单机每个进程提供一张独占的空闲卡")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    os.sched_setaffinity(0, range(args.cpus[rank], args.cpus[rank] + 8))

    import torch
    import torch.distributed as dist
    from roban_motion import m833_training as train

    if train.WORLD > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
    learner = train.setup(args.results / "m8_3_3_stable", args.batch, rank)
    try:
        path = args.results / "m8_3_3_b512" / "training" / f"rank{rank}_0.pt"
        saved = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        learner.tcfg["lr_decay_iters"] = train.BUDGET
        cfg = learner.cfg | {"training": learner.tcfg | {"num_envs": 512}}
        train.validate_j12791(saved, cfg, rank)
        # 仅导入网络与 Adam。不同环境列数不能直接共用旧 Replay 和物理现场。
        for key in ("pi", "wm", "critic", "opt_pi", "opt_wm", "opt_critic"):
            getattr(learner, key).load_state_dict(saved[key])
        clock = saved["wall_s"]
        del saved
        learner.env.curriculum.stage = train.PHASES.index(args.phase) + 1
        if args.phase != "basic":
            learner.env.reset_envs(learner.env.pmg.generator.envs)
        learner.set_lr(int(clock))
        if args.snapshot:
            learner.imagined_rollout = snapshot_rollout(learner)
        # 从补窗边界起测，提前完成三网编译和首次通信。
        train.collect(learner, 60)
        for _ in range(2):
            train.update(learner, True, False)
        train.verify(learner)
        measure(learner, args, train, clock)
    finally:
        learner.env.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
