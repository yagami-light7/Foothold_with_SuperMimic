"""按真实转移预算运行 M8.3.2 冻结适配、联合训练和配对分叉。"""

from argparse import ArgumentParser
import os
from pathlib import Path
import random
import signal
from time import perf_counter

import numpy as np
import torch

from supermimic.integration.m60_training import reference_end_tick, save_checkpoint

from .m3141_validation import read_csv, write_csv
from .m771_perf import GpuMonitor
from .m831_training import capture, csv_extend, fixed_wm, restore
from .m832_learner import GROUPS, MixedCurriculum, TgiLearner, config, models
from .m83_env import CylinderTrainingEnv, HOLDOUT_SCENARIOS, run_holdout_evaluation
from .m83_trainer import _load_task_source


STOP = False


def setup(args, group):
    cfg, terrain = config(group)
    cfg["seed"] = args.seed
    cfg["training"]["num_envs"] = args.batch
    if args.smoke:
        cfg.update(adaptation_transitions=128, branch_transitions=32, joint_transitions=128)
        cfg["training"].update(buffer_steps=64, warmup_steps=24, wm_batch=8, pi_batch=8,
                               wm_batches=2, critic_epochs=1)
    dense, _ = config(GROUPS[0])
    sparse, _ = config(GROUPS[1])
    cut, _ = config(GROUPS[2])
    assert dense["training"] == sparse["training"] == cut["training"]
    assert (dense["wm_type"], sparse["wm_type"], cut["wm_type"]) == ("dense", "sparse", "sparse")
    assert (dense["gradient_cut"], sparse["gradient_cut"], cut["gradient_cut"]) == (False, False, True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    _, pars, motion, task = _load_task_source(args.device)
    wm_file = "wm_a_dense.pt" if group == GROUPS[0] else "wm_b_sparse.pt"
    actor, wm, critic = models(cfg, task, pars, args.device, args.inputs / "wm_pretraining" / wm_file)
    env = CylinderTrainingEnv(args.batch, cfg, terrain, task, motion, pars, device=args.device,
                              seed=args.seed, curriculum_type=MixedCurriculum)
    return TgiLearner(env, actor, wm, critic, cfg)


def preflight_cpu(args):
    """验证服务器源码和资产，允许物理卡暂时被其他进程占用。"""
    _, pars, _, task = _load_task_source("cpu")
    for group in GROUPS[:2]:
        cfg, _ = config(group)
        wm_file = "wm_a_dense.pt" if group == GROUPS[0] else "wm_b_sparse.pt"
        models(cfg, task, pars, "cpu", args.inputs / "wm_pretraining" / wm_file)
    fixture = torch.load(args.inputs / "wm_validation/fixed_windows.pt", map_location="cpu", weights_only=True)
    assert fixture["terrain"]["active"].shape[0] == 32 and fixture["critic"]["sparse"].shape[-1] == 68
    print("CPU 检查通过：公共任务契约、Actor、Critic 迁移、两份 WM 和固定 H32 验证集", flush=True)


@torch.no_grad()
def calibrate(critic, fixture, device):
    states = fixture.get("critic", {})
    if "sparse" not in states:
        raise ValueError("固定验证集须包含实际姿态下的 68 维 Critic 地形特征")
    inputs = torch.cat((states["features"], states["sparse"]), dim=-1).to(device)
    score = critic(inputs).cpu()
    rows = []
    for label, subset in (("all", torch.ones_like(states["danger"])), ("danger", states["danger"]),
                          ("near_fall", states["close_to_fall"])):
        truth = states["returns"][subset]
        pred = score[subset]
        error = pred - truth
        corr = float(torch.corrcoef(torch.stack((pred, truth)))[0, 1]) if len(pred) > 1 else float("nan")
        rows.append(dict(subset=label, samples=len(pred), rmse=float(error.square().mean().sqrt()),
                         bias=float(error.mean()), correlation=corr))
    return rows


def severe_regression(rows):
    walking = [r for r in rows if not r["scenario"].startswith("stand")]
    return bool(walking) and all(r["fell"] and r["survived_steps"] < 50 for r in walking)


def evaluate_policy(args, actor, *, full=False):
    cfg, terrain = config(GROUPS[1])
    cfg["training"]["buffer_steps"] = 16
    _, pars, motion, task = _load_task_source(args.device)
    stand = tuple((f"stand_{i}", None, None) for i in range(4))
    trials = HOLDOUT_SCENARIOS + stand if full else stand + HOLDOUT_SCENARIOS[:1]
    return run_holdout_evaluation({"eval": actor}, cfg, terrain, task, motion, pars, device=args.device,
                                  eval_seed=83271, scenarios=trials, max_steps=760 if full else 100,
                                  record_media=full, full_sequence=full)


def save_period(args, group, phase, target, *, shared=None, benchmark=False):
    out = args.output / "training" / group
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    learner = setup(args, group)
    env, cfg, actor = learner.env, learner.cfg, learner.pi
    adapt = phase == "adaptation"
    iteration, wall = 0, 0.
    monitor = GpuMonitor(interval_s=.5, device_index=os.environ.get("CUDA_VISIBLE_DEVICES"))
    rows, performance = [], {}
    try:
        resume = None if benchmark else (last if last.is_file() else shared)
        if resume is not None:
            snap = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
            if (snap.get("milestone"), snap["cfg"]["wm_type"], snap["cfg"]["seed"]) != ("M8.3.2", cfg["wm_type"], args.seed):
                raise ValueError("断点的实验、WM 类型或种子不匹配")
            restore(learner, snap, 3)
            iteration, wall = snap["iter"], snap["wall_s"]
            del snap
        else:
            for _ in range(cfg["training"]["warmup_steps"]):
                env.step(actor, action_noise=cfg["training"]["action_noise_explore"])
        if benchmark and cfg["perf"]:
            # 编译和初次优化器分配的成本由独立脚本统计，不计入短预检稳态。
            for _ in range(2):
                learner.update()
        original = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()} if adapt else {}
        actor.requires_grad_(not adapt)
        adapt_updates = 2 if args.smoke else 300
        start_iter = iteration
        tx_begin = env.valid_transitions
        begin = perf_counter()
        monitor.start()
        while not STOP and (iteration < adapt_updates if adapt else env.valid_transitions < target):
            iteration += 1
            if adapt:
                warm = args.batch * cfg["training"]["warmup_steps"]
                tx_target = round((warm + (target - warm) * iteration / adapt_updates) / args.batch) * args.batch
                n = max(0, (tx_target - env.total_steps * args.batch) // args.batch)
            else:
                ratio = (32 if args.smoke else 640) / args.batch
                n = max(1, round(iteration * ratio) - round((iteration - 1) * ratio))
                n = min(n, (target - env.valid_transitions + args.batch - 1) // args.batch)
            started = perf_counter()
            transitions = [env.step(actor, action_noise=cfg["training"]["action_noise_explore"],
                                    timing=performance if benchmark else None) for _ in range(n)]
            elapsed = perf_counter() - started
            learner.set_lr(max(0, iteration - (0 if adapt else adapt_updates) - 1))
            metrics = learner.update(actor=not adapt, measure_split=benchmark or iteration % 20 == 0)
            row = dict(group=group, phase=phase, iteration=iteration, valid_transitions=env.valid_transitions,
                       wall_s=wall + perf_counter() - begin, rollout_s=elapsed, curriculum=env.curriculum.stage,
                       falls=sum(r["n_fall"] for r in transitions), ref_faults=sum(r["n_ref_fault"] for r in transitions),
                       terrain_faults=sum(r["n_terrain_fault"] for r in transitions),
                       mean_reward=float(np.mean([r["mean_reward"] for r in transitions])) if transitions else "",
                       **{f"real_task_{k}": sum(r[f"task_valid_{k}"] for r in transitions) for k in range(4)}, **metrics)
            rows.append(row)
            if row["terrain_faults"] + row["ref_faults"] > max(8, args.batch * max(n, 1) // 10):
                raise RuntimeError(f"本轮真实采集故障过多 A/B/C 暂停 {group} J{iteration}")
            if not benchmark and iteration % 50 == 0:
                persist(last, learner, iteration, row["wall_s"])
                csv_extend(out / "metrics.csv", rows)
                rows.clear()
                print(f"{group} {phase} J{iteration} 有效转移 {env.valid_transitions}", flush=True)
            if benchmark and iteration >= start_iter + 3:
                break
        if adapt:
            # 有效计数可能因物理隔离低于名义预算。尾部补采保持两组更新次数一致。
            while not STOP and env.valid_transitions < target:
                if target - env.valid_transitions > env.num_envs * 4:
                    raise RuntimeError("适配期有效转移显著不足")
                env.step(actor, action_noise=cfg["training"]["action_noise_explore"])
            for key, value in actor.state_dict().items():
                torch.testing.assert_close(value.cpu(), original[key], atol=0, rtol=0)
        elapsed = perf_counter() - begin
        stats = monitor.summary()
        tx = env.valid_transitions
        if benchmark:
            summary = {k: float(np.mean([r[k] for r in rows])) for k in (
                "wm_fwd_ms", "wm_bwd_ms", "actor_fwd_ms", "actor_bwd_ms", "critic_ms", "terrain_query_ms", "score_ms")}
            write_csv(args.output / "server_preflight" / f"{group}_B{args.batch}.csv", [dict(
                group=group, batch=args.batch, physical_gpu=os.getenv("M832_GPU", ""), cpu_set=os.getenv("M832_CPUSET", ""),
                valid_tps=(tx - tx_begin) / elapsed, perf=os.getenv("M832_PERF", ""),
                peak_vram_mib=max(stats["gpu_vram_peak_mib"], torch.cuda.max_memory_allocated() / 2**20),
                **summary, **{k + "_s": v for k, v in performance.items()})])
            return last
        persist(last, learner, iteration, wall + elapsed)
        csv_extend(out / "metrics.csv", rows)
        if STOP:
            raise InterruptedError("暂停请求已处理，last.pt 已保存")
        fixture = torch.load(args.inputs / "wm_validation/fixed_windows.pt", map_location="cpu", weights_only=True)
        tag = {"group": group, "phase": phase, "iteration": iteration, "target": target, "transitions": tx}
        csv_extend(args.output / "evaluation/wm.csv", [r | tag for r in fixed_wm(learner, fixture)])
        csv_extend(args.output / "evaluation/critic.csv", [r | tag for r in calibrate(learner.critic, fixture, args.device)])
        if group == GROUPS[1] and (phase == "pre_branch" or phase == "final" and not args.smoke):
            paired_gradients(learner, args.output, phase)
        save_checkpoint(out / f"{phase}.pt", dict(pi=actor.state_dict(), wm=learner.wm.state_dict(),
                                                   critic=learner.critic.state_dict(), iter=iteration,
                                                   valid_transitions=tx, cfg=cfg))
    finally:
        monitor.stop()
        env.close()
    del learner, env
    torch.cuda.empty_cache()
    if not args.smoke:
        data, media = evaluate_policy(args, actor, full=phase == "final")
        csv_extend(args.output / "evaluation/policy.csv", [r | tag for r in data])
        if phase == "final":
            np.savez_compressed(args.output / "evaluation" / f"{group}.npz", **media["eval"])
        rank = (int(phase == "final"), sum(r["completed"] for r in data), sum(r["strict_steps_ok"] for r in data),
                sum(r["survived_steps"] for r in data))
        best = out / "best.pt"
        if not best.exists() or rank > tuple(torch.load(best, weights_only=True, map_location="cpu")["rank"]):
            save_checkpoint(best, dict(rank=rank, pi=actor.state_dict(), iter=iteration, valid_transitions=tx))
        prior = read_csv(out / "progress_checks.csv")
        collapse = severe_regression(data)
        write_csv(out / "progress_checks.csv", [r for r in prior if r["phase"] != phase]
                  + [dict(phase=phase, collapsed=int(collapse))])
        if collapse and any(int(r["collapsed"]) for r in prior[-1:] if r["phase"] != phase):
            raise RuntimeError(f"{group} 连续两个评估节点出现严重运动退化，已保存复核点")
    return last


def persist(path, learner, iteration, wall):
    save_checkpoint(path, capture(learner, iteration, learner.env.rng.bit_generator.state, wall)
                    | {"milestone": "M8.3.2", "commit": os.getenv("M832_COMMIT", "工作树")})


def paired_gradients(learner, output, phase):
    start, history, ticket = learner.sample_actor_starts(learner.tcfg["pi_batch"])
    limit = reference_end_tick(learner.env.provider, ticket.clip)
    actors = tuple(learner.pi.parameters())
    rng = torch.cuda.get_rng_state(learner.device)
    original = learner.gradient_cut
    learner.wm.requires_grad_(False)
    learner.critic.requires_grad_(False)
    rows, gradients = [], []
    try:
        for enabled in (False, True):
            torch.cuda.set_rng_state(rng, learner.device)
            learner.gradient_cut = enabled
            loss, _, _, _, diag = learner.imagined_rollout(start, history, ticket, limit)
            # 编译反传可复用已消费的缓冲。分项诊断重放同一随机流，各图只反传一次。
            def vector_of(objective):
                return torch.cat([g.flatten() for g in torch.autograd.grad(objective, actors)])

            vector = vector_of(loss)

            def component(key, weight=1.):
                torch.cuda.set_rng_state(rng, learner.device)
                return vector_of(weight * learner.imagined_rollout(start, history, ticket, limit)[-1][key])

            pw = component("pathwise_loss")
            lr = component("score_loss", learner.lr_weight)
            torch.testing.assert_close(vector, pw + lr, atol=1e-4, rtol=1e-4)
            if not bool(vector.isfinite().all()):
                raise RuntimeError("分叉配对检查发现非有限 Actor 梯度")
            gradients.append(vector)
            rows.append(dict(phase=phase, cut=int(enabled), loss=float(loss.detach()), total_norm=float(vector.norm()),
                             pathwise_norm=float(pw.norm()), weighted_score_norm=float(lr.norm()),
                             cut_rate=float(diag["cut_trigger_rate"]),
                             effective_horizon=float(diag["mean_effective_horizon"])))
    finally:
        learner.gradient_cut = original
        learner.wm.requires_grad_(True)
        learner.critic.requires_grad_(True)
        torch.cuda.set_rng_state(rng, learner.device)
    cosine = torch.nn.functional.cosine_similarity(gradients[0], gradients[1], dim=0)
    path = output / "gradient_validation/paired_cut.csv"
    write_csv(path, [r for r in read_csv(path) if r.get("phase") != phase] + [r | {"cosine": float(cosine)} for r in rows])


def run(args):
    cfg, _ = config(GROUPS[0])
    a, b, c = GROUPS
    if args.benchmark:
        group = args.benchmark
        print(f"{group} B{args.batch} 短测开始", flush=True)
        save_period(args, group, "benchmark", 10**9, benchmark=True)
        print(f"{group} B{args.batch} 短测结果已保存", flush=True)
        return
    adapt, branch, joint = (128, 32, 128) if args.smoke else (
        cfg["adaptation_transitions"], cfg["branch_transitions"], cfg["joint_transitions"])
    phases = [("adaptation", adapt, (a, b)), ("pre_branch", adapt + branch, (a, b))]
    if not args.smoke:
        phases += [("early_end", adapt + int(joint * .25), GROUPS), ("middle_end", adapt + int(joint * .55), GROUPS)]
    phases.append(("final", adapt + joint, GROUPS))
    protocol = args.output / "training/protocol.csv"
    branch_file = args.output / "shared_warmup/branch.pt"
    run_file = args.output / "training/run.txt"
    run_file.parent.mkdir(parents=True, exist_ok=True)
    settings = f"seed={args.seed}\nbatch={args.batch}\nadapt={adapt}\nbranch={branch}\njoint={joint}\n"
    if run_file.exists() and not run_file.read_text().endswith(settings):
        raise ValueError("续训必须使用同一批量、种子和课程预算")
    if not run_file.exists():
        run_file.write_text(f"commit={os.getenv('M832_COMMIT', '工作树')}\n" + settings)
    for phase, target, groups in phases:
        for group in groups:
            if any((r["phase"], r["group"]) == (phase, group) for r in read_csv(protocol)):
                continue
            last = save_period(args, group, phase, target, shared=branch_file if group == c else None)
            if phase == "pre_branch" and group == b and not branch_file.exists():
                branch_file.parent.mkdir(parents=True, exist_ok=True)
                os.link(last, branch_file)
            journal = read_csv(protocol)
            write_csv(protocol, journal + [dict(phase=phase, target=target, group=group, result="finished")])
            print(f"{group} {phase} 完成，预算 {target}", flush=True)
    if not args.smoke:
        from .m832_eval import finish_media
        if all((args.output / "evaluation" / f"{group}.npz").exists() for group in GROUPS):
            finish_media(args.output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=183)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", choices=GROUPS)
    parser.add_argument("--check-assets", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.check_assets:
        preflight_cpu(args)
        return

    def stop(_signal, _frame):
        global STOP
        STOP = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    run(args)


if __name__ == "__main__":
    main()
