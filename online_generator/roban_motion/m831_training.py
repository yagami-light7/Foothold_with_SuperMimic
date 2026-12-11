"""按共同转移预算运行 M8.3.1，保留可恢复的配对分叉。"""

from argparse import ArgumentParser
import os
from pathlib import Path
import random
import signal
from time import perf_counter

import numpy as np
import torch

from supermimic.integration.m60_training import save_checkpoint

from .m3141_validation import read_csv, write_csv
from .m771_perf import GpuMonitor
from .m82_terrain import AnalyticCylinderTerrain, CylinderSnapshot
from .m83_env import CylinderTrainingEnv, HOLDOUT_SCENARIOS, run_holdout_evaluation
from .m83_networks import DenseContactWorldModel, SparseContactWorldModel
from .m83_trainer import (_evaluate_wm_horizons, _load_task_source, load_m83_cfg,
                          load_shared_actor_and_critic, M83Learner)


A, B, C = "A_dense", "B_sparse", "C_sparse_delayed_cut"
GROUPS = (A, B, C)
STAGED_BUDGETS = (120_000, 300_000, 600_000)
CUT_PROBE_TRANSITIONS = 180_000
CHECKPOINT_ITERS = (100, 200, 300, 500, 1000, 1500, 2000, 3000)
_STOP = False


def common_curriculum():
    return dict(stage_0_end=120_000, stage_1_end=300_000, stage_2_end=600_000, stage_2_height_m=.02)


def capture(learner, iteration, rng, wall_s):
    env = learner.env
    # 快照按有效行裁剪数据，保留空槽表及引用计数供续训写入。
    ref = env.ref_snapshots
    live = (ref.owner > 0).nonzero(as_tuple=True)
    ref_state = {k: (v.cpu() if torch.is_tensor(v) else v) for k,v in vars(ref).items()
                 if k not in ("provider", "data")}
    ref_state["payload"] = tuple(i.cpu() for i in live), ref.data[live].cpu()
    terrain_state = {k: (v.cpu() if torch.is_tensor(v) else v) for k,v in vars(env.terrain_snapshots).items()
                     if k != "device"}
    replay_state = dict(ptr=env.replay.ptr, size=env.replay.size, has_gaps=env.replay._has_gaps,
                        data={k:v.cpu() for k,v in env.replay.data.items()})
    return dict(
        **{key: getattr(learner,key).state_dict() for key in ("pi","wm","critic","opt_pi","opt_wm","opt_critic")},
        cfg=learner.cfg, iter=iteration, wall_s=wall_s, valid_transitions=env.valid_transitions,
        total_steps=env.total_steps, episodes=env.episodes.cpu(), reasons=env.reason_counts,
        curriculum_stage=env.curriculum.stage, curriculum_cap=env.curriculum.stage_cap,
        curriculum_counts=dict(env.curriculum.actual_counts), curriculum_params=env.curriculum.actual_params,
        reference=ref_state, terrain=terrain_state, replay=replay_state,
        rng=dict(generator=rng, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(env.device),
                 numpy=np.random.get_state(), python=random.getstate()),
        controlled_reset=True, physics_clock="8x2.5ms",
    )


def restore(learner, saved, stage_cap):
    env = learner.env
    if saved["physics_clock"] != "8x2.5ms" or env.num_envs != saved["episodes"].numel():
        raise ValueError("续训要求同批规模且物理时钟为 20 ms")
    for key in ("pi", "wm", "critic", "opt_pi", "opt_wm", "opt_critic"):
        getattr(learner,key).load_state_dict(saved[key])
    for k,v in saved["replay"]["data"].items():
        env.replay.data[k].copy_(v)
    env.replay.ptr, env.replay.size = saved["replay"]["ptr"], saved["replay"]["size"]
    env.replay._has_gaps = saved["replay"]["has_gaps"]
    for owner, data in ((env.terrain_snapshots, saved["terrain"]), (env.ref_snapshots, saved["reference"])):
        for k,v in data.items():
            if k == "payload":
                indices, packed = v
                owner.data[tuple(i.to(env.device) for i in indices)] = packed.to(env.device)
            elif torch.is_tensor(v):
                getattr(owner,k).copy_(v)
            else:
                setattr(owner,k,v)
    env.ref_snapshots.counts()
    assert env.replay.ptr == env.ref_snapshots.ptr == env.terrain_snapshots.ptr
    env.episodes.copy_(saved["episodes"])
    old_ref_episode = saved["reference"]["keys"][..., 1].max()
    env.provider.episode.fill_(int(old_ref_episode)+1)
    # 新环境的环与桥接从同一个 RNG 起点复位，Replay 延续旧 Episode 身份。
    for name in ("valid_transitions", "total_steps"):
        setattr(env,name,saved[name])
    env.reason_counts.update(saved["reasons"])
    env.curriculum.stage_cap = stage_cap
    env.curriculum.update_stage(env.valid_transitions)
    env.curriculum.actual_counts.update(saved["curriculum_counts"])
    env.curriculum.actual_params = list(saved["curriculum_params"])
    state = saved["rng"]
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], env.device)
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    env.rng.bit_generator.state = state["generator"]
    env.reset_envs(env.pmg.generator.envs)


def fixed_wm(learner, fixture):
    env = learner.env
    data = {k:v.to(env.device) for k,v in fixture["windows"].items()}
    raw = {k: v.to(env.device) for k, v in fixture["terrain"].items()}
    terrain = [AnalyticCylinderTerrain(
        CylinderSnapshot(**{k: v[step] for k, v in raw.items()}, safety_floor_z=env.pmg.pool.safety_floor_z),
        dense_spec=env.merged_m82["dense_heightmap"], sparse_spec=env.merged_m82["sparse_terrain"],
    ) for step in range(32)]
    rows, _, _ = _evaluate_wm_horizons(learner.wm, learner.wm_type, env, None, [1,4,8,16,32],
                                       fixed_windows=data, terrain=terrain)
    return rows


def standalone_evaluation(args, actor, *, stage):
    # 独立 SimulationContext；调用前已经写盘并销毁训练环境。
    torch.manual_seed(args.seed+800)
    _, pars, motion, original = _load_task_source(args.device)
    cfg, m82 = load_m83_cfg(B)
    equal = HOLDOUT_SCENARIOS[0][1]
    standing = [(f"stand_{k}",None,None) for k in range(4)]
    level = [(f"equal_{k}",equal,None) for k in range(4)]
    from dataclasses import replace
    low = [(f"low_{k}",replace(equal, mode=mode, delta_z_range=dz),None)
           for k,(mode,dz) in enumerate((("continuous_up",(.01,.02)), ("continuous_down",(-.02,-.01)),
                                       ("alternating_height",(-.02,.02)), ("random_height",(-.02,.02))))]
    def evaluate(scenes, steps, *, full=False):
        return run_holdout_evaluation({"evaluation": actor}, cfg, m82, original, motion, pars, device=args.device,
                                      eval_seed=83171, max_steps=steps, scenarios=scenes,
                                      record_media=full, full_sequence=full)

    if stage == 4:
        return evaluate(HOLDOUT_SCENARIOS, 760, full=True)
    rows, media = evaluate(standing + level, 100)
    if stage == 2:
        extra, _ = evaluate(low, 170)
        rows.extend(extra)
    return rows, media


def gate(rows, stage):
    if stage == 0:
        return sum(r["survived"] for r in rows if r["scenario"].startswith("stand")) == 4
    prefix = "equal" if stage == 1 else "low"
    return sum(r["strict_steps_ok"] >= (2 if stage == 2 else 1) and r["survived"]
               for r in rows if r["scenario"].startswith(prefix)) >= 3


def cut_gate(rows, metrics, value):
    h16 = next(r for r in metrics if r["horizon"] == 16)
    if not value or not gate(rows,0) or not gate(rows,1) or not h16["val_windows"]:
        return False
    correlation, bias = value
    return (correlation >= .5 and bias <= .15 and h16["foot_pos_rmse_mm"] <= 100.
            and bool(h16["td_true"]) and h16["td_f1"] >= .5)


@torch.no_grad()
def critic_gate(critic, fixture, device):
    item = fixture.get("critic")
    if not item or not bool(item["danger"].any()) or len(item["returns"]) < 2:
        return None
    score = critic(item["features"].to(device)).cpu()
    error = score-item["returns"]
    corr = float(torch.corrcoef(torch.stack((score,item["returns"])))[0,1])
    return corr, float(error[item["danger"]].mean())


def csv_extend(path, rows):
    if rows:
        def key(row):
            return tuple(str(row[k]) for k in ("group", "phase", "iteration", "target", "scenario", "horizon", "subset") if k in row)

        existing = read_csv(path)
        merged = {key(row): row for row in existing}
        merged.update((key(row), row) for row in rows)
        write_csv(path, list(merged.values()))


def period(args, group, cap, target, fixture, *, source=None, max_iters=None):
    dest = args.output/"training"/group
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/"last.pt"
    cfg, m82 = load_m83_cfg(A if group == A else B)
    cfg["group"], cfg["seed"] = group, args.seed
    cfg["gradient_cut"] = group == C
    cfg["gradient_cut_cfg"]["enabled"] = group == C
    cfg["curriculum_transitions"] = common_curriculum()
    cfg["training"]["num_envs"] = args.batch
    _, pars, motion, original = _load_task_source(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    env = CylinderTrainingEnv(args.batch,cfg,m82,original,motion,pars,device=args.device,seed=args.seed)
    env.curriculum.stage_cap = cap
    actor, critic, _ = load_shared_actor_and_critic(cfg,original,pars,args.device)
    wm = (DenseContactWorldModel() if group == A else SparseContactWorldModel()).to(args.device)
    learner = M83Learner(env,actor,wm,critic,cfg)
    previous = path if path.is_file() else source
    iteration, prior_wall = 0, 0.
    swan = None
    gpu_monitor = GpuMonitor(interval_s=0.5, device_index=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        if previous is not None:
            saved = torch.load(previous,map_location="cpu",weights_only=False,mmap=True)
            if saved["cfg"]["seed"] != args.seed:
                raise ValueError("续训的随机种子与 checkpoint 不同")
            if saved["cfg"]["wm_type"] != cfg["wm_type"]:
                raise ValueError("续训的 WM 类型与 checkpoint 不同")
            restore(learner,saved,cap)
            iteration, prior_wall = saved["iter"], saved["wall_s"]
            del saved
        else:
            stem = "wm_a_dense.pt" if group == A else "wm_b_sparse.pt"
            trained = torch.load(args.output/"wm_pretraining"/stem,map_location="cpu",weights_only=True)
            if trained.get("physics_clock") != "8x2.5ms":
                raise ValueError("需要使用正确物理时钟重新等预算预训练的 WM")
            wm.load_state_dict(trained["wm"])
            for _ in range(cfg["training"]["warmup_steps"]):
                env.step(actor,action_noise=cfg["training"]["action_noise_explore"])
        swan_mode = os.getenv("M831_SWAN_MODE")
        if swan_mode:
            import swanlab
            swan = swanlab.init(project="SuperMimic", experiment_name=f"M8.3.1 {group} seed {args.seed}",
                                 mode=swan_mode, log_dir=str(dest/"swanlab"),
                                 config={"seed":args.seed,"gpu_batch":args.batch,"curriculum":common_curriculum()})
        epoch_started = perf_counter()
        gpu_monitor.start()
        rows = []
        # 每轮相同目标采样规模，最后有效转移数是配对的时间轴。
        unit = cfg["training"]["utd_reference_envs"]/cfg["training"]["utd"]/args.batch
        while env.valid_transitions < target and iteration < (max_iters or args.iters) and not _STOP:
            iteration += 1
            n = max(1, round(iteration*unit)-round((iteration-1)*unit))
            perf = perf_counter()
            obs = [env.step(actor,action_noise=cfg["training"]["action_noise_explore"]) for _ in range(n)]
            rollout_s = perf_counter()-perf
            learner.set_lr(iteration-1)
            upd = learner.update(measure_split=iteration%20==0)
            wall = prior_wall + perf_counter()-epoch_started
            gpu = gpu_monitor.summary()
            row = dict(group=group, iteration=iteration, valid_transitions=env.valid_transitions, wall_s=wall,
                       stage=env.curriculum.stage, rollout_s=rollout_s, peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,
                       gpu_util_pct=gpu["gpu_util_avg_pct"], gpu_vram_peak_mib=gpu["gpu_vram_peak_mib"],
                       falls=sum(r["n_fall"] for r in obs), ref_faults=sum(r["n_ref_fault"] for r in obs),
                       terrain_faults=sum(r["n_terrain_fault"] for r in obs),
                       mean_reward=np.mean([r["mean_reward"] for r in obs]), **upd)
            rows.append(row)
            if swan is not None:
                swan.log({k: v for k,v in row.items() if isinstance(v,(int,float))},step=iteration)
            if iteration%20 == 0 or iteration in CHECKPOINT_ITERS:
                ck = capture(learner,iteration,env.rng.bit_generator.state,wall)
                save_checkpoint(path,ck)
                csv_extend(dest/"metrics.csv", rows)
                rows.clear()
                if iteration in CHECKPOINT_ITERS:
                    # 阶段审计仅保留模型，last 与分叉点保存完整恢复状态。
                    save_checkpoint(dest / f"J{iteration:04d}.pt", {k: ck[k] for k in (
                        "pi", "wm", "critic", "iter", "valid_transitions", "cfg")})
                print(f"{group} J{iteration} 有效转移 {env.valid_transitions}，课程 {env.curriculum.stage}",flush=True)
        if rows:
            csv_extend(dest/"metrics.csv",rows)
        save_checkpoint(path,capture(learner,iteration,env.rng.bit_generator.state,
                                     prior_wall+perf_counter()-epoch_started))
        if _STOP:
            raise InterruptedError("已保存最后一次完整更新，可重新执行 start 续训")
        wm_rows = fixed_wm(learner,fixture)
        value = critic_gate(critic,fixture,args.device)
        tx = env.valid_transitions
    finally:
        gpu_monitor.stop()
        if swan is not None:
            swan.finish()
        env.close()
        del learner, env
        torch.cuda.empty_cache()
    data, media = standalone_evaluation(args,actor,stage=cap if cap<3 else 4)
    tag = {"group": group, "iteration": iteration, "transitions": tx, "target": target}
    csv_extend(args.output / "evaluation/policy.csv", [r | tag for r in data])
    csv_extend(args.output / "evaluation/wm.csv", [r | tag for r in wm_rows])
    if cap == 3:
        # 最终轨迹只保留至所有正式对照齐全，随后供同场景视频使用。
        stash = args.output/"evaluation"/f"{group}_video.npz"
        np.savez_compressed(stash, **media["evaluation"])
    rank = (cap, sum(r["completed"] for r in data), sum(r["strict_steps_ok"] for r in data),
            sum(r["survived_steps"] for r in data))
    best = dest/"best.pt"
    if not best.exists() or rank > tuple(torch.load(best,weights_only=True,map_location="cpu")["rank"]):
        save_checkpoint(best,dict(rank=rank,pi=actor.state_dict(),iter=iteration,valid_transitions=tx))
    return dict(data=data, wm=wm_rows, value=value, it=iteration, tx=tx, path=path)


def run(args):
    from .m831_figures import render_figures

    fixture = torch.load(args.output/"wm_validation/fixed_windows.pt",map_location="cpu",weights_only=True)
    branch = args.output/"shared_warmup"/"branch.pt"
    journal = args.output/"training"/"protocol.csv"
    header = args.output/"training"/"hardware.txt"
    header.parent.mkdir(exist_ok=True,parents=True)
    hardware = f"GPU={torch.cuda.get_device_name()}\nPyTorch={torch.__version__}\nCUDA={torch.version.cuda}\n"
    protocol = f"seed={args.seed}\nbatch={args.batch}\nbudget={args.budget}\niters={args.iters}\n"
    if not header.exists():
        header.write_text(hardware + f"commit={os.getenv('M831_COMMIT', '工作树')}\n" + protocol)
    elif not header.read_text().endswith(protocol):
        raise ValueError("续训需要沿用同一 seed、批量和共同预算")
    target_0, target_1, target_2 = STAGED_BUDGETS
    schedule = ((0, target_0), (1, CUT_PROBE_TRANSITIONS), (1, target_1), (2, target_2), (3, args.budget))
    for stage, target in schedule:
        if any(int(r["target"]) == target and r["result"] == "pass" for r in read_csv(journal)):
            continue
        if stage < 3 and target >= args.budget:
            raise ValueError("正式总预算必须能覆盖预定统一课程")
        groups = GROUPS if branch.is_file() else (A,B)
        results, pending = {}, False
        for group in groups:
            done = period(args,group,stage,target,fixture,source=branch if group==C else None,
                          max_iters=500 if stage < 2 else None)
            results[group] = done
            require_phase_gate = stage < 3 and target != CUT_PROBE_TRANSITIONS
            pending |= done["tx"] < target or (require_phase_gate and not gate(done["data"], stage))
        b = results[B]
        if 1 <= stage < 3 and not pending and not branch.exists():
            if b["it"] >= 200 and b["tx"] >= 120_000 and cut_gate(b["data"],b["wm"],b["value"]):
                # 独立文件与 B 的 last 原子更新隔离。下一轮 B/C 都使用受控 Reset。
                branch.parent.mkdir(parents=True,exist_ok=True)
                os.link(b["path"],branch)
                print(f"B/C 从 J{b['it']}、{b['tx']} 个有效转移分叉",flush=True)
        h16 = next(r for r in b["wm"] if r["horizon"] == 16)
        corr, bias = b["value"] or ("", "")
        csv_extend(journal,[dict(stage=stage,target=target,result="hold" if pending else "pass",
                                 cut_branch=int(branch.exists()), b_critic_correlation=corr,
                                 b_critic_danger_bias=bias, b_h16_foot_mm=h16["foot_pos_rmse_mm"],
                                 b_h16_td_f1=h16["td_f1"])])
        if pending:
            print(f"共同课程 Stage {stage} 尚未达标，停在当前难度。",flush=True)
            render_figures(args.output)
            return
    from .m83_media import render_video_abc_comparison
    tracks = {}
    for group in GROUPS:
        d = args.output/"evaluation"/f"{group}_video.npz"
        if d.exists():
            with np.load(d) as data:
                tracks[group] = {k:data[k] for k in data.files}
    if tracks:
        render_video_abc_comparison(args.output, tracks, milestone="M8.3.1", seed=83171, max_frames=None)
        for group in tracks:
            (args.output/"evaluation"/f"{group}_video.npz").unlink()
    render_figures(args.output)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch",type=int,required=True)
    p.add_argument("--iters",type=int,default=3000)
    p.add_argument("--budget",type=int,default=1_920_000)
    p.add_argument("--seed",type=int,default=183)
    args=p.parse_args()
    torch.set_num_threads(1)
    def stop(_signal, _frame):
        global _STOP
        _STOP = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    run(args)


if __name__=="__main__":
    main()
