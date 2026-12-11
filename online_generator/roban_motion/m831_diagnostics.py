"""M8.3.1 独立诊断入口，复用冻结策略和既有 Newton 环境。"""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch

from supermimic.integration.m4_evaluation import read_only_pose
from supermimic.integration.m451_perturb import apply_perturbation
from supermimic.mdp import flatten_state, unflatten_state

from .m3141_validation import write_csv
from .m7_4 import simulation
from .m7_6 import config as m76_config
from .m73_assessment import _cycle_batch
from .m75_networks import HeightPolicy
from .m76_training import runtime as m76_runtime
from .m82_sampler import GaitCommandSpec
from .m83_env import CylinderTrainingEnv
from .m83_networks import DenseContactWorldModel, SparseContactWorldModel, run_gradient_cut_unit_tests
from .m83_terrain_window import TerminationReason
from .m83_trainer import (_evaluate_wm_horizons, _load_task_source, load_m83_cfg, load_shared_actor_and_critic,
                          M83Learner, resolve_source_checkpoint, run_wm_pretraining, _collect_shared_wm_dataset)
from .m831_validation import replay_coverage, validation_windows


def np_copy(tensor):
    return tensor.detach().cpu().numpy().copy()


@torch.no_grad()
def diagnose_actor(out, device):
    dest = out / "actor_diagnosis"
    dest.mkdir(parents=True, exist_ok=True)
    cfg, m82 = load_m83_cfg("B_sparse")
    _, pars, motion, original = _load_task_source(device)
    actor, _, audit = load_shared_actor_and_critic(cfg, original, pars, device)
    weights = torch.load(resolve_source_checkpoint(cfg), weights_only=True, mmap=True, map_location="cpu")
    assert weights["progress"]["joint"] == 3000 and weights["terrain_version"] == 4
    historical = m76_config()
    args = Namespace(device=device)
    flat = ("D0_0", "D0_5", "D0_3", "D0_4")
    batch = len(flat) * 2
    cpu, ref = m76_runtime(args, historical, batch, motion, original)
    old = HeightPolicy(ref.task, pars, ref.heightmap).to(device).eval()
    old.load_state_dict(weights["pi"], strict=True)
    for module in ("obs_norm", "goal_norm", "enc"):
        for key, value in getattr(old, module).state_dict().items():
            torch.testing.assert_close(value, getattr(actor, module).state_dict()[key], atol=0, rtol=0)
    entries = [(next(i for i, e in enumerate(ref.entries) if e.name == name and e.perturb == pert),
                next(e for e in ref.entries if e.name == name and e.perturb == pert))
               for pert in (False, True) for name in flat]
    entries = [(i, replace(e, seed=83105 if e.perturb else 83101)) for i, e in entries]
    summaries, tracks, equivalence = [], {}, []
    flat_samples = []

    class Capture:
        def __init__(self, mode):
            self.mode = mode
            self.actions = []

        def initial(self, state):
            self.initial_state = flatten_state(state)

        def frame(self, *args):
            pass

        def trace(self, traces, values, n):
            for k, val in values.items():
                traces.setdefault(k, []).append(np_copy(val[:n]))

        def finish(self, traces):
            return {k: np.asarray(values) for k, values in traces.items()}

        def control(self, tick, action, pd, alive):
            self.actions.append(np_copy(torch.cat((action, pd, alive[:, None]), dim=1)))

        def trial(self, lane, trace, row):
            tracks.update({f"{self.mode}/{lane}/{k}": v for k, v in trace.items() if isinstance(v, np.ndarray)})

    for i, _ in entries:
        ref.lengths[i] = 100
    with simulation(args, historical, batch, pars, motion, original, cpu, ref) as (sim, _, _):
        ctx = Namespace(sim=sim, task=ref.task, ref=ref, pars=pars)
        for mode in ("D0", "D1", "D1_bias"):
            capture = Capture(mode)

            def act(state, terrain, obs, goal):
                if mode == "D0":
                    hm = ref.heightmap(*state[:2], terrain)
                    hook = old.terrain_encoder.register_forward_hook(lambda _, __, latent: torch.zeros_like(latent))
                    try:
                        delta = (old(obs, goal, hm) - actor(obs, goal)).abs()
                    finally:
                        hook.remove()
                    equivalence.append(float(delta.max()))
                    latent = []
                    capture_latent = old.terrain_encoder.register_forward_hook(lambda _, __, x: latent.append(x.detach()))
                    try:
                        full_action = old(obs, goal, hm)
                    finally:
                        capture_latent.remove()
                    flat_samples.append((obs.clone(), goal.clone(), latent[0], full_action))
                    return full_action
                return compensated(obs, goal) if mode == "D1_bias" else actor(obs, goal)

            ctx.eval_action = act
            rows = _cycle_batch(ctx, 3000, entries, apply_perturbation, read_only_pose, capture=capture)
            tracks[f"{mode}/controls"] = np.asarray(capture.actions)
            summaries.extend(dict(test=mode, **row) for row in rows)
            if mode == "D0":
                x_obs, x_goal, latents, target_action = (torch.cat(seq) for seq in zip(*flat_samples))
                # 名义平地估计地形均值，组合扰动试次独立比较同一状态上的动作误差。
                nominal = torch.arange(len(latents), device=device) % batch < len(flat)
                compensated = deepcopy(actor).eval()
                compensated.dec[0].bias.add_(old.dec[0].weight[:, 722:] @ latents[nominal].mean(dim=0))
                bias_results = [{"method": method, "heldout_action_rmse": float(
                    (model(x_obs[~nominal], x_goal[~nominal]) - target_action[~nominal]).square().mean().sqrt())}
                    for method, model in (("crop", actor), ("mean_latent_bias", compensated))]
    write_csv(dest / "summary.csv", summaries)
    write_csv(dest / "bias_compensation.csv", bias_results)
    print(f"旧 Actor 地形隐变量置零后，裁剪前后最大动作差 {max(equivalence):.3g}", flush=True)

    ccfg = deepcopy(cfg)
    ccfg["training"]["buffer_steps"] = 108
    n = 4
    equal = GaitCommandSpec("flat_straight", .18, .80, 0., (0., 0.), 0., (.145, .165), 8, 0, False)
    env = CylinderTrainingEnv(n, ccfg, m82, original, motion, pars, device=device, seed=83101,
                              max_episode_steps=100)
    ids = env.pmg.generator.envs
    try:
        for mode in ("D2", "D3", "D4", "D2_bias"):
            env.rng = np.random.default_rng(83101)
            if mode == "D4":
                specs = [env.pmg.sampler.sample_random_command(env.rng, num_steps=8) for _ in range(n)]
            else:
                specs = [equal if mode.startswith("D2") else None] * n
            env.reset_envs(ids, specs=specs)
            start_episode = env.episodes.clone()
            first = env.pmg.generator.ring.frames.read(ids, env.ep_step)
            initial = env._sim_state()
            torch.testing.assert_close(initial[0], first.root_position.float(), atol=2e-5, rtol=0)
            torch.testing.assert_close(initial[4], first.joint_position.float(), atol=2e-6, rtol=0)
            torch.testing.assert_close(initial[2], first.root_velocity.float(), atol=2e-5, rtol=0)
            torch.testing.assert_close(initial[5], first.joint_velocity.float(), atol=2e-5, rtol=0)
            assert not env.ep_step.any()
            torch.testing.assert_close(env.history, env.history[:, -1:].expand_as(env.history), atol=0, rtol=0)
            trace = {}

            def collect(before, after, action, pd, goal, ticket, tick, ep, top, side, floor, term, reward):
                target = ticket.sample((tick+1)[:, None], ("root_p", "root_R", "foot_p", "contact"))
                row = dict(before=flatten_state(before), after=flatten_state(after), action=action, pd=pd, goal=goal,
                           tick=tick, episode=ep, top=top, side=side, floor=floor, reward_total=reward[0],
                           **target, **term, **{"reward_"+k: v for k, v in reward[1].items() if torch.is_tensor(v)})
                for key, val in row.items():
                    trace.setdefault(key, []).append(np_copy(val))

            for _ in range(100):
                env.step(compensated if mode.endswith("_bias") else actor, record_replay=False,
                         allow_dynamic_replan=False, diagnostic=collect)
                if bool((env.episodes != start_episode).all()):
                    break
            trace = {k: np.stack(seq) for k, seq in trace.items()}
            for lane in range(n):
                valid = trace["episode"][:, lane] == int(start_episode[lane])
                r = trace["reason"][valid, lane]
                summaries.append(dict(test=mode, lane=lane, steps=len(r), survived=int(r[-1] == TerminationReason.TIME_LIMIT),
                                      termination=TerminationReason(r[-1]).name,
                                      max_tilt_deg=float(np.rad2deg(trace["tilt_rad"][valid, lane]).max()),
                                      min_root_height_m=float(trace["rel_root_z"][valid, lane].min()),
                                      max_side_force_n=float(trace["side"][valid, lane].max()),
                                      max_floor_force_n=float(trace["floor"][valid, lane].max()),
                                      reference_td=int((np.diff(trace["contact"][valid, lane, 0].astype(int), axis=0) > 0).sum()),
                                      loaded_td=int((np.diff((trace["top"][valid, lane] > 10.).astype(int), axis=0) > 0).sum())))
            tracks.update({f"{mode}/{k}": v for k, v in trace.items()})
            print(mode, [row["steps"] for row in summaries if row["test"] == mode], flush=True)
    finally:
        env.close()
    np.savez_compressed(dest / "first_100_steps.npz", **tracks)
    write_csv(dest / "summary.csv", summaries)
    write_csv(dest / "migration.csv", [audit | {"zero_latent_max_action_diff": max(equivalence),
                                                "joint": weights["progress"]["joint"]}])


def diagnose_wm(out, device, history, *, collect_steps=220, num_envs=16):
    dest = out / "wm_validation"
    dest.mkdir(parents=True, exist_ok=True)
    cfg, m82 = load_m83_cfg("B_sparse")
    cfg["training"]["buffer_steps"] = collect_steps + 8
    seed = 83199
    torch.manual_seed(seed)
    _, pars, motion, original = _load_task_source(device)
    actor, critic, _ = load_shared_actor_and_critic(cfg, original, pars, device)
    env = CylinderTrainingEnv(num_envs, cfg, m82, original, motion, pars, device=device, seed=seed,
                              max_episode_steps=100, bptt_protect_steps=40)
    values = []
    candidates = [
        (0., 0.), (.04,.12), (.12,.30), (.35,.60),
    ]
    normal = {k: torch.as_tensor([candidates[min(i*4//num_envs,3)][k] for i in range(num_envs)],
                                 dtype=torch.float32, device=device)[:,None]
              for k in (0,1)}
    impaired = torch.arange(num_envs,device=device) >= 3*num_envs//4

    def exploratory(hist, goal, *, action_noise):
        base = actor(hist,goal)
        # 只为验证集引入动作扰动，保留同一动作映射与物理守卫。
        outcome = base + torch.randn_like(base)*(normal[0] if action_noise < .1 else normal[1])
        # 四分之一环境在相同起步条件下执行受控异常动作，采集真实跌落与踩空。
        bias = base.new_zeros(21)
        bias[[1,7]] = 1.6
        bias[[2,8]] = 1.1
        return torch.where(impaired[:,None], .25*base+bias, outcome)

    try:
        for step in range(collect_steps):
            # 每段让相同的冻结策略经历站立、等高、低高差或全域。
            stage = min(3, step*4//collect_steps)
            if step in {i*collect_steps//4 for i in range(4)}:
                def make_spec(_rng, **_kw):
                    if stage == 0:
                        return None
                    return original_sample(_rng, **_kw)
                env.curriculum.stage = max(1, stage)
                if step == 0:
                    original_sample = env.curriculum.sample_spec
                    env.curriculum.update_stage = lambda _: env.curriculum.stage
                env.curriculum.sample_spec = make_spec
                env.reset_envs(env.pmg.generator.envs)
            st = env._sim_state()
            ticket = env.provider.issue(env.ep_step)
            goal = env.task.goals.goal(st, env.ep_step, env.ep_step, ticket)
            with torch.no_grad():
                feature = torch.cat((env.task.critic_features(st, env.ep_step, env.sim.xi, command=ticket,
                                                              ep_step=env.ep_step), goal), -1)
                values.append((feature.clone(), critic(feature)))
            env.step(exploratory, action_noise=.04 if step % 3 == 0 else .12, allow_dynamic_replan=False)
        terrain = env.terrain_snapshots
        eval_lanes = env.pmg.generator.envs
        write_csv(dest / "replay_coverage.csv", [replay_coverage(env, eval_lanes)])
        horizons = [1, 4, 8, 16, 32]
        windows = validation_windows(env, eval_lanes, horizons, 96)
        if not len(windows["env_id"]):
            raise RuntimeError("独立 Newton 数据没有合法窗口")
        # 归档紧致公共验证窗及起点地形，所有后续模型使用同一批真实动作。
        fields = ("center_x", "center_y", "top_z", "bottom_z", "radius", "active",
                  "support_id", "state", "terrain_version")
        offset = torch.minimum(torch.arange(32, device=device)[:, None], windows["lengths"][None, :] - 1)
        snap_rows = (windows["snap_row"][None, :] + offset.clamp_min(0)) % terrain.T
        snapshots = {k: getattr(terrain, k)[snap_rows, windows["env_id"]] for k in fields}
        archive = dict(windows={k:v.cpu() for k,v in windows.items()}, terrain={k:v.cpu() for k,v in snapshots.items()},
                       seed=seed, protect_steps=40)
        rows = []
        for case, network, wm_type, saved in (
            ("A_pretrain", DenseContactWorldModel, "dense", history/"wm_pretraining/wm_a_dense.pt"),
            ("B_pretrain", SparseContactWorldModel, "sparse", history/"wm_pretraining/wm_b_sparse.pt"),
            ("A_final", DenseContactWorldModel, "dense", history/"training/A_dense/final_checkpoint.pt"),
            ("B_final", SparseContactWorldModel, "sparse", history/"training/B_sparse/final_checkpoint.pt"),
            ("C_final", SparseContactWorldModel, "sparse", history/"training/C_sparse_cut/final_checkpoint.pt"),
            ("A_clock_fixed", DenseContactWorldModel, "dense", out/"wm_pretraining/wm_a_dense.pt"),
            ("B_clock_fixed", SparseContactWorldModel, "sparse", out/"wm_pretraining/wm_b_sparse.pt"),
        ):
            if not saved.is_file():
                continue
            predictor = network().to(device)
            predictor.load_state_dict(torch.load(saved, weights_only=True, map_location=device)["wm"], strict=True)
            stats, _, _ = _evaluate_wm_horizons(predictor, wm_type, env, eval_lanes, horizons, fixed_windows=windows)
            rows.extend(dict(checkpoint=case, **r) for r in stats)
            print(case, [(r["horizon"], r["val_windows"], r.get("foot_pos_rmse_mm")) for r in stats], flush=True)
        write_csv(dest / "horizon_metrics.csv", rows)
        archive["critic"] = calibrate_critics(out, env, values, history)
        torch.save(archive, dest / "fixed_windows.pt")
        diagnose_gradient(out, env, actor, critic, cfg, history)
        from .m831_training import capture, restore
        learner = M83Learner(env, actor, SparseContactWorldModel().to(device), critic, cfg)
        before = env.valid_transitions
        saved = capture(learner, 0, env.rng.bit_generator.state, 0.)
        restore(learner, saved, env.curriculum.stage_cap)
        assert env.valid_transitions == before and (env.ep_step == 0).all()
        assert env.replay.size == saved["replay"]["size"]
        print(f"恢复验证通过，保留 {before} 个有效转移及 Replay/Reference 快照", flush=True)
    finally:
        env.close()


@torch.no_grad()
def calibrate_critics(out, env, features, history):
    replay = env.replay
    data = replay.data
    idx = replay._row(torch.arange(replay.size, device=env.device))
    ticks, terminal, timeout, ep, reward = (data[k][idx] for k in ("ep_step", "term", "timeout", "episode", "r"))
    valid = ticks >= 0
    known = terminal & valid
    returns = reward.clone()
    for step in range(len(idx)-2, -1, -1):
        cont = (ep[step] == ep[step+1]) & ~timeout[step] & valid[step] & valid[step+1] & ~terminal[step]
        known[step] |= cont & known[step+1]
        returns[step] += cont*env.sim.gamma*returns[step+1]
    st = unflatten_state(data["s"][idx])
    danger = (st[1][...,2,2] < .90) | (st[2][...,2] < -.50)
    flat_rows = data["snap_row"][idx][known]
    flat_envs = known.nonzero(as_tuple=True)[1]
    contacts = data["contact_t"][idx][known].bool()
    sparse = st[0].new_zeros((len(flat_rows), 68))
    partial = narrow = torch.zeros_like(flat_rows, dtype=torch.bool)
    if len(flat_rows):
        scene = env.terrain_snapshots.terrain_at(flat_rows, flat_envs)
        measured = tuple(s[known] for s in st)
        foot_pos, foot_rot, _, _ = env.terrain_reward.foot_state(measured)
        geometry = scene.query_sparse_grid(measured[:2], (foot_pos, foot_rot), pose_source="actual")
        sparse = (geometry.features / .30).clamp(-1., 1.)
        partial = (contacts & (geometry.unsupported_share > .20)).any(-1)
        narrow = (scene.source.active & (scene.source.radius < .145)).any(-1)
    side = (data["side_force"][idx][known] > 10).any(-1)
    floor = (data["floor_force"][idx][known] > 10).any(-1)
    subsets = (("all", torch.ones_like(partial)), ("normal", (~danger)[known]),
               ("danger", danger[known]), ("narrow_cylinder_present", narrow),
               ("partial_support", partial), ("sidewall", side), ("safety_floor", floor),
               ("airborne", ~contacts.any(-1)))
    near_end = torch.zeros_like(terminal)
    for step in range(len(idx)-1, -1, -1):
        lane = terminal[step].clone()
        for off in range(1, min(8,len(idx)-1-step)+1):
            lane |= terminal[step+off] & (ep[step+off]==ep[step])
        near_end[step] = lane
    dest = out / "critic_calibration"
    dest.mkdir(parents=True, exist_ok=True)
    from supermimic.networks import Critic
    x = torch.stack([f for f, _ in features])
    rows = []
    for group in ("M76", "A_dense", "B_sparse", "C_sparse_cut"):
        if group == "M76":
            pred = torch.stack([v for _,v in features])
        else:
            ck = torch.load(history/f"training/{group}/final_checkpoint.pt", map_location=env.device, weights_only=True)
            net = Critic(x.shape[-1]).to(env.device)
            net.load_state_dict(ck["critic"])
            pred = net(x)
        for subset, m in (*subsets, ("near_fall", near_end[known])):
            p, y = pred[known][m], returns[known][m]
            diff = p-y
            correlation = np.corrcoef(np_copy(p),np_copy(y))[0,1] if len(p)>1 and p.std()>0 and y.std()>0 else ""
            rows.append(dict(checkpoint=group, subset=subset, n=len(p), time_limit_lanes=int(timeout.sum()),
                             mean_predicted=float(p.mean()) if len(p) else "", mean_actual=float(y.mean()) if len(p) else "",
                             rmse=float(diff.square().mean().sqrt()) if len(p) else "",
                             signed_bias=float(diff.mean()) if len(p) else "", correlation=correlation))
    write_csv(dest / "real_return.csv", rows)
    return dict(features=x[known].cpu(), sparse=sparse.cpu(), returns=returns[known].cpu(), danger=danger[known].cpu(),
                close_to_fall=near_end[known].cpu())


def diagnose_gradient(out, env, actor, critic, cfg, history):
    saved = torch.load(history/"training/B_sparse/final_checkpoint.pt", weights_only=True, map_location=env.device)
    actor.load_state_dict(saved["pi"])
    wm = SparseContactWorldModel().to(env.device)
    wm.load_state_dict(saved["wm"])
    critic.load_state_dict(saved["critic"])
    learner = M83Learner(env, actor, wm, critic, cfg)
    start, obs, ticket = learner.sample_actor_starts(32)
    from supermimic.integration.m60_training import reference_end_tick
    end = reference_end_tick(env.provider, ticket.clip)
    params = tuple(actor.parameters())
    wm.requires_grad_(False)
    critic.requires_grad_(False)
    gradients, rows = [], []
    rng = torch.cuda.get_rng_state(env.device)
    for enabled in (False, True):
        torch.cuda.set_rng_state(rng, env.device)
        learner.gradient_cut = enabled
        p = {"states": []}
        loss, _, _, _, diag = learner.imagined_rollout(start, obs, ticket, end, probes=p)
        grad = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=True)])
        gradients.append(grad)
        boot = torch.autograd.grad(p["bootstrap"].mean(), p["actions"], retain_graph=True, allow_unused=True)
        contributions = torch.autograd.grad(loss, p["actions"], retain_graph=True, allow_unused=True)
        horizon = diag["effective_horizons"]
        for step, (before, after) in enumerate(p["states"]):
            # Rademacher 向量反传得到局部 Jacobian Frobenius 范数的抽样估计。
            generator = torch.Generator(device=env.device).manual_seed(83101+step)
            sampled = [(torch.randint(0,2,s.shape,device=s.device,generator=generator)*2-1).to(s) for s in after]
            inputs = [a for a in before if a.requires_grad]
            pieces = torch.autograd.grad(after, inputs, grad_outputs=sampled, retain_graph=True, allow_unused=True) if inputs else ()
            norm = float(torch.stack([g.square().sum() for g in pieces if g is not None]).sum().sqrt()) if any(
                g is not None for g in pieces) else ""
            rows.append(dict(cut_enabled=int(enabled), step=step, loss=float(loss.detach()),
                             actor_grad_norm=float(grad.norm()), cut_ratio=float(diag["cut_trigger_rate"]),
                             k0_ratio=float((horizon==0).float().mean()), effective_horizon=float(horizon.float().mean()),
                             cut_count=int((horizon==step).sum()), jacobian_random_probe_norm=norm,
                             action_gradient_norm=float(contributions[step].norm()) if contributions[step] is not None else 0.,
                             bootstrap_action_grad_norm=float(boot[step].norm()) if boot[step] is not None else 0.))
    cosine = float(torch.nn.functional.cosine_similarity(*[(g[None]) for g in gradients]))
    write_csv(out/"gradient_diagnosis"/"paired_cut.csv", [r | {"gradient_cosine": cosine} for r in rows])


def evaluate_history(out, device, history):
    from .m83_env import run_holdout_evaluation
    from .m83_media import render_video_abc_comparison

    cfg, m82 = load_m83_cfg("B_sparse")
    cfg["training"]["buffer_steps"] = 64
    _, pars, motion, original = _load_task_source(device)
    actors = {}
    for group in ("A_dense", "B_sparse", "C_sparse_cut"):
        actor, _, _ = load_shared_actor_and_critic(cfg, original, pars, device)
        saved = history / "training" / group / "final_checkpoint.pt"
        actor.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True)["pi"])
        actors[group] = actor
    rows, tracks = run_holdout_evaluation(actors, cfg, m82, original, motion, pars, device=device, eval_seed=83171,
                                          max_steps=180, record_media=True, full_sequence=True)
    write_csv(out / "evaluation/historical_holdout.csv", rows)
    render_video_abc_comparison(out, tracks, milestone="M8.3 history / corrected 20 ms", seed=83171,
                                filename="historical_holdout.mp4")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("actor", "gradient-unit", "wm", "wm-pretrain", "wm-coverage", "holdout", "preflight"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--history", type=Path, default=Path("/m83_history"))
    parser.add_argument("--updates", type=int)
    parser.add_argument("--batches", type=int, nargs="+", default=(128, 256, 512, 1024))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "actor":
        diagnose_actor(args.output, args.device)
    elif args.stage == "gradient-unit":
        path = args.output / "gradient_diagnosis"
        path.mkdir(parents=True, exist_ok=True)
        run_gradient_cut_unit_tests(path, args.device)
    elif args.stage == "wm":
        diagnose_wm(args.output, args.device, args.history)
    elif args.stage == "wm-pretrain":
        run_wm_pretraining(args.output, args.device, updates_override=args.updates)
    elif args.stage == "wm-coverage":
        cfg, m82 = load_m83_cfg("A_dense")
        _, pars, motion, original = _load_task_source(args.device)
        env, train_ids, val_ids = _collect_shared_wm_dataset(cfg, m82, original, motion, pars, args.device)
        try:
            write_csv(args.output / "wm_pretraining/replay_coverage.csv", [
                dict(split=split, **replay_coverage(env, ids))
                for split, ids in (("train", train_ids), ("validation", val_ids))])
        finally:
            env.close()
    elif args.stage == "holdout":
        evaluate_history(args.output, args.device, args.history)
    else:
        from .m83_trainer import run_preflight
        run_preflight(args.output, args.device, batches=args.batches, fair=True,
                      physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))


if __name__ == "__main__":
    main()
