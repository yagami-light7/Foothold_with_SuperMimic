"""真实 Newton 的 R0/R1/R2 采集、版本回放与冻结策略对照。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .m3_7 import _write_table
from .m3_11 import PROJECT, check_cuda, setup, sync
from .m311_kinematics import euler
from .m311_replay import capture_reference
from .m311_rollout import _online_reward, audit_features, experiment
from .m311_solver import DT
from .m312_bench import configuration, online


SUPERMIMIC = PROJECT.parent/"MySupermimic"
CHECKPOINTS = {
    "B1250": SUPERMIMIC/"outputs/m4_11/b_hand_huber/checkpoints/iter_1250.pt",
    "B1750": SUPERMIMIC/"outputs/m4_11/b_hand_huber/checkpoints/iter_1750.pt",
    "M5.0": SUPERMIMIC/"outputs/m5_0/checkpoints/best_multi_reference.pt",
}


def _hands(kin, q, indices):
    # 原手部奖励使用躯干局部点，直接以原模型在单位 Root 下做实际 FK。
    zero = q.new_zeros((len(q), 3))
    identity = torch.eye(3, device=q.device, dtype=q.dtype).expand(len(q), 3, 3)
    position, *_ = kin.forward(zero, identity, zero, zero, q, torch.zeros_like(q))
    return position[:, indices]


def _reward_with_hands(mdp, offline):
    task = _online_reward(mdp, offline)

    class RowHandTargets:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, _frame):
            # 每行由对应 Episode、版本与查询帧确定，调用原手部 Huber 公式。
            return self.values

    class LiveHandTask(type(task)):
        def reward(self, S, f, a, a_prev, terms=False, *, command=None, ep_step=None, a_prev2=None, pd_target=None):
            from copy import copy

            current = copy(self)
            if self.hand_reference is not None:
                planned = command.lookup(f[:, None])
                current.hand_reference = RowHandTargets(_hands(self.kin, planned.joint_position[:, 0], self.hand_ids))
            return super(LiveHandTask, current).reward(S, f, a, a_prev, terms, command=command, ep_step=ep_step,
                                                     a_prev2=a_prev2, pd_target=pd_target)

    live = LiveHandTask.__new__(LiveHandTask)
    live.__dict__.update(task.__dict__)
    return live


def _checkpoint(path):
    from supermimic.roban import JOINT_NAMES, ROBOT_ID, TRACKED_BODIES

    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    robot = ck["robot_contract"]
    if (robot["robot"] != ROBOT_ID or tuple(robot["joint_names"]) != tuple(JOINT_NAMES)
            or tuple(robot["tracked_bodies"]) != tuple(TRACKED_BODIES)):
        raise ValueError(f"策略的原模型契约不匹配：{path}")
    return ck


def _task(ck, path, device):
    from supermimic.integration.m4_task import build_m4_task
    from supermimic.kinematics import RobotKinematics
    from supermimic.transfer import assert_policy_checkpoint

    args = SimpleNamespace(**ck["args"])
    args.reference_fps = None
    motion, goals, mdp, _ = build_m4_task(args, RobotKinematics(str(device)), [str(path)], str(device))
    contract = dict(ck["goal_contract"], reference=goals.spec.contract()["reference"])
    if contract != goals.spec.contract() or ck["physical_contract"] != mdp.physics_contract(args):
        raise ValueError("冻结策略目标维度或 Newton 物理契约不同")
    saved = ck["task_contract"]
    clip_fields = ("mode", "duration_s", "reset", "foot_frame")
    if ({k: v for k, v in saved.items() if k not in clip_fields}
            != {k: v for k, v in mdp.contract().items() if k not in clip_fields}):
        raise ValueError("冻结策略的奖励或动作映射与对照任务不同")
    assert_policy_checkpoint(ck, args.hist, args.obs_adapter, not args.freeze_decoder,
                             obs_dim=mdp.obs_dim, observation_mode=mdp.observation_mode)
    return args, motion, goals, mdp


def _warmup(env, device):
    start = perf_counter()
    with torch.no_grad():
        for _ in range(4):
            env.advance_physics(env.pd_target(torch.zeros_like(env.a_prev)))
        sync(device)
    return perf_counter()-start


def rollout(args, config, cpu, output):
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import M4TrackingSim, make_m4_sim

    ck = _checkpoint(CHECKPOINTS["B1250"])
    policy, motion, goals, task = _task(ck, args.reference, args.device)
    run = SimpleNamespace(**vars(policy))
    run.device, run.steps, run.task = args.device, args.steps, args.commands
    live = _reward_with_hands(task, motion)
    if task.cfg.hand_huber <= 0. or task.hand_reference is None:
        raise ValueError("真实采集需要启用冻结的 M4.11 手部 Huber 配置")
    destination = output/"rollout_integration"/f"{args.num_envs}_{args.steps}_{args.commands}.csv"
    cfg = make_m4_sim(args.device, policy)
    records = []
    with launch_simulation(cfg, args):
        sim = M4TrackingSim(cfg, args.num_envs, motion, task, goals=goals, max_episode_steps=180)
        warm_s = _warmup(sim, args.device)
        for mode in args.groups:
            if torch.device(args.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(args.device)
            variant = "original" if mode == "R1" else args.backend

            def factory(conf, solver, b, device):
                return online(conf, solver, b, device, backend=variant)

            online_task = mode != "R0"
            save = output/"rollout_integration"/"training_smoke.pt" if args.save_smoke and mode == "R2" else None
            row = experiment(sim, motion, live if online_task else task, config, cpu, run, online=online_task,
                             generator_factory=factory, checkpoint=save, initial_policy=ck["pi"],
                             additional_audit=True, audit_stride=args.audit_stride)
            records.append(row | dict(source=mode, task=args.commands, physics_warmup_s=warm_s,
                                      hand_reward_weight=task.cfg.hand_huber, frozen_start_policy="B1250"))
            baseline = next((item["collection_fps"] for item in records if item["source"] == "R0"), None)
            if baseline:
                for item in records:
                    item["relative_collection"] = item["collection_fps"]/baseline
            _write_table(destination, records)
            print(mode, args.num_envs, round(row["collection_fps"], 1), row["resets"], flush=True)


def _rmse(value):
    return float(np.sqrt(np.square(value).mean())) if len(value) else None


def _trial_rows(records, tag, kind, seeds, steps, iteration):
    arrays = {name: np.stack(values) for name, values in records.items()}
    rows = []
    for j, seed in enumerate(seeds):
        trial = {k: v[:, j] for k, v in arrays.items()}
        # 生存掩码保存首次失效时刻，之后的物理状态不参与误差。
        valid = trial["valid"]
        planned = trial["planned_contacts"]
        event, side = np.where(~planned[:-1] & planned[1:])
        n = len(event)
        matches, placements = 0, []
        for tick, foot in zip(event+1, side, strict=True):
            early, late = max(1, tick-7), min(len(valid)-1, tick+7)
            on = trial["contacts"][early:late+1, foot]
            previous = trial["contacts"][early-1:late, foot]
            landed = np.flatnonzero(on & ~previous & valid[early:late+1])
            if len(landed):
                actual = early+landed[np.argmin(abs(early+landed-tick))]
                delta = trial["feet"][actual, foot, :2]-trial["planned_feet"][tick, foot, :2]
                placements.append(np.linalg.norm(delta))
                matches += int(placements[-1] <= .08)
        root = trial["root_error"][valid]
        controls = trial["joint"][valid]
        meter = trial["hand_error"][valid]
        measured_steps = int(valid.sum())
        rows.append(dict(policy=tag, iteration=iteration, source=kind, clip=("F1", "F2", "F3")[j%3],
                         perturbation=bool(j >= 3), seed=seed, planned_steps=steps,
                         steps=measured_steps, survived=measured_steps == steps,
                         touchdown_planned=n, touchdown_ok=matches, complete_footsteps=measured_steps == steps and n == matches,
                         touchdown_rmse_m=_rmse(placements), foot_rmse_m=_rmse(trial["foot_error"][valid]),
                         common_foot_rmse_m=_rmse(trial["common_foot_error"][valid]),
                         root_xy_rmse_m=_rmse(np.linalg.norm(root[:, :2], axis=-1)), root_z_rmse_m=_rmse(root[:, 2]),
                         heading_rmse_rad=_rmse(trial["heading"][valid]), arm_joint_rmse_rad=_rmse(trial["arm_error"][valid]),
                         leg_joint_rmse_rad=_rmse(trial["leg_error"][valid]), hand_l_rmse_m=_rmse(meter[:, 0]),
                         hand_r_rmse_m=_rmse(meter[:, 1]), arm_accel_p99_rad_s2=(
                             np.quantile(np.abs(np.diff(controls, n=2, axis=0))/DT**2, .99) if len(controls) > 2 else None),
                         ankle_clamp_ratio=trial["ankle_clip"][valid].mean() if measured_steps else None,
                         reward_mean=trial["reward"][valid].mean() if measured_steps else None))
    return rows, arrays["planned_feet"], arrays["ref_root"], arrays["ref_joint"]


@torch.no_grad()
def _run_policy(env, task, pi, config, cpu, args, tag, kind, seeds, iteration):
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.rotations import mat_to_quat

    device = args.device
    engine = online(config, cpu, env.N, device, backend="original" if kind == "SQP" else args.backend)
    ids, fk = engine.envs, engine.fk
    env.reset(ids)
    p, R, _, _, q, _ = env.state()
    initial = fk.pack(p.to(fk.dtype), euler(mat_to_quat(R).to(fk.dtype)), q.to(fk.dtype))
    commands = fk.tensor([[.14, 5/6, 0.], [.17, 1., 0.], [.20, 10/9, 0.]]*2)
    engine.reset(ids, initial_states=initial, gait_commands=commands)
    assert bool(engine.ensure_future().all())

    # 后三行使用完全相同的训练评估扰动，前三行保留名义起姿。
    apply_perturbation(env, seeds, "combined", .50)
    env.reset(ids[:3])
    env.refresh_startup_pose(ids)
    saved = tuple(x.cpu().numpy().copy() for x in env.state())
    contacts = env.ground_contacts()
    hist = torch.zeros((env.N, args.hist, task.obs_dim), device=device)
    alive = torch.ones(env.N, dtype=torch.bool, device=device)
    joints = list(task.kin.joint_names)
    upper = [i for i, n in enumerate(joints) if n.startswith("zarm_")]
    legs = [i for i, n in enumerate(joints) if n.startswith("leg_")]
    ankle = [joints.index(f"leg_{side}{axis}_joint") for side in ("l", "r") for axis in (5, 6)]
    rows = {}
    for tick in range(args.steps):
        S, f, ep = env.state(), env.f.clone(), env.ep_step.clone()
        snap = capture_reference(engine)
        goal = task.goals.goal(S, f, ep, snap)
        obs = task.obs(S, env.a_prev, env.xi, f)
        hist = obs[:, None].expand_as(hist).clone() if tick == 0 else torch.cat((hist[:, 1:], obs[:, None]), 1)
        a = pi(hist, goal)
        a = torch.where(alive[:, None], a, 0.)
        target = env.pd_target(a)
        nxt = env.advance_physics(target)
        usable = env.validate_physics_step(S, nxt, target)
        active = alive & (torch.ones_like(alive) if usable is None else usable)
        active &= ~task.termination(nxt, f+1)
        ctx, _ = env.action_context(target, env.a_prev)
        r = task.reward(nxt, f+1, a, env.a_prev, command=snap, ep_step=ep+1, **ctx)
        ref = task.motion.sample((f+1)[:, None], snap)
        actual_foot, _, _ = task.motion.feet(nxt)
        planned = engine.feet_history.read(ids, f+1)
        tracked = task.kin.forward(*nxt)[0][:, task.hand_ids]
        hand = (nxt[1].mT[:, None]@(tracked-nxt[0][:, None])[..., None]).squeeze(-1)
        hand_aim = _hands(task.kin, ref["q"][:, 0], task.hand_ids)
        calc_yaw = lambda mat: torch.atan2(mat[..., 1, 0], mat[..., 0, 0])
        heading = calc_yaw(nxt[1])-calc_yaw(ref["root_R"][:, 0])
        clip = task.default_q+task.alpha*a
        counts, force, _ = contacts.read()
        data = dict(valid=active, root_error=nxt[0]-ref["root_p"][:, 0], feet=actual_foot,
                    foot_error=(actual_foot-ref["foot_p"][:, 0]).norm(dim=-1),
                    common_foot_error=(actual_foot-planned.sole).norm(dim=-1),
                    ref_root=ref["root_p"][:, 0], ref_joint=ref["q"][:, 0],
                    planned_feet=planned.sole, planned_contacts=planned.contacts,
                    heading=torch.atan2(heading.sin(), heading.cos()),
                    arm_error=nxt[4][:, upper]-ref["q"][:, 0, upper],
                    leg_error=nxt[4][:, legs]-ref["q"][:, 0, legs],
                    joint=nxt[4][:, upper], hand_error=(hand-hand_aim).norm(dim=-1), reward=r,
                    ankle_clip=((clip < task.kin.q_lo) | (clip > task.kin.q_hi))[:, ankle])
        data = {key: value.cpu().numpy().copy() for key, value in data.items()}
        data["contacts"] = (counts > 0) & (force[..., 2] > 1.)
        for key, x in data.items():
            rows.setdefault(key, []).append(x)
        env.f, env.ep_step, env.a_prev = f+1, ep+1, a.clone()
        if not bool(engine.advance().valid.all()):
            raise RuntimeError("冻结策略实验没有完整的在线参考")
        # 失败环境该轮停止评分，物理批次继续推进仍可用的环境。
        dropped = ids[~active]
        if len(dropped):
            env.reset(dropped)
            env.f[dropped], env.ep_step[dropped] = f[dropped]+1, ep[dropped]+1
        alive = active
    return saved, _trial_rows(rows, tag, kind, seeds, args.steps, iteration)


def closed_loop(args, config, cpu, output):
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import M4TrackingSim, make_m4_sim
    from supermimic.networks import Policy

    rows, seeds = [], (31, 32, 33, 1201, 1202, 1203)
    for name, path in CHECKPOINTS.items():
        if name not in args.policies or not path.is_file():
            continue
        ck = _checkpoint(path)
        params, motion, goals, task = _task(ck, args.reference, args.device)
        pi = Policy(task.obs_dim, goals.spec.dim, hist=params.hist, obs_adapter=params.obs_adapter).to(args.device).eval()
        pi.load_state_dict(ck["pi"])
        args.hist = params.hist
        cfg = make_m4_sim(args.device, params)
        with launch_simulation(cfg, args):
            sim = M4TrackingSim(cfg, len(seeds), motion, task, goals=goals, eval_mode=True, reset_noise=False)
            _warmup(sim, args.device)
            live = _reward_with_hands(task, motion)
            original_initial, (baseline, feet, root, joints) = _run_policy(sim, live, pi, config, cpu, args, name, "SQP",
                                                                            seeds, ck["iteration"])
            other_initial, (fast, new_feet, new_root, new_joints) = _run_policy(sim, live, pi, config, cpu, args, name, "Fast",
                                                                                seeds, ck["iteration"])
            for a, b in zip(original_initial, other_initial, strict=True):
                np.testing.assert_allclose(a, b, rtol=0., atol=1e-7)
            np.testing.assert_allclose(feet, new_feet, rtol=0., atol=1e-9)
            for i, row in enumerate(fast):
                row.update(reference_root_difference_m=np.linalg.norm(root[:, i]-new_root[:, i], axis=-1).max(),
                           reference_joint_difference_rad=abs(joints[:, i]-new_joints[:, i]).max())
            rows.extend((*baseline, *fast))
        _write_table(output/"closed_loop_evaluation"/"frozen_policies.csv", rows)
        print(name, ck["iteration"], [(x["source"], x["clip"], x["steps"], x["touchdown_ok"])
                                     for x in rows[-2*len(seeds):]], flush=True)


def main():
    os.environ["SUPERMIMIC_ROBOT"] = "roban"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rollout", "closed", "features"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--audit-stride", type=int, default=1)
    parser.add_argument("--groups", nargs="+", choices=("R0", "R1", "R2"), default=("R0", "R1", "R2"))
    parser.add_argument("--policies", nargs="+", choices=tuple(CHECKPOINTS), default=tuple(CHECKPOINTS))
    parser.add_argument("--commands", choices=("G1", "G3"), default="G1")
    parser.add_argument("--backend", choices=("torch", "graph", "warp", "warp_graph", "warp_fused"),
                        default=configuration()["ik"]["cuda_backend"])
    parser.add_argument("--save-smoke", action="store_true")
    parser.add_argument("--reference", type=Path, default=PROJECT/"outputs/m3_7_1/forward/F2/reference.npz")
    parser.set_defaults(visualizer=None)
    args = parser.parse_args()
    if args.audit_stride < 1 or args.steps < 4:
        parser.error("采集至少需要四步，回放校验步距须为正")
    config = configuration()
    output = PROJECT/config["output"]
    torch.set_num_threads(1)
    if args.stage == "features":
        audit_features(args.reference, output/"rollout_integration"/"feature_parity.csv")
        return
    if not os.getenv("M312_CONTAINER_GPU_IDLE_CHECKED"):
        check_cuda(args.device)
    _, _, cpu = setup()
    (rollout if args.stage == "rollout" else closed_loop)(args, config, cpu, output)


if __name__ == "__main__":
    main()
