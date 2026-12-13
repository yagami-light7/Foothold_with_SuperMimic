"""独立 Newton 评估。媒体轨迹仅在需要离线出片时保存。"""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.integration.m60_training import link_checkpoint
from supermimic.roban import MODEL_ROOT
from .m82_validation import write_csv
from .m83_env import CylinderTrainingEnv, HOLDOUT_SCENARIOS, run_holdout_evaluation
from .m83_trainer import _load_task_source, _evaluate_wm_horizons
from .m831_training import fixed_wm
from .m831_validation import validation_windows
from .m832_training import calibrate
from .m833_learner import settings, models, SPEC, PHASES, Curriculum
from .m833_prior import coordination, RobanModel


def scenarios(seed):
    trials = HOLDOUT_SCENARIOS
    if seed != SPEC["eval_seed"]:
        rng = np.random.default_rng(seed)
        trials = tuple((name, replace(spec, step_length=rng.uniform(.15, .25),
                                      step_frequency=rng.uniform(.60, 1.)), switch)
                       for name, spec, switch in trials)
    return trials + tuple((f"stand_{i}", None, None) for i in range(4))


def evaluate(path, seed, *, old=False, save_to=None):
    cfg, terrain = settings(11, 0)
    if old:
        terrain.pop("prior")
    # 固定评估沿用 M832 正式发布时的逐子步接触读法，不依赖训练图捕获。
    cfg.update(perf=[], record_action=True)
    cfg.pop("command_mix")  # 固定评估由显式指令驱动，不套用训练课程标签。
    cfg["training"]["buffer_steps"] = 16
    device = "cuda:0"
    _, pars, motion, task = _load_task_source(device)
    actor, _, _ = models(path, device)
    torch.manual_seed(seed)
    rows, media = run_holdout_evaluation({"eval": actor.eval()}, cfg, terrain, task, motion, pars,
        device=device, eval_seed=seed, scenarios=scenarios(seed), max_steps=760, record_media=True, full_sequence=True)
    if seed == SPEC["eval_seed"] and sum(r["planned_steps"] for r in rows) != 60:
        raise RuntimeError("固定场景计划落脚数变化")
    track = media["eval"]
    robot = RobanModel(asset_root=MODEL_ROOT)
    for i, row in enumerate(rows):
        row.update(seed=seed, prior="original" if old else "neutral", group=path.stem)
        n = row["survived_steps"]
        if n < 3:
            continue
        q = track["joint_pos"][:n, i]
        row.update(coordination(robot, dict(joint_position=q, root_position=track["root_pos"][:n, i],
                   root_quaternion=track["root_quat"][:n, i], sole_position=track["foot_pos"][:n, i])))
        err = q[:, 13:]-track["ref_joint"][:n, i, 13:]
        row.update(arm_rmse_rad=np.sqrt(np.mean(err**2)), joint_speed_p95=np.percentile(abs(np.diff(q, axis=0))*50, 95),
                   joint_acc_p95=np.percentile(abs(np.diff(q, n=2, axis=0))*2500, 95),
                   action_delta_rms=np.sqrt(np.mean(np.diff(track["action"][:n, i], axis=0)**2)))
        for j, name in enumerate(("left_shoulder", "left_elbow", "right_shoulder", "right_elbow")):
            row[name+"_rmse_rad"] = np.sqrt(np.mean(err[:, (0, 3, 4, 7)[j]]**2))
    if save_to:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_to, **track)
    print(path, seed, "旧" if old else "新", "通关/落脚/生存",
          [sum(r[k] for r in rows[:7]) for k in ("completed", "strict_steps_ok", "survived")], flush=True)
    return rows


@torch.no_grad()
def evaluate_wm(out, candidates):
    cfg, terrain = settings(32, 0)
    device = "cuda:0"
    _, pars, motion, task = _load_task_source(device)
    torch.manual_seed(83391)
    env = CylinderTrainingEnv(32, cfg, terrain, task, motion, pars, device=device, seed=83391,
                              bptt_protect_steps=40, curriculum_type=Curriculum)
    try:
        # 独立生成一份公共新分布，候选模型读相同动作、有效掩码及每步真实柱池。
        env.curriculum.stage = 4
        env.reset_envs(env.pmg.generator.envs)
        actor = models(candidates["final"], device)[0].eval()
        for _ in range(240):
            env.step(actor, action_noise=.08)
        horizons = [1, 4, 8, 16, 32]
        windows = validation_windows(env, env.pmg.generator.envs, horizons, 256, seed=83391)
        assert (windows["lengths"] >= 32).any()
        fixture = torch.load(out.parent/"m8_3_2/inputs/wm_validation/fixed_windows.pt",
                             weights_only=True, map_location="cpu")
        wm_rows, critic_rows = [], []
        for name, path in candidates.items():
            _, wm, critic = models(path, device)
            learner = SimpleNamespace(wm=wm, wm_type="dense", env=env)
            old_rows = fixed_wm(learner, fixture)
            new_rows, _, _ = _evaluate_wm_horizons(wm, "dense", env, None, horizons, fixed_windows=windows)
            for dataset, rows in (("fixed", old_rows), ("new_83391", new_rows)):
                wm_rows.extend(dict(group=name, dataset=dataset, **r) for r in rows)
            critic_rows.extend(dict(group=name, **r) for r in calibrate(critic, fixture, device))
        write_csv(out/"evaluation/wm.csv", wm_rows)
        write_csv(out/"evaluation/critic.csv", critic_rows)
    finally:
        env.close()


def run(out, initial):
    source = out.parent / SPEC["source_checkpoint"]
    fixed = SPEC["eval_seed"]
    if initial:
        rows = []
        for old in (True, False):
            rows.extend(evaluate(source, fixed, old=old,
                                 save_to=out/"initialization/old.npz" if old else None))
        write_csv(out/"initialization/frozen.csv", rows)
        return
    training = out / "training"
    dest = out / "evaluation"
    paths = {k: training/f"{k}.pt" for k in PHASES}
    if out.name in ("m8_3_3_b512", "m8_3_3_stable"):
        # 适配阶段在原任务内完成，不复制旧模型。
        paths["adaptation"] = out.parent/"m8_3_3/training/adaptation.pt"
    if not all(p.is_file() for p in paths.values()):
        raise RuntimeError("等待正式训练完成")
    rank, records = {}, {}
    for phase, path in paths.items():
        rows = evaluate(path, fixed, save_to=dest/"final.npz" if phase == "final" else None)
        records[phase] = rows
        healthy = all(r["survived"] for r in rows[7:]) and not any(r["reference_fault"] or r["physics_fault"] for r in rows)
        rank[phase] = (healthy, *(sum(r[k] for r in rows[:7]) for k in
                        ("completed", "strict_steps_ok", "survived_steps")), phase == "final")
    best = max(rank, key=rank.get)
    link_checkpoint(paths[best], training/"best.pt")
    print("固定集选优", best, rank[best], flush=True)
    write_csv(dest/"policy.csv", [r | {"best": int(k == best)} for k in records for r in records[k]])
    extended = []
    for phase in dict.fromkeys(("final", best)):
        for seed in SPEC["extra_seeds"]:
            extended.extend(evaluate(paths[phase], seed))
    write_csv(dest/"extended.csv", extended)
    evaluate_wm(out, {"A_dense": source, "final": paths["final"], best: paths[best]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    run(args.output, args.initial)
