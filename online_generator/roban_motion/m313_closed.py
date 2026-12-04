"""冻结策略下配对实测接触、姿态与完整落脚任务。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .m3_11 import PROJECT
from .m3_7 import _write_table
from .m311_solver import DT
from .m312_rollout import _warmup
from .m313_reference import HybridReference, LiveCache, REWARD_FIELDS, StaticBank, WIDTH
from .m313_reward import make_task
from .m313_support import engine
from .m313_training import checked_physics, load_task, pack_initial


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else None


def _angle(a, b):
    relative = np.einsum("...ji,...jk->...ik", a, b)
    return np.arccos(np.clip((np.trace(relative, axis1=-1, axis2=-2)-1)/2, -1., 1.))


def _stance_metrics(data, observed, fr, ref, stance):
    from supermimic.integration.m51_foot import foot_axes
    from supermimic.integration.m51_metrics import _segments

    axis = np.asarray(foot_axes()[0])
    v, vr = ((rot @ axis[..., None]).squeeze(-1) for rot in (fr, ref))
    angle, target = (np.arctan2(x[..., 1], x[..., 0]) for x in (v, vr))
    wrap = lambda x: (x+np.pi)%(2*np.pi)-np.pi
    lateral = wrap(angle-data["guide_yaw"][observed, None]) * np.array((-1., 1.))
    plan = data["planned_contact"][observed]
    rate = (lateral > np.deg2rad(3.)) & plan
    fractions = rate.sum(0)/np.maximum(1, plan.sum(0))
    speed = data["foot_xy_speed"][observed]
    traveled = _segments(stance, np.rad2deg(angle), speed)
    return dict(loaded_yaw_rmse_deg=_rms(np.rad2deg(wrap(angle-target))[stance]),
                loaded_normal_angular_speed_rms_rad_s=_rms(data["foot_omega_z"][observed][stance]),
                loaded_normal_angular_error_rms_rad_s=_rms(data["foot_omega_z_error"][observed][stance]),
                loaded_sole_speed_rms_m_s=_rms(speed[stance]),
                loaded_segment_slide_mean_mm=float(np.mean([a["distance_mm"] for a in traveled])) if traveled else None,
                stance_toe_in_left_fraction=float(fractions[0]), stance_toe_in_right_fraction=float(fractions[1]))


def _evaluate(data, trial, limit, label, seed, source, iteration):
    from supermimic.integration.m4_evaluation import _swing_and_touchdown

    complete = np.flatnonzero(~data["alive"][1:limit+1])
    n = int(complete[0]) if len(complete) else limit
    observed = slice(1, n+1)
    commands = np.diff(data["planned_contact"][:limit+1].astype(np.int8), axis=0)
    lift, side = np.where(commands == -1)
    touch, _ = np.where(commands == 1)
    t = np.arange(n+1)*DT
    planned, successes, distances = 0, 0, []
    for i, (begin, foot) in enumerate(zip(lift, side, strict=True)):
        if i == len(touch):
            break
        landing = touch[i]+1
        target = data["target"][landing, foot]
        _, actual = _swing_and_touchdown(t, data["foot"][:n+1, foot], data["contact"][:n+1, foot],
                                         target, (begin+1)*DT, landing*DT, DT)
        planned += 1
        if actual is not None:
            successes += 1
            distances.append(np.linalg.norm(data["foot"][round(actual/DT), foot, :2]-target[:2]))
    p, R, foot, contact = (data[key][observed] for key in ("p", "R", "foot", "contact"))
    rp, rR, planned_foot = (data[key][observed] for key in ("ref_p", "ref_R", "target"))
    yaw = lambda x: np.arctan2(x[..., 1, 0], x[..., 0, 0])
    heading = yaw(R)-yaw(rR)
    stance = contact & data["planned_contact"][observed]
    fr, ref = data["foot_R"][observed], data["ref_foot_R"][observed]
    stance_yaw = (yaw(fr)-yaw(ref)+np.pi)%(2*np.pi)-np.pi
    consecutive = stance[1:] & stance[:-1]
    drift = np.linalg.norm(np.diff(foot[:, :, :2], axis=0), axis=-1)[consecutive]
    stability = _stance_metrics(data, observed, fr, ref, stance) if "foot_omega_z" in data else {}
    return dict(source=source, iteration=iteration, case=label, run=trial, seed=seed, duration_s=limit*DT,
                survived=n == limit, seconds=n*DT, task_success=n == limit and planned >= 4 and planned == successes,
                planned_touchdowns=planned, actual_touchdowns=successes, touchdown_xy_rmse_m=_rms(distances),
                foot_rmse_m=_rms(np.linalg.norm(foot-data["ref_foot"][observed], axis=-1)),
                common_goal_rmse_m=_rms(np.linalg.norm(foot-planned_foot, axis=-1)),
                foot_orientation_rmse_rad=_rms(_angle(fr, ref)), stance_yaw_rmse_rad=_rms(stance_yaw[stance]),
                stance_angular_slip_rmse_rad_s=_rms(data["foot_omega_diff"][observed][stance]),
                stance_step_slip_rmse_m=_rms(drift), root_xy_rmse_m=_rms(np.linalg.norm(p[:, :2]-rp[:, :2], axis=-1)),
                root_z_rmse_m=_rms(p[:, 2]-rp[:, 2]), root_heading_rmse_rad=_rms(np.arctan2(np.sin(heading), np.cos(heading))),
                upper_joint_rmse_rad=_rms(data["upper_error"][observed]),
                hand_rmse_m=_rms(data["hand_error"][observed]),
                clamp_fraction=float(data["clamp"][observed].mean()) if n else None,
                contact_agreement=float((contact == data["planned_contact"][observed]).mean()) if n else None,
                recovery_first_half_second_root_rmse_m=_rms(np.linalg.norm((p-rp)[:25], axis=-1)), **stability)


@torch.no_grad()
def _simulate(sim, learner, task, motion, cpu, args, source, commands, lengths, seeds, nominal_count):
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.integration.m4_evaluation import CONTACT_FORCE_N, read_only_pose
    from supermimic.rotations import mat_to_quat

    g = engine(cpu, sim.N, args.device, temporal=source == "R2", capture=not args.disable_graph)
    ids = g.envs
    sim.reset(ids)
    g.reset(ids, pack_initial(g, sim.state(), ids, mat_to_quat), g.fk.tensor(commands))
    assert bool(g.ensure_future().all())
    cache = LiveCache(g, task.kin, motion, task)
    dummy = StaticBank(g.request.new_zeros((1, WIDTH)).float(), ids.new_zeros(1), ids.new_zeros(1))
    ref = HybridReference(dummy, cache, sim.N, args.device)
    ref.reset(ids, ids*0, ids >= 0)
    if nominal_count < sim.N:
        apply_perturbation(sim, seeds, "combined", .5)
        sim.reset(ids[:nominal_count])
        sim.refresh_startup_pose(ids)
    initial = tuple(x.cpu().numpy().copy() for x in sim.state())
    sensors = sim.ground_contacts()
    policy = learner.pi.eval()
    running = ids >= 0
    limits = ids.new_tensor(lengths)
    hist = None
    trace = {}
    upper = [i for i, name in enumerate(task.kin.joint_names) if name.startswith(("zarm_", "waist_"))]
    for j in range(max(lengths)+1):
        s = sim.state()
        f = g.ring.head.clone()
        ticket = ref.issue(f)
        if j == 0:
            sensed = torch.zeros((sim.N, 2), device=args.device, dtype=torch.bool)
            clipped = torch.zeros_like(s[4], dtype=torch.bool)
        else:
            _, forces, _ = sensors.read()
            sensed = torch.as_tensor(forces[..., 2] >= CONTACT_FORCE_N, device=args.device)
        target = ticket.sample(f[:, None], REWARD_FIELDS)
        plan = g.feet_history.read(ids, f)
        bp, bR, bv, bw = task.kin.forward(*s)
        feet = bp[:, motion.foot_indices]
        fr = bR[:, motion.foot_indices]
        sole_offset = (fr@motion.sole_offsets[..., None]).squeeze(-1)
        sole = feet+sole_offset
        foot_w = bw[:, motion.foot_indices]
        foot_w_error = foot_w-target["foot_w"][:, 0]
        hand = (s[1].mT[:, None]@(bp[:, task.hand_ids]-s[0][:, None])[..., None]).squeeze(-1)
        sample = dict(p=s[0], R=s[1], q=s[4], foot=sole, foot_R=fr, contact=sensed,
                      alive=running.clone(), clamp=clipped, ref_p=target["root_p"][:, 0],
                      ref_R=target["root_R"][:, 0], ref_q=target["q"][:, 0],
                      ref_foot=target["foot_p"][:, 0], ref_foot_R=target["foot_R"][:, 0],
                      planned_contact=plan.contacts, target=plan.sole,
                      foot_omega_diff=foot_w_error.norm(dim=-1),
                      upper_error=s[4][:, upper]-target["q"][:, 0, upper],
                      hand_error=(hand-target["hand"][:, 0]).norm(dim=-1), command=g.request)
        if task.stance_foot_terms:
            # 用原 M5.1 的足部前向、法向角速度和计划承重口径评估内八与滑移。
            sole_v = bv[:, motion.foot_indices]+torch.linalg.cross(foot_w, sole_offset)
            sample.update(foot_omega_z=foot_w[..., 2], foot_omega_z_error=foot_w_error[..., 2],
                          foot_xy_speed=sole_v[..., :2].norm(dim=-1),
                          guide_yaw=g.gait_history.read(ids, f).anchor[..., 2])
        for key, x in sample.items():
            trace.setdefault(key, []).append(x.cpu().numpy().copy())
        if j == max(lengths):
            break
        if args.dynamic and j in (200, 450, 700, 1000):
            update = g.fk.tensor((.14, 5/6, 0.) if j in (200, 700) else (.20, 10/9, 0.))
            g.set_commands(ids, update.expand(len(ids), -1))
            assert bool(g.ensure_future().all())
            ticket = ref.issue(f)
        obs = task.obs(s, sim.a_prev, sim.xi, f)
        hist = obs[:, None].expand(-1, learner.hist, -1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), dim=1)
        action = policy(hist, task.goals.goal(s, f, f, ticket))
        action = torch.where(running[:, None], action, 0.)
        pd = sim.pd_target(action)
        raw = task.default_q+task.alpha*action
        clipped = (raw < task.kin.q_lo) | (raw > task.kin.q_hi)
        with read_only_pose(sim.robot):
            after, good = checked_physics(sim, s, pd, isolate_recoverable=True)
        running &= ~task.termination(after, f+1)
        if good is not None:
            running &= good
        sim.ep_step, sim.f, sim.a_prev = f+1, f+1, action.clone()
        # 失败后不再计入评分，及时清理对应物理世界，参考仍按原时钟前进。
        dropped = ids[~running | (f >= limits)]
        if len(dropped):
            sim.reset(dropped)
            sim.ep_step[dropped] = sim.f[dropped] = f[dropped]+1
        assert bool(g.advance().valid.all())
    return initial, {key: np.stack(x) for key, x in trace.items()}


def run(cfg, cpu, args, output):
    import csv

    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import M4TrackingSim, make_m4_sim
    from supermimic.integration.m50_reference import read_manifest

    from .m313_learning import Learner

    ck, params, motion, original = load_task(cfg, args.device, source=args.checkpoint)
    library = read_manifest(PROJECT/cfg["policy"]["manifest"])
    entries = library["train"]+library["heldout"]
    tags = [x["clip_id"] for x in entries]
    commands = [(x["step_length"], x["step_frequency"], x["yaw_rate"]) for x in entries]
    steps = [x["num_frames"]-1 for x in entries]
    physics = make_m4_sim(args.device, params)
    task = make_task(original)
    learner = Learner(task, ck, params, args.device)
    destination = output/"closed"
    table = destination/f"frozen_{ck['iteration']}.csv"
    path = table.with_suffix(".mp4")

    def compare(cases, nominal, *, dynamic):
        names, gait, length, seeds = zip(*cases, strict=True)
        args.dynamic = dynamic
        records, poses, rows = [], [], []
        with launch_simulation(physics, args):
            sim = M4TrackingSim(physics, len(cases), motion, original, eval_mode=True, reset_noise=False,
                                goals=original.goals)
            _warmup(sim, args.device)
            for source in ("R1", "R2"):
                initial, data = _simulate(sim, learner, task, motion, cpu, args, source, gait, length, seeds, nominal)
                records.append(data)
                poses.append(initial)
                for j, (label, limit, seed) in enumerate(zip(names, length, seeds, strict=True)):
                    trial = "动态连续" if dynamic else ("扰动" if j >= nominal else "名义")
                    rows.append(_evaluate({k: v[:, j] for k, v in data.items()}, trial,
                                          limit, label, seed, source, ck["iteration"]))
        for a, b in zip(*poses, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1e-7)
        for k in ("target", "ref_p", "ref_R", "ref_q", "planned_contact"):
            np.testing.assert_allclose(records[0][k], records[1][k], rtol=0., atol=1e-7)
        return rows, records

    if args.seconds is None:
        short = list(zip(tags*2, commands*2, steps*2, [31+i for i in range(len(tags))]+[1201+i for i in range(len(tags))],
                         strict=True))
        rows, records = compare(short, len(tags), dynamic=False)
        _write_table(table, rows)
        print("真实闭环", ck["iteration"], [(g, sum(r["task_success"] for r in rows if r["source"] == g))
                                           for g in ("R1", "R2")], flush=True)
        matched = [label for label in tags if all(r["task_success"] for r in rows
                                                 if r["case"] == label and r["run"] == "名义")]
        label = "F2" if "F2" in matched else next(iter(matched), None)
        clip = (records, tags.index(label), steps[tags.index(label)], label) if label is not None else None
    else:
        # 可单独复现动态段。短试次仍来自原完整评估。
        if args.seconds < 1.:
            raise ValueError("闭环诊断时长至少为一秒")
        rows, clip = [], None
        if table.is_file():
            with table.open() as stream:
                rows = list(csv.DictReader(stream))

    durations = (30., 60.) if args.seconds is None else (args.seconds,)
    has_dynamic_video = False
    for duration in durations:
        length = round(duration/DT)
        cases = [(label, cmd, length, 31+i) for i, (label, cmd) in enumerate(zip(("F2", "F3"), commands[1:3], strict=True))]
        result, pair = compare(cases, len(cases), dynamic=True)
        passed = [i for i, (label, *_) in enumerate(cases)
                  if all(r["task_success"] for r in result if r["case"] == label)]
        if passed and not has_dynamic_video:
            i = passed[0]
            clip = pair, i, length, f"{cases[i][0]} Dynamic {duration:g}s"
            has_dynamic_video = True
        duplicate = any(r["run"] == "动态连续" and float(r["duration_s"]) == length*DT for r in rows)
        if duplicate:
            if passed:
                rows = [r for r in rows if not (r["run"] == "动态连续" and float(r["duration_s"]) == length*DT)]
            else:
                for row in result:
                    row["run"] = "动态复现"
        rows.extend(result)
        _write_table(table, rows)
        print("动态闭环", ck["iteration"], duration, [(r["source"], r["case"], r["actual_touchdowns"], r["task_success"])
                                                       for r in result], flush=True)
    if clip is not None:
        # 仅为两组都完成实际落脚任务的试次输出 1× 影片。
        render(cpu, *clip, path)


def render(cpu, data, index, steps, tag, path):
    from PIL import Image, ImageDraw, ImageFont
    from scipy.spatial.transform import Rotation
    from roban_newton_validation.media import VideoWriter

    from .m37_video import AMBER, BG, BOLD, FONT, TEAL, WHITE, _Scene
    from .m39_media import _check_video

    scene = _Scene(cpu.tasks.robot, 132., (0., 0.), size=(440, 270))
    head = ImageFont.truetype(BOLD, 18)
    label = ImageFont.truetype(FONT, 17)
    width, height = 920, 680
    try:
        with TemporaryDirectory(prefix="m313_render_", dir=path.parent) as tmp:
            video = Path(tmp)/path.name
            with VideoWriter(video, width, height, 25) as writer:
                for i in range(0, steps+1, 2):
                    canvas = Image.new("RGB", (width, height), BG)
                    pen = ImageDraw.Draw(canvas)
                    l, f, w = data[0]["command"][i, index]
                    pen.text((12, 12), f"Roban {tag} | {i*DT:.2f} s | step {l:.3f} m | cadence {f:.2f} Hz | yaw {w:.2f} rad/s",
                             font=head, fill=WHITE)
                    for j, source in enumerate(data):
                        for row, prefix in enumerate(("ref_", "")):
                            p, R, q = (source[prefix+k][i, index] for k in ("p", "R", "q"))
                            quat = Rotation.from_matrix(R).as_quat(scalar_first=True)
                            x, y = j*455+10, row*310+55
                            text = ("M3.12", "M3.13")[j]+(" Reference" if row == 0 else " Frozen Policy")
                            state = source["planned_contact" if row == 0 else "contact"][i, index]
                            text += "   Support "+("".join(side for side, yes in zip("LR", state, strict=True) if yes) or "-")
                            scene.camera.lookat[:2] = p[:2]
                            canvas.paste(scene.draw(p, quat, q), (x, y+24))
                            pen.text((x, y), text, fill=TEAL if row == 0 else AMBER, font=label)
                    writer.write(np.asarray(canvas))
            _check_video(video, width, height, len(range(0, steps+1, 2)))
            video.replace(path)
    finally:
        scene.renderer.close()
