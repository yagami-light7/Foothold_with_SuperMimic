"""独立验收连续轨迹，渲染原模型和足目标的真实结果。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .m3_11 import _bench_event, _event, pick_commands
from .m3_7 import _write_table
from .m310_experiment import random_commands, scripted_commands
from .m311_solver import DT
from .m312_audit import IndependentFK, metrics, support_drift
from .m312_bench import online
from .reference import MotionReference, continuous_quaternions, joint_derivatives, quaternion_error


def snapshot(g, envs=None):
    envs = g.envs if envs is None else envs
    plan = g.provider.get_current(envs)
    foot = g.feet_history.read(envs, plan.tick)
    history = g.trajectory.read(envs, plan.tick)
    state = plan.frame
    return tuple(x.cpu().numpy() for x in (
        state.root_position, state.root_orientation, state.joint_position, state.joint_velocity,
        state.foot_position, state.foot_orientation, state.contacts, state.swing_progress,
        state.phase_unwrapped, state.active_command, g.request[envs], state.com, foot.sole, foot.sole_q,
        foot.weight, history.guide, history.guide_quaternion, plan.tick, plan.episode, plan.version, plan.valid))


KEYS = ("root_position", "root_quaternion", "joints", "joint_velocity", "actual_feet", "actual_foot_quaternion",
        "contacts", "swing_progress", "unwrapped_phase", "active_commands", "requested_commands",
        "com", "target_feet", "target_foot_quaternion", "weights", "guide", "guide_quaternion",
        "tick", "episode", "version", "valid")


def archive(records):
    return {key: np.stack(items) for key, items in zip(KEYS, zip(*records, strict=True), strict=True)}


def validate(cpu, data, config):
    checker = IndependentFK(cpu)
    pose = (data[key] for key in ("joints", "root_position", "root_quaternion", "target_feet", "target_foot_quaternion"))
    p, r, m, rad, ground, coll = checker.measure(*pose)
    contacts, episodes = data["contacts"], data["episode"]
    step, drift = support_drift(p, contacts, episodes)
    zero = checker.robot.limits
    velocity = np.abs(data["joint_velocity"])
    q = data["joints"]
    published_fk = np.linalg.norm(p-data["actual_feet"], axis=-1).max()
    published_angle = quaternion_error(r, data["actual_foot_quaternion"]).max()
    speed_margin = (checker.robot.velocity_limits-velocity).min()
    bounds = np.minimum(q-zero[:, 0], zero[:, 1]-q).min()
    same = episodes[1:] == episodes[:-1]
    switch = (data["version"][1:] != data["version"][:-1]) & same
    triplets = same[1:] & same[:-1]
    changed = triplets & (switch[1:] | switch[:-1])
    accel = np.linalg.norm(np.diff(data["root_position"], n=2, axis=0), axis=-1)/DT**2
    qacc = np.abs(np.diff(q, n=2, axis=0))/DT**2
    root_delta = np.linalg.norm(data["root_position"]-data["guide"], axis=-1)
    repair = root_delta > 1e-8
    switching = (repair[1:] != repair[:-1]) & same
    repair_edge = switching[:-1] | switching[1:]
    assert np.all(data["tick"][1:][same] == data["tick"][:-1][same]+1)
    assert np.all(data["tick"][1:][~same] == 0)
    assert data["valid"].all() and np.diff(data["unwrapped_phase"])[same].min(initial=0.) >= -1e-10
    assert published_fk <= 2e-10 and published_angle <= 2e-10
    assert m.max() <= config["position_limit_m"] and rad.max() <= config["orientation_limit_rad"]
    assert max(step, drift) <= config["stance_drift_limit_m"]
    assert speed_margin >= -1e-5 and bounds >= -1e-7
    assert ground.min() >= -.001 and coll.max() <= checker.collision.penetration_tolerance
    return dict(frames=len(q), ground_min_m=ground.min(), collision_max_m=coll.max(), joint_position_margin_rad=bounds,
                speed_margin_rad_s=speed_margin, stance_delta_m=step, stance_drift_m=drift,
                fk_parity_m=published_fk, fk_parity_rad=published_angle, versions=int(switch.sum()), resets=int((~same).sum()),
                corrected_root_frames=int(repair.sum()), root_correction_max_m=root_delta.max(),
                **metrics("foot_m", m.max(-1)), **metrics("foot_rad", rad.max(-1)),
                **metrics("root_accel_m_s2", accel[triplets]), **metrics("joint_accel_rad_s2", qacc[triplets].max(-1)),
                **metrics("version_root_accel_m_s2", accel[changed]),
                **metrics("version_joint_accel_rad_s2", qacc[changed].max(-1)),
                **metrics("root_correction_edge_accel_m_s2", accel[repair_edge & triplets]),
                **metrics("correction_edge_joint_accel_rad_s2", qacc[repair_edge & triplets].max(-1)))


@torch.no_grad()
def continuous(config, old, cpu, device, output, backend, *, seconds=None):
    """六条在线脚本分别按原时间送达，每个已消费节点用 MuJoCo 复核。"""
    g = online(config, cpu, len(old["cases"]), device, backend=backend)
    scripts, length = [], []
    for case in old["cases"].values():
        scripts.append(scripted_commands(case["commands"]) if "commands" in case else random_commands(case))
        length.append(round(min(case["duration_s"], seconds or np.inf)/DT))
    records, first = [], g.fk.tensor([emit(0) for emit in scripts])
    g.reset(g.envs, gait_commands=first)
    try:
        assert bool(g.ensure_future().all())
        change_mask = g.fk.index(length)
        for i in range(max(length)+1):
            changes = [(j, x) for j, (t, emit) in enumerate(zip(length, scripts, strict=True))
                       if 0 < i <= t and (x := emit(i)) is not None]
            if changes:
                indices, values = zip(*changes, strict=True)
                g.set_commands(g.fk.index(indices), g.fk.tensor(values))
                assert bool(g.ensure_future().all())
            records.append(snapshot(g))
            if i < max(length):
                available = g.advance(change_mask > i)
                if not bool(available.valid.all()) or bool((g.failure != 0).any()):
                    raise RuntimeError(f"连续流在控制步 {i} 失效，节点 {g.failure_tick.tolist()}，原因 {g.failure.tolist()}")
    finally:
        if hasattr(g.solver, "level_counts"):
            print("在线求解级别", g.solver.level_counts.tolist(), flush=True)
    data = archive(records)
    rows = []
    for i, (case, max_tick) in enumerate(zip(old["cases"], length, strict=True)):
        d = {k: x[:max_tick+1, i] for k, x in data.items()}
        r = validate(cpu, d, config)
        rows.append(dict(device=str(device), backend=backend, case=case, **r))
        print(case, r["frames"], r["foot_m_max"], r["stance_drift_m"], flush=True)
    _write_table(output, rows)


@torch.no_grad()
def comparison(config, cpu, device, output, backend):
    """四组接收同一个实时脚本，逐帧标出实际求解级别和两种足位。"""
    script = {0: (.17, 1., 0.), 125: (.20, 1., 0.), 230: (.14, 5/6, 0.), 340: (.165, 10/9, .16),
              465: (-.14, 1., 0.), 575: (0., 0., 0.), 655: (.17, 1., 0.)}
    frames = 801
    group_names = ["Original SQP", "Fixed-root DLS", "Hybrid IK", "Final online"]
    runs, rows = [], []
    for name, mode, schedule in zip(group_names, ("original", "torch", "torch", backend),
                                    ("dense", "dense", "dense", "optimized"), strict=True):
        current_device = device if name == "Final online" else "cpu"
        g = online(config, cpu, 1, current_device, backend=mode, schedule=schedule)
        if name == "Fixed-root DLS":
            g.solver.fallback = False
            g.solver.local_axes = g.fk.index([])
        level_by_tick = {}
        solve = g.solver.solve_batch

        def record_level(*args, **kwargs):
            out = solve(*args, **kwargs)
            level_by_tick[int(args[4].item())] = int(out.solver_level[0]) if hasattr(out, "solver_level") else 3
            return out

        g.solver.solve_batch = record_level
        g.reset(g.envs, gait_commands=g.fk.tensor([script[0]]))
        assert bool(g.ensure_future().all())
        record = []
        for i in range(frames):
            if i in script and i:
                g.set_commands(g.envs, g.fk.tensor([script[i]]))
                assert bool(g.ensure_future().all())
            record.append(snapshot(g))
            if i+1 < frames and not bool(g.advance().valid.all()):
                raise RuntimeError(f"{name} 在第 {i+1} 帧无法继续")
        d = {k: v[:, 0] for k, v in archive(record).items()}
        d["level"] = np.array([level_by_tick.get(int(i), 3 if mode == "original" else 1) for i in d["tick"]])
        r = validate(cpu, d, config)
        rows.append(dict(group=name, device=str(current_device), backend=mode, **r))
        runs.append(d)
        print(name, r["frames"], r["foot_m_max"], flush=True)
    if any(not np.array_equal(d["contacts"], runs[0]["contacts"]) for d in runs):
        raise RuntimeError("同一运动指令改变了接触时刻")
    for d, row in zip(runs, rows, strict=True):
        row["foot_target_delta_m"] = np.linalg.norm(d["target_feet"]-runs[0]["target_feet"], axis=-1).max()
        row["root_delta_max_m"] = np.linalg.norm(d["root_position"]-runs[0]["root_position"], axis=-1).max()
        row["root_delta_max_rad"] = quaternion_error(d["root_quaternion"], runs[0]["root_quaternion"]).max()
        row["joint_delta_max_rad"] = np.max(abs(d["joints"]-runs[0]["joints"]))
        row["joint_velocity_delta_max_rad_s"] = np.max(abs(d["joint_velocity"]-runs[0]["joint_velocity"]))
        row["root_z_jump_m"] = np.max(abs(np.diff(d["root_position"][:, 2])))
    _write_table(output/"validation"/"comparison.csv", rows)
    destination = output/"videos"/"reference_comparison.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    group_names[-1] += " (" + ("CUDA" if torch.device(device).type == "cuda" else "CPU") + ")"
    np.savez_compressed(destination, **{k: np.stack([r[k] for r in runs], axis=1) for k in runs[0]},
                        names=group_names, time=np.arange(frames)*DT, device=str(device))
    return destination


@torch.no_grad()
def demo(config, cpu, device, output, backend):
    if torch.device(device).type != "cuda":
        raise ValueError("十六环境演示要求实际 CUDA")
    g = online(config, cpu, 16, device, backend=backend)
    commands = g.fk.tensor([[.14, 1., 0.], [.20, 1., 0.], [.17, 5/6, 0.], [.17, 10/9, 0.],
                           [.165, 1., .16], [.165, 1., -.16], [0., 1., .16], [0., 1., -.16],
                           [-.14, 1., 0.], [-.14, 10/9, 0.], [0., 0., 0.], [0., 0., 0.],
                           [.165, 10/9, .16], [.165, 5/6, -.16], [.14, 5/6, 0.], [.20, 10/9, 0.]])
    g.reset(g.envs, gait_commands=commands)
    assert bool(g.ensure_future().all())
    rng = np.random.default_rng(config["seed"])
    records = []
    for i in range(301):
        _event(g, rng, i, 300, "G4")
        records.append(snapshot(g))
        if i < 300 and not bool(g.advance().valid.all()):
            raise RuntimeError(f"CUDA 演示帧 {i+1} 失效")
    data = archive(records)
    rows = [dict(env=i+1, **validate(cpu, {k: x[:, i] for k, x in data.items()}, config)) for i in range(16)]
    _write_table(output/"validation"/"gpu_demo.csv", rows)
    path = output/"videos"/"gpu_heterogeneous.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, names=[f"Environment {i:02d}" for i in range(1, 17)],
                        time=np.arange(len(records))*DT, device=str(device))


@torch.no_grad()
def large_sample(config, cpu, device, path, backend, sizes):
    rows = []
    for batch in sizes:
        g = online(config, cpu, batch, device, backend=backend)
        g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, "G3"))
        assert bool(g.ensure_future().all())
        for _ in range(10):
            assert bool(g.advance().valid.all())
        seed = config["seed"]
        selector = np.random.default_rng(seed)
        change, reset = [selector.choice(batch, max(1, batch//10), replace=False) for _ in range(2)]
        # 分层包含六种命令、改指令环境以及异步复位环境。
        sentinel = np.unique(np.r_[np.arange(min(batch, 24)), change[:12], reset[:12]])
        ids, rng = g.fk.index(sentinel), np.random.default_rng(seed)
        records = []
        for i in range(96):
            _bench_event(g, rng, i, "W3")
            records.append(snapshot(g, ids))
            assert bool(g.advance().valid.all())
        data = archive(records)
        group = [validate(cpu, {k: x[:, i] for k, x in data.items()}, config) for i in range(len(ids))]
        rows.append(dict(batch=batch, controls=len(records), independent_environments=len(ids),
                         independent_frames=len(ids)*len(records), available_frames=batch*len(records),
                         sample_fraction=len(ids)/batch, reset_episodes=sum(r["resets"] for r in group),
                         max_foot_m=max(r["foot_m_max"] for r in group),
                         max_foot_rad=max(r["foot_rad_max"] for r in group),
                         max_drift_m=max(r["stance_drift_m"] for r in group),
                         minimum_ground_m=min(r["ground_min_m"] for r in group),
                         max_collision_m=max(r["collision_max_m"] for r in group)))
    _write_table(path, rows)


def dynamics(cpu, data, destination):
    from .dynamics import DynamicsSettings, analyze_reference, summarize
    from .dynamics_model import RobanDynamics

    robot = cpu.tasks.robot
    dyn, opts = RobanDynamics(robot), DynamicsSettings()
    effort = np.array([float(j.find("limit").get("effort")) for j in robot.joints])
    rows = []
    for j, label in enumerate(data["names"]):
        # 相内逆动力学只使用已完整记录的接触段。
        end = np.flatnonzero(data["contacts"][:, j].all(-1))[-1]+1
        p, r, q, _, feet, fr, contact, progress, phase, _, _, com, _, _, weight, *_ = (
            data[field][:end, j] for field in KEYS)
        t = data["time"][:end]
        velocity, _ = joint_derivatives(q, t)
        change = np.diff(contact.astype(int), axis=0)
        touchdown, side = np.where(change == 1)
        l, a = np.where(change < 0)
        common = min(len(touchdown), len(l))
        touchdown, side, l, a = (x[:common] for x in (touchdown, side, l, a))
        assert np.array_equal(side, a)
        ref = MotionReference(
            t, p, continuous_quaternions(r), q, velocity, feet[:, 0], continuous_quaternions(fr[:, 0]),
            feet[:, 1], continuous_quaternions(fr[:, 1]), com, contact[:, 0], contact[:, 1],
            np.where(contact[:, 0], weight[:, 0], 0.), np.where(contact[:, 1], weight[:, 1], 0.),
            (phase/(2*np.pi)) % 1, dict(joint_names=robot.joint_names, quaternion_order="wxyz", frame="world_Z_up_m",
                                       sample_rate_hz=50.),
            dict(ik_success=np.ones(len(t), bool), swing_progress=progress, step_foot_id=np.where(side, "right", "left"),
                 step_touchdown_time=t[touchdown+1], step_lift_off_time=t[l]))
        ref.validate_structure()
        record = analyze_reference(ref, dyn, opts, effort, .4)
        record["root_indices"] = dyn.root_dof_indices
        rows.append(summarize(record, "共同动态脚本", str(label), opts))
    _write_table(destination, rows)


def render(cpu, source):
    from PIL import Image, ImageDraw, ImageFont
    from roban_newton_validation.media import VideoWriter
    from .m310_demo import _scene
    from .m37_video import AMBER, BG, BOLD, FONT, MUTED, TEAL, WHITE
    from .m39_media import _check_video

    with np.load(source, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    tags, time = data["names"], data["time"]
    demo = len(tags) == 16
    if demo and not str(data["device"]).startswith("cuda"):
        raise ValueError("只有记录于 GPU 的独立轨迹可用于 CUDA 演示")
    cols, cell_w, cell_h = (4, 330, 240) if demo else (2, 650, 400)
    rows = len(tags)//cols
    width, height = cols*cell_w+16, rows*cell_h+86
    robot_size = (cell_w-(0 if demo else 150), cell_h-62)
    scene = _scene(cpu.tasks.robot, robot_size)
    header, bold, font = (ImageFont.truetype(path, size) for path, size in ((BOLD, 28), (BOLD, 17), (FONT, 14)))
    try:
        with TemporaryDirectory(prefix=".m312_render_", dir=source.parent) as temp:
            output = Path(temp)/source.with_suffix(".mp4").name
            with VideoWriter(output, width, height, 25) as writer:
                for i in range(0, len(time), 2):
                    canvas = Image.new("RGB", (width, height), BG)
                    pen = ImageDraw.Draw(canvas)
                    title = "ROBAN M3.12 / 16 CUDA ENVIRONMENTS" if demo else "ROBAN M3.12 / ONLINE REFERENCE COMPARISON"
                    pen.text((12, 10), title, fill=WHITE, font=header)
                    pen.text((13, 45), f"{time[i]:05.2f}s   |   L step (m)    f cadence (Hz)    w yaw (rad/s)"
                             "    |    1x speed", fill=MUTED, font=font)
                    for j, tag in enumerate(tags):
                        x, y = 8+j%cols*cell_w, 75+j//cols*cell_h
                        p, r, q = (data[k][i, j] for k in ("root_position", "root_quaternion", "joints"))
                        l, f, w = data["active_commands"][i, j]
                        scene.camera.lookat[:2] = p[:2]
                        canvas.paste(scene.draw(p, r, q), (x, y+25))
                        err = np.linalg.norm(data["target_feet"][i, j]-data["actual_feet"][i, j], axis=-1)
                        contact = "".join(s for s, yes in zip("LR", data["contacts"][i, j], strict=True) if yes)
                        pen.text((x+5, y+2), str(tag), fill=WHITE, font=bold)
                        pen.text((x+5, y+cell_h-31), f"L {l:+.3f}   f {f:.2f}   w {w:+.2f}   Support {contact}",
                                 fill=TEAL, font=font)
                        await_command = not np.array_equal(data["active_commands"][i, j], data["requested_commands"][i, j])
                        if await_command:
                            pen.text((x+cell_w-8, y+4), "Command queued", fill=AMBER, font=font, anchor="ra")
                        if not demo:
                            xx, yy = x+robot_size[0]+4, y+112
                            pen.text((xx, y+35), "XY from Root", fill=WHITE, font=font)
                            coord = lambda v: (xx+70+(v[0]-p[0])*180, yy-(v[1]-p[1])*180)
                            track = [coord(v) for v in data["root_position"][max(0, i-55):i+1, j]]
                            if len(track) > 1:
                                pen.line(track, fill=MUTED, width=2)
                            for f_i, color in enumerate((TEAL, AMBER)):
                                tx, ty = coord(data["target_feet"][i, j, f_i])
                                ax, ay = coord(data["actual_feet"][i, j, f_i])
                                pen.ellipse((tx-6, ty-6, tx+6, ty+6), outline=color, width=2)
                                pen.ellipse((ax-2, ay-2, ax+2, ay+2), fill=color)
                            level = {1: "1 Fixed-root", 2: "2 Local Root", 3: "3 Original SQP"}[int(data["level"][i, j])]
                            pen.text((xx, y+186), level, fill=WHITE, font=font)
                            pen.text((xx, y+208), f"Root z {p[2]:.3f} m", fill=MUTED, font=font)
                            pen.text((xx, y+231), f"Foot error {err.max()*1e3:.3f} mm", fill=MUTED, font=font)
                            pen.text((xx, y+257), "Ring target", fill=TEAL, font=font)
                            pen.text((xx, y+277), "Dot actual FK", fill=AMBER, font=font)
                    writer.write(np.asarray(canvas))
            _check_video(output, width, height, len(time[::2]))
            output.replace(source.with_suffix(".mp4"))
    finally:
        scene.renderer.close()
