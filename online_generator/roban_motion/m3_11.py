"""M3.11 逐阶段正确性、设备吞吐量和可复现在线实验。"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
from shutil import which
import subprocess
import sys
from time import perf_counter, process_time
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from .m3_7 import _write_table
from .m3_10 import distribution, load_configuration, make_solver
from .m310_online import _IndependentFrameCheck
from .m311_kinematics import BatchedKinematics, qinv, qlog, qmul
from .m311_online import BatchedOnlineGenerator, ReferenceFrame
from .m311_solver import BatchTarget, BatchedSQP, DT, Failure
from .reference import MotionReference
from .robot import RobanModel


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT/"configs/m3_11.yaml"


def setup():
    config = yaml.safe_load(CONFIG.read_text())
    old, shared, _ = load_configuration(PROJECT/"configs/m3_10.yaml")
    return config, old, make_solver(RobanModel(), shared, "C")


def generator(config, solver, batch, device, *, compact=False):
    return BatchedOnlineGenerator(solver, PROJECT/config["prior"], batch, device=device,
                                  future=config["future_frames"], protect=config["protected_frames"],
                                  refill=config["refill_frames"], lookahead=config["root_lookahead_frames"],
                                  compact=compact)


def check_cuda(device):
    """在附着设备前检查正在计算的进程，训练占用期间终止该实验。"""
    if torch.device(device).type != "cuda":
        return
    if not which("nvidia-smi"):
        raise RuntimeError("缺少 nvidia-smi，无法确认目标 GPU 的进程占用")
    index = torch.device(device).index or 0
    visibility = os.getenv("CUDA_VISIBLE_DEVICES")
    cards = visibility.split(",") if visibility is not None else None
    if cards is not None and (index >= len(cards) or not cards[index]):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 没有开放目标设备")
    card = str(index) if cards is None else cards[index]
    listed = subprocess.check_output(["nvidia-smi", "-i", str(card), "--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"], text=True).strip()
    if listed and listed != "[Not Supported]":
        raise RuntimeError("目标 GPU 正有计算进程，请待其退出后启动 M3.11：" + listed.replace("\n", ", "))
    if listed or not torch.cuda.is_available():
        raise RuntimeError("当前进程无法访问已确认空闲的 CUDA 设备")


def archive_frames(old, *, per_case=72):
    for name, entry in old["cases"].items():
        ref = MotionReference.load(PROJECT/"outputs/m3_10"/entry["directory"]/"reference.npz")
        d = ref.diagnostics
        events = np.rint(np.r_[d["step_lift_off_time"], d["step_touchdown_time"]]/DT).astype(int)
        ids = np.unique(np.r_[0, np.linspace(0, len(ref.time)-1, per_case, dtype=int),
                              events[::max(1, len(events)//20)]])
        yield name, ref, ids


def _recorded_configurations(solver, old, seed):
    rng = np.random.default_rng(seed)
    random = np.empty((128, 27))
    low, high = solver.tasks.robot.limits.T
    q = rng.uniform(low, high, (len(random), len(low)))
    q[:32] = low+.003*(high-low)
    q[32:64] = high-.003*(high-low)
    random[:, :3] = rng.uniform(-1., 1., (len(random), 3))
    random[:, 3:6] = rng.uniform((-np.pi, -.5, -.55), (np.pi, .5, .55), (len(random), 3))
    random[:, 6:] = q
    for case, ref, ids in archive_frames(old, per_case=35):
        yield case, ref.diagnostics["solver_joint_position"][ids]
    yield "joint_range", random


def validate_fk(device, old, solver, seed):
    rows = []
    for name, data in _recorded_configurations(solver, old, seed):
        expected_p, expected_q, expected_j = [], [], []
        for q in data:
            tasks = solver.tasks
            tasks._kinematics(q)
            p, r = tasks.data.xpos.copy(), tasks.data.xquat.copy()
            expected_p.append(p)
            expected_q.append(r)
            ev = tasks.evaluate(q, p[tasks.foot_bodies], r[tasks.foot_bodies], p[tasks.root_body], r[tasks.root_body])
            expected_j.append(ev.foot_jacobian.reshape(2, 6, 27))
        for dtype in (torch.float64, torch.float32):
            fk = BatchedKinematics(solver, device, dtype)
            q = fk.tensor(data)
            pose = fk.configuration(q)
            analytic = fk.jacobian(pose, q[:, fk.angles])
            # 对全部 27 列检查解析导数，角速度由世界系相对四元数有限差分。
            step = 2e-6 if dtype == torch.float64 else 2e-3
            eye = torch.eye(27, dtype=dtype, device=device)*step
            hi = fk.configuration((q[:, None]+eye).reshape(-1, 27))
            lo = fk.configuration((q[:, None]-eye).reshape(-1, 27))
            lin = ((hi.foot_link_position-lo.foot_link_position)/(2*step)).reshape(-1, 27, 2, 3)
            ang = (qlog(qmul(hi.foot_orientation, qinv(lo.foot_orientation)))/(2*step)).reshape(-1, 27, 2, 3)
            finite_j = torch.cat((lin, ang), -1).permute(0, 2, 3, 1)
            p_error = (pose.link_position-fk.tensor(expected_p)).norm(dim=-1).max().item()
            r_error = qlog(qmul(pose.link_orientation, qinv(fk.tensor(expected_q)))).norm(dim=-1).max().item()
            j_error = (fk.tensor(expected_j)-analytic).abs().max().item()
            fd_error = (analytic-finite_j).abs().max().item()
            if dtype == torch.float64:
                assert max(p_error, r_error, j_error) < 1e-11 and fd_error < 1e-8, (name, p_error, r_error, j_error, fd_error)
            else:
                assert max(p_error, r_error, j_error) < 2e-5 and fd_error < 8e-4, (name, p_error, r_error, j_error, fd_error)
            rows.append(dict(device=str(device), source=name, dtype=str(dtype), configurations=len(q),
                             link_error_m=p_error, link_error_rad=r_error, jacobian_error=j_error,
                             finite_difference_error=fd_error, fits_sqp_restoration=p_error <= 2e-12 and r_error <= 2e-11))
    return rows


def _sample_tasks(fk, ref, ids):
    d = ref.diagnostics
    q = d["solver_joint_position"]
    angles = Rotation.from_quat(d["root_prior_quaternion"], scalar_first=True).as_euler("ZYX")
    angles[:, 0] += 2*np.pi*np.round((q[:, 3]-angles[:, 0])/(2*np.pi))
    posture = np.column_stack((d["root_prior_position"], angles, d["posture_prior"]))
    p, o = (ids-1).clip(0), (ids-2).clip(0)
    foot_position = np.stack((d["left_target_position"], d["right_target_position"]), axis=1)
    foot_quaternion = np.stack((d["left_target_quaternion"], d["right_target_quaternion"]), axis=1)
    contacts = torch.as_tensor(np.column_stack((ref.left_contact, ref.right_contact)), device=fk.device)
    target = BatchTarget(fk.tensor(foot_position[ids]), fk.tensor(foot_quaternion[ids]), fk.tensor(posture[ids, :3]),
                         fk.tensor(d["root_prior_quaternion"][ids]), fk.tensor(posture[ids]),
                         fk.tensor((posture[ids]-posture[p])/DT),
                         fk.tensor((posture[ids]-2*posture[p]+posture[o])/DT**2), contacts[ids], contacts[ids].any(-1))
    age = fk.index(ids)
    return (fk.tensor(q[p]), target, fk.tensor(q[p]), fk.tensor(q[o]), age, age >= 0), fk.tensor(q[ids]), p


def validate_sqp(device, old, cpu):
    fk = BatchedKinematics(cpu, device)
    solver = BatchedSQP(fk, cpu)
    rows = []
    for name, ref, ids in archive_frames(old):
        args, expected, previous = _sample_tasks(fk, ref, ids)
        start = perf_counter()
        result = solver.solve_batch(*args)
        sync(device)
        elapsed = perf_counter()-start
        failures = Counter(int(x) for x in result.failure.tolist() if x)
        assert not failures, (name, failures, ids[~result.success.cpu().numpy()])
        error = (result.q-expected).abs()
        velocity_error = error[:, fk.motor]/DT
        target = args[1]
        expected_pose = fk.configuration(expected)
        _, _, root, *_ = solver._evaluate(expected, target, target.sole, jacobians=False)
        residual, weights, _ = solver._cost_model(expected, root, None, target, args[2], args[3], args[4])
        cost = .5*(weights*residual.square()).sum(-1)
        histogram = np.bincount(result.iterations.cpu().numpy())
        rows.append(dict(device=str(device), case=name, checked=len(ids), success=int(result.success.sum()),
                         foot_peak_m=result.foot_position_error.max().item(),
                         foot_peak_rad=result.foot_orientation_error.max().item(),
                         root_xyz_abs_m=error[:, fk.translate].max().item(),
                         root_angle_abs_rad=error[:, fk.angles].max().item(),
                         joint_abs_rad=error[:, fk.motor].max().item(), joint_speed_abs_rad_s=velocity_error.max().item(),
                         objective_abs=(result.objective-cost).abs().max().item(),
                         projected_gradient_max=result.projected_gradient[args[4] > 0].max().item(),
                         iterations_mean=result.iterations.double().mean().item(), wall_s=elapsed,
                         **{f"iterations_{i}": int(n) for i, n in enumerate(histogram)}))
    return rows


def pick_commands(fk, envs, case):
    choices = {
        "G1": ((.17, 1., 0.),),
        "G2": ((.14, 1., 0.), (.20, 1., 0.), (.17, 5/6, 0.), (.17, 10/9, 0.)),
        "G3": ((.17, 1., 0.), (.165, 1., .16), (.165, 1., -.16), (0., 1., .16), (-.14, 1., 0.), (0., 0., 0.))
    }
    table = fk.tensor(choices.get(case, choices["G3"]))
    return table[envs.remainder(len(table))]


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _event(g, rng, i, steps, case):
    if case == "G4" and i in tuple(int(steps*f) for f in (.21, .43, .68)):
        selected = g.envs[g.envs.remainder(2) == (i//2) % 2]
        commands = pick_commands(g.fk, selected+i, "G3")
        g.set_commands(selected, commands)
        start = perf_counter()
        g.ensure_future()
        sync(g.fk.device)
        return "replan", perf_counter()-start, len(selected)
    if case == "G5":
        events = {int(steps*.22): 1, int(steps*.42): max(1, g.batch//10),
                  int(steps*.61): max(1, g.batch//2), int(steps*.81): g.batch}
        if i in events:
            ids = g.fk.index(rng.choice(g.batch, events[i], replace=False))
            cmd = pick_commands(g.fk, ids+i, "G3")
            start = perf_counter()
            g.reset(ids, gait_commands=cmd)
            assert bool(g.ensure_future().all())
            sync(g.fk.device)
            return "reset", perf_counter()-start, len(ids)
    return None


def _check_capture(cpu, batch_capture):
    checker = _IndependentFrameCheck(cpu)
    count, errors, episode_checks = 0, 0, 0
    foot_error, drift, min_ground, phase_decrease = 0., 0., np.inf, 0
    last = None
    for record in batch_capture:
        values, foot, foot_q, posture, tick, episode = record
        root_p, root_q, _, _, q, qd, soles, quats, contacts, _, _, phase, _, good, com = values
        contact_slots = contacts.astype(bool)
        if last is not None:
            ptick, ep, pc, pp, pg = last
            same = episode == ep
            phase_decrease += int(np.sum(same & (phase < pg-1e-9)))
            episode_checks += int((~same).sum())
            assert np.all(tick[same] == ptick[same]+1) and np.all(tick[~same] == 0)
            support = contact_slots & pc & same[:, None]
            drift = max(drift, np.linalg.norm(soles-pp, axis=-1)[support].max(initial=0.))
        last = (tick, episode, contact_slots, soles, phase)
        foot_error = max(foot_error, np.linalg.norm(foot-soles, axis=-1).max())
        assert np.array_equal(q[:, cpu.optimizer.upper_mask], posture[:, 6:][:, cpu.optimizer.upper_mask])
        for j in range(len(tick)):
            pose = SimpleNamespace(root_position=root_p[j], root_quaternion=root_q[j], foot_quaternion=quats[j], com=com[j])
            planned = SimpleNamespace(position=foot[j], quaternion=foot_q[j],
                                      state=SimpleNamespace(contacts=contact_slots[j]))
            checked = checker.check(q[j], qd[j], pose, planned, soles[j])
            errors += int(not checked or not good[j])
            count += 1
            min_ground = min(min_ground, *(min(checker.collision.geom_min_z(geom, checker.data) for geom in gs)
                                           for gs in checker.collision.foot_geom_ids.values()))
    assert errors == phase_decrease == 0 and drift < 2e-6, (errors, phase_decrease, drift)
    return dict(independent_frames=count, failures=errors, contact_phase_decreases=phase_decrease,
                episode_changes=episode_checks, max_target_foot_error_m=foot_error, max_support_drift_m=drift,
                minimum_sole_m=min_ground)


def _bench_event(g, rng, i, case):
    if case != "W3" or i not in (4, 14):
        return None
    count = max(1, g.batch//10)
    ids = g.fk.index(rng.choice(g.batch, count, replace=False))
    old = g.request[ids]
    commands = g.fk.tensor([.17, 1., 0.]).expand(len(ids), 3)
    commands = torch.where((old == commands).all(-1)[:, None], g.fk.tensor([.165, 1., -.16]), commands)
    start = perf_counter()
    if i == 4:
        g.set_commands(ids, commands)
        label = "replan"
    else:
        g.reset(ids, gait_commands=commands)
        label = "reset"
    assert bool(g.ensure_future().all()), g.failure.tolist()
    sync(g.fk.device)
    return label, perf_counter()-start, len(ids)


def run_case(config, cpu, batch, device, case, steps, *, check=True, engine=None):
    rng = np.random.default_rng(config["seed"])
    g = engine
    prefill = None
    if g is None:
        g = generator(config, cpu, batch, device)
        command = pick_commands(g.fk, g.envs, case)
        g.reset(g.envs, gait_commands=command)
        begin = perf_counter()
        assert bool(g.ensure_future().all()), g.failure.tolist()
        sync(device)
        prefill = perf_counter()-begin
    timings, events, capture = [], [], []
    start_cpu = process_time()
    generated_before = g.metrics.clone()
    cuda = g.fk.device.type == "cuda"
    start = torch.cuda.Event(enable_timing=True) if cuda else None
    end = torch.cuda.Event(enable_timing=True) if cuda else None
    failures = 0
    start_wall = perf_counter()
    for i in range(steps):
        now = perf_counter()
        if cuda:
            start.record()
        event = _event(g, rng, i, steps, case) if check else _bench_event(g, rng, i, case)
        if event:
            events.append(event)
        info = g.provider.get_current(g.envs)
        if check:
            foot = g.feet_history.read(g.envs, info.tick)
            history = g.trajectory.read(g.envs, info.tick)
            capture.append((ReferenceFrame(*(v.cpu().numpy() for v in info.frame)),
                            foot.sole.cpu().numpy(), foot.sole_q.cpu().numpy(), history.posture.cpu().numpy(),
                            info.tick.cpu().numpy(), info.episode.cpu().numpy()))
        advanced = g.advance()
        if cuda:
            end.record()
            end.synchronize()
        failures += int((~advanced.valid).sum())
        timings.append((perf_counter()-now, start.elapsed_time(end) if cuda else np.nan))
        if failures or bool((g.failure != Failure.OK).any()):
            raise RuntimeError(f"{case} 帧 {i} {g.failure.tolist()} 起始节点 {g.failure_tick.tolist()} "
                               f"相位 {g.failure_phase.tolist()} 指令 {g.failure_commands.tolist()}")
    wall = perf_counter()-start_wall
    cpu_ratio = (process_time()-start_cpu)*100/wall
    timing = np.asarray(timings)
    used = steps*batch
    counter = (g.metrics-generated_before).sum(0).tolist()
    result = dict(device=str(device), case=case, batch=batch, controls=steps, prefill_s=prefill, wall_s=wall,
                  useful_fps=used/wall, solved_fps=counter[1]/wall, solved_nodes=counter[1], consumed_nodes=used,
                  mean_iterations=counter[2]/max(1, counter[0]), solve_success=counter[1]/max(1, counter[0]),
                  fallback_rate=0., replan_overwritten_nodes=counter[4], replan_environments=counter[5],
                  cpu_utilization_percent=cpu_ratio, bounded_ring_bytes=g.storage_bytes,
                  gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None,
                  **{f"wall_ms_{k}": v for k, v in distribution(1e3*timing[:, 0]).items()})
    if cuda:
        result.update({f"event_ms_{k}": v for k, v in distribution(timing[:, 1]).items()})
        card = str(torch.device(device).index or 0)
        if os.getenv("CUDA_VISIBLE_DEVICES") is not None:
            card = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[int(card)]
        used = subprocess.check_output(["nvidia-smi", "-i", card, "--query-gpu=utilization.gpu",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        result["device_utilization_at_end_percent"] = int(used) if used.isdigit() else None
    for label in ("reset", "replan"):
        data = [ms*1e3 for kind, ms, _ in events if kind == label]
        result.update({f"{label}_ms_{k}": v for k, v in distribution(data).items()})
    if check:
        result.update(_check_capture(cpu, capture))
    return result


def fk_benchmark(config, cpu, device, sizes):
    rows = []
    cuda = torch.device(device).type == "cuda"
    for dtype in (torch.float32, torch.float64):
        fk = BatchedKinematics(cpu, device, dtype)
        for size in sizes:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            host = torch.zeros((size, 27), dtype=dtype, pin_memory=cuda)
            q = host.to(device)
            for rep in range(config["repeats"]):
                for name in ("H2D", "FK", "Jacobian", "FK+Jacobian"):
                    static = fk.configuration(q)
                    angles = q[:, fk.angles]
                    def compute():
                        if name == "H2D":
                            q.copy_(host, non_blocking=cuda)
                        elif name == "FK":
                            fk.configuration(q)
                        elif name == "Jacobian":
                            fk.jacobian(static, angles)
                        else:
                            fk.jacobian(fk.configuration(q), angles)
                    for _ in range(3):
                        compute()
                    sync(device)
                    latency, wall_latency, launch = [], [], []
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if cuda else None
                    for _ in range(12):
                        t = perf_counter()
                        if events:
                            events[0].record()
                        compute()
                        launch.append(1e3*(perf_counter()-t))
                        if events:
                            events[1].record()
                            events[1].synchronize()
                            latency.append(events[0].elapsed_time(events[1]))
                        wall_latency.append(1e3*(perf_counter()-t))
                    wall = distribution(wall_latency)
                    rows.append(dict(device=str(device), dtype=str(dtype), batch=size, repeat=rep+1, operation=name,
                                     fps=size*1e3/wall["mean"], transfer_bytes=host.nbytes if cuda and name=="H2D" else 0,
                                     host_dispatch_ms=np.mean(launch), sync_calls=len(latency),
                                     gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None,
                                     **{f"wall_ms_{k}": v for k, v in wall.items()},
                                     **{f"cuda_ms_{k}":v for k, v in distribution(latency).items()}))
    return rows


def cpu_fk_benchmark(config, cpu, sizes):
    rows = []
    tasks = cpu.tasks
    q = np.zeros(27)
    p, r = np.zeros((2, 3)), np.broadcast_to([1., 0., 0., 0.], (2, 4))
    root, quat = q[:3].copy(), r[0]
    lin, angular = np.empty((2, 3, 27))
    foot = np.empty((2, 6, 27))

    def only_feet():
        angles, rotation = tasks._kinematics(q)
        mapping = tasks._velocity_mapping(angles, rotation)
        for side, body in enumerate(tasks.foot_bodies):
            mujoco.mj_jacBody(tasks.model, tasks.data, lin, angular, body)
            foot[side, :3] = lin @ mapping
            foot[side, 3:] = angular @ mapping

    def whole_task():
        tasks.evaluate(q, p, r, root, quat)

    for size in sizes:
        for rep in range(config["repeats"]):
            for name, measure in (("cpu_mjcf_feet", only_feet), ("cpu_m310_mujoco", whole_task)):
                latency = []
                for _ in range(6):
                    start = perf_counter()
                    for _ in range(size):
                        q[0] = -q[0]+.01
                        measure()
                    latency.append((perf_counter()-start)*1e3)
                wall = distribution(latency)
                rows.append(dict(device=name, dtype=str(torch.float64), batch=size, repeat=rep+1,
                                 operation="FK+Jacobian", fps=size*1e3/wall["mean"],
                                 **{f"wall_ms_{k}":v for k, v in wall.items()}))
    return rows


def profile_solver(old, cpu, device, output):
    """在同姿态任务中记录算子分布及 CUDA Graph 的实测可用性。"""
    from torch.profiler import ProfilerActivity, profile, record_function

    fk = BatchedKinematics(cpu, device)
    solver = BatchedSQP(fk, cpu)
    _, ref, ids = next(archive_frames(old))
    args, _, _ = _sample_tasks(fk, ref, ids[-16:])
    solver.solve_batch(*args)
    sync(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as traces:
        with record_function("m311.sqp"):
            result = solver.solve_batch(*args)
            sync(device)
    if not bool(result.success.all()):
        raise RuntimeError("性能剖析所用的 SQP 状态未通过约束")
    events = traces.key_averages()
    ranked = sorted(events, key=lambda item: item.self_cpu_time_total, reverse=True)
    selected = [row for row in events if row.key.startswith(("cuda", "m311."))]
    known = {row.key for row in selected}
    selected += [row for row in ranked[:15] if row.key not in known]
    _write_table(output/"benchmarks"/"cuda_profile.csv",
                 [dict(operation=e.key, calls=e.count, cpu_self_ms=e.self_cpu_time_total/1e3,
                       cpu_inclusive_ms=e.cpu_time_total/1e3, cuda_self_ms=e.self_device_time_total/1e3,
                       cuda_inclusive_ms=e.device_time_total/1e3) for e in selected])

    x = args[0].clone()
    def fk_jac():
        return fk.jacobian(fk.configuration(x), x[:, fk.angles])

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            fk_jac()
    torch.cuda.current_stream(device).wait_stream(stream)
    baseline = fk_jac()
    graph = torch.cuda.CUDAGraph()
    start = perf_counter()
    with torch.cuda.graph(graph):
        captured = fk_jac()
    sync(device)
    capture_s = perf_counter()-start
    graph.replay()
    torch.testing.assert_close(captured, baseline, atol=1e-13, rtol=0.)
    x[:, fk.angles[0]] += .08
    graph.replay()
    torch.testing.assert_close(captured, fk_jac(), atol=1e-13, rtol=0.)
    assert not torch.equal(captured, baseline)
    rows = []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for mode, run in (("eager", fk_jac), ("cuda_graph", graph.replay)):
        ms = []
        for _ in range(30):
            ev0.record()
            run()
            ev1.record()
            ev1.synchronize()
            ms.append(ev0.elapsed_time(ev1))
        rows.append(dict(mode=mode, batch=len(x), capture_s=capture_s if mode=="cuda_graph" else None,
                         **{f"ms_{k}":v for k, v in distribution(ms).items()}))
    _write_table(output/"benchmarks"/"cuda_graph.csv", rows)


def profile_refill(config, cpu, device, output):
    """用三个预热后的常规补帧窗口统计模块占比。"""
    g = generator(config, cpu, 16, device)
    g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, "G3"))
    assert bool(g.ensure_future().all())
    marks = []

    def instrument(obj, method, label):
        operation = getattr(obj, method)

        def measure(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start = perf_counter()
            begin.record()
            result = operation(*args, **kwargs)
            end.record()
            marks.append((label, begin, end, perf_counter()-start))
            return result
        setattr(obj, method, measure)

    for obj, method, label in (
        (g.gait, "advance", "gait_and_feet"), (g.root, "plan", "local_root_and_prior"),
        (g.solver, "solve_batch", "sqp_with_validation"), (g.solver.geometry, "clearance", "geometry_inside_sqp"),
        (g.ring, "write", "reference_publish"),
    ):
        instrument(obj, method, label)
    rows = []
    for repeat in range(1, config["repeats"]+1):
        for _ in range(g.refill):
            assert bool(g.advance(refill=False).valid.all())
        marks.clear()
        start = perf_counter()
        assert bool(g.ensure_future().all())
        sync(device)
        wall = perf_counter()-start
        for label in dict.fromkeys(mark[0] for mark in marks):
            group = [(begin.elapsed_time(end), delay*1e3) for key, begin, end, delay in marks if key == label]
            rows.append(dict(repeat=repeat, module=label, calls=len(group),
                             cuda_interval_ms=sum(a for a, _ in group), cpu_interval_ms=sum(b for _, b in group),
                             refill_wall_ms=wall*1e3, cpu_fraction=sum(b for _, b in group)/(wall*1e3)))
    _write_table(output/"benchmarks"/"cuda_refill_modules.csv", rows)


def audit_large_batches(config, cpu, device, output, sizes):
    """分层抽取实际大 Batch 发布的整段缓冲，用原 MuJoCo 逐帧复核。"""
    rng = np.random.default_rng(config["seed"])
    rows = []
    for count in sizes:
        g = generator(config, cpu, count, device)
        g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, "G3"))
        started = perf_counter()
        assert bool(g.ensure_future().all()), g.failure.tolist()
        sync(device)
        fill = perf_counter()-started
        envs = np.arange(count)
        selected = [rng.choice(envs[envs % 6 == i], min(4, int((envs % 6 == i).sum())), replace=False)
                    for i in range(6)]
        ids = g.fk.index(np.concatenate(selected))
        capture = []
        for tick in range(g.future+1):
            logical = torch.full_like(ids, tick)
            ref = g.provider.get_current(ids, logical)
            assert bool(ref.valid.all())
            foot = g.feet_history.read(ids, logical)
            posture = g.trajectory.read(ids, logical).posture
            capture.append((ReferenceFrame(*(value.cpu().numpy() for value in ref.frame)),
                            foot.sole.cpu().numpy(), foot.sole_q.cpu().numpy(), posture.cpu().numpy(),
                            ref.tick.cpu().numpy(), ref.episode.cpu().numpy()))
        started = perf_counter()
        result = _check_capture(cpu, capture)
        rows.append(dict(batch=count, sampled_envs=len(ids), prefilling_s=fill,
                         independent_cpu_s=perf_counter()-started, **result))
        _write_table(output/"validation"/"cuda_large_sample.csv", rows)
        print(rows[-1], flush=True)


def benchmark(config, old, cpu, device, output, sizes):
    _write_table(output/"benchmarks"/"fk_jacobian.csv", fk_benchmark(config, cpu, device, sizes))
    print("CUDA FK/Jacobian 矩阵完成", flush=True)
    profile_solver(old, cpu, device, output)
    profile_refill(config, cpu, device, output)
    print("CUDA SQP 算子剖析完成", flush=True)
    rows = []
    for size in sizes:
        for workload, case in (("W1", "G1"), ("W2", "G3"), ("W3", "W3")):
            try:
                torch.cuda.reset_peak_memory_stats(device)
                g = generator(config, cpu, size, device)
                g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, case))
                start = perf_counter()
                assert bool(g.ensure_future().all()), g.failure.tolist()
                prefill = perf_counter()-start
                run_case(config, cpu, size, device, "warmup", 10, check=False, engine=g)
                for rep in range(config["repeats"]):
                    torch.cuda.reset_peak_memory_stats(device)
                    record = run_case(config, cpu, size, device, case, 30, check=False, engine=g)
                    record["prefill_s"] = prefill
                    rows.append(dict(workload=workload, repeat=rep+1, outcome="complete", **record))
                    _write_table(output/"benchmarks"/"cuda_generator.csv", rows)
                    print(workload, size, rep+1, round(record["useful_fps"], 2), flush=True)
            except torch.OutOfMemoryError:
                rows.append(dict(workload=workload, repeat=0, outcome="out_of_memory", batch=size))
                _write_table(output/"benchmarks"/"cuda_generator.csv", rows)
                return


def compare_compaction(config, cpu, device, output, batch):
    runners, rows = [], []
    for mode in ("fixed", "compact"):
        g = generator(config, cpu, batch, device, compact=mode=="compact")
        g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, "G3"))
        assert bool(g.ensure_future().all())
        run_case(config, cpu, batch, device, "warmup", 10, check=False, engine=g)
        runners.append((mode, g))
    for repeat in range(config["repeats"]):
        for mode, g in runners:
            rows.append(dict(mode=mode, repeat=repeat+1,
                             **run_case(config, cpu, batch, device, "W3", 20, check=False, engine=g)))
            print(mode, repeat+1, rows[-1]["useful_fps"], flush=True)
    reference = [g.provider.get_current(g.envs) for _, g in runners]
    for first, second in zip(reference[0].frame, reference[1].frame, strict=True):
        torch.testing.assert_close(first, second, rtol=0., atol=2e-10)
    _write_table(output/"benchmarks"/f"{torch.device(device).type}_compaction.csv", rows)


def render_in_software_process():
    # 在 MuJoCo 导入之前绑定软件 OpenGL 后端。
    environment = os.environ | dict(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
                                    LIBGL_ALWAYS_SOFTWARE="1", CUDA_VISIBLE_DEVICES="")
    environment.setdefault("LP_NUM_THREADS", "1")
    subprocess.run([sys.executable, "-m", "roban_motion.m3_11", "--stage", "render"],
                   env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage", choices=("numeric", "online", "benchmark", "profile", "scale-audit",
                                           "cpu-benchmark", "compaction", "gpu-all", "capture", "render", "figures"),
                        default="numeric")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=210)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--case", nargs="+", choices=tuple(f"G{i}" for i in range(1, 6)))
    args = parser.parse_args()
    if args.stage == "render" and (os.getenv("MUJOCO_GL"), os.getenv("PYOPENGL_PLATFORM")) != ("osmesa", "osmesa"):
        render_in_software_process()
        return
    config, old, cpu = setup()
    device, output = torch.device(args.device), PROJECT/config["output"]
    torch.set_num_threads(1)
    if args.stage in ("benchmark", "profile", "scale-audit", "gpu-all", "capture") and device.type != "cuda":
        parser.error("指定 --device cuda:0 运行 CUDA 性能或 GPU 异构视频")
    check_cuda(device)
    label = device.type
    if args.stage in ("numeric", "gpu-all"):
        fk = validate_fk(device, old, cpu, config["seed"])
        _write_table(output/"validation"/f"{label}_kinematics.csv", fk)
        sqp = validate_sqp(device, old, cpu)
        _write_table(output/"validation"/f"{label}_sqp.csv", sqp)
        print(f"{label} FK {sum(r['configurations'] for r in fk)//2} 个状态，SQP {sum(r['success'] for r in sqp)} 帧", flush=True)
    if args.stage in ("online", "gpu-all"):
        rows = []
        for case in args.case or tuple(f"G{i}" for i in range(1, 6)):
            row = run_case(config, cpu, args.batch, device, case, args.steps)
            rows.append(row)
            _write_table(output/"validation"/f"{label}_online.csv", rows)
            print(case, row, flush=True)
    if args.stage in ("benchmark", "gpu-all"):
        benchmark(config, old, cpu, device, output, args.sizes or config["batch_sizes"])
    if args.stage == "profile":
        profile_solver(old, cpu, device, output)
        profile_refill(config, cpu, device, output)
    if args.stage in ("scale-audit", "gpu-all"):
        audit_large_batches(config, cpu, device, output, args.sizes or [256, 4096])
    if args.stage == "cpu-benchmark":
        sizes = args.sizes or config["batch_sizes"]
        table = fk_benchmark(config, cpu, torch.device("cpu"), sizes)+cpu_fk_benchmark(config, cpu, sizes)
        _write_table(output/"benchmarks"/"cpu_fk_jacobian.csv", table)
    if args.stage == "compaction":
        compare_compaction(config, cpu, device, output, args.batch)
    if args.stage in ("capture", "gpu-all"):
        from .m311_media import capture_cuda

        print(capture_cuda(config, cpu, device, output))
    if args.stage == "render":
        from .m311_media import render_capture

        print(render_capture(cpu, output))
    if args.stage == "gpu-all":
        render_in_software_process()
    if args.stage in ("figures", "gpu-all"):
        from .m311_media import plot_results

        plot_results(output)


if __name__ == "__main__":
    main()
