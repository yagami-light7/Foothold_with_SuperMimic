"""对照同一批次求解任务、实际滚动吞吐和设备工作量。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
import yaml

from .m3_11 import PROJECT, _bench_event, _sample_tasks, pick_commands, sync
from .m3_7 import _write_table
from .m311_kinematics import BatchedKinematics, qinv, qlog, qmul
from .m311_online import BatchedOnlineGenerator
from .m311_solver import BatchedSQP, Failure
from .m312_audit import IndependentFK, PRECISIONS, archived, metrics
from .m312_ik import HybridIK, IKSettings
from .m312_online import FastOnlineGenerator, install_backend


def configuration():
    return yaml.safe_load((PROJECT/"configs/m3_12.yaml").read_text())


def settings(config):
    position, orientation = PRECISIONS[config["ik"]["precision"]]
    if position > config["position_limit_m"] or orientation > config["orientation_limit_rad"]:
        raise ValueError("迭代阈值须符合参考验收上限")
    return IKSettings(iterations=config["ik"]["iterations"], position_m=position, orientation_rad=orientation)


def local_limits(config):
    cfg = config["ik"]
    return tuple(cap if i < cfg["local_root_dofs"] else 0. for i, cap in enumerate(cfg["local_root_caps"]))


def online(config, cpu, batch, device, *, backend="torch", schedule="optimized"):
    c = config["online"]
    options = dict(device=device, future=c["future_frames"], protect=c["protected_frames"], refill=c["refill_frames"])
    prior = PROJECT/config["prior"]
    if backend == "original":
        return BatchedOnlineGenerator(cpu, prior, batch, **options)
    return FastOnlineGenerator(cpu, prior, batch, **options, settings=settings(config), backend=backend,
                               local_limits=local_limits(config), sparse=schedule != "dense",
                               lazy=schedule == "optimized", cache_goals=schedule == "optimized")


def backend_for(mode, config, cpu, fk, batch, *, local=True):
    if mode == "original":
        return BatchedSQP(fk, cpu)
    if mode in ("curobo", "curobo_seed"):
        from .m312_curobo import CuRoboIK
        return CuRoboIK(fk, cpu, batch, settings=settings(config), variant="optimizer" if mode == "curobo" else "seed")
    solver = HybridIK(fk, cpu, settings=settings(config),
                      local_limits=local_limits(config) if local else (), fallback=local)
    install_backend(solver, mode)
    return solver


def _stats(device, stage, loops=3):
    cuda = torch.device(device).type == "cuda"
    start = torch.cuda.Event(enable_timing=True) if cuda else None
    end = torch.cuda.Event(enable_timing=True) if cuda else None
    wall, event, result = [], [], None
    for _ in range(loops):
        begin = perf_counter()
        if cuda:
            start.record()
        result = stage()
        if cuda:
            end.record()
            end.synchronize()
            event.append(start.elapsed_time(end))
        wall.append(1e3*(perf_counter()-begin))
    return result, wall, event


@torch.no_grad()
def local_ablation(config, old, cpu, path):
    fk = BatchedKinematics(cpu)
    cap = config["ik"]["local_root_caps"]
    modes = {"Z": (0, 0, cap[2], 0, 0, 0), "XYZ": (*cap[:3], 0, 0, 0),
             "XYZ_RP": (*cap[:3], 0, *cap[4:]), "XYZ_RPY": cap}
    fixed = HybridIK(fk, cpu, settings=settings(config), fallback=False)
    variants = {name: HybridIK(fk, cpu, settings=fixed.settings, local_limits=lim, fallback=name == "XYZ_RPY",
                               original=fixed.original) for name, lim in modes.items()}
    rows = []
    checker = IndependentFK(cpu)
    for case, ref in archived(old):
        data = {name: dict(n=0, recovery=0, use_sqp=0, final=0, times=[], shift=[], residual=[])
                for name in modes}
        for ids in np.array_split(np.arange(len(ref.time)), (len(ref.time)+511)//512):
            args, _, last = _sample_tasks(fk, ref, ids)
            prev = fk.configuration(args[2]).foot_position
            contacts = fk.index(np.column_stack((ref.left_contact[last], ref.right_contact[last]))).bool()
            fast = fixed.solve_batch(*args, previous_sole=prev, previous_contacts=contacts)
            miss = (~fast.success).nonzero(as_tuple=True)[0]
            if not len(miss):
                continue
            sub = tuple(fixed._target(a, miss) if i == 1 else a[miss] for i, a in enumerate(args))
            for name, test in variants.items():
                t = perf_counter()
                ans = test.solve_batch(*sub, previous_sole=prev[miss], previous_contacts=contacts[miss])
                records = data[name]
                records["times"].append((perf_counter()-t)*1e3)
                records["n"] += len(miss)
                records["recovery"] += int(ans.local_success.sum())
                records["use_sqp"] += int(ans.fallback_mask.sum())
                records["final"] += int(ans.success.sum())
                correct = ans.local_success
                if bool(correct.any()):
                    target = sub[1]
                    args_fk = (ans.joint_position, ans.root_position, ans.root_orientation, target.sole, target.sole_q)
                    _, _, ep, er, z, coll = checker.measure(*(a[correct].numpy() for a in args_fk))
                    assert ep.max() <= 1e-4 and er.max() <= 1e-3 and z.min() >= -.001 and coll.max() <= 1e-4
                    records["shift"].extend((ans.root_position[correct]-target.root[correct]).norm(dim=-1).tolist())
                    records["residual"].extend(ep.max(-1))
        for name, records in data.items():
            rows.append(dict(case=case, frames=len(ref.time), corrected_dofs=name, need=records["n"],
                             local_recovered=records["recovery"], sqp_invoked=records["use_sqp"],
                             final_recovered=records["final"], **metrics("failed_batch_millis", records["times"]),
                             **metrics("local_root_shift_m", records["shift"]), **metrics("foot_m", records["residual"])))
        print(case, [(r["corrected_dofs"], r["need"], r["local_recovered"], r["final_recovered"])
                     for r in rows[-len(modes):]], flush=True)
    _write_table(path, rows)


@torch.no_grad()
def world_precision(config, old, cpu, path):
    _, ref = next(archived(old))
    fk = BatchedKinematics(cpu)
    engine = HybridIK(fk, cpu, settings=settings(config), fallback=False)
    ids = np.arange(50, 500, 7)
    args, _, _ = _sample_tasks(fk, ref, ids)
    baseline = engine.solve_batch(*args)
    checker = IndependentFK(cpu)
    rows = []
    for location in (0., 100., 1000., 10000., 100000., 1000000.):
        offset = fk.tensor([location, -location*.7, 0.])
        args, _, _ = _sample_tasks(fk, ref, ids)
        guess, target, prev, older, age, on = args
        target.sole += offset
        target.root += offset
        for q in (guess, prev, older, target.posture):
            q[:, fk.translate] += offset
        for mode, dtype in (("mixed", torch.float64), ("fp32_world", torch.float32)):
            engine.settings = replace(engine.settings, world_dtype=dtype)
            answer = engine.solve_batch(*args)
            _, _, pe, re, _, _ = checker.measure(answer.joint_position.numpy(), answer.root_position.numpy(),
                                                  answer.root_orientation.numpy(), target.sole.numpy(),
                                                  target.sole_q.numpy(), geometry=False)
            rows.append(dict(offset_m=location, numerical=mode, frames=len(ids),
                             passes=int(((pe.max(-1) <= 1e-4) & (re.max(-1) <= 1e-3)).sum()),
                             joint_change_max_rad=float((answer.joint_position-baseline.joint_position).abs().max()),
                             **metrics("foot_m", pe.max(-1)), **metrics("foot_rad", re.max(-1))))
    _write_table(path, rows)


@torch.no_grad()
def solver_matrix(config, old, cpu, device, output, sizes, modes):
    data = dict(archived(old))
    fk, rows, checker = BatchedKinematics(cpu, device), [], IndependentFK(cpu)
    first = next(iter(data.values()))
    cuda = fk.device.type == "cuda"
    for b in sizes:
        ids = np.random.default_rng(config["seed"]).integers(1, len(first.time), b)
        args, expected, prev_i = _sample_tasks(fk, first, ids)
        target = args[1]
        stance = fk.index(np.column_stack((first.left_contact[prev_i], first.right_contact[prev_i]))).bool()
        previous_sole = fk.configuration(args[2]).foot_position
        kwargs = dict(previous_sole=previous_sole, previous_contacts=stance)
        for mode in modes:
            started = perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            solver = None
            try:
                solver = backend_for(mode, config, cpu, fk, b, local=False)
                init_s = perf_counter()-started
                start = perf_counter()
                for _ in range(2):
                    solver.solve_batch(*args, **kwargs)
                sync(device)
                warm_s = perf_counter()-start
                result, wall, event = _stats(device, lambda: solver.solve_batch(*args, **kwargs), config["repeats"])
                graph = getattr(solver, "fast_stage", None)
                q = result.q
                pose = result.pose
                positions = pose.link_position[:, fk.base]
                rotations = pose.link_orientation[:, fk.base]
                _, _, p, r, z, coll = checker.measure(q[:, fk.motor].cpu().numpy(), positions.cpu().numpy(),
                                                       rotations.cpu().numpy(), target.sole.cpu().numpy(),
                                                       target.sole_q.cpu().numpy())
                physical = (p.max(-1) <= config["position_limit_m"]) & (r.max(-1) <= config["orientation_limit_rad"])
                physical &= (z >= -.001) & (coll <= checker.collision.penetration_tolerance)
                physical &= result.box_error.cpu().numpy() <= 1e-7
                valid = int(np.sum(physical & result.success.cpu().numpy()))
                native_fk = {}
                iterations = float(result.iterations.double().mean())
                if hasattr(solver, "compare_fk"):
                    p1, r1, p2, r2 = solver.compare_fk(expected)
                    native_fk = dict(model_fk_m=float((p1-p2).norm(dim=-1).max()),
                                     model_fk_rad=float(qlog(qmul(r1.double(), qinv(r2))).norm(dim=-1).max()),
                                     native_success=int(solver.internal_success.sum()), native_batch=solver.native_batch)
                    iterations = None
                rows.append(dict(device=str(device), solver=mode, batch=b, success=valid, outcome="complete", initialization_s=init_s,
                                 warmup_s=warm_s, graph_capture_s=getattr(graph, "capture_s", None),
                                 gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None,
                                 valid_fps=valid/(np.median(wall)*.001), mean_iterations=iterations,
                                 **metrics("wall_ms", wall), **metrics("cuda_ms", event), **metrics("foot_m", p.max(-1)),
                                 **metrics("foot_rad", r.max(-1)), **native_fk))
                print(mode, b, valid, round(rows[-1]["valid_fps"], 1), flush=True)
            except torch.OutOfMemoryError:
                rows.append(dict(device=str(device), solver=mode, batch=b, outcome="out_of_memory"))
                print(mode, b, "GPU 显存不足", flush=True)
            finally:
                if hasattr(solver, "close"):
                    solver.close()
                del solver
                if cuda:
                    torch.cuda.empty_cache()
            _write_table(output, rows)


@torch.no_grad()
def generator_matrix(config, cpu, device, path, sizes, *, backend, schedule="optimized", workloads=("W1", "W2", "W3")):
    rows = []
    service = config["online"]["bptt_future_frames"]
    cuda = torch.device(device).type == "cuda"
    for b in sizes:
        for name in workloads:
            command = {"W1": "G1", "W2": "G3", "W3": "G3"}[name]
            started = perf_counter()
            g = online(config, cpu, b, device, backend=backend, schedule=schedule)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            sync(device)
            init = perf_counter()-started
            g.reset(g.envs, gait_commands=pick_commands(g.fk, g.envs, command))
            started = perf_counter()
            if not bool(g.ensure_future(service).all()):
                raise RuntimeError(f"首窗失败 {g.failure.tolist()}")
            sync(device)
            prefill = perf_counter()-started
            for _ in range(10):
                g.advance()
            sync(device)
            for repeat in range(1, config["repeats"]+1):
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                rng = np.random.default_rng(config["seed"])
                prior = g.metrics.clone()
                account = g.accounting.clone() if hasattr(g, "accounting") else None
                level = g.solver.level_counts.clone() if hasattr(g.solver, "level_counts") else None
                graph = getattr(g, "graph", None)
                capture = graph.capture_s if graph else 0.
                timings, events = [], []
                begin = perf_counter()
                for i in range(30):
                    wall = perf_counter()
                    ev0 = torch.cuda.Event(enable_timing=True) if cuda else None
                    ev1 = torch.cuda.Event(enable_timing=True) if cuda else None
                    if cuda:
                        ev0.record()
                    event = _bench_event(g, rng, i, name)
                    if event is not None:
                        events.append(event)
                    g.provider.get_current(g.envs)
                    advancing = g.advance()
                    if cuda:
                        ev1.record()
                        ev1.synchronize()
                    if not bool(advancing.valid.all()) or bool((g.failure != Failure.OK).any()):
                        raise RuntimeError(f"{name} B{b} 帧 {i} 无有效参考: {g.failure_tick.tolist()}")
                    timings.append(((perf_counter()-wall)*1e3, ev0.elapsed_time(ev1) if cuda else np.nan))
                elapsed = perf_counter()-begin
                a, valid, it, failed, overwritten, rep = (g.metrics-prior).sum(0).tolist()
                timing = np.asarray(timings)
                row = dict(device=str(device), workload=name, backend=backend, schedule=schedule, batch=b, repeat=repeat,
                           initialize_s=init, prefill_s=prefill, wall_s=elapsed, controls=30, consumed=b*30,
                           published=valid, attempted=a, failures=failed, invalidated_by_replan=overwritten,
                           replanned_envs=rep, mean_iterations=it/max(a, 1), generated_fps=valid/elapsed,
                           useful_fps=b*30/elapsed, graph_capture_s=graph.capture_s-capture if graph else 0.,
                           ring_mib=g.storage_bytes/2**20,
                           gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None,
                           **metrics("control_wall_ms", timing[:, 0]),
                           **metrics("control_cuda_ms", timing[:, 1] if cuda else []))
                for label in ("reset", "replan"):
                    row.update(metrics(label+"_ms", [s*1e3 for tag, s, _ in events if tag == label]))
                if account is not None:
                    fields = ("invalidated_by_reset", "reset_envs", "auxiliary_slots", "solver_slots",
                              "planning_nodes_computed", "planning_nodes_reused")
                    row.update(zip(fields, (g.accounting-account).tolist(), strict=True))
                if level is not None:
                    fields = ("solver_calls", "fixed_success", "local_success", "sqp_fallback", "solver_success")
                    row.update(zip(fields, (g.solver.level_counts-level).tolist(), strict=True))
                if cuda:
                    utilization = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                                           "--format=csv,noheader,nounits"], text=True).splitlines()
                    row["gpu_utilization_at_end_percent"] = int(utilization[0]) if utilization[0].isdigit() else None
                rows.append(row)
                _write_table(Path(path), rows)
                print(name, b, repeat, round(row["useful_fps"], 2), flush=True)


@torch.no_grad()
def profile(config, old, cpu, device, output, batch):
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as trace
    from torch.profiler import record_function

    _, ref = next(archived(old))
    fk, rows = BatchedKinematics(cpu, device), []
    ids = np.random.default_rng(config["seed"]).integers(300, 1000, batch)
    args, _, _ = _sample_tasks(fk, ref, ids)
    for mode in ("original", "torch", "graph", "warp_graph", "warp_fused"):
        solver = backend_for(mode, config, cpu, fk, batch, local=False)
        assert bool(solver.solve_batch(*args).success.all())
        sync(device)
        with trace(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as traces:
            with record_function("solver"):
                answer = solver.solve_batch(*args)
                sync(device)
        assert bool(answer.success.all())
        events = traces.key_averages()
        for event in events:
            label = event.key
            if not label.startswith(("cuda", "m312", "m311", "solver")):
                continue
            rows.append(dict(solver=mode, batch=batch, operation=label, calls=event.count,
                             cpu_ms=event.cpu_time_total/1e3, cuda_ms=event.device_time_total/1e3))
        _write_table(output, rows)
