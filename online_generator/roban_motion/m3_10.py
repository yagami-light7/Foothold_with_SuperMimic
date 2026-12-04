"""M3.10 固定先验基线、在线墙钟运行与验收入口。"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import resource
import tracemalloc
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import yaml

from .m3_4 import _atomic_npz
from .m3_7 import _write_table
from .m3_9 import _whole_body
from .m39_gait import plan_continuous_feet
from .m39_root import continuous_root_guide
from .m310_prior import fixed_prior
from .optimization.m36_solver import M36Solver, UpperBodySettings
from .optimization.whole_body_optimizer import ObjectiveWeights, OptimizerSettings
from .robot import RobanModel


CONFIG = Path("configs/m3_10.yaml")
DT = .02


def load_configuration(path=CONFIG):
    cfg = yaml.safe_load(Path(path).read_text())
    shared = yaml.safe_load(Path(cfg["shared_config"]).read_text())
    offline = yaml.safe_load(Path(cfg["offline_config"]).read_text())
    return cfg, shared, offline


def setup(cfg, shared):
    robot = RobanModel()
    prior = fixed_prior(robot, Path(shared["library"]), source=cfg["source_clip"], standing=cfg["standing_clip"])
    return robot, prior


def make_solver(robot, shared, variant="B"):
    if variant == "B":
        cls = M36Solver
    else:
        from .m310_solver import FastWholeBodySolver

        cls = FastWholeBodySolver
    settings = OptimizerSettings(**yaml.safe_load(Path(shared["solver_config"]).read_text())["settings"])
    return cls(robot, settings=settings, weights=ObjectiveWeights(**shared["weights"]),
               upper=UpperBodySettings(mode="preserve", **shared["upper"]),
               **({} if variant == "B" else {"profile": variant}))


def safe_output(path):
    output = Path(path)
    root = output.resolve()
    old = [p.resolve() for p in Path("outputs").iterdir() if p.name != "m3_10"]
    if any(p == root or p in root.parents for p in old):
        raise ValueError("M3.10 只能写入与历史参考分离的目录")
    return output


def distribution(values):
    samples = np.asarray(values, dtype=float)
    if not len(samples):
        return dict(count=0, mean=None, p50=None, p95=None, p99=None, max=None)
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    return dict(count=len(samples), mean=float(samples.mean()), p50=float(p50),
                p95=float(p95), p99=float(p99), max=float(samples.max()))


def _offline_case(solver, prior, cfg, scenario, duration=None):
    s = prior.standing
    started = perf_counter()
    foot = plan_continuous_feet(
        solver.tasks.robot, duration or scenario["duration_s"], scenario["commands"],
        s["root_position"], s["root_quaternion"], s["foot_position"], s["foot_quaternion"],
        step_width_m=cfg["steps"]["width_m"], swing_height=cfg["steps"]["swing_height_m"],
        landing_clearance_m=cfg["steps"]["clearance_m"], initial_prepare_s=cfg["steps"]["prepare_s"],
    )
    t1 = perf_counter()
    style = prior.sample(foot["time"], foot["events"], step_kind=foot["step_kind"],
                         step_start_frame=foot["step_start_frame"])
    t2 = perf_counter()
    guide = continuous_root_guide(foot, style, s, solver, .75)
    t3 = perf_counter()
    ref = _whole_body(solver, foot, style, guide, s, scenario["directory"], prior.source_clip)
    finished = perf_counter()
    times = dict(
        generation_s=finished-started, phase_s=foot["timing_gait_s"], footstep_s=foot["timing_footstep_s"],
        foot_trajectory_s=foot["timing_foot_trajectory_s"], prior_query_s=t2-t1, root_s=t3-t2,
        sqp_s=ref.metadata["timing_sqp_s"], independent_fk_and_data_s=finished-t3-ref.metadata["timing_sqp_s"],
    )
    return ref, times


def _save_reference(path, ref):
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_npz(path, lambda staged: ref.save(staged, allow_failures=True))


def write_prior(output, prior):
    path = output/"fixed_prior"/"periodic_prior.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_npz(path, lambda staged: np.savez_compressed(staged, **prior.archive(),
                                                       spline_coefficients=prior.spline.c,
                                                       derivative_coefficients=prior.spline.derivative().c))


def _profile_offline(output, solver, prior, cfg, entry):
    profile = cProfile.Profile()
    profile.runcall(_offline_case, solver, prior, cfg, entry, 5.)
    stats = pstats.Stats(profile)
    rows = [dict(function=f"{Path(file).name}:{line}:{name}", primitive_calls=cc,
                 calls=nc, self_ms=1e3*tt, inclusive_ms=1e3*ct)
            for (file, line, name), (cc, nc, tt, ct, _) in stats.stats.items()]
    rows.sort(key=lambda row: row["inclusive_ms"], reverse=True)
    _write_table(output/"profiling"/"cpu_functions.csv", rows[:45])
    # 内存单独量测，避免 tracemalloc 改变正式时延样本。
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    trace_ref, _ = _offline_case(solver, prior, cfg, entry, 3.)
    current, peak = tracemalloc.get_traced_memory()
    allocated = [row for row in tracemalloc.take_snapshot().compare_to(before, "lineno") if row.size_diff > 0]
    tracemalloc.stop()
    _write_table(output/"profiling"/"python_allocations.csv", [
        dict(frames=len(trace_ref.time), traced_peak_bytes=peak, traced_retained_bytes=current,
             retained_positive_blocks=sum(row.count_diff for row in allocated),
             retained_positive_bytes=sum(row.size_diff for row in allocated)),
    ])


def offline(output, cfg, shared, previous, repetitions, *, profile=True):
    robot, prior = setup(cfg, shared)
    write_prior(output, prior)
    solver = make_solver(robot, shared)
    e1 = previous["cases"]["E1"]
    _offline_case(solver, prior, cfg, e1, 2.)
    rows, phases = [], []
    for repeat in range(repetitions):
        for name in ("E1", "E6"):
            cpu = process_time()
            ref, times = _offline_case(solver, prior, cfg, previous["cases"][name])
            cpu = process_time()-cpu
            if repeat == 0:
                _save_reference(output/"offline_baseline"/name/"reference.npz", ref)
            frames = len(ref.time)
            row = dict(variant="A", case=name, repeat=repeat+1, frames=frames,
                       valid_frames=int(ref.diagnostics["reference_success"].sum()),
                       fps=frames/times["generation_s"], cpu_percent=100*cpu/times["generation_s"],
                       process_rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, **times)
            row.update({"sqp_"+key: value for key, value in distribution(1e3*ref.diagnostics["sqp_frame_total_s"]).items()})
            rows.append(row)
            for key in ("mjcf_fk_s", "mjcf_jacobian_s", "qp_construction_s", "qp_solve_s", "nullspace_s",
                        "nonlinear_validation_s", "fk_calls", "fk_cache_hits"):
                data = ref.diagnostics["solver_"+key]
                multiplied = data*1e3 if key.endswith("_s") else data
                phases.append(dict(case=name, repeat=repeat+1, metric=key,
                                   unit="ms/frame" if key.endswith("_s") else "calls/frame",
                                   total=float(multiplied.sum()), **distribution(multiplied)))
            print(f"A {name} 第{repeat+1}次：{row['valid_frames']}/{frames}，{times['generation_s']:.2f} s，"
                  f"SQP P95 {row['sqp_p95']:.2f} ms", flush=True)
            _write_table(output/"benchmarks"/"offline.csv", rows)
            _write_table(output/"profiling"/"offline_sqp.csv", phases)
    if profile:
        _profile_offline(output, solver, prior, cfg, e1)


def _stream_metrics(rows, stats, refills, capture):
    from .m310_experiment import TIMING

    for key in ("sqp_s", "processing_s", "independent_fk_s", "mjcf_fk_s", "mjcf_jacobian_s", "qp_construction_s",
                "qp_solve_s", "nullspace_s", "terminal_check_s", "terminal_geometry_s", "fk_calls", "attempts"):
        values = capture.fields()["timings"][:, TIMING.index(key)]
        time = key.endswith("_s")
        rows.append(dict(**stats, metric=key, unit="ms/frame" if time else "calls/frame",
                         **distribution(values*1e3 if time else values)))
    for key in ("wall_s", "phase_s", "footstep_s", "foot_trajectory_s", "prior_query_s", "root_s", "foot_data_s"):
        values = [row[key]*1e3 for row in refills if row["kind"] == "refill" and key in row]
        rows.append(dict(**stats, metric="refill_"+key, unit="ms/refill", **distribution(values)))


def online(output, cfg, shared, choices, variant="C", *, smoke=False):
    from .m310_experiment import export_stream, random_commands, run_stream, scripted_commands

    robot, prior = setup(cfg, shared)
    all_stats, phase_rows = [], []
    if smoke:
        definitions = {"SMOKE": dict(directory="smoke", duration_s=12., commands=[
            [0., 0., 0., 0.], [.8, .17, 1., 0.], [2.7, .165, 10/9, .16], [4.1, 0., 0., 0.],
            [7., -.14, 1., 0.], [9.5, .14, 5/6, -.16],
        ])}
    else:
        definitions = cfg["cases"]
    write_prior(output, prior)
    for name, entry in definitions.items():
        if choices and name not in choices:
            continue
        solver = make_solver(robot, shared, variant)
        emitter = scripted_commands(entry["commands"]) if "commands" in entry else random_commands(entry)
        folder = output/entry["directory"]
        outcome = run_stream(solver, prior, cfg, entry["duration_s"], emitter, realtime=True)
        ref, stats = export_stream(folder, solver, prior, name, outcome, seed=entry.get("seed"))
        all_stats.append({key: value for key, value in stats.items() if not isinstance(value, dict)})
        _stream_metrics(phase_rows, dict(case=name, variant=variant), outcome[2], outcome[0])
        print(f"{name} {stats['strict_frames']}/{len(ref.time)}，{stats['wall_s']:.2f} s 墙钟，"
              f"{stats['output_fps']:.3f} Hz，最低未来 {stats['minimum_future_frames']} 帧，"
              f"耗尽 {stats['underrun_count']}，时钟超时 {stats['consumer_deadline_miss']}，"
              f"改计划超时 {stats['replan_commit_miss']}。", flush=True)
    if all_stats and (not choices or smoke):
        _write_table(output/"benchmarks"/"streaming.csv", all_stats)
        _write_table(output/"profiling"/"streaming_modules.csv", phase_rows)


def benchmark(output, cfg, shared, previous, repetitions, variants=("B", "K", "C")):
    from .m310_experiment import run_stream, scripted_commands
    from .reference import MotionReference, quaternion_error

    robot, prior = setup(cfg, shared)
    rows, phase_rows, comparison = [], [], []
    saved = {}
    # 每轮在同进程交错 A/B/K/C 的在线变体，排除按方案分批造成的长时负载偏差。
    for repeat in range(repetitions):
        for name in ("E1", "E6"):
            case = previous["cases"][name]
            for variant in variants:
                if variant == "K" and repeat:
                    continue
                solver = make_solver(robot, shared, variant)
                commands = [[t, length, frequency, yaw] for t, length, frequency, _, yaw in case["commands"]]
                data = run_stream(solver, prior, cfg, case["duration_s"], scripted_commands(commands), realtime=False)
                capture, _, refills, _, stats, _ = data
                ref = capture.reference(solver, name, prior.source_clip)
                if not repeat:
                    saved[(name, variant)] = ref
                    if variant != "K":
                        folder = "online_baseline" if variant == "B" else "optimized_solver"
                        _save_reference(output/folder/name/"reference.npz", ref)
                row = dict(variant=variant, case=name, repeat=repeat+1, strict_frames=int(ref.diagnostics["reference_success"].sum()),
                           **stats)
                row.update({"sqp_"+key: value for key, value in distribution(
                    1e3*capture.fields()["timings"][:, 0]).items()})
                row.update({"refill_"+key: value for key, value in distribution(
                    [1e3*r["wall_s"] for r in refills if r["kind"] == "refill"]).items()})
                rows.append(row)
                _stream_metrics(phase_rows, dict(variant=variant, case=name, repeat=repeat+1), refills, capture)
                print(f"{variant} {name} 第{repeat+1}次：{row['strict_frames']}/{len(ref.time)}，"
                      f"{stats['generated_fps']:.1f} 帧/s，SQP P95 {row['sqp_p95']:.2f} ms", flush=True)
                _write_table(output/"benchmarks"/"throughput.csv", rows)
                _write_table(output/"profiling"/"online_modules.csv", phase_rows)
    for name in ("E1", "E6"):
        path = output/"offline_baseline"/name/"reference.npz"
        if path.is_file():
            saved[(name, "A")] = MotionReference.load(path, allow_failures=True)
        for left, right in (("A", "B"), ("B", "K"), ("B", "C")):
            if (name, left) not in saved or (name, right) not in saved:
                continue
            a, b = saved[(name, left)], saved[(name, right)]
            np.testing.assert_allclose(a.time, b.time, atol=1e-9, rtol=0.)
            position = b.root_position-a.root_position
            error = quaternion_error(a.root_quaternion, b.root_quaternion)
            comparison.append(dict(
                case=name, comparison=f"{left}/{right}",
                root_xy_rms_mm=1e3*np.sqrt(np.mean(np.sum(position[:, :2]**2, axis=1))),
                root_z_rms_mm=1e3*np.sqrt(np.mean(position[:, 2]**2)),
                root_orientation_rms_rad=np.sqrt(np.mean(error**2)),
                root_v_rms_m_s=np.sqrt(np.mean((a.diagnostics["root_velocity"]-b.diagnostics["root_velocity"])**2)),
                root_accel_rms_m_s2=np.sqrt(np.mean((a.diagnostics["root_acceleration"]-b.diagnostics["root_acceleration"])**2)),
                joint_peak_rad=float(np.max(abs(b.joint_position-a.joint_position))),
                joint_speed_peak_rad_s=float(np.max(abs(b.joint_velocity-a.joint_velocity))),
                target_contact_difference=int(np.count_nonzero(a.left_contact != b.left_contact)+np.count_nonzero(a.right_contact != b.right_contact)),
                foot_error_left_m=float(a.diagnostics["foot_position_error"].max()),
                foot_error_right_m=float(b.diagnostics["foot_position_error"].max()),
                converged_left=int(a.diagnostics["converged"].sum()), converged_right=int(b.diagnostics["converged"].sum()),
            ))
    if comparison:
        _write_table(output/"benchmarks"/"quality_comparison.csv", comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("offline", "online", "benchmark", "smoke", "summary", "audit", "dynamics"),
                        default="online")
    parser.add_argument("--supermimic", type=Path, default=Path("../MySupermimic"))
    parser.add_argument("--case", choices=tuple(f"O{i}" for i in range(1, 7)), nargs="+")
    parser.add_argument("--variant", choices=("B", "K", "C"))
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--no-profile", action="store_true")
    args = parser.parse_args()
    cfg, shared, previous = load_configuration(args.config)
    output = safe_output(args.output or cfg["output_directory"])
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if args.stage == "offline":
        offline(output, cfg, shared, previous, args.repeats or cfg["benchmark_repetitions"], profile=not args.no_profile)
    elif args.stage == "benchmark":
        benchmark(output, cfg, shared, previous, args.repeats or cfg["benchmark_repetitions"],
                  variants=(args.variant,) if args.variant else ("B", "K", "C"))
    elif args.stage in ("summary", "audit", "dynamics"):
        from . import m310_analysis as analysis

        if args.stage == "summary":
            analysis.summarize_streaming(output, cfg)
            analysis.plot_streaming(output, cfg)
            analysis.plot_benchmark(output)
        elif args.stage == "audit":
            robot, prior = setup(cfg, shared)
            analysis.audit_supermimic(output, cfg, robot, prior, make_solver(robot, shared, "C"), args.supermimic)
        else:
            print(analysis.dynamics_audit(output, cfg, shared["newton_config"]))
    else:
        if args.stage == "smoke" and args.output is None:
            parser.error("冒烟试验请用 --output 指定临时目录")
        online(output, cfg, shared, args.case, variant=args.variant or "C", smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
