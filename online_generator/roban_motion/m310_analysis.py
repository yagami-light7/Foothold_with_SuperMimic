"""汇总基准、实时前视及独立消费者兼容性，不修改任何历史实验。"""

from __future__ import annotations

import csv
from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np

from .m3_7 import _write_json, _write_table
from .reference import MotionReference


def _rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _float(rows, key):
    return np.asarray([float(row[key]) for row in rows])


def summarize_streaming(output, config):
    """把六个独立墙钟实验合并，只保留一份整体验收表与模块分布。"""
    from .m3_10 import distribution
    from .m310_experiment import continuity_metrics, repeated_refill_frames

    all_rows, timings = [], []
    for case, entry in config["cases"].items():
        folder = output/entry["directory"]
        data = json.loads((folder/"diagnostics.json").read_text())
        buffers = _rows(folder/"buffer_stats.csv")
        solver = _rows(folder/"solver_timing.csv")
        commands = _rows(folder/"commands.csv")
        consumer = [row for row in buffers if row["kind"] == "consume"]
        refills = [row for row in buffers if row["kind"] == "refill"]
        ref = MotionReference.load(folder/"reference.npz", allow_failures=True)
        data.update(continuity_metrics(ref, buffers), normal_repeated_frames=repeated_refill_frames(buffers))
        _write_json(folder/"diagnostics.json", data)
        elements = [("refill", 1e3*_float(refills, "wall_s")), ("sqp", 1e3*_float(solver, "sqp_s")),
                    ("clock", 1e3*_float(consumer, "lag_s"))]
        row = {key: value for key, value in data.items() if not isinstance(value, dict)}
        for prefix, series in elements:
            row.update({f"{prefix}_{key}": value for key, value in distribution(series).items()})
        for key in ("plan_publication_delay_ms", "event_wait_s", "buffer_extra_s", "total_effect_delay_s"):
            series = [float(command[key]) for command in commands if command[key]]
            row.update({f"{key}_{k}": v for k, v in distribution(series).items() if k in ("p50", "max")})
        all_rows.append(row)
        for key in ("phase_s", "footstep_s", "foot_trajectory_s", "prior_query_s", "root_s", "foot_data_s", "wall_s"):
            timings.append(dict(case=case, metric=key, unit="ms/refill", **distribution(_float(refills, key)*1e3)))
        for key in ("sqp_s", "mjcf_fk_s", "mjcf_jacobian_s", "qp_construction_s", "qp_solve_s", "nullspace_s",
                    "terminal_check_s", "terminal_geometry_s", "processing_s", "independent_fk_s", "fk_calls", "attempts"):
            time = key.endswith("_s")
            timings.append(dict(case=case, metric=key, unit="ms/frame" if time else "calls/frame",
                                **distribution(_float(solver, key)*(1e3 if time else 1.))))
    _write_table(output/"benchmarks"/"streaming.csv", all_rows)
    _write_table(output/"profiling"/"streaming_modules.csv", timings)
    return all_rows


def plot_streaming(output, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = output/config["cases"]["O6"]["directory"]
    buffers = _rows(folder/"buffer_stats.csv")
    commands = _rows(folder/"commands.csv")
    time_series = _rows(folder/"contact_schedule.csv")
    solver = _rows(folder/"solver_timing.csv")
    consumer = [r for r in buffers if r["kind"] == "consume"]
    refill = [r for r in buffers if r["kind"] == "refill"]
    resource = [r for r in buffers if r["kind"] == "process"]
    t = _float(time_series, "time_s")
    wall = _float(consumer, "wall_s")
    fig, axes = plt.subplots(4, 2, figsize=(13., 9.8), layout="constrained")
    fig.suptitle("Roban M3.10 · O6 real-time stream · runtime seed 31006", fontsize=17, weight="bold")
    for i, (command, request, label) in enumerate((
        ("step_length_m", "requested_length_m", "Step length (m)"),
        ("frequency_hz", "requested_hz", "Alternating cadence (Hz)"),
        ("yaw_rate_rad_s", "requested_yaw_rad_s", "Yaw rate (rad/s)"),
    )):
        ax = axes[i, 0]
        ax.step(t, _float(time_series, request), color="#9b5b26", lw=1.1, ls="--", where="post", label="Requested")
        ax.step(t, _float(time_series, command), color="#176c83", lw=1.2, where="post", label="Active")
        ax.set_title(label, loc="left")
        if i == 0:
            ax.legend(ncol=2, fontsize=8)
    ax = axes[3, 0]
    command = [r for r in commands if r["effective_s"]]
    receive = _float(command, "receive_s")
    event = _float(command, "event_wait_s")
    extra = _float(command, "buffer_extra_s")
    ax.bar(receive, event, color="#637997", width=2., label="Contact / startup")
    ax.bar(receive, extra, bottom=event, color="#dc9b66", width=2., label="Committed prefix")
    planned = [r for r in command if r["plan_publication_delay_ms"]]
    if planned:
        ax.scatter(_float(planned, "receive_s"), _float(planned, "plan_publication_delay_ms")/1000,
                   color="#136f62", marker="x", s=23, label="Receive → publish", zorder=4)
    ax.set_title("Receive → effective (s)", loc="left")
    ax.legend(ncol=2, fontsize=7)
    ax = axes[0, 1]
    ax.plot(t, 1e3*_float(solver, "sqp_s"), color="#176c83", lw=.55, label="SQP, each frame")
    ax.scatter(_float(refill, "front_tick")*.02, 1e3*_float(refill, "wall_s"), s=4,
               color="#9b5b26", label="End-to-end refill")
    ax.axhline(100, color="#8a9aab", ls=":", lw=.9)
    ax.set_title("Compute time (ms)", loc="left")
    ax.legend(ncol=2, fontsize=7)
    ax = axes[1, 1]
    ax.plot(t, _float(consumer, "available"), lw=.9, color="#136f62")
    ax.axhline(50, color="#995f33", ls="--", lw=.9, label="1.0 s goal horizon")
    ax.legend(fontsize=7)
    ax.set_title("Published future frames", loc="left")
    ax = axes[2, 1]
    stride = 50
    ax.plot(t[stride:], stride/(wall[stride:]-wall[:-stride]), color="#176c83", lw=.9)
    ax.axhline(50, color="#8a9aab", ls=":", lw=.9)
    ax.set_title("Consumed reference rate (one-second Hz)", loc="left")
    ax = axes[3, 1]
    samples = _float(resource, "wall_s")
    ax.plot(samples, _float(resource, "rss_mib"), color="#176c83", label="RSS (MiB)")
    axis = ax.twinx()
    axis.plot(samples[1:], 100*np.diff(_float(resource, "cpu_s"))/np.diff(samples),
              color="#9b5b26", alpha=.85, label="Process CPU %")
    axis.set_ylabel("CPU %", color="#9b5b26")
    ax.set_ylabel("MiB", color="#176c83")
    ax.set_title("Process memory and utilization", loc="left")
    for axs in axes:
        for ax in axs:
            ax.grid(alpha=.19)
            ax.set_xlim(0., t[-1])
            ax.set_xlabel("Reference time (s)")
            ax.tick_params(labelsize=8)
    path = output/"figures"/"online_streaming.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def plot_benchmark(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    file = output/"benchmarks"/"throughput.csv"
    if not file.is_file():
        return
    offline = _rows(output/"benchmarks"/"offline.csv")
    online = _rows(file)
    rows = offline+online
    fig, axes = plt.subplots(2, 3, figsize=(12., 6.4), layout="constrained")
    fig.suptitle("M3.10 · Same fixed prior · CPU only · Median of repeated runs", weight="bold", fontsize=15)
    cases = ("E1", "E6")
    variants = ("A", "B", "K", "C")
    palette = ("#6c7989", "#478792", "#989068", "#1f7258")
    for i, case in enumerate(cases):
        ax, fps, refill = axes[i]
        for j, (variant, color) in enumerate(zip(variants, palette)):
            group = [r for r in rows if r["case"] == case and r["variant"] == variant]
            if not group:
                continue
            values = [np.median(_float(group, key)) for key in ("sqp_p50", "sqp_p95", "sqp_p99")]
            ax.plot(values, [j]*3, "-o", color=color, markersize=4)
            if variant != "A":
                refill.bar(j, np.median(_float(group, "refill_p95")), color=color, width=.7)
            fps.bar(j, np.median(_float(group, "fps" if variant == "A" else "generated_fps")), color=color, width=.7)
        ax.set_yticks(range(4), variants)
        ax.invert_yaxis()
        ax.set_title(f"{case}  SQP P50 · P95 · P99", loc="left")
        ax.set_xlabel("ms per frame")
        fps.set_title(f"{case}  Generation throughput", loc="left")
        fps.set_ylabel("frames/s")
        refill.set_title(f"{case}  10-frame refill P95", loc="left")
        refill.set_ylabel("ms")
        refill.axhline(100, ls=":", color="#8a9aab")
        for pane in (fps, refill):
            pane.set_xticks(range(4), variants)
        for pane in axes[i]:
            pane.grid(alpha=.17)
    path = output/"figures"/"throughput.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, facecolor="white")
    plt.close(fig)


def dynamics_audit(output, config, newton_path):
    """用离线工具抽查两个实录片段，主在线档案保留原始长度与接触。"""
    from .m3_5 import _dynamics_contract
    from .m3_9 import _dynamics
    from .robot import RobanModel

    model, rows = RobanModel(), []
    dynamics, effort = _dynamics_contract(model, Path(newton_path))
    for case in ("O1", "O6"):
        ref = MotionReference.load(output/config["cases"][case]["directory"]/"reference.npz")
        d = ref.diagnostics
        ends = d["step_touchdown_time"]
        end = ends[ends <= 15.][-1]
        n = np.searchsorted(ref.time, end+1e-10, side="right")
        events = ends <= end+1e-10
        sliced = {field.name: getattr(ref, field.name)[:n] for field in fields(ref)
                  if field.name not in ("metadata", "diagnostics")}
        diagnostics = {key: value[:n] if value.ndim and value.shape[0] == len(ref.time) else value
                       for key, value in d.items()}
        diagnostics.update({key: d[key][events] for key in ("step_touchdown_time", "step_lift_off_time", "step_foot_id")})
        sample = replace(ref, metadata=dict(ref.metadata), diagnostics=diagnostics, **sliced)
        _dynamics(sample, dynamics, effort)
        s = sample.diagnostics
        single = sample.left_contact ^ sample.right_contact
        rows.append(dict(case=case, end_s=end, checked_frames=n, strict_force_frames=int(s["dy_qp_feasible"].sum()),
                         contact_frames=int(s["dy_contact_kinematics_valid"].sum()),
                         combined_frames=int(s["dy_contact_and_dynamics_valid"].sum()),
                         single_frames=int(single.sum()), single_combined=int((single & s["dy_contact_and_dynamics_valid"]).sum()),
                         outside_cop_frames=int((s["required_cop_margin_m"] < -1e-7).sum())))
    _write_table(output/"benchmarks"/"offline_dynamics_spotcheck.csv", rows)
    return rows


def audit_supermimic(output, config, model, prior, solver, repo):
    """实际读取 21-DoF SuperMimic 库，检查 10×0.1 s 世界系目标与档案兼容。"""
    import torch
    from supermimic.kinematics import RobotKinematics
    from supermimic.rotations import mat_to_6d, quat_to_mat, yaw_mat
    from .m3_9 import supermimic_provider
    from .m310_online import BufferConfig, OnlineMotionGenerator

    torch.set_num_threads(1)
    cases = config["cases"]
    paths = [output/entry["directory"]/"reference.npz" for entry in cases.values()]
    refs = [MotionReference.load(path) for path in paths]
    kin = RobotKinematics("cpu")
    provider = supermimic_provider(paths, kin, list(cases))
    goal = [json.loads((repo/"configs/roban"/f"m4_9_{variant}.json").read_text()) for variant in "abc"]
    counts = {(entry["goal_frames"], entry["goal_dt"]) for entry in goal}
    assert counts == {(10, .1)}
    count, step = counts.pop()
    future_queries = 0
    peak = 0.
    for i, ref in enumerate(refs):
        begin, end = int(provider.clip_start[i]), int(provider.clip_end[i])
        choices = torch.arange(begin, end+1, dtype=torch.long)
        indices = provider.indices(choices, count, step)
        torch.testing.assert_close(indices, torch.minimum(choices[:, None]+5*torch.arange(1, count+1),
                                                          torch.tensor(end)))
        sampled = provider.sample(indices, provider.anchor(choices))
        actual = np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)
        peak = max(peak, float(np.max(abs(provider.foot_p[begin:end+1].numpy()-actual))))
        np.testing.assert_allclose(provider.foot_p[begin:end+1].numpy(), actual, atol=2e-3, rtol=0.)
        assert sampled["contact_valid"].all() and sampled["quality"].eq(1).all()
        future_queries += sampled["quality"].numel()
    generator = OnlineMotionGenerator(solver, prior, BufferConfig(**config["buffer"]), steps=config["steps"])
    generator.initialize()
    generator.set_command(.17, 1., 0.)
    generator.prime()
    queries = 0
    for tick in range(151):
        if tick == 60:
            generator.set_command(.165, 1., .16)
            generator.work_once()
        current, samples = generator.provider.get_current(), generator.provider.get_future(count, step)
        np.testing.assert_allclose(samples.time-current.time[0], np.arange(1, count+1)*step, atol=1e-10, rtol=0.)
        torch.testing.assert_close(torch.as_tensor(samples.root_quaternion).norm(dim=-1),
                                   torch.ones(count, dtype=torch.float64))
        R = yaw_mat(quat_to_mat(torch.as_tensor(current.root_quaternion)))[0].T
        origin = torch.as_tensor(current.root_position)[0]
        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float64)
        foot_pos = (R @ (tensor(samples.foot_position)-origin)[..., None]).squeeze(-1)
        foot_rot = mat_to_6d(R @ quat_to_mat(tensor(samples.foot_quaternion)))
        feet = torch.cat((foot_pos, foot_rot, tensor(samples.contacts)[..., None],
                          tensor(samples.swing_progress)[..., None]), dim=-1)
        root_pos = (R @ (tensor(samples.root_position)-origin)[..., None]).squeeze(-1)
        root_rot = mat_to_6d(R @ quat_to_mat(tensor(samples.root_quaternion)))
        packed = torch.cat((feet.flatten(-2), tensor(samples.time-current.time[0])[:, None], root_pos, root_rot), dim=-1)
        assert packed.shape == (10, 32) and torch.isfinite(packed).all() and samples.quality.all()
        assert tuple(kin.joint_names) == generator.provider.joint_names == tuple(model.joint_names)
        queries += count
        generator.consume()
        generator.work_once()
    result = dict(archived_start_nodes=sum(len(ref.time) for ref in refs), archived_goal_queries=future_queries,
                  online_goal_queries=queries, goal_count=count, goal_stride_s=step,
                  f2_layout_values_per_goal=32, independent_supermimic_sole_max_abs_m=peak)
    _write_table(output/"benchmarks"/"supermimic_compatibility.csv", [result])
    print(result)
