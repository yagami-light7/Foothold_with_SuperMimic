"""将正式 CSV 的耗时、质量和冻结策略结果绘成可复核科学图。"""

import csv
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _aggregate(rows, group, column):
    values = defaultdict(list)
    for row in rows:
        if row.get(column) not in (None, ""):
            values[int(row[group])].append(float(row[column]))
    x = sorted(values)
    return x, [median(values[b]) for b in x]


def _axis(ax, title, ylabel):
    ax.set_title(title, loc="left", weight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.26)
    ax.spines[["top", "right"]].set_visible(False)


def _batch(ax, title, ylabel):
    _axis(ax, title, ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 16, 64, 256, 1024, 4096], ["1", "16", "64", "256", "1024", "4096"])
    ax.set_xlabel("Environments")


def _performance(output, folder):
    bench = output/"benchmarks"
    rows = _read(bench/"cuda_generator.csv")
    prior = _read(output.parent/"m3_11/benchmarks/cuda_generator.csv")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    colors = ("#166C84", "#2E8B69", "#B36039")
    for name, color in zip(("W1", "W2", "W3"), colors, strict=True):
        subset = [r for r in rows if r["workload"] == name]
        old = [r for r in prior if r["workload"] == name]
        for chart, quantity in zip(ax[0], ("useful_fps", "control_wall_ms_p95", "gpu_peak_mib"), strict=True):
            x, y = _aggregate(subset, "batch", quantity)
            if x:
                chart.plot(x, y, ".-", color=color, label=name)
        x, y = _aggregate(old, "batch", "useful_fps")
        if x:
            ax[0, 0].plot(x, y, "--", color=color, alpha=.55)
    for chart, title, unit in zip(ax[0], ("Consumed references", "Control step latency", "PyTorch memory peak"),
                                 ("Frames/s", "P95 (ms)", "MiB"), strict=True):
        _batch(chart, title, unit)
        if len(chart.lines):
            chart.set_yscale("log")
            chart.legend(frameon=False)
    ax[0, 0].text(.03, .94, "Dashed: M3.11", transform=ax[0, 0].transAxes, color="#526171", va="top")
    modes = _read(bench/"cuda_solvers.csv")
    panel = ax[1, 0]
    for mode in ("original", "torch", "graph", "warp_graph", "warp_fused"):
        x, y = _aggregate([r for r in modes if r["solver"] == mode], "batch", "valid_fps")
        if x:
            panel.plot(x, y, ".-", label=mode)
    _batch(panel, "Same-target solver benchmark", "Validated frames/s")
    if len(panel.lines):
        panel.set_yscale("log")
        panel.legend(frameon=False, fontsize=8)
    panel = ax[1, 1]
    for i, mode in enumerate(("dense", "compact", "optimized")):
        data = _read(bench/f"cuda_schedule_{mode}.csv")
        if data:
            panel.bar(np.array([0, 1])+i*.23, [median(float(r[f"{event}_ms_mean"]) for r in data)
                      for event in ("replan", "reset")], width=.20, color=colors[i], label=mode)
    _axis(panel, "Scheduling ablation · 256 envs", "Event latency (ms)")
    panel.set_xticks([.23, 1.23], ["Replan", "Reset"])
    if panel.containers:
        panel.legend(frameon=False)
    panel = ax[1, 2]
    rollout = [r for p in output.glob("rollout_integration/*_30_*.csv") for r in _read(p)]
    for mode, color in zip(("R0", "R1", "R2"), colors, strict=True):
        x, y = _aggregate([r for r in rollout if r["source"] == mode], "envs", "collection_fps")
        if x:
            panel.plot(x, y, "o-", color=color, label=mode)
    _axis(panel, "Newton collection · 30 steps", "Transitions/s")
    panel.set_xlabel("Environments")
    if len(panel.lines):
        ticks = sorted({int(row["envs"]) for row in rollout})
        panel.set_xscale("log", base=2)
        panel.set_xticks(ticks, [str(n) for n in ticks])
        panel.set_yscale("log")
        panel.legend(frameon=False)
    fig.suptitle("Roban M3.12 · GPU performance", x=.01, ha="left", weight="bold", fontsize=18)
    fig.savefig(folder/"performance.png", dpi=140)
    plt.close(fig)


def _quality(output, folder):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    panel = ax[0, 0]
    root = _read(output/"fixed_root_feasibility/root_correction.csv")
    for name in ("xy_m", "z_m"):
        rows = [r for r in root if r["group"] == "all" and r["quantity"] == name]
        if rows:
            panel.plot([r["case"] for r in rows], [float(r["absolute_p99"])*1e3 for r in rows], "o-", label=name)
    _axis(panel, "Original SQP root correction", "P99 (mm)")
    if len(panel.lines):
        panel.legend(frameon=False)
    panel = ax[0, 1]
    prec = _read(output/"precision_ablation/cuda/precision.csv") or _read(output/"precision_ablation/cpu/precision.csv")
    for predict, label in (("True", "Velocity prediction"), ("False", "Previous joints")):
        data = [r for r in prec if r["study"] == "step" and r["predict"] == predict]
        steps = sorted(set(int(r["iterations"]) for r in data))
        rates = []
        for step in steps:
            group = [r for r in data if int(r["iterations"]) == step]
            rates.append(100*sum(int(r["success"]) for r in group)/sum(int(r["frames"]) for r in group))
        panel.plot(steps, rates, "o-", label=label)
    _axis(panel, "DLS iterations · 604 targets", "P2 passes (%)")
    panel.set_xticks([1, 2, 4, 8])
    if len(panel.lines):
        panel.legend(frameon=False)
    panel = ax[0, 2]
    va = _read(output/"validation/continuous_cuda.csv") or _read(output/"validation/continuous_cpu.csv")
    for k, label in (("foot_m_max", "Foot position"), ("stance_drift_m", "Cumulative drift")):
        panel.plot([r["case"] for r in va], [float(r[k])*1e3 for r in va], "o-", label=label)
    _axis(panel, "Independent MuJoCo FK", "Maximum (mm)")
    panel.set_ylim(bottom=0.)
    if len(panel.lines):
        panel.legend(frameon=False)
    panel = ax[1, 0]
    path = output/"videos/reference_comparison.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as d:
            p, q, time = d["root_position"], d["joints"], d["time"]
            panel.plot(time, np.linalg.norm(p[:, 3]-p[:, 0], axis=-1)*1e3, color="#166C84", label="Root xyz")
            twin = panel.twinx()
            twin.plot(time, abs(q[:, 3]-q[:, 0]).max(-1), color="#B36039", alpha=.7)
            twin.set_ylabel("Largest joint difference (rad)", color="#B36039")
    _axis(panel, "Fast vs. original reference", "Root difference (mm)")
    panel.set_xlabel("Reference time (s)")
    panel = ax[1, 1]
    dyn = _read(output/"validation/dynamics.csv")
    if dyn:
        panel.bar(np.arange(len(dyn)), [100*float(r["feasible_ratio"]) for r in dyn], color="#166C84")
        panel.set_xticks(np.arange(len(dyn)), ("SQP", "Fixed", "Hybrid", "Final"))
    _axis(panel, "Inverse dynamics and contact", "Force QP feasibility (%)")
    panel = ax[1, 2]
    paired = _read(output/"closed_loop_evaluation/frozen_policies.csv")
    policies = list(dict.fromkeys(row["policy"] for row in paired))
    for i, mode in enumerate(("SQP", "Fast")):
        data = [median([float(r["common_foot_rmse_m"])*1e3 for r in paired
                       if r["source"] == mode and r["policy"] == p and r["common_foot_rmse_m"]])
                for p in policies]
        if data:
            panel.bar(np.arange(len(data))+i*.35, data, width=.31, label=mode)
    panel.set_xticks(np.arange(len(policies))+.17, policies)
    _axis(panel, "Frozen Newton tracking", "Common foot target RMSE (mm)")
    if panel.containers:
        panel.legend(frameon=False)
    fig.suptitle("Roban M3.12 · reference quality", x=.01, ha="left", weight="bold", fontsize=18)
    fig.savefig(folder/"quality.png", dpi=140)
    plt.close(fig)


def plot(output):
    folder = output/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    _performance(output, folder)
    _quality(output, folder)
