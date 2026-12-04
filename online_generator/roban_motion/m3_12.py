"""M3.12 审计、设备基准、参考验证和可视化入口。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .m3_11 import PROJECT, check_cuda, setup
from .m312_audit import feasibility, precision
from .m312_bench import (configuration, generator_matrix, local_ablation, solver_matrix, world_precision)
from .m312_media import comparison, continuous, demo, dynamics, large_sample, render


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "precision", "solvers", "curobo", "benchmark", "scheduling",
                                          "quality", "large-sample", "comparison", "demo", "dynamics",
                                          "render", "profile", "figures"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default=None, choices=("torch", "graph", "warp", "warp_graph", "warp_fused"))
    parser.add_argument("--batches", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    cfg = configuration()
    output = args.output or PROJECT/cfg["output"]
    _, old, cpu = setup()
    cuda = torch.device(args.device).type == "cuda"
    if cuda:
        check_cuda(args.device)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    selected = args.backend or (cfg["ik"].get("cuda_backend", "warp_graph") if cuda else "torch")
    sizes = args.batches or cfg["batch_sizes"]
    stage = args.stage
    if stage == "audit":
        feasibility(old, cpu, output/"fixed_root_feasibility")
        local_ablation(cfg, old, cpu, output/"fixed_root_feasibility"/"local_correction.csv")
        world_precision(cfg, old, cpu, output/"precision_ablation"/"world_coordinates.csv")
    elif stage == "precision":
        precision(old, cpu, output/"precision_ablation"/device.type, device)
    elif stage == "solvers":
        modes = ("torch", "graph", "warp", "warp_graph", "warp_fused", "original") if cuda else ("torch", "warp", "original")
        solver_matrix(cfg, old, cpu, device, output/"benchmarks"/f"{device.type}_solvers.csv",
                      sizes if cuda or args.batches else [1, 16, 64, 256], [selected] if args.backend else modes)
    elif stage == "curobo":
        solver_matrix(cfg, old, cpu, device, output/"benchmarks"/"curobo.csv",
                      sizes, ["curobo_seed", "curobo"])
    elif stage == "benchmark":
        generator_matrix(cfg, cpu, device, output/"benchmarks"/f"{device.type}_generator.csv", sizes,
                         backend=selected)
    elif stage == "scheduling":
        for mode in ("dense", "compact", "optimized"):
            generator_matrix(cfg, cpu, device, output/"benchmarks"/f"{device.type}_schedule_{mode}.csv",
                             args.batches or [256 if cuda else 16], backend=selected, schedule=mode, workloads=("W3",))
    elif stage == "quality":
        suffix = "_short" if args.seconds else ""
        continuous(cfg, old, cpu, device, output/"validation"/f"continuous_{device.type}{suffix}.csv",
                   selected, seconds=args.seconds)
    elif stage == "comparison":
        comparison(cfg, cpu, device, output, selected)
    elif stage == "demo":
        demo(cfg, cpu, device, output, selected)
    elif stage == "large-sample":
        large_sample(cfg, cpu, device, output/"validation"/"large_sample.csv", selected, args.batches or [256, 4096])
    elif stage == "dynamics":
        with np.load(output/"videos"/"reference_comparison.npz", allow_pickle=False) as f:
            dynamics(cpu, {k: f[k] for k in f.files}, output/"validation"/"dynamics.csv")
    elif stage == "render":
        if os.getenv("MUJOCO_GL") != "osmesa":
            raise RuntimeError("请用 MUJOCO_GL=osmesa 和 PYOPENGL_PLATFORM=osmesa 启动软件渲染")
        for name in ("reference_comparison", "gpu_heterogeneous"):
            path = output/"videos"/f"{name}.npz"
            if path.is_file():
                render(cpu, path)
    elif stage == "profile":
        from .m312_bench import profile
        profile(cfg, old, cpu, device, output/"benchmarks"/"cuda_profile.csv", sizes[0])
    else:
        from .m312_figures import plot
        plot(output)


if __name__ == "__main__":
    main()
