"""M7.7.1-Perf 性能优化开关、基准测试、细粒度 Profile、等价性验收与稳定性测试。"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import threading
from time import perf_counter, sleep

import numpy as np
import torch

from .m313_support import PhaseTiming
from .m7_3 import memory_mib
from .m7_4 import verify_start
from .m7_7_1 import PROJECT, config as m771_config
from .m72_bridge import merge_results
from .m771_runtime import create as create_m771


@dataclass(frozen=True)
class PerfToggles:
    gpu_coverage: bool = False
    hmap_fp32: bool = False
    bptt_mode: str = "eager"       # eager | compile | reduce-overhead | cudagraph
    wm_mode: str = "eager"         # eager | compile | reduce-overhead
    generator_opt: bool = False
    fused_opt: bool = False
    async_clip: bool = False
    omp_threads: int = 1
    torch_threads: int = 1
    cpuset: str = ""

    @classmethod
    def from_env(cls) -> "PerfToggles":
        return cls(
            gpu_coverage=os.getenv("M771_PERF_GPU_COVERAGE", "0") == "1",
            hmap_fp32=os.getenv("M771_PERF_HMAP_FP32", "0") == "1",
            bptt_mode=os.getenv("M771_PERF_BPTT", "eager").strip().lower(),
            wm_mode=os.getenv("M771_PERF_WM", "eager").strip().lower(),
            generator_opt=os.getenv("M771_PERF_GENERATOR", "0") == "1",
            fused_opt=os.getenv("M771_PERF_FUSED_OPT", "0") == "1",
            async_clip=os.getenv("M771_PERF_ASYNC_CLIP", "0") == "1",
            omp_threads=int(os.getenv("OMP_NUM_THREADS", "1")),
            torch_threads=int(os.getenv("M771_PERF_TORCH_THREADS", "1")),
            cpuset=os.getenv("M771_PERF_CPUSET", ""),
        )


class GpuMonitor:
    """后台低频采样 nvidia-smi GPU 利用率与显存，不阻塞训练主线程。"""

    def __init__(self, interval_s=0.25, device_index=None):
        self.interval_s = interval_s
        self.device_index = device_index
        self._stop = threading.Event()
        self._thread = None
        self.utils = []
        self.mems = []

    def _loop(self):
        while not self._stop.is_set():
            try:
                device = ["-i", str(self.device_index)] if self.device_index is not None else []
                out = subprocess.check_output(
                    ["nvidia-smi", *device, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=1.5,
                ).strip()
                first = out.splitlines()[0].split(",")
                self.utils.append(float(first[0].strip()))
                self.mems.append(float(first[1].strip()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self.utils.clear()
        self.mems.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self):
        return dict(
            gpu_util_avg_pct=float(np.mean(self.utils)) if self.utils else 0.0,
            gpu_util_max_pct=float(np.max(self.utils)) if self.utils else 0.0,
            gpu_util_samples=len(self.utils),
            gpu_vram_peak_mib=float(np.max(self.mems)) if self.mems else float(memory_mib()),
        )


def apply_optimizations(c, toggles: PerfToggles):
    """按独立开关将各项优化注入当前训练会话，所有项均可回退至原始实现。"""
    applied = []
    if toggles.gpu_coverage:
        from .m771_perf_ops import enable_gpu_coverage
        enable_gpu_coverage(c)
        applied.append("gpu_coverage")
    if toggles.hmap_fp32:
        from .m771_perf_ops import enable_fp32_heightmap
        enable_fp32_heightmap(c)
        applied.append("hmap_fp32")
    if toggles.fused_opt:
        from .m771_perf_ops import enable_fused_optimizers
        enable_fused_optimizers(c)
        applied.append("fused_opt")
    if toggles.async_clip:
        from .m771_perf_ops import enable_async_clip
        enable_async_clip(c)
        applied.append("async_clip")
    if toggles.bptt_mode != "eager":
        from .m771_perf_ops import enable_bptt_opt
        enable_bptt_opt(c, toggles.bptt_mode)
        applied.append(f"bptt:{toggles.bptt_mode}")
    if toggles.wm_mode != "eager":
        from .m771_perf_ops import enable_wm_opt
        enable_wm_opt(c, toggles.wm_mode)
        applied.append(f"wm:{toggles.wm_mode}")
    if toggles.generator_opt:
        from .m771_perf_ops import enable_generator_opt
        enable_generator_opt(c)
        applied.append("generator_opt")
    return applied


def _run_joint_block(c, cfg, batch, iters, start_k, *, record_timing=False):
    """执行指定轮数有效联合更新，使用完整墙钟计时与无强制同步的单流 CUDA Events。"""
    unit = cfg["utd_reference_envs"] / cfg["utd"] / batch
    c.timing = PhaseTiming(c.sim.device)
    c.timing.on = record_timing
    iter_times = []
    before_valid = c.valid_total
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    torch.cuda.synchronize()
    t_block0 = perf_counter()
    for i in range(iters):
        k = start_k + i
        t0 = perf_counter()
        c.learner.learning_rate(k)
        for _ in range(round((k + 1) * unit) - round(k * unit)):
            c.step(actor=True, audit=False)
        res = c.learner.update(c.replay, c.snapshots, c.timing, actor=True)
        # 仅记录墙钟轮次时间，不插入额外 torch.cuda.synchronize()
        iter_times.append(perf_counter() - t0)
    torch.cuda.synchronize()
    wall_s = perf_counter() - t_block0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    eff = c.valid_total - before_valid
    modules = c.timing.results() if record_timing else []
    return dict(
        wall_s=wall_s,
        cpu_s=cpu_s,
        cpu_cores=cpu_s / max(wall_s, 1e-6),
        effective=eff,
        tps=eff / max(wall_s, 1e-6),
        iter_mean_ms=1e3 * wall_s / max(iters, 1),
        iter_p50_ms=float(np.percentile(iter_times, 50) * 1e3),
        iter_p95_ms=float(np.percentile(iter_times, 95) * 1e3),
        modules=modules,
        last_losses={k: float(res[k]) for k in ("wm_loss", "pi_loss", "v_loss", "wm_gradnorm", "pi_gradnorm", "critic_gradnorm")},
    )


def run_benchmark(args, cfg, toggles: PerfToggles):
    batch = args.batch
    tag = args.tag
    print(f"[M7.7.1-Perf] Benchmark tag={tag} batch={batch} repeats={args.repeats}x{args.iters} toggles={asdict(toggles)}", flush=True)
    run_args = Namespace(output=args.output / "_tmp_bench", historical=args.historical, device=args.device)
    run_args.output.mkdir(parents=True, exist_ok=True)
    t_setup0 = perf_counter()
    with create_m771(run_args, cfg, batch, smoke=False) as (c, saved, original, geometry):
        verify_start(c, saved, original)
        applied = apply_optimizations(c, toggles)
        c.sim.perturb_probability = 0.5
        c.sample.set_stage(1)
        c.learner.pi.requires_grad_(True).train()
        for step in range(cfg["warmup_steps"]):
            c.step(actor=False, audit=step in (0, cfg["warmup_steps"] - 1))
        if c.reference_failures or c.physics_failures:
            raise FloatingPointError(f"预填故障: ref={c.reference_failures} phys={c.physics_failures}")
        torch.cuda.synchronize()
        prefill_s = perf_counter() - t_setup0
        vram_before_warmup = torch.cuda.max_memory_allocated() / 2**20

        # Warm-up (含首次 torch.compile / Warp / CUDA Graph Capture 开销单独计时)
        torch.cuda.reset_peak_memory_stats()
        t_warm0 = perf_counter()
        _run_joint_block(c, cfg, batch, args.warmup_iters, 0, record_timing=False)
        compile_warmup_s = perf_counter() - t_warm0
        vram_after_warmup = torch.cuda.max_memory_allocated() / 2**20
        print(f"  prefill={prefill_s:.2f}s | warmup({args.warmup_iters} iters)={compile_warmup_s:.2f}s | applied={applied}", flush=True)

        # 正式重复测量 (默认 3 x 100 轮)
        repeats_data = []
        torch.cuda.reset_peak_memory_stats()
        mon = GpuMonitor(interval_s=0.25)
        mon.start()
        k_cursor = args.warmup_iters
        for r_idx in range(args.repeats):
            rep = _run_joint_block(c, cfg, batch, args.iters, k_cursor, record_timing=True)
            k_cursor += args.iters
            repeats_data.append(rep)
            print(
                f"  repeat {r_idx+1}/{args.repeats}: wall={rep['wall_s']:.2f}s | "
                f"mean={rep['iter_mean_ms']:.1f}ms p50={rep['iter_p50_ms']:.1f}ms p95={rep['iter_p95_ms']:.1f}ms | "
                f"tps={rep['tps']:.1f} | cpu_cores={rep['cpu_cores']:.2f} | "
                f"ref_fail={c.reference_failures} phys_fail={c.physics_failures}",
                flush=True,
            )
        mon.stop()
        gpu_stats = mon.summary()
        torch_peak_mib = torch.cuda.max_memory_allocated() / 2**20
        assert c.reference_failures == 0 and c.physics_failures == 0, (c.reference_failures, c.physics_failures)
        prof_summary = None
        if args.profile_iters > 0:
            prof_summary = _capture_profile(c, cfg, batch, args.profile_iters, k_cursor, args.output, tag, applied)

    # 聚合多次重复结果
    mod_stream = defaultdict(list)
    mod_host = defaultdict(list)
    for rep in repeats_data:
        for m in rep["modules"]:
            mod_stream[m["module"]].append(m["stream_s"] / args.iters * 1e3)  # ms/iter
            mod_host[m["module"]].append(m["host_s"] / args.iters * 1e3)

    mean_wall_ms = float(np.mean([r["iter_mean_ms"] for r in repeats_data]))
    std_wall_ms = float(np.std([r["iter_mean_ms"] for r in repeats_data]))
    mean_p50_ms = float(np.mean([r["iter_p50_ms"] for r in repeats_data]))
    mean_p95_ms = float(np.mean([r["iter_p95_ms"] for r in repeats_data]))
    mean_tps = float(np.mean([r["tps"] for r in repeats_data]))
    std_tps = float(np.std([r["tps"] for r in repeats_data]))
    mean_cpu = float(np.mean([r["cpu_cores"] for r in repeats_data]))

    row = dict(
        tag=tag,
        batch=batch,
        repeats=args.repeats,
        iters=args.iters,
        applied=";".join(applied) if applied else "baseline",
        prefill_s=round(prefill_s, 3),
        compile_warmup_s=round(compile_warmup_s, 3),
        iter_mean_ms=round(mean_wall_ms, 2),
        iter_std_ms=round(std_wall_ms, 2),
        iter_p50_ms=round(mean_p50_ms, 2),
        iter_p95_ms=round(mean_p95_ms, 2),
        tps_mean=round(mean_tps, 2),
        tps_std=round(std_tps, 2),
        gpu_util_avg_pct=round(gpu_stats["gpu_util_avg_pct"], 2),
        gpu_util_max_pct=round(gpu_stats["gpu_util_max_pct"], 2),
        gpu_vram_peak_mib=round(gpu_stats["gpu_vram_peak_mib"], 1),
        torch_peak_mib=round(torch_peak_mib, 1),
        warmup_vram_mib=round(vram_after_warmup, 1),
        cpu_cores=round(mean_cpu, 3),
        omp_threads=toggles.omp_threads,
        torch_threads=toggles.torch_threads,
        cpuset=toggles.cpuset,
        syncs_per_iter=prof_summary["syncs_per_iter"] if prof_summary else "",
        kernel_launches_per_iter=prof_summary["kernel_launches_per_iter"] if prof_summary else "",
    )
    for name in (
        "reference_window", "actor", "newton", "reward", "snapshot",
        "reference_advance", "coverage", "normalizer",
        "wm_update", "snapshot_read", "actor_bptt", "critic_update",
    ):
        row[f"{name}_ms"] = round(float(np.mean(mod_stream[name])), 3) if mod_stream[name] else 0.0
        row[f"{name}_host_ms"] = round(float(np.mean(mod_host[name])), 3) if mod_host[name] else 0.0

    merge_results(args.output / "benchmark.csv", [row], ("tag", "batch"))
    detail = dict(row=row, toggles=asdict(toggles), repeats=repeats_data)
    (args.output / "profiles" / f"{tag}_b{batch}_bench.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False) + "\n")
    print(f"[DONE {tag} B{batch}] mean={mean_wall_ms:.1f}±{std_wall_ms:.1f} ms/iter | tps={mean_tps:.1f}±{std_tps:.1f} | "
          f"GPU={gpu_stats['gpu_util_avg_pct']:.1f}% VRAM={gpu_stats['gpu_vram_peak_mib']:.0f}MiB", flush=True)
    return row


def _capture_profile(c, cfg, batch, profile_iters, start_k, output: Path, tag: str, applied):
    """分三段轻量采集：1) PhaseTiming 无扰动模块 CUDA Event 计时；2) 单步 c.step 剖面；3) 单轮 update CPU+CUDA Kineto。"""
    unit = cfg["utd_reference_envs"] / cfg["utd"] / batch
    # 1) 干净的 PhaseTiming 采样（无 profiler 扰动）
    c.timing = PhaseTiming(c.sim.device)
    c.timing.on = True
    for i in range(max(profile_iters, 1)):
        k = start_k + i
        c.learner.learning_rate(k)
        for _ in range(round((k + 1) * unit) - round(k * unit)):
            c.step(actor=True, audit=False)
        c.learner.update(c.replay, c.snapshots, c.timing, actor=True)
    cuda_modules = {
        m["module"]: dict(
            stream_ms=round(m["stream_s"] * 1e3 / max(profile_iters, 1), 3),
            host_ms=round(m["host_s"] * 1e3 / max(profile_iters, 1), 3),
            calls=m["calls"],
        )
        for m in c.timing.results()
    }

    # 2) 单步 c.step() 用完整 CPU+CUDA Kineto Profiler（单步仅含 1 次 Warp graph launch，紧凑且可供 Perfetto 直接打开）
    print("  [profile] capturing 1-step Kineto CPU+CUDA c.step() profile...", flush=True)
    t_s0 = perf_counter()
    c.timing = PhaseTiming(c.sim.device)
    c.timing.on = True
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
    ) as step_prof:
        c.step(actor=True, audit=False)
        torch.cuda.synchronize()
    step_events = step_prof.key_averages()
    step_trace_path = output / "profiles" / f"{tag}_b{batch}_step_trace.json"
    step_prof.export_chrome_trace(str(step_trace_path))
    step_trace_mb = step_trace_path.stat().st_size / 2**20
    print(f"  [profile] 1-step c.step() done in {perf_counter()-t_s0:.2f}s (events={len(step_events)}, trace={step_trace_mb:.1f} MiB)", flush=True)

    scoped = {}
    step_aten = 0
    step_sync = {}
    step_cuda_sync = {}
    step_launch = {}
    for ev in step_events:
        n = ev.key
        if n.startswith("aten::"):
            step_aten += ev.count
        if n in ("aten::_local_scalar_dense", "aten::item", "aten::nonzero", "aten::copy_"):
            step_sync[n] = dict(count=round(ev.count * unit, 1), cpu_ms=round(ev.cpu_time_total / 1e3 * unit, 3))
        if any(s in n for s in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpy")):
            step_cuda_sync[n] = dict(count=round(ev.count * unit, 1), cpu_ms=round(ev.cpu_time_total / 1e3 * unit, 3))
        if any(l in n for l in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch")):
            step_launch[n] = dict(count=round(ev.count * unit, 1), cpu_ms=round(ev.cpu_time_total / 1e3 * unit, 3))
        if n.startswith(("m313.", "terrain.", "m312.", "m3141.", "m75.", "m771.")):
            cpu_ms = round(ev.cpu_time_total / 1e3 * unit, 3)
            self_cpu_ms = round(ev.self_cpu_time_total / 1e3 * unit, 3)
            if n not in scoped or cpu_ms > scoped[n]["cpu_ms_per_iter"]:
                scoped[n] = dict(
                    count=round(ev.count * unit, 1),
                    cpu_ms_per_iter=cpu_ms,
                    self_cpu_ms_per_iter=self_cpu_ms,
                )
    top_cpu = [
        dict(key=e.key, count=e.count, self_cpu_ms=round(e.self_cpu_time_total / 1e3, 3),
             cpu_ms=round(e.cpu_time_total / 1e3, 3))
        for e in sorted(step_events, key=lambda x: x.self_cpu_time_total, reverse=True)[:20]
    ]

    # 3) 单轮纯 PyTorch learner.update() 使用完整 CPU+CUDA Kineto Profiler 获取精确 CUDA kernel launch / sync 与 Chrome Trace
    print("  [profile] capturing 1-iter Kineto CPU+CUDA update profile...", flush=True)
    t_u0 = perf_counter()
    upd_timing = PhaseTiming(c.sim.device)
    upd_timing.on = True
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
    ) as upd_prof:
        c.learner.update(c.replay, c.snapshots, upd_timing, actor=True)
        torch.cuda.synchronize()
    upd_events = upd_prof.key_averages()
    print(f"  [profile] Kineto update done in {perf_counter()-t_u0:.2f}s (events={len(upd_events)})", flush=True)
    trace_path = output / "profiles" / f"{tag}_b{batch}_update_trace.json"
    upd_prof.export_chrome_trace(str(trace_path))

    upd_sync = {}
    upd_launch = {}
    upd_top_cuda = []
    upd_aten = 0
    for ev in upd_events:
        n = ev.key
        if n.startswith("aten::"):
            upd_aten += ev.count
        if any(s in n for s in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpy")):
            upd_sync[n] = dict(count=ev.count, cpu_ms=round(ev.cpu_time_total / 1e3, 3))
        if any(l in n for l in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch")):
            upd_launch[n] = dict(count=ev.count, cpu_ms=round(ev.cpu_time_total / 1e3, 3))
        if n.startswith(("m313.", "m75.", "m771.")):
            cuda_us = getattr(ev, "device_time_total", getattr(ev, "cuda_time_total", 0.0))
            scoped["upd:" + n] = dict(
                count=ev.count,
                cpu_ms_per_iter=round(ev.cpu_time_total / 1e3, 3),
                cuda_ms_per_iter=round(cuda_us / 1e3, 3),
            )
    for ev in sorted(upd_events, key=lambda x: getattr(x, "self_device_time_total", getattr(x, "self_cuda_time_total", 0.0)), reverse=True)[:20]:
        us = getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0))
        if us > 0:
            upd_top_cuda.append(dict(key=ev.key, count=ev.count, self_cuda_ms=round(us / 1e3, 3)))

    step_host_syncs = sum(v["count"] for k, v in step_sync.items() if k != "aten::copy_")
    step_cuda_syncs = round(sum(v["count"] for v in step_cuda_sync.values()), 1)
    step_cuda_launches = round(sum(v["count"] for v in step_launch.values()), 1)
    upd_cuda_syncs = sum(v["count"] for v in upd_sync.values())
    upd_cuda_launches = sum(v["count"] for v in upd_launch.values())
    summary = dict(
        tag=tag,
        batch=batch,
        profile_iters=profile_iters,
        applied=applied,
        syncs_per_iter=round(step_host_syncs + upd_cuda_syncs, 1),
        step_host_syncs_per_iter=round(step_host_syncs, 1),
        step_cuda_syncs_per_iter=step_cuda_syncs,
        step_kernel_launches_per_iter=step_cuda_launches,
        update_cuda_syncs_per_iter=upd_cuda_syncs,
        kernel_launches_per_iter=upd_cuda_launches,
        total_kernel_launches_per_iter=round(step_cuda_launches + upd_cuda_launches, 1),
        full_aten_ops_per_iter=round(step_aten * unit + upd_aten, 1),
        step_sync_breakdown=step_sync,
        step_cuda_sync_breakdown=step_cuda_sync,
        step_launch_breakdown=step_launch,
        update_sync_breakdown=upd_sync,
        update_launch_breakdown=upd_launch,
        cuda_modules_ms_per_iter=cuda_modules,
        scoped=scoped,
        step_top_cpu=top_cpu,
        update_top_cuda=upd_top_cuda,
    )
    out_path = output / "profiles" / f"{tag}_b{batch}_profile.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[PROFILE {tag} B{batch}] total_syncs/it={summary['syncs_per_iter']} "
        f"(step_host={summary['step_host_syncs_per_iter']}, upd_cuda={upd_cuda_syncs}) | "
        f"upd_kernel_launches={upd_cuda_launches} | aten_ops/it={summary['full_aten_ops_per_iter']}",
        flush=True,
    )
    for k, v in sorted(cuda_modules.items(), key=lambda kv: kv[1]["host_ms"], reverse=True):
        print(f"  module {k:20s} stream={v['stream_ms']:7.2f} ms/it | host={v['host_ms']:7.2f} ms/it | calls={v['calls']}", flush=True)
    for k, v in sorted(scoped.items(), key=lambda kv: kv[1]["cpu_ms_per_iter"], reverse=True)[:15]:
        print(f"  scope  {k:28s} cpu={v['cpu_ms_per_iter']:7.2f} ms/it | calls={v['count']}", flush=True)
    return summary


def run_profile(args, cfg, toggles: PerfToggles):
    batch = args.batch
    tag = args.tag
    print(f"[M7.7.1-Perf] Profile tag={tag} batch={batch} profile_iters={args.profile_iters}", flush=True)
    run_args = Namespace(output=args.output / "_tmp_prof", historical=args.historical, device=args.device)
    run_args.output.mkdir(parents=True, exist_ok=True)
    with create_m771(run_args, cfg, batch, smoke=False) as (c, saved, original, geometry):
        verify_start(c, saved, original)
        applied = apply_optimizations(c, toggles)
        c.sim.perturb_probability = 0.5
        c.sample.set_stage(1)
        c.learner.pi.requires_grad_(True).train()
        t_pre = perf_counter()
        for step in range(cfg["warmup_steps"]):
            c.step(actor=False, audit=False)
        print(f"  [profile] prefill({cfg['warmup_steps']}) done in {perf_counter()-t_pre:.1f}s", flush=True)
        t_w = perf_counter()
        _run_joint_block(c, cfg, batch, args.warmup_iters, 0, record_timing=False)
        print(f"  [profile] warmup({args.warmup_iters}) done in {perf_counter()-t_w:.1f}s", flush=True)
        return _capture_profile(c, cfg, batch, args.profile_iters, args.warmup_iters, args.output, tag, applied)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("benchmark", "profile", "equivalence", "stability", "plots", "diagnose"))
    p.add_argument("--output", type=Path, default=PROJECT / "outputs/m7_7_1_perf")
    p.add_argument("--historical", type=Path, default=Path(os.getenv("M771_HISTORICAL", PROJECT / "outputs/m7_7")))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--tag", default="T0")
    p.add_argument("--warmup-iters", type=int, default=10)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--profile-iters", type=int, default=10)
    args = p.parse_args()
    (args.output / "profiles").mkdir(parents=True, exist_ok=True)
    toggles = PerfToggles.from_env()
    torch.set_num_threads(toggles.torch_threads)
    cfg = m771_config("A", args.historical)
    if args.mode == "benchmark":
        run_benchmark(args, cfg, toggles)
    elif args.mode == "profile":
        run_profile(args, cfg, toggles)
    elif args.mode == "equivalence":
        from .m771_perf_ops import run_equivalence
        run_equivalence(args, cfg, toggles)
    elif args.mode == "stability":
        from .m771_perf_ops import run_stability
        run_stability(args, cfg, toggles)
    elif args.mode == "plots":
        from .m771_perf_ops import generate_plots
        generate_plots(args)
    elif args.mode == "diagnose":
        from .m771_perf_ops import diagnose_generator_and_trace
        diagnose_generator_and_trace(args, cfg, toggles)


if __name__ == "__main__":
    main()
