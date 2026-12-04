"""实验配置、同源生成器与不强制逐步同步的模块计时。"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from functools import cache
import inspect
import os
import subprocess
import sys
from time import perf_counter

import torch
import yaml

from .m3_11 import PROJECT
from .m311_solver import DT
from .m312_bench import configuration as configuration312, local_limits, online, settings
from .m313_reference import FUTURE
from .m313_temporal import TemporalGenerator


def configuration():
    config = yaml.safe_load((PROJECT/"configs/m3_13.yaml").read_text())
    block = config["reference"]
    contract = block["bptt"]+block["goal_frames"]*round(block["goal_dt"]/DT)
    if config["control_dt"] != DT or contract != FUTURE:
        raise ValueError("配置必须保持 50 Hz 和完整 BPTT 查询跨度")
    original = configuration312()["online"]
    window = (block["future"], block["protect"], block["temporal_block"])
    expected = (original["future_frames"], original["protected_frames"], original["refill_frames"])
    if window != expected or block["previous"] != 23:
        raise ValueError("配置必须保留 M3.12 的前瞻、历史和承诺保护窗口")
    return config


def engine(cpu, batch, device, *, temporal, capture=True):
    config = configuration312()
    backend = config["ik"]["cuda_backend"] if torch.device(device).type == "cuda" else "torch"
    if not temporal:
        return online(config, cpu, batch, device, backend=backend)
    stage = config["online"]
    return TemporalGenerator(cpu, PROJECT/config["prior"], batch, device=device, backend=backend,
                             settings=settings(config), local_limits=local_limits(config),
                             future=stage["future_frames"], protect=stage["protected_frames"],
                             refill=stage["refill_frames"], capture=capture, sparse=True)


def guard(device):
    if torch.device(device).type != "cuda" or os.getenv("M313_CONTAINER_IDLE_CHECKED") == "1":
        return
    processes = subprocess.check_output(["ps", "-eo", "args"], text=True)
    if any("tools/run_m51_training.sh _supervise" in cmd and cmd.startswith(("bash ", "/sbin/docker-init ", "systemd-inhibit "))
           for cmd in processes.splitlines()):
        raise RuntimeError("M5.1 调度器仍在运行，当前实验须等待完整训练任务结束")
    if any(" -m supermimic.integration.m51_evaluation final" in cmd and cmd.split()[0].rsplit("/", 1)[-1].startswith("python")
           for cmd in processes.splitlines() if cmd.split()):
        raise RuntimeError("M5.1 最终评估正在使用 GPU")
    from .m3_11 import check_cuda
    check_cuda(device)


class PhaseTiming:
    """模块时间使用单流 CUDA Events，采集墙钟只在整段边界同步。"""

    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.on = True
        self.events = []
        self.host = defaultdict(float)
        self.calls = defaultdict(int)

    @contextmanager
    def phase(self, name):
        if not self.on:
            yield
            return
        start = perf_counter()
        if self.cuda:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
        with torch.profiler.record_function("m313."+name):
            yield
        if self.cuda:
            b.record()
            self.events.append((name, a, b))
        self.host[name] += perf_counter()-start
        self.calls[name] += 1

    def results(self):
        device = defaultdict(float)
        if self.cuda:
            torch.cuda.synchronize()
        for name, a, b in self.events:
            device[name] += a.elapsed_time(b)/1e3
        return [dict(module=name, calls=count, host_s=self.host[name],
                     stream_s=device[name] if self.cuda else None) for name, count in self.calls.items()]


@cache
def _reward_sections():
    from supermimic.roban_task import RobanFootMDP
    from .m312_rollout import _hands

    fn = RobanFootMDP.reward
    lines, first = inspect.getsourcelines(fn)

    def line(prefix):
        return next(first+i for i, source in enumerate(lines) if source.lstrip().startswith(prefix))

    return fn.__code__, _hands.__code__, (
        ("actual_state_fk", line("fp,fR,fv=self.motion.feet"), line("raw, epos, valid")),
        ("foot_reward", line("raw, epos, valid"), line("slip = raw.pop")),
        ("actual_state_fk", line("bp,bR,_,bw=self.kin.forward"), line("centers=bp")),
        ("collision_reward", line("centers=bp"), line("target = self._reward_pd_target")),
        ("collision_reward", line("collision=-(penetration"), line("prior=torch.zeros_like")),
        ("hand_reward", line("current = torso_local_points"), line("if self.stance_foot_terms:")),
    )


@contextmanager
def profile_reward_sections(timing):
    """在独立 Profiler 区间定位原奖励的内联计算，保留其实现及参数。"""
    code, hands_code, sections = _reward_sections()
    original_trace = sys.gettrace()
    active = None
    name = None

    def local_trace(frame, event, _):
        nonlocal active, name
        if event not in ("line", "return", "exception"):
            return local_trace
        part = next((key for key, a, b in sections if a <= frame.f_lineno < b), None) if event == "line" else None
        if part != name:
            if active is not None:
                active.__exit__(None, None, None)
            name = part
            active = timing.phase(part) if part is not None else None
            if active is not None:
                active.__enter__()
        return local_trace

    def choose_trace(frame, event, _):
        if event != "call":
            return None
        if frame.f_code is code:
            return local_trace
        if frame.f_code is not hands_code:
            return None
        part = timing.phase("legacy_reference_fk")
        part.__enter__()

        def finish(_, event, __):
            if event == "return":
                part.__exit__(None, None, None)
            return finish

        return finish

    try:
        sys.settrace(choose_trace)
        yield
    finally:
        sys.settrace(original_trace)
        if active is not None:
            active.__exit__(None, None, None)
