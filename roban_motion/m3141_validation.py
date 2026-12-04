"""同输入复核、故障期回放及 M3.14.1 验收。"""
from __future__ import annotations

import csv
from contextlib import contextmanager
import importlib.util
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .m3_11 import PROJECT
from .m3_7 import _write_table
from .m311_kinematics import euler
from .m311_solver import DT
from .m314_experiments import (FAULT, Case, draws, dynamic_cases, execute, fixed_cases,
                               historical, pressure, regression_cases)

BASE = PROJECT/"outputs/m3_14/validation"


@contextmanager
def frozen_qp(revision):
    """A 的配对计时用归档原 QP，排除新版诊断与 Cholesky 检查的同步开销。"""
    if revision != "A":
        yield
        return
    from . import m311_planning, m311_solver

    key = "roban_motion._frozen_m314_qp"
    with TemporaryDirectory(prefix="roban-m3141-a-") as work:
        bundle = PROJECT/"outputs/m3_14/baseline/m3.14_source.bundle"
        subprocess.run(["git", "clone", "--quiet", "--branch", "m3.14", str(bundle), work], check=True)
        spec = importlib.util.spec_from_file_location(key, Path(work)/"roban_motion/m311_qp.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
        original = m311_solver.qp_batch, m311_planning.qp_batch
        m311_solver.qp_batch = m311_planning.qp_batch = module.qp_batch
        try:
            yield
        finally:
            m311_solver.qp_batch, m311_planning.qp_batch = original
            del sys.modules[key]


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    """用同目录临时文件原子提交一张结果表，已有阶段不会被半次写入破坏。"""
    tmp = path.with_suffix(".tmp")
    _write_table(tmp, rows)
    tmp.replace(path)


def _mode(cmd):
    l, _, w = cmd
    return "turn" if w and l else "spin" if w else "backward" if l < 0 else "forward"


def fault_episodes(seed=314, *, source=None, paired=False):
    """按冻结压测的抽签顺序恢复初态和改令；用已记下的拒绝决定旧版抽签资格。"""
    original = read_csv(source if source is not None else BASE/"pressure_failures.csv")
    for batch in sorted({int(row["batch"]) for row in original}):
        relevant = [r for r in original if int(r["batch"]) == batch]
        rng = np.random.default_rng(seed)
        modes = 3 if all(r.get("protocol") == "paired_no_backward" for r in relevant) else 4
        pick = lambda n: draws(rng, rng.integers(0, modes, n), n)
        pose = rng.integers(0, 3, batch)
        first = pick(batch)
        reset_at = rng.integers(18, 48, batch)*13
        switch_at = rng.integers(10, 25, batch)*17
        head = np.zeros(batch, dtype=int)
        episode = np.full(batch, 2, dtype=int)
        valid = np.ones(batch, dtype=bool)
        history = [[] for _ in range(batch)]
        event = defaultdict(list)
        for r in relevant:
            event[int(r["control"])].append(r)
        for tick in range(1, max(event)+1):
            if tick % 13 == 0:
                rows = np.flatnonzero(reset_at == tick)
                reset_at[rows] += rng.integers(32, 80, len(rows))*13
                switch_at[rows] = tick//17+rng.integers(12, 24, len(rows))
                switch_at[rows] *= 17
                good = valid[rows]
                seats = np.where(rows < 16, rows % 3, rng.integers(0, 3, len(rows)))
                cmd = pick(len(rows))
                selected = rows[good]
                pose[selected], first[selected] = seats[good], cmd[good]
                head[selected] = 0
                episode[selected] += 1
                for j in selected:
                    history[j] = []
            if tick % 17 == 0:
                rows = np.flatnonzero(switch_at == tick)
                switch_at[rows] += rng.integers(12, 23, len(rows))*17
                use = valid[rows] & (head[rows] > 26)
                selected = rows[use]
                commands = pick(len(rows))[use] if paired else pick(len(selected))
                for j, command in zip(selected, commands, strict=True):
                    history[j].append((int(head[j]), tuple(command)))
            for r in event.get(tick, ()):
                j, failed = int(r["env"]), int(r["failed_tick"])
                if episode[j] != int(r["episode"]):
                    raise RuntimeError("压测档案 Episode 与种子不一致")
                actual = tuple(float(r[f"failed_{key}"]) for key in ("length", "frequency", "yaw"))
                events = tuple(history[j])
                if actual != tuple(first[j]) and not any(command == actual for _, command in events):
                    raise RuntimeError(f"压力轨迹 B{batch}/{j} 的指令未在枚举中")
                yield Case(f"B{batch}_env{j}_tick{failed}", _mode(actual), tuple(first[j]), (failed+100)*DT,
                           int(pose[j]), "pressure", switches=events), r
                valid[j] = False
            head += valid


def prior_failures():
    for name in ("regress", "fixed"):
        for r in read_csv(BASE/f"{name}.csv"):
            if r["accepted"] == "0" and r["variant"] == "M3.14":
                cmd = tuple(float(r[k]) for k in ("length", "frequency", "yaw"))
                yield Case(r["case"], r["mode"], cmd, int(r["expected_tick"])*DT, int(r["pose"]), "frozen_failure")


def representative(*, exclude_backward=False):
    third = (.165, .95, .12) if exclude_backward else (-.09, .95, 0.)
    script = ((110, (.16, 1., -.16)), (220, (0., 1.08, .20)), (330, third),
              (435, (.17, 1., 0.)))
    cases = [Case("F0", "turn", FAULT, 12.), Case("opposite", "turn", (*FAULT[:2], -FAULT[2]), 12.),
            Case("spin", "spin", (0., 1.08, .20), 12.), Case("backward", "backward", (-.09, .95, 0.), 12.),
            Case("dynamic", "dynamic", (.17, 1., 0.), 12., switches=script)]
    return [c for c in cases if c.command[0] >= 0] if exclude_backward else cases


class FrameTrace:
    """只给单环境诊断采集层级，避免污染批量计时。"""

    def __init__(self):
        self.level, self.errors, self.qp = {}, {}, []

    def bind(self, g):
        self.g = g
        solver = self.solver = g.solver.solve_batch

        def observe(guess, target, previous, older, age, eligible, **kw):
            result = solver(guess, target, previous, older, age, eligible, **kw)
            if bool(eligible[0]):
                tick = int(age[0])
                self.level[tick] = int(result.solver_level[0])
                self.errors[tick] = (bool(target.reachable[0]), int(result.failure[0]))
            return result

        def sqp(stage, **v):
            if not bool(v["active"][0]):
                return
            tick = int(v["age"][0])
            if not 350 <= tick <= 435:
                return
            row = dict(tick=tick, stage=stage, iteration=int(v["iteration"][0]), damping=float(v["damping"][0]))
            if stage == "sqp":
                qp = v.get("qp_diagnostics")
                if qp is not None:
                    row.update(primal=float(qp.primal_error[0]), kkt=float(qp.kkt_error[0]),
                               regularization=float(qp.regularization[0]), qp_iterations=int(qp.iterations[0]))
                row["qp_accepted"] = int(v["qp"][0])
            else:
                row.update(alpha=v["alpha"], cost=float(v["cost"][0]), decrease=float(v["decrease"][0]),
                           accepted=int(v["accept"][0]))
            self.qp.append(row)

        g.solver.solve_batch = observe
        g.solver.original.trace = sqp
        self.prior = {}

    def unbind(self):
        self.g.solver.solve_batch = self.solver
        self.g.solver.original.trace = None
        self.g = self.solver = None

    def sample(self, g, _):
        tick = int(g.ring.head[0])
        if tick not in self.prior:
            self.prior[tick] = g.trajectory.read(g.envs, g.ring.head).posture[0, g.fk.motor].cpu().numpy().copy()


def profile_quality(cpu, data, count, trace):
    j = data["joints"][:count, 0]
    prior = np.stack([trace.prior[i] for i in range(count)])
    result = {}
    for k, data0 in [("velocity", np.diff(j, axis=0)/DT), ("accel", np.diff(j, n=2, axis=0)/DT**2),
                     ("jerk", np.diff(j, n=3, axis=0)/DT**3), ("prior", j-prior)]:
        values = np.abs(data0).flatten()
        if not len(values):
            continue
        result.update({f"{k}_{name}": float(v) for name, v in zip(("rms", "p95", "p99", "peak"),
                      (np.sqrt(np.mean(values**2)), *np.quantile(values, [.95, .99]), values.max()), strict=True)})
        if k in ("accel", "jerk"):
            tick, col = np.unravel_index(np.argmax(np.abs(data0)), data0.shape)
            tick += 2 if k == "accel" else 3
            result.update({f"{k}_joint": cpu.tasks.robot.joint_names[col], f"{k}_tick": tick,
                           f"{k}_phase": data["unwrapped_phase"][tick, 0], f"{k}_level": trace.level.get(tick, 1)})
    knee = j[:, [4, 10]]
    result.update(negative_knees=int((knee < -.01).sum()), flips=int(((knee[1:] < 0) != (knee[:-1] < 0)).sum()),
                  near_speed_limit=float((np.abs(np.diff(j, axis=0))/DT >= .98*cpu.tasks.robot.velocity_limits).mean()),
                  level_transitions=int(np.count_nonzero(np.diff([trace.level.get(i, 1) for i in range(count)]))))
    return result


def solve_cases(cpu, device, revision, cases, capture):
    return execute(cpu, cases, device, robust=True, capture=capture, revision=revision, label=revision)


class GuidanceProof:
    """只在单 Episode 的高度 QP 拒绝时用独立线性规划复核原约束。"""

    def __init__(self):
        self.by_tick = {}
        self.rejected = {}

    def bind(self, g):
        from scipy.optimize import linprog
        from . import m311_planning

        self.g = g
        self.plan = g.root.plan
        self.solve = g.solver.solve_batch
        orig_qp = m311_planning.qp_batch

        def plan(*args):
            height = {}

            def capture(hessian, gradient, matrix, low, high, active, **kw):
                result = orig_qp(hessian, gradient, matrix, low, high, active, **kw)
                if bool(active[0] & ~result.success[0]):
                    a, lo, hi = (t[0].cpu().numpy() for t in (matrix, low, high))
                    u, l = np.isfinite(hi), np.isfinite(lo)
                    proof = linprog(np.zeros(a.shape[1]), A_ub=np.concatenate((a[u], -a[l])),
                                    b_ub=np.concatenate((hi[u], -lo[l])), bounds=(None, None), method="highs")
                    height.update(height_qp_primal=float(result.primal_error[0]), height_lp_feasible=int(proof.success),
                                  height_lp_status=int(proof.status))
                return result

            m311_planning.qp_batch = capture
            try:
                result = self.plan(*args)
            finally:
                m311_planning.qp_batch = orig_qp
            start = int(args[-2][0])+1
            for j in (~result.reachable[0]).nonzero().flatten().tolist():
                self.by_tick[start+j] = dict(guide_reachable=0, **height)
            return result

        def solve(guess, target, prev, older, age, active, **kw):
            got = self.solve(guess, target, prev, older, age, active, **kw)
            if bool(active[0] & ~got.success[0]):
                tick = int(age[0])
                row = dict(guide_reachable=int(target.reachable[0])) | self.by_tick.get(tick, {})
                row.update({k: float(getattr(got, k)[0]) for k in (
                    "foot_position_error", "foot_orientation_error", "box_error", "ground_z", "collision_depth", "support_drift")})
                self.rejected[tick] = row
            return got

        g.root.plan, g.solver.solve_batch = plan, solve

    def sample(self, g, _):
        pass

    def unbind(self):
        self.g.root.plan, self.g.solver.solve_batch = self.plan, self.solve
        self.g = self.plan = self.solve = None


def replay_endurance(cpu, device, out, capture=True, *, names=None):
    path = out/"endurance_root_replay.csv"
    rows = read_csv(path)
    done = {(r["case"], r["device"]) for r in rows}
    for case, source in fault_episodes(source=out/"endurance_failures.csv", paired=True):
        if source["code"] != "9" or (names and case.name not in names) or (case.name, device) in done:
            continue
        proof = GuidanceProof()
        revision = source["revision"]
        result, _, _, _ = execute(cpu, [case], device, robust=True, revision=revision, capture=capture, observe=proof)
        row = result[0]
        rows.append(dict(case=case.name, device=device, revision=revision, pressure_tick=int(source["failed_tick"]),
                         replay_tick=row["failed_tick"], accepted=row["accepted"], code=row["code"],
                         **proof.rejected.get(row["failed_tick"], {})))
        proof.unbind()
        write_csv(path, rows)
        print(rows[-1], flush=True)


def diagnose(cpu, device, versions, out, capture=True, *, all_modes=False, resume=False, selected=None):
    seen = set(versions)
    cases = selected if selected is not None else representative() if all_modes else representative()[:1]
    names = {c.name for c in cases}
    traces = [r for r in read_csv(out/"fault_frames.csv") if resume or not (r["device"] == device and r["revision"] in seen)]
    sqp_details = [r for r in read_csv(out/"sqp_steps.csv") if resume or not (r["device"] == device and r["revision"] in seen)]
    quality = [r for r in read_csv(out/"motion_quality.csv") if resume or not (r["device"] == device and r["revision"] in seen and r["case"] in names)]
    done = {(r["revision"], r["device"], r["case"]) for r in quality}
    for rev in versions:
        for case in cases:
            if (rev, device, case.name) in done:
                continue
            probe = FrameTrace()
            rows, counts, _, data = execute(cpu, [case], device, robust=True, keep=(0,), observe=probe,
                                             revision=rev, label=f"{rev}/{case.name}", capture=capture)
            row = rows[0]
            count = row["end_tick"]+1
            quality.append(dict(revision=rev, device=device, **row, **counts, **profile_quality(cpu, data, count, probe)))
            if case.name == "F0":
                q = data["joints"][:count, 0]
                v = np.diff(q, axis=0, prepend=q[:1])/DT
                a = np.diff(v, axis=0, prepend=v[:1])/DT
                jerk = np.diff(a, axis=0, prepend=a[:1])/DT
                g = probe.g
                inds = np.arange(350, min(436, count))
                root, quat = (g.fk.tensor(data[k][inds, 0]) for k in ("root_position", "root_quaternion"))
                angles = euler(quat)
                sole_j = g.fk.jacobian(g.fk.configuration(g.fk.pack(root, angles, g.fk.tensor(q[inds]))), angles, sole=True)
                columns = g.solver.chains.columns
                sig = torch.stack([torch.linalg.svdvals(sole_j[:, k, :, columns[k]]) for k in range(2)], dim=1).cpu().numpy()
                for i, singular in zip(inds, sig, strict=True):
                    traces.append(dict(revision=rev, device=device, tick=i, t=i*DT, level=probe.level.get(i, 1),
                        phase=data["unwrapped_phase"][i, 0], left_contact=int(data["contacts"][i, 0, 0]),
                        right_contact=int(data["contacts"][i, 0, 1]), knee=q[i, 10], knee_prior=probe.prior[i][10],
                        knee_velocity=v[i, 10], knee_accel=a[i, 10], knee_jerk=jerk[i, 10],
                        root_offset_m=np.linalg.norm(data["root_position"][i, 0]-data["guide"][i, 0]),
                        left_sigma=singular[0, -1], right_sigma=singular[1, -1],
                        left_condition=singular[0, 0]/max(singular[0, -1], 1e-16),
                        right_condition=singular[1, 0]/max(singular[1, -1], 1e-16)))
                sqp_details.extend(dict(revision=rev, device=device, **s) for s in probe.qp)
                write_csv(out/"fault_frames.csv", traces)
                if sqp_details:
                    write_csv(out/"sqp_steps.csv", sqp_details)
            write_csv(out/"motion_quality.csv", quality)
            probe.unbind()
            print(rev, case.name, row["accepted"], row["failed_tick"], counts["sqp"], flush=True)


def grouped(cpu, device, cases, rev, path, capture=True, *, resume=False, trace_changes=False):
    all_rows = [r for r in read_csv(path) if r["revision"] == rev and r["device"] == device] if resume else []
    done = {r["case"] for r in all_rows}
    groups = defaultdict(list)
    for case in cases:
        if case.name not in done:
            # 故障事件有不同截止时刻，用同一批保持原停止规则和独立暖启。
            tag = "diagnostic" if case.domain == "pressure" else case.seconds
            groups[tag].append(case)
    events = []
    for tag, batch in groups.items():
        rows, stats, changes, _ = solve_cases(cpu, device, rev, batch, capture)
        all_rows.extend(dict(revision=rev, device=device, version_errors=stats["version_errors"], **r) for r in rows)
        events.extend(changes)
        print(rev, tag, sum(r["accepted"] for r in rows), "/", len(rows), stats, flush=True)
        write_csv(path, all_rows)
        if trace_changes and events:
            latency = path.with_name("command_latency.csv")
            previous = [r for r in read_csv(latency) if r["case"] in done] if resume else []
            write_csv(latency, [*previous, *events])


def endurance(cpu, args, versions, out, *, long=False):
    file = out/("endurance.csv" if long else "benchmark.csv")
    bad_file = out/("endurance_failures.csv" if long else "benchmark_failures.csv")
    steps = args.steps or (10000 if long else 420)
    protocol = "paired_no_backward" if args.exclude_backward else "paired"
    done = [r for r in read_csv(file) if r["device"] == args.device and int(r["target_steps"]) == steps
            and int(r["seed"]) == args.seed and r["protocol"] == protocol] if args.resume else []
    faults = [r for r in read_csv(bad_file) if r["device"] == args.device and int(r["target_steps"]) == steps
              and int(r["seed"]) == args.seed and r.get("protocol", "paired") == protocol] if args.resume else []
    for batch in ([512] if long else args.batch):
        workloads = ["mixed"] if long or args.only_mixed else ["forward", "mixed"]
        for rev in versions:
            for mode in workloads:
                key = lambda r: (str(r["batch"]), r["revision"], r["commands"])
                now = (str(batch), rev, mode)
                if any(key(r) == now and int(r["complete"]) for r in done):
                    continue
                done = [r for r in done if key(r) != now]
                faults = [r for r in faults if (str(r["batch"]), r["revision"], r.get("commands")) != now]

                def save(row, bad):
                    tagged = dict(revision=rev, protocol=protocol, device=args.device, seed=args.seed, **row)
                    failed = [dict(batch=batch, revision=rev, commands=mode, protocol=protocol, device=args.device,
                                   target_steps=steps, seed=args.seed, **r) for r in bad]
                    write_csv(file, [*done, tagged])
                    if faults or failed or bad_file.exists():
                        write_csv(bad_file, [*faults, *failed])
                    return tagged, failed

                with frozen_qp(rev):
                    checkpoint = out/".endurance_state.pt" if long else None
                    row, bad = pressure(cpu, args.device, batch, steps, args.seed, revision=rev, mixed=mode=="mixed",
                                        capture=not args.eager, on_progress=save, stable_protocol=True,
                                        checkpoint=checkpoint, resume=args.resume, exclude_backward=args.exclude_backward)
                tagged, failed = save(row, bad)
                if checkpoint is not None:
                    checkpoint.unlink(missing_ok=True)
                done.append(tagged)
                faults.extend(failed)
                print(tagged, flush=True)


def profile_gpu(cpu, args, out):
    """小窗口记录设备时间和主机自耗时；不混入 420 步吞吐。"""
    rows = []
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    for rev in ("A", "E"):
        def collect(p):
            for event in p.key_averages():
                if event.key.startswith(("m31", "cudaLaunchKernel", "cudaStreamSynchronize", "cudaGraphLaunch")):
                    rows.append(dict(revision=rev, batch=64, key=event.key, calls=event.count,
                                     cpu_total_us=event.cpu_time_total, cpu_self_us=event.self_cpu_time_total,
                                     gpu_total_us=event.device_time_total, gpu_self_us=event.self_device_time_total))
        with frozen_qp(rev), torch.profiler.profile(activities=activities,
                schedule=torch.profiler.schedule(wait=0, warmup=1, active=12, repeat=1, skip_first=234),
                on_trace_ready=collect) as p:
            pressure(cpu, args.device, 64, 248, args.seed, revision=rev, capture=not args.eager,
                     stable_protocol=True, profile=p)
    if rows:
        write_csv(out/"gpu_profile.csv", rows)
