"""M6.3 原始起姿重放、多方向包络和滚动窗口验收。"""

from __future__ import annotations

import csv
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import torch

from .m3_11 import PROJECT, sync
from .m3_7 import _write_table
from .m311_kinematics import euler
from .m311_replay import ReferenceSnapshot, SnapshotValues, VersionedSnapshotReplay, snapshot_values
from .m311_solver import DT, Failure
from .m312_bench import configuration, local_limits, settings
from .m312_media import archive, snapshot
from .m313_reference import FUTURE
from .m313_temporal import TemporalGenerator


FAULT = (.19634631762348348, .926471236130868, .10053074800126849)
MODES = ("forward", "turn", "spin", "backward")
FORWARD = (.14, .20), (5/6, 10/9), (0., 0.)
ACTUAL = (FORWARD, ((.14, .20), (.92, 10/9), (.10, .20)),
          ((0., 0.), (1.05, 10/9), (.10, .24)), ((-.10, -.08), (5/6, 10/9), (0., 0.)))
EXTRA = (FORWARD, ((.14, .20), (5/6, 10/9), (.20, .24)),
         ((0., 0.), (5/6, 1.05), (.10, .24)), ((-.14, -.10), (5/6, 10/9), (0., 0.)))
STAND = (0., 0., 0.)


@dataclass(frozen=True)
class Case:
    name: str
    mode: str
    command: tuple[float, float, float]
    seconds: float
    pose: int = 0
    domain: str = "actual"
    finite: bool = False
    switches: tuple = ()

    @property
    def end(self):
        return round(self.seconds/DT)


class M63ReferenceGenerator(TemporalGenerator):
    """复现 SuperMimic 的四步收步和同一规划调用，不加载 RL 依赖。"""

    def __init__(self, cpu, batch, device, *, robust=True, capture=True, revision="A"):
        cfg = configuration()
        backend = cfg["ik"]["cuda_backend"] if torch.device(device).type == "cuda" else "torch"
        super().__init__(cpu, PROJECT/cfg["prior"], batch, device=device, backend=backend, settings=settings(cfg),
                         local_limits=local_limits(cfg), future=86, protect=26, refill=10, capture=capture,
                         robust=robust, revision=revision)
        if self.block_graph is not None:
            self.block_graph.limit = 16
        self.finite = torch.zeros_like(self.envs, dtype=torch.bool)

    def _predict(self, scope, tail, count):
        state = self.gait_history.read(scope, tail)
        command, toes, finite = self.planned[scope], self.toes[scope], self.finite[scope]
        states, nodes = [], []
        for _ in range(count+2*self.root.look):
            third = (state.completed == 2) & (state.kind > 0) & (state.tick+1 == state.end)
            stop = finite & ((state.completed >= 3) | third)
            state, foot = self.gait.advance(state, torch.where(stop[:, None], 0., command), toes)
            states.append(state)
            nodes.append(foot)
        return states, nodes


def origins(g):
    """与 SuperMimic 的 FP32 姿态矩阵往返保持同一标称首帧。"""
    rows = []
    for clip in ("F1", "F2", "F3"):
        with np.load(PROJECT/f"outputs/m3_7_1/forward/{clip}/reference.npz", allow_pickle=False) as data:
            p, r, j = (g.fk.tensor(data[k][:1]).float() for k in ("root_position", "root_quaternion", "joint_position"))
        normal = torch.nn.functional.normalize
        w, x, y, z = normal(normal(r)).unbind(-1)
        a, b, c = 1-2*(y*y+z*z), 1-2*(x*x+z*z), 1-2*(x*x+y*y)
        w0 = torch.sqrt((1+a+b+c).clamp_min(1e-10))/2
        torch._assert_async(((w0 > w.abs()*.9999) & (w0 > .9)).all(), "标称起姿已离开原矩阵转换分支")
        r2 = normal(torch.stack((w0, ((2*(y*z+w*x))-(2*(y*z-w*x)))/(4*w0),
                                  ((2*(x*z+w*y))-(2*(x*z-w*y)))/(4*w0),
                                  ((2*(x*y+w*z))-(2*(x*y-w*z)))/(4*w0)), -1))
        rows.append(g.fk.pack(p.double(), euler(r2.double()), j.double())[0])
    return torch.stack(rows)


def draws(rng, mode, n, *, domain=ACTUAL):
    limits = np.asarray(domain)[np.asarray(mode)]
    lo, hi = limits[..., 0], limits[..., 1]
    result = rng.uniform(lo, hi, size=(n, 3))
    if np.broadcast_to(np.isin(mode, (1, 2)), (n,)).any():
        result[:, 2] = np.minimum(result[:, 2], .25/(np.ceil(50/result[:, 1])*DT))
        result[:, 2] *= rng.choice((-1, 1), n)
    return result


def regression_cases(seed):
    rng = np.random.default_rng(seed)
    opposite = (*FAULT[:2], -FAULT[2])
    for sign, command in (("plus", FAULT), ("minus", opposite)):
        for t in (12, 25, 60, 120):
            yield Case(f"fault_{sign}_{t}", "turn", command, t, domain="fault")
    yield Case("fault_four_step", "turn", FAULT, 5.52, domain="fault", finite=True)
    nearby = ((.19, .20), (.92, .95), (.10, .115))
    for side in (1, -1):
        for i, (length, frequency, yaw) in enumerate(rng.uniform(*np.asarray(nearby).T, size=(52, 3))):
            yield Case(f"near_{side:+d}_{i:02d}", "turn", (length, frequency, side*yaw), 25,
                       domain="nearby")


def fixed_cases(seed):
    rng = np.random.default_rng(seed)
    for label, domain in (("actual", ACTUAL), ("extend", EXTRA)):
        for mode, bounds in enumerate(domain):
            if label == "extend" and mode == 0:
                continue
            name = MODES[mode]
            axes = tuple(np.unique(np.linspace(a, b, 3)) for a, b in bounds)
            for i, (l, f, w, sign) in enumerate(product(*axes, (-1, 1) if mode in (1, 2) else (1,))):
                if w*float(np.ceil(50/f))*DT <= .25+1e-9:
                    yield Case(f"{label}_{name}_grid_{i:02d}", name, (l, f, w*sign), 30, domain=label)
            for i, cmd in enumerate(draws(rng, mode, 12, domain=domain)):
                yield Case(f"{label}_{name}_rand_{i:02d}", name, tuple(cmd), 60, domain=label)
    long_cases = ((.16, 1., 0.), (.195, .96, .16), (.195, .96, -.16),
                  (0., 1.08, .20), (0., 1.08, -.20), (-.09, .95, 0.))
    modes = (0, 1, 1, 2, 2, 3)
    for i, (mode, cmd) in enumerate(zip(modes, long_cases, strict=True)):
        for pose in range(3):
            yield Case(f"long_{i}_{pose}", MODES[mode], cmd, 120, pose)


def dynamic_cases(seed, *, exclude_backward=False):
    rng = np.random.default_rng(seed)
    orders = ((0, 1, 1, 0, 2, 0, 3, 2, 3, 0), (3, 2, 1, 3, 0, 2, 3, 0, 1, 2),
              (2, 0, 3, 1, 1, 2, 3, 2, 0, 3), (1, 2, 0, 1, 3, 0, 3, 2, 1, 0))
    for i, order in enumerate(orders):
        if exclude_backward:
            order = tuple(mode for mode in order if mode != 3)
        for seconds in (60, 120):
            period = 5 if seconds == 60 else 4.5
            seq = order if seconds == 60 else order+order[1:]+order[1:7]
            selected = draws(rng, np.array(seq), len(seq))
            for j, m in enumerate(seq):
                if m in (1, 2):
                    selected[j, 2] = abs(selected[j, 2])*(-1)**(i+j)
            events = tuple((round(k*period/DT), tuple(cmd)) for k, cmd in enumerate(selected) if k > 0)
            yield Case(f"dynamic_{i}_{seconds}", "dynamic", tuple(selected[0]), seconds, i%3, switches=events)


def _capture(g, ids):
    r = g.ring
    first, episodes = r.head[ids], r.episode[ids]
    selection = g.provider.get_future(ids, first, torch.arange(FUTURE+1, device=g.fk.device), episode_id=episodes)
    state = g.gait_history.read(ids, selection.tick)
    swing = state.completed.remainder(2)[..., None] == g.gait.side
    goals = torch.where(swing[..., None], state.goal[..., None, :], state.stance)
    return ReferenceSnapshot(first, episodes, selection.version,
                             snapshot_values(selection.frame, state.stance, state.stance_since, goals)), selection.valid


def _equals(a, b):
    return all(torch.equal(x, y) for x, y in zip((*a[:3], *a.values), (*b[:3], *b.values), strict=True))


class Audit:
    """全量轨迹量在设备上批量取样，按块计算差分并保留三帧历史。"""

    def __init__(self, g, cases):
        self.g, self.cases = g, cases
        self.samples, self.kept = [], []
        self.rows = [dict() for _ in cases]
        self.touch = np.zeros((len(cases), 2), dtype=int)
        self.last_side = np.full(len(cases), -1)
        self.travel = np.zeros((len(cases), 2))
        self.lift = np.zeros((len(cases), 2, 3))
        self.anchor = self.center_origin = self.stance_origin = None
        self.heading = np.zeros(len(cases))

    def take(self):
        g = self.g
        i = g.ring.head
        f = g.ring.frames.read(g.envs, i)
        p = g.feet_history.read(g.envs, i)
        value = torch.cat((f.root_position, f.root_orientation, f.joint_position, f.foot_position.flatten(1),
                           f.foot_orientation.flatten(1), f.contacts, f.phase_unwrapped[:, None], p.sole.flatten(1),
                           p.sole_q.flatten(1), p.center, f.swing_progress, i[:, None]), dim=1)
        self.samples.append(value)
        if len(self.samples) >= 160:
            self.flush()

    def flush(self):
        if not self.samples:
            return
        a = torch.stack(self.samples).cpu().numpy()
        self.samples.clear()
        cut = len(self.kept)
        a = np.concatenate((self.kept, a), axis=0) if cut else a
        self.kept = a[-3:].copy()
        low, high = (x[self.g.fk.motor].cpu().numpy() for x in (self.g.solver.original.lower, self.g.solver.original.upper))
        lim = self.g.fk.speed_limit.cpu().numpy()
        if self.anchor is None:
            self.anchor = a[0, :, :3].copy()
            self.center_origin = a[0, :, 59:62].copy()
            self.stance_origin = a[0, :, 28:34].reshape(-1, 2, 3).copy()
        for i, r in enumerate(self.rows):
            x = a[:, i]
            ticks = x[:, -1]
            is_new = np.r_[ticks[0] == 0 and cut == 0, np.diff(ticks) == 1]
            fresh = is_new.copy()
            fresh[:cut] = False
            if not fresh.any():
                continue
            root, quat, q = x[:, :3], x[:, 3:7], x[:, 7:28]
            foot = x[:, 28:34].reshape(-1, 2, 3)
            orient = x[:, 34:42].reshape(-1, 2, 4)
            contact, phase = x[:, 42:44].astype(bool), x[:, 44]
            goal = x[:, 45:51].reshape(-1, 2, 3)
            goal_q = x[:, 51:59].reshape(-1, 2, 4)
            center, progress = x[:, 59:62], x[:, 62:64]
            def peak(key, v):
                r[key] = max(r.get(key, 0.), float(np.max(v, initial=0.)))
            def add(key, v):
                r[key] = r.get(key, 0)+int(v)
            def angle(u, v):
                sign = np.where((u*v).sum(-1, keepdims=True) < 0, -1., 1.)
                return 4*np.arctan2(np.linalg.norm(u-sign*v, axis=-1), np.linalg.norm(u+sign*v, axis=-1))
            peak("foot_m", np.linalg.norm(foot[fresh]-goal[fresh], axis=-1))
            peak("foot_rad", angle(orient[fresh], goal_q[fresh]))
            peak("swing_z_peak_m", foot[..., 2][fresh][~contact[fresh]])
            mid = fresh[:, None] & ~contact & (progress >= .45) & (progress <= .55)
            if mid.any():
                r["mid_swing_min_z_m"] = min(r.get("mid_swing_min_z_m", np.inf), float(foot[..., 2][mid].min()))
            peak("plan_center_xy_from_start_m", np.linalg.norm(center[fresh, :2]-self.center_origin[i, :2], axis=-1))
            dist = np.linalg.norm(foot[fresh, 0]-foot[fresh, 1], axis=-1)
            r["sole_separation_min_m"] = min(r.get("sole_separation_min_m", np.inf), float(dist.min()))
            relative = np.diff(foot[fresh], axis=1)[:, 0, :2]
            h = center[fresh, 2]
            signed_width = relative[:, 0]*np.sin(h)-relative[:, 1]*np.cos(h)
            r["lateral_separation_min_m"] = min(r.get("lateral_separation_min_m", np.inf), float(signed_width.min()))
            add("position_violations", ((q[fresh] < low-1e-12) | (q[fresh] > high+1e-12)).sum())
            peak("root_xy_from_start_m", np.linalg.norm(root[fresh, :2]-self.anchor[i, :2], axis=-1))
            heading = np.arctan2(2*(quat[:, 0]*quat[:, 3]+quat[:, 1]*quat[:, 2]),
                                 1-2*(quat[:, 2]**2+quat[:, 3]**2))
            first = fresh[1:]
            self.heading[i] += float(((np.diff(heading)+np.pi)%(2*np.pi)-np.pi)[first].sum())
            r["root_yaw_deg"] = float(np.rad2deg(self.heading[i]))
            r["guide_yaw_deg"] = float(np.rad2deg(center[-1, 2]-self.center_origin[i, 2]))
            v = abs(np.diff(q, axis=0))/DT
            add("speed_violations", (v[first] > lim+1e-10).sum())
            add("phase_errors", ((np.diff(phase)[first] < -1e-10) | (np.diff(phase)[first] >= np.pi)).sum())
            peak("joint_v_rad_s", v[first])
            peak("root_xy_step_m", np.linalg.norm(np.diff(root[:, :2], axis=0)[first], axis=-1))
            peak("root_z_step_m", abs(np.diff(root[:, 2])[first]))
            peak("root_rot_step_rad", angle(quat[1:][first], quat[:-1][first]))
            stance = contact[1:] & contact[:-1] & first[:, None]
            peak("stance_drift_m", np.linalg.norm(np.diff(foot, axis=0), axis=-1)[stance])
            # 在窗口批次之间保留该支撑段的落脚锚，区分逐帧滑移与累计漂移。
            touchdown = contact & np.vstack((np.ones(2, dtype=bool), ~contact[:-1])) & fresh[:, None]
            anchor_idx = np.maximum.accumulate(np.where(touchdown, np.arange(len(a))[:, None], -1), axis=0)
            anchors = np.where(anchor_idx[..., None] >= 0, foot[anchor_idx, np.arange(2)], self.stance_origin[i])
            peak("stance_run_drift_m", np.linalg.norm(foot-anchors, axis=-1)[fresh[:, None] & contact])
            self.stance_origin[i] = anchors[-1]
            for n, key in ((2, "joint_acc_rad_s2"), (3, "joint_jerk_rad_s3")):
                use = fresh[n:].copy()
                for shift in range(1, n):
                    use &= is_new[n-shift:len(a)-shift]
                peak(key, abs(np.diff(q, n=n, axis=0)[use])/DT**n)
            lift = contact[:-1] & ~contact[1:] & first[:, None]
            land = ~contact[:-1] & contact[1:] & first[:, None]
            for k in np.flatnonzero((lift | land).any(-1)):
                for side in np.flatnonzero(lift[k]):
                    self.lift[i, side] = foot[k, side]
                for side in np.flatnonzero(land[k]):
                    add("alternation_errors", side == self.last_side[i])
                    self.last_side[i] = side
                    self.touch[i, side] += 1
                    self.travel[i, side] += np.linalg.norm(foot[k+1, side, :2]-self.lift[i, side, :2])

    def results(self):
        self.flush()
        for i, r in enumerate(self.rows):
            for side, prefix in enumerate(("left", "right")):
                count = self.touch[i, side]
                r[prefix+"_touchdowns"] = int(count)
                r[prefix+"_swing_xy_mean_m"] = float(self.travel[i, side]/count) if count else 0.
        return self.rows


def _failrow(f):
    return dict(env=f.environment, episode=f.episode, failed_tick=f.tick, failed_phase=f.phase,
                failed_length=f.command[0], failed_frequency=f.command[1], failed_yaw=f.command[2],
                code=f.code.value, reason=f.code.name)


def _levels(g):
    attempted, direct, xyz, sqp, published = g.solver.level_counts.tolist()
    result = dict(attempted=attempted, direct=direct, xyz=xyz, sqp=sqp, published=published,
                  invalid=attempted-published, retried=int(g.duplicates), resets=int(g.accounting[1]))
    if g.solver.branch_consistent:
        result.update(zip(("branch_guard", "seed_retry", "seed_accepted"), g.solver.branch_counts.tolist(), strict=True))
    if g.solver.smooth_local:
        result.update(zip(("slew_retry", "slew_accepted"), g.solver.smooth_counts.tolist(), strict=True))
    return result


@torch.no_grad()
def execute(cpu, cases, device, *, robust, capture=True, keep=(), audit=True, label="", observe=None,
            neutral=False, revision="A"):
    """失败环境保留现场并停止消费；其余环境继续，按原计划长度统计。"""
    sync(device)
    started = perf_counter()
    g = M63ReferenceGenerator(cpu, len(cases), device, robust=robust, capture=capture, revision=revision)
    g.finite[:] = g.envs.new_tensor([c.finite for c in cases], dtype=torch.bool)
    if observe is not None:
        observe.bind(g)
    start = None if neutral else origins(g)[[c.pose for c in cases]]
    g.reset(g.envs, start, g.fk.tensor([c.command for c in cases]))
    end = g.envs.new_tensor([c.end for c in cases])
    served = g.ensure_future()
    selected = g.envs.new_tensor(keep)
    records, changes, pending = [], [], {}
    events = defaultdict(list)
    for env, c in enumerate(cases):
        for tick, cmd in c.switches:
            events[tick].append((env, cmd))
    sums = Audit(g, cases) if audit else None
    version_errors, windows = 0, 0
    for i in range(int(end.max())+1):
        if i in events:
            ids = g.envs.new_tensor([env for env, _ in events[i]])
            cmds = g.fk.tensor([cmd for _, cmd in events[i]])
            good = served[ids]
            ids, cmds = ids[good], cmds[good]
            event_head = g.ring.head[ids].clone()
            offsets = torch.arange(g.protect+1, device=device)
            prev = g.provider.get_future(ids, event_head, offsets)
            old_version = g.ring.revision[ids].clone()
            g.set_commands(ids, cmds)
            served = g.ensure_future()
            new = g.provider.get_future(ids, event_head, offsets)
            version_errors += int((new.version != prev.version).sum())+int(not all(
                torch.equal(x, y) for x, y in zip(prev.frame, new.frame, strict=True)))
            for env, cmd, h, rev in zip(ids.tolist(), cmds.tolist(), event_head.tolist(), old_version.tolist(), strict=True):
                accepted = tuple(cmd)
                row = dict(case=cases[env].name, request_tick=h, publication_tick=int(g.ring.tail[env]),
                           old_version=rev, version=int(g.ring.revision[env]), earliest_effect_tick=h+g.protect+1,
                           effective_tick=-1, length=cmd[0], frequency=cmd[1], yaw=cmd[2])
                if row["version"] != rev+1:
                    version_errors += 1
                pending[env] = accepted, row
                changes.append(row)
        if pending:
            ids = g.envs.new_tensor(list(pending))
            accepted = g.fk.tensor([item[0] for item in pending.values()])
            state = g.ring.frames.read(ids, g.ring.head[ids])
            for env in ids[(state.active_command == accepted).all(-1)].tolist():
                _, row = pending.pop(env)
                row["effective_tick"] = int(g.ring.head[env])
                version_errors += int(row["effective_tick"] < row["earliest_effect_tick"])
        if observe is not None:
            observe.sample(g, i)
        if sums is not None:
            sums.take()
        if keep:
            records.append(snapshot(g, selected))
        if i % 401 == 0:
            ids = g.envs[served & (g.ring.head < end)]
            snap, valid = _capture(g, ids)
            version_errors += int((~valid).sum()) + int((snap.versions.diff(dim=1) < 0).sum())
            windows += int(valid.sum())
        active = served & (g.ring.head < end)
        if not bool(active.any()):
            break
        g.step_training(active, refill=False)
        served = g.ensure_future()
        if i and i % 1200 == 0:
            print(f"{label}: 已执行 {i+1} 步，完成或失效 {int((~active).sum())}/{len(cases)}", flush=True)
    stats = _levels(g)
    sync(device)
    stats |= dict(seconds=perf_counter()-started, consumed=int(g.ring.head.sum()), audited_nodes=windows,
                  version_errors=version_errors)
    failures = {f.environment: _failrow(f) for f in g.failures()}
    rows = []
    values = sums.results() if sums is not None else [{} for _ in cases]
    for i, (case, info) in enumerate(zip(cases, values, strict=True)):
        h = int(g.ring.head[i])
        ok = (h == case.end and i not in failures and info.get("foot_m", 0.) <= 1e-4 and
              info.get("foot_rad", 0.) <= .001 and info.get("stance_run_drift_m", 0.) <= .0002 and
              not any(info.get(k, 0) for k in ("position_violations", "speed_violations", "phase_errors", "alternation_errors")))
        rows.append(dict(case=case.name, mode=case.mode, domain=case.domain, pose=case.pose, length=case.command[0],
                         frequency=case.command[1], yaw=case.command[2], expected_tick=case.end, end_tick=h,
                         accepted=int(ok), **failures.get(i, dict(code=0, failed_tick=-1)), **info))
    recorded = archive(records) if records else None
    return rows, stats, changes, recorded


def _memory(device):
    if torch.device(device).type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    return dict(torch_peak_mib=torch.cuda.max_memory_allocated(device)/2**20,
                reserved_peak_mib=torch.cuda.max_memory_reserved(device)/2**20, device_used_mib=(total-free)/2**20)


_ONLINE_STATE = ("request", "planned", "failure", "failure_tick", "failure_commands", "failure_phase",
                 "stitch_tick", "stitch", "metrics", "standing", "toes", "accounting", "duplicates", "finite",
                 "plan_start", "plan_end", "plan_revision")
_RING_STATE = ("head", "tail", "episode", "revision", "slot_tick", "slot_version")
_RING_FIELDS = ("gait_history", "feet_history", "trajectory", "plan_gait", "plan_feet")
_POOL_STATE = ("pointer", "tags", "owner", "map", "links", "copied", "requested")


def _pressure_tensors(g, pool):
    """只保存逻辑时钟、暖启和票据存储；CUDA Graph 下次按设备重新捕获。"""
    values = {k: getattr(g, k) for k in _ONLINE_STATE}
    values.update((f"ring.{k}", getattr(g.ring, k)) for k in _RING_STATE)
    values.update((f"pool.{k}", getattr(pool, k)) for k in _POOL_STATE)
    values.update((k, getattr(g, k).data) for k in _RING_FIELDS)
    return values | dict(frames=g.ring.frames.data, replay=tuple(pool.data),
                         levels=g.solver.level_counts, branches=g.solver.branch_counts,
                         smooth=g.solver.smooth_counts)


def _restore_pressure_tensors(g, pool, saved):
    for name, dst in _pressure_tensors(g, pool).items():
        if name == "smooth" and name not in saved and not g.solver.smooth_local:
            continue
        src = saved[name]
        for a, b in zip(dst if isinstance(dst, tuple) else (dst,), src if isinstance(src, tuple) else (src,), strict=True):
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"压力检查点张量形状或类型不符：{name}")
            a.copy_(b)


@torch.no_grad()
def pressure(cpu, device, count, steps, seed, *, robust=True, mixed=True, capture=True, on_progress=None,
             revision="A", stable_protocol=False, profile=None, checkpoint=None, resume=False, checkpoint_every=1000,
             exclude_backward=False):
    config = (str(device), count, steps, seed, robust, mixed, capture, revision, stable_protocol)
    if exclude_backward:
        config += ("no_backward",)
    saved = None
    if checkpoint is not None and checkpoint.exists():
        if not resume:
            raise FileExistsError(f"已有未完成压力检查点 {checkpoint}；用 --resume 续跑或另选输出位置")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["format"] != 1 or saved["config"] != config or not 0 < saved["step"] < steps:
            raise ValueError("压力检查点与本次设备、版本或测试配置不符")
    g = M63ReferenceGenerator(cpu, count, device, robust=robust, capture=capture, revision=revision)
    rng = np.random.default_rng(seed)
    ids = g.envs
    initial = origins(g)
    # 训练域在产生指令之前确定：转弯与旋转保留两个偏航符号，仅不抽平移步长为负的模式。
    choice = lambda size: draws(rng, rng.integers(0, 3 if exclude_backward else 4, size) if mixed else 0, size)
    if saved is None:
        g.reset(ids, initial[rng.integers(0, 3, count).tolist()], g.fk.tensor(choice(count)))
        served = g.ensure_future()
        audited = tracked = torch.arange(min(count, 16), device=device)
    else:
        served, audited, tracked = (saved[k].to(device) for k in ("served", "audited", "tracked"))
    base, _ = _capture(g, tracked)
    pool = VersionedSnapshotReplay(base, 19, g.ring.capacity, pool_frames=19*(FUTURE+1)+FUTURE+1)
    waiting = deque()
    offsets = torch.arange(g.protect+1, device=device)
    reset_due = rng.integers(18, 48, count)*13
    switch_due = rng.integers(10, 25, count)*17
    fields = tuple(g.ring.frames.kind._fields.index(k) for k in ("phase_unwrapped", "quality"))
    failures = {f.environment: dict(control=0, **_failrow(f)) for f in g.failures()}
    windows = version_errors = exact = switches = 0
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stats0 = _levels(g)
    graph = g.block_graph
    captures0, capture_s0 = (graph.capture_count, graph.capture_s) if graph else (0, 0.)
    head = g.ring.head
    score = torch.zeros(5, dtype=torch.long, device=device)
    phase = head.new_zeros(count, dtype=g.fk.dtype)
    worst_device = _memory(device).get("device_used_mib", 0.)
    previous_stats = {}
    offset_tick = 0
    if saved is not None:
        _restore_pressure_tensors(g, pool, saved["tensors"])
        pool.ptr, pool.size = saved["replay_meta"]
        for index, snap in saved["waiting"]:
            first, episode, version = (x.to(device) for x in snap[:3])
            waiting.append((index, ReferenceSnapshot(first, episode, version, SnapshotValues(*(x.to(device) for x in snap[3])))))
        rng.bit_generator.state = saved["rng"]
        reset_due, switch_due = saved["reset_due"].numpy(), saved["switch_due"].numpy()
        windows, version_errors, exact, switches, worst_device = saved["counters"]
        failures, stats0, previous_stats = saved["failures"], saved["stats0"], saved["statistics"]
        score, phase = saved["score"].to(device), saved["phase"].to(device)
        offset_tick = saved["step"]
    start = perf_counter()

    def record(i, complete):
        sync(device)
        elapsed = perf_counter()-start+previous_stats.get("seconds", 0.)
        stats = {k: v-stats0[k] for k, v in _levels(g).items()}
        consumed, neg, jump, inactive_steps, bad_ticks = score.tolist()
        stats |= dict(batch=count, vector_steps=i, target_steps=steps, complete=int(complete), consumed=consumed,
                      seconds=elapsed, failed_envs=len(failures), consumer_missing=inactive_steps,
                      phase_errors=neg+jump, version_errors=version_errors+bad_ticks, verified_snapshots=exact,
                      checked_window_nodes=windows, dynamic_requests=switches, initial_invalid=stats0["invalid"],
                      generation_nodes_per_s=stats["published"]/elapsed, valid_control_nodes_per_s=consumed/elapsed,
                      graph_captures=(graph.capture_count-captures0 if graph else 0)+previous_stats.get("graph_captures", 0),
                      graph_capture_s=(graph.capture_s-capture_s0 if graph else 0.)+previous_stats.get("graph_capture_s", 0.),
                      variant=("M3.14" if revision == "A" else revision) if robust else "M3.13-R2",
                      commands="mixed" if mixed else "forward",
                      **_memory(device))
        stats["observed_device_peak_mib"] = max(worst_device, stats.get("device_used_mib", 0.))
        for name in ("torch_peak_mib", "reserved_peak_mib"):
            if name in stats:
                stats[name] = max(stats[name], previous_stats.get(name, 0.))
        return stats, list(failures.values())

    def verify_snapshot(index, expected):
        rows = torch.full_like(expected.first, index)
        return _equals(pool.load(rows, torch.arange(len(expected.first), device=device)), expected)

    for i in range(offset_tick+1, steps+1):
        if mixed and i % 13 == 0:
            rows = np.flatnonzero(reset_due == i)
            selection = ids[rows]
            reset_due[rows] += rng.integers(32, 80, len(rows))*13
            switch_due[rows] = ((i//17)+rng.integers(12, 24, len(rows)))*17
            good = served[selection]
            active_ids = selection[good]
            p0 = np.where(rows < 16, rows%3, rng.integers(0, 3, len(rows)))
            with torch.profiler.record_function("m3141.reset") if profile else nullcontext():
                g.reset(active_ids, initial[p0.tolist()][good], g.fk.tensor(choice(len(rows)))[good])
            phase[active_ids] = 0.
        if mixed and i % 17 == 0:
            rows = np.flatnonzero(switch_due == i)
            selection = ids[rows]
            switch_due[rows] += rng.integers(12, 23, len(rows))*17
            use = served[selection] & (head[selection] > 26)
            idx = selection[use]
            before = g.provider.get_future(idx, head[idx], offsets)
            # 配对模式先为原始事件抽签，后按可用环境过滤；失败不能改变其它环境的随机输入。
            commands = g.fk.tensor(choice(len(selection)))[use] if stable_protocol else g.fk.tensor(choice(len(idx)))
            g.set_commands(idx, commands)
            serv = g.ensure_future()
            after = g.provider.get_future(idx, head[idx], offsets)
            version_errors += int((before.version != after.version).sum())
            version_errors += int(not all(torch.equal(a, b) for a, b in zip(before.frame, after.frame, strict=True)))
            switches += len(idx)
        else:
            serv = g.ensure_future()
        for fault in g.failures() if not bool(serv.all()) else ():
            if fault.environment not in failures:
                failures[fault.environment] = dict(control=i, **_failrow(fault))
        served = serv
        g.step_training(served, refill=False)
        head = g.ring.head
        slots = head.remainder(g.ring.capacity)
        current = g.ring.frames.data[fields[0]][ids, slots]
        delta = current-phase
        score[0] += served.sum()
        score[1] += ((delta < -1e-10) & served).sum()
        score[2] += ((delta >= torch.pi) & served).sum()
        score[3] += (~served).sum()
        score[4] += ((g.ring.slot_tick[ids, slots] != head) & served).sum()
        phase = current
        if i % 29 == 0:
            # 采样旧票据跨越重规划、异步复位和环回，逐字段与冻结副本比较。
            served = g.ensure_future()
            if not bool(served.all()):
                for fault in g.failures():
                    failures.setdefault(fault.environment, dict(control=i, **_failrow(fault)))
            if not bool(served[audited].all()):
                while waiting:
                    index, prior = waiting.popleft()
                    same = verify_snapshot(index, prior)
                    exact += int(same)*len(prior.first)
                    version_errors += int(not same)
                audited = ids[served][:16]
            with torch.profiler.record_function("m3141.snapshot") if profile else nullcontext():
                snap, valid = _capture(g, audited)
            if len(audited) and bool(valid.all()):
                if not torch.equal(audited, tracked):
                    pool = VersionedSnapshotReplay(snap, 19, g.ring.capacity, pool_frames=20*(FUTURE+1))
                    tracked = audited
                windows += int(valid.sum())
                version_errors += int((snap.versions.diff(dim=1) < 0).sum())
                ref_row = pool.ptr
                pool.add(snap)
                waiting.append((ref_row, snap))
            if len(waiting) >= 13:
                old_row, old = waiting.popleft()
                same = verify_snapshot(old_row, old)
                exact += int(same)*len(old.first)
                version_errors += int(not same)
        if profile is not None:
            profile.step()
        if i % checkpoint_every == 0 and i < steps:
            worst_device = max(worst_device, _memory(device).get("device_used_mib", 0.))
            row, faults = record(i, False)
            print(f"B{count} {i}/{steps}，隔离 {len(failures)}，{row['seconds']:.1f} s", flush=True)
            if checkpoint is not None:
                before_save = perf_counter()
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(dict(format=1, config=config, step=i, tensors=_pressure_tensors(g, pool),
                                replay_meta=(pool.ptr, pool.size), counters=(windows, version_errors, exact, switches, worst_device),
                                waiting=[(index, (*snap[:3], tuple(snap.values))) for index, snap in waiting],
                                rng=rng.bit_generator.state, reset_due=torch.from_numpy(reset_due), switch_due=torch.from_numpy(switch_due),
                                score=score, phase=phase, served=served, audited=audited, tracked=tracked,
                                stats0=stats0, failures=failures, statistics=row), tmp)
                tmp.replace(checkpoint)
                start += perf_counter()-before_save
            if on_progress is not None:
                on_progress(row, faults)
    return record(steps, True)


@torch.no_grad()
def historical(cpu, device, *, capture=True, revision="A", baseline_revision=None):
    from .m310_experiment import random_commands, scripted_commands

    from .m3_10 import load_configuration

    old, _, _ = load_configuration(PROJECT/"configs/m3_10.yaml")
    rows = []
    # 从同一 M3.10 O1–O6 脚本复现 M3.13 的六条直行和启停轨迹。
    for names in (("O1", "O2", "O3", "O4", "O5", "O6"),):
        cases = []
        for name in names:
            entry = old["cases"][name]
            emit = scripted_commands(entry["commands"]) if "commands" in entry else random_commands(entry)
            duration = entry["duration_s"]
            events = tuple((tick, c) for tick in range(1, round(duration/DT)+1) if (c := emit(tick)) is not None)
            cases.append(Case(name, "forward", emit(0), duration, pose=0, switches=events))
        indices = tuple(range(len(cases)))
        _, _, _, base = execute(cpu, cases, device, robust=baseline_revision is not None, capture=capture, keep=indices,
                                audit=False, label="R0 基线", neutral=True, revision=baseline_revision or "A")
        new, _, _, fixed = execute(cpu, cases, device, robust=True, capture=capture, keep=indices, label="R0 候选",
                                   neutral=True, revision=revision)
        for i, row in enumerate(new):
            last = min(row["end_tick"]+1, len(base["tick"]))
            vals = {k+"_diff_max": float(np.abs(base[k][:last, i]-fixed[k][:last, i]).max())
                    for k in ("root_position", "root_quaternion", "joints", "joint_velocity", "actual_feet", "target_feet",
                              "contacts", "unwrapped_phase") if k != "contacts"}
            vals["contact_mismatches"] = int(np.count_nonzero(base["contacts"][:last, i] != fixed["contacts"][:last, i]))
            rows.append(row | vals | dict(base_valid=int(base["valid"][:last, i].all())))
    return rows


def coverage(cpu, device, args, output, phase):
    if phase == "historical":
        _write_table(output/"straight.csv", historical(cpu, device, capture=not args.eager))
        return
    cases = list({"regress": regression_cases, "fixed": fixed_cases, "dynamic": dynamic_cases}[phase](args.seed))
    if args.quick:
        cases = cases[:6] if phase != "fixed" else list(cases[::max(1, len(cases)//20)])
        cases = [Case(c.name, c.mode, c.command, min(c.seconds, 12), c.pose, c.domain, c.finite,
                      tuple(s for s in c.switches if s[0] < 550)) for c in cases]
    all_rows, levels, events = [], [], []
    sizes = defaultdict(list)
    for c in cases:
        # 长度分组避免已完成环境占用整段轨迹缓冲。
        sizes[c.seconds].append(c)
    if args.duration:
        selected = set(args.duration)
        if selected.difference(sizes) or phase == "dynamic" or args.quick:
            raise ValueError("--duration 仅支持完整 R1/R2 的已有时长")
        if (output/f"{phase}_counts.csv").exists():
            with (output/f"{phase}_counts.csv").open() as f:
                levels = [r for r in csv.DictReader(f) if float(r["duration_s"]) not in selected]
            with (output/f"{phase}.csv").open() as f:
                all_rows = [r for r in csv.DictReader(f) if int(r["expected_tick"]) not in {round(t/DT) for t in selected}]
        sizes = {t: cases for t, cases in sizes.items() if t in selected}
    for length, group in sizes.items():
        if phase == "regress" and not args.quick:
            same = [c for c in group if c.domain == "fault" and c.seconds <= 12]
            if same:
                base, stats, _, _ = execute(cpu, same, device, robust=False, capture=not args.eager, label=f"旧故障 {length}s")
                all_rows.extend(dict(variant="M3.13-R2", **r) for r in base)
                levels.append(dict(variant="M3.13-R2", duration_s=length, cases=len(same), **stats))
        rows, stats, changes, _ = execute(cpu, group, device, robust=True, capture=not args.eager,
                                           label=f"{phase} {length}s")
        all_rows.extend(dict(variant="M3.14", **r) for r in rows)
        levels.append(dict(variant="M3.14", duration_s=length, cases=len(group), **stats))
        events.extend(changes)
        print(f"{phase} {length}s: {sum(r['accepted'] for r in rows)}/{len(rows)} 通过；{stats}", flush=True)
        for r in rows:
            if not r["accepted"]:
                print("失败", *(r[k] for k in ("case", "length", "frequency", "yaw", "end_tick", "code")), flush=True)
        _write_table(output/f"{phase}.csv", all_rows)
        _write_table(output/f"{phase}_counts.csv", levels)
        if events:
            _write_table(output/"command_latency.csv", events)
