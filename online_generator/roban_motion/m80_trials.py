"""冻结协议、配对输入采集及完整 Reference 验收。"""

from collections import Counter
from dataclasses import dataclass
import csv
import json
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .collision import CollisionDiagnostics
from .m3_10 import load_configuration, make_solver
from .m3_11 import PROJECT, sync
from .m311_solver import Failure
from .m3141_validation import write_csv
from .m71_experiments import (Capture, Case, _commands, _plans, _stairs, _submission_ticks, cases, make_generator,
                              submit_available, validate_reference)
from .m77_domain import deserialize, long_courses, screen
from .m77_terrain import TreadTerrain
from .m80_ik import MODES, generator_type
from .robot import RobanModel
from .support_geometry import SupportGeometry


HISTORY = PROJECT/"outputs/m7_7/preflight"
FLAT = (0.,)*7
FAIL = {x.value: x.name for x in Failure} | {10: "KNEE_BRANCH", 11: "TERRAIN", 12: "SELF_COLLISION", 13: "STANCE_DRIFT"}
VIDEO = ("flat_short", "flat_long_stride", "flat_turn_left", "flat_spin_right", "uphill_5",
         "long_up_10_35_0.6_8_L", "long_down_03_35_0.6_8_L", "variable_up_02_31_0.84_6_R_17811",
         "grid_down_05_35_0.8_2_R")
SMOOTHNESS = (750., 20.)


def robot_solver(asset_root=None):
    if asset_root is None:
        asset_root = PROJECT.parent.parent/"PMT/library/model/roban_s22_0901"
    _, shared, _ = load_configuration(PROJECT/"configs/m3_10.yaml")
    return make_solver(RobanModel(asset_root=asset_root), shared, "C")


@dataclass(frozen=True)
class Trial:
    case: Case
    family: str
    historical: str = ""
    switches: tuple = ()


def panel(cpu, m64):
    options = [
        Trial(Case("standing", FLAT, end=80), "flat"),
        Trial(Case("flat_short", FLAT, (.10, .85, 0.), end=210), "flat"),
        Trial(Case("flat_long_stride", FLAT, (.26, 1.05, 0.), end=210), "flat"),
        Trial(Case("flat_turn_left", FLAT, (.17, 1., .19), end=210), "flat"),
        Trial(Case("flat_turn_right", FLAT, (.17, 1., -.19), end=210), "flat"),
        Trial(Case("flat_spin_left", FLAT, (0., 1., .22), end=210), "flat"),
        Trial(Case("flat_spin_right", FLAT, (0., 1., -.22), end=210), "flat"),
        Trial(Case("flat_dynamic_start_stop", FLAT, end=380), "flat", switches=(
            (1, (.14, 1., 0.)), (102, (.19, .88, -.12)), (205, (0., 1.10, .18)), (299, (0., 0., 0.)))),
    ]
    catalog = json.loads(m64.read_text())["domain"]["catalogue"]
    commands = sorted({tuple(cmd) for groups in catalog.values() for group in groups for cmd in group})
    for i, command in enumerate(commands):
        options.append(Trial(Case(f"m64_{i:03d}", FLAT, command, end=260), "flat_m64", "M6.4"))
    options += [Trial(c, "slope") for c in cases() if c.name.startswith(("uphill", "downhill", "cross"))]
    options += [Trial(_stairs(f"low_{d}_{h:02d}", .01*h, sign, 1), "single")
                for d, sign in (("up", 1), ("down", -1)) for h in range(1, 6)]
    geometry = SupportGeometry.from_collision(CollisionDiagnostics(cpu.tasks.robot), cpu.raw.sole_offset)
    domain = json.loads((HISTORY/"feasible_domain.json").read_text())
    screened = screen(geometry)
    with (HISTORY/"feasible_domain.csv").open() as f:
        original = {r["case"]: r for r in csv.DictReader(f)}
    reconstructed = {c.ref.name: c for c, _ in screened}
    reconstructed.update({c.ref.name: c for c, _ in long_courses(geometry, [
        c for c, _ in screened if original[c.ref.name]["passed"] == "1"])})
    for item in domain["accepted"]+domain["video_cases"]:
        c = deserialize(item)
        reconstructed[c.ref.name] = c
    for name, row in original.items():
        if row["passed"] != "1" and row["failure"] != "SMOOTHNESS":
            continue
        if name not in reconstructed:
            raise RuntimeError(f"未能重建 M7.7 冻结目录：{name}")
        c = reconstructed[name]
        options.append(Trial(c.ref, "random_stair" if c.ref.profile else "regular_stair",
                             "M7.7" if row["passed"] == "1" else "SMOOTHNESS"))
    assert sum(t.historical == "M7.7" for t in options) == 37
    assert sum(t.historical == "SMOOTHNESS" for t in options) == 27
    return options


def make(cpu, trials, device, mode, cfg):
    selected = [t.case for t in trials]
    # 地形库按环境编号索引，稳态期间异步 reset 可切换到另一平面。
    return make_generator(cpu, selected, device, ids=torch.arange(len(selected), device=device),
                          terrain=TreadTerrain.from_cases(selected), generator_type=generator_type(mode, cfg, expanded=True))


class Record:
    def __init__(self, g, capture=False, sampled=False, *, identities=None, levels=False):
        self.g, self.original = g, g.solver.solve_batch
        self.capture, self.sampled = capture, sampled
        self.identities, self.levels = identities, levels
        self.samples = {}
        self.totals = g.envs.new_zeros((len(g.envs), 7)) if levels else None
        g.solver.solve_batch = self

    def __call__(self, guess, target, previous, older, age, active, **kwargs):
        if self.capture:
            sync(guess.device)
            start = perf_counter()
        out = self.original(guess, target, previous, older, age, active, **kwargs)
        if self.capture:
            sync(guess.device)
            self.last_ms = 1000*(perf_counter()-start)
            self.last = out
            self.last_root_q = target.root_q
        elif self.sampled:
            self.last = out
        if self.sampled:
            self.pending = (guess, target, previous, older, age, active, kwargs)
        if self.levels:
            self.last, self.active = out, active
        return out

    def save(self, ids, ticks):
        guess, target, previous, older, age, active, kwargs = self.pending
        exact = self.identities
        selected = (((ticks % 17 == 7) | self.last.fallback_mask | self.last.local_success |
                     (active & ~self.last.success)).nonzero().flatten().tolist() if exact is None
                    else [i for i,(env,tick) in enumerate(zip(ids.tolist(),ticks.tolist(),strict=True))
                          if tick in exact.get(env, ())])
        for row in selected:
            if not bool(active[row]):
                continue
            env, tick = int(ids[row]), int(ticks[row])
            frames = self.samples.setdefault(env, {})
            if tick in frames:
                continue
            difficulty = int(self.last.fallback_mask[row])*4+int(self.last.local_success[row])*2
            if exact is not None:
                # 同一节点可能先按旧后缀求解、再随足步修订重算；复用历史采样门槛。
                level_hint=exact[env][tick]
                if difficulty!=level_hint or (difficulty==0 and tick%17!=7):
                    continue
            if exact is None and difficulty == 0 and sum(rank == 0 for rank, *_ in frames.values()) >= 10:
                continue
            if exact is None and len(frames) >= 26:
                low = min(frames, key=lambda k: frames[k][0])
                if frames[low][0] >= difficulty:
                    continue
                del frames[low]
            idx = ids.new_tensor([row])
            local = self.g.solver._target(target, idx)
            inputs = (guess[row:row+1].clone(), type(local)(*(getattr(local, k).clone()
                      for k in local.__dataclass_fields__)), previous[row:row+1].clone(), older[row:row+1].clone(),
                      age[row:row+1].clone(), active[row:row+1].clone())
            history = {k: x[row:row+1].clone() for k, x in kwargs.items()}
            frames[tick] = (difficulty, inputs, history)
            if exact is not None:
                # 固定根仍读取原目标；另存规划值只供新次任务组读取。
                self.nominals[env,tick] = self.g.nominal_root[row:row+1].clone()


def run_reference(cpu, trials, device, mode, cfg, *, wanted=(), sample=False, factory=make,
                  identities=None, levels=False, nominals=None):
    g = factory(cpu, trials, device, mode, cfg)
    choices = [t.case for t in trials]
    g.reset(g.envs, gait_commands=_commands(g, choices))
    capture = Capture(g, choices)
    capture.initial()
    measure = set(i for i, c in enumerate(choices) if c.name in wanted)
    observe = Record(g, bool(measure), sample, identities=identities, levels=levels) if (measure or sample or levels) else None
    if observe is not None:
        observe.nominals = nominals
    tracks = {i: {} for i in measure}

    def hook(ids, ticks, good, *values):
        capture(ids, ticks, good, *values)
        if levels:
            last = observe.last
            active = observe.active
            null = (last.solver_level == 2) & active if mode == "floating_nullspace_fallback" else torch.zeros_like(active)
            observe.totals.index_add_(0, ids, torch.stack((active, last.fixed_success, last.local_success,
                last.fallback_mask, null, good, last.success), -1).long())
        if measure:
            last = observe.last
            for k, (i, tick) in enumerate(zip(ids.tolist(), ticks.tolist(), strict=True)):
                if i in measure:
                    tracks[i][tick] = (int(last.iterations[k]), observe.last_ms,
                                       observe.last_root_q[k].cpu().numpy())
        if sample:
            observe.save(ids, ticks)

    g.debug = hook
    plan, present, _ = _plans(g, choices)
    scheduled = {}
    for i, t in enumerate(trials):
        for at in set(_submission_ticks(t.case)):
            scheduled.setdefault(at, []).append(i)
    switches = {}
    for i, t in enumerate(trials):
        for at, cmd in t.switches:
            switches.setdefault(at, []).append((i, cmd))
    rejected = {}
    ends = g.fk.index([c.end for c in choices])
    for control in range(max(c.end for c in choices)+1):
        active = (g.ring.head < ends) & (g.motion_failure == 0)
        if not bool(active.any()):
            break
        if control in scheduled:
            ids = g.fk.index([i for i in scheduled[control] if i not in rejected and bool(active[i])])
            if len(ids):
                result = submit_available(g, ids, plan, present)
                rejected.update((i, issue) for i, issue in zip(ids.tolist(), result.issue.tolist(), strict=True) if issue)
        if control in switches:
            ids, commands = zip(*switches[control])
            g.set_commands(g.fk.index(ids), g.fk.tensor(commands))
        ready = g.ensure_future()
        ok = active & ready
        if rejected:
            ok &= ~torch.isin(g.envs, g.fk.index(list(rejected)))
        g.step_training(ok, refill=False)
    bundle = capture.bundle()
    g.debug = None
    if observe is not None:
        g.solver.solve_batch = observe.original
    fail = {f.environment: f for f in g.failures()}
    records = []
    for i, t in enumerate(trials):
        c = t.case
        n = int(g.ring.head[i])
        fault = fail.get(i)
        # 同一头节点上将来窗可能略早报告终点以后的故障；终点内未完成才计作失败。
        if n == c.end and fault and fault.tick > c.end:
            fault = None
        detail = fault.detail if fault else rejected.get(i, "")
        reason = fault.reason.name if fault else "SUBMISSION" if i in rejected else "" if n == c.end else "UNSERVED"
        row = dict(solver=mode, case=c.name, family=t.family, historical=t.historical,
                   steps=c.end, consumed=n, passed=0, failure=reason, first_bad_tick=fault.tick if fault else "",
                   detail=detail, ik_detail=FAIL.get(detail, "") if mode != MODES[0] and reason == "IK" else "",
                   stride=c.command[0], cadence=c.command[1], yaw_rate=c.command[2],
                   rise_cm=100*c.surface[-1], levels=c.levels[1])
        if levels:
            row.update(zip(("attempted", "fixed_success", "level2_success", "sqp_called",
                            "null_called", "published", "ik_valid"), observe.totals[i].tolist(), strict=True))
            if mode == "floating_nullspace_fallback":
                assert row["sqp_called"] == 0
        d = bundle.get(c.name)
        if d is not None:
            d = bundle[c.name] = {k: v if k in ("surface", "limits") else v[:c.end+1] for k, v in d.items()}
            root, joint = d["root_position"], d["joint_position"]
            err = np.linalg.norm(root-d["root_guide"], axis=-1)
            delta = np.diff(joint[:, 1:13], axis=0)
            flips = (delta[:-1]*delta[1:] < 0) & (np.abs(delta[:-1]) > .015) & (np.abs(delta[1:]) > .015)
            row.update(root_rmse_mm=1000*np.sqrt(np.mean(err**2)), root_correction_mm=1000*err.max(),
                       root_xy_step_mm=1000*np.linalg.norm(np.diff(root[:, :2], axis=0), axis=-1).max(initial=0.),
                       leg_flip_frames=int(flips.any(-1).sum()),
                       level_switches=int(np.count_nonzero(np.diff(d["level"]))),
                       foot_prefix_mm=1000*np.linalg.norm(d["sole_position"]-d["target_position"], axis=-1).max(),
                       prefix_a_joint=np.abs(np.diff(joint, n=2, axis=0)).max(initial=0.)/.02**2,
                       prefix_jerk_joint=np.abs(np.diff(joint, n=3, axis=0)).max(initial=0.)/.02**3)
            if i in measure:
                entries = [tracks[i].get(j, (0, np.nan, None)) for j in range(len(root))]
                d["iterations"] = np.array([v[0] for v in entries])
                d["solver_batch_ms"] = np.array([v[1] for v in entries])
                ref_rot = np.stack([d["root_quaternion"][j] if v[2] is None else v[2] for j, v in enumerate(entries)])
                d["nominal_q"] = ref_rot
                row["root_rot_deg"] = float(np.rad2deg((Rotation.from_quat(d["root_quaternion"], scalar_first=True)*
                    Rotation.from_quat(ref_rot, scalar_first=True).inv()).magnitude().max()))
            if not reason:
                row.update(validate_reference(cpu.tasks.robot, d, c, actual_root=True))
                contact = d["contact"]
                timing = all(contact[lift, side] and not contact[lift+1, side] and contact[land, side] and
                             not contact[land-1, side] for side, _, _, _, lift, land in c.aims)
                independent = bool(row["kinematics"] and timing)
                if c.aims:
                    independent &= bool(contact[-1].all())
                smooth = row["a_joint"] <= SMOOTHNESS[0] and row["root_xy_step_mm"] <= SMOOTHNESS[1]
                row.update(passed=int(independent and smooth),
                           failure="" if independent and smooth else "SMOOTHNESS" if independent else "INDEPENDENT")
        records.append(row)
    fields = {"time","root_position","root_quaternion","joint_position","sole_position","target_position",
              "root_guide","iterations","solver_batch_ms","nominal_q"}
    if levels:
        fields.update(("level","foot_clearance"))
    return records, {name:{k:v for k,v in data.items() if k in fields}
                     for name,data in bundle.items() if name in wanted}, observe.samples if sample else {}


def artifact(output, name, directories=None):
    return output/(directories or {}).get(name, "")/name


def write_summary(output, rows, directories=None):
    write_csv(artifact(output,"feasible_domain_comparison.csv",directories), rows)
    keys = ("solver", "case", "family", "historical", "passed", "consumed", "first_bad_tick", "failure",
            "root_rmse_mm", "root_rot_deg", "root_correction_mm", "root_xy_step_mm", "root_v_z", "root_a_z",
            "v_joint", "a_joint", "jerk_joint", "prefix_a_joint", "prefix_jerk_joint", "leg_flip_frames", "level_switches")
    write_csv(artifact(output,"continuity_comparison.csv",directories), [{k: r.get(k, "") for k in keys} for r in rows])
    counts = Counter((r["solver"], r["family"], r["failure"] or "PASS", r["ik_detail"]) for r in rows)
    write_csv(artifact(output,"failure_breakdown.csv",directories), [dict(solver=a, family=b, failure=c, detail=d, count=n)
                                              for (a, b, c, d), n in sorted(counts.items())])
