"""复验原始 Root Guidance，使用独立 MuJoCo 测量所有归档帧。"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .m3_10 import distribution
from .m3_11 import PROJECT, _sample_tasks, sync
from .m3_7 import _write_table
from .m310_online import _IndependentFrameCheck
from .m311_kinematics import BatchedKinematics, qrot
from .m311_solver import DT
from .m312_ik import HybridIK, IKSettings, norms
from .reference import MotionReference


# P0 采用原 SQP 的足恢复阈值，P1 到 P3 对应实际控制精度消融。
PRECISIONS = {"P0": (2e-12, 2e-11), "P1": (1e-6, 1e-5),
              "P2": (1e-5, 1e-4), "P3": (1e-4, 1e-3)}


def archived(old):
    for case, entry in old["cases"].items():
        ref = MotionReference.load(PROJECT/"outputs/m3_10"/entry["directory"]/"reference.npz")
        yield case, ref


def metrics(prefix, values):
    return {f"{prefix}_{key}": value for key, value in distribution(values).items() if key != "count"}


class IndependentFK(_IndependentFrameCheck):
    """使用独立 MjData、MuJoCo 足位姿、地面高度和原模型窄相碰撞距离。"""

    def measure(self, q, p, r, target_p, target_r, *, geometry=True):
        data, robot = self.data, self.robot
        n = len(q)
        actual_p, actual_r = np.empty((n, 2, 3)), np.empty((n, 2, 4))
        ground, depth = np.full(n, np.nan), np.full(n, np.nan)
        for i in range(n):
            data.qpos[:3], data.qpos[3:7], data.qpos[robot.qpos_indices] = p[i], r[i], q[i]
            mujoco.mj_kinematics(robot.mj, data)
            feet_p, feet_r = data.xpos[self.foot_ids], data.xquat[self.foot_ids]
            actual_r[i] = feet_r
            for j in range(2):
                actual_p[i, j] = self.raw.sole_positions(feet_p[j], feet_r[j], j)
            if geometry:
                ground[i] = min(self.collision.geom_min_z(g, data)
                                for ids in self.collision.foot_geom_ids.values() for g in ids)
                depth[i] = max(0., *(-mujoco.mj_geomDistance(robot.mj, data, a, b, 1.0, None)
                                      for a, b, _ in self.collision.pairs))
        angle = (Rotation.from_quat(actual_r.reshape(-1, 4), scalar_first=True)
                 * Rotation.from_quat(target_r.reshape(-1, 4), scalar_first=True).inv()).magnitude().reshape(n, 2)
        position = np.linalg.norm(actual_p-target_p, axis=-1)
        return actual_p, actual_r, position, angle, ground, depth


def support_drift(p, contacts, episodes=None):
    """支撑段以该段开始的实际脚位为锚，分别统计单步与累计最大漂移。"""
    same = np.ones(len(p)-1, dtype=bool) if episodes is None else episodes[1:] == episodes[:-1]
    continuous = contacts[1:] & contacts[:-1] & same[:, None]
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    index = np.arange(len(p))[:, None]
    anchors = np.maximum.accumulate(np.where(np.vstack((np.ones(2, dtype=bool), ~continuous)), index, 0), axis=0)
    drift = np.linalg.norm(p-p[anchors, np.arange(2)], axis=-1)
    return step[continuous].max(initial=0.), drift[contacts].max(initial=0.)


def root_rows(case, ref):
    d = ref.diagnostics
    delta = ref.root_position-d["root_prior_position"]
    angle = (Rotation.from_quat(ref.root_quaternion, scalar_first=True)
             * Rotation.from_quat(d["root_prior_quaternion"], scalar_first=True).inv()).as_euler("xyz")
    commands = d["active_command"]
    changes = np.r_[True, (commands[1:] != commands[:-1]).any(-1)]
    last_change = np.maximum.accumulate(np.where(changes, np.arange(len(changes)), 0))
    contacts = ref.left_contact.astype(int)+ref.right_contact.astype(int)
    groups = {"all": np.ones(len(delta), bool), "single": contacts == 1, "double": contacts == 2,
              "start_stop": np.isin(d["gait_state"], ["STARTING", "STOPPING"]),
              "standing": d["gait_state"] == "STANDING",
              "turn": abs(commands[:, -1]) > 0, "backward": commands[:, 0] < 0,
              "first_second_after_command": np.arange(len(delta))-last_change < 50,
              "variable_frequency": (commands[:, 1] > 0.) & (abs(commands[:, 1]-1.) > .01)}
    values = np.column_stack((np.linalg.norm(delta[:, :2], axis=-1), delta[:, 2], angle,
                              np.linalg.norm(delta, axis=-1), np.linalg.norm(angle, axis=-1)))
    axes = ("xy_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad", "xyz_m", "rotation_rad")
    for name, mask in groups.items():
        if not mask.any():
            continue
        for axis, v in zip(axes, values[mask].T, strict=True):
            yield dict(case=case, group=name, quantity=axis, frames=mask.sum(), signed_mean=v.mean(),
                       signed_min=v.min(), signed_max=v.max(),
                       conspicuous=int((abs(v) > (.001 if axis.endswith("_m") else .01)).sum()),
                       **metrics("absolute", abs(v)))


@torch.no_grad()
def feasibility(old, cpu, output):
    fk = BatchedKinematics(cpu)
    checker = IndependentFK(cpu)
    cfg = IKSettings(iterations=24, position_m=1e-9, orientation_rad=1e-8,
                     damping=2e-5, dtype=torch.float64)
    ik = HybridIK(fk, cpu, settings=cfg, fallback=False)
    chains, cols = ik.chains, ik.chains.columns
    root, rows = [], []
    for case, ref in archived(old):
        root.extend(root_rows(case, ref))
        archive_q = ref.diagnostics["solver_joint_position"]
        records, feet = [], []
        started = perf_counter()
        for ids in np.array_split(np.arange(len(ref.time)), (len(ref.time)+511)//512):
            args, exact, _ = _sample_tasks(fk, ref, ids)
            _, target, prev, older, age, _ = args
            low, high = ik.original._bounds(prev, age, target)
            pos, rot = chains.local_targets(target, cfg.dtype)
            q, _ = ik.fixed(target, prev, older, low, high)
            leg_q = q[:, cols]
            error, jac = chains.residual(leg_q, pos, rot, jacobian=True)
            ep, er = norms(error)
            velocity_ok = (ep <= cfg.position_m) & (er <= cfg.orientation_rad)
            foot_link = pos-qrot(rot, chains.sole[None])
            reach_gap = (foot_link-chains.offsets[None, :, 0]).norm(dim=-1)-chains.reach
            pos_only, joint_bounds, free_success = velocity_ok.clone(), velocity_ok.clone(), velocity_ok.clone()
            failed = (~velocity_ok).any(-1)
            if bool(failed.any()):
                lo = ik.original.lower[cols]
                hi = ik.original.upper[cols]
                seed = exact[failed][:, cols]
                for limit_low, limit_high, flag in ((lo, hi, joint_bounds),
                                                    (seed.new_full(seed.shape, -torch.inf),
                                                     seed.new_full(seed.shape, torch.inf), free_success)):
                    candidate, _ = chains.solve(seed, pos[failed], rot[failed], limit_low, limit_high, cfg)
                    ep0, er0 = norms(chains.residual(candidate, pos[failed], rot[failed])[0])
                    flag[failed] |= (ep0 <= cfg.position_m) & (er0 <= cfg.orientation_rad)
                candidate, _ = chains.solve(exact[failed][:, cols], pos[failed], rot[failed],
                                             low[failed][:, cols], high[failed][:, cols], cfg)
                ep0, er0 = norms(chains.residual(candidate, pos[failed], rot[failed])[0])
                improved = ((ep0 <= cfg.position_m) & (er0 <= cfg.orientation_rad)) & ~velocity_ok[failed]
                leg_q[failed] = torch.where(improved[..., None], candidate, leg_q[failed])
                pos_only[failed] |= improved
            q[:, cols] = leg_q
            q[age == 0] = exact[age == 0]
            pose = fk.configuration(q)
            actual_p, _, me, ae, ground, depth = checker.measure(
                q[:, fk.motor].numpy(), pose.link_position[:, fk.base].numpy(), pose.link_orientation[:, fk.base].numpy(),
                target.sole.numpy(), target.sole_q.numpy())
            feet.append(actual_p)
            s = torch.linalg.svdvals(jac)
            v = abs((q[:, fk.motor]-prev[:, fk.motor])/DT)
            limit = (torch.maximum(low-q, q-high).amax(-1) <= 1e-7)
            left, right = ((me <= 1.1e-9) & (ae <= 1.1e-8)).T
            records.append(dict(left=left, right=right, pass_pair=left & right,
                                bounds=limit.numpy(), cond=(s[..., 0]/s[..., -1]).amax(-1).numpy(),
                                singular_min=s[..., -1].amin(-1).numpy(), m=me.max(-1), rad=ae.max(-1),
                                ground=ground, depth=depth, geometric_impossible=(reach_gap > 1e-9).any(-1).numpy(),
                                velocity_limited=(~pos_only & joint_bounds).any(-1).numpy(),
                                position_limited=(~joint_bounds & free_success).any(-1).numpy(),
                                retry_recovered=(pos_only & ~velocity_ok).any(-1).numpy(),
                                unexplained=(~free_success & (reach_gap <= 1e-9)).any(-1).numpy(),
                                speed_limit=(v <= fk.speed_limit+1e-5).all(-1).numpy()))
        data = {key: np.concatenate([row[key] for row in records]) for key in records[0]}
        step, drift = support_drift(np.concatenate(feet), np.column_stack((ref.left_contact, ref.right_contact)))
        row = dict(case=case, frames=len(ref.time), wall_s=perf_counter()-started, stance_step_max_m=step,
                   stance_cumulative_max_m=drift, min_ground_m=data["ground"].min(), collision_peak_m=data["depth"].max(),
                   collision_pass=(data["depth"] <= checker.collision.penetration_tolerance).sum(),
                   collision_despite_ik=(data["pass_pair"] & (data["depth"] > checker.collision.penetration_tolerance)).sum(),
                   complete=(data["pass_pair"] & data["bounds"] & data["speed_limit"]
                             & (data["ground"] >= -.001) & (data["depth"] <= checker.collision.penetration_tolerance)).sum())
        row.update({key: int(value.sum()) for key, value in data.items() if value.dtype == bool})
        for metric in ("m", "rad", "cond", "singular_min"):
            row.update(metrics(metric, data[metric]))
        rows.append(row)
        print(case, row["frames"], row["pass_pair"], row["complete"], flush=True)
    _write_table(output/"fixed_root_feasibility.csv", rows)
    _write_table(output/"root_correction.csv", root)


@torch.no_grad()
def precision(old, cpu, output, device, *, kernel=None):
    fk = BatchedKinematics(cpu, device)
    checker = IndependentFK(cpu)
    # 重现所有场景的关键事件与稳态样本。跨帧指标以各自真实上一帧为锚。
    inputs = []
    for case, ref in archived(old):
        d = ref.diagnostics
        events = np.rint(np.r_[d["step_lift_off_time"], d["step_touchdown_time"]]/DT).astype(int)
        ids = np.unique(np.r_[np.linspace(0, len(ref.time)-1, 80, dtype=int), events[::6]])
        args, exact, last = _sample_tasks(fk, ref, ids)
        prev_pose = fk.configuration(args[2])
        prev_contacts = torch.as_tensor(np.column_stack((ref.left_contact[last], ref.right_contact[last])),
                                        device=fk.device)
        inputs.append((case, args, exact, prev_pose.foot_position, prev_contacts))
    rows = []
    base = HybridIK(fk, cpu, fallback=False)
    if kernel is not None:
        base.leg_solve = kernel(base.chains)
    mixed = (torch.float32, torch.float64)
    configs = [("step", "P2", step, predict, *mixed) for step in (1, 2, 4, 8) for predict in (False, True)]
    configs += [("tolerance", name, 4 if name != "P0" else 8, True, dtype, world)
                for name in PRECISIONS for dtype, world in ((torch.float64, torch.float64), (torch.float32, torch.float32), mixed)]
    for mode, name, step, predict, dtype, world in configs:
        if kernel is not None and dtype != torch.float32:
            continue
        cfg = replace(base.settings, iterations=step, position_m=PRECISIONS[name][0],
                      orientation_rad=PRECISIONS[name][1], dtype=dtype, world_dtype=world)
        base.settings = cfg
        for case, args, exact, prev_sole, prev_contacts in inputs:
            target, prev, older, age = args[1:5]
            kwargs = dict(previous_sole=prev_sole, previous_contacts=prev_contacts)
            base.solve_batch(*args, **kwargs)
            sync(device)
            trials = []
            for _ in range(3):
                start = perf_counter()
                result = base.solve_batch(*args, **kwargs)
                sync(device)
                trials.append(perf_counter()-start)
            q = result.q.cpu().numpy()
            actual, _, ep, er, ground, depth = checker.measure(
                result.joint_position.cpu().numpy(), result.root_position.cpu().numpy(), result.root_orientation.cpu().numpy(),
                target.sole.cpu().numpy(), target.sole_q.cpu().numpy())
            lock = (prev_contacts & target.contacts & (age > 0)[:, None]).cpu().numpy()
            dr = np.linalg.norm(actual-prev_sole.cpu().numpy(), axis=-1)[lock]
            physical = ((ep.max(-1) <= 1e-4) & (er.max(-1) <= 1e-3) & (ground >= -.001)
                        & (depth <= checker.collision.penetration_tolerance) & (result.box_error.cpu().numpy() <= 1e-7))
            change = np.abs(q-exact.cpu().numpy())
            rows.append(dict(device=str(device), study=mode, case=case, precision=name,
                             numerical=("fp64" if dtype == torch.float64 else
                                        "fp32" if world == torch.float32 else "fp32_local_fp64_world"),
                             iterations=step, predict=predict, frames=len(q), success=int(result.success.sum()),
                             physical=int(physical.sum()), mean_iter=float(result.iterations.double().mean()),
                             median_ms=1e3*np.median(trials), frames_per_s=len(q)/np.median(trials),
                             ground_min_m=ground.min(), collision_peak_m=depth.max(),
                             drift_m=dr.max(initial=0.), root_m=change[:, :3].max(),
                             joint_rad=change[:, 6:].max(), joint_vel_delta_rad_s=change[:, 6:].max()/DT,
                             joint_acc_delta_rad_s2=change[:, 6:].max()/DT**2,
                             **metrics("foot_m", ep.max(-1)), **metrics("foot_rad", er.max(-1))))
    _write_table(output/"precision.csv", rows)
