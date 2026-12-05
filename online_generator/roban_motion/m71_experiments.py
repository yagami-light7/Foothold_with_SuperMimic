"""M7.1 冻结场景、流式足步提交及独立验收。"""

from dataclasses import dataclass
from math import radians, tan
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
import torch

from .collision import CollisionDiagnostics
from .dynamics import _force_problem, _strict, support_samples
from .dynamics_model import RobanDynamics, reconstruct_reference
from .foothold import Footstep
from .m3_11 import PROJECT, sync
from .m311_kinematics import qyaw
from .m311_replay import capture_reference
from .m311_solver import DT
from .m312_bench import configuration, local_limits, settings
from .m71_foot import Anchors, swing_clearance, swing_pose
from .m71_online import TerrainMotionGenerator
from .terrain import AnalyticTerrain


@dataclass(frozen=True)
class Case:
    name: str
    surface: tuple
    command: tuple = (0., 0., 0.)
    aims: tuple = ()
    levels: tuple = (0, 0)
    end: int = 155
    profile: tuple = ()
    root_margin: float = 0.


def cases():
    yield Case("flat", (0.,)*7, (.16, 1., 0.))
    for angle in (5, 10, 15):
        grade = tan(radians(angle))
        yield Case(f"uphill_{angle}", (0., 0., 0., grade, 0., 0., 0.), (.16, 1., 0.))
        yield Case(f"downhill_{angle}", (0., 0., .06, -grade, 0., 0., 0.), (.16, 1., 0.))
    yield Case("cross_slope", (0., 0., .04, 0., tan(radians(10)), 0., 0.), (.16, 1., 0.))
    for height in (.03, .05, .08):
        for sign, direction in ((1, "up"), (-1, "down")):
            yield _stairs(f"step_{direction}_{round(height*100):02d}", height, sign, 1)
    for height in (.05, .08, .10):
        for sign, direction in ((1, "up"), (-1, "down")):
            yield _stairs(f"stairs_{direction}_{round(height*100):02d}", height, sign, 3)
    yield Case("external_irregular", (0., 0., .02, .08, -.05, 0., 0.), aims=(
        (0, .15, .125, .08, 30, 55), (1, .26, -.145, -.03, 59, 86),
        (0, .40, .156, .13, 96, 127)), end=148)


def _stairs(name, height, sign, levels):
    aims = tuple((i % 2, .23+.32*(i//2)+(.08 if levels == 1 else .04)*(i % 2),
                  (.12, -.12)[i % 2], 0., 30+29*i, 57+29*i)
                 for i in range(2*levels))
    surface = (-.20, 0., 0. if sign > 0 else height*levels, 0., 0., .32, sign*height)
    return Case(name, surface, aims=aims, levels=(0, levels), end=aims[-1][-1]+22)


def make_generator(cpu, selected, device, *, terrain=None, ids=None, flat=False, generator_type=TerrainMotionGenerator):
    cfg = configuration()
    bank = terrain if terrain is not None else AnalyticTerrain([c.surface for c in selected],
                                                               levels=[c.levels for c in selected])
    backend = cfg["ik"]["cuda_backend"] if torch.device(device).type == "cuda" else "torch"
    return generator_type(cpu, PROJECT/cfg["prior"], len(selected), device=device, terrain=bank,
                          terrain_ids=ids, preview_only=not flat, publish_terrain=not flat,
                          settings=settings(cfg), local_limits=local_limits(cfg), backend=backend)


def _commands(g, selected):
    return g.fk.tensor([c.command for c in selected])


def _plans(g, selected):
    width = max((len(c.aims) for c in selected), default=0)
    if not width:
        return None, None, None
    data = g.fk.tensor([list(c.aims)+[(0, 0, 0, 0, 0, 0)]*(width-len(c.aims)) for c in selected])
    side, x, y, heading, lift, touch = data.unbind(-1)
    planar = Footstep(side.long(), torch.stack((x, y, torch.zeros_like(x)), -1), qyaw(heading),
                      lift.long(), touch.long())
    result = g.foothold.adapt(planar, g.terrain_ids[:, None])
    return result.step, touch > 0, result.issue


def _submission_ticks(case):
    return tuple(max(0, point[-1]-86) for point in case.aims)


def submit_available(g, ids, plan, present):
    token = g.footstep_token(ids)
    a = Footstep(*(x[ids] for x in plan))
    allowed = present[ids] & (a.liftoff >= token.earliest_liftoff[:, None]) & (
        a.touchdown <= token.latest_touchdown[:, None])
    # 保持原场景的绝对时刻，压紧有效项仅用于 M7.0 的批量填充约定。
    order = (~allowed).long().argsort(dim=-1, stable=True)
    row = torch.arange(len(ids), device=ids.device)[:, None]
    ordered = Footstep(*(x[row, order] for x in a))
    return g.submit_footsteps(ids, ordered, allowed[row, order], episode=token.episode, version=token.version)


def replace_second_touchdown(g, ids, plan):
    # 第一个摆腿受承诺窗保护，只为第二个落脚更新航向。
    token = g.footstep_token(ids)
    second = Footstep(*(x[ids, 1:2] for x in plan))
    step = second._replace(orientation=qyaw(g.fk.tensor(.08).expand_as(second.foot)))
    return g.submit_footsteps(ids, step, torch.ones_like(step.foot, dtype=torch.bool),
                              episode=token.episode, version=token.version)


class Capture:
    def __init__(self, g, selected):
        self.g, self.selected = g, selected
        self.records = [dict() for _ in selected]

    def initial(self):
        g = self.g
        r = g.ring.get(g.envs, g.ring.head)
        foot = g.feet_history.read(g.envs, g.ring.head)
        q = g.trajectory.read(g.envs, g.ring.head).solution
        ground, _ = g.terrain_geometry.clearance(g.fk.configuration(q), g.terrain_ids)
        self(g.envs, g.ring.head, r.valid, r.frame, foot, r.frame.root_position,
             r.frame.root_position[:, 2], r.frame.root_position[:, 2],
             g.envs.new_ones(len(g.envs)), ground.amin(-1))

    def __call__(self, ids, ticks, good, frames, foot, guide, nominal, flat_nominal, level, clearance):
        # 数据只在离线诊断入口导出，压测/正常在线不启用该回调。
        arrays = (frames.root_position, frames.root_orientation, frames.joint_position,
                  frames.root_velocity, frames.root_angular_velocity, frames.joint_velocity, frames.com,
                  frames.foot_position, frames.foot_orientation, foot.sole, foot.sole_q, foot.contacts,
                  foot.clock, foot.progress, foot.weight, frames.active_command, guide, nominal, flat_nominal,
                  level, clearance, self.g.ring.episode[ids], self.g.ring.revision[ids])
        labels = ("root_position", "root_quaternion", "joint_position",
                  "root_velocity", "root_angular_velocity", "joint_velocity", "com", "sole_position", "sole_quaternion",
                  "target_position", "target_quaternion", "contact", "phase", "swing_progress",
                  "support_weight", "active_command", "root_guide", "root_nominal", "root_flat",
                  "level", "clearance", "episode", "version")
        arrays = [x.detach().cpu().numpy() for x in arrays]
        for j, (i, tick, ok) in enumerate(zip(ids.tolist(), ticks.tolist(), good.tolist(), strict=True)):
            if ok:
                self.records[i][tick] = {k: x[j] for k, x in zip(labels, arrays, strict=True)}

    def bundle(self):
        result = {}
        for case, track, tail in zip(self.selected, self.records, self.g.ring.tail.tolist(), strict=True):
            end = min(tail, max(track, default=-1))
            n = next((i for i in range(end+1) if i not in track), end+1)
            if not n:
                continue
            data = {k: np.asarray([track[i][k] for i in range(n)]) for k in track[0]}
            data["time"] = np.arange(n)*DT
            data["surface"] = np.asarray(case.surface)
            data["limits"] = np.asarray(case.levels)
            result[case.name] = data
        return result


def generate(cpu, selected, device, *, chunked=False, generator_type=TerrainMotionGenerator, terrain=None):
    g = make_generator(cpu, selected, device, ids=torch.arange(len(selected), device=device),
                       generator_type=generator_type,terrain=terrain)
    g.reset(g.envs, gait_commands=_commands(g, selected))
    plan, present, _ = _plans(g, selected)
    capture = Capture(g, selected)
    capture.initial()
    g.debug = capture
    scheduled = {}
    for i, case in enumerate(selected):
        for tick in set(_submission_ticks(case)):
            scheduled.setdefault(tick, []).append(i)
    rejected = {}
    intended_end = g.fk.index([case.end for case in selected])
    # 两种消费方式调用相同 50 Hz 环；短块模式在换令前额外显式查询。
    for control in range(intended_end.max().item()+1):
        active = (control <= intended_end) & (g.motion_failure == 0)
        if not bool(active.any()):
            break
        if control in scheduled:
            idx = [i for i in scheduled[control] if i not in rejected and bool(active[i])]
            if idx:
                ids = g.fk.index(idx)
                submission = submit_available(g, ids, plan, present)
                rejected.update((i, issue) for i, issue in zip(idx, submission.issue.tolist(), strict=True) if issue)
        served = g.ensure_future()
        if chunked and control % 11 == 0 and bool(served.all()):
            g.footstep_snapshot(g.envs)
            capture_reference(g)
        ok = active & served & (control < intended_end)
        if rejected:
            ok &= ~torch.isin(g.envs, g.fk.index(list(rejected)))
        g.step_training(ok, refill=False)
    return g, capture.bundle(), rejected


def root_failure_kind(g, environment):
    info = g.height_failures.get(environment)
    if info is None:
        return ""
    stage = info["matrix"].numpy()
    cap = info["cap"].numpy()
    fixed, n = info["fixed"].numpy(), len(cap)
    shift = stage[:, :2] @ fixed
    ceiling = np.r_[cap, np.full(n+1, g.root.z_limit), np.full(n, g.root.accel_limit)]
    bottom = np.r_[np.full(n, -np.inf), np.full(n+1, -g.root.z_limit), np.full(n, -g.root.accel_limit)]
    a = np.r_[stage[:, 2:], -stage[:, 2:]]
    b = np.r_[ceiling-shift, shift-bottom]
    finite = np.isfinite(b)
    ans = linprog(np.zeros(n), A_ub=a[finite], b_ub=b[finite], bounds=[(None, None)]*n, method="highs")
    if ans.success:
        return "qp_numerical_lp_feasible"
    if not bool(info["horizontal"].all()):
        return "geometric_reach"
    return "fixed_history_and_time_box_infeasible" if ans.status == 2 else f"lp_status_{ans.status}"


STAIR_TILE_HALF_LENGTH = 6.
STAIR_TILE_HALF_WIDTH = 1.5


def terrain_model(robot, surface, limits, profile=()):
    """在原模型副本替换世界地面，可供独立几何诊断和完整 Roban 渲染。"""
    spec = mujoco.MjSpec.from_file(str(robot.asset_root/robot.settings["scene"]))
    floor = next(g for g in spec.worldbody.geoms if g.name == "floor")
    x, y, z, dx, dy, run, rise = surface
    if not run:
        normal = np.array([-dx, -dy, 1.])
        unit = normal/np.linalg.norm(normal)
        axis = np.cross([0., 0., 1.], unit)
        angle = np.arctan2(np.linalg.norm(axis), unit[2])
        quat = Rotation.from_rotvec(axis*(angle/max(np.linalg.norm(axis), 1e-12))).as_quat(scalar_first=True)
        floor.pos, floor.quat = [x, y, z], quat
        return spec.compile()
    spec.delete(floor)
    lo, hi = (int(a) for a in limits)
    if profile:
        from .m77_terrain import tread_intervals
        treads = tread_intervals(surface,limits,profile)
    else:
        treads = [( -STAIR_TILE_HALF_LENGTH if i == lo else x+i*run,
                   STAIR_TILE_HALF_LENGTH if i == hi else x+(i+1)*run,z+i*rise) for i in range(lo,hi+1)]
    for i,(left,right,high) in enumerate(treads,start=lo):
        bottom = -1.
        spec.worldbody.add_geom(name=f"terrain_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[(left+right)/2, 0., (high+bottom)/2],
                                size=[(right-left)/2, STAIR_TILE_HALF_WIDTH, (high-bottom)/2],
                                rgba=[.39+.05*(i%2), .49+.05*(i%2), .52+.05*(i%2), 1.],
                                contype=1, conaffinity=1, friction=[.6, .01, .001])
    return spec.compile()


def make_reference(robot, data):
    contacts = data["contact"]
    start, end = np.where(contacts[:-1] & ~contacts[1:]), np.where(~contacts[:-1] & contacts[1:])
    pairs = [(a, b+1, side) for (a, side), (b, other) in zip(zip(*start), zip(*end))
             if side == other and a < b+1]
    events = dict(step_lift_off_time=np.array([a*DT for a, b, f in pairs]),
                  step_touchdown_time=np.array([b*DT for a, b, f in pairs]),
                  step_foot_id=np.array([("left", "right")[f] for a, b, f in pairs]))
    return SimpleNamespace(time=data["time"], root_position=data["root_position"], root_quaternion=data["root_quaternion"],
                           joint_position=data["joint_position"], left_contact=contacts[:, 0],
                           right_contact=contacts[:, 1], diagnostics=events,
                           metadata=dict(joint_names=robot.joint_names, frame="world_Z_up_m", quaternion_order="wxyz"))


def _independent_geometry(robot, data, model, positions):
    mj = mujoco.MjData(model)
    original = CollisionDiagnostics(robot)
    # 场景中重建后的 geom 索引用名称匹配，未命名体沿本体的碰撞几何序号对齐。
    pairs = {}
    for name in (robot.mj.body(i).name for i in range(1, robot.mj.nbody)):
        ref, dst = robot.mj.body(name).id, model.body(name).id
        a = [g for g in original.geom_ids if robot.mj.geom_bodyid[g] == ref]
        b = np.flatnonzero((model.geom_bodyid == dst) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        pairs.update(zip(a, b.tolist(), strict=True))
    terrain = np.flatnonzero(model.geom_bodyid == 0)
    feet = tuple(model.body(name).id for name in robot.feet)
    geometry = original.foot_geom_ids
    foot_ids = set(geometry["left"]) | set(geometry["right"])
    sole_offset = RobanDynamics(robot).sole_offsets
    minimum, foot_gap, body_gap, swept, depth = .10, .10, .10, .10, 0.
    native_distance = .10
    actual, quat, foot_curve = [], [], []
    fromto = np.empty(6)
    shape_ids = np.asarray(list(pairs.values()))
    plane = len(terrain) == 1 and model.geom_type[terrain[0]] == mujoco.mjtGeom.mjGEOM_PLANE
    sizes = model.geom_size[shape_ids]
    kinds = model.geom_type[shape_ids]
    for i, q in enumerate(positions):
        for k in range(4 if i+1 < len(positions) else 1):
            mj.qpos[:] = q
            if k:
                velocity = np.empty(model.nv)
                mujoco.mj_differentiatePos(model, velocity, 1., q, positions[i+1])
                mujoco.mj_integratePos(model, mj.qpos, velocity, k/4)
            mujoco.mj_kinematics(model, mj)
            mujoco.mj_comPos(model, mj)
            distances = [min(mujoco.mj_geomDistance(model, mj, g, int(surface), .1, fromto)
                             for surface in terrain) for g in pairs.values()]
            native_distance = min(native_distance, *distances)
            if plane:
                # MuJoCo 独立 FK 给出实际碰撞体位姿；平面对各原始几何的支撑距离可闭式核对。
                n = mj.geom_xmat[terrain[0]].reshape(3, 3)[:, 2]
                local = mj.geom_xmat[shape_ids].reshape(-1, 3, 3).transpose(0, 2, 1) @ n
                extent = sizes[:, 0]+(kinds == 3)*sizes[:, 1]*np.abs(local[:, 2])
                extent = np.where(kinds == 5, sizes[:, 0]*np.linalg.norm(local[:, :2], axis=-1)
                                  +sizes[:, 1]*np.abs(local[:, 2]), extent)
                extent = np.where(kinds == 6, (sizes*np.abs(local)).sum(-1), extent)
                distances = (mj.geom_xpos[shape_ids]-mj.geom_xpos[terrain[0]]) @ n-extent
            swept = min(swept, *distances)
            if k == 0:
                root_geometry = mj.xmat[list(feet)].reshape(2, 3, 3)
                actual.append(mj.xpos[list(feet)]+np.einsum("ijk,ik->ij", root_geometry, sole_offset))
                quat.append(root_geometry.copy())
                foot_curve.append([min(d for g, d in zip(pairs, distances) if g in geometry[side])
                                   for side in ("left", "right")])
                minimum = min(minimum, *distances)
                foot_gap = min(foot_gap, *(d for g, d in zip(pairs, distances) if g in foot_ids))
                body_gap = min(body_gap, *(d for g, d in zip(pairs, distances) if g not in foot_ids))
            for a, b, _ in original.pairs:
                depth = max(depth, -mujoco.mj_geomDistance(model, mj, pairs[a], pairs[b], .002, fromto))
    return (np.asarray(actual), np.asarray(quat), minimum, foot_gap, body_gap, swept, depth,
            np.asarray(foot_curve), native_distance)


def validate_reference(robot, data, case, *, dynamics=False, actual_root=False):
    dyn = RobanDynamics(robot)
    ref = make_reference(robot, data)
    positions = dyn.reference_qpos(ref)
    model = terrain_model(robot, case.surface, case.levels, case.profile)
    # 独立具名关节索引与原副本一致，检查后用同一构型数组回放。
    assert [model.jnt_qposadr[model.joint(n).id] for n in robot.joint_names] == dyn.drive_qpos_indices.tolist()
    pos, rot, gap, feet, body, swept, depth, foot_curve, native = _independent_geometry(robot, data, model, positions)
    data["foot_clearance"] = foot_curve
    er = Rotation.from_matrix(rot.reshape(-1, 3, 3)).inv()*Rotation.from_quat(
        data["target_quaternion"].reshape(-1, 4), scalar_first=True)
    error = np.linalg.norm(pos-data["target_position"], axis=-1)
    contact = data["contact"]
    drift, running = 0., [pos[0, 0], pos[0, 1]]
    for a, c, old in zip(pos[1:], contact[1:], contact[:-1], strict=True):
        for side in range(2):
            if c[side] and old[side]:
                drift = max(drift, np.linalg.norm(a[side]-running[side]))
            else:
                running[side] = a[side]
    joints = data["joint_position"]
    velocities = np.diff(joints, axis=0)/DT
    guide = data["root_guide"][:, 2]
    vel = np.max(np.abs(np.diff(guide)), initial=0.)/DT
    accel = np.max(np.abs(np.diff(guide, n=2)), initial=0.)/DT**2
    max_rate = np.max(np.abs(velocities), initial=0.)
    mechanical = (np.all(joints >= robot.limits[:, 0]-1e-7) and np.all(joints <= robot.limits[:, 1]+1e-7)
                  and np.all(np.abs(velocities) <= robot.velocity_limits+5e-6))
    result = dict(fk_pos_mm=1e3*error.max(), fk_rot_rad=er.magnitude().max(), support_drift_mm=1e3*drift,
                  terrain_gap_mm=1e3*gap, foot_gap_mm=1e3*feet, body_gap_mm=1e3*body, swept_gap_mm=1e3*swept,
                  mujoco_distance_mm=1e3*native,
                  self_depth_mm=1e3*depth, v_joint=max_rate,
                  a_joint=np.max(np.abs(np.diff(joints, n=2, axis=0)), initial=0.)/DT**2,
                  jerk_joint=np.max(np.abs(np.diff(joints, n=3, axis=0)), initial=0.)/DT**3,
                  guide_v_z=vel, guide_a_z=accel,
                  root_v_z=np.max(np.abs(np.diff(data["root_position"][:, 2])), initial=0.)/DT,
                  root_a_z=np.max(np.abs(np.diff(data["root_position"][:, 2], n=2)), initial=0.)/DT**2,
                  level1=int((data["level"][1:] == 1).sum()), level2=int((data["level"][1:] == 2).sum()),
                  level3=int((data["level"][1:] == 3).sum()), dynamics_pass="", dynamics_samples="")
    vz, az = (result["root_v_z"], result["root_a_z"]) if actual_root else (vel, accel)
    vtol, atol = (5e-6, 2.5e-4) if actual_root else (1e-7, 1e-6)
    result["kinematics"] = int(mechanical and error.max() <= 1e-4+1e-9 and er.magnitude().max() <= .001+1e-9
                               and depth <= .0001+1e-8 and swept >= -.001-1e-8
                               and drift <= .0002+1e-8 and vz <= .6+vtol and az <= 12+atol
                               and (np.diff(data["phase"]) >= -1e-8).all())
    if dynamics:
        final = np.flatnonzero(contact.all(-1))[-1]+1
        sampled = {k: data[k][:final] for k in ("contact", "time", "root_position", "root_quaternion", "joint_position")}
        states = reconstruct_reference(make_reference(robot, sampled), dyn)
        geom = dyn.support_polygons_local
        points = support_samples(geom, 8)
        probes = np.flatnonzero(states.valid & ~states.event_boundary)[::12]
        effort = np.array([float(j.find("limit").get("effort")) for j in robot.joints])
        count = 0
        x0, y0, z0, dx, dy, tread, rise = case.surface
        normal = np.array([-dx, -dy, 1.]); normal /= np.linalg.norm(normal)
        for i in probes:
            frame = dyn.frame(states.qpos[i], states.velocity[i], states.acceleration[i])
            x, y = frame.sole_position[:, :2].T
            h = z0+np.clip(np.floor((x-x0)/tread), *case.levels)*rise if tread else z0+dx*(x-x0)+dy*(y-y0)
            problem = _force_problem(frame, geom, points, contact[i], dyn.drive_dof_indices, dyn.root_dof_indices,
                                     effort, dyn.mass_kg*9.81, .6, terrain_planes=tuple((a, normal) for a in h))
            sol, _ = _strict(problem, frame.rhs)
            count += sol.success
        result.update(dynamics_pass=count, dynamics_samples=len(probes))
    return result


def foot_samples(cpu, selected, device):
    from .m71_foot import planning_window

    g = make_generator(cpu, selected, device, ids=torch.arange(len(selected), device=device))
    g.reset(g.envs, gait_commands=_commands(g, selected))
    g.ensure_footsteps()
    window, _, _ = planning_window(g, g.envs)
    plan, present, issues = _plans(g, selected)
    rows = []
    for i, c in enumerate(selected):
        anchor = g.anchors.read(g.envs[i:i+1], g.ring.head[i:i+1])
        anchor = Anchors(anchor.position[0], anchor.orientation[0])
        if c.aims:
            steps = Footstep(*(x[i, :len(c.aims)] for x in plan))
            valid_foothold = issues[i, :len(c.aims)] == 0
        else:
            step = window.foothold.step
            choices = torch.where(window.present[i] & (step.liftoff[i] != step.liftoff[i].roll(1)))[0][:2]
            steps = Footstep(*(x[i, choices] for x in step))
            valid_foothold = window.valid[i, choices]
        for j in range(len(steps.foot)):
            s = steps.foot[j:j+1]
            ids = g.terrain_ids[i:i+1]
            start = Anchors(anchor.position[s], anchor.orientation[s])
            goal = Anchors(steps.position[j:j+1], steps.orientation[j:j+1])
            extra, profile, valid = swing_clearance(g.terrain_geometry, start, goal, s, ids, g.gait.height)
            u = torch.linspace(0, 1, 321, device=device, dtype=g.fk.dtype)
            track = swing_pose(start, goal, u, g.gait.height, extra, profile)
            minimum = g.terrain_geometry.feet_clearance(track.position, track.orientation,
                                                       s.expand_as(u).long(), ids.expand_as(u).long())
            rows.append(dict(case=c.name, step=j+1, liftoff=int(steps.liftoff[j]), touchdown=int(steps.touchdown[j]),
                             side=int(s[0]), foothold=int(valid_foothold[j]), swing=int(valid[0]),
                             extra_mm=1e3*float(extra[0]), plateau=int(profile[0]),
                             geom_min_mm=1e3*float(minimum.amin()), geom_middle_mm=1e3*float(minimum[64:-64].amin()),
                             start_mm=1e3*float((track.position[0]-start.position[0]).norm()),
                             end_mm=1e3*float((track.position[-1]-goal.position[0]).norm())))
            anchor.position[s], anchor.orientation[s] = goal
    return rows


def benchmark(cpu, device, steps=108, *, generator_type=TerrainMotionGenerator, trace_timing=False, batches=None):
    from collections import Counter
    import gc

    bank = {c.name: c for c in cases()}
    # 这一组涵盖内部参数步态、预设外部足步及两个偏航方向的改令。
    core = tuple(bank[name] for name in ("uphill_5", "downhill_5", "step_up_03", "step_down_03"))
    cs = batches or ((1, 32, 128, 256, 512) if torch.device(device).type == "cuda" else (1, 32))
    benchmarks = []
    for size in cs:
        cuda = torch.device(device).type == "cuda"
        selected = [core[i % len(core)] for i in range(size)] if size > 1 else [core[3]]
        gc.collect()
        if cuda:
            torch.cuda.set_device(device)
            torch.empty(0, device=device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        mapping = torch.arange(size, device=device) % (len(core) if size > 1 else 1)
        g = make_generator(cpu, selected, device, ids=mapping, generator_type=generator_type)
        g.reset(g.envs, gait_commands=_commands(g, selected))
        plan, present, _ = _plans(g, selected)
        external = g.fk.index([i for i, c in enumerate(selected) if c.aims])
        internal = g.fk.index([i for i, c in enumerate(selected) if not c.aims])
        initial = submit_available(g, external, plan, present)
        assert bool(initial.accepted.all())
        ready = g.ensure_future()
        before = capture_reference(g) if bool(ready.all()) else None
        keep = None if before is None else tuple(x.clone() for x in (*before[:3], *before.values))
        sync(device)
        t0 = perf_counter()
        consumed = resets = changes = replacements = snapshots = phase_errors = prefix_errors = 0
        phase_prev = g.ring.frames.read(g.envs, g.ring.head).phase_unwrapped
        measured = g.envs.new_zeros(2)
        refill_ms = []
        for j in range(steps):
            if j == 5:
                # 第一摆腿已排定并受保护，只替换第二落脚的目标航向。
                guarded = g.provider.get_future(external, None, torch.arange(g.protect+1, device=device))
                old = g.footstep_window(external)
                ans = replace_second_touchdown(g, external, plan)
                replacements = int(ans.accepted.sum())
                assert replacements == len(external), "外部后缀替换未被接受"
                g.ensure_future()
                now = g.provider.get_future(external, None, torch.arange(g.protect+1, device=device))
                prefix_errors += int(not torch.equal(guarded.version, now.version))
                prefix_errors += int(not all(torch.equal(a, b) for a, b in zip(guarded.frame, now.frame, strict=True)))
                later = g.footstep_window(external)
                active_swing = old.present & (old.foothold.step.liftoff <= g.ring.head[external, None]+g.protect)
                prefix_errors += int(not all(torch.equal(a[active_swing], b[active_swing])
                                             for a, b in zip(old.foothold.step, later.foothold.step, strict=True)))
            if j == 34 and len(internal):
                chosen = internal[::5]
                cmd = g.fk.tensor([.15, 1., .10]).expand(len(chosen), -1)
                g.set_commands(chosen, cmd)
                changes = len(chosen)
            if j == 73 and len(internal):
                chosen = internal[1::7]
                saved = g.ring.episode.clone()
                # 相邻地图使用等量上下坡，异步切换后仍单独核验初始站姿。
                terrain_ids = torch.where(g.terrain_ids[chosen] == 0, 1, 0)
                g.reset(chosen, terrain_ids=terrain_ids)
                assert torch.equal(g.ring.episode[chosen], saved[chosen]+1)
                resets = len(chosen)
                phase_prev[chosen] = 0.
            if trace_timing:
                sync(device)
                started = perf_counter()
                previous = g.ring.tail.clone()
            ready = g.ensure_future()
            if trace_timing:
                sync(device)
                elapsed = perf_counter()-started
                if bool((g.ring.tail != previous).any()):
                    refill_ms.append(1000*elapsed)
            if j % 23 == 0 and bool(ready.all()):
                capture_reference(g)
                snapshots += 1
            g.step_training(ready, refill=False)
            phase = g.ring.frames.read(g.envs, g.ring.head).phase_unwrapped
            measured += torch.stack((ready.sum(), ((phase < phase_prev-1e-8) & ready).sum()))
            phase_prev = phase
        sync(device)
        seconds = perf_counter()-t0
        consumed, phase_errors = measured.tolist()
        frozen_errors = 0 if before is None else sum(not torch.equal(a, b) for a, b in zip(
            keep, (*before[:3], *before.values), strict=True))
        failures = Counter(f.reason.name for f in g.failures())
        record = dict(device=device, batch=size, steps=steps, consumed=consumed, expected=size*steps,
                      throughput=round(consumed/seconds, 1), seconds=round(seconds, 3),
                      peak_mib=round(torch.cuda.max_memory_allocated(device)/2**20, 2) if cuda else "",
                      resets=resets, changes=changes, replacements=replacements, snapshots=snapshots,
                      phase_errors=phase_errors, prefix_errors=prefix_errors, frozen_errors=frozen_errors,
                      failures=" ".join(f"{k}={v}" for k, v in failures.items()))
        if trace_timing:
            record.update(refills=len(refill_ms), p95_ms=np.percentile(refill_ms, 95) if refill_ms else "",
                          p99_ms=np.percentile(refill_ms, 99) if refill_ms else "",
                          max_ms=max(refill_ms, default=0.), buffer_missing=size*steps-consumed)
        print(record, flush=True)
        benchmarks.append(record)
        del g
        if failures or phase_errors or prefix_errors or frozen_errors:
            break
    return benchmarks
