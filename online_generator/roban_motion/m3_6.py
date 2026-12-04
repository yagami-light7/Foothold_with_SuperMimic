"""从真实动作库、目标步态和足锚点生成平地全身参考。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .footstep import quaternion_multiply, quaternion_yaw, rotate_xy, yaw_quaternion
from .gait import SwingEvent
from .m3_2 import _history_arrays
from .m3_4 import _atomic_npz, _pose_arrays
from .m3_5 import _attach_dynamics, _dynamics_contract
from .optimization.diagnostics import independent_diagnostics
from .optimization.whole_body_optimizer import ObjectiveWeights, OptimizerSettings
from .reference import MotionReference, angular_velocity, continuous_quaternions, derivative, joint_derivatives, quaternion_error
from .robot import RobanModel
from .trajectory import quintic


CASES = ("E0", "E3", "E4", "E5", "E5R", "E6")
SCENES = dict(zip(CASES, ("standing_idle", "forward_walking", "backward_walking",
                        "in_place_turning", "in_place_turning", "turning_walking")))
STRATEGIES = ("none", "double", "preview")


def yaw_rotate(quaternion, yaw):
    """左乘世界偏航，保留身体相对于航向的原侧倾和俯仰。"""
    return quaternion_multiply(yaw_quaternion(yaw), quaternion)


def _phase_time(clip, time_scale):
    """对齐真实事件到 50 Hz 节点，接触序列不删帧或换脚。"""
    if time_scale <= 0:
        raise ValueError("目标时长系数须为正")
    time = np.arange(round(clip.time[-1]*time_scale*50)+1)/50
    events = tuple(replace(step, lift_off_time=round(step.lift_off_time*time_scale*50)/50,
                           touchdown_time=round(step.touchdown_time*time_scale*50)/50) for step in clip.events)
    return time, events


def target_feet(source, step_scale=1., yaw_per_step=0., global_xy=(0., 0.), global_yaw=0.):
    """适配各落脚锚，摆动按原相位将起落锚的偏移五次衔接。"""
    p, quat, time = source.foot_position, source.foot_quaternion, source.time
    result, orientations = p.copy(), quat.copy()
    heading = float(quaternion_yaw(source.root_quaternion[0]))
    forward = np.array([np.cos(heading), np.sin(heading)])
    stance_midpoint = p[0, :, :2].mean(axis=0)
    spatial_offsets = np.zeros((len(time), 2, 2))
    angles = np.zeros((len(time), 2))
    for foot, side in enumerate(("left", "right")):
        previous_xy, previous_yaw = np.zeros(2), 0.
        for index, event in enumerate(source.events, 1):
            if event.foot_id != side:
                continue
            lo, td = event.lift_off_time, event.touchdown_time
            last = np.argmin(abs(time-td))
            delta = p[last, foot, :2]-p[0, foot, :2]
            angle = index*yaw_per_step
            stretched = p[last, foot, :2] + (step_scale-1)*(delta @ forward)*forward
            endpoint = stance_midpoint + rotate_xy(stretched-stance_midpoint, angle)
            offset = endpoint-p[last, foot, :2]
            weight = quintic((time-lo)/(td-lo))
            active = time >= lo-1e-9
            spatial_offsets[active, foot] = previous_xy + weight[active, None]*(offset-previous_xy)
            angles[active, foot] = previous_yaw + weight[active]*(angle-previous_yaw)
            previous_xy, previous_yaw = offset, angle
    result[..., :2] = rotate_xy(p[..., :2]+spatial_offsets, global_yaw)+global_xy
    for foot in range(2):
        orientations[:, foot] = continuous_quaternions(yaw_rotate(quat[:, foot], angles[:, foot]+global_yaw))
    initial_position = source.root_position[0].copy()
    initial_position[:2] = rotate_xy(initial_position[:2], global_yaw)+global_xy
    return result, orientations, initial_position, yaw_rotate(source.root_quaternion[0], global_yaw)


def read_target(path):
    """读入调用方实际给定的地面足轨迹、接触事件和胸根首态。"""
    fields = ("time", "foot_position", "foot_quaternion", "contacts", "lift_off_time",
              "touchdown_time", "swing_foot", "initial_root_position", "initial_root_quaternion")
    with np.load(path, allow_pickle=False) as stored:
        data = {key: stored[key] for key in fields}
    keys = ("lift_off_time", "touchdown_time", "swing_foot")
    lo, td, feet = (data[key] for key in keys)
    if lo.ndim != 1 or lo.shape != td.shape or lo.shape != feet.shape or not np.isin(feet, ("left", "right")).all():
        raise ValueError("phase_alignment_failed: 目标离地、触地和摆脚事件必须一一对应")
    data["events"] = tuple(SwingEvent(side, start, end, i) for i, (side, start, end) in enumerate(zip(feet, lo, td)))
    return data


def _q27(solver, root, quat, joints):
    orientation = Rotation.from_quat(quat[..., [1, 2, 3, 0]]).as_euler("ZYX")
    if orientation.ndim == 2:
        orientation[:, 0] = np.unwrap(orientation[:, 0])
    q = np.empty((*joints.shape[:-1], 27))
    q[..., solver.tasks.translation] = root
    q[..., solver.tasks.angles] = orientation
    q[..., solver.tasks.motor] = joints
    return q


def _world_diagnostics(reference, source, model):
    """由原 MJCF 重建手、支撑足局部 Root 与质心角动量。"""
    diag = reference.diagnostics
    hands = [model.mj.body(f"{side}_handball").id for side in ("l", "r")]
    base = model.mj.body(model.base).id
    world = np.empty((len(reference.time), 2, 3))
    original = source.hand_position
    momentum_map = np.empty((3, model.mj.nv))
    momentum = np.empty((len(reference.time), 3))
    time = reference.time
    qpos = np.empty((len(time), model.mj.nq))
    qpos[:, :3], qpos[:, 3:7] = reference.root_position, reference.root_quaternion
    qpos[:, model.qpos_indices] = reference.joint_position
    velocities = np.empty((len(time)-1, model.mj.nv))
    for index, dt in enumerate(np.diff(time)):
        mujoco.mj_differentiatePos(model.mj, velocities[index], dt, qpos[index], qpos[index+1])
    for i, (root, quaternion, joints) in enumerate(zip(reference.root_position,
                                                       reference.root_quaternion, reference.joint_position)):
        data = model.reference(joints, root, quaternion)
        world[i] = data.xpos[hands]
        mujoco.mj_angmomMat(model.mj, data, momentum_map, base)
        velocity = (velocities[i-1]+velocities[i])/2 if 0 < i < len(time)-1 else velocities[0 if i == 0 else -1]
        momentum[i] = momentum_map @ velocity
    foot = np.stack((reference.left_foot_position, reference.right_foot_position), axis=1)
    foot_q = np.stack((reference.left_foot_quaternion, reference.right_foot_quaternion), axis=1)
    relative = np.stack([Rotation.from_quat(foot_q[:, i][:, [1, 2, 3, 0]]).inv().apply(reference.root_position-foot[:, i])
                         for i in range(2)], axis=1)
    contacts = np.column_stack((reference.left_contact, reference.right_contact))
    # 手位置同时保存世界和胸根局部值，以区分重建整体位姿与上身关节动作。
    relative_hands = [np.stack([Rotation.from_quat(q[:, [1, 2, 3, 0]]).inv().apply(hand[:, i]-p)
                                for i in range(2)], axis=1)
                      for hand, p, q in ((world, reference.root_position, reference.root_quaternion),
                                         (original, source.root_position, source.root_quaternion))]
    diag.update(hand_position=world, source_hand_position=original, hand_root_local=relative_hands[0],
                source_hand_root_local=relative_hands[1], relative_support_root=np.where(contacts[..., None], relative, np.nan),
                centroidal_angular_momentum=momentum, com_acceleration=derivative(diag["com_velocity"], time))


def generate(solver, source, clip, target, guide, name, strategy, mode, timings):
    """在同一 50 Hz 时间格上的足硬约束和时变先验内求解整段。"""
    from .optimization.m36_solver import MotionPriorTarget

    feet, foot_quats, initial_root, initial_quat = target
    model = solver.tasks.robot
    time, contacts = source.time, source.contacts
    root, quat = guide["root_position"], guide["root_quaternion"]
    posture = _q27(solver, root, quat, source.joint_position)
    velocity = np.vstack((np.zeros(27), np.diff(posture, axis=0)/.02))
    acceleration = np.vstack((np.zeros((2, 27)), np.diff(posture, n=2, axis=0)/.02**2))
    initial = _q27(solver, initial_root, initial_quat, source.joint_position[0])
    foot_links = np.stack([solver.raw.link_positions(feet[:, i], foot_quats[:, i], i) for i in range(2)], axis=1)
    previous = older = None
    results, decision = [], []
    start = perf_counter()
    source_com = source.com_position
    for i in range(len(time)):
        frame = MotionPriorTarget(foot_links[i], foot_quats[i], root[i], quat[i], source_com[i],
                                  posture[i], velocity[i], acceleration[i])
        solution, diagnostic = solver.solve(initial if previous is None else posture[i], frame, previous=previous,
                                             previous_previous=older, contacts=contacts[i], preserve_initial=i == 0,
                                             alternate=None if previous is None else previous[0])
        results.append(solution)
        decision.append(diagnostic)
        older, previous = previous, (solution.q.copy(), solution.evaluation)
    timings["sqp_s"] = perf_counter()-start
    q27 = np.stack([row.q for row in results])
    np.testing.assert_array_equal(q27[0], initial)
    pose = _pose_arrays(results, solver.raw)
    joints = q27[:, solver.tasks.motor]
    speed, _ = joint_derivatives(joints, time)
    weights = source.support_weight
    left, right = 0, 1
    diag = dict(solver_joint_position=q27, com_target=source_com, root_prior_position=root,
                root_height_prior=root[:, 2], root_prior_quaternion=quat, posture_prior=source.joint_position,
                initial_root_position=initial_root, initial_root_quaternion=initial_quat,
                initial_joint_position=source.joint_position[0], ik_success=np.zeros(len(time), bool),
                source_root_position=source.root_position, source_root_quaternion=source.root_quaternion,
                source_foot_position=source.foot_position, source_foot_quaternion=source.foot_quaternion,
                source_ground=source.foot_ground_min_z, source_collision=source.collision_depth,
                source_contact_confidence=clip.metadata["contact_confidence"],
                source_motion_time=source.source_time, source_contacts=clip.contacts, source_native_time=clip.time,
                source_step_lift_off_time=np.array([step.lift_off_time for step in clip.events]),
                source_step_touchdown_time=np.array([step.touchdown_time for step in clip.events]),
                source_step_foot_id=np.array([step.foot_id for step in clip.events], dtype="U5"),
                step_lift_off_time=np.array([step.lift_off_time for step in source.events]),
                step_touchdown_time=np.array([step.touchdown_time for step in source.events]),
                step_foot_id=np.array([step.foot_id for step in source.events], dtype="U5"))
    diag.update({key: np.array([getattr(row, key) for row in results]) for key in
                 ("status", "converged", "optimization_success", "iterations")})
    diag.update({"sqp_"+key: np.asarray([row[key] for row in decision]) for key in decision[0]})
    diag.update({"solver_"+key: np.asarray([row.timings.get(key, 0.) for row in results])
                 for key in dict.fromkeys(key for row in results for key in row.timings)})
    diag.update(_history_arrays([row.history for row in results]))
    diag.update({"guide_"+key: np.asarray(value) for key, value in guide.items()})
    diag["initial_alignment_ok"] = np.full(len(time), bool(guide["initial_alignment_ok"]))
    for foot, side in enumerate(("left", "right")):
        diag[f"{side}_target_position"] = feet[:, foot]
        diag[f"{side}_target_quaternion"] = foot_quats[:, foot]
    reference = MotionReference(
        time, pose["root_position"], continuous_quaternions(pose["root_quaternion"]), joints, speed,
        pose["foot_position"][:, left], continuous_quaternions(pose["foot_quaternion"][:, left]),
        pose["foot_position"][:, right], continuous_quaternions(pose["foot_quaternion"][:, right]),
        pose["com_position"], contacts[:, left], contacts[:, right], weights[:, left], weights[:, right],
        np.where(source.phase[:, 0] < 0, 0., source.phase[:, 0] % 1.),
        dict(scenario=name, ablation_variant=strategy, m35_mode=mode, m36_mode=mode,
                           m36_strategy=strategy, source_clip_id=clip.prior_id, sample_rate_hz=50.,
                           schema_version="roban_motion_v2", extended_schema_version="roban_motion_prior_m3_6",
                           frame="world_Z_up_m", quaternion_order="wxyz", robot_model="roban_s22_0901",
                           foot_frame="sole_projection_of_link_origin", joint_names=model.joint_names,
                           solver_joint_names=solver.names, sole_offset_local=solver.raw.sole_offset,
                           upper_joint_names=solver.upper_names, weight_com=0., pre_shift_duration_s=0.), diag)
    independent_diagnostics(reference, model, motion_prior=True)
    begin = perf_counter()
    _world_diagnostics(reference, source, model)
    timings["style_fk_s"] = perf_counter()-begin
    reference.metadata.update({"timing_"+key: val for key, val in timings.items()})
    return reference


def root_guide(source, target, nominal, strategy, fraction, waist):
    from .m36_root import reconstruct_root_guide

    feet, foot_q, initial, orientation = target
    # 原平地库的 sole 几何存在统一接触净空，目标沿用同一可复核接触面约定。
    return reconstruct_root_guide(
        source.time, source.root_position, source.root_quaternion, source.foot_position,
        source.foot_quaternion, feet, foot_q, source.contacts,
        np.array([s.lift_off_time for s in source.events]), np.array([s.touchdown_time for s in source.events]),
        [s.foot_id for s in source.events], nominal, strategy=strategy, preview_fraction=fraction,
        support_weights=source.support_weight,
        support_height=feet[..., 2], initial_root=(initial, orientation), source_waist_yaw=waist,
    )


def _score_preview(guides, time):
    """先取必要可达帧数，再比较加速度和角速度的稳健峰值。"""
    rows = []
    for fraction, g in guides.items():
        velocity = derivative(g["root_position"], time)
        acceleration = derivative(velocity, time)
        angular = angular_velocity(g["root_quaternion"], time)
        rows.append([fraction, np.count_nonzero(g["root_guide_feasible"]),
                     np.linalg.norm(velocity, axis=1).max(), np.linalg.norm(acceleration, axis=1).max(),
                     np.linalg.norm(angular, axis=1).max()])
    results = np.asarray(rows)
    best = min(rows, key=lambda row: (-row[1], row[3], row[4], row[2]))[0]
    return best, results


def _verify_reconstruction(directory, displacement, yaw):
    """同源和全局适配通过严格重建回归后，再进入尺度试验。"""
    original = MotionReference.load(directory/"A_identity_preview_preserve.npz")
    global_ref = MotionReference.load(directory/"B_global_preview_preserve.npz")
    diag = original.diagnostics
    np.testing.assert_allclose(original.root_position, diag["source_root_position"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(original.joint_position, diag["posture_prior"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(global_ref.root_position[:, :2], rotate_xy(original.root_position[:, :2], yaw)+displacement,
                               atol=1e-7, rtol=0)
    np.testing.assert_allclose(global_ref.root_position[:, 2], original.root_position[:, 2], atol=1e-7, rtol=0)
    np.testing.assert_allclose(quaternion_error(global_ref.root_quaternion, yaw_rotate(original.root_quaternion, yaw)),
                               0., atol=1e-7, rtol=0)
    np.testing.assert_allclose(global_ref.joint_position, original.joint_position, atol=1e-7, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m3_6.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("regression", "adapt", "full", "visualize", "all"), default="all")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--clip", help="显式指定单个全身场景的动作库 Clip ID")
    parser.add_argument("--target", type=Path, help="使用给定的世界 sole 位姿、接触与首状态 NPZ")
    parser.add_argument("--preview-fraction", type=float, help="以独立输出目录复算一个固定预瞄比例")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = args.output or Path(config["output_directory"])
    for name in ("m2", "m3_1", "m3_2", "m3_3", "m3_4", "m3_5", "newton_validation"):
        protected = (Path("outputs")/name).resolve()
        if protected in (output.resolve(), *output.resolve().parents):
            parser.error("M3.6 必须写入独立结果目录")
    if (args.clip or args.target) and (len(args.cases) != 1 or args.stage != "full"):
        parser.error("指定 Clip 或足轨迹时，请同时指定一个场景并使用 --stage full")
    if args.preview_fraction is not None and not 0. <= args.preview_fraction <= 1.:
        parser.error("预瞄比例须位于 [0,1]")
    robot = RobanModel()
    if args.stage == "visualize":
        from .m36_analysis import summarize_suite

        summarize_suite(output, robot)
        return
    from .m36_library import MotionLibrary, align_motion
    from .optimization.m36_solver import M36Solver, UpperBodySettings

    library = MotionLibrary(robot, Path(config["library"]))
    legacy = yaml.safe_load(Path(config["solver_config"]).read_text())
    settings, weights = OptimizerSettings(**legacy["settings"]), ObjectiveWeights(**config["weights"])
    solvers = {mode: M36Solver(robot, settings=settings, weights=weights,
                              upper=UpperBodySettings(mode=mode, **config["upper"])) for mode in ("preserve", "soft")}
    dynamics, effort = _dynamics_contract(robot, Path(config["newton_config"]))
    directory = output/"full_body"
    directory.mkdir(parents=True, exist_ok=True)
    supplied = read_target(args.target) if args.target else None

    def run(name, case, strategies, modes, *, step_scale=1., time_scale=1., yaw_per_step=0., global_xy=(0., 0.), global_yaw=0.):
        started = perf_counter()
        clip_id = args.clip or (None if supplied is not None else config.get("clips", {}).get(case))
        yaw_rate = {"E5": .08, "E5R": -.08}.get(case)
        matching = {}
        if supplied is not None:
            events = supplied["events"]
            matching.update(event_count=len(events), first_swing=events[0].foot_id if events else None)
            if len(events) >= 2:
                matching["step_frequency"] = 1/np.median(np.diff(supplied["touchdown_time"]))
        clip = library.load(clip_id) if clip_id else library.select(SCENES[case], yaw_rate=yaw_rate, **matching)
        if clip.metadata["category"] != SCENES[case] or (yaw_rate is not None and clip.metadata["yaw_rate"]*yaw_rate <= 0):
            raise ValueError(f"动作库样本 {clip.prior_id} 与 {case} 的类别或转向不匹配")
        selection = perf_counter()-started
        started = perf_counter()
        time, events = _phase_time(clip, time_scale) if supplied is None else (supplied["time"], supplied["events"])
        source = align_motion(clip, time, events, robot)
        alignment = perf_counter()-started
        if supplied is None:
            target = target_feet(source, step_scale, yaw_per_step, global_xy, global_yaw)
        else:
            if not np.array_equal(supplied["contacts"], source.contacts):
                raise ValueError("phase_alignment_failed: 目标接触标签与离地、触地事件不一致")
            target = tuple(supplied[key] for key in ("foot_position", "foot_quaternion", "initial_root_position",
                                                     "initial_root_quaternion"))
        waist = source.joint_position[:, robot.joint_names.index("waist_yaw_joint")]
        if "preview" in strategies:
            fractions = config["preview_fractions"] if args.preview_fraction is None else (args.preview_fraction,)
            guides = {fraction: root_guide(source, target, solvers["preserve"].raw, "preview", fraction, waist)
                      for fraction in fractions}
            fraction, scores = _score_preview(guides, time)
            preview = guides[fraction]
        for strategy in strategies:
            guide = preview if strategy == "preview" else root_guide(source, target, solvers["preserve"].raw, strategy, .5, waist)
            if strategy == "preview":
                guide["preview_candidate_metrics"] = scores
                guide["preview_fraction_selected"] = fraction
            for mode in modes:
                path = directory/f"{name}_{strategy}_{mode}.npz"
                if path.is_file():
                    if args.clip or args.target or args.preview_fraction is not None:
                        raise FileExistsError(f"指定的试验已有同名 NPZ，请为复算使用新的 --output：{path}")
                    continue
                timing = dict(selection_s=selection, alignment_s=alignment, guide_s=guide["root_xy_s"]+guide["root_z_s"])
                ref = generate(solvers[mode], source, clip, target, guide, name, strategy, mode, timing)
                ref.metadata.update(target_step_scale=step_scale if supplied is None else np.nan,
                                    target_time_scale=time_scale if supplied is None else np.nan,
                                    target_yaw_per_step_rad=yaw_per_step if supplied is None else np.nan,
                                    target_source="clip_adaptation" if supplied is None else str(args.target),
                                    baseline_scene=case)
                _attach_dynamics(ref, dynamics, effort)
                _atomic_npz(path, lambda staged: ref.save(staged, allow_failures=True))
                checked = MotionReference.load(path, allow_failures=True)
                d = checked.diagnostics
                print(f"{path.stem} | 足等几何 {d['full_validation_success'].sum()}/{len(time)} | "
                      f"严格 {d['reference_success'].sum()} | 力 {d['dy_qp_feasible'].sum()} | "
                      f"力与接触 {d['dy_contact_and_dynamics_valid'].sum()}", flush=True)

    if args.stage in ("regression", "all"):
        displacement, yaw = (.24, -.16), .37
        run("A_identity", "E3", ("preview",), ("preserve",))
        run("B_global", "E3", ("preview",), ("preserve",), global_xy=displacement, global_yaw=yaw)
        _verify_reconstruction(directory, displacement, yaw)
    if args.stage in ("adapt", "all"):
        for variant, options in (("small", dict(step_scale=.85)), ("large", dict(step_scale=1.24)),
                                 ("faster", dict(time_scale=.86)), ("heading", dict(yaw_per_step=.028))):
            run("C_"+variant, "E3", STRATEGIES, ("preserve",), **options)
    if args.stage in ("full", "all"):
        adaptations = {"E3": dict(step_scale=1.06), "E4": dict(step_scale=1.06), "E5": dict(yaw_per_step=.008),
                       "E5R": dict(yaw_per_step=-.008), "E6": dict(step_scale=1.04, yaw_per_step=.007)}
        for case in args.cases:
            run(case, case, ("preview",), ("preserve", "soft"), **adaptations.get(case, {}))
    if args.stage == "all":
        from .m36_analysis import summarize_suite

        summarize_suite(output, robot)


if __name__ == "__main__":
    main()
