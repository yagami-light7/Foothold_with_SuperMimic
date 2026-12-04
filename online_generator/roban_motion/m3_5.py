"""以参数化双足、恒高 LIPM 和自由 Root XY 生成 Roban 平地参考。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import yaml

from .collision import CollisionDiagnostics
from .dynamics import DynamicsSettings, analyze_reference, summarize
from .dynamics_model import RobanDynamics
from .footstep import integrated_motion_time, plan_footsteps, quaternion_yaw, yaw_quaternion
from .gait import build_schedule
from .m2 import SCENARIOS
from .m3_1 import EXPERIMENTS
from .m3_2 import _history_arrays, load_case
from .m3_4 import _atomic_npz, _pose_arrays
from .optimization.ablation_analysis import _store_dynamics
from .optimization.diagnostics import _virtual_root_pose, actuated_positions, independent_diagnostics
from .optimization.m35_solver import M35Solver
from .optimization.whole_body_optimizer import FrameTarget, ObjectiveWeights, OptimizerSettings
from .reference import MotionReference, continuous_quaternions, derivative, joint_derivatives
from .robot import RobanModel
from .support_geometry import SupportGeometry
from .trajectory import foot_trajectory


CASES = dict(EXPERIMENTS, E5R="S6")
REGRESSION_CASES = ("E0", "E1", "E2")
DEFAULT_CONFIG = Path("configs/m3_5.yaml")


def nominal_state(solver):
    """在求解器的具名坐标顺序下构建原模型站姿和零速度。"""
    q = np.zeros(27)
    q[solver.tasks.translation] = solver.raw.root_position
    q[solver.tasks.motor] = solver.tasks.robot.nominal
    return q, np.zeros_like(q)


def _initial_kinematics(solver, q, velocity):
    """由实际初态正运动学获得足、胸根、CoM 及相应的速度。"""
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (27,) or not np.isfinite(velocity).all():
        raise ValueError("初始速度必须给定 27 个有限具名坐标分量")
    root, root_q = _virtual_root_pose(q, solver.names)
    evaluation = solver.tasks.evaluate(q, solver.raw.foot_position, solver.raw.foot_quaternion, root, root_q)
    soles = np.stack([solver.raw.sole_positions(evaluation.foot_position[i], evaluation.foot_quaternion[i], i)
                      for i in range(2)])
    return evaluation, soles, dict(
        initial_q=np.asarray(q, dtype=float).copy(), initial_velocity=velocity.copy(),
        initial_com_velocity=evaluation.com_jacobian @ velocity,
        initial_root_velocity=velocity[solver.tasks.translation],
        initial_root_angular_velocity=evaluation.root_jacobian[3:] @ velocity,
    )


def foot_inputs(solver, command, gait, initial, initial_velocity):
    """独立构建足、接触与躯干方向，水平位移由后续全身求解得到。"""
    evaluation, soles, initial_data = _initial_kinematics(solver, initial, initial_velocity)
    schedule = build_schedule(command, gait)
    steps = plan_footsteps(schedule, gait, evaluation.root_position, evaluation.root_quaternion,
                           soles, evaluation.foot_quaternion)
    feet = [foot_trajectory(schedule.time, soles[i], evaluation.foot_quaternion[i],
                            [step for step in steps if step.foot_id == side], gait.swing_height)
            for i, side in enumerate(("left", "right"))]
    yaw = initial[solver.tasks.angles[0]] + command.wz * integrated_motion_time(schedule.time, schedule)
    return dict(time=schedule.time, foot_position=np.stack([foot[0] for foot in feet], axis=1),
                foot_quaternion=np.stack([foot[1] for foot in feet], axis=1),
                contacts=schedule.contacts, gait_phase=schedule.gait_phase,
                support_weight=np.column_stack((schedule.left_support_weight, schedule.right_support_weight)),
                lift_off_time=np.asarray([step.lift_off_time for step in steps]),
                touchdown_time=np.asarray([step.touchdown_time for step in steps]),
                swing_foot=np.asarray([step.foot_id for step in steps], dtype="U5"),
                torso_yaw=yaw, torso_quaternion=yaw_quaternion(yaw),
                root_height_prior=np.full(len(schedule.time), evaluation.root_position[2]),
                pre_shift_duration_s=0., initial_com=evaluation.com, **initial_data)


def plan_from_feet(solver, inputs, settings, *, initial_acceleration=None, position_reference=None):
    """在原模型安全支撑域内规划，输出同一时间轴的完整 CoM 数据。"""
    from .lipm import plan_lipm

    model = solver.tasks.robot
    gravity = model.mj.opt.gravity
    if not np.allclose(gravity[:2], 0) or gravity[2] >= 0:
        raise ValueError("平地 LIPM 要求沿世界负 Z 的重力")
    geometry = SupportGeometry.from_collision(CollisionDiagnostics(model), solver.raw.sole_offset)
    plan = plan_lipm(inputs["time"], inputs["foot_position"], inputs["foot_quaternion"],
                     inputs["contacts"], geometry, inputs["initial_com"], inputs["initial_com_velocity"],
                     gravity=-gravity[2], initial_acceleration=initial_acceleration, settings=settings,
                     position_reference=position_reference)
    return inputs | plan | {"quaternion_order": "wxyz", "frame": "world_Z_up_m"}


def load_fixed_case(name, legacy, solver):
    """第一阶段回归读取实际 M3.1 节点及原生 IK 首状态。"""
    case = load_case(name, legacy, SimpleNamespace(model=solver.tasks.robot, joint_names=solver.names))
    data, source = case["m31"], case["source"]
    initial = case["native_q"][0]
    evaluation, _, stored_initial = _initial_kinematics(solver, initial, np.zeros(27))
    index = data["baseline_source_index"]
    yaw = np.unwrap(quaternion_yaw(source.diagnostics["root_prior_quaternion"][index]))
    yaw += 2*np.pi*np.round((initial[solver.tasks.angles[0]]-yaw[0])/(2*np.pi))
    return dict(data, gait_phase=source.gait_phase[index], torso_yaw=yaw, torso_quaternion=yaw_quaternion(yaw),
                root_height_prior=data["root_position"][:, 2], initial_com=evaluation.com,
                pre_shift_duration_s=float(data["meta__pre_shift_duration_s"]), **stored_initial)


def solve_reference(solver, inputs, name, command, gait, validation, *, mode="LIPM+SQP"):
    """从足和已验证 CoM 目标逐帧求解，并用原模型检查实际导出状态。"""
    if not np.asarray(inputs["feasible"], dtype=bool).all():
        raise ValueError("全身求解要求整个 CoM 计划通过独立检查")
    model = solver.tasks.robot
    time, contacts = inputs["time"], inputs["contacts"]
    feet, feet_q = inputs["foot_position"], inputs["foot_quaternion"]
    com, orientation = inputs["position"], inputs["torso_quaternion"]
    height = inputs["root_height_prior"]
    n = len(time)
    if (com.shape != (n, 3) or not np.isfinite(com).all() or len(time) < 3
            or not np.allclose(np.diff(time), 1/gait.sample_rate, atol=1e-10, rtol=0)
            or contacts.shape != (n, 2) or not np.any(contacts, axis=1).all()):
        raise ValueError("足、CoM 和接触必须使用同一有效的 50 Hz 时间轴")
    foot_links = np.stack([solver.raw.link_positions(feet[:, i], feet_q[:, i], i) for i in range(2)], axis=1)
    initial = np.asarray(inputs["initial_q"], dtype=float)
    prior, _ = nominal_state(solver)
    previous = older = None
    rows, decisions = [], []
    started = perf_counter()
    for frame in range(n):
        posture = prior.copy()
        posture[solver.tasks.angles[0]] = inputs["torso_yaw"][frame]
        # 位姿接口中的前两项只是占位，求解器的水平跟踪权重与边界均关闭。
        target = FrameTarget(foot_links[frame], feet_q[frame], np.array([0., 0., height[frame]]),
                             orientation[frame], com[frame], posture)
        state = initial if previous is None else previous[0]
        result, terminal = solver.solve(state, target, previous=previous, previous_previous=older,
                                        dt=1/gait.sample_rate, contacts=contacts[frame], preserve_initial=frame == 0,
                                        orientation_tolerance_rad=validation["root_orientation_tolerance_rad"])
        rows.append(result)
        decisions.append(terminal)
        older, previous = previous, (result.q.copy(), result.evaluation)
    solve_time = perf_counter()-started
    generalized = np.stack([row.q for row in rows])
    np.testing.assert_array_equal(generalized[0], initial)
    poses = _pose_arrays(rows, solver.raw)
    joints = actuated_positions(generalized, solver.names, model)
    velocity, _ = joint_derivatives(joints, time)
    metadata = dict(scenario=name, robot_model="roban_s22_0901", schema_version="roban_motion_v2",
                    extended_schema_version="roban_foot_com_m3_5", frame="world_Z_up_m", quaternion_order="wxyz",
                    foot_frame="sole_projection_of_link_origin", sole_offset_local=solver.raw.sole_offset,
                    sample_rate_hz=gait.sample_rate, joint_names=model.joint_names, solver_joint_names=solver.names,
                    m35_mode=mode, m35_root_xy_free=True, m35_solve_s=solve_time,
                    pre_shift_duration_s=float(inputs["pre_shift_duration_s"]),
                    **{"command_"+key: value for key, value in asdict(command).items()},
                    **{"config_"+key: value for key, value in asdict(gait).items()},
                    **{"weight_"+key: value for key, value in asdict(solver.optimizer.weights).items()})
    initial_root, initial_quat = _virtual_root_pose(initial, solver.names)
    diagnostics = dict(
        solver_joint_position=generalized, com_target=com.copy(), root_height_prior=height.copy(),
        root_prior_quaternion=orientation.copy(), posture_prior=np.broadcast_to(model.nominal, joints.shape),
        initial_joint_position=initial[solver.tasks.motor],
        initial_root_position=initial_root, initial_root_quaternion=initial_quat,
        m35_initial_joint_velocity=inputs["initial_velocity"][solver.tasks.motor],
        m35_initial_root_velocity=inputs["initial_root_velocity"],
        m35_initial_root_angular_velocity=inputs["initial_root_angular_velocity"],
        m35_initial_com_velocity=inputs["initial_com_velocity"],
        step_lift_off_time=inputs["lift_off_time"], step_touchdown_time=inputs["touchdown_time"],
        step_foot_id=inputs["swing_foot"], ik_success=np.zeros(n, dtype=bool),
    )
    diagnostics.update({key: np.asarray([getattr(row, key) for row in rows]) for key in
                        ("optimization_success", "status", "converged", "foot_feasible", "bounds_feasible", "iterations")})
    diagnostics.update({"m35_"+key: np.asarray([row[key] for row in decisions]) for key in decisions[0]})
    diagnostics.update({"m35_work_"+key: np.array([row.timings.get(key, 0.) for row in rows])
                        for key in dict.fromkeys(key for row in rows for key in row.timings)})
    diagnostics.update(_history_arrays([row.history for row in rows]))
    for i, side in enumerate(("left", "right")):
        diagnostics[side+"_target_position"], diagnostics[side+"_target_quaternion"] = feet[:, i], feet_q[:, i]
    for key in ("velocity", "acceleration", "zmp", "zmp_support_margin_m", "support_mode"):
        if key in inputs:
            diagnostics["plan_"+key] = inputs[key]
    ref = MotionReference(
        time, poses["root_position"], continuous_quaternions(poses["root_quaternion"]), joints, velocity,
        poses["foot_position"][:, 0], continuous_quaternions(poses["foot_quaternion"][:, 0]),
        poses["foot_position"][:, 1], continuous_quaternions(poses["foot_quaternion"][:, 1]), poses["com_position"],
        contacts[:, 0], contacts[:, 1], inputs["support_weight"][:, 0], inputs["support_weight"][:, 1],
        inputs["gait_phase"], metadata, diagnostics,
    )
    independent_diagnostics(ref, model, free_root_xy=True, **validation)
    diagnostics["com_acceleration"] = derivative(diagnostics["com_velocity"], time)
    diagnostics["m35_kinematic_task_success"] = diagnostics["full_validation_success"] & diagnostics["tracking_success"]
    return ref


def _attach_dynamics(reference, dynamics, effort):
    meta = reference.metadata
    settings = DynamicsSettings()
    record = analyze_reference(reference, dynamics, settings, effort, meta["pre_shift_duration_s"])
    record["root_indices"] = dynamics.root_dof_indices
    _store_dynamics(reference, record, summarize(record, meta["scenario"], meta["m35_mode"], settings))
    for key in ("touchdown_foot_index", "touchdown_impact_unknown"):
        reference.diagnostics["dy_"+key] = record[key]
    meta.update(dy_model_mjcf=dynamics.audit["mjcf_path"], dy_friction=settings.friction,
                dy_effort_limit_nm=effort, dy_diagnostic_only=not meta["validation_passed"])


def _dynamics_contract(model, path):
    from roban_newton_validation.contract import RobanContract

    config = yaml.safe_load(path.read_text())
    dynamics, contract = RobanDynamics(model), RobanContract(config)
    if (contract.mjcf != model.mjcf or contract.urdf != model.urdf
            or not np.allclose(dynamics.model.opt.gravity, config.get("gravity", [0., 0., -9.81]))):
        raise ValueError("独立逆动力学与 Newton 配置须使用相同的模型和重力")
    return dynamics, np.array([contract.parameters[name]["effort"] for name in dynamics.joint_names])


def _report_reference(path, reference):
    diagnostics = reference.diagnostics
    _atomic_npz(path, lambda staged: reference.save(staged, allow_failures=not reference.metadata["validation_passed"]))
    MotionReference.load(path, allow_failures=not reference.metadata["validation_passed"])
    print(f"{path.parent.name} {path.stem} | {len(reference.time)} 帧 | "
          f"任务 {diagnostics['m35_kinematic_task_success'].sum()} | 优化 {diagnostics['optimization_success'].sum()} | "
          f"正式 {diagnostics['reference_success'].sum()} | 力及接触 {diagnostics['dy_contact_and_dynamics_valid'].sum()}", flush=True)


def _plan_cases(output, cases, solver, config):
    from .lipm import LIPMSettings

    settings = LIPMSettings(**config["lipm"])
    old = yaml.safe_load(Path(config["com_baseline_config"]).read_text())
    capped = replace(settings, maximum_velocity_m_s=old["maximum_velocity_m_s"],
                     maximum_acceleration_m_s2=old["maximum_acceleration_m_s2"])
    (output/"com").mkdir(parents=True, exist_ok=True)
    for name in cases:
        path = output/"com"/f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if "quasistatic__feasible" in data.files:
                    continue
                planned = {key: data[key] for key in data.files}
        else:
            inputs = foot_inputs(solver, *SCENARIOS[CASES[name]], *nominal_state(solver))
            planned = plan_from_feet(solver, inputs, settings)
        # 历史准静态限值只用于对照，保持完全相同的初态、时序和支撑域。
        sensitivity = plan_from_feet(solver, planned, capped)
        fields = ("solver_status", "qp_exit_flag", "failure_reason", "solve_time_s", "transfer_from_frame",
                  "transfer_to_frame", "transfer_zmp_required_m", "transfer_zmp_upper_m", "transfer_zmp_deficit_m")
        planned.update({"quasistatic__"+key: sensitivity[key] for key in fields if key in sensitivity})
        planned.update(quasistatic__feasible=bool(sensitivity["feasible"].all()),
                       quasistatic__maximum_velocity_m_s=capped.maximum_velocity_m_s,
                       quasistatic__maximum_acceleration_m_s2=capped.maximum_acceleration_m_s2)
        _atomic_npz(path, lambda staged: np.savez_compressed(staged, **planned))
        print(f"com {name} | {planned['solver_status']} {planned['failure_reason']} | "
              f"原准静态限值 {sensitivity['solver_status']} {sensitivity['failure_reason']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--experiments", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--stage", choices=("sqp", "com", "full", "dynamics", "summarize", "all"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    legacy = yaml.safe_load(Path(config["sqp_baseline_config"]).read_text())
    output = args.output or Path(config["output_directory"])
    protected = [Path("outputs")/name for name in ("m2", "m3_1", "m3_2", "m3_3", "m3_4", "newton_validation")]
    protected += [Path(legacy[key]) for key in ("reference_directory", "com_directory", "output_directory")]
    if any(p.resolve() in (output.resolve(), *output.resolve().parents) for p in protected):
        parser.error("M3.5 必须写入独立结果目录")
    model = RobanModel()
    settings = OptimizerSettings(**legacy["settings"])
    weights = ObjectiveWeights(**(legacy["weights"] | config["weights"]))
    solver = M35Solver(model, settings, weights, **config["sqp"])
    dynamics, effort = _dynamics_contract(model, Path(config["newton_config"])) if args.stage != "com" else (None, None)
    if args.stage in ("sqp", "all"):
        (output/"sqp").mkdir(parents=True, exist_ok=True)
        for name in (name for name in args.experiments if name in REGRESSION_CASES):
            path = output/"sqp"/f"{name}.npz"
            if path.exists():
                continue
            fixed = load_fixed_case(name, legacy, solver)
            reference = solve_reference(solver, fixed, name, *SCENARIOS[CASES[name]], legacy["validation"], mode="fixed+SQP")
            _attach_dynamics(reference, dynamics, effort)
            _report_reference(path, reference)
    if args.stage in ("com", "all"):
        _plan_cases(output, args.experiments, solver, config)
    if args.stage in ("full", "all"):
        (output/"full_body").mkdir(parents=True, exist_ok=True)
        for name in args.experiments:
            path = output/"full_body"/f"{name}.npz"
            if path.exists():
                continue
            with np.load(output/"com"/f"{name}.npz", allow_pickle=False) as data:
                plan = {key: data[key] for key in data.files}
            if not plan["feasible"].all():
                print(f"full_body {name} | 保留规划失败 {plan.get('failure_reason', '')}", flush=True)
                continue
            reference = solve_reference(solver, plan, name, *SCENARIOS[CASES[name]], legacy["validation"])
            _attach_dynamics(reference, dynamics, effort)
            _report_reference(path, reference)
    if args.stage == "dynamics":
        for name in args.experiments:
            for directory in ("sqp", "full_body"):
                path = output/directory/f"{name}.npz"
                if path.is_file():
                    reference = MotionReference.load(path, allow_failures=True)
                    _attach_dynamics(reference, dynamics, effort)
                    _report_reference(path, reference)
    if args.stage in ("summarize", "all"):
        from .m35_analysis import summarize_suite

        summarize_suite(output, {key: CASES[key] for key in args.experiments}, legacy, dynamics, effort)


if __name__ == "__main__":
    main()
