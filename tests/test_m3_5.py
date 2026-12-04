"""复核 M3.5 无外部动作片段的足轨迹输入和正式站立输出。"""

import numpy as np

from roban_motion.gait import GaitConfig, GaitParameters
from roban_motion.lipm import LIPMSettings
from roban_motion.m2 import SCENARIOS, initial_state
from roban_motion.m3_5 import foot_inputs, nominal_state, plan_from_feet, solve_reference
from roban_motion.optimization.m35_solver import M35Solver
from roban_motion.reference import MotionReference
from roban_motion.robot import RobanModel
from roban_motion.trajectory import plan_motion


def test_foot_input_keeps_m2_targets_without_root_reconstruction_dependency():
    model = RobanModel()
    solver = M35Solver(model)
    parameters, gait = SCENARIOS["S7"]
    planned = foot_inputs(solver, parameters, gait, *nominal_state(solver))
    old = plan_motion(parameters, gait, *initial_state(model, solver.raw), raw_reference=solver.raw)
    np.testing.assert_array_equal(planned["time"], old.time)
    np.testing.assert_array_equal(planned["contacts"], old.contacts)
    np.testing.assert_allclose(planned["foot_position"], np.stack((old.left_foot_position, old.right_foot_position), axis=1), atol=2e-15)
    np.testing.assert_allclose(planned["torso_quaternion"], old.root_quaternion, atol=2e-15)
    assert "root_position" not in planned


def test_nominal_clip_round_trips_default_gate(tmp_path):
    solver = M35Solver(RobanModel())
    command = GaitParameters(0.0, 0.0, 0.35, 0.0)
    gait = GaitConfig(duration=0.10, start_delay=0.0, end_delay=0.0)
    initial, initial_velocity = nominal_state(solver)
    # 全局平移远离原点，验证优化器不使用 Root XY 位置目标或固定工作域。
    initial[solver.tasks.translation[:2]] = [1.0, -0.75]
    planned = plan_from_feet(solver, foot_inputs(solver, command, gait, initial, initial_velocity), LIPMSettings())
    limits = dict(tracking_tolerance_m=.002, root_position_tolerance_m=.25, root_orientation_tolerance_rad=.10)
    ref = solve_reference(solver, planned, "E0", command, gait, limits)
    destination = tmp_path/"E0.npz"
    ref.save(destination)
    reread = MotionReference.load(destination)
    np.testing.assert_array_equal(reread.diagnostics["solver_joint_position"][0], initial)
    np.testing.assert_allclose(reread.root_position[:, :2], np.broadcast_to(initial[:2], (len(ref.time), 2)), atol=1e-9)
    assert reread.diagnostics["reference_success"].all()
