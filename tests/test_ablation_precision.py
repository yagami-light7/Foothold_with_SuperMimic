"""用原模型验证 M3.4 双精度运动学及独立驻点诊断。"""

import numpy as np
from scipy.spatial.transform import Rotation

from roban_motion.optimization.ablation_bound import root_com_lateral_bound
from roban_motion.optimization.ablation_precision import MJCFKinematicsTasks, precision_diagnostics
from roban_motion.optimization.whole_body_optimizer import FrameTarget, WholeBodyOptimizer
from roban_motion.robot import RobanModel
from roban_motion.root import NominalReference


def test_float64_jacobians_match_independent_finite_differences():
    model = RobanModel()
    # 故意交换坐标顺序，覆盖解析映射和具名关节重排。
    names = (*model.joint_names[::-1], "root_pitch", "root_z", "root_roll",
             "root_x", "root_yaw", "root_y")
    tasks = MJCFKinematicsTasks(model, names)
    solver_q = np.zeros(27)
    solver_q[tasks.motor] = model.nominal + np.linspace(-0.03, 0.07, 21)
    solver_q[tasks.translation] = [0.04, -0.02, model.standing_height]
    solver_q[tasks.angles] = [0.2, 0.18, -0.15]
    foot_quaternion = Rotation.from_euler("ZYX", [[.35, .11, .35], [-.25, .56, -.18]])
    root_quaternion = Rotation.from_euler("ZYX", [-.2, .05, .4])
    targets = (
        np.array([[0.1, 0.05, 0.03], [0., -0.04, 0.04]]),
        foot_quaternion.as_quat()[:, [3, 0, 1, 2]],
        np.array([-.06, .07, .74]),
        root_quaternion.as_quat()[[3, 0, 1, 2]],
    )
    analytic = tasks.evaluate(solver_q, *targets)
    analytic_jacobian = np.vstack((analytic.foot_jacobian, analytic.com_jacobian,
                                   analytic.root_jacobian))

    def evaluate_residual(q):
        values = tasks.evaluate(q, *targets, jacobians=False)
        return np.r_[values.foot_residual, values.com, values.root_residual]

    spacing = 1e-6
    difference_jacobian = np.column_stack([
        (evaluate_residual(solver_q+spacing*direction)
         - evaluate_residual(solver_q-spacing*direction))/(2*spacing)
        for direction in np.eye(27)
    ])
    assert analytic.root_position.dtype == np.float64
    np.testing.assert_allclose(analytic_jacobian, difference_jacobian, atol=5e-9, rtol=0)


def test_precision_stationarity_keeps_actual_task_feasibility_separate():
    model = RobanModel()
    names = ["root_"+axis for axis in ("x", "y", "z", "yaw", "pitch", "roll")]+model.joint_names
    tasks = MJCFKinematicsTasks(model, names)
    q = np.r_[[0, 0, model.standing_height, 0, 0, 0], model.nominal]
    identity = [1, 0, 0, 0]
    actual = tasks.evaluate(q, np.zeros((2, 3)), [identity, identity], q[:3], identity)
    target = FrameTarget(actual.foot_position, actual.foot_quaternion, actual.root_position,
                         actual.root_quaternion, actual.com, q)
    optimizer = WholeBodyOptimizer(tasks, names, model.joint_names, np.r_[[-np.inf]*6, model.limits[:, 0]],
                                   np.r_[[np.inf]*6, model.limits[:, 1]], model.velocity_limits)
    feasible = precision_diagnostics(optimizer, q, target, com_limit_m=.002)
    assert feasible["stationary"] and feasible["com_constraint"]
    assert feasible["cost"] == 0.
    # 平移目标质心 1 cm，原配置的零足残差仍在，质心球的可行性单独失败。
    shifted_target = FrameTarget(target.foot_position, target.foot_quaternion, target.root_position,
                                 target.root_quaternion, target.com+[.01, 0., 0.], q)
    shifted = precision_diagnostics(optimizer, q, shifted_target, com_limit_m=.002)
    assert shifted["foot_constraint"]
    assert not shifted["com_constraint"] and not shifted["stationary"]
    np.testing.assert_allclose(shifted["com_error_m"], .01, atol=1e-14)


def test_geometry_bound_covers_actual_poses_across_waist_range():
    """用实际足目标检查上界覆盖腰偏航两端与分区间的真实质量中心。"""
    model = RobanModel()
    raw = NominalReference.from_model(model)
    names = [f"root_{axis}" for axis in ("x", "y", "z", "yaw", "pitch", "roll")] + model.joint_names
    tasks = MJCFKinematicsTasks(model, names)
    identity = np.array([1., 0., 0., 0.])
    waist = model.joint_names.index("waist_yaw_joint")
    lo, hi = model.limits[waist]
    for yaw in (lo, lo+.007, -.37, .81, hi):
        q = np.r_[[.004, -.006, model.standing_height, 0., .005, 0.], model.nominal]
        q[6+waist] = yaw
        actual = tasks.evaluate(q, np.zeros((2, 3)), np.tile(identity, (2, 1)),
                                q[:3], identity, jacobians=False)
        soles = np.array([raw.sole_positions(actual.foot_position[i], actual.foot_quaternion[i], i)
                          for i in range(2)])
        for side in (-1., 1.):
            bound = root_com_lateral_bound(
                model, [0., 0., model.standing_height], identity, soles,
                actual.foot_quaternion, [0., side*.12441, .64], yaw_bins=120,
            )
            assert bound["possible_yaw_bins"] >= 1
            assert bound["com_projection_upper_m"] >= side*actual.com[1]
