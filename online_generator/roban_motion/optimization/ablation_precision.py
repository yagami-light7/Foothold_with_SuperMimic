"""M3.4 在原 MJCF 上进行 float64 复算、驻点检查与代表性多初值求解。"""

from __future__ import annotations

from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..collision import CollisionDiagnostics
from .nullspace import decompose
from .task_jacobians import TaskEvaluation


def _rotation(quaternion):
    return Rotation.from_quat(np.take(quaternion, [1, 2, 3, 0], axis=-1))


def _log_left_jacobian_inverse(vector):
    """世界系左扰动下 SO(3) 对数的解析导数，零角附近用泰勒展开。"""
    x, y, z = vector
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    theta = np.linalg.norm(vector)
    if theta < 1e-4:
        coefficient = 1/12 + theta**2/720
    else:
        half = theta/2
        coefficient = (1-half/np.tan(half))/theta**2
    return np.eye(3)-0.5*skew+coefficient*(skew @ skew)


class MJCFKinematicsTasks:
    """以同一具名 27 坐标计算原 MJCF 的双精度任务值与 Jacobian。"""

    state_dtype = np.float64

    def __init__(self, model, solver_joint_names):
        self.robot = model
        self.model = model.mj
        self.data = mujoco.MjData(self.model)
        self.names = tuple(solver_joint_names)
        xyz = tuple("root_"+axis for axis in ("x", "y", "z"))
        angles = tuple("root_"+axis for axis in ("yaw", "pitch", "roll"))
        required = xyz + angles + tuple(model.joint_names)
        if len(self.names) != 27 or set(self.names) != set(required):
            raise ValueError("双精度诊断要求原求解器的 27 个唯一坐标")
        self.translation = [self.names.index(name) for name in xyz]
        self.angles = [self.names.index(name) for name in angles]
        self.motor = [self.names.index(name) for name in model.joint_names]
        self.root_body = self.model.body(model.base).id
        self.foot_bodies = [self.model.body(name).id for name in model.feet]
        free, = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if (self.model.nq, self.model.nv) != (28, 27) or self.model.jnt_bodyid[free] != self.root_body:
            raise ValueError("原 MJCF 的浮基维数或胸根位置不匹配")
        self.root_pos_address = int(self.model.jnt_qposadr[free])
        self.root_vel_address = int(self.model.jnt_dofadr[free])
        self.motor_vel = self.model.jnt_dofadr[model.joint_ids]
        self._collision = None

    def _kinematics(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (27,) or not np.isfinite(q).all():
            raise ValueError("双精度诊断需要 27 个有限配置坐标")
        qpos = self.data.qpos
        root = self.root_pos_address
        angles = q[self.angles]
        rotation = Rotation.from_euler("ZYX", angles)
        qpos[root:root+3] = q[self.translation]
        qpos[root+3:root+7] = rotation.as_quat()[[3, 0, 1, 2]]
        qpos[self.robot.qpos_indices] = q[self.motor]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return angles, rotation

    def _velocity_mapping(self, angles, rotation):
        """世界平移与局部自由基角速度由 ZYX 虚拟关节的速率映射。"""
        yaw, pitch, _ = angles
        rz = Rotation.from_rotvec([0., 0., yaw])
        ry = Rotation.from_rotvec([0., pitch, 0.])
        world_axes = np.column_stack((
            [0., 0., 1.], rz.apply([0., 1., 0.]), (rz*ry).apply([1., 0., 0.]),
        ))
        mapping = np.zeros((27, 27))
        root = self.root_vel_address
        mapping[np.arange(root, root+3), self.translation] = 1.
        mapping[root+3:root+6, self.angles] = rotation.inv().apply(world_axes.T).T
        mapping[self.motor_vel, self.motor] = 1.
        return mapping

    def evaluate(
        self, q, foot_target_position, foot_target_quaternion,
        root_target_position, root_target_quaternion, jacobians=True,
    ):
        """使用实际双脚 link 原点，残差方向与 GPU 任务一致。"""
        start = perf_counter()
        angles, rotation = self._kinematics(q)
        ids = [*self.foot_bodies, self.root_body]
        positions = self.data.xpos[ids].copy()
        quaternions = self.data.xquat[ids].copy()
        desired_position = np.vstack((foot_target_position, root_target_position))
        desired_quaternion = np.vstack((foot_target_quaternion, root_target_quaternion))
        rotation_error = (_rotation(quaternions)*_rotation(desired_quaternion).inv()).as_rotvec()
        pose_error = np.column_stack((positions-desired_position, rotation_error))
        center = self.data.subtree_com[self.root_body].copy()
        jacobian_started = perf_counter()
        pose_jacobian, com_jacobian = None, None
        if jacobians:
            q_to_v = self._velocity_mapping(angles, rotation)
            pose_jacobian = np.empty((3, 6, 27))
            for i, body in enumerate(ids):
                linear, angular = np.empty((2, 3, 27))
                mujoco.mj_jacBody(self.model, self.data, linear, angular, body)
                pose_jacobian[i, :3] = linear @ q_to_v
                pose_jacobian[i, 3:] = _log_left_jacobian_inverse(rotation_error[i]) @ angular @ q_to_v
            velocity_jacobian = np.empty((3, 27))
            mujoco.mj_jacSubtreeCom(self.model, self.data, velocity_jacobian, self.root_body)
            com_jacobian = velocity_jacobian @ q_to_v
        return TaskEvaluation(
            pose_error[:2].reshape(-1),
            pose_jacobian[:2].reshape(12, 27) if jacobians else None,
            center, com_jacobian, pose_error[2],
            pose_jacobian[2] if jacobians else None,
            positions[:2], quaternions[:2], positions[2], quaternions[2],
            dict(mjcf_fk_s=jacobian_started-start, mjcf_jacobian_s=perf_counter()-jacobian_started),
        )

    def clearance(self, q, contacts):
        """用原 M3.3 几何诊断独立复核代表性候选。"""
        if self._collision is None:
            self._collision = CollisionDiagnostics(self.robot)
        self._kinematics(q)
        collision = self._collision.inspect_data(self.data, bool(contacts[0]), bool(contacts[1]))
        depth = float(np.max(collision["collision_depth"]))
        ground = float(np.min(collision["foot_ground_min_z"]))
        return depth, ground, depth <= self._collision.penetration_tolerance and ground >= -0.001


def _evaluate(optimizer, q, target, *, jacobians=False):
    return optimizer.tasks.evaluate(
        q, target.foot_position, target.foot_quaternion, target.root_position,
        target.root_quaternion, jacobians=jacobians,
    )


def _position_bounds(optimizer, target, previous, dt, previous_previous=None):
    return optimizer.trajectory_bounds(target, previous, previous_previous, dt)


def _projected_gradient(optimizer, q, target, evaluation, gradient, previous, previous_previous, dt, com_limit_m):
    """重算原单位 Hessian 驻点 QP，C 的线性 CoM 球用支撑半平面逐步逼近。"""
    settings = optimizer.settings
    space = decompose(evaluation.foot_jacobian, evaluation.foot_residual,
                      rtol=settings.rank_relative_tolerance, atol=settings.rank_absolute_tolerance)
    if not space.consistent:
        return np.nan, "linearized_feet_infeasible", np.nan
    trust = np.full(27, settings.trust_joint_rad)
    trust[optimizer.translation] = settings.trust_translation_m
    trust[optimizer.rotation] = settings.trust_rotation_rad
    lower, upper = _position_bounds(optimizer, target, previous, dt, previous_previous)
    lower = np.maximum(lower-q, -trust)
    upper = np.minimum(upper-q, trust)
    linearization = (
        None if com_limit_m is None else
        (evaluation.com-target.com, evaluation.com_jacobian, com_limit_m)
    )
    timings = dict(qp_construction_s=0., qp_solve_s=0., qp_iterations=0)
    projection, _, _ = optimizer._reduced_qp(
        np.eye(space.nullity), space.Z.T @ gradient, space, lower, upper, timings, linearization,
    )
    if not projection.success:
        return np.nan, projection.status, projection.primal_residual
    return float(np.linalg.norm(space.Z @ projection.solution)), projection.status, projection.primal_residual


def precision_diagnostics(
    optimizer, q, target, *, previous=None, previous_previous=None, dt=.02, com_limit_m=None, evaluation=None,
):
    """对同一配置复算真实目标、驻点与活跃界，保持原时序正则的量纲。"""
    q = np.asarray(q, dtype=float)
    if evaluation is None:
        evaluation = _evaluate(optimizer, q, target, jacobians=True)
    cost, residual, jacobian, weight = optimizer._cost(
        evaluation, q, target, previous, previous_previous, dt,
    )
    gradient = jacobian.T @ (weight*residual)
    projected, status, qp_residual = _projected_gradient(
        optimizer, q, target, evaluation, gradient, previous, previous_previous, dt, com_limit_m,
    )
    lower, upper = _position_bounds(optimizer, target, previous, dt, previous_previous)
    foot = evaluation.foot_residual.reshape(2, 6)
    com_error = float(np.linalg.norm(evaluation.com-target.com))
    box_margin = min(float(np.min(q-lower)), float(np.min(upper-q)))
    box_ok = box_margin >= -1e-7
    foot_ok = optimizer.foot_feasible(evaluation)
    com_ok = com_limit_m is None or com_error <= com_limit_m
    parts = 0.5*weight*residual**2
    return dict(
        cost=cost, com_cost=float(parts[:3].sum()), root_cost=float(parts[3:9].sum()),
        posture_cost=float(parts[9:30].sum()), temporal_cost=float(parts[30:].sum()),
        com_position=evaluation.com, root_position=evaluation.root_position,
        root_quaternion=evaluation.root_quaternion, foot_position=evaluation.foot_position,
        foot_quaternion=evaluation.foot_quaternion,
        com_error_m=com_error, root_xy_error_m=float(np.linalg.norm(evaluation.root_residual[:2])),
        root_z_error_m=abs(float(evaluation.root_residual[2])),
        root_orientation_error_rad=float(np.linalg.norm(evaluation.root_residual[3:])),
        foot_error_m=float(np.linalg.norm(foot[:, :3], axis=1).max()),
        foot_orientation_error_rad=float(np.linalg.norm(foot[:, 3:], axis=1).max()),
        projected_gradient=projected, projected_qp_status=status, projected_qp_primal_residual=qp_residual,
        stationary=bool(foot_ok and box_ok and com_ok and
                        projected <= optimizer.settings.projected_gradient_tolerance),
        foot_constraint=foot_ok, box_constraint=box_ok, box_min_margin=box_margin,
        com_constraint=com_ok, active_box_count=int(((q-lower <= 1e-7) | (upper-q <= 1e-7)).sum()),
        active_box_mask=(q-lower <= 1e-7) | (upper-q <= 1e-7),
    )


def evaluate_history(optimizer, prior_q, older_q, target):
    """把前序配置交给相同 FK 后端重算，避免跨精度混用 Root 位移。"""
    return tuple(
        None if q is None else (np.asarray(q), _evaluate(optimizer, q, target))
        for q in (prior_q, older_q)
    )


def compare_precision(
    device, precise, q, target, *, prior_q=None, older_q=None, dt=.02, com_limit_m=None,
):
    """比较同一广义配置的两种模型，并实测相邻 float32 根高度的代价刻度。"""
    device_history = evaluate_history(device, prior_q, older_q, target)
    precise_history = evaluate_history(precise, prior_q, older_q, target)
    rows = []
    for optimizer, history in ((device, device_history), (precise, precise_history)):
        previous, previous_previous = history
        rows.append(precision_diagnostics(
            optimizer, q, target, previous=previous, previous_previous=previous_previous,
            dt=dt, com_limit_m=com_limit_m,
        ))
    normal_q = np.asarray(q, dtype=float)
    root_z = int(device.translation[2])
    previous, older = device_history
    repeat = _evaluate(device, normal_q, target)
    repeat_cost = device._cost(repeat, normal_q, target, previous, older, dt)[0]
    nearby = []
    for direction in (-np.inf, np.inf):
        neighbor = normal_q.copy()
        neighbor[root_z] = np.nextafter(np.float32(neighbor[root_z]), np.float32(direction))
        sample = _evaluate(device, neighbor, target)
        nearby.append(device._cost(sample, neighbor, target, previous, older, dt)[0]-rows[0]["cost"])
    output = {f"{label}_{key}": value for label, row in zip(("float32", "mjcf64"), rows, strict=True)
              for key, value in row.items()}
    output.update(
        device_repeat_cost_difference=repeat_cost-rows[0]["cost"],
        device_root_z_ulp_cost_differences=np.asarray(nearby),
        mjcf_device_com_difference_m=float(np.linalg.norm(rows[0]["com_position"]-rows[1]["com_position"])),
        mjcf_device_root_difference_m=float(np.linalg.norm(rows[0]["root_position"]-rows[1]["root_position"])),
        mjcf_device_foot_difference_m=float(np.linalg.norm(
            rows[0]["foot_position"]-rows[1]["foot_position"], axis=1,
        ).max()),
    )
    return output


def diagnose_multistart(
    optimizer, q, native_q, target, *, previous=None, previous_previous=None,
    dt=.02, com_limit_m=None, seed=0, counterpart=None, contacts=(True, True),
):
    """保留每个初值的求解结果与碰撞后验检查，不改动正式参考。"""
    lower, upper = _position_bounds(optimizer, target, previous, dt, previous_previous)
    if not np.all(lower <= upper):
        raise ValueError("多初值诊断的原位置及速度盒为空")
    generator = np.random.default_rng(seed)
    perturbation = np.zeros(27)
    perturbation[optimizer.translation] = [0.012, 0.035, 0.004]
    perturbation[optimizer.rotation] = generator.uniform(-0.04, 0.04, size=3)
    perturbation[optimizer.motor] = generator.uniform(-0.06, 0.06, size=21)
    center = np.asarray(q if previous is None else previous[0], dtype=float)
    candidates = [("trajectory", q), ("native", native_q),
                  ("perturb_plus", center+perturbation), ("perturb_minus", center-perturbation)]
    if counterpart is not None:
        candidates.append(("counterpart", counterpart))
    rows = []
    for label, initial in candidates:
        initial = np.asarray(initial, dtype=float)
        bounded = np.clip(initial, lower, upper)
        kwargs = {} if com_limit_m is None else {"com_tolerance_m": com_limit_m}
        result = optimizer.solve(
            bounded, target, previous=previous, previous_previous=previous_previous,
            dt=dt, numerical_robustness=True, **kwargs,
        )
        check = precision_diagnostics(
            optimizer, result.q, target, previous=previous, previous_previous=previous_previous,
            dt=dt, com_limit_m=com_limit_m,
        )
        depth, ground, geometry_ok = optimizer.tasks.clearance(result.q, contacts)
        rows.append(dict(
            seed_kind=label, seed_q=bounded, seed_clip_max=float(np.max(abs(initial-bounded))),
            solved_q=result.q, termination=result.status, iterations=result.iterations,
            solve_time_s=result.timings["frame_total_s"], strict_solver_converged=result.converged,
            strict_optimization_success=result.optimization_success,
            collision_depth_max_m=depth, ground_min_z_m=ground, geometry_ok=geometry_ok,
            external_constraints_ok=bool(geometry_ok and check["foot_constraint"]
                                         and check["box_constraint"] and check["com_constraint"]),
            **check,
        ))
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
