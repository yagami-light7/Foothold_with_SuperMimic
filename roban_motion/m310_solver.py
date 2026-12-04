"""对 M3.6/3.9 原数学问题的 CPU 工作空间和重复计算优化。"""

from math import cos, sin
from time import perf_counter

import mujoco
import numpy as np

from .footstep import quaternion_multiply
from .optimization.ablation_precision import MJCFKinematicsTasks, _log_left_jacobian_inverse, precision_diagnostics
from .optimization.m36_solver import M36Solver, _MotionPriorOptimizer
from .optimization.task_jacobians import TaskEvaluation


class _PreparedTasks(MJCFKinematicsTasks):
    """保持双精度，复用目标逆四元数、映射阵和 MuJoCo 运行空间。"""

    def __init__(self, model, names):
        super().__init__(model, names)
        root = self.root_vel_address
        self.body_ids = np.asarray([*self.foot_bodies, self.root_body])
        self.map = np.zeros((27, 27))
        self.map[np.arange(root, root+3), self.translation] = 1.
        self.map[self.motor_vel, self.motor] = 1.
        self.angular_rows = np.arange(root+3, root+6)[:, None]
        self.lower_geometric_workspace = np.empty((2, 3, 27))
        self.com_workspace = np.empty((3, 27))
        self._coordinates = np.full(27, np.nan)
        self._last_angles = None
        self._targets = ()

    def _kinematics(self, q):
        state = np.asarray(q, dtype=np.float64)
        if state.shape != (27,) or not np.isfinite(state).all():
            raise ValueError("双精度诊断需要 27 个有限配置坐标")
        if np.array_equal(state, self._coordinates):
            return self._last_angles, None
        angles = state[self.angles]
        yaw, pitch, roll = angles*.5
        zc, zs, yc, ys, xc, xs = cos(yaw), sin(yaw), cos(pitch), sin(pitch), cos(roll), sin(roll)
        qpos = self.data.qpos
        root = self.root_pos_address
        qpos[root:root+3] = state[self.translation]
        qpos[root+3:root+7] = (
            zc*yc*xc+zs*ys*xs, zc*yc*xs-zs*ys*xc,
            zc*ys*xc+zs*yc*xs, zs*yc*xc-zc*ys*xs,
        )
        qpos[self.robot.qpos_indices] = state[self.motor]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self._coordinates[:] = state
        self._last_angles = angles
        return angles, None

    def _velocity_mapping(self, angles, rotation):
        # ZYX 虚拟轴在浮基局部坐标的等价解析表达，避免为每个轴构造 Rotation。
        _, pitch, roll = angles
        cp, sp, cr, sr = cos(pitch), sin(pitch), cos(roll), sin(roll)
        self.map[self.angular_rows, self.angles] = ((-sp, 0., 1.), (sr*cp, cr, 0.), (cr*cp, -sr, 0.))
        return self.map

    def evaluate(self, q, foot_target_position, foot_target_quaternion, root_target_position, root_target_quaternion,
                 jacobians=True):
        start = perf_counter()
        angles, rotation = self._kinematics(q)
        inputs = (foot_target_position, foot_target_quaternion, root_target_position, root_target_quaternion)
        if not self._targets or not all(a is b for a, b in zip(inputs, self._targets, strict=True)):
            self._targets = inputs
            self._desired_position = np.vstack((foot_target_position, root_target_position))
            inverse = np.vstack((foot_target_quaternion, root_target_quaternion))
            inverse /= np.linalg.norm(inverse, axis=1)[:, None]
            inverse[:, 1:] *= -1.
            self._desired_inverse = inverse
        data = self.data
        positions, quaternions = data.xpos[self.body_ids], data.xquat[self.body_ids]
        relative = quaternion_multiply(quaternions, self._desired_inverse)
        relative[relative[:, 0] < 0.] *= -1.
        vector = relative[:, 1:]
        norm = np.linalg.norm(vector, axis=1)
        factor = np.divide(2*np.arctan2(norm, relative[:, 0]), norm, out=np.full(3, 2.), where=norm > 1e-12)
        rotation_error = factor[:, None]*vector
        error = np.column_stack((positions-self._desired_position, rotation_error))
        com = data.subtree_com[self.root_body].copy()
        jac_start = perf_counter()
        foot_jac, root_jac, com_jac = None, None, None
        if jacobians:
            mapping = self._velocity_mapping(angles, rotation)
            pose_jac = np.empty((3, 6, 27))
            lin, ang = self.lower_geometric_workspace
            for i, body in enumerate(self.body_ids):
                mujoco.mj_jacBody(self.model, data, lin, ang, body)
                pose_jac[i, :3] = lin @ mapping
                pose_jac[i, 3:] = _log_left_jacobian_inverse(rotation_error[i]) @ ang @ mapping
            mujoco.mj_jacSubtreeCom(self.model, data, self.com_workspace, self.root_body)
            com_jac = self.com_workspace @ mapping
            foot_jac, root_jac = pose_jac[:2].reshape(12, 27), pose_jac[2]
        return TaskEvaluation(error[:2].reshape(-1), foot_jac, com, com_jac, error[2], root_jac,
                              positions[:2], quaternions[:2], positions[2], quaternions[2],
                              dict(mjcf_fk_s=jac_start-start, mjcf_jacobian_s=perf_counter()-jac_start))


class _PreparedCost(_MotionPriorOptimizer):
    """保留全部二次项，重用选择阵和原权重模板。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        w = self.weights
        self.selector = np.eye(27)[self.motor]
        posture, velocity, acceleration = (np.full(21, v) for v in (w.posture, w.velocity, w.acceleration))
        posture[self.upper_mask] = velocity[self.upper_mask] = acceleration[self.upper_mask] = 0.
        self.coefficients = np.r_[
            np.full(3, w.com), w.root_xy, w.root_xy, w.root_z, np.full(3, w.root_orientation),
            posture, velocity, np.full(3, w.root_velocity), acceleration, np.full(3, w.root_acceleration),
        ]
        self.steady_selectors = self.selector/.02, self.selector/.02**2

    def _cost(self, evaluation, q, target, previous, previous_previous, dt):
        size = 30 if previous is None else 54 if previous_previous is None else 78
        residual = np.empty(size)
        residual[:3], residual[3:9] = evaluation.com-target.com, evaluation.root_residual
        motor = self.motor
        residual[9:30] = q[motor]-target.posture[motor]
        if size >= 54:
            pq, pe = previous
            residual[30:51] = (q[motor]-pq[motor])/dt-target.prior_velocity[motor]
            residual[51:54] = (evaluation.root_position-pe.root_position)/dt-target.prior_velocity[self.translation]
        if size == 78:
            ppq, ppe = previous_previous
            residual[54:75] = (q[motor]-2*pq[motor]+ppq[motor])/dt**2-target.prior_acceleration[motor]
            residual[75:78] = (evaluation.root_position-2*pe.root_position+ppe.root_position)/dt**2-target.prior_acceleration[self.translation]
        jacobian = None
        if evaluation.root_jacobian is not None:
            jacobian = np.empty((size, 27))
            jacobian[:3], jacobian[3:9], jacobian[9:30] = evaluation.com_jacobian, evaluation.root_jacobian, self.selector
            if size >= 54:
                jacobian[30:51] = self.steady_selectors[0] if dt == .02 else self.selector/dt
                jacobian[51:54] = evaluation.root_jacobian[:3]/dt
            if size == 78:
                jacobian[54:75] = self.steady_selectors[1] if dt == .02 else self.selector/dt**2
                jacobian[75:78] = evaluation.root_jacobian[:3]/dt**2
        weights = self.coefficients[:size].copy()
        return float(.5*np.sum(weights*residual**2)), residual, jacobian, weights


class FastWholeBodySolver(M36Solver):
    """K 只加速 FK/Jacobian，C 再重用代价和同点全雅可比。"""

    def __init__(self, *args, profile="C", **kwargs):
        if profile not in ("K", "C"):
            raise ValueError("CPU 求解优化组只能是 K 或 C")
        self.profile = profile
        super().__init__(*args, **kwargs)

    def _make_optimizer(self, model, lower, upper, settings, weights):
        self.tasks = _PreparedTasks(model, self.names)
        if self.profile == "K":
            return super()._make_optimizer(model, lower, upper, settings, weights)
        if self.upper_settings.mode != "preserve":
            raise ValueError("该快速代价仅适用于精确固定上身模式")
        upper_mask = np.array([not name.startswith("leg_") for name in model.joint_names])
        self.upper_names = tuple(name for name, keep in zip(model.joint_names, upper_mask) if keep)
        self.upper_indices = np.asarray(self.tasks.motor)[upper_mask]
        return _PreparedCost(self.tasks, self.names, model.joint_names, lower, upper, model.velocity_limits,
                             settings, weights, upper=self.upper_settings, upper_mask=upper_mask)

    def _terminal_check(self, frame, target, previous, previous_previous, dt):
        # 仍重做驻点投影和限位检查。返回点已具完整 Jacobian 时复用同点 FK。
        state = frame.evaluation if self.profile == "C" and frame.evaluation.root_jacobian is not None else None
        return precision_diagnostics(self.optimizer, frame.q, target, previous=previous,
                                     previous_previous=previous_previous, dt=dt, evaluation=state)
