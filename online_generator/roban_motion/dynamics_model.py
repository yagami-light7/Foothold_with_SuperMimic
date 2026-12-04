"""在原 Roban MJCF 上重建自由基导数、逆动力学和足接触运动学。"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np

from .collision import CollisionDiagnostics
from .robot import RobanModel
from .root import NominalReference
from .support_geometry import SupportGeometry


@dataclass(frozen=True)
class DynamicsFrame:
    mass_matrix: np.ndarray
    bias: np.ndarray
    passive: np.ndarray
    rhs: np.ndarray
    jacobian: np.ndarray
    sole_position: np.ndarray
    sole_rotation: np.ndarray
    contact_velocity: np.ndarray
    contact_acceleration: np.ndarray
    inverse_error: float
    timings: dict[str, float]


class RobanDynamics:
    """独立模型副本保留原惯量、重力和被动力，禁用内置约束求解。"""

    def __init__(self, robot: RobanModel | None = None):
        started = perf_counter()
        self.robot = robot or RobanModel()
        self.model = model = copy.copy(self.robot.mj)
        # 由外部 QP 唯一计算接触力，原模型及资产保持只读。
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.data = mujoco.MjData(model)
        self.joint_names = tuple(self.robot.joint_names)
        base = model.body(self.robot.base).id
        free, = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if model.jnt_bodyid[free] != base or (model.nq, model.nv, model.nu) != (28, 27, 21):
            raise ValueError("原模型自由基及驱动维数不符合 Roban 数据契约")
        self.root_qpos_indices = np.arange(model.jnt_qposadr[free], model.jnt_qposadr[free] + 7)
        self.root_dof_indices = np.arange(model.jnt_dofadr[free], model.jnt_dofadr[free] + 6)
        self.drive_qpos_indices = model.jnt_qposadr[self.robot.joint_ids].copy()
        self.drive_dof_indices = model.jnt_dofadr[self.robot.joint_ids].copy()
        actuator_joints = model.actuator_trnid[:, 0]
        if (set(actuator_joints) != set(self.robot.joint_ids)
                or np.intersect1d(self.drive_dof_indices, self.root_dof_indices).size
                or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                or not np.allclose(model.actuator_gear, [1, 0, 0, 0, 0, 0], rtol=0, atol=1e-12)):
            raise ValueError("动力学 QP 只支持 21 个一对一单位力矩驱动")
        geometry = CollisionDiagnostics(self.robot)
        nominal = NominalReference.from_model(self.robot, geometry)
        self.sole_offsets = nominal.sole_offset.copy()
        self.support_polygons_local = SupportGeometry.from_collision(
            geometry, self.sole_offsets,
        ).local_polygons
        self.foot_ids = tuple(model.body(name).id for name in self.robot.feet)
        self.mass_kg = float(mujoco.mj_getTotalmass(model))
        self.audit = dict(
            mjcf_path=str(self.robot.mjcf), urdf_path=str(self.robot.urdf),
            dynamics_model_version=mujoco.__version__,
            nq=model.nq, nv=model.nv, nu=model.nu,
            joint_names=np.asarray(self.joint_names),
            root_dof_indices=self.root_dof_indices.copy(),
            drive_dof_indices=self.drive_dof_indices.copy(),
            gravity=model.opt.gravity.copy(), mass_kg=self.mass_kg,
            root_inertial_offset=model.body_ipos[base].copy(),
            body_names=np.asarray([model.body(i).name for i in range(model.nbody)]),
            body_mass=model.body_mass.copy(), body_inertia=model.body_inertia.copy(),
            body_inertial_position=model.body_ipos.copy(), body_inertial_quaternion=model.body_iquat.copy(),
            joint_axis=model.jnt_axis[self.robot.joint_ids].copy(),
            joint_range=model.jnt_range[self.robot.joint_ids].copy(),
            passive_damping=model.dof_damping.copy(), armature=model.dof_armature.copy(),
            joint_frictionloss=model.dof_frictionloss.copy(), sole_offsets=self.sole_offsets.copy(),
            internal_constraints_disabled=True,
        )
        self.build_time_s = perf_counter() - started

    def reference_qpos(self, reference) -> np.ndarray:
        """用具名关节和原始胸根节点组装位置，无轨迹滤波或重采样。"""
        names = tuple(reference.metadata["joint_names"])
        if len(names) != len(self.joint_names) or set(names) != set(self.joint_names):
            raise ValueError("参考关节名称与 Roban MJCF 不一致")
        if (reference.metadata.get("frame") != "world_Z_up_m"
                or reference.metadata.get("quaternion_order") != "wxyz"):
            raise ValueError("动力学输入要求世界米制 Z 向上与 wxyz 胸根四元数")
        n = len(reference.time)
        root = np.asarray(reference.root_position, dtype=float)
        quaternion = np.asarray(reference.root_quaternion, dtype=float)
        drives = np.asarray(reference.joint_position, dtype=float)
        if root.shape != (n, 3) or quaternion.shape != (n, 4) or drives.shape != (n, 21):
            raise ValueError("参考位置必须包含逐节点胸根及 21 个驱动坐标")
        position = np.empty((n, self.model.nq))
        # 允许导出中的单位四元数舍入误差，仅在计算副本中校正范数。
        norms = np.linalg.norm(quaternion, axis=1)
        if not np.allclose(norms, 1.0, atol=2e-5, rtol=0):
            raise ValueError("动力学输入包含非单位或无效胸根四元数")
        position[:, self.root_qpos_indices[:3]] = root
        position[:, self.root_qpos_indices[3:]] = quaternion / norms[:, None]
        position[:, self.drive_qpos_indices] = drives[:, [names.index(name) for name in self.joint_names]]
        if not np.isfinite(position).all():
            raise ValueError("动力学输入包含无效配置，应先保留并报告原参考失败")
        return position

    def frame(self, qpos, velocity, acceleration) -> DynamicsFrame:
        """计算 27 个方程和双足世界系点 Jacobian，独立核对 MuJoCo 逆动力学。"""
        total_started = perf_counter()
        model, data = self.model, self.data
        qpos, velocity, acceleration = (np.asarray(x, dtype=float) for x in (qpos, velocity, acceleration))
        if (qpos.shape != (model.nq,) or velocity.shape != (model.nv,) or acceleration.shape != (model.nv,)
                or not all(np.isfinite(x).all() for x in (qpos, velocity, acceleration))):
            raise ValueError("动力学帧要求有限的 qpos[28]、velocity[27]、acceleration[27]")
        data.qpos[:] = qpos
        data.qvel[:] = velocity

        started = perf_counter()
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_crb(model, data)
        mass_matrix = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass_matrix)
        if not np.isfinite(mass_matrix).all() or not np.allclose(mass_matrix, mass_matrix.T, atol=1e-12, rtol=0):
            raise RuntimeError("原模型质量矩阵非有限或不对称")
        np.linalg.cholesky(mass_matrix)
        mass_matrix_s = perf_counter() - started

        started = perf_counter()
        mujoco.mj_fwdVelocity(model, data)
        bias, passive = data.qfrc_bias.copy(), data.qfrc_passive.copy()
        rhs = mass_matrix @ acceleration + bias - passive
        bias_s = perf_counter() - started

        started = perf_counter()
        jacobian = np.empty((2, 6, model.nv))
        jacobian_dot = np.empty_like(jacobian)
        positions = np.empty((2, 3))
        rotations = data.xmat[list(self.foot_ids)].reshape(2, 3, 3).copy()
        for foot, body in enumerate(self.foot_ids):
            positions[foot] = data.xpos[body] + rotations[foot] @ self.sole_offsets[foot]
            mujoco.mj_jac(model, data, jacobian[foot, :3], jacobian[foot, 3:], positions[foot], body)
            mujoco.mj_jacDot(model, data, jacobian_dot[foot, :3], jacobian_dot[foot, 3:], positions[foot], body)
        contact_velocity = jacobian @ velocity
        contact_acceleration = jacobian @ acceleration + jacobian_dot @ velocity
        contact_jacobian_s = perf_counter() - started

        started = perf_counter()
        data.qacc[:] = acceleration
        mujoco.mj_inverse(model, data)
        inverse_error = float(np.max(np.abs(data.qfrc_inverse - rhs)))
        if not np.allclose(data.qfrc_inverse, rhs, rtol=1e-9, atol=1e-9):
            raise RuntimeError("质量矩阵/偏置分解与独立递归逆动力学不一致")
        inverse_check_s = perf_counter() - started
        return DynamicsFrame(
            mass_matrix, bias, passive, rhs, jacobian, positions, rotations,
            contact_velocity, contact_acceleration, inverse_error,
            dict(mass_matrix_s=mass_matrix_s, bias_s=bias_s, contact_jacobian_s=contact_jacobian_s,
                 inverse_check_s=inverse_check_s, dynamics_frame_s=perf_counter()-total_started),
        )


@dataclass(frozen=True)
class ReferenceStates:
    qpos: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    alternate_velocity: np.ndarray
    alternate_acceleration: np.ndarray
    sensitivity_velocity: np.ndarray
    sensitivity_acceleration: np.ndarray
    cubic_velocity: np.ndarray
    cubic_acceleration: np.ndarray
    event_boundary: np.ndarray
    boundary_kind: np.ndarray
    valid: np.ndarray
    sensitivity_available: np.ndarray
    cubic_available: np.ndarray
    derivative_spacing_s: np.ndarray
    sensitivity_spacing_s: np.ndarray
    timings: dict[str, float]


def _boundaries(reference, time, breakpoints):
    """由准确事件时间确定相内采样区间，交接节点可属于左右两相。"""
    lift = np.asarray(reference.diagnostics.get("step_lift_off_time", ()), dtype=float)
    touch = np.asarray(reference.diagnostics.get("step_touchdown_time", ()), dtype=float)
    feet = np.asarray(reference.diagnostics.get("step_foot_id", ()))
    if (lift.ndim != 1 or lift.shape != touch.shape or lift.shape != feet.shape
            or not np.isfinite(lift).all() or not np.isfinite(touch).all()
            or np.any(touch <= lift) or not np.isin(feet, ("left", "right")).all()):
        raise ValueError("动力学导数重建需要完整的离地、触地和摆脚标识")
    expected = np.ones((len(time), 2), dtype=bool)
    for start, finish, foot in zip(lift, touch, feet):
        expected[(time > start+1e-9) & (time < finish-1e-9), int(foot == "right")] = False
    actual = np.column_stack((reference.left_contact, reference.right_contact))
    if not np.array_equal(expected, actual) or not actual.any(axis=1).all():
        raise ValueError("二值接触与原摆动事件不一致，不能进行相内差分")
    events = [(float(value), "breakpoint") for value in breakpoints]
    events.extend((float(value), "lift_off") for value in lift)
    events.extend((float(value), "touchdown") for value in touch)
    grouped = []
    for value, kind in sorted(events):
        if not np.isfinite(value) or value < time[0]-1e-9 or value > time[-1]+1e-9:
            raise ValueError("导数分段事件超出参考时间范围")
        if value <= time[0]+1e-9 or value >= time[-1]-1e-9:
            continue
        if grouped and abs(value-grouped[-1][0]) <= 1e-9:
            grouped[-1][1].add(kind)
        else:
            grouped.append((value, {kind}))
    return grouped


def _tangent_derivatives(model, position, time, frame, indices):
    """在查询节点的自由基切空间插值，直接获取该点 v 和 vdot。"""
    chart = np.empty((len(indices), model.nv))
    for row, index in enumerate(indices):
        mujoco.mj_differentiatePos(model, chart[row], 1.0, position[frame], position[index])
    # 角度坐标是当前胸根局部 log。在 chart 原点，旋转雅可比的一阶修正叉乘自身为零。
    # 因此插值式的二阶导数与 MuJoCo 的局部角速度导数一致，无需差分 Euler 角。
    span = (time[indices[-1]]-time[indices[0]]) / 2
    offset = (time[indices]-time[frame]) / span
    coefficients = np.linalg.solve(np.vander(offset, N=len(indices), increasing=True), chart)
    return coefficients[1]/span, 2*coefficients[2]/span**2, span


def _samples(frame, lower, upper, stride):
    """选择同一相内三点，保留查询节点并优先中心差分。"""
    if upper-lower < 2*stride:
        return None
    if frame-stride >= lower and frame+stride <= upper:
        return np.array([frame-stride, frame, frame+stride])
    if frame+2*stride <= upper:
        return np.array([frame, frame+stride, frame+2*stride])
    if frame-2*stride >= lower:
        return np.array([frame-2*stride, frame-stride, frame])
    return np.array([lower, frame, upper])


def reconstruct_reference(reference, dynamics, *, breakpoints=()) -> ReferenceStates:
    """在原位置节点重建切空间导数，显式保留事件两侧与粗采样敏感性。"""
    started = perf_counter()
    time = np.asarray(reference.time, dtype=float)
    if time.ndim != 1 or len(time) < 3 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("导数重建需要至少三个有限、严格递增的实际时间节点")
    position = dynamics.reference_qpos(reference)
    model = dynamics.model
    n = len(time)
    velocity, acceleration, alternate_v, alternate_a, sensitivity_v, sensitivity_a, cubic_v, cubic_a = np.full((8, n, model.nv), np.nan)
    spacing, coarse_spacing = np.full((2, n), np.nan)
    boundary_kind = np.full(n, "none", dtype="U24")
    event_boundary = np.zeros(n, dtype=bool)
    boundaries = _boundaries(reference, time, breakpoints)
    bounds = np.asarray([time[0], *(value for value, _ in boundaries), time[-1]])
    phase_lower = np.searchsorted(time, bounds[:-1]-1e-9)
    phase_upper = np.searchsorted(time, bounds[1:]+1e-9, side="right")-1
    default_phases = np.clip(np.searchsorted(bounds, time, side="right")-1, 0, len(bounds)-2)
    event_phases = {}
    for prior, (value, kinds) in enumerate(boundaries):
        indices = np.flatnonzero(np.abs(time-value) <= 1e-9)
        if len(indices) != 1:
            continue
        frame = int(indices[0])
        # M2 在离地、触地节点保持双接触，故离地取旧相、触地取新相。
        if "lift_off" in kinds and "touchdown" in kinds:
            boundary_kind[frame] = "coincident_event"
        elif "lift_off" in kinds:
            boundary_kind[frame] = "lift_off"
        elif "touchdown" in kinds:
            boundary_kind[frame] = "touchdown"
        else:
            boundary_kind[frame] = "breakpoint"
        event_boundary[frame] = boundary_kind[frame] != "breakpoint"
        if boundary_kind[frame] == "lift_off":
            default_phases[frame], event_phases[frame] = prior, prior+1
        else:
            default_phases[frame], event_phases[frame] = prior+1, prior
    for frame, phase in enumerate(default_phases):
        lower, upper = phase_lower[phase], phase_upper[phase]
        indices = _samples(frame, lower, upper, 1)
        if indices is not None:
            velocity[frame], acceleration[frame], spacing[frame] = _tangent_derivatives(
                model, position, time, frame, indices,
            )
        indices = _samples(frame, lower, upper, 2)
        if indices is not None:
            sensitivity_v[frame], sensitivity_a[frame], coarse_spacing[frame] = _tangent_derivatives(
                model, position, time, frame, indices,
            )
        if upper-lower >= 3:
            # 与主估计共享实际节点，增加四点三次插值检查方法敏感性。
            first = min(max(frame-1, lower), upper-3)
            cubic_v[frame], cubic_a[frame], _ = _tangent_derivatives(
                model, position, time, frame, np.arange(first, first+4),
            )
        if frame in event_phases:
            other = event_phases[frame]
            indices = _samples(frame, phase_lower[other], phase_upper[other], 1)
            if indices is not None:
                alternate_v[frame], alternate_a[frame], _ = _tangent_derivatives(
                    model, position, time, frame, indices,
                )
    return ReferenceStates(
        position, velocity, acceleration, alternate_v, alternate_a, sensitivity_v, sensitivity_a,
        cubic_v, cubic_a, event_boundary, boundary_kind,
        np.isfinite(spacing), np.isfinite(coarse_spacing), np.isfinite(cubic_v[:, 0]),
        spacing, coarse_spacing, dict(derivative_reconstruction_s=perf_counter()-started),
    )
