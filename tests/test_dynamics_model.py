"""用独立解析和差分检查 Roban 的自由基动力学及接触导数。"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roban_motion.dynamics import DynamicsSettings, analyze_reference
from roban_motion.dynamics_model import RobanDynamics, reconstruct_reference


@pytest.fixture(scope="module")
def dynamics():
    return RobanDynamics()


def _reference(dynamics, time):
    """用反序驱动关节构造参考，覆盖名称到原模型位置坐标的映射。"""
    count = len(time)
    return SimpleNamespace(
        time=np.asarray(time, dtype=float),
        root_position=np.tile([0.0, 0.0, dynamics.robot.standing_height], (count, 1)),
        root_quaternion=np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
        joint_position=np.tile(dynamics.robot.nominal[::-1], (count, 1)),
        left_contact=np.ones(count, dtype=bool),
        right_contact=np.ones(count, dtype=bool),
        metadata=dict(joint_names=dynamics.joint_names[::-1], frame="world_Z_up_m", quaternion_order="wxyz"),
        diagnostics={},
    )


def test_body_angular_velocity_from_exact_nodes_and_actual_time(dynamics):
    time = np.array([0.0, 0.014, 0.038, 0.061, 0.089, 0.121, 0.147])
    reference = _reference(dynamics, time)
    reference.root_position[:, 0] = 0.2 * time + 0.4 * time**2
    reference.joint_position[:, 0] = -0.05 * time + 0.13 * time**2
    base = Rotation.from_euler("zyx", [2.8, -0.5, 0.2])
    axis = np.array([0.2, 0.5, -0.3])
    orientation = base * Rotation.from_rotvec(np.outer(time + time**2, axis))
    reference.root_quaternion[:] = orientation.as_quat(scalar_first=True)
    reference.root_quaternion[3:] *= -1.0
    states = reconstruct_reference(reference, dynamics)
    drive = dynamics.drive_dof_indices[-1]
    assert states.valid.all() and states.sensitivity_available.all()
    np.testing.assert_array_equal(states.qpos[:, dynamics.drive_qpos_indices[-1]], reference.joint_position[:, 0])
    np.testing.assert_array_equal(states.qpos[:, :3], reference.root_position)
    np.testing.assert_allclose(states.velocity[:, 0], 0.2 + 0.8 * time, atol=1e-11)
    np.testing.assert_allclose(states.acceleration[:, 0], 0.8, atol=1e-11)
    np.testing.assert_allclose(states.velocity[:, drive], -0.05 + 0.26 * time, atol=1e-11)
    np.testing.assert_allclose(states.acceleration[:, drive], 0.26, atol=1e-11)
    np.testing.assert_allclose(states.velocity[:, 3:6], np.outer(1 + 2 * time, axis), atol=1e-12)
    np.testing.assert_allclose(states.acceleration[:, 3:6], np.tile(2 * axis, (len(time), 1)), atol=1e-11)
    np.testing.assert_allclose(states.acceleration, states.sensitivity_acceleration, atol=1e-11)

    # 角速度的前三个旋转分量应随胸根朝向变换到世界刚体角速度。
    index = 3
    m = dynamics.model
    d = mujoco.MjData(m)
    d.qpos[:] = states.qpos[index]
    d.qvel[:] = states.velocity[index]
    mujoco.mj_forward(m, d)
    rotational = np.empty((3, m.nv))
    mujoco.mj_jacBody(m, d, None, rotational, m.body(dynamics.robot.base).id)
    np.testing.assert_allclose(rotational @ d.qvel, orientation[index].apply(axis * (1 + 2 * time[index])), atol=1e-12)


def test_lo_td_keep_both_phase_estimates_and_expose_velocity_jump(dynamics):
    time = np.arange(21) * 0.02
    reference = _reference(dynamics, time)
    lift, touch = time[6], time[14]
    reference.diagnostics.update(step_lift_off_time=[lift], step_touchdown_time=[touch], step_foot_id=["left"])
    reference.left_contact[(time > lift) & (time < touch)] = False
    # 支撑段静止，摆动段故意设为不连续速度，验证边界估计未跨相混合。
    middle = np.clip(time-lift, 0.0, touch-lift)
    reference.joint_position[:, 0] = 0.4 * middle + 0.3 * middle**2
    states = reconstruct_reference(reference, dynamics)
    drive = dynamics.drive_dof_indices[-1]
    assert states.boundary_kind[6] == "lift_off"
    assert states.boundary_kind[14] == "touchdown"
    np.testing.assert_array_equal(np.flatnonzero(states.event_boundary), [6, 14])
    np.testing.assert_allclose(states.velocity[[6, 14], drive], 0.0, atol=1e-12)
    np.testing.assert_allclose(states.alternate_velocity[[6, 14], drive], [0.4, 0.4+0.6*(touch-lift)], atol=1e-12)
    np.testing.assert_allclose(states.alternate_acceleration[[6, 14], drive], 0.6, atol=1e-12)
    np.testing.assert_allclose(states.velocity[7:14, drive], 0.4+0.6*middle[7:14], atol=1e-12)
    assert np.isnan(states.alternate_velocity[~states.event_boundary]).all()


def test_breakpoint_and_larger_interval_sensitivity(dynamics):
    time = np.arange(13) * 0.02
    reference = _reference(dynamics, time)
    release = time[6]
    reference.root_position[:, 0] = np.maximum(time-release, 0.0) ** 3
    states = reconstruct_reference(reference, dynamics, breakpoints=[release])
    assert states.boundary_kind[6] == "breakpoint"
    assert not states.event_boundary.any()
    np.testing.assert_array_equal(states.velocity[:6], 0.0)
    np.testing.assert_array_equal(states.alternate_velocity[6], 0.0)
    assert states.sensitivity_available.all()
    assert states.derivative_spacing_s[6] == pytest.approx(0.02)
    assert states.sensitivity_spacing_s[6] == pytest.approx(0.04)
    assert states.acceleration[6, 0] == pytest.approx(0.12)
    assert states.sensitivity_acceleration[6, 0] == pytest.approx(0.24)
    assert states.cubic_available.all()
    np.testing.assert_allclose(states.cubic_acceleration[:, 0], 6 * np.maximum(time-release, 0), atol=1e-12)


def test_touchdown_uses_the_foot_of_each_alternating_event(dynamics):
    time = np.arange(32)*.02
    reference = _reference(dynamics, time)
    lift, touch = np.array([5, 18]), np.array([13, 26])
    reference.left_contact[lift[0]+1:touch[0]] = False
    reference.right_contact[lift[1]+1:touch[1]] = False
    reference.left_support_weight = reference.left_contact.astype(float)
    reference.right_support_weight = reference.right_contact.astype(float)
    reference.com_position = np.tile([0., 0., .64], (len(time), 1))
    reference.diagnostics.update(step_lift_off_time=time[lift], step_touchdown_time=time[touch],
                                 step_foot_id=["left", "right"], ik_success=np.ones(len(time), dtype=bool))
    # 右腿在第二步单独转动，使两只脚在第二次触地时的法向速度可区分。
    knee = reference.metadata["joint_names"].index("leg_r4_joint")
    reference.joint_position[:, knee] += np.clip(time-time[lift[1]], 0., time[touch[1]]-time[lift[1]])
    result = analyze_reference(reference, dynamics, DynamicsSettings(), np.full(21, 100.), 0.)
    before = result["event_foot_velocity_before"]
    assert abs(before[touch[1], 1, 2]-before[touch[1], 0, 2]) > 1e-3
    np.testing.assert_array_equal(result["touchdown_foot_index"][touch], [0, 1])
    np.testing.assert_allclose(result["touchdown_normal_velocity_m_s"][touch], before[touch, [0, 1], 2])


def test_short_phase_leaves_unsupported_derivatives_unavailable(dynamics):
    time = np.arange(12) * 0.02
    reference = _reference(dynamics, time)
    states = reconstruct_reference(reference, dynamics, breakpoints=[time[1]])
    assert not states.valid[0]
    assert np.isnan(states.velocity[0]).all()
    assert states.valid[1:].all()
    assert np.isnan(states.alternate_velocity[1]).all()


def test_event_and_contact_labels_must_agree(dynamics):
    time = np.arange(7) * 0.02
    reference = _reference(dynamics, time)
    reference.diagnostics.update(step_lift_off_time=[time[1]], step_touchdown_time=[time[5]], step_foot_id=["right"])
    with pytest.raises(ValueError, match="接触与原摆动事件不一致"):
        reconstruct_reference(reference, dynamics)


def test_unactuated_free_joint_matrix_and_independent_inverse(dynamics):
    m = dynamics.model
    assert (m.nq, m.nv, m.nu) == (28, 27, 21)
    assert not np.intersect1d(dynamics.root_dof_indices, dynamics.drive_dof_indices).size
    assert dynamics.robot.mj.opt.disableflags != m.opt.disableflags
    assert dynamics.mass_kg == pytest.approx(40.69991336)
    nominal = dynamics.reference_qpos(_reference(dynamics, [0.0, 0.02, 0.04]))[0]
    np.testing.assert_allclose(dynamics.frame(nominal, np.zeros(27), np.zeros(27)).rhs[:3], [0, 0, dynamics.mass_kg*9.81], atol=1e-9)
    qpos = nominal.copy()
    qpos[3:7] = Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_quat(scalar_first=True)
    qpos[dynamics.drive_qpos_indices] += np.linspace(-0.12, 0.14, 21)
    v = np.linspace(-0.2, 0.3, 27)
    a = np.cos(np.arange(27))
    frame = dynamics.frame(qpos, v, a)
    np.testing.assert_allclose(frame.mass_matrix, frame.mass_matrix.T, atol=1e-13)
    assert np.linalg.eigvalsh(frame.mass_matrix).min() > 0
    np.testing.assert_allclose(frame.passive[dynamics.root_dof_indices], 0.0, atol=1e-13)
    np.testing.assert_allclose(frame.passive[dynamics.drive_dof_indices], -0.2 * v[dynamics.drive_dof_indices], atol=1e-13)
    assert frame.inverse_error < 1e-10

    # 把全部需求力作为外力只用于独立恒等式测试，不进入 QP 或 PD 驱动。
    data = mujoco.MjData(m)
    data.qpos[:] = qpos
    data.qvel[:] = v
    data.qfrc_applied[:] = frame.rhs
    mujoco.mj_forward(m, data)
    np.testing.assert_allclose(data.qacc, a, atol=2e-11)


def test_world_sole_jacobian_and_acceleration_against_pose_differences(dynamics):
    m = dynamics.model
    qpos = dynamics.reference_qpos(_reference(dynamics, [0.0, 0.02, 0.04]))[0]
    qpos[3:7] = Rotation.from_euler("xyz", [0.19, -0.25, 0.3]).as_quat(scalar_first=True)
    v = np.linspace(-0.15, 0.27, m.nv)
    a = np.cos(np.arange(m.nv)) * 0.13
    frame = dynamics.frame(qpos, v, a)
    h = 3e-4
    samples, orientations = [], []
    for offset in (-h, h):
        data = mujoco.MjData(m)
        data.qpos[:] = qpos
        mujoco.mj_integratePos(m, data.qpos, v+0.5*offset*a, offset)
        mujoco.mj_kinematics(m, data)
        rotations = data.xmat[list(dynamics.foot_ids)].reshape(2, 3, 3)
        samples.append(data.xpos[list(dynamics.foot_ids)] + np.einsum("nkj,nj->nk", rotations, dynamics.sole_offsets))
        orientations.append(Rotation.from_matrix(rotations))
    minus, plus = samples
    np.testing.assert_allclose(frame.contact_velocity[:, :3], (plus-minus)/(2*h), atol=1e-8)
    np.testing.assert_allclose(frame.contact_acceleration[:, :3], (plus+minus-2*frame.sole_position)/h**2, atol=4e-8)
    center = Rotation.from_matrix(frame.sole_rotation)
    before, after = ((rotation * center.inv()).as_rotvec() for rotation in orientations)
    np.testing.assert_allclose(frame.contact_velocity[:, 3:], (after-before)/(2*h), atol=1e-8)
    np.testing.assert_allclose(frame.contact_acceleration[:, 3:], (after+before)/h**2, atol=4e-8)

    # 用独立的 MuJoCo 力矩传递核对接触力作用点与六维约定。
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    wrench = np.array([4.0, -1.0, 42.0, 0.1, -0.3, 0.05])
    effort = np.zeros(m.nv)
    mujoco.mj_applyFT(m, d, wrench[:3], wrench[3:], frame.sole_position[0], dynamics.foot_ids[0], effort)
    np.testing.assert_allclose(frame.jacobian[0].T @ wrench, effort, atol=1e-12)
