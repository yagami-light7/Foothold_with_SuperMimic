"""用只读 M2 参考检验期望质心规划数学，不把 CPU 样例冒充实测 GPU FK。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from roban_motion.collision import CollisionDiagnostics
from roban_motion.com_planner import (
    CoMPlanningLimits,
    minimum_transfer_duration,
    plan_com,
    preparation_duration,
    quintic_state,
)
from roban_motion.contact_schedule import extend_contact_schedule
from roban_motion.footstep import plan_footsteps
from roban_motion.gait import GaitConfig, GaitParameters, build_schedule
from roban_motion.m3_1 import aligned_inputs, schedule_from_reference
from roban_motion.reference import MotionReference
from roban_motion.robot import PROJECT_ROOT, RobanModel
from roban_motion.root import NominalReference
from roban_motion.support_geometry import SupportGeometry, signed_polygon_margin
from roban_motion.trajectory import foot_trajectory


@pytest.fixture(scope="module")
def materials():
    """原模型只供几何与偏移数学测试，正式初始 CoM 仍由 GPU 入口计算。"""
    model = RobanModel()
    collision = CollisionDiagnostics(model)
    nominal = NominalReference.from_model(model, collision)
    geometry = SupportGeometry.from_collision(collision, nominal.sole_offset)
    data = model.reference(model.nominal, nominal.root_position)
    offset = float(data.subtree_com[model.mj.body(model.base).id, 2] - nominal.root_position[2])
    references = {
        name: MotionReference.load(PROJECT_ROOT / "outputs/m2" / f"{name}.npz")
        for name in ("S0", "S1", "S1_right", "S2")
    }
    return SimpleNamespace(geometry=geometry, nominal=nominal, offset=offset, references=references)


def _case(materials, name, limits=None, prepare=True):
    """从实际 M2 时序构造 CPU 数学样例；初态使用 NPZ 值而非伪造 GPU 测量。"""
    limits = limits or CoMPlanningLimits()
    reference = materials.references[name]
    base = schedule_from_reference(reference)
    initial = reference.com_position[0].copy()
    prep = 0.0
    if base.steps and prepare:
        support = int(base.steps[0].foot_id == "left")
        side = ("left", "right")[support]
        xy = materials.geometry.target(
            reference.diagnostics[f"{side}_target_position"][0],
            reference.diagnostics[f"{side}_target_quaternion"][0],
            support,
            limits.safety_margin,
        )
        height = reference.diagnostics["root_prior_position"][0, 2] + materials.offset
        prep = preparation_duration(initial, xy, height, 0.02, limits)
    schedule = extend_contact_schedule(base, prep)
    root, feet, orientations, _ = aligned_inputs(reference, schedule)
    trajectory = plan_com(
        schedule, root, feet, orientations, initial, materials.offset,
        materials.geometry, limits,
    )
    return SimpleNamespace(
        base=base, schedule=schedule, trajectory=trajectory, root=root,
        feet=feet, orientations=orientations, initial=initial, limits=limits,
    )


def test_e0_standing_keeps_initial_com_and_constant_xy(materials):
    """纯站立保留完整初态和竖直校准差，不人为生成准备转移。"""
    case = _case(materials, "S0")
    trajectory = case.trajectory
    assert case.schedule.pre_shift_duration == 0
    assert not trajectory.transfers
    np.testing.assert_allclose(trajectory.position, np.tile(case.initial, (len(trajectory.time), 1)), atol=1e-12)
    np.testing.assert_allclose(trajectory.velocity, 0, atol=1e-12)
    np.testing.assert_allclose(trajectory.acceleration, 0, atol=1e-10)
    assert trajectory.metadata["initial_position_error_m"] < 1e-12
    assert trajectory.metadata["standing_height_calibration"]
    assert trajectory.feasible.all()


@pytest.mark.parametrize("name,expected_support", [("S1", 1), ("S1_right", 0)])
def test_pre_shift_reaches_future_support_centroid_with_double_support(materials, name, expected_support):
    """首摆左脚应向右足安全域移动，反向案例必须对应左足而非脚名误用。"""
    case = _case(materials, name)
    trajectory, schedule = case.trajectory, case.schedule
    transfer = trajectory.transfers[0]
    assert transfer.kind == "pre_shift"
    assert transfer.support_foot == expected_support
    assert transfer.feasible
    assert schedule.pre_shift_duration > 0
    preparing = trajectory.time <= schedule.pre_shift_duration + 1e-10
    assert schedule.contacts[preparing].all()
    expected = materials.geometry.target(
        case.feet[0, expected_support], case.orientations[0, expected_support],
        expected_support, case.limits.safety_margin,
    )
    np.testing.assert_allclose(transfer.requested_target[:2], expected, atol=1e-12)
    assert signed_polygon_margin(trajectory.diagnostics["safe_foot_polygons"][0, expected_support], expected) > 0
    np.testing.assert_allclose(trajectory.position[0], case.initial, atol=1e-12)
    endpoint = np.flatnonzero(np.isclose(trajectory.time, transfer.end_time, atol=1e-10, rtol=0))[0]
    np.testing.assert_allclose(trajectory.position[endpoint], transfer.requested_target, atol=1e-12)
    np.testing.assert_allclose(trajectory.velocity[[0, endpoint], :2], 0, atol=1e-12)
    np.testing.assert_allclose(trajectory.acceleration[[0, endpoint], :2], 0, atol=1e-12)
    first_swing = schedule.steps[0]
    single = (trajectory.time > first_swing.lift_off_time) & (trajectory.time < first_swing.touchdown_time)
    np.testing.assert_allclose(trajectory.position[single, :2], np.tile(expected, (single.sum(), 1)), atol=1e-12)


def test_quintic_analytic_derivatives_match_independent_numerical_differences():
    """用独立有限差分验证解析速度和加速度，端点应以零速度零加速度接入保持段。"""
    u = np.linspace(0.0, 1.0, 10001)
    s, ds, dds = quintic_state(u)
    numerical_velocity = np.gradient(s, u, edge_order=2)
    numerical_acceleration = np.gradient(numerical_velocity, u, edge_order=2)
    np.testing.assert_allclose(ds[3:-3], numerical_velocity[3:-3], atol=1e-7)
    np.testing.assert_allclose(dds[3:-3], numerical_acceleration[3:-3], atol=5e-6)
    np.testing.assert_allclose(s[[0, -1]], [0, 1], atol=1e-14)
    np.testing.assert_array_equal(ds[[0, -1]], [0, 0])
    np.testing.assert_array_equal(dds[[0, -1]], [0, 0])


def test_pre_shift_matches_analytic_xy_state_and_c2_endpoints(materials):
    """实际准备段按五次公式输出导数，连接静止保持段时 XY 具有 C2 连续性。"""
    case = _case(materials, "S1")
    trajectory = case.trajectory
    transfer = trajectory.transfers[0]
    mask = trajectory.time <= transfer.end_time + 1e-10
    duration = transfer.end_time - transfer.start_time
    delta = transfer.requested_target[:2] - case.initial[:2]
    u = trajectory.time[mask] / duration
    # 独立多项式展开避免仅用同一 quintic_state 重复核对实现。
    expected_s = 6*u**5 - 15*u**4 + 10*u**3
    expected_ds = 30*u**4 - 60*u**3 + 30*u**2
    expected_dds = 120*u**3 - 180*u**2 + 60*u
    np.testing.assert_allclose(trajectory.position[mask, :2], case.initial[:2] + expected_s[:, None]*delta, atol=1e-12)
    np.testing.assert_allclose(trajectory.velocity[mask, :2], expected_ds[:, None]*delta/duration, atol=1e-12)
    np.testing.assert_allclose(trajectory.acceleration[mask, :2], expected_dds[:, None]*delta/duration**2, atol=1e-12)
    after = (trajectory.time > transfer.end_time) & (trajectory.time < case.schedule.steps[0].lift_off_time)
    np.testing.assert_allclose(trajectory.velocity[after, :2], 0, atol=1e-12)
    np.testing.assert_allclose(trajectory.acceleration[after, :2], 0, atol=1e-12)


def test_preparation_duration_uses_full_displacement_and_explicit_limit(materials):
    """三维位移与解析峰值决定准备时长；上限不足必须拒绝，不能裁剪终点。"""
    limits = CoMPlanningLimits()
    initial = np.array([0.0, 0.0, 0.6])
    xy = np.array([0.06, 0.08])
    height = 0.7
    distance = np.sqrt(0.02)
    expected = max((15/8)*distance/limits.maximum_velocity,
                   np.sqrt((10/np.sqrt(3))*distance/limits.maximum_acceleration))
    assert minimum_transfer_duration(np.r_[xy, height]-initial, limits) == pytest.approx(expected)
    duration = preparation_duration(initial, xy, height, 0.02, limits)
    assert duration == pytest.approx(np.ceil(expected/0.02)*0.02)
    assert duration >= expected
    with pytest.raises(ValueError, match="超过上限"):
        _case(materials, "S1", replace(limits, maximum_preparation_duration=0.02))


def test_short_periodic_double_support_is_infeasible_without_event_extension(materials):
    """原 S2 的 0.3 秒周期双支撑明确超限，规划必须保留周期与请求目标。"""
    case = _case(materials, "S2")
    transfers = [transfer for transfer in case.trajectory.transfers if transfer.kind == "double_support"]
    assert transfers
    for transfer in transfers:
        assert transfer.end_time-transfer.start_time == pytest.approx(0.3)
        assert not transfer.feasible
        assert "velocity_limit" in transfer.reason or "acceleration_limit" in transfer.reason
        np.testing.assert_array_equal(transfer.requested_target, transfer.planned_endpoint)
    for original, shifted in zip(case.base.steps, case.schedule.steps, strict=True):
        assert shifted.lift_off_time-original.lift_off_time == pytest.approx(case.schedule.pre_shift_duration)
        assert shifted.touchdown_time-original.touchdown_time == pytest.approx(case.schedule.pre_shift_duration)
    assert case.schedule.actual_command == case.base.actual_command
    assert case.schedule.time[-1] == pytest.approx(case.base.time[-1] + case.schedule.pre_shift_duration)
    assert not case.trajectory.feasible.all()


@pytest.mark.parametrize("name", ["S1", "S1_right", "S2"])
def test_requested_targets_equal_actual_segment_endpoints(materials, name):
    """不可行候选也完整到达请求终点，不允许为获得可行标记静默缩短位移。"""
    case = _case(materials, name)
    for transfer in case.trajectory.transfers:
        np.testing.assert_array_equal(transfer.requested_target, transfer.planned_endpoint)
        index = np.flatnonzero(np.isclose(case.trajectory.time, transfer.end_time, rtol=0, atol=1e-10))
        assert len(index) == 1
        np.testing.assert_allclose(case.trajectory.position[index[0]], transfer.requested_target, atol=1e-10)


def test_disabled_preparation_preserves_baseline_times_and_initial_state(materials):
    """关闭准备时使用原起步双支撑，不重排原事件，也不瞬时跳到支撑脚。"""
    case = _case(materials, "S2", prepare=False)
    np.testing.assert_array_equal(case.schedule.time, case.base.time)
    assert case.schedule.steps == case.base.steps
    assert case.schedule.pre_shift_duration == 0
    assert case.trajectory.transfers[0].kind == "initial_double_support"
    np.testing.assert_allclose(case.trajectory.position[0, :2], case.initial[:2], atol=1e-12)


def test_final_standing_keeps_last_safe_target_without_extra_return_transfer(materials):
    """单步完成后保留已达到的安全目标，不强加未要求的回中运动导致末段失败。"""
    case = _case(materials, "S1")
    first, final = case.trajectory.transfers[0], case.trajectory.transfers[-1]
    assert final.kind == "final_standing"
    np.testing.assert_allclose(final.requested_target[:2], first.requested_target[:2], atol=1e-12)
    assert final.feasible
    assert case.trajectory.feasible.all()
    np.testing.assert_allclose(case.trajectory.velocity[-1], 0, atol=1e-10)
    np.testing.assert_allclose(case.trajectory.acceleration[-1, :2], 0, atol=1e-10)


def test_negative_safe_support_margin_cannot_be_marked_feasible(materials):
    """有限且连续的候选若越出安全支撑区域，其对应时间帧仍须判不可行。"""
    case = _case(materials, "S1")
    initial = case.initial.copy()
    initial[0] += 0.4
    trajectory = plan_com(case.schedule, case.root, case.feet, case.orientations,
                          initial, materials.offset, materials.geometry, case.limits)
    outside = trajectory.diagnostics["safe_support_margin_m"] < -1e-9
    assert outside.any()
    assert not trajectory.feasible[outside].any()
    np.testing.assert_allclose(trajectory.position[0], initial, atol=1e-12)


def test_direct_planner_cannot_bypass_preparation_duration_cap(materials):
    """即使绕过时长计算器传入超长准备时序，规划入口仍须显式标错。"""
    reference = materials.references["S1"]
    base = schedule_from_reference(reference)
    schedule = extend_contact_schedule(base, 3.02)
    root, feet, orientations, _ = aligned_inputs(reference, schedule)
    trajectory = plan_com(schedule, root, feet, orientations, reference.com_position[0],
                          materials.offset, materials.geometry, CoMPlanningLimits())
    transfer = trajectory.transfers[0]
    assert transfer.kind == "pre_shift"
    assert not transfer.feasible
    assert "preparation_duration_limit" in transfer.reason
    assert schedule.pre_shift_duration == pytest.approx(3.02)
    np.testing.assert_array_equal(transfer.requested_target, transfer.planned_endpoint)


@pytest.mark.parametrize(
    "invalid_case,reason",
    [
        ("reversed_swing", "离地时间"),
        ("overlapping_swings", "重叠"),
        ("repeated_swing_foot", "交替"),
        ("wrong_swing_foot", "接触掩码与摆动事件不一致"),
        ("preparation_after_lift_off", "准备段结束时间"),
        ("contact_without_event", "接触掩码与摆动事件不一致"),
    ],
)
def test_malformed_events_and_contacts_are_rejected(materials, invalid_case, reason):
    """反向事件曾可被标为全程可行；事件与接触掩码必须在规划前独立核对。"""
    case = _case(materials, "S2")
    schedule = case.schedule
    steps = list(schedule.steps)
    if invalid_case == "reversed_swing":
        steps[0] = replace(steps[0], lift_off_time=steps[0].touchdown_time + 0.1)
    elif invalid_case == "overlapping_swings":
        steps[1] = replace(steps[1], lift_off_time=steps[0].touchdown_time - 0.1)
    elif invalid_case == "repeated_swing_foot":
        steps[1] = replace(steps[1], foot_id=steps[0].foot_id)
    elif invalid_case == "wrong_swing_foot":
        steps = [replace(step, foot_id="right" if step.foot_id == "left" else "left") for step in steps]
    elif invalid_case == "preparation_after_lift_off":
        schedule = replace(schedule, pre_shift_duration=steps[0].lift_off_time + 0.02)
    elif invalid_case == "contact_without_event":
        contacts = schedule.left_contact.copy()
        contacts[0] = False
        schedule = replace(schedule, left_contact=contacts)
    schedule = replace(schedule, steps=tuple(steps))
    with pytest.raises(ValueError, match=reason):
        plan_com(schedule, case.root, case.feet, case.orientations, case.initial,
                 materials.offset, materials.geometry, case.limits)


def test_varying_preparation_height_cannot_cancel_derivative_bound(materials):
    """端点高度抵消初态残差时，中间竖直校正仍有导数，不能用零端点位移漏检。"""
    reference = materials.references["S1"]
    schedule = extend_contact_schedule(schedule_from_reference(reference), 1.0)
    root, feet, orientations, _ = aligned_inputs(reference, schedule)
    time = schedule.time
    ramp = np.clip(time / 0.4, 0.0, 1.0)
    # 先升高，再经过局部隆起；准备首尾的高度变化恰好抵消初态竖直残差。
    root[:, 2] = (0.77 + 0.1*(10*ramp**3 - 15*ramp**4 + 6*ramp**5)
                  + 0.04*np.exp(-((time-0.65)/0.08)**2))
    root[time >= 1.0, 2] = 0.87
    target_xy = materials.geometry.target(feet[0, 1], orientations[0, 1], 1, 0.01)
    initial = np.r_[target_xy, 0.87 + materials.offset]
    limits = CoMPlanningLimits(maximum_velocity=0.5, maximum_acceleration=100.0)
    trajectory = plan_com(schedule, root, feet, orientations, initial,
                          materials.offset, materials.geometry, limits)
    transfer = trajectory.transfers[0]
    np.testing.assert_allclose(transfer.requested_target, initial, atol=1e-12)
    spline = CubicSpline(time, root[:, 2] + materials.offset, bc_type=((1, 0.0), (1, 0.0)))
    dense = np.linspace(0.0, 1.0, 20001)
    residual = initial[2] - spline(0.0)
    ds = 30*dense**4 - 60*dense**3 + 30*dense**2
    dds = 120*dense**3 - 180*dense**2 + 60*dense
    actual_v = np.abs(spline(dense, 1) - residual*ds).max()
    actual_a = np.abs(spline(dense, 2) - residual*dds).max()
    # 原实现的界仅剩 Root 导数，实测反例会低估约 0.09 m/s。
    assert actual_v > np.abs(spline(dense, 1)).max() + 0.05
    assert transfer.velocity_bound_m_s >= actual_v
    assert transfer.acceleration_bound_m_s2 >= actual_a
    assert not transfer.feasible
    assert "velocity_limit" in transfer.reason


def test_zero_double_support_reports_nonzero_transfer_discontinuity(materials):
    """r=0.5 时周期双支撑为零，非零换脚转移须显式报告跳变及不可行。"""
    config = GaitConfig(duration=4.0)
    base = build_schedule(GaitParameters(0.015, 1.0, 0.5, 0.0), config)
    schedule = extend_contact_schedule(base, 1.0)
    nominal = materials.nominal
    planned_steps = plan_footsteps(base, config, nominal.root_position,
                                  nominal.root_quaternion, nominal.foot_position,
                                  nominal.foot_quaternion)
    positions, quaternions = [], []
    for foot, side in enumerate(("left", "right")):
        p, q = foot_trajectory(base.time, nominal.foot_position[foot], nominal.foot_quaternion[foot],
                               [step for step in planned_steps if step.foot_id == side], config.swing_height)
        positions.append(schedule.align_baseline(p))
        quaternions.append(schedule.align_baseline(q))
    root = np.tile(nominal.root_position, (len(schedule.time), 1))
    initial = materials.references["S0"].com_position[0].copy()
    trajectory = plan_com(schedule, root, np.stack(positions, axis=1),
                          np.stack(quaternions, axis=1), initial, materials.offset,
                          materials.geometry, CoMPlanningLimits())
    zero_transfers = [transfer for transfer in trajectory.transfers if transfer.kind == "double_support"]
    assert zero_transfers
    assert trajectory.metadata["discontinuity_count"] == len(zero_transfers)
    for transfer in zero_transfers:
        assert transfer.end_time == pytest.approx(transfer.start_time)
        assert transfer.displacement_m > 0.01
        assert not transfer.feasible
        assert "zero_duration_transfer" in transfer.reason
        assert np.isinf(transfer.velocity_bound_m_s)
    assert not trajectory.feasible.all()
