"""M3.12 腿链、投影验收、融合几何和在线发布回归。"""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from roban_motion.m3_11 import PROJECT, _sample_tasks, setup
from roban_motion.m311_kinematics import BatchedGeometry, BatchedKinematics, qinv, qlog, qmul, qrot
from roban_motion.m311_replay import VersionedSnapshotReplay, capture_reference
from roban_motion.m311_solver import Failure
from roban_motion.m312_audit import archived
from roban_motion.m312_ik import HybridIK, IKSettings
from roban_motion.m312_online import FastOnlineGenerator, FixedIKGraph


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    config, old, cpu = setup()
    return config, cpu, next(archived(old))[1]


def test_leg_axes_and_sole_jacobian(model):
    _, cpu, ref = model
    fk = BatchedKinematics(cpu)
    ik = HybridIK(fk, cpu)
    _, q, _ = _sample_tasks(fk, ref, np.array([32, 53, 92]))
    pose = fk.configuration(q)
    c = ik.chains
    leg = q[:, c.columns]
    p, r, jac = c.forward(leg, jacobian=True)
    root, orientation = c.waist_pose(pose.link_position[:, fk.base], pose.link_orientation[:, fk.base], q)
    torch.testing.assert_close(root[:, None]+qrot(orientation[:, None], p), pose.foot_position, rtol=0., atol=1e-13)
    torch.testing.assert_close(qmul(orientation[:, None], r), pose.foot_orientation, rtol=0., atol=1e-13)
    for column in range(6):
        dx = torch.zeros_like(leg)
        dx[..., column] = 2e-6
        p1, r1, _ = c.forward(leg+dx)
        p0, r0, _ = c.forward(leg-dx)
        numerical = torch.cat((p1-p0, qlog(qmul(r1, qinv(r0)))), -1)/4e-6
        torch.testing.assert_close(numerical, jac[..., column], rtol=0., atol=1e-9)


def test_checked_fk_and_strict_fallback_keep_valid_batch_rows(model):
    _, cpu, ref = model
    fk = BatchedKinematics(cpu)
    args, exact, _ = _sample_tasks(fk, ref, np.array([35, 47, 65]))
    guess, target, prev, older, age, on = args
    # 第一行构造不合理的四元数，第三行保持原可行任务。
    target.sole_q[0, 0] = 0.
    on[1] = False
    tight = IKSettings(iterations=1, position_m=2e-12, orientation_rad=2e-11)
    ik = HybridIK(fk, cpu, settings=tight)
    result = ik.solve_batch(*args)
    assert result.success.tolist() == [False, False, True]
    assert result.failure.tolist() == [Failure.INVALID_INPUT, Failure.INACTIVE, Failure.OK]
    assert result.fallback_mask.tolist() == [False, False, True]
    assert result.solver_level[2] == 3
    torch.testing.assert_close(result.q[2], exact[2], rtol=0., atol=1e-10)
    assert (abs(result.joint_position[2]-prev[2, fk.motor]) <= .02*fk.speed_limit+1e-7).all()


def test_archive_velocity_box_recovered_by_local_translation(model):
    _, cpu, _ = model
    _, old, _ = setup()
    ref = next(ref for case, ref in archived(old) if case == "O2")
    fk = BatchedKinematics(cpu)
    args, _, _ = _sample_tasks(fk, ref, np.array([1635, 1636]))
    fixed = HybridIK(fk, cpu, fallback=False)
    assert not fixed.solve_batch(*args).success.any()
    corrected = HybridIK(fk, cpu, local_limits=(.054, .054, .021, 0., 0., 0.), fallback=False).solve_batch(*args)
    assert corrected.success.all() and (corrected.solver_level == 2).all()
    assert (corrected.root_position-args[1].root).abs().amax() < .021
    assert (abs(corrected.joint_position-args[2][:, fk.motor]) <= .02*fk.speed_limit+1e-7).all()


def test_far_foot_and_straight_knee_remain_finite(model):
    _, cpu, ref = model
    fk = BatchedKinematics(cpu)
    ik = HybridIK(fk, cpu, fallback=False)
    args, _, _ = _sample_tasks(fk, ref, np.array([50, 51]))
    args[1].sole[1, 0, 2] -= 1.
    result = ik.solve_batch(*args)
    assert result.success.tolist() == [True, False]
    assert result.foot_position_error[1] > .5
    c = ik.chains
    q = fk.tensor(np.zeros((2, 2, 6))).float()
    # 原腿在膝角零位仍有两个非共线的连杆。按实际偏置把大腿与小腿对齐。
    thigh, shank = c.offsets[:, 3], c.offsets[:, 4]
    q[..., 3] = torch.atan2(-thigh[:, 0], -thigh[:, 2])+torch.atan2(shank[:, 0], -shank[:, 2])
    p, r, jac = c.forward(q, jacobian=True)
    assert torch.linalg.svdvals(jac)[..., -1].max() < 1e-5
    dls, _ = c.solve(q, p+q.new_tensor([.001, 0., -.003]), r,
                     ik.original.lower[c.columns], ik.original.upper[c.columns], ik.settings)
    assert torch.isfinite(dls).all()


def test_fused_collision_preserves_every_pair(model, tmp_path, monkeypatch):
    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path))
    from roban_motion.m312_warp import WarpGeometry

    _, cpu, ref = model
    fk = BatchedKinematics(cpu)
    _, q, _ = _sample_tasks(fk, ref, np.arange(20, 100, 6))
    # 原合法参考和实际关节域的折叠碰撞一同测试。
    rng = np.random.default_rng(312)
    extra = q[0].expand(64, -1).clone()
    extra[:, fk.motor] = fk.tensor(rng.uniform(cpu.tasks.robot.limits[:, 0], cpu.tasks.robot.limits[:, 1], (64, 21)))
    pose = fk.configuration(torch.cat((q, extra)))
    native = BatchedGeometry(fk)
    expected = native.clearance(pose)
    actual = WarpGeometry(native).clearance(pose)
    assert expected[1].max() > native.depth_tolerance
    torch.testing.assert_close(actual, expected, rtol=0., atol=2e-12)


def test_cached_gait_and_sparse_reset_preserve_committed_snapshot(model):
    config, cpu, _ = model
    prior = PROJECT/config["prior"]
    g = FastOnlineGenerator(cpu, prior, 2, cache_goals=True)
    baseline = FastOnlineGenerator(cpu, prior, 2, cache_goals=False)
    for engine in (g, baseline):
        engine.reset(engine.envs, gait_commands=engine.fk.tensor([[.17, 1., 0.], [.14, 5/6, 0.]]))
        assert engine.ensure_future().all()
        for _ in range(8):
            assert engine.advance().valid.all()
    selection = g.provider.get_current(g.envs)
    torch.testing.assert_close(selection.frame, baseline.provider.get_current(baseline.envs).frame, rtol=0., atol=0.)
    assert g.accounting[5] > 0
    before = capture_reference(g)
    replay = VersionedSnapshotReplay(before, 3, g.ring.capacity)
    replay.add(before)
    g.set_commands(g.envs[:1], g.fk.tensor([[.165, 1., .16]]))
    g.reset(g.envs[1:])
    assert g.ensure_future().all()
    after = capture_reference(g)
    assert before.episode[0] == after.episode[0] and before.episode[1]+1 == after.episode[1]
    assert torch.equal(before.versions[0, :g.protect+1], after.versions[0, :g.protect+1])
    assert bool((before.versions[0, g.protect+1:] != after.versions[0, g.protect+1:]).any())
    frozen = replay.load(torch.zeros(2, dtype=torch.long), g.envs)
    torch.testing.assert_close(frozen.values, before.values, atol=0., rtol=0.)
    assert g.accounting[0] > 0 and replay.requested == 134


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph 需要实际 GPU")
def test_replayed_graph_keeps_exact_input_versions(model):
    _, cpu, ref = model
    fk = BatchedKinematics(cpu, "cuda:0")
    solver = HybridIK(fk, cpu, fallback=False)
    graph = FixedIKGraph(solver)
    args, _, _ = _sample_tasks(fk, ref, np.array([50, 98, 125]))
    eager = solver.solve_batch(*args)
    solver.fast_stage = graph
    first = solver.solve_batch(*args)
    torch.testing.assert_close(eager.q, first.q, rtol=0., atol=1e-12)
    target = replace(args[1], sole=args[1].sole+fk.tensor([.002, -.001, 0.]))
    second = solver.solve_batch(args[0], target, *args[2:])
    assert graph.captures == 1 and graph.replays == 2
    assert not torch.equal(first.q, second.q)
    torch.testing.assert_close(eager.q, first.q, rtol=0., atol=1e-12)
