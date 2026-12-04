"""验证在线因果性、不可修改前缀、姿态约束和优化后的等价计算。"""

from types import SimpleNamespace

import numpy as np
import pytest

from roban_motion.gait import GaitParameters
from roban_motion.m310_online import BufferConfig, OnlineMotionGenerator, ReferenceUnavailable, RollingReferenceBuffer
from roban_motion.m310_planning import RollingFeet
from roban_motion.m310_prior import fixed_prior
from roban_motion.m3_10 import load_configuration, make_solver
from roban_motion.robot import RobanModel


@pytest.fixture(scope="module")
def model_and_prior():
    from pathlib import Path

    cfg, shared, _ = load_configuration()
    model = RobanModel()
    return model, fixed_prior(model, Path(shared["library"])), cfg, shared


def test_prior_keeps_each_source_joint_velocity_ceiling(model_and_prior):
    _, p, _, _ = model_and_prior
    raw = p.selection["raw_joint_peak_rad_s"]
    periodic = p.selection["periodic_joint_peak_rad_s"]
    assert p.source_clip == "forward_012"
    assert np.all(periodic <= raw+1e-6)
    np.testing.assert_allclose(p.spline(0.), p.spline(2*np.pi), atol=1e-12)
    np.testing.assert_allclose(p.spline(0., 1), p.spline(2*np.pi, 1), atol=1e-12)


def test_bounded_buffer_and_explicit_unavailable_state():
    make = lambda i: SimpleNamespace(tick=i)
    ring = RollingReferenceBuffer(make(0), 3, 2)
    with pytest.raises(ReferenceUnavailable):
        ring.consume()
    assert ring.publish([make(1), make(2), make(3)])
    original = ring.read((1,))[0]
    ring.consume()
    assert not ring.publish([make(2)], after=0)
    assert ring.read((1,))[0] is original
    assert ring.publish([make(3)], after=2)
    ring.consume()
    ring.consume()
    assert ring.publish([make(4), make(5), make(6)])
    assert ring.bounds() == (3, 6)
    assert [row.tick for row in ring.history_through(3, 5)] == [1, 2, 3]
    with pytest.raises(ReferenceUnavailable):
        ring.read((7,))


def test_in_flight_target_keeps_its_touchdown_and_stopping_finishes(model_and_prior):
    _, p, cfg, _ = model_and_prior
    feet = RollingFeet(p, **cfg["steps"])
    frame = feet.initial()
    full = GaitParameters(.17, 1., .4, 0.)
    rest = GaitParameters(0., 0., .4, 0.)
    old_step = None
    landed = []
    for tick in range(1, 150):
        previous = frame
        frame = feet.advance(frame, full if tick <= 42 else rest)
        if tick == 42:
            old_step = frame.step
            assert frame.state.swing_foot == "left"
        if 42 < tick < 70:
            assert frame.step is old_step
        if frame.landed:
            landed.append(frame.landed.timing)
        both = np.asarray(previous.state.contacts) & frame.state.contacts
        np.testing.assert_array_equal(frame.position[both], previous.position[both])
        assert frame.state.phase_unwrapped_rad >= previous.state.phase_unwrapped_rad
    assert [(s.kind, s.side, s.touchdown) for s in landed] == [("start", 0, 70), ("close", 1, 120)]
    assert frame.state.mode == "STANDING" and frame.state.contacts == (True, True)
    assert len(frame.gait.events) <= 1
    np.testing.assert_allclose(frame.position[0, 0], frame.position[1, 0], atol=1e-10)


def test_fast_fk_and_jacobians_match_original(model_and_prior):
    robot, p, _, shared = model_and_prior
    slow, fast = make_solver(robot, shared, "B"), make_solver(robot, shared, "C")
    s = p.standing
    link = np.array([slow.raw.link_positions(s["foot_position"][i], s["foot_quaternion"][i], i) for i in range(2)])
    targets = link, s["foot_quaternion"], s["root_position"], s["root_quaternion"]
    for yaw in (-.5, .02, 3.18, 6.2):
        q = np.r_[s["root_position"], yaw, -.12, .19, s["joint_position"]]
        original = slow.tasks.evaluate(q, *targets)
        optimized = fast.tasks.evaluate(q, *targets)
        for key in ("foot_residual", "foot_jacobian", "root_residual", "root_jacobian", "com", "com_jacobian"):
            np.testing.assert_allclose(getattr(optimized, key), getattr(original, key), atol=5e-13, rtol=1e-12)


def test_incremental_replan_preserves_published_prefix_and_provider(model_and_prior):
    robot, p, cfg, shared = model_and_prior
    telemetry = []
    g = OnlineMotionGenerator(make_solver(robot, shared, "C"), p, BufferConfig(**cfg["buffer"]),
                              steps=cfg["steps"], on_refill=telemetry.append)
    g.initialize()
    with pytest.raises(ReferenceUnavailable):
        g.provider.get_future()
    g.prime()
    snapshots = g.buffer.read(tuple(range(0, 27)))
    receipt = g.set_command(.17, 1., 0.)
    assert g.work_once()
    update = next(row for row in telemetry if row["kind"] == "replan")
    assert update["status"] == "published" and update["request"] == receipt.sequence
    assert all(a is b for a, b in zip(g.buffer.read(tuple(range(27))), snapshots, strict=True))
    assert g.replanned > 0
    before = g.solved
    for _ in range(g.config.refill_frames):
        g.consume()
    assert g.work_once() and g.solved-before == g.config.refill_frames
    state = g.provider.get_current()
    future = g.provider.get_future()
    np.testing.assert_allclose(future.time, state.time[0]+.1*np.arange(1, 11))
    assert future.joint_position.shape == (10, 21)
    assert future.quality.all() and np.all(future.contacts.any(axis=1))
    with pytest.raises(ValueError, match="偏航"):
        g.set_command(.17, 5/6, .24)
