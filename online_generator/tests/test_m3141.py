"""覆盖物理盒、逐步分支和新版重规划的发布契约。"""
import numpy as np
import pytest
import torch

from roban_motion.m3_11 import setup
from roban_motion.m311_qp import qp_batch
from roban_motion.m3141_validation import fault_episodes, representative
from roban_motion.m314_experiments import (Case, FAULT, M63ReferenceGenerator, _capture, dynamic_cases,
                                          execute, origins, pressure)


def test_hardened_qp_keeps_infeasible_rows_out():
    h = torch.ones((3, 1, 1), dtype=torch.float64)
    a = torch.cat((h, h), 1)
    g = h.new_tensor([[-3.], [-3.], [-3.]])
    lo = h.new_tensor([[-1., -.5], [1., -1.], [-1., -.5]])
    hi = h.new_tensor([[1., .25], [2., .25], [1., .25]])
    mask = torch.tensor([True, True, False])
    sol = qp_batch(h, g, a, lo, hi, mask, budget=36, primal_tolerance=5e-10,
                   kkt_tolerance=5e-10, regularization_retries=(1e-12, 1e-10, 1e-8), retry_budget=48)
    assert sol.success.tolist() == [True, False, False]
    torch.testing.assert_close(sol.solution[0], h.new_tensor([.25]), atol=5e-10, rtol=0.)
    assert sol.kkt_error[0] <= 5e-10 and sol.primal_error[0] <= 5e-10


def test_negative_length_replan_keeps_prefix_and_active_swing():
    cpu = setup()[2]
    g = M63ReferenceGenerator(cpu, 1, "cpu", revision="D")
    g.reset(g.envs, origins(g)[[0]], g.fk.tensor([FAULT]))
    g.ensure_future()
    for _ in range(30):
        g.step_training(torch.ones(1, dtype=torch.bool))
    r = g.ring
    frozen, ok = _capture(g, g.envs)
    prefix = g.provider.get_future(g.envs, r.head.clone(), torch.arange(g.protect+1))
    guard = r.head+g.protect
    state = g.gait_history.read(g.envs, guard)
    assert int(state.lift[0]) < int(guard[0]) < int(state.end[0])
    swing_ticks = torch.arange(guard.item(), state.end.item()+1)
    before = g.feet_history.read(g.envs, swing_ticks[None])
    g.set_commands(g.envs, g.fk.tensor([[-.09, .95, 0.]]))
    assert bool(g.ensure_future().all()) and bool(ok.all())
    after = g.feet_history.read(g.envs, swing_ticks[None])
    current = g.provider.get_future(g.envs, r.head, torch.arange(g.protect+1))
    assert len(frozen.versions[0]) == 67 and g.future == 86 and g.protect == 26
    assert torch.equal(prefix.version, current.version)
    assert all(torch.equal(a, b) for a, b in zip(prefix.frame, current.frame, strict=True))
    assert torch.equal(before.sole, after.sole) and torch.equal(before.contacts, after.contacts)
    assert torch.equal(before.sole_q, after.sole_q)


def test_prefix_reuse_keeps_same_accepted_f0_trajectory():
    cpu = setup()[2]
    case = Case("F0", "turn", FAULT, 9.0)
    a, b = [execute(cpu, [case], "cpu", robust=True, revision=rev, keep=(0,)) for rev in ("D", "E")]
    for r, s, _, data in (a, b):
        assert r[0]["accepted"] and s["sqp"] == 0
        assert np.min(data["joints"][416:430, 0, 10]) > 0.
    assert b[1]["retried"] < a[1]["retried"]
    for k in ("joints", "root_position", "target_feet", "contacts", "version"):
        np.testing.assert_allclose(a[-1][k], b[-1][k], atol=2e-10, rtol=0.)


def test_frozen_pressure_event_recovery():
    cases = {c.name: c for c, _ in fault_episodes()}
    assert "B256_env158_tick337" in cases
    assert cases["B512_env403_tick457"].switches[0][0] == 388
    assert cases["B512_env148_tick262"].switches[0][0] == 195


def test_restart_pressure_keeps_rng_episode_and_snapshot_counts(tmp_path):
    cpu = setup()[2]
    args = (cpu, "cpu", 4, 430, 314)
    kwargs = dict(revision="E", stable_protocol=True, checkpoint_every=241)
    expected, expected_failures = pressure(*args, **kwargs)
    file = tmp_path/"state.pt"

    def break_after_write(row, _):
        assert row["vector_steps"] == 241 and file.exists()
        raise InterruptedError

    with pytest.raises(InterruptedError):
        pressure(*args, **kwargs, checkpoint=file, on_progress=break_after_write)
    resumed, failures = pressure(*args, **kwargs, checkpoint=file, resume=True)
    ignored = {"seconds", "generation_nodes_per_s", "valid_control_nodes_per_s"}
    assert {k: v for k, v in expected.items() if k not in ignored} == {k: v for k, v in resumed.items() if k not in ignored}
    assert failures == expected_failures


def test_scoped_cases_remove_reverse_before_generation():
    cases = [*representative(exclude_backward=True), *dynamic_cases(314, exclude_backward=True)]
    commands = [cmd for case in cases for cmd in [case.command, *(cmd for _, cmd in case.switches)]]
    assert all(length >= 0 for length, _, _ in commands)
    for condition in (lambda length: length == 0, lambda length: length > 0):
        yaw = [yaw for length, _, yaw in commands if condition(length) and yaw]
        assert min(yaw) < 0 < max(yaw)


def test_optional_slew_retry_reduces_known_spin_spike():
    cpu = setup()[2]
    case = Case("spin_clip", "spin", (0., 10/9, -.24), 3.)
    a, b = [execute(cpu, [case], "cpu", robust=True, revision=rev, keep=(0,)) for rev in ("E", "F")]
    assert a[0][0]["accepted"] and b[0][0]["accepted"] and b[1]["slew_accepted"] > 0
    assert b[0][0]["joint_acc_rad_s2"] < .8*a[0][0]["joint_acc_rad_s2"]
    assert b[0][0]["joint_jerk_rad_s3"] < a[0][0]["joint_jerk_rad_s3"]
    np.testing.assert_array_equal(a[-1]["target_feet"], b[-1]["target_feet"])
