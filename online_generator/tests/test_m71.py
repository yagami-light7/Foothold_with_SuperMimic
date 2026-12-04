"""M7.1 的平地保真、扫掠、在线保护和坡台验收。"""

import os

import pytest
import torch

from roban_motion.foothold import Footstep
from roban_motion.m3_11 import PROJECT, setup
from roban_motion.m311_kinematics import qyaw
from roban_motion.m311_replay import capture_reference
from roban_motion.m312_bench import configuration, local_limits, settings
from roban_motion.m313_temporal import TemporalGenerator
from roban_motion.m71_experiments import cases, foot_samples, generate, make_generator, validate_reference
from roban_motion.m71_foot import Anchors, TerrainFailure, swing_pose
from roban_motion.m71_online import TerrainMotionGenerator
from roban_motion.terrain import AnalyticTerrain, HeightMap


@pytest.fixture(scope="module")
def cpu():
    torch.set_num_threads(1)
    return setup()[2]


@pytest.fixture(scope="module")
def device():
    return os.getenv("ROBAN_M71_TEST_DEVICE", "cpu")


def _selected(*names):
    bank = {c.name: c for c in cases()}
    return [bank[n] for n in names]


def test_flat_fast_path_bitwise(cpu, device):
    base = configuration()
    kwargs = dict(device=device, settings=settings(base), local_limits=local_limits(base), revision="F")
    old = TemporalGenerator(cpu, PROJECT/base["prior"], 6, **kwargs)
    new = TerrainMotionGenerator(cpu, PROJECT/base["prior"], 6, terrain=AnalyticTerrain.flat(),
                                 preview_only=False, **kwargs)
    cmds = old.fk.tensor([[.16, 1, 0], [.17, 1, .16], [.17, 1, -.16],
                          [0, 1.08, .18], [0, 1.08, -.18], [.16, 1, 0]])
    mask = torch.ones_like(old.envs, dtype=torch.bool)
    for g in (old, new):
        g.reset(g.envs, gait_commands=cmds)
        assert g.ensure_future().all()
    for i in range(75):
        for g in (old, new):
            if i == 29:
                g.set_commands(g.envs[-1:], cmds[2:3])
            if i == 46:
                g.reset(g.envs[1:2], gait_commands=cmds[:1])
            assert g.ensure_future().all()
            g.step_training(mask)
        a, b = [g.provider.get_current(g.envs) for g in (old, new)]
        assert torch.equal(a.version, b.version)
        assert all(torch.equal(x, y) for x, y in zip(a.frame, b.frame, strict=True))
        f1, f2 = [g.feet_history.read(g.envs, g.ring.head) for g in (old, new)]
        assert all(torch.equal(x, y) for x, y in zip(f1, f2, strict=True))
    a, b = [capture_reference(g) for g in (old, new)]
    assert all(torch.equal(x, y) for x, y in zip((*a[:3], *a.values), (*b[:3], *b.values), strict=True))


def test_c2_swing_keeps_endpoints(device):
    p = torch.tensor([[0., 0., .003], [.23, -.11, .083]], dtype=torch.float64, device=device)
    q = qyaw(p.new_tensor([.22, -.17]))
    start, end = Anchors(p[0], q[0]), Anchors(p[1], q[1])
    eps = 1e-6
    u = p.new_tensor([0, eps, 2*eps, 1-2*eps, 1-eps, 1])
    for profile in (False, True):
        x = swing_pose(start, end, u, .05, .03, torch.full_like(u, profile, dtype=torch.bool))
        assert torch.equal(x.position[[0, -1]], p)
        assert torch.equal(x.orientation[[0, -1]], q)
        assert (x.position[:3].diff(dim=0).abs().max()/eps) < 1e-8
        assert (x.position[-3:].diff(n=2, dim=0).abs().max()/eps**2) < .005


def test_cartesian_sweep_on_slope_and_steps(cpu, device):
    selected = _selected("cross_slope", "step_up_08", "step_down_08", "stairs_up_05", "external_irregular")
    rows = foot_samples(cpu, selected, device)
    assert len(rows) >= 14
    assert all(r["foothold"] and r["swing"] for r in rows)
    assert all(r["geom_min_mm"] > .0 and r["geom_middle_mm"] >= 10 for r in rows)
    assert all((r["start_mm"], r["end_mm"]) == (0, 0) for r in rows)


def test_terrain_reference_and_independent_mujoco(cpu, device):
    selected = _selected("uphill_5", "step_up_03", "step_down_03")
    g, traces, rejected = generate(cpu, selected, device)
    assert not g.failures()
    assert not rejected
    for case, head in zip(selected, g.ring.head.tolist(), strict=True):
        assert case.end == head
        d = {k: (v[:head+1] if k not in ("surface", "limits") else v) for k, v in traces[case.name].items()}
        result = validate_reference(cpu.tasks.robot, d, case)
        assert result["kinematics"], result
        assert result["swept_gap_mm"] > 0
        if case.aims:
            for side, x, y, _, lift, land in case.aims:
                assert d["contact"][lift, side] and d["contact"][land, side]
                assert not d["contact"][lift+1:land, side].any()
                assert (d["target_position"][land, side, :2] == [x, y]).all()
    snapshot = capture_reference(g)
    expected = snapshot.values.stance.new_tensor([.033, .033])
    torch.testing.assert_close(snapshot.values.stance[1, 0, :, 2], expected)
    torch.testing.assert_close(snapshot.values.landing_goal[1, 0, :, 2], expected)
    assert snapshot.values.stance_since[1, 0].tolist() == [57, 86]
    g.reset(g.envs[1:2])
    torch.testing.assert_close(snapshot.values.stance[1, 0, :, 2], expected)


def test_map_geometry_and_reset_failure_gate(cpu, device):
    selected = _selected("uphill_5")
    coords = torch.arange(64, device=device, dtype=torch.float64)*.025-.5
    plane = (.085*coords).expand(64, -1).clone()
    g = make_generator(cpu, selected, device, terrain=HeightMap(plane, .025, (-.5, -.5)))
    g.reset(g.envs, initial_states=g.neutral.clone())
    assert g.failures()[0].reason == TerrainFailure.INITIAL_SUPPORT
    assert not g.ensure_future(0).item()
    assert not g.provider.get_current(g.envs).valid.item()
    g.reset(g.envs, gait_commands=g.fk.tensor([[.16, 1., 0.]]))
    assert not g.failures()
    assert g.provider.get_current(g.envs).valid.item()
    assert g.ensure_future().item()
    offsets = torch.tensor([0, 70], device=device)
    movement = g.provider.get_future(g.envs, None, offsets)
    assert movement.valid.all()
    assert movement.frame.foot_position[0, 1, 0, 2] > movement.frame.foot_position[0, 0, 0, 2]+.01


def test_submit_does_not_publish_without_explicit_enable(cpu, device):
    cfg = configuration()
    g = TerrainMotionGenerator(cpu, PROJECT/cfg["prior"], 1, terrain=AnalyticTerrain.slope(.1, 0.), device=device)
    g.reset(g.envs)
    token = g.footstep_token(g.envs)
    z = g.fk.tensor([[.023]])
    pos = torch.stack((z*0+.20, z*0+.12, z*0), -1)
    step = Footstep(g.fk.index([[0]]), pos, qyaw(z*0), g.fk.index([[30]]), g.fk.index([[62]]))
    adapted = g.foothold.adapt(step, g.terrain_ids[:, None]).step
    verdict = g.submit_footsteps(g.envs, adapted, torch.ones_like(step.foot, dtype=torch.bool),
                                 episode=token.episode, version=token.version)
    assert verdict.accepted.item()
    assert g.footstep_snapshot(g.envs).valid.any()
    assert not g.ensure_future().item()
    assert not g.provider.get_current(g.envs).valid.item()
