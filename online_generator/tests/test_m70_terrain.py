"""M7.0 验收：原平地等价、地形查询、三维支撑和在线缓存。"""

import os

import pytest
import torch

from roban_motion.foothold import Footstep, FootholdIssue
from roban_motion.m3_11 import setup
from roban_motion.m311_kinematics import qrot, qyaw
from roban_motion.m314_experiments import FAULT, M63ReferenceGenerator, _capture, _equals, origins
from roban_motion.m70_online import SubmissionIssue, TerrainTemporalGenerator
from roban_motion.terrain import AnalyticTerrain, HeightMap


class TerrainGenerator(TerrainTemporalGenerator, M63ReferenceGenerator):
    pass


@pytest.fixture(scope="module")
def cpu():
    torch.set_num_threads(1)
    return setup()[2]


@pytest.fixture
def device():
    return os.getenv("ROBAN_M70_TEST_DEVICE", "cpu")


def _tensor(values, device):
    return torch.tensor(values, device=device, dtype=torch.float64)


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _same_window(a, b):
    assert _same(a.foothold.step, b.foothold.step)
    assert _same(a.foothold[1:], b.foothold[1:])
    assert _same(a[1:], b[1:])


def _steps(gen, xy, height, lift, land, heading=0.):
    xy = gen.fk.tensor(xy)
    sides = torch.arange(xy.shape[1], device=xy.device).expand(xy.shape[:2]) % 2
    xyz = torch.cat((xy, gen.fk.tensor(height).expand(xy.shape[:2])[..., None]), -1)
    return Footstep(sides, xyz, qyaw(gen.fk.tensor(heading).expand(xy.shape[:2])),
                    gen.fk.index(lift), gen.fk.index(land))


def test_r0_flat_reference_exact(cpu, device):
    old = M63ReferenceGenerator(cpu, 4, device, revision="F")
    new = TerrainGenerator(cpu, 4, device, terrain=AnalyticTerrain.flat(), preview_only=False)
    events = old.fk.index([0, 1, 2, 1])
    features = old.fk.tensor([[.16, 1, 0], FAULT, [0, 1.08, -.18], [.16, 1, 0]])
    change = old.fk.tensor([[.17, .94, -.11]])
    for g in (old, new):
        g.reset(g.envs, origins(g)[events], features)
        g.finite[1] = True
        assert bool(g.ensure_future().all())
    frozen_old, _ = _capture(old, old.envs)
    frozen_new, _ = _capture(new, new.envs)
    assert _equals(frozen_old, frozen_new)
    active = torch.ones_like(old.envs, dtype=torch.bool)
    for tick in range(112):
        if tick == 30:
            for g in (old, new):
                g.set_commands(g.envs[3:], change)
        if tick == 74:
            for g in (old, new):
                g.reset(g.envs[1:2], origins(g)[[2]], features[1:2])
        for g in (old, new):
            assert bool(g.ensure_future().all())
            g.step_training(active)
        a, b = [g.provider.get_current(g.envs) for g in (old, new)]
        assert _same(a.frame, b.frame) and _same(a[1:], b[1:])
        assert _same(old.gait_history.read(old.envs, old.ring.head), new.gait_history.read(new.envs, new.ring.head))
        assert _same(old.feet_history.read(old.envs, old.ring.head), new.feet_history.read(new.envs, new.ring.head))
        window = new.footstep_snapshot(new.envs)
        planned = old.gait_history.read(old.envs, window.tick)
        assert torch.equal(window.present, planned.kind > 0)
        assert torch.equal(window.foothold.step.position[window.present], planned.goal[window.present])
        assert torch.equal(window.foothold.step.orientation[window.present], planned.goal_q[window.present])
        assert torch.equal(window.foothold.step.liftoff[window.present], planned.lift[window.present])
        assert torch.equal(window.foothold.step.touchdown[window.present], planned.end[window.present])
    assert _equals(frozen_old, frozen_new)
    assert old.storage_bytes == new.storage_bytes
    assert (old.future, old.protect, frozen_old.versions.shape[1]) == (86, 26, 67)


def test_r1_analytic_and_height_maps(device):
    dev = dict(device=device, dtype=torch.float64)
    parameters = _tensor([[0, 0, .05, 0, 0, 0, 0], [.25, -.25, .17, .2, -.1, 0, 0],
                          [-.5, -.25, 0, 0, 0, .5, .08]], device)
    lo, hi = (-.5, -.25), (1.5, 1.75)
    surfaces = AnalyticTerrain(parameters, bounds=(lo, hi))
    xy0 = _tensor([[-.5, -.25], [.125, .125], [.875, 1.5], [1.5, 0.], [-.501, 0.],
                   [0., 1.75], [float("nan"), 0.]], device)
    ids = torch.arange(3, device=device)[:, None]
    xy = xy0.expand(3, -1, -1)
    expected = surfaces.query(xy, ids)
    axis = torch.arange(17, **dev)*.125
    yy, xx = torch.meshgrid(axis+lo[1], axis+lo[0], indexing="ij")
    grid = torch.stack((xx, yy), -1).expand(2, -1, -1, -1)
    h = AnalyticTerrain(parameters[:2]).query(grid, ids[:2, :, None]).height
    maps = HeightMap(h, .125, lo)
    observed = maps.query(xy[:2], ids[:2])
    for a, b in zip(expected, observed, strict=True):
        torch.testing.assert_close(a[:2], b, rtol=0, atol=2e-14)
    assert expected.valid[0].tolist() == [True, True, True, False, False, False, False]

    centers = torch.arange(16, **dev)*.125+.0625
    yy, xx = torch.meshgrid(centers+lo[1], centers+lo[0], indexing="ij")
    stair_id = ids[2, 0].reshape(1, 1)
    stairs = surfaces.query(torch.stack((xx, yy), -1), stair_id).height
    cells = HeightMap(stairs, .125, lo, mode="cell")
    seam = xy0.new_zeros(())
    near = _tensor([[-1e-9, 0.], [0., 0.], [1e-9, 0.], [.5, 0.], [.5-1e-9, 0.]], device)
    discrete = cells.query(near, seam.long())
    exact = surfaces.query(near, stair_id[0, 0])
    torch.testing.assert_close(discrete.height, _tensor([0, .08, .08, .16, .08], device))
    assert _same(discrete, exact)
    bad = stairs.clone()
    bad[4, 4] = torch.nan
    unknown = HeightMap(bad, .125, lo, mode="cell").query(_tensor([[.05, .30]], device), seam.long())
    assert not unknown.valid.item() and not unknown.out_of_bounds.item()
    bilinear = HeightMap(h[:1], .125, lo, valid=torch.zeros_like(h[:1], dtype=torch.bool))
    assert not bilinear.query(_tensor([[.1, .3]], device), seam.long()).valid.item()


def test_r2_real_sole_foothold(cpu, device):
    params = _tensor([[0, 0, 0, .18, -.15, 0, 0], [0, 0, 0, 0, 0, .375, .08]], device)
    g = TerrainGenerator(cpu, 2, device, terrain=AnalyticTerrain(params), terrain_ids=params.new_tensor([0, 1]).long())
    s = _steps(g, [[[.27, .12], [.45, -.12]], [[.2, .12], [.37, -.12]]],
               0., [[29, 50], [29, 50]], [[48, 66], [48, 66]], heading=.23)
    r = g.foothold.adapt(s, g.terrain_ids[:, None])
    assert r.valid.tolist() == [[True, True], [True, False]]
    assert r.issue[1, 1] & FootholdIssue.EDGE
    torch.testing.assert_close(r.min_gap[r.valid], g.fk.tensor([.003]*3))
    torch.testing.assert_close(r.max_gap[r.valid], g.fk.tensor([.003]*3))
    z = r.step.position.new_tensor([0, 0, 1]).expand_as(r.step.position)
    torch.testing.assert_close(qrot(r.step.orientation, z)[r.valid], r.normal[r.valid])
    assert _same(r.step[3:], s[3:])
    raw = s._replace(position=r.step.position, orientation=r.step.orientation)
    high = raw._replace(position=raw.position+g.fk.tensor([0, 0, .02]))
    low = raw._replace(position=raw.position-g.fk.tensor([0, 0, .02]))
    assert (g.foothold.check(high, g.terrain_ids[:, None]).issue & FootholdIssue.GAP).all()
    assert (g.foothold.check(low, g.terrain_ids[:, None]).issue & FootholdIssue.PENETRATION).all()

    # 缺洞在足底内部，中心和四角都落在正常格。紧邻足边的外部洞不可误报。
    h = torch.zeros((2, 32, 32), dtype=g.fk.dtype, device=device)
    h[0, 17, 17] = torch.nan
    h[1, 30, 30] = torch.nan
    m = TerrainGenerator(cpu, 2, device, terrain=HeightMap(h, .025, (-.4, -.4), mode="cell"),
                         terrain_ids=g.fk.index([0, 1]))
    step = _steps(m, [[[0., 0.]], [[0., 0.]]], .003, [[30], [30]], [[50], [50]])
    result = m.foothold.check(step, m.terrain_ids[:, None])
    assert result.issue.flatten().tolist() == [FootholdIssue.NO_DATA, 0]
    outside = step._replace(position=step.position+m.fk.tensor([.39, 0, 0]))
    assert (m.foothold.check(outside, m.terrain_ids[:, None]).issue & FootholdIssue.OUT_OF_BOUNDS).all()


def _submit(g, ids, steps, token, present=None):
    present = torch.ones_like(steps.foot, dtype=torch.bool) if present is None else present
    return g.submit_footsteps(ids, steps, present, episode=token.episode, version=token.version)


def test_r3_external_transaction_and_snapshot(cpu, device):
    bank = AnalyticTerrain(_tensor([[0, 0, 0, 0, 0, 0, 0], [0, 0, .06, 0, 0, 0, 0]], device))
    g = TerrainGenerator(cpu, 2, device, terrain=bank, terrain_ids=torch.arange(2, device=device))
    ids = g.envs
    g.reset(ids)
    token = g.footstep_token(ids)
    assert token.earliest_liftoff.tolist() == [27, 27]
    plan = _steps(g, [[[.12, .12], [.46, -.11]], [[.14, .12], [.47, -.12]]],
                  [[.003], [.063]], [[32, 60], [33, 61]], [[46, 76], [48, 76]], heading=.13)
    bad = plan._replace(position=plan.position+g.fk.tensor([[[0, 0, 0]], [[0, 0, .02]]]))
    ok = _submit(g, ids, bad, token)
    assert ok.issue.tolist() == [0, SubmissionIssue.FOOTHOLD]
    assert ok.version.tolist() == [token.version[0].item()+1, token.version[1].item()]
    assert _submit(g, ids[:1], Footstep(*(x[:1] for x in plan)),
                   type(token)(*(x[:1] for x in token))).issue.item() & SubmissionIssue.STALE
    other = Footstep(*(x[1:] for x in plan))
    token1 = g.footstep_token(ids[1:])
    assert _submit(g, ids[1:], other, token1).accepted.item()
    snap = g.footstep_snapshot(ids)
    saved = g.footstep_snapshot(ids)
    assert snap.available.all() and snap.present[:, 32:34].sum() == 3
    for row, tick in enumerate((32, 33)):
        assert torch.equal(snap.foothold.step.position[row, tick], plan.position[row, 0])
        assert torch.equal(snap.foothold.step.orientation[row, tick], plan.orientation[row, 0])
    assert not g.ensure_future().any() and not g.provider.get_current(ids).valid.any()
    assert not g.provider.get_future(ids, None, torch.arange(87, device=device)).valid.any()
    with pytest.raises(RuntimeError):
        g.step_training(torch.ones_like(ids, dtype=torch.bool))

    for _ in range(37):
        g.advance_footsteps(ids == 0)
    token2 = g.footstep_token(ids[:1])
    assert token2.earliest_liftoff.item() == 76
    replace = _steps(g, [[[.48, .11]]], .003, [[78]], [[90]], heading=-.21)
    old = g.footstep_snapshot(ids)
    early = replace._replace(liftoff=g.fk.index([[75]]))
    assert _submit(g, ids[:1], early, token2).issue.item() == SubmissionIssue.PROTECTED
    wrong = replace._replace(touchdown=g.fk.index([[123+1]]))
    assert _submit(g, ids[:1], wrong, token2).issue.item() == SubmissionIssue.HORIZON
    overlap = Footstep(*(x[:, [0, 0]] for x in replace))
    assert _submit(g, ids[:1], overlap, token2).issue.item() == SubmissionIssue.TIMING
    _same_window(old, g.footstep_snapshot(ids))
    res = _submit(g, ids[:1], replace, token2)
    assert res.accepted.item()
    now = g.footstep_snapshot(ids)
    assert torch.equal(old.version[0, :39], now.version[0, :39])
    assert now.version[0, 78-37].item() == res.version.item()
    assert torch.equal(now.foothold.step.position[0, 78-37], replace.position[0, 0])
    other_before = g.footstep_snapshot(ids[:1])
    g.reset(ids[1:], terrain_ids=g.fk.index([0]))
    g.ensure_footsteps()
    assert (g.ring.head == g.fk.index([37, 0])).all()
    assert not g.footstep_snapshot(ids[1:]).present.any()
    assert _submit(g, ids[1:], other, token1).issue.item() & SubmissionIssue.STALE
    _same_window(other_before, g.footstep_snapshot(ids[:1]))
    for _ in range(95):
        g.advance_footsteps(ids == 0)
    _same_window(snap, saved)
    assert not g.footstep_snapshot(ids[:1]).present.any()


def test_r3_internal_command_freezes_active_swing(cpu, device):
    g = TerrainGenerator(cpu, 1, device, terrain=AnalyticTerrain.slope(.12, -.10))
    ids = g.envs
    g.reset(ids, gait_commands=g.fk.tensor([[.16, 1, 0]]))
    for _ in range(30):
        g.advance_footsteps(torch.ones_like(ids, dtype=torch.bool))
    g.ensure_footsteps()
    old = g.footstep_snapshot(ids)
    g.set_commands(ids, g.fk.tensor([[.18, .92, .16]]))
    g.ensure_footsteps()
    now = g.footstep_snapshot(ids)
    keep = now.tick[0] < old.foothold.step.touchdown[0, g.protect]
    for a, b in zip(old.foothold.step, now.foothold.step, strict=True):
        assert torch.equal(a[:, keep], b[:, keep])
    assert torch.equal(old.version[:, keep], now.version[:, keep])
    assert (old.foothold.step.position[:, ~keep] != now.foothold.step.position[:, ~keep]).any()
    with pytest.raises(ValueError, match="零高平地"):
        TerrainGenerator(cpu, 1, device, terrain=AnalyticTerrain.slope(.1, 0), preview_only=False)


def test_r3_b512_height_map_coverage(cpu, device):
    h = torch.zeros((2, 32, 32), dtype=torch.float64, device=device)
    h[1].fill_(.08)
    h[1, 17, 17] = torch.nan
    ids = torch.arange(512, device=device)
    # 每一行查询三只待落足，交错地图并覆盖足底检查的分块路径。
    g = TerrainGenerator(cpu, len(ids), device, terrain=HeightMap(h, .025, (-.4, -.4), mode="cell"),
                         terrain_ids=ids % 2)
    p = g.fk.tensor([0, 0, .003]).expand(len(ids), 3, 3).clone()
    p[..., 2] += (ids % 2)[:, None]*.08
    side = (ids[:, None] % 2).expand(-1, 3)
    times = torch.arange(3, device=device).expand_as(side)
    steps = Footstep(side, p, qyaw(torch.zeros_like(p[..., 0])), times, times+10)
    samples = g.foothold.terrain.query(p[..., :2], g.terrain_ids[:, None])
    assert torch.equal(samples.height > 0, side.bool())
    result = g.foothold.check(steps, g.terrain_ids[:, None])
    assert torch.equal(result.issue, side*FootholdIssue.NO_DATA)
