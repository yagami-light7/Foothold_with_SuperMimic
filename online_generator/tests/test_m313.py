"""覆盖时间块质量和参考版本快照的真实查询边界。"""

from types import SimpleNamespace

import pytest
import torch

from roban_motion.m313_reference import FUTURE, WIDTH, HybridReference, LiveCache, SharedSnapshotPool, SnapshotPool, StaticBank


def fake_banks(batch=2, device="cpu"):
    envs = torch.arange(batch,device=device)
    tick = torch.arange(128,device=device).expand(batch, -1).clone()
    version = torch.ones_like(tick)
    ring = SimpleNamespace(capacity=128, slot_tick=tick, slot_version=version,
                           episode=envs.new_ones(batch), head=envs.clone(), tail=envs.new_full((batch,), 127))
    g = SimpleNamespace(ring=ring, batch=batch)
    motion = SimpleNamespace(foot_indices=[0, 1])
    task = SimpleNamespace(hand_ids=[0, 1], cfg=SimpleNamespace(landing_hold_s=.12))
    cache = LiveCache(g, None, motion, task)
    for i in envs.tolist():
        cache.data[i] = torch.arange(128,device=device)[:, None]+i*100.
    cache.tags[:] = torch.stack((ring.episode[:, None].expand_as(tick), tick, version), -1)
    cache.prepare = lambda ids: version[ids[:, None], ring.head[ids, None]+torch.arange(FUTURE+1,device=device)]
    bank = StaticBank(torch.arange(240.,device=device)[:, None].expand(-1, WIDTH), envs.new_tensor([0, 120]),
                      envs.new_tensor([119, 239]))
    return HybridReference(bank, cache, batch, device), ring


def test_replan_does_not_mutate_replayed_ticket():
    h, ring = fake_banks()
    ids = h.envs
    h.reset(ids, ids, torch.tensor([True, False]))
    active = h.issue(ring.head.clone())
    pool = SnapshotPool(h, 8)
    pool.add(active)
    loaded = pool.load(torch.zeros_like(ids), ids)
    ticks = active.first[:, None]+torch.arange(FUTURE+1)
    expected = loaded.sample(ticks, ("root_p",))["root_p"].clone()
    ring.slot_version[0, 26:] += 1
    with pytest.raises(RuntimeError, match="现场参考"):
        active.sample(ticks, ("root_p",))
    assert torch.equal(loaded.sample(ticks, ("root_p",))["root_p"], expected)
    h.reset(ids[:1], ids[:1], torch.tensor([False]))
    with pytest.raises(RuntimeError, match="Episode"):
        active.sample(ticks, ("root_p",))
    for _ in range(16):
        pool.add(h.issue(torch.zeros_like(ids)))
    assert pool.counts()["live_nodes"] == 0
    assert pool.counts()["reclaimed_nodes"] == FUTURE+1
    assert torch.equal(loaded.sample(ticks, ("root_p",))["root_p"], expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="无 CUDA 设备"))])
def test_shared_snapshots_survive_skewed_versions_and_wrap(device):
    h, ring = fake_banks(4,device)
    ids = h.envs
    h.reset(ids,torch.zeros_like(ids),torch.ones_like(ids,dtype=torch.bool))
    steps = 12
    initial_capacity = 670
    pool = SharedSnapshotPool(h,steps,capacity=initial_capacity)
    local = SnapshotPool(h,steps)
    old_limit_hit = False
    expected = {}
    ticks = ring.head[:,None]+torch.arange(FUTURE+1,device=device)
    for j in range(31):
        # 仅环境 0 快速换版本，偶尔复位；其它三个环境持续复用原节点。
        if j and j%5==0:
            h.reset(ids[:1],ids[:1],torch.ones_like(ids[:1],dtype=torch.bool))
            ring.episode[0] += 1
        ring.slot_version[0,26:] += 1
        h.cache.tags[0,:,0] = ring.episode[0]
        h.cache.tags[0,:,2] = ring.slot_version[0]
        # 已承诺的旧节点保持原数据，写入新版本以测试历史引用。
        h.cache.data[0,26:].fill_(float(j))
        ticket = h.issue(ring.head)
        value = ticket.sample(ticks,("root_p",))["root_p"].clone()
        expected[j%steps] = (value,ticket.versions.clone())
        if device=="cpu" and not old_limit_hit:
            try:
                local.add(ticket)
            except RuntimeError as err:
                assert "快照空槽不足" in str(err)
                old_limit_hit = True
                assert pool.capacity==initial_capacity
        pool.add(ticket)
        if j==8:
            assert pool.capacity==initial_capacity
        for row,(want,versions) in expected.items():
            loaded = pool.load(torch.full_like(ids,row),ids)
            assert torch.equal(loaded.versions,versions)
            assert torch.equal(loaded.sample(ticks,("root_p",))["root_p"],want)
    if device=="cpu":
        assert old_limit_hit
    info = pool.counts()
    assert info["reclaimed_nodes"]>0 and info["growths"]>0
    assert info["live_nodes"]+info["free_nodes"]==pool.capacity


@pytest.mark.parametrize("device", [pytest.param("cpu", id="cpu"),
                                    pytest.param("cuda:0", id="cuda", marks=pytest.mark.skipif(
                                        not torch.cuda.is_available(), reason="无 CUDA 设备"))])
def test_temporal_order_through_reset_and_replan(device):
    from roban_motion.m3_11 import setup
    from roban_motion.m312_media import snapshot
    from roban_motion.m313_support import engine

    _, _, cpu = setup()
    a, b = (engine(cpu, 2, device, temporal=mode) for mode in (False, True))
    for horizon in (4, 8, FUTURE):
        for g in (a, b):
            g.reset(g.envs, gait_commands=g.fk.tensor([(.17, 1., 0.), (.16, 1., .1)]))
            assert bool(g.ensure_future(horizon).all())
        offsets = torch.arange(horizon+1, device=device)
        x, y = (g.provider.get_future(g.envs, g.ring.head, offsets, episode_id=g.ring.episode) for g in (a, b))
        assert bool(x.valid.all() & y.valid.all())
        for p, q in zip(x.frame, y.frame, strict=True):
            torch.testing.assert_close(p, q, atol=1e-10, rtol=0.)
    for tick in range(8):
        for g in (a, b):
            if tick == 2:
                g.set_commands(g.envs[:1], g.fk.tensor([(.20, 1., 0.)]))
            if tick == 4:
                g.reset(g.envs[1:])
            if tick in (2, 4):
                assert bool(g.ensure_future().all())
            assert bool(g.advance().valid.all())
        for x, y in zip(snapshot(a), snapshot(b), strict=True):
            torch.testing.assert_close(torch.from_numpy(x), torch.from_numpy(y), atol=1e-10, rtol=0.)
