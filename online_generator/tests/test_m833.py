"""双进程与合并批次的数学对照，以及课程和采集预算回归。"""

from copy import deepcopy

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from roban_motion.m833_sync import Reduction, rollout_steps, sample_command
from supermimic.networks import RunningNorm


def compare(rank, url):
    dist.init_process_group("gloo", init_method=url, world_size=2, rank=rank)
    try:
        torch.manual_seed(833)
        x, y = torch.randn(10, 4), torch.randn(10)
        mask = torch.tensor([0., 1., 0., 0., 0., 1., 1., 1., 1., 0.])
        rows = slice(rank * 5, rank * 5 + 5)
        norm = RunningNorm(4)
        norm.update(x[:2])
        ref_norm = deepcopy(norm)
        sync = Reduction()
        sync.update_norm(norm, x[rows])
        ref_norm.update(x)
        torch.testing.assert_close(norm.state_dict(), ref_norm.state_dict())
        adv = sync.standardize(y[rows])
        ref_adv = (y - y.mean()) / (y.std(unbiased=False) + 1e-6)
        torch.testing.assert_close(adv, ref_adv[rows])
        net = torch.nn.Linear(4, 1)
        ref = deepcopy(net)
        opt, ref_opt = torch.optim.Adam(net.parameters()), torch.optim.Adam(ref.parameters())
        for _ in range(3):
            for optimizer, model, inputs, target, weight in (
                    (opt, net, x[rows], adv, mask[rows]), (ref_opt, ref, x, ref_adv, mask)):
                optimizer.zero_grad()
                loss = ((model(inputs).flatten()-target).square()*weight).sum()/weight.sum()
                if model is net:
                    loss *= sync.mask_scale(weight)
                loss.backward()
                if model is net:
                    sync.gradients(net, audit=True, label="数学对照")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            torch.testing.assert_close(net.state_dict(), ref.state_dict())
            torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict())
        import pytest
        if rank == 1:
            net.weight.grad.fill_(float("inf"))
        with pytest.raises(FloatingPointError, match="规约前.*规约后"):
            sync.gradients(net, label="单卡非有限注入")
    finally:
        dist.destroy_process_group()


def test_joint_update(tmp_path):
    mp.spawn(compare, args=((tmp_path/"sync").as_uri(),), nprocs=2)


def test_dense_edge_gradient():
    """同一点的真实高度保持不变。只去除边缘代理，Root 高度仍反传。"""
    import pytest
    from types import SimpleNamespace

    pytest.importorskip("isaaclab_newton")
    from roban_motion.m833_learner import SPEC
    from roban_motion.m83_trainer import M83Learner
    from roban_motion.m82_terrain import CylinderPool, AnalyticCylinderTerrain

    pool = CylinderPool(1, device="cpu")
    pool.reset(torch.tensor([0]), start_xy=(0., 0.), start_radius=.135)
    terrain = AnalyticCylinderTerrain(pool)
    p = torch.tensor([[0., 0., .7697]], requires_grad=True)
    rot = torch.eye(3)[None].requires_grad_()

    def sample(cfg):
        learner = SimpleNamespace(cfg=cfg, wm_type="dense")
        grid, _ = M83Learner.query_wm_terrain(learner, (p, rot), terrain, surrogate_grad=True)
        grad, = torch.autograd.grad(grid[0, 0, 19, 15], p)
        return grid.detach(), grad[0]

    old, original = sample({})
    new, fixed = sample(SPEC)
    assert torch.equal(old, new) and original[0].abs() > 1
    assert fixed[:2].abs().sum() == 0 and fixed[2] == original[2] and fixed[2] < 0


def test_budget_and_commands():
    for batch in (512, 1024):
        assert sum(rollout_steps(i, batch)*batch for i in range(1, 81)) == 640*80
    # 改变并行环境数时，每个测量窗口都应走完指定控制步，不能遗漏只更新的轮次。
    for batch in (256, 512, 640, 768, 896, 1024, 1280):
        for steps in (80, 160, 400):
            rounds, remainder = divmod(steps*batch, 640)
            counts = [rollout_steps(i, batch) for i in range(1, rounds+1)]
            assert not remainder and min(counts) >= 0 and sum(counts) == steps
            assert (0 in counts) == (batch > 640)
    rng = np.random.default_rng(833)
    for i in range(4000):
        category = i % 5
        spec = sample_command(rng, category, i % 4 + 1, 10, 0.)
        if spec is None:
            assert category == 0
            continue
        assert spec.source_category == category
        assert .15 <= spec.step_length <= .25 and .6 <= spec.step_frequency <= 1.
        assert abs(spec.yaw_rate) <= .15 and max(map(abs, spec.delta_z_range)) <= .05


def test_benchmark_snapshot_binding():
    """软终止和奖励使用相同的回放列序，退出基准后释放绑定。"""
    from types import SimpleNamespace
    import pytest

    pytest.importorskip("isaaclab_newton")
    from roban_motion.m83_env import CylinderTerrainReward
    from roban_motion.m833_batch_bench import snapshot_rollout

    reward = CylinderTerrainReward.__new__(CylinderTerrainReward)
    reward.terrain = SimpleNamespace(count=768)
    reward._bound_terrain = reward._bound_ids = None
    start = dict(snap_row=torch.arange(256), env_id=torch.arange(255, -1, -1))

    def at(rows, ids):
        return SimpleNamespace(count=len(rows), heights=1000*rows + ids)

    def imagine(batch):
        with reward.bind_terrain(at(batch["snap_row"], batch["env_id"])):
            expected = reward._active_terrain().heights.repeat(16)
        ids = reward._expand_ids(4096, torch.device("cpu"))
        return expected, reward._active_terrain().heights[ids]

    env = SimpleNamespace(terrain_reward=reward, terrain_snapshots=SimpleNamespace(terrain_at=at))
    learner = SimpleNamespace(env=env, imagined_rollout=imagine)
    with pytest.raises(RuntimeError, match="地形批次维度不匹配"):
        learner.imagined_rollout(start)
    expected, actual = snapshot_rollout(learner)(start)
    assert torch.equal(expected, actual)
    assert reward._active_terrain() is reward.terrain


def test_reset_template_and_rejected_block():
    """旧回合移出环头后复位两个非连续环境，拒绝首个试算块并验证原求解回退。"""
    import json
    from dataclasses import replace

    from roban_motion.m3_11 import PROJECT, setup
    from roban_motion.m82_runtime import ProceduralMotionGenerator
    from roban_motion.m833_reset import CylinderReset

    cfg = json.loads((PROJECT / "configs/roban/m8_2.json").read_text())
    cfg["prior"] = "assets/motion_priors/roban/neutral_fw_arm_prior.npz"
    p = ProceduralMotionGenerator(setup()[2], 3, cfg, device="cpu", use_cuda_graphs=False)
    g = p.generator
    rng = np.random.default_rng(833)
    p.reset_envs(g.envs, [None]*3, rng)
    fast = CylinderReset(p, 0, int(g.ring.tail[0]) + 1)
    # CPU 直接执行相同的试算函数，图捕获由真实 CUDA 配对基准覆盖。
    calls = []

    def reject_once(*args):
        frames, history = fast._solve(*args)
        if not calls:
            frames.quality[:, 4] = False
        calls.append(True)
        return frames, history

    fast.graph = reject_once
    ids = g.envs[[2, 0]]
    specs = [replace(sample_command(rng, 1, 2, 10, 0.), step_frequency=.90), None]
    seed = rng.bit_generator.state
    p.reset_envs(ids, specs, rng)
    assert p.submitted_steps[2] and not p.submitted_steps[0]
    expected = [x[ids] for x in g.ring.frames.data]
    before = g.ring.episode.clone()
    g.step_training(torch.ones_like(g.envs, dtype=torch.bool), refill=False)
    other = [x[1].clone() for x in g.ring.frames.data]
    rng.bit_generator.state = seed
    p.reset_solver = fast
    p.reset_envs(ids, specs, rng)
    assert len(calls) == 8 and not g.failures()
    assert g.ring.head.tolist() == [0, 1, 0]
    assert (g.ring.episode - before).tolist() == [1, 0, 1]
    assert g.ring.tail[ids].tolist() == [75, 75]
    for x, original, survivor in zip(g.ring.frames.data, expected, other, strict=True):
        torch.testing.assert_close(x[ids], original, atol=1e-9, rtol=0)
        assert torch.equal(x[1], survivor)
    assert g.ring.slot_version[2, 0] + 1 == g.ring.slot_version[2, 1]
    assert g.ring.slot_version[0, 0] == g.ring.slot_version[0, 75]
    assert g.ring.get(ids, g.ring.head[ids], before[ids]).valid.tolist() == [False, False]


def test_shrink_replay():
    from roban_motion.m833_sync import shrink_replay
    import pytest

    # 两行四列，环头在中间，同一环境的两张票据共享一个节点。
    ticks = torch.tensor([[1]*4, [0]*4])
    clips = torch.arange(4).expand_as(ticks)
    ones = torch.ones_like(ticks)
    keys = torch.stack((ticks, ones, clips, ones), dim=-1)
    links = torch.tensor([[[1, 2]]*4, [[0, 1]]*4], dtype=torch.int32)
    owner = torch.tensor([[1, 2, 1, 0]]*4, dtype=torch.int32)
    meta = dict(ptr=1, size=2)
    ref = dict(**meta, steps=2, keys=keys, links=links, owner=owner, map=owner, free=owner, tags=owner,
               available=ones[0], low_water=ones[0], offsets=torch.arange(2),
               payload=((owner > 0).nonzero(as_tuple=True), torch.arange(12)))
    terrain = dict(**meta, B=4, control_tick=ticks, episode=ones, terrain_version=ones, center_x=clips)
    replay = dict(**meta, data=dict(f=ticks, episode=ones, terrain_version=ones,
                                    snap_row=torch.arange(2)[:, None].expand(2, 4)))
    source = dict(cfg={"training": {"num_envs": 4}}, total_steps=3, valid_transitions=12,
                  episodes=torch.arange(4), terrain=terrain, replay=replay, reference=ref)
    target = shrink_replay(source, 2)
    assert target["valid_transitions"] == 12 and target["total_steps"] == 3
    assert target["terrain"]["B"] == 2 and source["terrain"]["B"] == 4
    assert target["reference"]["payload"][1].tolist() == list(range(6))
    assert target["replay"]["data"]["f"].tolist() == [[1, 1], [0, 0]]
    assert torch.equal(target["reference"]["offsets"], ref["offsets"])
    assert source["cfg"]["training"]["num_envs"] == 4
    ref["owner"][0, 0] += 1
    with pytest.raises(ValueError, match="引用计数"):
        shrink_replay(source, 2)
