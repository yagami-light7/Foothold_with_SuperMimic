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
                    sync.gradients(net, audit=True)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            torch.testing.assert_close(net.state_dict(), ref.state_dict())
            torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict())
    finally:
        dist.destroy_process_group()


def test_joint_update(tmp_path):
    mp.spawn(compare, args=((tmp_path/"sync").as_uri(),), nprocs=2)


def test_budget_and_commands():
    for batch in (512, 1024):
        assert sum(rollout_steps(i, batch)*batch for i in range(1, 81)) == 640*80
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
