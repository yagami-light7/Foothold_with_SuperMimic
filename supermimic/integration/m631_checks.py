"""验证单环境拒绝时的真实 Newton、回放和快照边界。"""

from unittest.mock import patch

import torch

from .m60_task import FUTURE
from .m63_checks import exercise as check_replan


@torch.no_grad()
def exercise(collector):
    result = check_replan(collector)
    ref, replay, pool = collector.ref, collector.replay, collector.snapshots
    ids = ref.provider.envs[:2]
    collector.reset(ids, dynamic_forward=True)
    for _ in range(collector.pars.horizon+2):
        collector.step(actor=False)
    f = collector.sim.ep_step.clone()
    episode = ref.provider.episode.clone()
    row = replay.ptr
    prev = (row-1) % replay.T
    old = pool.load(torch.full_like(ids, prev), ids)
    ticks = old.first[:, None]+torch.arange(FUTURE+1, device=ids.device)
    fields = ('q', 'root_p', 'foot_p', 'foot_R')
    reference = old.sample(ticks, fields)
    ref.inject = ('advance', ids[:1])
    collector.step(actor=False, audit=True)
    assert collector.last_valid_count == collector.sim.N-1
    assert int(ref.provider.episode[0]) == int(episode[0])+1
    assert int(ref.provider.episode[1]) == int(episode[1])
    assert int(collector.sim.ep_step[1]) == int(f[1])+1
    assert replay.data['ep_step'][row, 0] == -1 and replay.data['done'][row, 0]
    assert not replay.data['term'][row, 0] and not replay.data['timeout'][row, 0]
    assert not replay.imagination_allowed[prev, 0] and replay.imagination_allowed[prev, 1]
    earliest = (row-collector.pars.horizon) % replay.T
    assert replay.imagination_allowed[earliest, 0]
    current = pool.load(torch.full_like(ids, prev), ids)
    for key, value in current.sample(ticks, fields).items():
        torch.testing.assert_close(reference[key], value, atol=0, rtol=0)
    torch.testing.assert_close(old.versions, current.versions, atol=0, rtol=0)

    ref.inject = ('reset', ids[:1])
    episodes = ref.provider.episode.clone()
    collector.reset(ids[:1], dynamic_forward=True)
    assert ref.provider.episode[0] == episodes[0]+2
    assert ref.provider.episode[1] == episodes[1]
    for _ in range(4):
        collector.step(actor=False)
    age = (prev-replay.ptr+replay.size) % replay.T
    with patch.object(replay, '_sample_indices', return_value=(ids[:1].new_full((1,), age), ids[:1])):
        window = replay.sample_windows(1, collector.pars.wm_window)
    assert window['mask'].tolist() == [[1., 0., 0., 0.]]
    _, _, sampled = collector.learner.sample(replay, pool, batch=128)
    assert bool((sampled.first >= 0).all())
    sampled_data, _, (r, env, hist) = replay.sample_starts(1024, collector.pars.hist, return_indices=True)
    assert bool((sampled_data['ep_step'] >= 0).all())
    assert bool((pool.keys[hist, env[:, None], 1] == pool.keys[r, env, 1][:, None]).all())

    if collector.sim.N == 8:
        # 缩短门槛只用于演练停机判定，训练使用正式配置。
        threshold = collector.cfg['fault_consecutive_batches']
        collector.cfg['fault_consecutive_batches'] = 1
        try:
            ref.inject = ('advance', ids[:1])
            collector.step(actor=False)
            assert collector.collection_stop
            collector.collection_stop = None
        finally:
            collector.cfg['fault_consecutive_batches'] = threshold
    result.update(failure_terminal=True, wm_mask=window['mask'].tolist()[0],
                  old_snapshot_exact=True, healthy_clock_unchanged=True, reset_retry=True,
                  bptt_cut=True, injected=ref.count)
    return result


def verify_sampling(row):
    distribution = row['gait_distribution']
    groups, active = distribution['counts'], distribution['active']
    if any(v[3] for data in (groups, active) for values in data.values() for v in values):
        raise RuntimeError('训练或回放出现后退任务')
    for key, values in active.items():
        if sum(map(sum, values)) != sum(map(sum, groups[key])):
            raise RuntimeError(f'{key} 的采样统计不一致')
    if sum(map(sum, groups['transition'])) != row['valid_transitions'] or (
            row['valid_transitions'] != row['online_transitions']):
        raise RuntimeError('实际在线转移计数不一致')
