"""用真实 Newton 转移检查坐标系、改令快照与更新预算。"""

import torch

from roban_motion.m313_reference import REWARD_FIELDS

from ..mdp import flatten_state, normalize_xi, unflatten_state
from .m60_task import ELBOW, FUTURE
from .m63_reference import MODES


class RotatedTicket:
    def __init__(self, ticket, R, shift):
        self.ticket, self.R, self.shift = ticket, R, shift

    def __getattr__(self, name):
        return getattr(self.ticket, name)

    def sample(self, ticks, fields):
        values = self.ticket.sample(ticks, fields)
        for name in ('root_p', 'foot_p', 'stance_p', 'landing_goal', 'root_v', 'root_w', 'foot_v', 'foot_w'):
            if name in values:
                values[name] = (self.R@values[name][..., None]).squeeze(-1)
                if name in ('root_p', 'foot_p', 'stance_p', 'landing_goal'):
                    values[name] = values[name]+self.shift
        for name in ('root_R', 'foot_R'):
            if name in values:
                values[name] = self.R@values[name]
        return values


@torch.no_grad()
def coordinate_check(collector):
    learner, snapshots = collector.learner, collector.snapshots
    task, wm, replay = learner.task, learner.wm, collector.replay
    row = (replay.ptr-1) % replay.T
    envs = collector.ref.provider.envs[:32]
    indices = torch.full_like(envs, row), envs
    ticket = snapshots.load(*indices)
    f = ticket.first
    x = {k: replay.data[k][indices] for k in ('s', 's1', 'a', 'a_prev', 'a_prev2', 'pd_target', 'a_exec', 'xi')}
    state, nxt, xi = unflatten_state(x['s']), unflatten_state(x['s1']), normalize_xi(x['xi'])
    # 故意将部分实测朝向推进到 ±π 附近，再变换参考、状态及根速度。
    angle = state[0].new_tensor(3.10)
    c, s, z, one = angle.cos(), angle.sin(), angle*0., angle*0.+1.
    R = torch.stack((c, -s, z, s, c, z, z, z, one)).reshape(3, 3)
    shift = state[0].new_tensor([.25, -.4, 0.])

    def rotate_state(value):
        p, ori, v, w, q, qd = value
        return ((R@p[..., None]).squeeze(-1)+shift, R@ori,
                (R@v[..., None]).squeeze(-1), (R@w[..., None]).squeeze(-1), q, qd)

    alt = RotatedTicket(ticket, R, shift)
    rotated = rotate_state(state)
    predicted = rotate_state(wm.step(state, x['a_exec'], xi))
    transformed = wm.step(rotated, x['a_exec'], xi)
    critic = task.critic_features(state, f, xi, command=ticket, ep_step=f)
    critic_rotated = task.critic_features(rotated, f, xi, command=alt, ep_step=f)
    raw = flatten_state(rotated)
    width = raw.shape[-1]
    # 原 Critic 的特权真状态保留世界坐标。全身未来参考在当前航向坐标系比较。
    pairs = dict(
        actor_goal=(task.goals.goal(state, f, f, ticket), task.goals.goal(rotated, f, f, alt)),
        critic_world_state=(raw, critic_rotated[:, :width]),
        critic_reference=(critic[:, width:], critic_rotated[:, width:]),
        wm_inputs=(wm.inputs(state, x['a_exec'], xi), wm.inputs(rotated, x['a_exec'], xi)),
        wm_targets=(wm.targets(state, nxt), wm.targets(rotated, rotate_state(nxt))),
        wm_step=(torch.cat([p.flatten() for p in predicted]), torch.cat([p.flatten() for p in transformed])),
    )
    vals = [task.reward(v, f+1, x['a'], x['a_prev'], True, command=t, ep_step=f+1,
                        pd_target=x['pd_target'], a_prev2=x['a_prev2'])
            for v, t in ((nxt, ticket), (rotate_state(nxt), alt))]
    pairs['reward'] = vals[0][0], vals[1][0]
    pairs.update({k: (v, vals[1][1][k]) for k, v in vals[0][1].items()
                  if k in ('root_position_error', 'foot_rmse', 'e_root_xy') or
                  (k.endswith('_contribution') and ('root' in k or 'stance_yaw' in k))})
    for key, (a, b) in pairs.items():
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5, msg=lambda msg: f'{key}: {msg}')
    return {key: float((a-b).abs().max()) for key, (a, b) in pairs.items()}


@torch.no_grad()
def exercise(collector):
    ref, replay, g = collector.ref, collector.replay, collector.ref.generator
    out = dict(coordinate_max=coordinate_check(collector))
    ids = g.envs[:1]
    collector.reset(ids, dynamic_forward=True)
    ref.clock.due[ids] = 27
    for _ in range(26):
        collector.step(actor=False)
    f = collector.sim.ep_step.clone()
    if int(f[0]) != 26:
        raise RuntimeError('改令验证未保有已前进的物理 Episode')
    ticket = ref.provider.issue(f)
    ticks = f[:, None]+torch.arange(FUTURE+1, device=f.device)
    fields = (*REWARD_FIELDS, ELBOW)
    before = ticket.sample(ticks, fields)
    row = replay.ptr
    collector.step(actor=False, audit=True)
    after = collector.snapshots.load(torch.full_like(f, row), g.envs)
    for key, old in before.items():
        torch.testing.assert_close(old, after.sample(ticks, (key,))[key], atol=0, rtol=0)
    torch.testing.assert_close(ticket.versions, after.versions, atol=0, rtol=0)
    revised = g.ring.get(ids, ticks[:1]).version != ticket.versions[:1]
    if int(ref.clock.pending[0]) != 27 or not bool(revised.any()):
        raise RuntimeError('演练未观察到真实改令及旧快照相交的新版本')
    # 环境在新技能尚未学会时可能先跌倒，队列会计入取消，参考生效由专门的开放环测试验证。
    for _ in range(ref.clock.delays.shape[1]):
        if int(ref.clock.pending[0]) < 0:
            break
        collector.step(actor=False)
    out.update(replan_snapshot_exact=True, revised_nodes=int(revised.sum()),
               command_effective=int(ref.clock.counts[2].sum()), command_canceled=int(ref.clock.counts[3].sum()))
    check_distribution(collector.metrics())
    return out


def check_distribution(row):
    counts, active = (row['gait_distribution'][name] for name in ('counts', 'active'))
    for name, values in active.items():
        assert sum(map(sum, values)) == sum(map(sum, counts[name])), f'{name} 的任务与实际指令分布总数不同'
    assert sum(map(sum, counts['transition'])) == row['valid_transitions'] == row['online_transitions']
    clock = row['command_distribution']
    requested, published, effective, canceled = (sum(clock[k]) for k in ('requested', 'published', 'effective', 'canceled'))
    assert requested == published == effective+canceled+clock['pending']
    assert len(counts['reset'][0]) == len(MODES)
