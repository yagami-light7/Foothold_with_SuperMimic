"""批量参考关键契约：数学等价、失败隔离、前缀和 Replay 所有权。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from roban_motion.m3_11 import setup
from roban_motion.m311_kinematics import BatchedKinematics, qinv, qlog, qmul
from roban_motion.m311_online import BatchedOnlineGenerator
from roban_motion.m311_qp import qp_batch
from roban_motion.m311_replay import ReferenceSnapshot, SnapshotValues, VersionedSnapshotReplay, capture_reference
from roban_motion.m311_solver import BatchTarget, BatchedSQP, Failure


@pytest.fixture(scope="module")
def base():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    config, _, cpu = setup()
    yield config, cpu
    torch.set_num_threads(previous_threads)


def test_batch_fk_matches_mjcf_and_all_virtual_axes(base):
    _, cpu = base
    fk = BatchedKinematics(cpu)
    rng = np.random.default_rng(243)
    root = rng.uniform(-.5, .5, (5, 6))
    low, high = cpu.tasks.robot.limits.T
    motors = rng.uniform(low, high, (5, 21))
    configuration = np.column_stack((root, motors))
    q = fk.tensor(configuration)
    pose = fk.configuration(q)
    jac = fk.jacobian(pose, q[:, fk.angles])
    for i, state in enumerate(configuration):
        cpu.tasks._kinematics(state)
        np.testing.assert_allclose(pose.link_position[i], cpu.tasks.data.xpos, atol=1e-13)
        c = cpu.tasks.data
        result = cpu.tasks.evaluate(state, c.xpos[cpu.tasks.foot_bodies], c.xquat[cpu.tasks.foot_bodies],
                                    c.xpos[cpu.tasks.root_body], c.xquat[cpu.tasks.root_body])
        np.testing.assert_allclose(jac[i].reshape(12, 27), result.foot_jacobian, atol=1e-12)
    eps = 2e-6
    eye = torch.eye(27, dtype=q.dtype)
    plus, minus = (fk.configuration((q[:, None]+sign*eps*eye).reshape(-1, 27)) for sign in (1, -1))
    lin = (plus.foot_link_position-minus.foot_link_position)/(2*eps)
    rot = qlog(qmul(plus.foot_orientation, qinv(minus.foot_orientation)))/(2*eps)
    j_fd = torch.cat((lin, rot), -1).reshape(5, 27, 2, 6).permute(0, 2, 3, 1)
    torch.testing.assert_close(jac, j_fd, atol=1e-9, rtol=0.)


def test_constrained_qp_distinguishes_active_and_empty_boxes():
    t = lambda data: torch.tensor(data, dtype=torch.float64)
    H = torch.eye(2, dtype=torch.float64).repeat(3, 1, 1)
    A = t([[[1, 0], [1, 1]], [[1, 0], [1, 1]], [[1, 0], [0, 1]]])
    low = t([[0, -1], [1, 0], [-1, -1]])
    high = t([[.3, .5], [.5, 1], [1, 1]])
    result = qp_batch(H, t([[-2, -1], [-2, -1], [0, 0]]), A, low, high, torch.ones(3, dtype=torch.bool))
    assert result.success.tolist() == [True, False, True]
    torch.testing.assert_close(result.solution[0], t([.3, .2]), atol=1e-8, rtol=0.)


def test_invalid_target_does_not_poison_other_sqp_rows(base):
    config, cpu = base
    g = BatchedOnlineGenerator(cpu, Path(config["prior"]), 3)
    q = g.neutral.expand(3, -1).clone()
    pose = g.fk.configuration(q)
    sole = pose.foot_position.clone()
    sole[1] = torch.nan
    unreachable = torch.tensor([True, True, False])
    target = BatchTarget(sole, pose.foot_orientation, q[:, :3], pose.link_orientation[:, g.fk.base],
                         q, 0.*q, 0.*q, q[:, :2] == q[:, :2], unreachable)
    result = BatchedSQP(g.fk, cpu).solve_batch(q, target, q, q, g.envs*0, g.envs>=0)
    assert result.success.tolist() == [True, False, False]
    assert result.failure.tolist() == [Failure.OK, Failure.INVALID_INPUT, Failure.VALIDATION]
    torch.testing.assert_close(result.q[0], q[0], rtol=0., atol=0.)


def test_replan_prefix_episode_and_snapshot_are_independent(base):
    config, cpu = base
    g = BatchedOnlineGenerator(cpu, Path(config["prior"]), 2)
    c = g.fk.tensor([[.17, 1., 0.], [-.14, 1., 0.]])
    g.reset(g.envs, gait_commands=c)
    assert bool(g.ensure_future().all())
    start_bytes = g.storage_bytes
    for _ in range(35):
        assert bool(g.advance().valid.all())
    old, ep = capture_reference(g), g.ring.episode.clone()
    pool = VersionedSnapshotReplay(old, 10, g.ring.capacity)
    pool.add(old)
    same_before = tuple(x.clone() for x in g.trajectory.read(g.envs, g.ring.tail))
    g.set_commands(g.envs[:1], g.fk.tensor([[.165, 1., .16]]))
    assert bool(g.ensure_future().all())
    new = capture_reference(g)
    p = g.protect+1
    for a, b in zip(old.values, new.values, strict=True):
        torch.testing.assert_close(a[:, :p], b[:, :p], atol=0., rtol=0.)
        torch.testing.assert_close(a[1], b[1], atol=0., rtol=0.)
    assert (new.versions[0] != old.versions[0]).any()
    pool.add(new)
    assert pool.copied.item() < pool.requested.item()
    g.reset(g.envs[:1])
    assert bool(g.ensure_future().all())
    assert not g.provider.get_current(g.envs, episode_id=ep).valid[0]
    assert g.provider.get_current(g.envs, episode_id=ep).valid[1]
    after = g.trajectory.read(g.envs, g.ring.tail)
    for a, b in zip(same_before, after, strict=True):
        torch.testing.assert_close(a[1], b[1], atol=0., rtol=0.)
    assert g.storage_bytes == start_bytes
    recovered = pool.load(torch.zeros_like(g.envs), g.envs)
    torch.testing.assert_close(recovered.versions, old.versions)
    for a, b in zip(recovered.values, old.values, strict=True):
        torch.testing.assert_close(a, b, atol=0., rtol=0.)
    torch.testing.assert_close(recovered.lookup(old.first[:, None]+66).joint_position, old.values.joint_position[:, -1:])


def test_snapshot_owners_survive_replay_wrap():
    shape = (2, 3)
    current = torch.zeros(2, dtype=torch.long)
    fields = SnapshotValues(*(torch.zeros((*shape, 1)) for _ in SnapshotValues._fields))
    def records(t, epoch):
        return ReferenceSnapshot(current+t, current+epoch, current[:, None]+torch.zeros(shape, dtype=torch.long),
                                 SnapshotValues(*(x+t+epoch for x in fields)))

    store = VersionedSnapshotReplay(records(0, 1), 2, 7, pool_frames=9)
    # 同一版本的公共节点只写一次，测试输入也保持这些节点不变。
    for start in range(17):
        store.add(records(start, start+1))
    row = torch.full_like(current, (store.ptr-1) % store.steps)
    snapshot = store.load(row, torch.arange(2))
    assert snapshot.episode.tolist() == [17, 17]
    assert snapshot.first.tolist() == [16, 16]
    assert store.owner.sum().item() == 2*2*3
