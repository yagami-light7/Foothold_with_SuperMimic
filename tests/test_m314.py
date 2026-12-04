"""验证 M6.3 故障、定点恢复和滚动发布契约。"""

import pytest
import torch

from roban_motion.m3_11 import setup
from roban_motion.m311_solver import Failure
from roban_motion.m314_experiments import (Case, FAULT, M63ReferenceGenerator, _capture, _equals, execute, origins)


def test_m314_failed_reset_isolated_from_published_reference():
    cpu = setup()[2]
    g = M63ReferenceGenerator(cpu, 2, "cpu", capture=False)
    initial = origins(g)[[0, 0]]
    # 第二行来自不合法的关节初态，第一行继续生成并保留旧票据。
    initial[1, g.fk.motor[0]] = 9.
    g.reset(g.envs, initial, g.fk.tensor([[.16, 1., 0.], [.16, 1., 0.]]))
    served = g.ensure_future()
    assert served.tolist() == [True, False]
    failure, = g.failures()
    assert failure.environment == 1 and failure.tick == 0 and failure.code != Failure.OK
    first = g.envs[:1]
    assert not g.provider.get_current(g.envs[1:]).valid.item()
    frozen, valid = _capture(g, first)
    assert valid.all()
    g.advance(served)
    g.set_commands(first, g.fk.tensor([[.15, .95, -.12]]))
    assert g.ensure_future()[0]
    after, _ = _capture(g, first)
    assert not _equals(frozen, after) and frozen.first.item() == 0
    g.reset(g.envs[1:], origins(g)[[0]], g.fk.tensor([[0., 1.08, .17]]))
    assert g.ensure_future().all() and not g.failures()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 重放 M6.3")
def test_m314_reproduces_428_and_accepts_unchanged_targets():
    cpu = setup()[2]
    cases = [Case("positive", "turn", FAULT, 12.),
             Case("negative", "turn", (*FAULT[:2], -FAULT[2]), 12.),
             Case("four", "turn", FAULT, 5.52, finite=True)]
    old, _, _, before = execute(cpu, cases, "cuda:0", robust=False, keep=(0,))
    new, count, _, after = execute(cpu, cases, "cuda:0", robust=True, keep=(0,))
    assert old[0]["failed_tick"] == 428 and old[0]["code"] == Failure.LINE_SEARCH
    assert all(r["accepted"] for r in old[1:]+new) and count["invalid"] == 0
    shared = old[0]["end_tick"]+1
    for key in ("target_feet", "target_foot_quaternion", "contacts", "unwrapped_phase"):
        torch.testing.assert_close(torch.from_numpy(before[key][:shared]), torch.from_numpy(after[key][:shared]), atol=0., rtol=0.)
