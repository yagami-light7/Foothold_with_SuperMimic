"""独立差分、零空间与禁止回退的合同检查。"""

import pytest
import torch

from roban_motion.m311_kinematics import BatchedKinematics, from_euler
from roban_motion.m311_solver import BatchTarget
from roban_motion.m312_ik import HybridIK
from roban_motion.m80_ik import FloatingIK, FloatingSettings, nullspace_step
from roban_motion.m80_single import configurations, jacobian_check
from roban_motion.m80_trials import robot_solver


def test_world_float_jacobian():
    jacobian_check(BatchedKinematics(robot_solver()))


def test_exact_projection():
    fk = BatchedKinematics(robot_solver())
    j, jb, _, _, _ = jacobian_check(fk)
    j = j.flatten(1, 2)
    main, secondary = nullspace_step(j, fk.tensor([[.01]*12]*4), jb, fk.tensor([[.01]*6]*4),
                                     fk.tensor([[4e-8]]*4), 1e-8, torch.eye(18, dtype=fk.dtype))
    assert torch.isfinite(main).all() and secondary.norm() > 0
    assert (j @ secondary[..., None]).abs().max() < 1e-10


@pytest.mark.parametrize("mode", ["floating_nullspace", "floating_wdls"])
def test_same_state_and_reject_impossible_without_sqp(mode, monkeypatch):
    cpu = robot_solver()
    fk = BatchedKinematics(cpu)
    old = HybridIK(fk, cpu, local_limits=(.054, .054, .021, 0., 0., 0.))
    ik = FloatingIK(old, mode, FloatingSettings())
    p, r, q = configurations(fk, old.chains)
    # 使用原机械边界内的普通姿态并抬高，消除地面接触的干扰。
    q = q[:1].clone()
    q[:, fk.translate[2]] += .4
    p, r = q[:, fk.translate], from_euler(q[:, fk.angles])
    pose = fk.configuration(q)
    age, active = fk.index([1]), torch.tensor([True])
    target = BatchTarget(pose.foot_position, pose.foot_orientation, p, r, q, q*0, q*0,
                         torch.zeros((1, 2), dtype=torch.bool), active)
    control = old.solve_batch(q, target, q, q, age, active)

    def forbidden(*a, **k):
        pytest.fail("纯 Jacobian 组不得进入原 SQP")
    monkeypatch.setattr(old.original, "solve_batch", forbidden)
    result = ik.solve_batch(q, target, q, q, age, active)
    assert result.success.item() and control.success.item()
    torch.testing.assert_close(result.q, control.q, atol=2e-5, rtol=0)
    target.sole = target.sole+2
    result = ik.solve_batch(q, target, q, q, age, active)
    assert not result.success.item() and not result.fallback_mask.item()
