"""覆盖固定根同值、稀疏分流、历史暖启和拒绝不回退。"""

from dataclasses import replace

import torch

from roban_motion.m311_kinematics import BatchedKinematics, from_euler
from roban_motion.m311_solver import ContinuousTerrainTarget
from roban_motion.m312_ik import HybridIK
from roban_motion.m71_geometry import TerrainGeometry
from roban_motion.terrain import AnalyticTerrain
from roban_motion.m80_single import configurations
from roban_motion.m80_trials import robot_solver
from roban_motion.m81_ik import FallbackIK, FloatingSettings


def test_mixed_rows_keep_exact_fixed_and_never_invoke_original_fallback(monkeypatch):
    cpu = robot_solver()
    fk = BatchedKinematics(cpu)
    base = HybridIK(fk,cpu,local_limits=(.054,.054,.021,0.,0.,0.))
    base.branch_consistent = True
    base.geometry=base.original.geometry=TerrainGeometry(fk,AnalyticTerrain([(0.,)*7]))
    _,_,q = configurations(fk,base.chains)
    q=q[:1].repeat(3,1)
    q[:,fk.translate[2]]+=.45
    pose=fk.configuration(q)
    root=q[:,fk.translate].clone()
    age=fk.index([3,3,3])
    active=age>0
    target=ContinuousTerrainTarget(pose.foot_position.clone(),pose.foot_orientation,root,
        from_euler(q[:,fk.angles]),q.clone(),q*0,q*0,active[:,None].expand(-1,2),active,
        fk.index([0,0,0]),torch.stack((root,root),-1))
    # 目标与上一帧等同；第一行固定根通过，第二行固定根在合法盒外。
    target.root[1,0]+=.008
    target.sole[2]+=.8
    solver=FallbackIK(base,FloatingSettings())
    solver.nominal_root=root+fk.tensor([[0.,0.,0.],[.012,0.,0.],[0.,0.,0.]])
    base_out=base.fixed_with_retry(q,target,q,q,age,active,None,None)
    assert base_out[2][1].tolist()==[True,False,False]
    called=[]
    fn=solver.null.solve_batch
    def record(guess, goal, previous, older, age, active, **kw):
        called.append(len(guess))
        torch.testing.assert_close(guess,q[1:],atol=0.,rtol=0.)
        torch.testing.assert_close(goal.root,solver.nominal_root[1:],atol=0.,rtol=0.)
        torch.testing.assert_close(solver.null._seed(goal,previous,older)[:,solver.null.jacobian.legs],
                                   previous[:,solver.null.jacobian.legs],atol=0.,rtol=0.)
        return fn(guess,goal,previous,older,age,active,**kw)
    def forbidden(*a,**kw):
        raise AssertionError("实验组禁止调用旧局部或 SQP")
    monkeypatch.setattr(base,"correct",forbidden)
    monkeypatch.setattr(base.original,"solve_batch",forbidden)
    monkeypatch.setattr(solver.null,"solve_batch",record)
    out=solver.solve_batch(q,target,q,q,age,active)
    assert called==[2]
    assert out.solver_level.tolist()==[1,2,2]
    assert out.success.tolist()==[True,True,False]
    assert solver.null_counts.tolist()==[2,1] and not bool(out.fallback_mask.any())
    torch.testing.assert_close(out.q[:1],base_out[0][:1],atol=0.,rtol=0.)
    single=replace(target,**{k:getattr(target,k)[:1] for k in target.__dataclass_fields__})
    solver.nominal_root=None
    same=solver.solve_batch(q[:1],single,q[:1],q[:1],age[:1],active[:1])
    assert called==[2] and same.fixed_success.item()
