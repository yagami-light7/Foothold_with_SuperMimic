"""实际 Root 时序、原地形验收与摆脚缓存回归。"""

import os

import numpy as np
import pytest
import torch

from roban_motion.m3_11 import setup
from roban_motion.m71_experiments import cases, generate, make_generator, validate_reference
from roban_motion.m71_foot import Anchors, swing_clearance
from roban_motion.m72_online import RefinedTerrainGenerator, z_interval


@pytest.fixture(scope="module")
def cpu():
    torch.set_num_threads(1)
    return setup()[2]


@pytest.fixture(scope="module")
def device():
    return os.getenv("ROBAN_M72_TEST_DEVICE", "cpu")


def test_root_box_intersects_velocity_and_acceleration():
    z=torch.tensor([.70,.70,.70],dtype=torch.float64)
    older=torch.tensor([.71,.69,.90],dtype=torch.float64)
    ticks=torch.tensor([3,1,4])
    lo,hi=z_interval(z,older,ticks,.012,.0048)
    torch.testing.assert_close(lo,z.new_tensor([.688,.688,.688]))
    assert hi[0].item()==pytest.approx(.6948)
    assert hi[1].item()==pytest.approx(.712)
    assert lo[2]>hi[2]


def test_root_cap_never_inverts_feasible_z_interval(cpu, device):
    c=next(x for x in cases() if x.name=="step_down_03")
    g=make_generator(cpu,[c],device,generator_type=RefinedTerrainGenerator)
    g.reset(g.envs)
    h=g.trajectory.read(g.envs,g.ring.head)
    f=g.feet_history.read(g.envs,g.ring.head)
    q0=h.solution.clone()
    prev,older=q0.clone(),q0.clone()
    zcol=g.fk.translate[2]
    prev[:,zcol]=.75872073
    older[:,zcol]=.75320099
    p=prev[:,g.fk.translate].clone()
    p[:,2]=.75920343
    r=g.fk.tensor([[1.,0.,0.,0.]])
    target=g._motion_target(f,p,r,q0,prev,older,q0,q0,g.fk.index([164]),torch.ones(1,dtype=torch.bool,device=g.fk.device),
                            g.terrain_ids,root_cap=p[:,2])
    assert bool((target.root_box[...,0]<=target.root_box[...,1]).all())
    assert target.root_box[0,2,0].item()==pytest.approx(target.root_box[0,2,1].item())


def test_refined_stair_and_slope_obey_actual_root_box(cpu, device):
    names=("uphill_5","step_up_03","step_down_03")
    selected=tuple(c for c in cases() if c.name in names)
    g,data,failed=generate(cpu,selected,device,generator_type=RefinedTerrainGenerator)
    assert not failed and not g.failures()
    for c, head in zip(selected,g.ring.head.tolist(),strict=True):
        assert head==c.end
        track={k:(v if k in ("surface","limits") else v[:head+1]) for k,v in data[c.name].items()}
        z=track["root_position"][:,2]
        assert abs(np.diff(z)).max() <= .012+1e-7
        assert abs(np.diff(z,n=2)).max() <= .0048+1e-7
        assert validate_reference(cpu.tasks.robot,track,c,actual_root=True)["kinematics"]


def test_cache_rejects_stale_pose_episode_terrain_and_version(cpu, device):
    c=next(x for x in cases() if x.name=="step_up_03")
    g=make_generator(cpu,[c],device,generator_type=RefinedTerrainGenerator)
    g.reset(g.envs)
    s=g.envs
    start=Anchors(g.fk.tensor([[-.0475,.1375,.003]]),g.fk.tensor([[1.,0.,0.,0.]]))
    goal=Anchors(g.fk.tensor([[.23,.12,.033]]),start.orientation)
    l,t,v=(s+n for n in (30,57,4))
    def check():
        raw=swing_clearance(g.terrain_geometry,start,goal,s,g.terrain_ids,g.gait.height)
        for _ in range(2):
            cached=g.swing_cache(g,s,s,l,t,v,start,goal)
            assert all(torch.equal(x,y) for x,y in zip(raw,cached,strict=True))
    check()
    g.ring.episode+=1
    check()
    goal.position[:,0]+=.02
    check()
    v+=1
    check()
    g.foothold.terrain.parameters[:, 6]*=1.1
    check()
