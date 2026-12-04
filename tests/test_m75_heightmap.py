"""局部地图坐标、边界和权重无扰动迁移的回归。"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("supermimic")

from roban_motion.m75_heightmap import LocalHeightMap
from roban_motion.m75_networks import HeightPolicy, HeightWorldModel, load_legacy
from roban_motion.terrain import AnalyticTerrain
from supermimic.mdp import INV_DIM, NUM_J, XI_DIM
from supermimic.networks import Policy, WorldModel
from supermimic.rotations import so3_exp


SPEC = dict(forward_m=(-.25,.55), lateral_m=(-.30,.30), resolution_m=.02,
            nominal_root_z_m=.7697, height_clip_m=.30, latent_dim=32, version=1)


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="需要 CUDA"))])
def test_height_query_frames_and_gradients(device):
    params=torch.tensor([[0.,0.,0.,dx,dy,run,rise] for dx,dy,run,rise in (
        (0,0,0,0),(.1,0,0,0),(-.1,0,0,0),(0,.1,0,0),(0,-.1,0,0),
        (0,0,.27,.02),(0,0,.27,-.02),(0,0,.27,.03))],device=device,dtype=torch.float64)
    terrain=AnalyticTerrain(params,levels=[0,3],bounds=[[-1.,-1.],[1.,1.]])
    hm=LocalHeightMap(terrain,SPEC)
    ids=torch.arange(8,device=device)
    p=params.new_tensor([[.35,.05,SPEC["nominal_root_z_m"]]]).repeat(8,1).requires_grad_()
    yaw=params.new_zeros((8,3)); yaw[:5,2]=torch.pi/2
    out=hm(p,so3_exp(yaw),ids)
    assert out.shape==(8,2,41,31) and out[:,1].bool().all()
    torch.testing.assert_close(out[0,0],torch.zeros_like(out[0,0]))
    torch.testing.assert_close(out[1,0],.1*(p[1,0]-hm.grid[...,1])/hm.clip)
    assert out[5,0].unique().numel()==4
    assert out[6,0].max()==0 and out[7,0].max()>.19
    grad=torch.autograd.grad(out[:,0].mean((1,2)).sum(),p)[0]*hm.clip
    torch.testing.assert_close(grad[:5,:2],params[:5,3:5])
    torch.testing.assert_close(grad[5:,:2],torch.zeros_like(grad[5:,:2]))
    torch.testing.assert_close(grad[:,2],-torch.ones_like(grad[:,2]))

    # 距同一阶沿 5 mm 和 80 mm 的旧探针读数相同，地图可区分。
    root=p.detach()[5:6].repeat(2,1)
    root[:,0]=root.new_tensor([.265,.19])
    stair_ids=ids[5:6].expand(2)
    old_height=lambda offset:terrain.height_at(root[:,:2]+root.new_tensor([offset,0.]),stair_ids)[0]
    torch.testing.assert_close((old_height(.12)-old_height(0.))[0],(old_height(.12)-old_height(0.))[1])
    both=hm(root,so3_exp(yaw[5:6].expand(2,-1)),stair_ids)
    assert not torch.equal(both[0],both[1])
    off=p[:1].detach().clone()
    off[:,0]=2.
    assert not hm(off,so3_exp(yaw[:1]),ids[:1]).any()
    bump=p.detach().clone(); bump[:,2]+=.001
    torch.testing.assert_close(hm(bump,so3_exp(yaw),ids)[:,0]-out[:,0],
                               torch.full_like(out[:,0],-.001/hm.clip))


def test_zero_columns_preserve_outputs_and_enable_learning():
    torch.manual_seed(75)
    torch.set_num_threads(1)
    hm=LocalHeightMap(AnalyticTerrain.flat(),SPEC)
    task=SimpleNamespace(obs_dim=99,goals=SimpleNamespace(spec=SimpleNamespace(dim=25)))
    pars=SimpleNamespace(hist=2,obs_adapter="mask_reference_orientation")
    policy=Policy(task.obs_dim,25,hist=2,obs_adapter=pars.obs_adapter)
    actor=HeightPolicy(task,pars,hm)
    load_legacy(actor,policy.state_dict(),"dec.0.weight",32)
    obs,goal=torch.randn(3,2,99),torch.randn(3,25)
    heightmap=torch.randn(3,2,41,31)
    torch.testing.assert_close(actor(obs,goal,heightmap),policy(obs,goal),atol=1e-6,rtol=0.)
    terrain=type("TerrainStub",(),{"dim":8,"__call__":lambda self,s:s[0].new_zeros(3,8)})()
    model=WorldModel(terrain_provider=terrain)
    with torch.no_grad():
        model.net[-1].weight.normal_(std=.001)
    wm=HeightWorldModel(terrain,hm)
    load_legacy(wm,model.state_dict(),"net.0.weight",32)
    assert wm.in_dim==INV_DIM+NUM_J+XI_DIM+8+32==141
    p=torch.randn(3,3,requires_grad=True)
    state=(p,so3_exp(torch.randn(3,3)),torch.randn(3,3),torch.randn(3,3),torch.randn(3,NUM_J),torch.randn(3,NUM_J))
    xi=torch.randn(3,XI_DIM)
    for new,old in zip(wm.step(state,actor(obs,goal,heightmap),xi,heightmap),model.step(state,policy(obs,goal),xi),strict=True):
        torch.testing.assert_close(new,old,atol=2e-6,rtol=0.)
    wm.requires_grad_(False)
    actions=actor(obs,goal,heightmap)
    prediction=wm.step(state,actions,xi,heightmap)
    dp,da=torch.autograd.grad(prediction[0].sum(),(p,actions))
    assert dp.abs().sum()>0 and da.abs().sum()>0 and all(x.grad is None for x in wm.parameters())
    with torch.no_grad():
        actor.dec[0].weight[:,-32:].fill_(.03)
    actor(obs,goal,heightmap).square().sum().backward()
    assert actor.terrain_encoder[-1].weight.grad.norm()>0
