"""逐级楼梯的踏面边界、广播查询和支持区域。"""

import torch

from roban_motion.m77_terrain import TreadTerrain


def test_tread_height_id_and_finite_bounds():
    floor=(0.,0.,0.,0.,0.,0.,0.)
    up=(-.1,0.,0.,0.,0.,.3,.02)
    down=(-.1,0.,.07,0.,0.,.3,-.02)
    bank=TreadTerrain([floor,up,down],levels=[(0,0),(0,2),(0,2)],
                      profiles=[(),((.2,.02),(.51,.055)),((.2,.05),(.51,0.))],
                      bounds=((-6.,-1.5),(6.,1.5)))
    xy=torch.tensor([(.199999,0.),(.2,0.),(.509999,0.),(.51,0.),(6.,0.)],dtype=torch.double)
    ids=torch.arange(3)[:,None]
    query=bank.query(xy[None].expand(3,-1,-1),ids)
    torch.testing.assert_close(query.height,torch.tensor([[0.,0.,0.,0.,0.],[0.,.02,.02,.055,0.],
                                                        [.07,.05,.05,0.,0.]],dtype=torch.double))
    assert query.valid[:,:4].all()
    assert query.out_of_bounds[:,4].all()
    assert (query.normal[:,:4,2]==1).all()
    assert bank.tread_id(xy[None,:4,0],ids).tolist()==[[0,0,0,0],[0,1,1,2],[0,1,1,2]]


def test_footprint_spans_the_true_riser():
    bank=TreadTerrain([(-.1,0.,0.,0.,0.,.3,.02)],levels=[(0,2)],
                      profiles=[((.2,.02),(.51,.055))])
    corners=torch.tensor([[(.49,-.06),(.50,.06)],[(.49,-.06),(.52,.06)]],dtype=torch.double)
    sample=bank.footprint(corners,torch.zeros(2,dtype=torch.long),.2)
    assert sample.edge.tolist()==[False,True]
    mirrored=bank.to(device="cpu",dtype=torch.float32)
    torch.testing.assert_close(mirrored.footprint(corners.float(),torch.zeros(2,dtype=torch.long),.2).surface.height,
                               sample.surface.height.float())
