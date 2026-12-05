"""不可变的逐级踏面目录，与平地和规则楼梯共用世界坐标。"""

import torch

from .terrain import AnalyticTerrain, FootprintSample


HALF_LENGTH = 6.
HALF_WIDTH = 1.5


def tread_intervals(surface, levels, profile=()):
    x0, _, z0, _, _, run, rise = surface
    if not run:
        return ((-HALF_LENGTH, HALF_LENGTH, z0),)
    lo, hi = levels
    if profile:
        if lo != 0 or hi != len(profile):
            raise ValueError("逐级楼梯的踏面编号须从 0 连续编号")
        edges, tops = zip(*profile, strict=True)
        boundaries = (-HALF_LENGTH, *edges, HALF_LENGTH)
        heights = (z0, *tops)
    else:
        boundaries = (-HALF_LENGTH, *(x0+i*run for i in range(lo+1,hi+1)), HALF_LENGTH)
        heights = tuple(z0+i*rise for i in range(lo,hi+1))
    if any(b<=a for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError("踏面边界必须严格递增且位于地块内")
    return tuple(zip(boundaries[:-1],boundaries[1:],heights,strict=True))


class TreadTerrain(AnalyticTerrain):
    """端点按左闭右开解释。保留原规则查询，逐级地形逐段取真实平台 Z。"""

    def __init__(self, parameters, *, levels, profiles, bounds=None, root_margins=None):
        super().__init__(parameters,levels=levels,bounds=bounds)
        if self.count!=len(profiles):
            raise ValueError("楼梯参数与几何目录数量不同")
        self.profiles=tuple(tuple(tuple(point) for point in profile) for profile in profiles)
        rows=[tread_intervals(p,l,profile) for p,l,profile in zip(self.parameters.tolist(),self.levels.tolist(),
                                                                self.profiles,strict=True)]
        width=max(map(len,rows))
        self._boxes=self.parameters.new_tensor([list(row)+[(HALF_LENGTH,HALF_LENGTH,0.)]*(width-len(row)) for row in rows])
        length=torch.tensor([len(row) for row in rows],device=self.parameters.device)
        self._valid=torch.arange(width,device=self.parameters.device)<length[:,None]
        self._variable=torch.tensor([bool(p) for p in profiles],device=self.parameters.device)
        self.root_margins=self.parameters.new_tensor(root_margins) if root_margins and any(root_margins) else None

    @classmethod
    def from_cases(cls,cases,*,bounds=None):
        return cls([c.surface for c in cases],levels=[c.levels for c in cases],
                   profiles=[getattr(c,"profile",()) for c in cases],bounds=bounds,
                   root_margins=[c.root_margin for c in cases])

    def to(self, *, device, dtype):
        return type(self)(self.parameters.to(device=device,dtype=dtype),levels=self.levels.to(device=device),
                          profiles=self.profiles,bounds=None if self.bounds is None else self.bounds.to(device=device,dtype=dtype),
                          root_margins=None if self.root_margins is None else self.root_margins.tolist())

    def stair_cells(self, terrain_id):
        return (*self._boxes[terrain_id].unbind(-1),self._valid[terrain_id])

    def tread_id(self,x,terrain_id):
        p=self.parameters[terrain_id]
        origin,run=p[...,0],p[...,5]
        regular=self.column(((x-origin)/torch.where(run>0,run,1.)).floor(),terrain_id).long()
        edge=self._boxes[terrain_id][...,1]
        # 最后一段是离开楼梯的平台。查询族保留延伸平台的原语义，边界由 bounds 处理。
        n=self._valid[terrain_id].sum(-1)-1
        variable=torch.minimum((x[...,None]>=edge).sum(-1),n)
        return torch.where(self._variable[terrain_id],variable,regular)

    def _height(self,xy,terrain_id,parameters):
        original,inside=super()._height(xy,terrain_id,parameters)
        x=xy[...,0]
        index=self.tread_id(x,terrain_id)-self.levels[terrain_id,0]
        height=self._boxes[terrain_id.expand(x.shape),index.clamp(0,self._boxes.shape[1]-1),2]
        return torch.where(self._variable[terrain_id],height,original),inside

    def footprint(self,corners,terrain_id,span):
        ids=terrain_id[...,None]
        surface=self.query(corners,ids)
        col=self.tread_id(corners[...,0],ids)
        edge=(self.parameters[terrain_id,5]>0)&(col.amin(-1)!=col.amax(-1))
        return FootprintSample(corners,surface,torch.ones_like(surface.valid),edge)
