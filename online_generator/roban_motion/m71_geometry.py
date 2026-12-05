"""原 MJCF 碰撞体相对于真值地形的保守分离检查。"""

import numpy as np
import torch

from .m311_kinematics import BatchedGeometry, qmul, qrot
from .terrain import AnalyticTerrain, HeightMap


class TerrainGeometry(BatchedGeometry):
    def __init__(self, fk, terrain):
        super().__init__(fk)
        self.terrain = terrain
        # 分离方向位于 XZ，足与竖直立面的横向分离也另外检查。
        self.stair_axes = fk.tensor([-.966, -.866, -.707, -.5, -.259, 0., .259, .5, .707, .866, .966])
        self.stair_vertical = (1-self.stair_axes.square()).sqrt()
        model = fk.model
        active = ((model.geom_contype != 0) | (model.geom_conaffinity != 0)) & (model.geom_bodyid != 0)
        self.max_radius = float(np.abs(model.geom_size[active]).sum(-1).max())
        values = terrain.parameters.detach().cpu().numpy() if isinstance(terrain, AnalyticTerrain) else ()
        treads = [p[5] for p in values if p[5] > 0]
        self.columns = 2+int(2*self.max_radius/min(treads)) if treads else 0
        if isinstance(terrain, HeightMap):
            n = 2+int(2*self.max_radius/terrain.resolution)
            oy, ox = torch.meshgrid(torch.arange(n, device=fk.device), torch.arange(n, device=fk.device), indexing="ij")
            self.map_offsets = torch.stack((ox.flatten(), oy.flatten()), -1)
        if not bool((self.body[self.feet] == fk.feet[:, None]).all()):
            raise ValueError("摆脚验证需要足部碰撞体固定在原足 link 上")

    def feet_clearance(self, sole, quaternion, sides, terrain_id):
        geom = self.feet[sides]
        q = quaternion[:, None, :]
        offsets = self.position[geom]-self.fk.sole_offset[sides, None]
        p = sole[:, None, :]+qrot(q, offsets)
        q = qmul(q, self.quat[geom])
        basis = qrot(q[..., None, :], self.fk.eye[None, None])
        clearance = self._ground(p, basis, self.size[geom], self.kind[geom], terrain_id)
        return clearance.amin(-1)

    def clearance(self, pose, terrain_id=None):
        if terrain_id is None:
            return super().clearance(pose)
        p, basis = self.geom_pose(pose)
        return self._ground(p, basis, self.size, self.kind, terrain_id), self.self_depth(p, basis)

    def _ground(self, p, basis, size, kind, ids):
        if isinstance(self.terrain, HeightMap) and len(p) > 32:
            # 恒定显存上限，按批切块，全程保留在设备上。
            size = size.expand(*p.shape[:2], 3)
            kind = kind.expand(p.shape[:2])
            return torch.cat([self._map(*args) for args in zip(
                *(x.split(32) for x in (p, basis, size, kind, ids)), strict=True)])
        if isinstance(self.terrain, HeightMap):
            return self._map(p, basis, size, kind, ids)
        return self._analytic(p, basis, size, kind, ids)

    def _analytic(self, p, basis, size, kind, ids):
        t = self.terrain
        x0, y0, z0, dx, dy, run, rise = t.parameters[ids, None].unbind(-1)
        x, y, z = p.unbind(-1)
        normal = torch.stack((-dx, -dy, torch.ones_like(dx)), -1)
        support = self.radius((basis @ normal[..., None]).mT, size, kind).squeeze(-1)
        plane = z-z0-(x-x0)*dx-(y-y0)*dy-support
        if self.columns or t.bounds is not None:
            xy = self.radius(basis[..., :2].mT, size, kind)
            inner, outer = p[..., :2]-xy, p[..., :2]+xy
        if self.columns:
            if hasattr(t,"stair_cells"):
                left,right,stair_z,valid=(a[:,None] for a in t.stair_cells(ids))
            else:
                width = torch.where(run > 0, run, 1.)
                start = ((inner[..., 0]-x0)/width).floor()
                raw = start[..., None]+torch.arange(self.columns, device=p.device)
                level = t.column(raw, ids[:, None, None])
                left = x0[..., None]+raw*width[..., None]
                right = left+width[..., None]
                stair_z = z0[..., None]+level*rise[..., None]
                valid = True
            # 仅判断碰撞体的投影范围内可能相交的踏面体柱。
            covers = valid & (left <= outer[..., 0, None]+1e-12) & (right >= inner[..., 0, None]-1e-12)
            axes = torch.stack((self.stair_axes, torch.zeros_like(self.stair_axes), self.stair_vertical))
            projection = (p @ axes)[..., None, :]
            extent = self.radius((basis @ axes).mT, size, kind)[..., None, :]
            edge = torch.maximum(left[..., None]*self.stair_axes, right[..., None]*self.stair_axes)
            roof = edge+stair_z[..., None]*self.stair_vertical
            distances = ((projection-extent-roof)/self.stair_vertical).amax(-1)
            stair = distances.masked_fill(~covers, torch.inf).amin(-1)
            plane = torch.where(run > 0, stair, plane)
        if t.bounds is not None:
            lo, hi = t.bounds[ids, None].unbind(-2)
            plane = plane.masked_fill(~((inner >= lo) & (outer < hi)).all(-1), -torch.inf)
        return plane

    def _map(self, p, basis, size, kind, ids):
        t = self.terrain
        radius = self.radius(basis[..., :2].mT, size, kind)
        origin = t.origin[ids, None, :]
        lower = (p[..., :2]-radius-origin)/t.resolution
        upper = (p[..., :2]+radius-origin)/t.resolution
        cells = lower.floor().long()[..., None, :]+self.map_offsets
        x, y = cells.unbind(-1)
        (a, b, c, d), inside, valid = t._cell(ids[:, None, None], x, y)
        covers = (cells <= upper[..., None, :]).all(-1)
        corner = origin[..., None, :]+cells*t.resolution
        dx, dy = (b-a)/t.resolution, (c-a)/t.resolution
        # 双线性余项 uv 的上界抬高平面。分离面覆盖整个碰撞体。
        height = a+(d-b-c+a).clamp_min(0.)
        displacement = p[..., None, :2]-corner
        normal = torch.stack((-dx, -dy, torch.ones_like(dx)), -1)
        support = self.radius((basis @ normal.mT).mT, size, kind)
        gap = p[..., 2, None]-height-dx*displacement[..., 0]-dy*displacement[..., 1]-support
        return gap.masked_fill(~(inside & valid), -torch.inf).masked_fill(~covers, torch.inf).amin(-1)
