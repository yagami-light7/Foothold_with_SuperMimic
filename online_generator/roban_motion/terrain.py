"""设备驻留的世界 XY 高程查询及足底覆盖检查。"""

from typing import NamedTuple

import torch


class TerrainSample(NamedTuple):
    height: torch.Tensor
    normal: torch.Tensor
    valid: torch.Tensor
    out_of_bounds: torch.Tensor


class FootprintSample(NamedTuple):
    xy: torch.Tensor
    surface: TerrainSample
    covered: torch.Tensor
    edge: torch.Tensor


def _unit_normal(dx, dy):
    return torch.nn.functional.normalize(torch.stack((-dx, -dy, torch.ones_like(dx)), -1), dim=-1)


def _sample(height, normal, inside, valid):
    valid = valid & inside & torch.isfinite(height) & torch.isfinite(normal).all(-1) & (normal[..., 2] > 0)
    return TerrainSample(torch.where(valid, height, 0.), torch.where(valid[..., None], normal, 0.),
                         valid, ~inside)


class AnalyticTerrain:
    """每行参数为 (x0,y0,z0,dz/dx,dz/dy,踏面宽,台阶高)，楼梯沿世界 X。"""

    def __init__(self, parameters, *, bounds=None, levels=None):
        p = parameters if isinstance(parameters, torch.Tensor) else torch.as_tensor(parameters, dtype=torch.float64)
        if p.ndim not in (1, 2) or not p.numel() or p.shape[-1] != 7:
            raise ValueError("解析地形参数须为 [地形,7]")
        if not p.is_floating_point():
            p = p.to(torch.get_default_dtype())
        self.parameters = p.reshape(-1, 7).clone()
        self.bounds = (None if bounds is None else
                       torch.as_tensor(bounds, device=p.device, dtype=p.dtype)
                       .expand(len(self.parameters), 2, 2).clone())
        self.levels = None if levels is None else torch.as_tensor(
            levels, device=p.device, dtype=torch.long).expand(len(self.parameters), 2).clone()
        p = self.parameters
        valid = torch.isfinite(p).all() & (p[:, 5] >= 0).all()
        valid &= ((p[:, 5] == 0) | ((p[:, 3:5] == 0).all(-1) & (p[:, 6] != 0))).all()
        if self.bounds is not None:
            valid &= (~self.bounds.isnan()).all() & (self.bounds[:, 0] < self.bounds[:, 1]).all()
        if self.levels is not None:
            valid &= (self.levels[:, 0] <= self.levels[:, 1]).all()
        if not bool(valid):
            raise ValueError("解析地形需要有限参数与有效边界，楼梯踏面必须水平")

    @classmethod
    def flat(cls, height=0., **kwargs):
        return cls([[0., 0., height, 0., 0., 0., 0.]], **kwargs)

    @classmethod
    def slope(cls, dx, dy, *, origin=(0., 0., 0.), bounds=None):
        return cls([[*origin, dx, dy, 0., 0.]], bounds=bounds)

    @classmethod
    def stairs(cls, tread, rise, *, origin=(0., 0., 0.), bounds=None, levels=None):
        if tread <= 0:
            raise ValueError("踏面宽必须为正")
        return cls([[*origin, 0., 0., tread, rise]], bounds=bounds, levels=levels)

    def to(self, *, device, dtype):
        return type(self)(self.parameters.to(device=device, dtype=dtype),
                          bounds=None if self.bounds is None else self.bounds.to(device=device, dtype=dtype),
                          levels=None if self.levels is None else self.levels.to(device=device))

    @property
    def count(self):
        return len(self.parameters)

    @property
    def legacy_flat(self):
        return self.bounds is None and bool((self.parameters[:, 2:] == 0).all())

    def column(self, col, terrain_id):
        if self.levels is None:
            return col
        lo, hi = self.levels[terrain_id].unbind(-1)
        return torch.maximum(lo, torch.minimum(hi, col))

    def _height(self, xy, terrain_id, parameters):
        x0, y0, z0, dx, dy, tread, rise = parameters.unbind(-1)
        x, y = xy.unbind(-1)
        col = self.column(((x-x0)/torch.where(tread > 0, tread, 1.)).floor(), terrain_id)
        height = z0+torch.where(tread > 0, col*rise, dx*(x-x0)+dy*(y-y0))
        inside = torch.isfinite(xy).all(-1)
        if self.bounds is not None:
            lo, hi = self.bounds[terrain_id].unbind(-2)
            inside &= ((xy >= lo) & (xy < hi)).all(-1)
        return height, inside

    def height_at(self, xy, terrain_id):
        """只查询高程和有效性，密集采样无需计算法向。"""
        height, inside = self._height(xy, terrain_id, self.parameters[terrain_id])
        valid = inside & height.isfinite()
        return torch.where(valid, height, 0.), valid

    def query(self, xy, terrain_id):
        parameters = self.parameters[terrain_id]
        height, inside = self._height(xy, terrain_id, parameters)
        dx, dy = parameters[..., 3], parameters[..., 4]
        return _sample(height, _unit_normal(dx.expand_as(height), dy.expand_as(height)), inside, inside)

    def footprint(self, corners, terrain_id, span):
        ids = terrain_id[..., None]
        surface = self.query(corners, ids)
        x0, _, _, _, _, tread, _ = self.parameters[terrain_id].unbind(-1)
        x = corners[..., 0]
        # 凸足底的 X 极值决定是否跨越阶沿，任何高度的台阶都按突变处理。
        col = self.column(((x-x0[..., None])/torch.where(tread > 0, tread, 1.)[..., None]).floor(), ids)
        edge = (tread > 0) & (col.amax(-1) != col.amin(-1))
        return FootprintSample(corners, surface, torch.ones_like(surface.valid), edge)


class HeightMap:
    """[地形,Y,X] 规则阵列；cell 表示常高格，bilinear 表示格点高程。"""

    def __init__(self, heights, resolution, origin=(0., 0.), *, valid=None, mode="bilinear"):
        heights = torch.as_tensor(heights)
        if not heights.is_floating_point():
            heights = heights.to(torch.get_default_dtype())
        self.heights = heights.unsqueeze(0) if heights.ndim == 2 else heights
        if self.heights.ndim != 3 or not len(self.heights) or mode not in ("cell", "bilinear"):
            raise ValueError("高程图须为 [Y,X] 或 [地形,Y,X]，并指定有效插值模式")
        self.mode = mode
        self.height, self.width = (n-int(mode == "bilinear") for n in self.heights.shape[-2:])
        if min(self.height, self.width) < 1:
            raise ValueError("双线性地图至少需要 2×2 格点，常高地图至少需要 1 格")
        self.origin = torch.as_tensor(origin, device=heights.device, dtype=heights.dtype).expand(self.count, 2).clone()
        self.resolution = float(resolution)
        if not 0 < self.resolution < float("inf") or not bool(self.origin.isfinite().all()):
            raise ValueError("地图原点须有限，分辨率须为正")
        mask = self.heights.isfinite()
        if valid is not None:
            mask &= torch.as_tensor(valid, dtype=torch.bool, device=heights.device).reshape(self.heights.shape)
        self.valid = mask
        self.heights = torch.where(mask, self.heights, 0.)

    @property
    def count(self):
        return len(self.heights)

    legacy_flat = False

    def to(self, *, device, dtype):
        return type(self)(self.heights.to(device=device, dtype=dtype), self.resolution,
                          self.origin.to(device=device, dtype=dtype), valid=self.valid.to(device), mode=self.mode)

    def _cell(self, ids, x, y):
        inside = (x >= 0) & (y >= 0) & (x < self.width) & (y < self.height)
        x, y = x.clamp(0, self.width-1), y.clamp(0, self.height-1)
        h = self.heights[ids, y, x]
        valid = self.valid[ids, y, x]
        if self.mode == "cell":
            return (h,)*4, inside, valid
        return (h, self.heights[ids, y, x+1], self.heights[ids, y+1, x], self.heights[ids, y+1, x+1]), inside, (
            valid & self.valid[ids, y, x+1] & self.valid[ids, y+1, x] & self.valid[ids, y+1, x+1])

    def query(self, xy, terrain_id):
        grid = (xy-self.origin[terrain_id])/self.resolution
        base = grid.floor()
        x, y = base.long().unbind(-1)
        (a, b, c, d), inside, valid = self._cell(terrain_id, x, y)
        u, v = (grid-base).unbind(-1)
        if self.mode == "cell":
            height, dx, dy = a, torch.zeros_like(a), torch.zeros_like(a)
        else:
            height = torch.lerp(torch.lerp(a, b, u), torch.lerp(c, d, u), v)
            dx = torch.lerp(b-a, d-c, v)/self.resolution
            dy = torch.lerp(c-a, d-b, u)/self.resolution
        return _sample(height, _unit_normal(dx, dy), inside & grid.isfinite().all(-1), valid)

    def footprint(self, corners, terrain_id, span):
        # 用分离轴测试找出足底覆盖的每个格，连小于采样间距的缺失格也会被检查。
        origin = self.origin[terrain_id][..., None, :]
        polygon = (corners-origin)/self.resolution
        base = polygon.amin(-2).floor().long()-1
        offset = torch.arange(int(span/self.resolution)+3, device=corners.device)
        oy, ox = torch.meshgrid(offset, offset, indexing="ij")
        cell = base[..., None, :]+torch.stack((ox.flatten(), oy.flatten()), -1)
        center = cell.to(corners.dtype)+.5
        edges = polygon.roll(-1, dims=-2)-polygon
        perpendicular = torch.stack((-edges[..., 1], edges[..., 0]), -1)
        axes = torch.cat((perpendicular, torch.eye(2, device=corners.device, dtype=corners.dtype)
                          .expand(*corners.shape[:-2], 2, 2)), -2)
        proj = polygon @ axes.mT
        halfwidth = axes.abs().sum(-1)*.5
        cell_proj = center @ axes.mT
        covered = ((cell_proj+halfwidth[..., None, :] >= proj.amin(-2)[..., None, :]-1e-8) &
                   (cell_proj-halfwidth[..., None, :] <= proj.amax(-2)[..., None, :]+1e-8)).all(-1)
        x, y = cell.unbind(-1)
        (a, b, c, d), inside, valid = self._cell(terrain_id[..., None], x, y)
        local = corners.new_tensor(((0, 0), (1, 0), (0, 1), (1, 1)))
        xy = (cell[..., None, :]+local)*self.resolution+origin[..., None, :]
        # 对双线性高程，四个格角给出相对于任意足底平面的差值界。
        height = torch.stack((a, b, c, d), -1)
        dx = torch.stack((b-a, b-a, d-c, d-c), -1)/self.resolution
        dy = torch.stack((c-a, d-b, c-a, d-b), -1)/self.resolution
        surface = _sample(height.flatten(-2), _unit_normal(dx, dy).flatten(-3, -2),
                          inside[..., None].expand_as(height).flatten(-2),
                          valid[..., None].expand_as(height).flatten(-2))
        edge = torch.zeros_like(terrain_id, dtype=torch.bool)
        if self.mode == "cell":
            use = covered & inside & valid
            edge = a.masked_fill(~use, -torch.inf).amax(-1)-a.masked_fill(~use, torch.inf).amin(-1) > 1e-8
        return FootprintSample(xy.flatten(-3, -2), surface,
                               covered[..., None].expand_as(height).flatten(-2), edge)
