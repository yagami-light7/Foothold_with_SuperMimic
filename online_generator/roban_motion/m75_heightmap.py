"""与实际 Root 位姿对齐的双通道局部高程图。"""

import torch

from supermimic.rotations import yaw_mat


class LocalHeightMap:
    def __init__(self, terrain, spec):
        self.terrain = terrain
        self.spec = dict(spec)
        self.nominal_z = spec["nominal_root_z_m"]
        self.clip = spec["height_clip_m"]
        resolution = spec["resolution_m"]
        axes = [torch.linspace(lo, hi, round((hi - lo) / resolution) + 1,
                               device=terrain.parameters.device, dtype=terrain.parameters.dtype)
                for lo, hi in (spec["forward_m"], spec["lateral_m"])]
        self.grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
        self.shape = self.grid.shape[:2]

    def __call__(self, root, rotation, terrain_id):
        # Newton 已减去各环境的地块原点，查询坐标与 Generator 的世界轴一致。
        with torch.profiler.record_function("m75.height_query"):
            heading = yaw_mat(rotation)[..., :2, :2].to(self.grid)
            offsets = self.grid.flatten(0, 1) @ heading.mT
            xy = (offsets + root[:, None, :2]).unflatten(1, self.shape)
            height, valid = self.terrain.height_at(xy, terrain_id[:, None, None])
            relative = height - (root[:, 2, None, None] - self.nominal_z)
            valid = valid & relative.isfinite()
            relative = torch.where(valid, relative.clamp(-self.clip, self.clip) / self.clip, 0.)
            return torch.stack((relative, valid), dim=1).to(root)
