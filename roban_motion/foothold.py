"""设备端的三维足步及真实 sole 支撑验收。"""

from enum import IntFlag
from typing import NamedTuple

import numpy as np
import torch

from .collision import CollisionDiagnostics
from .m311_kinematics import from_euler, qrot, yaw
from .support_geometry import SupportGeometry
from .terrain import HeightMap


class Footstep(NamedTuple):
    foot: torch.Tensor
    position: torch.Tensor
    orientation: torch.Tensor
    liftoff: torch.Tensor
    touchdown: torch.Tensor


class FootholdIssue(IntFlag):
    OK = 0
    BAD_POSE = 1
    OUT_OF_BOUNDS = 2
    NO_DATA = 4
    EDGE = 8
    SURFACE = 16
    GAP = 32
    PENETRATION = 64


class FootholdResult(NamedTuple):
    step: Footstep
    normal: torch.Tensor
    issue: torch.Tensor
    min_gap: torch.Tensor
    max_gap: torch.Tensor

    @property
    def valid(self):
        return self.issue == FootholdIssue.OK


class Foothold:
    def __init__(self, geometry, terrain, *, clearance=.003, device="cpu", dtype=torch.float64):
        if not np.isfinite(clearance) or not 0 <= clearance <= .005:
            raise ValueError("内部足底余量须在 0 至 5 mm")
        polygons = geometry.local_polygons
        count = max(map(len, polygons))
        vertices = [np.vstack((p, np.repeat(p[-1:], count-len(p), axis=0))) for p in polygons]
        self.local = torch.as_tensor(np.stack(vertices), dtype=dtype, device=device)
        span = max(np.linalg.norm(p[:, None]-p, axis=-1).max() for p in polygons)
        self.span = float(span)
        self.terrain = terrain.to(device=device, dtype=dtype)
        self.clearance = clearance
        self._tile_rows = None
        if isinstance(terrain, HeightMap):
            # 限制分离轴中间张量大小，按扁平候选块处理，地形仍跨环境一起查询。
            cells = (int(self.span/terrain.resolution)+3)**2
            self._tile_rows = max(1, 2**21//(cells*(count+2)))

    @classmethod
    def from_generator(cls, generator, terrain):
        fk = generator.fk
        cpu = generator.cpu_solver
        geometry = SupportGeometry.from_collision(CollisionDiagnostics(fk.robot), cpu.raw.sole_offset)
        return cls(geometry, terrain, clearance=generator.gait.clearance, device=fk.device, dtype=fk.dtype)

    def corners(self, step):
        local = self.local[step.foot.clamp(0, 1)]
        return qrot(step.orientation[..., None, :], local)+step.position[..., None, :]

    def footprint(self, step, terrain_id):
        """查询足底覆盖格的坐标、高程、法线、有效性与覆盖掩码。"""
        return self.terrain.footprint(self.corners(step)[..., :2], terrain_id, self.span)

    def adapt(self, planar, terrain_id, *, preserve=None):
        sample = self.terrain.query(planar.position[..., :2], terrain_id)
        heading = yaw(planar.orientation)
        nx, ny, nz = sample.normal.unbind(-1)
        x = nx*heading.cos()+ny*heading.sin()
        y = -nx*heading.sin()+ny*heading.cos()
        pitch = torch.atan2(x, nz)
        roll = torch.atan2(-y, torch.hypot(x, nz))
        quat = from_euler(torch.stack((heading, pitch, roll), -1))
        quat *= torch.where((quat*planar.orientation).sum(-1, keepdim=True) < 0., -1., 1.)
        horizontal = (nx == 0.) & (ny == 0.) & sample.valid & (planar.orientation[..., 1:3] == 0.).all(-1)
        orientation = torch.where(horizontal[..., None], planar.orientation, quat)
        position = torch.cat((planar.position[..., :2], (sample.height+self.clearance)[..., None]), -1)
        if preserve is not None:
            position = torch.where(preserve[..., None], planar.position, position)
            orientation = torch.where(preserve[..., None], planar.orientation, orientation)
        step = planar._replace(position=position, orientation=orientation)
        result = self.check(step, terrain_id)
        bad = ~torch.isfinite(planar.position).all(-1) | ~torch.isfinite(planar.orientation).all(-1)
        bad |= (torch.linalg.vector_norm(planar.orientation, dim=-1)-1.).abs() > 1e-5
        return result._replace(issue=result.issue | bad.long()*FootholdIssue.BAD_POSE)

    def check(self, step, terrain_id):
        if self._tile_rows is None or step.foot.numel() <= self._tile_rows:
            return self._check(step, terrain_id)
        shape = step.foot.shape
        columns = tuple(x.reshape(-1, *x.shape[len(shape):]).split(self._tile_rows) for x in step)
        ids = terrain_id.expand(shape).reshape(-1).split(self._tile_rows)
        checked = [self._check(Footstep(*parts), terrain) for terrain, *parts in zip(ids, *columns, strict=True)]
        fields = (torch.cat(values).reshape(*shape, *values[0].shape[1:])
                  for values in zip(*(p[1:] for p in checked), strict=True))
        return FootholdResult(step, *fields)

    def _check(self, step, terrain_id):
        # 无效输入用安全替身采样，返回值仍保存调用者提供的原始位姿。
        p, q = step.position, step.orientation
        pose_ok = ((step.foot == 0) | (step.foot == 1)) & p.isfinite().all(-1) & q.isfinite().all(-1)
        pose_ok &= (torch.linalg.vector_norm(q, dim=-1)-1.).abs() <= 1e-5
        p = torch.where(pose_ok[..., None], p, 0.)
        q = torch.where(pose_ok[..., None], q, q.new_tensor([1., 0., 0., 0.]))
        q = torch.nn.functional.normalize(q, dim=-1)
        sole_normal = qrot(q, q.new_tensor([0., 0., 1.]).expand(*q.shape[:-1], 3))
        center = self.terrain.query(p[..., :2], terrain_id)
        safe = step._replace(position=p, orientation=q)
        patch = self.footprint(safe, terrain_id)
        data = patch.covered & patch.surface.valid
        oob = center.out_of_bounds | (patch.covered & patch.surface.out_of_bounds).any(-1)
        no_data = (~center.valid & ~center.out_of_bounds) | (
            patch.covered & ~patch.surface.valid & ~patch.surface.out_of_bounds).any(-1)
        tilts = (patch.surface.normal*sole_normal[..., None, :]).sum(-1)
        surface_ok = ((center.normal*sole_normal).sum(-1) >= .9994) & (sole_normal[..., 2] >= .81915)
        surface_ok &= (~data | (tilts >= .9994)).all(-1)
        plane_z = p[..., 2, None] - (
            (patch.xy-p[..., None, :2])*sole_normal[..., None, :2]).sum(-1)/sole_normal[..., 2, None].clamp_min(1e-6)
        gaps = plane_z-patch.surface.height
        low = torch.minimum(gaps.masked_fill(~data, torch.inf).amin(-1), p[..., 2]-center.height)
        high = torch.maximum(gaps.masked_fill(~data, -torch.inf).amax(-1), p[..., 2]-center.height)
        complete = pose_ok & ~oob & ~no_data
        issue = (~pose_ok).long()*FootholdIssue.BAD_POSE
        issue |= (pose_ok & oob).long()*FootholdIssue.OUT_OF_BOUNDS
        issue |= (pose_ok & no_data).long()*FootholdIssue.NO_DATA
        issue |= (complete & patch.edge).long()*FootholdIssue.EDGE
        issue |= (complete & ~surface_ok).long()*FootholdIssue.SURFACE
        issue |= (complete & ((high > .005+1e-9) | (high-low > .004+1e-9))).long()*FootholdIssue.GAP
        issue |= (complete & (low < -.001-1e-9)).long()*FootholdIssue.PENETRATION
        return FootholdResult(step, center.normal, issue, torch.where(complete, low, torch.nan),
                              torch.where(complete, high, torch.nan))
