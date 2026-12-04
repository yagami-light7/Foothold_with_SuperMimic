"""在原地形生成器上约束实际 Root 并缓存重复的净空证明。"""

import torch

from .m311_solver import ContinuousTerrainTarget
from .m312_online import FixedIKGraph
from .m313_temporal import BlockGraph
from .m71_foot import Anchors, forecast_tail, swing_clearance
from .m71_online import TerrainMotionGenerator


def z_interval(previous, older, tick, velocity, acceleration):
    center = 2*previous-older
    lo = torch.maximum(previous-velocity, torch.where(tick > 1, center-acceleration, -torch.inf))
    hi = torch.minimum(previous+velocity, torch.where(tick > 1, center+acceleration, torch.inf))
    return lo, hi


class SwingCache:
    """按环境存储有限个足步的净空结果，任何旧键不匹配时按原 161 相位重算。"""

    def __init__(self, generator, slots=12):
        n = generator.batch
        p = generator.neutral
        self.meta = generator.envs.new_full((n, slots, 6), -1)
        self.pose = p.new_zeros((n, slots, 14))
        self.extra = p.new_zeros((n, slots))
        self.plateau = torch.zeros_like(self.extra, dtype=torch.bool)
        self.valid = torch.zeros_like(self.plateau)
        terrain = generator.foothold.terrain
        self.data = tuple(x for key in ("parameters", "bounds", "levels", "heights", "valid", "origin")
                          if (x := getattr(terrain, key, None)) is not None)
        self.stamp = None

    def __call__(self, g, ids, side, lift, land, version, start, goal):
        stamp = (g.gait.height, *(x._version for x in self.data))
        if stamp != self.stamp:
            self.meta.fill_(-1)
            self.stamp = stamp
        key = torch.stack((g.ring.episode[ids], g.terrain_ids[ids], version, side, lift, land), -1)
        p = torch.cat((*start, *goal), -1)
        slot = (lift//13).remainder(self.extra.shape[1])
        hit = (self.meta[ids, slot] == key).all(-1) & (self.pose[ids, slot] == p).all(-1)
        extra, plateau, valid = (x[ids, slot] for x in (self.extra, self.plateau, self.valid))
        missing = (~hit).nonzero().flatten()
        if len(missing):
            a = Anchors(*(x[missing] for x in start))
            b = Anchors(*(x[missing] for x in goal))
            raw = swing_clearance(g.terrain_geometry, a, b, side[missing], key[missing, 1], g.gait.height)
            row, col = ids[missing], slot[missing]
            self.meta[row, col], self.pose[row, col] = key[missing], p[missing]
            for storage, out, new in zip((self.extra, self.plateau, self.valid), (extra, plateau, valid), raw, strict=True):
                storage[row, col], out[missing] = new, new
        return extra, plateau, valid


class RefinedTerrainGenerator(TerrainMotionGenerator):
    """保留原平地入口，在地形路径绑定实际 Root 高度的硬时间约束。"""

    def __init__(self, *args, continuous=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.continuous = continuous
        if self.publish_terrain:
            self.swing_cache = SwingCache(self)
            self.sweep_graph = None
            self.forecast_graph = None
            self.preview_graph = None
            if self.fk.device.type == "cuda":
                self.solver.fast_stage = FixedIKGraph(self.solver, cache_size=12)
                self.sweep_graph = BlockGraph(super()._swept, self.fk.device, limit=12)
                self.forecast_graph = BlockGraph(self._forecast_tail, self.fk.device, limit=10)
                self.preview_graph = BlockGraph(self._preview_state, self.fk.device, limit=2)

    def _forecast_tail(self, cursor, command, toes):
        return forecast_tail(self.gait, cursor, command, toes, self.root.height_look+self.root.look,
                             state_only=True)

    def _preview_state(self, state, command, toes):
        return self.gait.advance_state(state, command, toes)[0]

    def _advance_preview(self, state, command, toes):
        if getattr(self, "preview_graph", None) is None:
            return super()._advance_preview(state, command, toes)
        return self.preview_graph(state, command, toes)

    def _initial_history(self, seed, result):
        # 起始节点也保存已求解状态，覆盖自定义重置姿态触发 IK 修正的情况。
        return result.q if self.continuous else seed

    def _guide_history(self, history):
        if not self.continuous:
            return super()._guide_history(history)
        guide = history.guide.clone()
        # 已发布的根姿态作为高度 QP 的两个因果边界条件。
        guide[:, -2:, 2] = history.solution[:, -2:, self.fk.translate[2]]
        return guide

    def _motion_target(self, foot, p, r, posture, previous, older, old_target, older_target, tick, reach, terrain_ids):
        if not self.continuous:
            return super()._motion_target(foot, p, r, posture, previous, older, old_target, older_target,
                                          tick, reach, terrain_ids)
        z = self.fk.translate[2]
        lo, hi = z_interval(previous[:, z], older[:, z], tick, self.root.z_limit, self.root.accel_limit)
        # 先与原局部修正盒取交集，再为固定 Root 级选取可行的导向高度。
        cap = self.solver.local_limits[2]
        lo, hi = torch.maximum(lo, p[:, 2]-cap), torch.minimum(hi, p[:, 2]+cap)
        root = p.clone()
        root[:, 2] = torch.minimum(torch.maximum(root[:, 2], lo), hi)
        posture = posture.clone()
        posture[:, z] = root[:, 2]
        target = super()._motion_target(foot, root, r, posture, previous, older, old_target, older_target,
                                        tick, reach, terrain_ids)
        return ContinuousTerrainTarget(*(getattr(target, key) for key in target.__dataclass_fields__),
                                       torch.stack((lo, hi), -1))

    def _swept(self, previous, current, terrain_ids):
        if self.sweep_graph is None:
            return super()._swept(previous, current, terrain_ids)
        return self.sweep_graph(previous, current, terrain_ids)
