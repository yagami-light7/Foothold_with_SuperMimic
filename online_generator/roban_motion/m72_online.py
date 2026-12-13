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


def residual_interval(previous, older, tick, velocity, acceleration, cap):
    """约束 Root 水平偏置 (root - guide) 的速度与加速度，保证与 [-cap, cap] 交集非空。"""
    prev = torch.minimum(torch.maximum(previous, -cap), cap)
    v_lo = torch.maximum(prev-velocity, -cap)
    v_hi = torch.minimum(prev+velocity, cap)
    center = 2*prev-older
    a_lo = torch.maximum(v_lo, center-acceleration)
    a_hi = torch.minimum(v_hi, center+acceleration)
    use_a = (tick > 1)[:, None] & (a_lo <= a_hi)
    return torch.where(use_a, a_lo, v_lo), torch.where(use_a, a_hi, v_hi)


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
        # 列号为固定模型属性。用设备上的零维张量作索引会在逐帧求解时同步主机。
        self.root_z_column = int(self.fk.translate[2])
        # 水平 Root 修正偏置（root_xy - guide_xy）的速度与加速度硬约束，消除 IK 级间切换的水平瞬移。
        self.xy_limit = .25*.02
        self.xy_accel_limit = 8.*.02**2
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

    def _motion_target(self, foot, p, r, posture, previous, older, old_target, older_target, tick, reach, terrain_ids,
                       root_cap=None):
        if not self.continuous:
            return super()._motion_target(foot, p, r, posture, previous, older, old_target, older_target,
                                          tick, reach, terrain_ids)
        xyz = self.fk.translate
        xy, z = xyz[:2], self.root_z_column
        cap_xy, cap_z = self.solver.local_limits[:2], self.solver.local_limits[2]
        lo_z, hi_z = z_interval(previous[:, z], older[:, z], tick, self.root.z_limit, self.root.accel_limit)
        # 先与原局部修正盒取交集；在保证时间连续区间非空的前提下，不允许局部 IK 将 Root Z 推高到规划上界 cap 之上。
        lo_z, hi_z = torch.maximum(lo_z, p[:, 2]-cap_z), torch.minimum(hi_z, p[:, 2]+cap_z)
        if root_cap is not None:
            observe_cap = getattr(self, "observe_root_cap", None)
            if observe_cap is not None:
                observe_cap((lo_z-root_cap).clamp_min(0.))
            hi_z = torch.minimum(hi_z, torch.maximum(root_cap, lo_z))
        lo_d, hi_d = residual_interval(previous[:, xy]-old_target[:, xy], older[:, xy]-older_target[:, xy],
                                       tick, self.xy_limit, self.xy_accel_limit, cap_xy)
        lo = torch.cat((p[:, :2]+lo_d, lo_z[:, None]), -1)
        hi = torch.cat((p[:, :2]+hi_d, hi_z[:, None]), -1)
        root = torch.minimum(torch.maximum(p, lo), hi)
        posture = posture.clone()
        posture[:, xyz] = root
        target = super()._motion_target(foot, root, r, posture, previous, older, old_target, older_target,
                                        tick, reach, terrain_ids)
        return ContinuousTerrainTarget(*(getattr(target, key) for key in target.__dataclass_fields__),
                                       torch.stack((lo, hi), -1))

    def _swept(self, previous, current, terrain_ids):
        if self.sweep_graph is None:
            return super()._swept(previous, current, terrain_ids)
        return self.sweep_graph(previous, current, terrain_ids)
