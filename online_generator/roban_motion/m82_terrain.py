"""M8.2 程序化支撑圆柱池、统一解析地形查询及 Dense/Sparse 地形特征接口。"""

from __future__ import annotations

from enum import IntEnum
from math import pi
from typing import NamedTuple

import torch

from .m311_kinematics import qrot, yaw
from .m71_geometry import TerrainGeometry
from .terrain import FootprintSample, TerrainSample


class CylinderState(IntEnum):
    """支撑柱生命周期状态机：Available → Planned → Committed → Supporting → Released。"""

    AVAILABLE = 0
    PLANNED = 1
    COMMITTED = 2
    SUPPORTING = 3
    RELEASED = 4


class CylinderSnapshot(NamedTuple):
    """单时刻不可变支撑柱几何快照，用于历史 Replay 与 BPTT 地形重建。"""

    center_x: torch.Tensor
    center_y: torch.Tensor
    top_z: torch.Tensor
    bottom_z: torch.Tensor
    radius: torch.Tensor
    active: torch.Tensor
    support_id: torch.Tensor
    state: torch.Tensor
    terrain_version: torch.Tensor
    safety_floor_z: float


class HeightQueryResult(NamedTuple):
    """解析高程查询输出。"""

    height: torch.Tensor
    valid: torch.Tensor
    support_id: torch.Tensor
    slot_index: torch.Tensor


class ClearanceQueryResult(NamedTuple):
    """三维圆柱有符号净空查询输出。"""

    clearance: torch.Tensor
    vertical_clearance: torch.Tensor
    valid_above: torch.Tensor
    closest_slot: torch.Tensor


class SupportQueryResult(NamedTuple):
    """支撑面语义分类结果，严格区分柱顶、柱侧、边缘与安全底面。"""

    supported: torch.Tensor
    on_top: torch.Tensor
    on_side: torch.Tensor
    on_edge: torch.Tensor
    on_safety_floor: torch.Tensor
    support_id: torch.Tensor
    clearance: torch.Tensor


class SparseTerrainOutput(NamedTuple):
    """TGI 风格 68 维稀疏地形特征及有效性/接触诊断附加输出。"""

    features: torch.Tensor
    root_grid: torch.Tensor
    root_valid: torch.Tensor
    sole_grid: torch.Tensor
    sole_valid: torch.Tensor
    base_height: torch.Tensor
    base_valid: torch.Tensor
    foot_clearance: torch.Tensor
    unsupported_share: torch.Tensor
    pose_source: str


class CylinderPool:
    """固定容量、可循环复用的 GPU 支撑柱池（每环境 K 根水平圆柱）。"""

    def __init__(
        self,
        num_envs: int,
        capacity: int = 12,
        *,
        cylinder_height: float = 0.40,
        safety_floor_z: float = -2.0,
        parked_z: float = -10.0,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float64,
    ):
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        self.cylinder_height = float(cylinder_height)
        self.safety_floor_z = float(safety_floor_z)
        self.parked_z = float(parked_z)
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (self.num_envs, self.capacity)
        self.center_x = torch.zeros(shape, device=self.device, dtype=dtype)
        self.center_y = torch.zeros(shape, device=self.device, dtype=dtype)
        self.top_z = torch.full(shape, self.parked_z, device=self.device, dtype=dtype)
        self.bottom_z = torch.full(shape, self.parked_z - self.cylinder_height, device=self.device, dtype=dtype)
        self.radius = torch.full(shape, 0.15, device=self.device, dtype=dtype)
        self.active = torch.zeros(shape, device=self.device, dtype=torch.bool)
        self.support_id = torch.full(shape, -1, device=self.device, dtype=torch.long)
        self.slot_version = torch.zeros(shape, device=self.device, dtype=torch.long)
        self.state = torch.full(shape, int(CylinderState.AVAILABLE), device=self.device, dtype=torch.long)
        self.foot_side = torch.full(shape, -1, device=self.device, dtype=torch.long)
        self.liftoff = torch.full(shape, -1, device=self.device, dtype=torch.long)
        self.touchdown = torch.full(shape, -1, device=self.device, dtype=torch.long)
        self.ref_until = torch.full(shape, -1, device=self.device, dtype=torch.long)
        self.in_contact = torch.zeros(shape, device=self.device, dtype=torch.bool)

        self.terrain_version = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.next_support_id = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        # 记录左右足当前所踩支撑柱的 support_id，保证支撑期柱子不可被回收
        self.stance_support_id = torch.full((self.num_envs, 2), -1, device=self.device, dtype=torch.long)
        # 全局版本号，供 SwingCache 等模块 O(1) 检测地形变更并失效缓存
        self.global_version = 0
        # 累计统计：分配、回收、拒绝移动（接触保护）次数
        self.total_allocations = 0
        self.total_recycles = 0
        self.protected_blocks = 0

    def _bump(self, env_ids: torch.Tensor):
        """递增受影响环境的 terrain_version 与全局版本号。"""
        if len(env_ids):
            self.terrain_version[env_ids] += 1
            self.global_version += 1

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor,
        *,
        start_xy: tuple[float, float] | torch.Tensor = (0.0475, 0.0),
        start_z: float | torch.Tensor = 0.0,
        start_radius: float = 0.128,
        init_ref_until: int = 120,
        two_foot_start: bool = False,
        stance_width: float = 0.24,
    ):
        """异步复位指定环境的柱池；two_foot_start=True 时为初始左右足各放一根共面起始柱。"""
        if not len(env_ids):
            return
        self.active[env_ids] = False
        self.state[env_ids] = int(CylinderState.AVAILABLE)
        self.support_id[env_ids] = -1
        self.foot_side[env_ids] = -1
        self.liftoff[env_ids] = -1
        self.touchdown[env_ids] = -1
        self.ref_until[env_ids] = -1
        self.in_contact[env_ids] = False
        self.center_x[env_ids] = 0.0
        self.center_y[env_ids] = 0.0
        self.top_z[env_ids] = self.parked_z
        self.bottom_z[env_ids] = self.parked_z - self.cylinder_height
        self.radius[env_ids] = 0.15

        if torch.is_tensor(start_xy):
            sx = start_xy[:, 0].to(device=self.device, dtype=self.dtype)
            sy = start_xy[:, 1].to(device=self.device, dtype=self.dtype)
        else:
            sx = torch.full((len(env_ids),), float(start_xy[0]), device=self.device, dtype=self.dtype)
            sy = torch.full((len(env_ids),), float(start_xy[1]), device=self.device, dtype=self.dtype)
        if torch.is_tensor(start_z):
            sz = start_z.to(device=self.device, dtype=self.dtype)
        else:
            sz = torch.full((len(env_ids),), float(start_z), device=self.device, dtype=self.dtype)

        if two_foot_start and self.capacity >= 2:
            if torch.is_tensor(start_xy) and start_xy.ndim == 3:
                # 直接接收 [B, 2, 2] 精确左右足中心坐标
                lr_xy = start_xy.to(device=self.device, dtype=self.dtype)
            else:
                half_w = 0.5 * float(stance_width)
                lr_xy = torch.stack(
                    (torch.stack((sx, sy + half_w), dim=-1), torch.stack((sx, sy - half_w), dim=-1)),
                    dim=1,
                )
            for slot in (0, 1):
                sid = self.next_support_id[env_ids].clone()
                self.next_support_id[env_ids] += 1
                self.center_x[env_ids, slot] = lr_xy[:, slot, 0]
                self.center_y[env_ids, slot] = lr_xy[:, slot, 1]
                self.top_z[env_ids, slot] = sz
                self.bottom_z[env_ids, slot] = sz - self.cylinder_height
                self.radius[env_ids, slot] = float(start_radius)
                self.active[env_ids, slot] = True
                self.support_id[env_ids, slot] = sid
                self.state[env_ids, slot] = int(CylinderState.SUPPORTING)
                self.foot_side[env_ids, slot] = slot
                self.liftoff[env_ids, slot] = 0
                self.touchdown[env_ids, slot] = 0
                self.ref_until[env_ids, slot] = int(init_ref_until)
                self.stance_support_id[env_ids, slot] = sid
            self._bump(env_ids)
            self.slot_version[env_ids, 0] = self.terrain_version[env_ids]
            self.slot_version[env_ids, 1] = self.terrain_version[env_ids]
        else:
            sid = self.next_support_id[env_ids].clone()
            self.next_support_id[env_ids] += 1
            self.center_x[env_ids, 0] = sx
            self.center_y[env_ids, 0] = sy
            self.top_z[env_ids, 0] = sz
            self.bottom_z[env_ids, 0] = sz - self.cylinder_height
            self.radius[env_ids, 0] = float(start_radius)
            self.active[env_ids, 0] = True
            self.support_id[env_ids, 0] = sid
            self.state[env_ids, 0] = int(CylinderState.SUPPORTING)
            self.foot_side[env_ids, 0] = -1
            self.liftoff[env_ids, 0] = 0
            self.touchdown[env_ids, 0] = 0
            self.ref_until[env_ids, 0] = int(init_ref_until)
            self.stance_support_id[env_ids, 0] = sid
            self.stance_support_id[env_ids, 1] = sid
            self._bump(env_ids)
            self.slot_version[env_ids, 0] = self.terrain_version[env_ids]

    @torch.no_grad()
    def allocate(
        self,
        env_ids: torch.Tensor,
        center_xy: torch.Tensor,
        top_z: torch.Tensor,
        radius: torch.Tensor,
        foot_side: torch.Tensor,
        liftoff: torch.Tensor,
        touchdown: torch.Tensor,
        ref_until: torch.Tensor,
        *,
        initial_state: CylinderState = CylinderState.PLANNED,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """为指定环境批量分配空槽（仅使用 Available 或 Released 且无接触槽位）。"""
        if not len(env_ids):
            empty = torch.empty(0, device=self.device, dtype=torch.long)
            return empty, empty, torch.empty(0, device=self.device, dtype=torch.bool)

        st = self.state[env_ids]
        free = ((st == int(CylinderState.AVAILABLE)) | (st == int(CylinderState.RELEASED))) & ~self.in_contact[env_ids]
        # 优先选择 Available 槽，其次选择 Released 槽
        prio = torch.where(st == int(CylinderState.AVAILABLE), 2, torch.where(free, 1, 0))
        has_free = free.any(dim=-1)
        slot = prio.argmax(dim=-1)

        ok_rows = has_free.nonzero(as_tuple=True)[0]
        sid_out = torch.full((len(env_ids),), -1, device=self.device, dtype=torch.long)
        if len(ok_rows):
            e = env_ids[ok_rows]
            s = slot[ok_rows]
            sid = self.next_support_id[e].clone()
            self.next_support_id[e] += 1
            was_used = self.slot_version[e, s] > 0
            self.total_recycles += int(was_used.sum())
            self.total_allocations += len(ok_rows)

            tz = top_z[ok_rows].to(device=self.device, dtype=self.dtype)
            self.center_x[e, s] = center_xy[ok_rows, 0].to(device=self.device, dtype=self.dtype)
            self.center_y[e, s] = center_xy[ok_rows, 1].to(device=self.device, dtype=self.dtype)
            self.top_z[e, s] = tz
            self.bottom_z[e, s] = tz - self.cylinder_height
            self.radius[e, s] = radius[ok_rows].to(device=self.device, dtype=self.dtype)
            self.active[e, s] = True
            self.support_id[e, s] = sid
            self.state[e, s] = int(initial_state)
            self.foot_side[e, s] = foot_side[ok_rows].long()
            self.liftoff[e, s] = liftoff[ok_rows].long()
            self.touchdown[e, s] = touchdown[ok_rows].long()
            self.ref_until[e, s] = ref_until[ok_rows].long()
            self._bump(e)
            self.slot_version[e, s] = self.terrain_version[e]
            sid_out[ok_rows] = sid

        return torch.where(has_free, slot, -1), sid_out, has_free

    @torch.no_grad()
    def cancel_uncommitted(self, env_ids: torch.Tensor, after_tick: torch.Tensor):
        """动态改令时仅释放未承诺的 Planned 柱子（Committed/Supporting 严禁移动）。"""
        if not len(env_ids):
            return
        st = self.state[env_ids]
        cancel = (st == int(CylinderState.PLANNED)) & (self.liftoff[env_ids] > after_tick[:, None]) & ~self.in_contact[env_ids]
        changed_env = cancel.any(dim=-1)
        if not bool(changed_env.any()):
            return
        row, col = cancel.nonzero(as_tuple=True)
        e = env_ids[row]
        self.active[e, col] = False
        self.state[e, col] = int(CylinderState.AVAILABLE)
        self.support_id[e, col] = -1
        self.top_z[e, col] = self.parked_z
        self.bottom_z[e, col] = self.parked_z - self.cylinder_height
        self._bump(env_ids[changed_env])

    @torch.no_grad()
    def update_lifecycle(
        self,
        env_ids: torch.Tensor,
        head_tick: torch.Tensor,
        protect_frames: int = 26,
        *,
        actual_contact_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推进柱子生命周期：Planned→Committed→Supporting→Released→Available，返回发生几何回收的环境掩码。"""
        if not len(env_ids):
            return torch.empty(0, device=self.device, dtype=torch.bool)
        if actual_contact_slots is not None:
            self.in_contact[env_ids] = actual_contact_slots.to(device=self.device, dtype=torch.bool)

        head = head_tick[:, None]
        st = self.state[env_ids]
        act = self.active[env_ids]
        sid = self.support_id[env_ids]
        lift = self.liftoff[env_ids]
        touch = self.touchdown[env_ids]
        ref_u = self.ref_until[env_ids]
        contact = self.in_contact[env_ids]

        # 1) Planned → Committed：一旦落入保护窗或已进入摆动，立即锁定为已承诺
        to_commit = act & (st == int(CylinderState.PLANNED)) & (lift <= head + protect_frames)
        st = torch.where(to_commit, int(CylinderState.COMMITTED), st)

        # 2) Committed → Supporting：触地时刻到达，更新对应脚的当前支撑柱 ID
        to_support = act & (st == int(CylinderState.COMMITTED)) & (touch <= head)
        if bool(to_support.any()):
            st = torch.where(to_support, int(CylinderState.SUPPORTING), st)
            for side in (0, 1):
                side_hit = to_support & (self.foot_side[env_ids] == side)
                has_hit = side_hit.any(dim=-1)
                if bool(has_hit.any()):
                    # 取触地最晚的那一根作为当前支撑柱
                    latest_col = torch.where(side_hit, touch, -1).argmax(dim=-1)
                    e_hit = env_ids[has_hit]
                    self.stance_support_id[e_hit, side] = sid[has_hit, latest_col[has_hit]]

        # 3) Supporting → Released：仅当脱离双脚支撑、无真实接触、且超出 Reference Window 引用期时释放
        is_stance = (sid == self.stance_support_id[env_ids, 0:1]) | (sid == self.stance_support_id[env_ids, 1:2])
        want_release = act & (st == int(CylinderState.SUPPORTING)) & ~is_stance & (ref_u < head)
        blocked = want_release & contact
        if bool(blocked.any()):
            self.protected_blocks += int(blocked.sum())
        can_release = want_release & ~contact
        st = torch.where(can_release, int(CylinderState.RELEASED), st)

        # 4) Released → Available：将已释放且无接触的旧柱停放到安全停放区，等待复用
        to_park = (st == int(CylinderState.RELEASED)) & ~contact & act
        changed_env = to_park.any(dim=-1)
        if bool(changed_env.any()):
            r, c = to_park.nonzero(as_tuple=True)
            e = env_ids[r]
            self.active[e, c] = False
            self.support_id[e, c] = -1
            self.top_z[e, c] = self.parked_z
            self.bottom_z[e, c] = self.parked_z - self.cylinder_height
            st = torch.where(to_park, int(CylinderState.AVAILABLE), st)
            self._bump(env_ids[changed_env])

        self.state[env_ids] = st
        return changed_env

    @torch.no_grad()
    def export_snapshot(self, env_ids: torch.Tensor | None = None) -> CylinderSnapshot:
        """导出不可变 GPU 几何快照（完整拷贝，防止后续复用篡改历史地形）。"""
        if env_ids is None:
            return CylinderSnapshot(
                self.center_x.clone(),
                self.center_y.clone(),
                self.top_z.clone(),
                self.bottom_z.clone(),
                self.radius.clone(),
                self.active.clone(),
                self.support_id.clone(),
                self.state.clone(),
                self.terrain_version.clone(),
                self.safety_floor_z,
            )
        return CylinderSnapshot(
            self.center_x[env_ids].clone(),
            self.center_y[env_ids].clone(),
            self.top_z[env_ids].clone(),
            self.bottom_z[env_ids].clone(),
            self.radius[env_ids].clone(),
            self.active[env_ids].clone(),
            self.support_id[env_ids].clone(),
            self.state[env_ids].clone(),
            self.terrain_version[env_ids].clone(),
            self.safety_floor_z,
        )

    def to(self, *, device=None, dtype=None) -> "CylinderPool":
        """供 Foothold 等模块做轻量同设备/同精度视图转换。"""
        dev = self.device if device is None else torch.device(device)
        dt = self.dtype if dtype is None else dtype
        if dev == self.device and dt == self.dtype:
            return self
        out = CylinderPool(
            self.num_envs,
            self.capacity,
            cylinder_height=self.cylinder_height,
            safety_floor_z=self.safety_floor_z,
            parked_z=self.parked_z,
            device=dev,
            dtype=dt,
        )
        for name in ("center_x", "center_y", "top_z", "bottom_z", "radius"):
            getattr(out, name).copy_(getattr(self, name).to(device=dev, dtype=dt))
        for name in (
            "active", "support_id", "slot_version", "state", "foot_side",
            "liftoff", "touchdown", "ref_until", "in_contact",
            "terrain_version", "next_support_id", "stance_support_id",
        ):
            getattr(out, name).copy_(getattr(self, name).to(device=dev))
        out.global_version = self.global_version
        return out


def _rot_mat_to_yaw(rot: torch.Tensor) -> torch.Tensor:
    """支持旋转矩阵 [...,3,3] 或 wxyz 四元数 [...,4] 统一提取航向角 yaw。"""
    if rot.ndim >= 2 and rot.shape[-2:] == (3, 3):
        return torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    if rot.shape[-1] == 4:
        return yaw(rot)
    raise ValueError(f"不支持的姿态表示形状: {tuple(rot.shape)}")


def _rotate_local_xy(local_xy: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """将局部 2D 网格点 [G,2] 按航向角 heading [B] 旋转至世界 XY [B,G,2]。"""
    c = heading.cos()[:, None]
    s = heading.sin()[:, None]
    lx = local_xy[None, :, 0]
    ly = local_xy[None, :, 1]
    return torch.stack((c * lx - s * ly, s * lx + c * ly), dim=-1)


def _apply_3d_pose(local_xyz: torch.Tensor, pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """把局部三维点 [G,3] 按世界位姿 (pos [...,3], rot [...,3,3] 或 [...,4] wxyz) 变换到世界坐标 [...,G,3]。"""
    if rot.ndim >= 2 and rot.shape[-2:] == (3, 3):
        # 显式 3x3 乘加，避免小矩阵 bmm 调度开销并保持精确 Autograd
        w = torch.einsum("...ij,gj->...gi", rot, local_xyz)
        return w + pos[..., None, :]
    if rot.shape[-1] == 4:
        q = rot[..., None, :].expand(*rot.shape[:-1], local_xyz.shape[0], 4)
        v = local_xyz.expand(*rot.shape[:-1], local_xyz.shape[0], 3)
        return qrot(q, v) + pos[..., None, :]
    raise ValueError(f"不支持的三维姿态形状: {tuple(rot.shape)}")


class AnalyticCylinderTerrain:
    """以真实圆柱池/快照为唯一权威几何源的统一解析地形查询接口。

    支持：
    - [B, N, ...] GPU Batch 与每环境独立地形；
    - 兼容现有 Foothold / TerrainMotionGenerator / LocalHeightMap 契约；
    - 提供 M8.3 所需的 Dense 41×31×2 高程图与 TGI 68 维 Sparse 地形特征；
    - 完整保留前向真实几何值，并提供可选 STE 代理梯度。
    """

    legacy_flat = False

    def __init__(
        self,
        source: CylinderPool | CylinderSnapshot,
        *,
        dense_spec: dict | None = None,
        sparse_spec: dict | None = None,
    ):
        self.source = source
        self.dense_spec = dict(dense_spec or {
            "forward_m": [-0.25, 0.55],
            "lateral_m": [-0.30, 0.30],
            "resolution_m": 0.02,
            "nominal_root_z_m": 0.7697,
            "height_clip_m": 0.30,
        })
        self.sparse_spec = dict(sparse_spec or {
            "root_grid_x_m": [-0.25, 0.65],
            "root_grid_nx": 7,
            "root_grid_y_m": [-0.30, 0.30],
            "root_grid_ny": 5,
            "sole_grid_x_m": [-0.055, 0.150],
            "sole_grid_nx": 5,
            "sole_grid_y_m": [-0.040, 0.040],
            "sole_grid_ny": 3,
            "nominal_root_z_m": 0.7697,
            "height_clip_m": 0.30,
            "missing_rel_height_m": -0.30,
            "surrogate_edge_sigma_m": 0.015,
            "surrogate_temp_m": 0.008,
        })
        self._build_grids()

    def _build_grids(self):
        dev = self.device
        dt = self.dtype
        # Dense 41×31 局部高程图网格（沿用 M7.5 规格）
        res = float(self.dense_spec["resolution_m"])
        fx0, fx1 = self.dense_spec["forward_m"]
        ly0, ly1 = self.dense_spec["lateral_m"]
        ax_x = torch.linspace(fx0, fx1, round((fx1 - fx0) / res) + 1, device=dev, dtype=dt)
        ax_y = torch.linspace(ly0, ly1, round((ly1 - ly0) / res) + 1, device=dev, dtype=dt)
        self.dense_grid = torch.stack(torch.meshgrid(ax_x, ax_y, indexing="ij"), dim=-1)
        self.dense_shape = tuple(self.dense_grid.shape[:2])

        # Sparse Root 7×5 网格
        sp = self.sparse_spec
        rx = torch.linspace(sp["root_grid_x_m"][0], sp["root_grid_x_m"][1], int(sp["root_grid_nx"]), device=dev, dtype=dt)
        ry = torch.linspace(sp["root_grid_y_m"][0], sp["root_grid_y_m"][1], int(sp["root_grid_ny"]), device=dev, dtype=dt)
        self.root_grid = torch.stack(torch.meshgrid(rx, ry, indexing="ij"), dim=-1).reshape(-1, 2)

        # Sparse Sole 5×3 网格（按 Roban 真实足底碰撞边界 [-0.055, 0.150] × [-0.040, 0.040] 适配）
        sx = torch.linspace(sp["sole_grid_x_m"][0], sp["sole_grid_x_m"][1], int(sp["sole_grid_nx"]), device=dev, dtype=dt)
        sy = torch.linspace(sp["sole_grid_y_m"][0], sp["sole_grid_y_m"][1], int(sp["sole_grid_ny"]), device=dev, dtype=dt)
        sole_xy = torch.stack(torch.meshgrid(sx, sy, indexing="ij"), dim=-1).reshape(-1, 2)
        self.sole_grid_3d = torch.cat((sole_xy, torch.zeros_like(sole_xy[:, :1])), dim=-1)

    @property
    def device(self) -> torch.device:
        return self.source.center_x.device

    @property
    def dtype(self) -> torch.dtype:
        return self.source.center_x.dtype

    @property
    def count(self) -> int:
        return int(self.source.center_x.shape[0])

    @property
    def safety_floor_z(self) -> float:
        return float(self.source.safety_floor_z)

    def to(self, *, device=None, dtype=None) -> "AnalyticCylinderTerrain":
        dev = self.device if device is None else torch.device(device)
        dt = self.dtype if dtype is None else dtype
        if dev == self.device and dt == self.dtype:
            return self
        if isinstance(self.source, CylinderPool):
            src = self.source.to(device=dev, dtype=dt)
        else:
            src = CylinderSnapshot(
                self.source.center_x.to(device=dev, dtype=dt),
                self.source.center_y.to(device=dev, dtype=dt),
                self.source.top_z.to(device=dev, dtype=dt),
                self.source.bottom_z.to(device=dev, dtype=dt),
                self.source.radius.to(device=dev, dtype=dt),
                self.source.active.to(device=dev),
                self.source.support_id.to(device=dev),
                self.source.state.to(device=dev),
                self.source.terrain_version.to(device=dev),
                self.source.safety_floor_z,
            )
        return AnalyticCylinderTerrain(src, dense_spec=self.dense_spec, sparse_spec=self.sparse_spec)

    def _gather_cylinders(self, env_ids: torch.Tensor | None, batch_size: int):
        """按 env_ids 索引每个样本对应的圆柱集合 [B, K]。"""
        s = self.source
        if env_ids is None:
            if s.center_x.shape[0] != batch_size:
                raise ValueError(f"批量大小 {batch_size} 与柱池环境数 {s.center_x.shape[0]} 不符，请显式传 env_ids")
            return s.center_x, s.center_y, s.top_z, s.bottom_z, s.radius, s.active, s.support_id
        return (
            s.center_x[env_ids],
            s.center_y[env_ids],
            s.top_z[env_ids],
            s.bottom_z[env_ids],
            s.radius[env_ids],
            s.active[env_ids],
            s.support_id[env_ids],
        )

    def query_height(
        self,
        points_xy: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        *,
        surrogate_grad: bool = False,
    ) -> HeightQueryResult:
        """查询任意 [B, ..., 2] 世界 XY 坐标下的最高有效圆柱顶面高程与有效性掩码。"""
        orig_shape = points_xy.shape[:-1]
        if points_xy.ndim < 2 or points_xy.shape[-1] != 2:
            raise ValueError("points_xy 须为 [B, ..., 2]")
        b = orig_shape[0]
        pts = points_xy.reshape(b, -1, 2)
        cx, cy, top_z, _, rad, act, sid = self._gather_cylinders(env_ids, b)
        # 统一到查询点数据类型以支持 FP32/FP64 混合与 Autograd
        dt = pts.dtype
        cx, cy, top_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), rad.to(dt)

        dx = pts[..., 0:1] - cx[:, None, :]
        dy = pts[..., 1:2] - cy[:, None, :]
        d_sq = dx.square() + dy.square()
        r_sq = rad[:, None, :].square()
        inside = act[:, None, :] & (d_sq <= r_sq + 1e-12) & pts.isfinite().all(dim=-1, keepdim=True)

        # 硬前向：仅使用真实有效柱顶高程，空隙处不虚构支撑面
        neg_inf = torch.tensor(-1e9, device=pts.device, dtype=dt)
        masked_z = torch.where(inside, top_z[:, None, :], neg_inf)
        best_z, best_slot = masked_z.max(dim=-1)
        valid = inside.any(dim=-1)
        hard_h = torch.where(valid, best_z, torch.full_like(best_z, self.safety_floor_z))

        if surrogate_grad and pts.requires_grad:
            # STE 代理梯度：前向精确保持 hard_h，仅在反向传播通过光滑径向核传递位置梯度
            sigma = float(self.sparse_spec.get("surrogate_edge_sigma_m", 0.015))
            temp = float(self.sparse_spec.get("surrogate_temp_m", 0.008))
            d_xy = torch.sqrt(d_sq + 1e-12)
            # 径向平滑隶属度，柱外迅速衰减，避免把空隙错误当作物理支撑
            membership = torch.sigmoid((rad[:, None, :] - d_xy) / sigma) * act[:, None, :].to(dt)
            weights = membership * torch.softmax(top_z[:, None, :] / temp, dim=-1)
            w_sum = weights.sum(dim=-1).clamp_min(1e-8)
            floor_w = (1.0 - membership.amax(dim=-1)).clamp(0.0, 1.0)
            soft_h = ((weights * top_z[:, None, :]).sum(dim=-1) + floor_w * self.safety_floor_z) / (w_sum + floor_w)
            height = hard_h + (soft_h - soft_h.detach())
        else:
            height = hard_h

        row = torch.arange(b, device=pts.device)[:, None]
        best_sid = sid[row, best_slot]
        best_sid = torch.where(valid, best_sid, torch.full_like(best_sid, -1))
        best_slot = torch.where(valid, best_slot, torch.full_like(best_slot, -1))
        return HeightQueryResult(
            height.reshape(orig_shape),
            valid.reshape(orig_shape),
            best_sid.reshape(orig_shape),
            best_slot.reshape(orig_shape),
        )

    def query_clearance(
        self,
        points_xyz: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> ClearanceQueryResult:
        """计算三维点到有效支撑柱集合的精确欧氏有符号距离（正=在柱外，负=穿透）。"""
        orig_shape = points_xyz.shape[:-1]
        if points_xyz.ndim < 2 or points_xyz.shape[-1] != 3:
            raise ValueError("points_xyz 须为 [B, ..., 3]")
        b = orig_shape[0]
        pts = points_xyz.reshape(b, -1, 3)
        cx, cy, top_z, bot_z, rad, act, _ = self._gather_cylinders(env_ids, b)
        dt = pts.dtype
        cx, cy, top_z, bot_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), bot_z.to(dt), rad.to(dt)

        dx = pts[..., 0:1] - cx[:, None, :]
        dy = pts[..., 1:2] - cy[:, None, :]
        z = pts[..., 2:3]
        d_sq = dx.square() + dy.square()
        # 避免 d_sq == 0 时 sqrt 反向产生 NaN
        d_xy = torch.sqrt(d_sq + 1e-18)
        dr = d_xy - rad[:, None, :]
        dz = torch.maximum(z - top_z[:, None, :], bot_z[:, None, :] - z)

        outside_sq = dr.clamp_min(0.0).square() + dz.clamp_min(0.0).square()
        outside = torch.where(outside_sq > 0.0, torch.sqrt(outside_sq + 1e-24), torch.zeros_like(outside_sq))
        inside = torch.maximum(dr, dz).clamp_max(0.0)
        sdf = outside + inside

        big = torch.tensor(1e6, device=pts.device, dtype=dt)
        sdf_masked = torch.where(act[:, None, :], sdf, big)
        clearance, closest_slot = sdf_masked.min(dim=-1)
        has_any = act.any(dim=-1, keepdim=True)
        # 若环境无有效圆柱，退化为距安全底面的高度
        floor_clear = z.squeeze(-1) - self.safety_floor_z
        clearance = torch.where(has_any, clearance, floor_clear)

        # 同时计算正上方垂直净空（用于支撑/摆动评估）
        hq = self.query_height(pts[..., :2], env_ids=env_ids)
        vert_clear = z.squeeze(-1) - hq.height
        return ClearanceQueryResult(
            clearance.reshape(orig_shape),
            vert_clear.reshape(orig_shape),
            hq.valid.reshape(orig_shape),
            closest_slot.reshape(orig_shape),
        )

    def query_normal(
        self,
        points_xyz: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算三维点在最近有效圆柱表面上的单位外法向（柱顶 (0,0,1)、柱侧径向、棱边光滑法向）。"""
        orig_shape = points_xyz.shape[:-1]
        b = orig_shape[0]
        pts = points_xyz.reshape(b, -1, 3)
        cx, cy, top_z, bot_z, rad, act, _ = self._gather_cylinders(env_ids, b)
        dt = pts.dtype
        cx, cy, top_z, bot_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), bot_z.to(dt), rad.to(dt)

        cq = self.query_clearance(pts, env_ids=env_ids)
        slot = cq.closest_slot.clamp_min(0)
        row = torch.arange(b, device=pts.device)[:, None]
        scx = cx[row, slot]
        scy = cy[row, slot]
        stz = top_z[row, slot]
        sbz = bot_z[row, slot]
        srad = rad[row, slot]
        sact = act[row, slot]

        dx = pts[..., 0] - scx
        dy = pts[..., 1] - scy
        z = pts[..., 2]
        d_xy = torch.sqrt(dx.square() + dy.square() + 1e-18)
        ux = torch.where(d_xy > 1e-9, dx / d_xy, torch.ones_like(dx))
        uy = torch.where(d_xy > 1e-9, dy / d_xy, torch.zeros_like(dy))

        dr = d_xy - srad
        dz_top = z - stz
        dz_bot = sbz - z

        # 区域判别：1) 顶面正上方或内部最接近顶面；2) 棱边外侧（dr>0 且 dz_top>0）；3) 柱侧壁
        on_rim = (dr > 1e-6) & (dz_top > 1e-6)
        on_top = (~on_rim) & ((dr <= 1e-6) & (dz_top >= dz_bot) | (dz_top >= dr))
        rim_norm = torch.sqrt(dr.clamp_min(0.0).square() + dz_top.clamp_min(0.0).square() + 1e-18)

        nx = torch.where(on_top, torch.zeros_like(ux), torch.where(on_rim, ux * dr.clamp_min(0.0) / rim_norm, ux))
        ny = torch.where(on_top, torch.zeros_like(uy), torch.where(on_rim, uy * dr.clamp_min(0.0) / rim_norm, uy))
        nz = torch.where(on_top, torch.ones_like(ux), torch.where(on_rim, dz_top.clamp_min(0.0) / rim_norm, torch.zeros_like(ux)))

        # 若无有效圆柱则返回安全底面向上法向且 valid=False
        nx = torch.where(sact, nx, torch.zeros_like(nx))
        ny = torch.where(sact, ny, torch.zeros_like(ny))
        nz = torch.where(sact, nz, torch.ones_like(nz))
        normal = torch.stack((nx, ny, nz), dim=-1)
        return normal.reshape(*orig_shape, 3), sact.reshape(orig_shape)

    def query_support(
        self,
        points_xyz: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        *,
        z_tol: float = 0.012,
        edge_band: float = 0.015,
    ) -> SupportQueryResult:
        """判断三维点是否获得有效圆柱支撑，严格区分柱顶、柱侧、边缘与安全底面。"""
        orig_shape = points_xyz.shape[:-1]
        b = orig_shape[0]
        pts = points_xyz.reshape(b, -1, 3)
        cx, cy, top_z, bot_z, rad, act, sid = self._gather_cylinders(env_ids, b)
        dt = pts.dtype
        cx, cy, top_z, bot_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), bot_z.to(dt), rad.to(dt)

        hq = self.query_height(pts[..., :2], env_ids=env_ids)
        cq = self.query_clearance(pts, env_ids=env_ids)

        z = pts[..., 2]
        on_top = hq.valid & ((z - hq.height).abs() <= z_tol)

        # 检查是否靠近任意有效柱的侧壁或顶棱边
        dx = pts[..., 0:1] - cx[:, None, :]
        dy = pts[..., 1:2] - cy[:, None, :]
        d_xy = torch.sqrt(dx.square() + dy.square() + 1e-18)
        r_diff = (d_xy - rad[:, None, :]).abs()
        near_wall = act[:, None, :] & (r_diff <= z_tol) & (z[..., None] >= bot_z[:, None, :]) & (z[..., None] < top_z[:, None, :] - 0.005)
        on_side = near_wall.any(dim=-1) & ~on_top

        near_rim = act[:, None, :] & (r_diff <= edge_band) & ((z[..., None] - top_z[:, None, :]).abs() <= z_tol)
        on_edge = near_rim.any(dim=-1)

        # 安全底面判据：不在任何有效支撑柱上方，且高度接近安全底面
        on_safety_floor = (~hq.valid) & (z <= self.safety_floor_z + 0.05)
        supported = on_top & ~on_safety_floor
        out_sid = torch.where(supported, hq.support_id, torch.full_like(hq.support_id, -1))
        return SupportQueryResult(
            supported.reshape(orig_shape),
            on_top.reshape(orig_shape),
            on_side.reshape(orig_shape),
            on_edge.reshape(orig_shape),
            on_safety_floor.reshape(orig_shape),
            out_sid.reshape(orig_shape),
            cq.clearance.reshape(orig_shape),
        )

    def query_dense_grid(
        self,
        root_state: tuple[torch.Tensor, torch.Tensor] | dict,
        env_ids: torch.Tensor | None = None,
        *,
        surrogate_grad: bool = False,
    ) -> torch.Tensor:
        """生成 M7.5 规格 41×31×2 局部高程图（[B, 2, 41, 31]：相对高程 + 有效掩码）。"""
        root_pos, root_rot = (root_state["root_pos"], root_state["root_rot"]) if isinstance(root_state, dict) else root_state
        b = root_pos.shape[0]
        dt = root_pos.dtype
        heading = _rot_mat_to_yaw(root_rot)
        grid_flat = self.dense_grid.reshape(-1, 2).to(device=root_pos.device, dtype=dt)
        xy = _rotate_local_xy(grid_flat, heading) + root_pos[:, None, :2]
        hq = self.query_height(xy, env_ids=env_ids, surrogate_grad=surrogate_grad)

        nominal_z = float(self.dense_spec["nominal_root_z_m"])
        clip = float(self.dense_spec["height_clip_m"])
        rel = hq.height - (root_pos[:, 2:3] - nominal_z)
        valid = hq.valid & rel.isfinite()
        rel_norm = torch.where(valid, rel.clamp(-clip, clip) / clip, torch.zeros_like(rel))
        out = torch.stack((rel_norm, valid.to(dt)), dim=1)
        return out.unflatten(2, self.dense_shape)

    def query_sparse_grid(
        self,
        root_state: tuple[torch.Tensor, torch.Tensor] | dict,
        foot_poses: tuple[torch.Tensor, torch.Tensor] | dict,
        env_ids: torch.Tensor | None = None,
        *,
        pose_source: str = "actual",
        surrogate_grad: bool = False,
    ) -> SparseTerrainOutput:
        """生成 TGI 风格 68 维稀疏地形特征（Root 7×5=35 + L/R Sole 各 5×3=15 + Base 1 + Foot Clearance 2）。"""
        if pose_source not in ("reference", "actual", "predicted"):
            raise ValueError("pose_source 必须明确标注为 reference / actual / predicted")
        root_pos, root_rot = (root_state["root_pos"], root_state["root_rot"]) if isinstance(root_state, dict) else root_state
        foot_pos, foot_rot = (foot_poses["foot_pos"], foot_poses["foot_rot"]) if isinstance(foot_poses, dict) else foot_poses
        b = root_pos.shape[0]
        dt = root_pos.dtype
        sp = self.sparse_spec
        nominal_z = float(sp["nominal_root_z_m"])
        clip = float(sp["height_clip_m"])
        missing = float(sp["missing_rel_height_m"])

        # 合并 Root(35) + L/R Sole(30) + Base(1) 共 66 个 XY 查询点，单次批量读取柱池消除冗余 Kernel 启动
        heading = _rot_mat_to_yaw(root_rot)
        r_local = self.root_grid.to(device=root_pos.device, dtype=dt)
        r_xy = _rotate_local_xy(r_local, heading) + root_pos[:, None, :2]
        n_root = r_xy.shape[1]

        s_local = self.sole_grid_3d.to(device=foot_pos.device, dtype=dt)
        sole_world = _apply_3d_pose(s_local, foot_pos, foot_rot)  # [B, 2, 15, 3]
        sole_flat = sole_world.reshape(b, -1, 3)
        n_sole_all = sole_flat.shape[1]

        all_xy = torch.cat((r_xy, sole_flat[..., :2], root_pos[:, None, :2]), dim=1)  # [B, 66, 2]
        cx, cy, top_z, bot_z, rad, act, _ = self._gather_cylinders(env_ids, b)
        cx, cy, top_z, bot_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), bot_z.to(dt), rad.to(dt)

        dx = all_xy[..., 0:1] - cx[:, None, :]
        dy = all_xy[..., 1:2] - cy[:, None, :]
        d_sq = dx.square() + dy.square()
        r_sq = rad[:, None, :].square()
        inside = act[:, None, :] & (d_sq <= r_sq + 1e-12) & all_xy.isfinite().all(dim=-1, keepdim=True)

        neg_inf = torch.tensor(-1e9, device=all_xy.device, dtype=dt)
        masked_z = torch.where(inside, top_z[:, None, :], neg_inf)
        best_z, _ = masked_z.max(dim=-1)
        all_valid = inside.any(dim=-1)
        all_h = torch.where(all_valid, best_z, torch.full_like(best_z, self.safety_floor_z))

        if surrogate_grad and all_xy.requires_grad:
            sigma = float(sp.get("surrogate_edge_sigma_m", 0.015))
            temp = float(sp.get("surrogate_temp_m", 0.008))
            d_xy_all = torch.sqrt(d_sq + 1e-12)
            membership = torch.sigmoid((rad[:, None, :] - d_xy_all) / sigma) * act[:, None, :].to(dt)
            weights = membership * torch.softmax(top_z[:, None, :] / temp, dim=-1)
            w_sum = weights.sum(dim=-1).clamp_min(1e-8)
            soft_h = (weights * top_z[:, None, :]).sum(dim=-1) / w_sum
            soft_gate = membership.amax(dim=-1).clamp(0.0, 1.0)
            surrogate_h = soft_gate * soft_h + (1.0 - soft_gate) * self.safety_floor_z
            all_h = all_h + (surrogate_h - surrogate_h.detach())

        # 1) Root Grid (7×5 = 35)
        r_h = all_h[:, :n_root]
        r_v = all_valid[:, :n_root]
        r_rel = r_h - (root_pos[:, 2:3] - nominal_z)
        r_valid = r_v & r_rel.isfinite()
        r_feat = torch.where(r_valid, r_rel.clamp(-clip, clip), torch.full_like(r_rel, missing))

        # 2) Left / Right Sole Grid (各 5×3 = 15)
        s_end = n_root + n_sole_all
        s_h = all_h[:, n_root:s_end].reshape(b, 2, -1)
        s_v = all_valid[:, n_root:s_end].reshape(b, 2, -1)
        s_rel = sole_world[..., 2] - s_h
        s_valid = s_v & s_rel.isfinite()
        s_feat = torch.where(s_valid, s_rel.clamp(-clip, clip), torch.full_like(s_rel, clip))
        unsupported_share = (~s_valid).to(dt).mean(dim=-1)  # [B, 2]

        # 3) Base Height (1)
        base_valid = all_valid[:, s_end]
        base_rel = root_pos[:, 2] - all_h[:, s_end]
        base_h = torch.where(base_valid, (base_rel - nominal_z).clamp(-clip, clip), torch.full_like(base_rel, missing))

        # 4) Foot Clearance (2)：直接复用足底点的 d_sq 计算三维圆柱精确 SDF 净空
        d_xy_s = torch.sqrt(d_sq[:, n_root:s_end] + 1e-18)
        z_s = sole_flat[..., 2:3]
        dr = d_xy_s - rad[:, None, :]
        dz = torch.maximum(z_s - top_z[:, None, :], bot_z[:, None, :] - z_s)
        outside_sq = dr.clamp_min(0.0).square() + dz.clamp_min(0.0).square()
        outside = torch.where(outside_sq > 0.0, torch.sqrt(outside_sq + 1e-24), torch.zeros_like(outside_sq))
        inside_sdf = torch.maximum(dr, dz).clamp_max(0.0)
        sdf = outside + inside_sdf
        big = torch.tensor(1e6, device=all_xy.device, dtype=dt)
        sdf_masked = torch.where(act[:, None, :], sdf, big)
        s_clear = sdf_masked.min(dim=-1).values
        has_any = act.any(dim=-1, keepdim=True)
        floor_clear = z_s.squeeze(-1) - self.safety_floor_z
        s_clear = torch.where(has_any, s_clear, floor_clear)
        foot_clear = s_clear.reshape(b, 2, -1).amin(dim=-1).clamp(-clip, clip)

        features = torch.cat(
            (r_feat, s_feat[:, 0], s_feat[:, 1], base_h[:, None], foot_clear),
            dim=-1,
        )
        return SparseTerrainOutput(
            features=features,
            root_grid=r_feat,
            root_valid=r_valid,
            sole_grid=s_feat,
            sole_valid=s_valid,
            base_height=base_h,
            base_valid=base_valid,
            foot_clearance=foot_clear,
            unsupported_share=unsupported_share,
            pose_source=pose_source,
        )

    # ---- 以下三个方法保持与原 AnalyticTerrain / Foothold / LocalHeightMap 的无缝兼容 ----

    def height_at(self, xy: torch.Tensor, terrain_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """兼容 LocalHeightMap 与旧查询接口：返回 (height, valid)。"""
        ids = terrain_id.expand(xy.shape[:-1])
        flat_xy = xy.reshape(-1, 1, 2)
        flat_ids = ids.reshape(-1)
        hq = self.query_height(flat_xy, env_ids=flat_ids)
        h = torch.where(hq.valid, hq.height, torch.zeros_like(hq.height))
        return h.reshape(xy.shape[:-1]), hq.valid.reshape(xy.shape[:-1])

    def query(self, xy: torch.Tensor, terrain_id: torch.Tensor) -> TerrainSample:
        """兼容 Foothold.adapt / Foothold._check：返回 TerrainSample。"""
        h, valid = self.height_at(xy, terrain_id)
        normal = torch.zeros((*xy.shape[:-1], 3), device=xy.device, dtype=xy.dtype)
        normal[..., 2] = torch.where(valid, 1.0, 0.0)
        # 无支撑柱的空隙记为无数据（valid=False, out_of_bounds=False），与原 Foothold 语义一致
        oob = ~xy.isfinite().all(dim=-1)
        return TerrainSample(h, normal, valid & ~oob, oob)

    def footprint(self, corners: torch.Tensor, terrain_id: torch.Tensor, span: float) -> FootprintSample:
        """精确检查凸足底多边形是否完整落在同一根水平支撑柱顶面且无高柱侵入。"""
        del span
        shape = corners.shape[:-2]
        n_corners = corners.shape[-2]
        ids = terrain_id.expand(shape).reshape(-1)
        c_flat = corners.reshape(-1, n_corners, 2)
        hq = self.query_height(c_flat, env_ids=ids)

        normal = torch.zeros((*shape, n_corners, 3), device=corners.device, dtype=corners.dtype)
        normal[..., 2] = torch.where(hq.valid.reshape(*shape, n_corners), 1.0, 0.0)
        oob = ~corners.isfinite().all(dim=-1)
        valid = hq.valid.reshape(*shape, n_corners) & ~oob
        height = torch.where(valid, hq.height.reshape(*shape, n_corners), torch.zeros_like(hq.height.reshape(*shape, n_corners)))
        surface = TerrainSample(height, normal, valid, oob)

        # 若角点不全落在同一高度（跨柱沿或被相邻高柱侵入），则标记 edge=True
        h_max = height.masked_fill(~valid, -1e9).amax(dim=-1)
        h_min = height.masked_fill(~valid, 1e9).amin(dim=-1)
        height_jump = valid.any(dim=-1) & ((h_max - h_min) > 1e-5)

        # 进一步检查是否有任意高柱的中心落在多边形内（防止小高柱整个藏在角点内部）
        center_xy = c_flat.mean(dim=-2, keepdim=True)
        cx, cy, top_z, _, rad, act, _ = self._gather_cylinders(ids, len(ids))
        dt = c_flat.dtype
        cx, cy, top_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), rad.to(dt)
        foot_h = h_min.reshape(-1, 1)
        # 脚底外接圆半径保守估计 0.12 m，若高柱距足心小于 rad + 0.115 则进一步精确判别
        d_center = torch.hypot(center_xy[..., 0] - cx, center_xy[..., 1] - cy)
        intrude = (act & (top_z > foot_h + 1e-4) & (d_center < rad + 0.112)).any(dim=-1).reshape(shape)
        edge = height_jump | intrude
        return FootprintSample(corners, surface, torch.ones_like(valid), edge)


class CylinderTerrainGeometry(TerrainGeometry):
    """基于真实有限高度圆柱的全身碰撞体精确保守分离检查（覆盖顶面、柱侧壁与顶棱边）。"""

    def __init__(self, fk, terrain: AnalyticCylinderTerrain):
        super().__init__(fk, terrain)
        # 在 (u_r, e_z) 平面取 9 个分离方向（含 0° 纯柱侧水平分离与 90° 纯顶面垂向分离）
        angles = torch.linspace(0.0, 0.5 * pi, 9, device=fk.device, dtype=fk.dtype)
        self.cyl_a = angles.cos()  # [9] 径向分量 >= 0
        self.cyl_b = angles.sin()  # [9] 垂向分量 >= 0

    def _ground(self, p: torch.Tensor, basis: torch.Tensor, size: torch.Tensor, kind: torch.Tensor, ids: torch.Tensor):
        """计算每个机器人碰撞体到当前环境所有有效支撑圆柱的保守分离距离 [B, G]。"""
        t = self.terrain
        cx, cy, top_z, bot_z, rad, act, _ = t._gather_cylinders(ids, len(ids))
        dt = p.dtype
        cx, cy, top_z, bot_z, rad = cx.to(dt), cy.to(dt), top_z.to(dt), bot_z.to(dt), rad.to(dt)

        # p: [B, G, 3], basis: [B, G, 3, 3]
        px = p[..., 0:1]  # [B, G, 1]
        py = p[..., 1:2]
        pz = p[..., 2:3]
        dx = px - cx[:, None, :]  # [B, G, K]
        dy = py - cy[:, None, :]
        d_xy = torch.sqrt(dx.square() + dy.square() + 1e-18)
        ux = torch.where(d_xy > 1e-9, dx / d_xy, torch.ones_like(dx))
        uy = torch.where(d_xy > 1e-9, dy / d_xy, torch.zeros_like(dy))

        # 构造每个 (B, G, K) 在 (u_r, e_z) 平面内的 9 个分离轴，显式点积避免 d884gemm
        # basis 的第 i 行为局部轴 i 在世界系的方向，因此列 basis[..., 0/1/2] 为世界 X/Y/Z 轴在局部系中的投影
        bx = basis[..., 0]  # [B, G, 3]
        by = basis[..., 1]
        bz = basis[..., 2]
        # r_loc: [B, G, K, 3] = ux[..., None] * bx[:, :, None, :] + uy[..., None] * by[:, :, None, :]
        r_loc = ux[..., None] * bx[:, :, None, :] + uy[..., None] * by[:, :, None, :]
        z_loc = bz[:, :, None, :].expand_as(r_loc)

        # 沿 9 个轴的方向向量（在碰撞体局部坐标下）：[B, G, K, 9, 3]
        a = self.cyl_a.to(dt)[None, None, None, :, None]
        b = self.cyl_b.to(dt)[None, None, None, :, None]
        dir_loc = a * r_loc[..., None, :] + b * z_loc[..., None, :]

        # 复用 BatchedGeometry.radius 计算每种几何体沿各轴的支撑半径（向量化无 bmm）
        ax, ay, az = dir_loc.abs().unbind(-1)  # [B, G, K, 9]
        sx, sy, sz = size[..., 0], size[..., 1], size[..., 2]  # [G] 或 [B, G]
        if sx.ndim == 1:
            sx = sx[None, :, None, None]
            sy = sy[None, :, None, None]
            sz = sz[None, :, None, None]
            kd = kind[None, :, None, None]
        else:
            sx = sx[:, :, None, None]
            sy = sy[:, :, None, None]
            sz = sz[:, :, None, None]
            kd = kind[:, :, None, None]

        # MuJoCo 几何类型：2=SPHERE, 3=CAPSULE, 5=CYLINDER, 6=BOX
        box_r = ax * sx + ay * sy + az * sz
        cyl_r = torch.hypot(ax, ay) * sx + az * sy
        cap_r = sx + az * sy
        sph_r = sx.expand_as(ax)
        support = torch.where(kd == 6, box_r, torch.where(kd == 3, cap_r, torch.where(kd == 5, cyl_r, sph_r)))

        # 各轴保守分离距：a*(d_xy - r) + b*(pz - top_z) - support
        dr = (d_xy - rad[:, None, :])[..., None]  # [B, G, K, 1]
        dz_top = (pz - top_z[:, None, :])[..., None]
        sep = self.cyl_a.to(dt) * dr + self.cyl_b.to(dt) * dz_top - support  # [B, G, K, 9]

        # 额外考虑底面下方空间（防止极少数低挂碰撞体从下方判错）
        dz_bot = bot_z[:, None, :] - pz - support[..., -1]
        cyl_clear = torch.maximum(sep.amax(dim=-1), dz_bot)  # [B, G, K]

        # 仅对 active 圆柱取最小分离距离，并同时与安全底面保持分离
        cyl_clear = cyl_clear.masked_fill(~act[:, None, :], 1e6).amin(dim=-1)
        floor_clear = pz.squeeze(-1) - t.safety_floor_z - support[..., 0, -1]
        return torch.minimum(cyl_clear, floor_clear)
