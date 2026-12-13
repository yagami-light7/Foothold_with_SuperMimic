"""M8.2 在线生成器接入、历史地形快照池、Newton 动态圆柱同步与逐子步接触追踪。"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch

from .foothold import Footstep
from .m311_kinematics import qyaw
from .m312_bench import configuration, local_limits, settings
from .m3_11 import PROJECT
from .m71_foot import Anchors, TerrainFailure, swing_clearance
from .m77_domain import Generator
from .m82_sampler import GaitCommandSpec, GoalFirstSampler, PlannedStep, SamplingStats
from .m82_terrain import (
    AnalyticCylinderTerrain,
    CylinderPool,
    CylinderSnapshot,
    CylinderState,
    CylinderTerrainGeometry,
)


def _patch_fast_self_depth(geom: CylinderTerrainGeometry):
    """复刻 M7.7.1-Perf 无 d884gemm 的自碰撞深度计算，加速在线生成器且保持 0.0 比特级误差。"""
    def _fast_self_depth(p, basis):
        a, b = geom.pairs.unbind(-1)
        pa, pb = p[:, a], p[:, b]
        ba, bb = basis[:, a], basis[:, b]
        delta = pb - pa
        cross = torch.linalg.cross(ba[..., :, None, :], bb[..., None, :, :]).flatten(-3, -2)
        axes = torch.cat((ba, bb, cross, delta[..., None, :]), dim=-2)
        unit = axes / torch.linalg.vector_norm(axes, dim=-1, keepdim=True).clamp_min(1e-12)
        # 显式 3 项逐元素点积，消除小尺寸 FP64 d884gemm
        da = (unit[..., None, :] * ba[..., None, :, :]).sum(-1)
        db = (unit[..., None, :] * bb[..., None, :, :]).sum(-1)
        separation = (unit * delta[..., None, :]).sum(-1).abs()
        separation -= geom.radius(da, geom.size[a], geom.kind[a]) + geom.radius(db, geom.size[b], geom.kind[b])
        usable = torch.linalg.vector_norm(axes, dim=-1) > 1e-9
        return (-torch.where(usable, separation, -torch.inf).amax(-1)).clamp_min(0.0).amax(-1)

    geom.self_depth = _fast_self_depth


class CylinderSwingCache:
    """按 (episode, terrain_version, ref_version, side, lift, land) 缓存摆动净空，圆柱回收或改令自动失效。"""

    def __init__(self, generator, pool: CylinderPool, slots: int = 16):
        n = generator.batch
        p = generator.neutral
        self.pool = pool
        self.meta = generator.envs.new_full((n, slots, 6), -1)
        self.pose = p.new_zeros((n, slots, 14))
        self.extra = p.new_zeros((n, slots))
        self.plateau = torch.zeros_like(self.extra, dtype=torch.bool)
        self.valid = torch.zeros_like(self.plateau)
        self.hits = 0
        self.misses = 0

    def __call__(self, g, ids, side, lift, land, version, start, goal):
        # 键中包含每环境实时 terrain_version，保证任意柱子分配/回收/取消立即触发对应环境缓存失效
        key = torch.stack((g.ring.episode[ids], self.pool.terrain_version[ids], version, side, lift, land), dim=-1)
        pose = torch.cat((*start, *goal), dim=-1)
        slot = (lift // 13).remainder(self.extra.shape[1])
        hit = (self.meta[ids, slot] == key).all(-1) & (self.pose[ids, slot] == pose).all(-1)
        extra, plateau, valid = (x[ids, slot] for x in (self.extra, self.plateau, self.valid))
        missing = (~hit).nonzero(as_tuple=True)[0]
        self.hits += int(hit.sum())
        self.misses += len(missing)
        if len(missing):
            a = Anchors(*(x[missing] for x in start))
            b = Anchors(*(x[missing] for x in goal))
            raw = swing_clearance(g.terrain_geometry, a, b, side[missing], ids[missing], g.gait.height)
            row, col = ids[missing], slot[missing]
            self.meta[row, col] = key[missing]
            self.pose[row, col] = pose[missing]
            for storage, out, new in zip((self.extra, self.plateau, self.valid), (extra, plateau, valid), raw, strict=True):
                storage[row, col] = new
                out[missing] = new
        return extra, plateau, valid


class ProceduralMotionGenerator:
    """将 Goal-first 随机足步与程序化圆柱池无缝接入既有 M7.7 Generator（不改动 Hybrid IK 算法）。"""

    def __init__(
        self,
        cpu,
        num_envs: int,
        cfg: dict[str, Any],
        device: str | torch.device = "cuda",
        *,
        use_cuda_graphs: bool = True,
    ):
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.device = torch.device(device)

        pool_cfg = cfg["cylinder_pool"]
        gen_cfg = cfg["generator"]
        self.pool = CylinderPool(
            self.num_envs,
            capacity=int(pool_cfg["capacity"]),
            cylinder_height=float(pool_cfg["cylinder_height_m"]),
            safety_floor_z=float(pool_cfg["safety_floor_z_m"]),
            parked_z=float(pool_cfg["parked_z_m"]),
            device=self.device,
            dtype=torch.float64,
        )
        self.terrain = AnalyticCylinderTerrain(
            self.pool,
            dense_spec=cfg["dense_heightmap"],
            sparse_spec=cfg["sparse_terrain"],
        )
        self.sampler = GoalFirstSampler(cfg)

        # 复用 feature-online-generator 已验证的 Generator 与原 Hybrid IK 配置
        gcfg = configuration()
        backend = gcfg["ik"]["cuda_backend"] if self.device.type == "cuda" else "torch"
        self.generator = Generator(
            cpu,
            PROJECT / cfg.get("prior", gcfg["prior"]),
            self.num_envs,
            device=self.device,
            terrain=self.terrain,
            terrain_ids=torch.arange(self.num_envs, device=self.device, dtype=torch.long),
            preview_only=True,
            publish_terrain=True,
            settings=settings(gcfg),
            local_limits=local_limits(gcfg),
            backend=backend,
            height_look=int(gen_cfg["height_lookahead"]),
            reach_scale=float(gen_cfg["reach_scale"]),
        )
        # 替换为圆柱精确保守碰撞几何与支持 terrain_version 失效的摆动净空缓存
        cyl_geom = CylinderTerrainGeometry(self.generator.fk, self.terrain)
        _patch_fast_self_depth(cyl_geom)
        self.generator.terrain_geometry = cyl_geom
        self.generator.solver.geometry = cyl_geom
        self.generator.solver.original.geometry = cyl_geom
        self.swing_cache = CylinderSwingCache(self.generator, self.pool)
        self.generator.swing_cache = self.swing_cache
        if not use_cuda_graphs:
            self.generator.solver.fast_stage = self.generator.solver._fixed_stage
            self.generator.sweep_graph = None
            self.generator.forecast_graph = None
            self.generator.preview_graph = None

        # 每个环境的待提交足步队列、可编辑后缀与已提交历史（保留最近 10 步用于精确续接/动态改令）
        self.pending_steps: list[deque[PlannedStep]] = [deque() for _ in range(self.num_envs)]
        self.submitted_steps: list[list[PlannedStep]] = [[] for _ in range(self.num_envs)]
        self.history_steps: list[deque[PlannedStep]] = [deque(maxlen=10) for _ in range(self.num_envs)]
        self.env_specs: list[GaitCommandSpec | None] = [None] * self.num_envs
        self.sampling_stats = SamplingStats()
        self.submission_rejects = 0
        self._step_counter = 0
        self.reset_solver = None

    def _submit_due_for_envs(self, env_ids: torch.Tensor, *, force: bool = True):
        """将已进入 86 帧发布视界的待提交足步分配支撑柱并原子提交给 Generator。"""
        g = self.generator
        env_list = env_ids.tolist()
        if not env_list:
            return
        head_all = g.ring.head[env_ids].tolist()
        ready_envs = []
        ready_batches: list[list[PlannedStep]] = []

        for e, h in zip(env_list, head_all, strict=True):
            q = self.pending_steps[e]
            if not q or q[0].touchdown > h + g.future:
                continue
            # 常规推进按全局 10 步合批对齐补窗节拍，避免异步 Reset 或多步频相位错开导致逐帧全量补窗；
            # 若临近保护窗（<= protect + 1）或 force=True（reset/replan）则立即提交
            if (not force) and (self._step_counter % 10 != 0) and (q[0].liftoff > h + g.protect + 1):
                continue
            batch: list[PlannedStep] = []
            # 所有 touchdown <= head + future 的足步一次性按序分配并提交
            while q and q[0].touchdown <= h + g.future:
                step = q[0]
                if step.liftoff <= h + g.protect:
                    # 过期步直接跳过并计入拒绝
                    q.popleft()
                    self.submission_rejects += 1
                    continue
                batch.append(q.popleft())
            if batch:
                ready_envs.append(e)
                ready_batches.append(batch)

        if not ready_envs:
            return

        # 逐批为新足步分配圆柱，避免同环境一步内槽位竞争
        max_w = max(len(b) for b in ready_batches)
        for k in range(max_w):
            alloc_envs = []
            c_xy, c_z, c_r, c_side, c_lift, c_touch, c_ref = [], [], [], [], [], [], []
            for e, batch in zip(ready_envs, ready_batches, strict=True):
                if k < len(batch):
                    st = batch[k]
                    alloc_envs.append(e)
                    c_xy.append(st.cyl_center_xy)
                    c_z.append(st.cyl_top_z)
                    c_r.append(st.cyl_radius)
                    c_side.append(st.foot)
                    c_lift.append(st.liftoff)
                    c_touch.append(st.touchdown)
                    # 引用期持续到触地后再保留两个步周期（覆盖后续 86 帧 Reference Window 与支撑期）
                    c_ref.append(st.touchdown + 90)
            if alloc_envs:
                e_t = torch.tensor(alloc_envs, device=self.device, dtype=torch.long)
                _, _, ok = self.pool.allocate(
                    e_t,
                    torch.tensor(c_xy, device=self.device, dtype=torch.float64),
                    torch.tensor(c_z, device=self.device, dtype=torch.float64),
                    torch.tensor(c_r, device=self.device, dtype=torch.float64),
                    torch.tensor(c_side, device=self.device, dtype=torch.long),
                    torch.tensor(c_lift, device=self.device, dtype=torch.long),
                    torch.tensor(c_touch, device=self.device, dtype=torch.long),
                    torch.tensor(c_ref, device=self.device, dtype=torch.long),
                    initial_state=CylinderState.PLANNED,
                )
                if not bool(ok.all()):
                    self.submission_rejects += int((~ok).sum())

        # 将已成功提交后缀送入 Generator.submit_footsteps
        n = len(ready_envs)
        e_ids = torch.tensor(ready_envs, device=self.device, dtype=torch.long)
        # 需要同时保留保护窗之后、已提交但尚未进入保护窗的旧后缀（因为 submit_footsteps 是整条后缀原子替换）
        token = g.footstep_token(e_ids)
        earliest = token.earliest_liftoff.tolist()
        latest = token.latest_touchdown.tolist()

        merged: list[list[PlannedStep]] = []
        for idx, (e, new_batch) in enumerate(zip(ready_envs, ready_batches, strict=True)):
            # 保留既有未过保护窗的计划，再追加新步；同时完整记录至 history_steps 供动态改令定位精确锚点
            kept = [s for s in self.submitted_steps[e] if earliest[idx] <= s.liftoff and s.touchdown <= latest[idx]]
            existing_lifts = {s.liftoff for s in kept}
            hist_lifts = {s.liftoff for s in self.history_steps[e]}
            for s in new_batch:
                if s.liftoff >= earliest[idx] and s.touchdown <= latest[idx] and s.liftoff not in existing_lifts:
                    kept.append(s)
                    if s.liftoff not in hist_lifts:
                        self.history_steps[e].append(s)
                        hist_lifts.add(s.liftoff)
            kept.sort(key=lambda s: s.liftoff)
            self.submitted_steps[e] = kept
            merged.append(kept)

        width = max((len(m) for m in merged), default=0)
        if width == 0:
            return
        foot = torch.zeros((n, width), device=self.device, dtype=torch.long)
        pos = torch.zeros((n, width, 3), device=self.device, dtype=torch.float64)
        heading = torch.zeros((n, width), device=self.device, dtype=torch.float64)
        lift = torch.zeros((n, width), device=self.device, dtype=torch.long)
        touch = torch.zeros((n, width), device=self.device, dtype=torch.long)
        present = torch.zeros((n, width), device=self.device, dtype=torch.bool)

        for r, m in enumerate(merged):
            for c, s in enumerate(m):
                foot[r, c] = s.foot
                pos[r, c] = torch.tensor(s.sole_xyz, device=self.device, dtype=torch.float64)
                heading[r, c] = s.yaw
                lift[r, c] = s.liftoff
                touch[r, c] = s.touchdown
                present[r, c] = True

        steps = Footstep(foot, pos, qyaw(heading), lift, touch)
        sub = g.submit_footsteps(e_ids, steps, present, episode=token.episode, version=token.version)
        if bool((~sub.accepted).any()):
            self.submission_rejects += int((~sub.accepted).sum())

    @torch.no_grad()
    def reset_envs(
        self,
        env_ids: torch.Tensor,
        specs: list[GaitCommandSpec | None],
        rng: np.random.Generator,
        *,
        command_switches: dict[int, tuple[int, GaitCommandSpec]] | None = None,
    ) -> list[list[PlannedStep]]:
        """异步复位指定环境的柱池、生成器与三维足步序列，严格不影响其他环境。"""
        if not len(env_ids):
            return []
        # 按生成器默认站姿实际左右足几何中心放置初始支撑柱，保证初始双足完整支撑且留足裕量
        pose0 = self.generator.fk.configuration(self.generator.neutral.reshape(1, -1))
        off = torch.tensor(
            [*self.cfg["robot"]["sole_center_offset_xy_m"], 0.0],
            device=self.device,
            dtype=torch.float64,
        )
        from .m311_kinematics import qrot
        lr_center = (pose0.foot_position[0] + qrot(pose0.foot_orientation[0], off[None].expand(2, 3)))[:, :2]
        lr_batch = lr_center[None].expand(len(env_ids), 2, 2)
        self.pool.reset(
            env_ids,
            start_xy=lr_batch,
            start_z=0.0,
            start_radius=0.135,
            init_ref_until=120,
            two_foot_start=True,
            stance_width=float(self.cfg["robot"]["stance_width_m"]),
        )
        # 稀疏复位复用双柱起点，集中复位沿用原批量，避免生成额外的大尺寸求解图。
        solver = self.reset_solver
        if solver is None or len(env_ids) > 16 or not solver.available(self):
            solver = None
            self.generator.reset(env_ids, terrain_ids=env_ids)

        all_seqs: list[list[PlannedStep]] = []
        for local_i, (e, spec) in enumerate(zip(env_ids.tolist(), specs, strict=True)):
            sw = None if command_switches is None else command_switches.get(local_i)
            # 固定站立只使用初始双柱，零命令下无需人为制造落脚。
            if spec is None:
                seq = []
            else:
                seq, _ = self.sampler.sample_sequence(spec, rng, start_tick=28, stats=self.sampling_stats, command_switch=sw)
            self.pending_steps[e] = deque(seq)
            self.submitted_steps[e] = []
            self.history_steps[e].clear()
            self.env_specs[e] = spec
            all_seqs.append(seq)

        # 首步进入视界的环境仍走真实的地形分配、提交和轨迹生成。
        if solver is not None:
            solver.restore(env_ids, all_seqs)
        self._submit_due_for_envs(env_ids)
        if solver is None:
            self.generator.ensure_future()
        else:
            self.generator.ensure_future(reset_solver=solver)
        return all_seqs

    @torch.no_grad()
    def replan_envs(
        self,
        env_ids: torch.Tensor,
        new_specs: list[GaitCommandSpec],
        rng: np.random.Generator,
    ):
        """运行期合法动态改令：仅取消保护窗后的未承诺柱子与足步，已承诺前缀严格保持不变。"""
        if not len(env_ids):
            return
        g = self.generator
        token = g.footstep_token(env_ids)
        earliest = token.earliest_liftoff
        # 仅释放未承诺的 Planned 柱子
        self.pool.cancel_uncommitted(env_ids, earliest - 1)

        head_all = g.ring.head[env_ids].tolist()
        for idx, (e, spec) in enumerate(zip(env_ids.tolist(), new_specs, strict=True)):
            ear = int(earliest[idx])
            # 从完整已提交历史中找出保护窗前最后一个已承诺落脚，作为精确无跳变续接锚点
            committed = [s for s in self.history_steps[e] if s.liftoff < ear]
            self.history_steps[e] = deque(committed[-10:], maxlen=10)
            self.submitted_steps[e] = []
            if committed and committed[-1].tail_state is not None:
                last = committed[-1]
                tail = last.tail_state
                start_tick = max(ear, last.touchdown + 4)
                mod_spec = GaitCommandSpec(
                    mode=spec.mode,
                    source_category=spec.source_category,
                    step_length=spec.step_length,
                    step_frequency=spec.step_frequency,
                    yaw_rate=spec.yaw_rate,
                    delta_z_range=spec.delta_z_range,
                    foot_yaw_deg=spec.foot_yaw_deg,
                    radius_range=spec.radius_range,
                    num_steps=spec.num_steps,
                    first_foot=tail.next_foot,
                    stop_at_end=False,
                )
                seq, _ = self.sampler.sample_sequence(
                    mod_spec, rng, tail_state=tail, start_tick=start_tick, stats=self.sampling_stats
                )
            else:
                f = g.ring.frames.read(
                    torch.tensor([e], device=self.device),
                    torch.tensor([head_all[idx]], device=self.device),
                )
                rp = f.root_position[0].cpu().numpy()
                start_pose = (np.array([rp[0], rp[1], 0.0]), 0.0)
                mod_spec = GaitCommandSpec(
                    mode=spec.mode,
                    source_category=spec.source_category,
                    step_length=spec.step_length,
                    step_frequency=spec.step_frequency,
                    yaw_rate=spec.yaw_rate,
                    delta_z_range=spec.delta_z_range,
                    foot_yaw_deg=spec.foot_yaw_deg,
                    radius_range=spec.radius_range,
                    num_steps=spec.num_steps,
                    first_foot=0,
                    stop_at_end=False,
                )
                seq, _ = self.sampler.sample_sequence(
                    mod_spec, rng, start_pose=start_pose, start_tick=ear, stats=self.sampling_stats
                )
            self.pending_steps[e] = deque(seq)
            self.env_specs[e] = mod_spec

        self._submit_due_for_envs(env_ids)
        self.generator.ensure_future()

    def _replenish_envs(self, env_ids_list: list[int], rng: np.random.Generator, sample_spec=None):
        """流式无扰动续采：直接在待提交队列末尾按精确尾步状态追加新足步段，不取消任何柱子。"""
        updated = []
        for e in env_ids_list:
            if self.env_specs[e] is not None and self.env_specs[e].stop_at_end:
                continue
            tail_step = self.pending_steps[e][-1] if self.pending_steps[e] else (
                self.history_steps[e][-1] if self.history_steps[e] else None
            )
            if tail_step is None or tail_step.tail_state is None:
                continue
            tail = tail_step.tail_state
            if sample_spec is None:
                spec = self.sampler.sample_random_command(
                    rng, num_steps=8, current_z=tail.last_top_z, stop_at_end=False
                )
            else:
                spec = sample_spec(rng, num_steps=8, current_z=tail.last_top_z)
                if spec is None:
                    continue
            seq, _ = self.sampler.sample_sequence(
                spec, rng, tail_state=tail, start_tick=tail.prev_touchdown + 4, stats=self.sampling_stats
            )
            if seq:
                self.pending_steps[e].extend(seq)
                self.env_specs[e] = spec
                updated.append(e)
        return updated

    @torch.no_grad()
    def step(
        self,
        active_mask: torch.Tensor,
        *,
        actual_contact_slots: torch.Tensor | None = None,
        auto_replenish_rng: np.random.Generator | None = None,
        replenish_spec=None,
        timing=None,
        on_replenished=None,
    ) -> torch.Tensor:
        """推进 1 个 50 Hz 控制步：推进参考指针 → 更新柱子生命周期 → 补发未来足步 → 补窗。"""
        self._step_counter += 1
        g = self.generator
        g.step_training(active_mask, refill=False)
        self.pool.update_lifecycle(
            g.envs,
            g.ring.head,
            protect_frames=g.protect,
            actual_contact_slots=actual_contact_slots,
        )
        # 长时运行模式下，若某环境队列不足 3 步则从尾步精确无缝续采（不取消柱子、不触发多余补窗）
        if auto_replenish_rng is not None:
            need_more = [e for e in g.envs[active_mask].tolist() if len(self.pending_steps[e]) <= 3]
            if need_more:
                from time import perf_counter
                started = perf_counter() if timing is not None else 0.
                updated = self._replenish_envs(need_more, auto_replenish_rng, replenish_spec)
                if updated and on_replenished is not None:
                    on_replenished(updated)
                if timing is not None:
                    timing["goal_first_sampling"] = timing.get("goal_first_sampling", 0.) + perf_counter()-started

        # 分项嵌套在 online_generator 内，仅诊断轮次使用同步计时。
        def stamp(key=None):
            from time import perf_counter
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            now = perf_counter()
            if key:
                timing[key] = timing.get(key, 0.) + now - started
            return now

        if timing is not None:
            started = stamp()
        self._submit_due_for_envs(g.envs[active_mask], force=False)
        if timing is not None:
            started = stamp("submission")
        ready = g.ensure_future()
        if timing is not None:
            started = stamp("ensure")
        # 每 20 步统一将所有活跃环境补满至 head+86，消除异步 Reset 与动态改令造成的补窗相位碎片化
        if self._step_counter % 20 == 0:
            ready = g.ensure_future(minimum=g.future)
            if timing is not None:
                stamp("refill")
        return ready


class TerrainSnapshotPool:
    """不可变历史地形快照池：与 Replay 行对齐，保障柱子复用后的历史查询与跨边界重建一致性。"""

    def __init__(
        self,
        capacity_steps: int,
        num_envs: int,
        cyl_capacity: int,
        *,
        safety_floor_z: float = -2.0,
        dense_spec: dict | None = None,
        sparse_spec: dict | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.T = int(capacity_steps)
        self.B = int(num_envs)
        self.K = int(cyl_capacity)
        self.safety_floor_z = float(safety_floor_z)
        self.dense_spec = dense_spec
        self.sparse_spec = sparse_spec
        self.device = torch.device(device)
        self.dtype = dtype

        s2 = (self.T, self.B)
        s3 = (self.T, self.B, self.K)
        self.episode = torch.full(s2, -1, device=self.device, dtype=torch.long)
        self.terrain_version = torch.full(s2, -1, device=self.device, dtype=torch.long)
        self.reference_version = torch.full(s2, -1, device=self.device, dtype=torch.long)
        self.control_tick = torch.full(s2, -1, device=self.device, dtype=torch.long)

        # 完整支撑柱几何与生命周期状态
        self.center_x = torch.zeros(s3, device=self.device, dtype=dtype)
        self.center_y = torch.zeros(s3, device=self.device, dtype=dtype)
        self.top_z = torch.zeros(s3, device=self.device, dtype=dtype)
        self.bottom_z = torch.zeros(s3, device=self.device, dtype=dtype)
        self.radius = torch.zeros(s3, device=self.device, dtype=dtype)
        self.active = torch.zeros(s3, device=self.device, dtype=torch.bool)
        self.support_id = torch.full(s3, -1, device=self.device, dtype=torch.long)
        self.state = torch.zeros(s3, device=self.device, dtype=torch.long)
        # 当时已知的未来生命周期时序（仅来自规划期已知信息，不泄漏未来真实机器人状态）
        self.known_liftoff = torch.full(s3, -1, device=self.device, dtype=torch.long)
        self.known_touchdown = torch.full(s3, -1, device=self.device, dtype=torch.long)
        self.known_ref_until = torch.full(s3, -1, device=self.device, dtype=torch.long)

        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def record(
        self,
        pool: CylinderPool,
        episode: torch.Tensor,
        reference_version: torch.Tensor,
        control_tick: torch.Tensor,
    ) -> int:
        """在当前 Replay 行写入不可变地形快照并返回行索引。"""
        row = self.ptr
        self.episode[row] = episode
        self.terrain_version[row] = pool.terrain_version
        self.reference_version[row] = reference_version
        self.control_tick[row] = control_tick

        self.center_x[row] = pool.center_x.to(self.dtype)
        self.center_y[row] = pool.center_y.to(self.dtype)
        self.top_z[row] = pool.top_z.to(self.dtype)
        self.bottom_z[row] = pool.bottom_z.to(self.dtype)
        self.radius[row] = pool.radius.to(self.dtype)
        self.active[row] = pool.active
        self.support_id[row] = pool.support_id
        self.state[row] = pool.state
        self.known_liftoff[row] = pool.liftoff
        self.known_touchdown[row] = pool.touchdown
        self.known_ref_until[row] = pool.ref_until

        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        return row

    def terrain_at(self, rows: torch.Tensor, env_ids: torch.Tensor) -> AnalyticCylinderTerrain:
        """从历史快照行重建只读 AnalyticCylinderTerrain（完全不受实时柱池复用影响）。"""
        snap = CylinderSnapshot(
            center_x=self.center_x[rows, env_ids],
            center_y=self.center_y[rows, env_ids],
            top_z=self.top_z[rows, env_ids],
            bottom_z=self.bottom_z[rows, env_ids],
            radius=self.radius[rows, env_ids],
            active=self.active[rows, env_ids],
            support_id=self.support_id[rows, env_ids],
            state=self.state[rows, env_ids],
            terrain_version=self.terrain_version[rows, env_ids],
            safety_floor_z=self.safety_floor_z,
        )
        return AnalyticCylinderTerrain(snap, dense_spec=self.dense_spec, sparse_spec=self.sparse_spec)

    @torch.no_grad()
    def reconstruct_window(
        self,
        start_rows: torch.Tensor,
        env_ids: torch.Tensor,
        horizon: int,
    ) -> tuple[list[AnalyticCylinderTerrain], torch.Tensor, dict[str, int]]:
        """重建跨更新边界的 WM Window (H=4) 或 BPTT Horizon (H=16) 历史地形序列。

        规则：
        - 同一 Episode 且时间连续的窗口内，若步间出现新分配/回收柱（terrain_version 递增），
          检查该变化是否属于“仅追加未来新柱或释放已过 ref_until 的旧柱”（不影响历史局部支撑语义），
          对于支持无泄漏重建的步，返回准确的历史逐帧地形；
        - 若窗口跨越 Episode Reset 或非法改令导致同一 support_id 几何被篡改，显式标记 window_valid=False，
          禁止把非法窗口交给 WM/BPTT。
        """
        b = len(start_rows)
        valid = torch.ones(b, device=self.device, dtype=torch.bool)
        ep0 = self.episode[start_rows, env_ids]
        tick0 = self.control_tick[start_rows, env_ids]
        terrains: list[AnalyticCylinderTerrain] = []

        cross_version_windows = torch.zeros(b, device=self.device, dtype=torch.bool)
        reset_blocked = 0
        tamper_blocked = 0

        for step in range(horizon):
            r = (start_rows + step) % self.T
            ep_t = self.episode[r, env_ids]
            tick_t = self.control_tick[r, env_ids]
            same_ep = (ep_t == ep0) & (tick_t == tick0 + step)
            reset_blocked += int((valid & ~same_ep).sum())
            valid &= same_ep

            tv0 = self.terrain_version[start_rows, env_ids]
            tv_t = self.terrain_version[r, env_ids]
            cross_version_windows |= valid & (tv_t != tv0)

            # 校验：在起始时刻已 Committed/Supporting 的同一 support_id，其 (x, y, top_z, radius) 严禁发生变化
            if step > 0:
                sid0 = self.support_id[start_rows, env_ids]  # [B, K]
                st0 = self.state[start_rows, env_ids]
                locked = (st0 == int(CylinderState.COMMITTED)) | (st0 == int(CylinderState.SUPPORTING))
                sid_t = self.support_id[r, env_ids]  # [B, K]
                match = locked[:, :, None] & (sid0[:, :, None] > 0) & (sid0[:, :, None] == sid_t[:, None, :])
                # 对每个仍存在的锁定柱，核对其几何完全一致
                cx_diff = (self.center_x[start_rows, env_ids][:, :, None] - self.center_x[r, env_ids][:, None, :]).abs()
                cy_diff = (self.center_y[start_rows, env_ids][:, :, None] - self.center_y[r, env_ids][:, None, :]).abs()
                tz_diff = (self.top_z[start_rows, env_ids][:, :, None] - self.top_z[r, env_ids][:, None, :]).abs()
                rd_diff = (self.radius[start_rows, env_ids][:, :, None] - self.radius[r, env_ids][:, None, :]).abs()
                geom_bad = (match & ((cx_diff > 1e-5) | (cy_diff > 1e-5) | (tz_diff > 1e-5) | (rd_diff > 1e-5))).any(dim=(-1, -2))
                tamper_blocked += int((valid & geom_bad).sum())
                valid &= ~geom_bad

            terrains.append(self.terrain_at(r, env_ids))

        info = {
            "total_windows": b,
            "valid_windows": int(valid.sum()),
            "cross_version_valid_windows": int((valid & cross_version_windows).sum()),
            "reset_blocked": reset_blocked,
            "tamper_blocked": tamper_blocked,
        }
        return terrains, valid, info


class NewtonCylinderBridge:
    """将 CylinderPool 的 GPU 张量零拷贝同步至 Newton SolverMuJoCo 碰撞体，并追踪逐子步真实接触。"""

    def __init__(
        self,
        model,
        solver,
        num_envs: int,
        capacity: int,
        *,
        foot_body_names: tuple[str, str] = ("leg_l6_link", "leg_r6_link"),
        top_nz_min: float = 0.85,
        side_nxy_min: float = 0.70,
        force_thresh: float = 10.0,
    ):
        import warp as wp

        self.wp = wp
        self.model = model
        self.solver = solver
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        self.device = torch.device(str(model.device))
        self.top_nz_min = float(top_nz_min)
        self.side_nxy_min = float(side_nxy_min)
        self.force_thresh = float(force_thresh)

        # 建立 Shape ID → (env, kind, slot) 的 GPU 查找表，热路径零正则、零 Python 循环
        labels = list(model.shape_label)
        n_shapes = len(labels)
        self.cyl_shape_idx = torch.full((self.num_envs, self.capacity), -1, device=self.device, dtype=torch.long)
        shape_env = np.full(n_shapes, -1, dtype=np.int64)
        shape_kind = np.zeros(n_shapes, dtype=np.int64)  # 0=其他, 1=支撑柱, 2=安全底面
        shape_slot = np.full(n_shapes, -1, dtype=np.int64)

        import re
        for sid, label in enumerate(labels):
            m_cyl = re.search(r"m82_cyl_(\d+)", label)
            m_env = re.search(r"env_(\d+)|world_(\d+)", label)
            if m_cyl:
                slot = int(m_cyl.group(1))
                env = int(m_env.group(1) or m_env.group(2)) if m_env else int(model.shape_world.numpy()[sid])
                if 0 <= env < self.num_envs and 0 <= slot < self.capacity:
                    self.cyl_shape_idx[env, slot] = sid
                    shape_env[sid] = env
                    shape_kind[sid] = 1
                    shape_slot[sid] = slot
            elif "safety_floor" in label:
                shape_kind[sid] = 2
                shape_env[sid] = int(model.shape_world.numpy()[sid]) if hasattr(model, "shape_world") else -1

        self.shape_env = torch.as_tensor(shape_env, device=self.device, dtype=torch.long)
        self.shape_kind = torch.as_tensor(shape_kind, device=self.device, dtype=torch.long)
        self.shape_slot = torch.as_tensor(shape_slot, device=self.device, dtype=torch.long)
        self.shape_body = wp.to_torch(model.shape_body).long()

        # 建立 Body ID → (env, foot_side) 查找表
        b_labels = list(model.body_label)
        body_env = np.full(len(b_labels), -1, dtype=np.int64)
        body_foot = np.full(len(b_labels), -1, dtype=np.int64)
        b_world = model.body_world.numpy() if hasattr(model, "body_world") else np.zeros(len(b_labels), dtype=np.int64)
        for bid, label in enumerate(b_labels):
            name = label.rsplit("/", 1)[-1]
            if name in foot_body_names:
                m_env = re.search(r"env_(\d+)", label)
                body_env[bid] = int(m_env.group(1)) if m_env else int(b_world[bid])
                body_foot[bid] = foot_body_names.index(name)
        self.body_env = torch.as_tensor(body_env, device=self.device, dtype=torch.long)
        self.body_foot = torch.as_tensor(body_foot, device=self.device, dtype=torch.long)

        # 建立 MJWarp geom 索引映射，用于同步更新 geom_rbound 保证宽相零漏检
        g2s = wp.to_torch(solver.mjc_geom_to_newton_shape)  # [nworld, ngeom]
        self.cyl_mjw_geom = torch.full((self.num_envs, self.capacity), -1, device=self.device, dtype=torch.long)
        g2s_cpu = g2s.cpu().numpy()
        idx_cpu = self.cyl_shape_idx.cpu().numpy()
        for w in range(min(self.num_envs, g2s_cpu.shape[0])):
            inv = {int(s): g for g, s in enumerate(g2s_cpu[w]) if s >= 0}
            for k in range(self.capacity):
                sid = int(idx_cpu[w, k])
                if sid in inv:
                    self.cyl_mjw_geom[w, k] = inv[sid]

        self.dirty_check = False
        self.last_geometry = None
        self.geometry_updates = 0
        self.prev_pos = None
        self.teleport_violations = 0
        self.contacts_buf = model.contacts() if hasattr(model, "contacts") else None

    @torch.no_grad()
    def sync_from_pool(self, pool: CylinderPool, env_origins: torch.Tensor | None = None):
        """将 CylinderPool 的最新几何同步至 Newton GPU 碰撞体，严禁移动接触中圆柱。"""
        from newton import ModelFlags

        wp = self.wp
        valid_map = self.cyl_shape_idx >= 0
        if not self.dirty_check and not bool(valid_map.any()):
            return
        cx = pool.center_x.float()
        cy = pool.center_y.float()
        cz = (0.5 * (pool.top_z + pool.bottom_z)).float()
        rad = pool.radius.float()
        hh = (0.5 * (pool.top_z - pool.bottom_z)).float()

        if env_origins is not None:
            cx = cx + env_origins[:, 0:1].float()
            cy = cy + env_origins[:, 1:2].float()
            cz = cz + env_origins[:, 2:3].float()

        pos = torch.stack((cx, cy, cz), dim=-1)
        if self.dirty_check:
            # 对比 Newton 实际写入的 FP32 几何，包含世界原点、停车高度及尺寸。
            # 生命周期版本变化不一定改变几何，接触中被回退的位置必须在解锁后重试。
            geometry = torch.cat((pos, rad[..., None], hh[..., None]), dim=-1)
            if self.last_geometry is not None and torch.equal(geometry, self.last_geometry):
                return
            if not bool(valid_map.any()):
                return
        if self.prev_pos is not None:
            moved = (pos - self.prev_pos).abs().amax(dim=-1) > 1e-4
            # 严禁将正在真实接触中的圆柱直接 Teleport
            viol = moved & pool.in_contact
            if bool(viol.any()):
                self.teleport_violations += int(viol.sum())
                # 保护性回退被接触圆柱位姿，杜绝虚假接触冲量
                pos = torch.where(viol[..., None], self.prev_pos, pos)
                if self.dirty_check:
                    geometry[..., :3].copy_(pos)
                    if torch.equal(geometry, self.last_geometry):
                        return
        self.prev_pos = pos.clone()

        xf = wp.to_torch(self.model.shape_transform)
        sc = wp.to_torch(self.model.shape_scale)
        sidx = self.cyl_shape_idx[valid_map]
        xf[sidx, 0:3] = pos[valid_map]
        # 水平圆柱固定单位四元数 (0,0,0,1)（Warp xyzw 约定）
        xf[sidx, 3:6] = 0.0
        xf[sidx, 6] = 1.0
        sc[sidx, 0] = rad[valid_map]
        sc[sidx, 1] = hh[valid_map]

        self.solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)

        # 显式同步更新 MJWarp geom_rbound，确保圆柱尺寸变化后宽相碰撞零漏检
        rbound = wp.to_torch(self.solver.mjw_model.geom_rbound)
        m_ok = self.cyl_mjw_geom >= 0
        if bool(m_ok.any()):
            w_idx, k_idx = m_ok.nonzero(as_tuple=True)
            g_idx = self.cyl_mjw_geom[w_idx, k_idx]
            rbound[w_idx, g_idx] = torch.hypot(rad[w_idx, k_idx], hh[w_idx, k_idx])

        if self.dirty_check:
            geometry[..., :3].copy_(pos)
            self.last_geometry = geometry
        self.geometry_updates += 1

    @torch.no_grad()
    def read_contacts(self, state, contacts_obj=None) -> dict[str, torch.Tensor]:
        """纯 GPU 向量化读取当前物理 Substep 的真实接触：区分柱顶、柱侧与安全底面。"""
        wp = self.wp
        c = self.contacts_buf if contacts_obj is None else contacts_obj
        self.solver.update_contacts(c, state)

        return self.reduce_contacts(c)

    def reduce_contacts(self, c):
        """原始接触分类，亦用于审计同一物理子步导出的缓冲。"""
        wp = self.wp
        n = int(wp.to_torch(c.rigid_contact_count).sum())
        top_force = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        side_force = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        floor_force = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        slot_contact = torch.zeros((self.num_envs, self.capacity), device=self.device, dtype=torch.bool)

        if n > 0:
            s0 = wp.to_torch(c.rigid_contact_shape0)[:n].long()
            s1 = wp.to_torch(c.rigid_contact_shape1)[:n].long()
            force = wp.to_torch(c.force)[:n].float()
            normal = wp.to_torch(c.rigid_contact_normal)[:n].float()

            b0 = self.shape_body[s0]
            b1 = self.shape_body[s1]
            # 仅关注机器人（body >= 0）与静态世界地形（body < 0）之间的接触
            is_ground_0 = (b0 < 0) & (b1 >= 0)
            is_ground_1 = (b1 < 0) & (b0 >= 0)
            valid = is_ground_0 | is_ground_1
            if bool(valid.any()):
                g_shape = torch.where(is_ground_0, s0, s1)[valid]
                r_body = torch.where(is_ground_0, b1, b0)[valid]
                f_vec = force[valid, :3]
                n_vec = normal[valid, :3]

                kind = self.shape_kind[g_shape]
                slot = self.shape_slot[g_shape]
                env = self.body_env[r_body]
                foot = self.body_foot[r_body]
                is_foot = (env >= 0) & (env < self.num_envs) & (foot >= 0)

                f_mag = torch.linalg.vector_norm(f_vec, dim=-1)
                fn = (f_vec * n_vec).sum(dim=-1).abs()
                fz = f_vec[:, 2].abs()
                nz = n_vec[:, 2].abs()
                nxy = torch.hypot(n_vec[:, 0], n_vec[:, 1])

                # 标记任意有接触的圆柱槽位（包括非足部接触，确保接触中柱子绝不被移动）
                cyl_hit = (kind == 1) & (slot >= 0) & (self.shape_env[g_shape] >= 0) & (f_mag > 1.0)
                if bool(cyl_hit.any()):
                    slot_contact[self.shape_env[g_shape[cyl_hit]], slot[cyl_hit]] = True

                if bool(is_foot.any()):
                    idx_f = env[is_foot] * 2 + foot[is_foot]
                    k_f = kind[is_foot]
                    is_cyl = k_f == 1
                    is_floor = k_f == 2
                    is_top = is_cyl & (nz[is_foot] >= self.top_nz_min)
                    is_side = is_cyl & (~is_top) & (nxy[is_foot] >= self.side_nxy_min)

                    top_force.view(-1).scatter_add_(0, idx_f, torch.where(is_top, fz[is_foot], torch.zeros_like(fz[is_foot])))
                    side_force.view(-1).scatter_add_(0, idx_f, torch.where(is_side, fn[is_foot], torch.zeros_like(fn[is_foot])))
                    floor_force.view(-1).scatter_add_(0, idx_f, torch.where(is_floor, fz[is_foot], torch.zeros_like(fz[is_foot])))

        return {
            "top_force": top_force,
            "side_force": side_force,
            "floor_force": floor_force,
            "real_contact": top_force > self.force_thresh,
            "side_contact": side_force > self.force_thresh,
            "floor_contact": floor_force > self.force_thresh,
            "slot_contact": slot_contact,
        }


def build_newton_cylinder_scene(num_envs: int, cfg: dict[str, Any]):
    """构造带每环境 K 根动态圆柱与低位安全底面的 Isaac Lab 场景配置。"""
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg
    from supermimic.env import TrackingSceneCfg

    pool_cfg = cfg["cylinder_pool"]
    cap = int(pool_cfg["capacity"])
    max_r = float(pool_cfg["start_platform_radius_m"])
    h = float(pool_cfg["cylinder_height_m"])
    parked = float(pool_cfg["parked_z_m"])
    floor_z = float(pool_cfg["safety_floor_z_m"])

    # 将不同环境按 20 m 间距排开，彻底隔离跨环境碰撞
    scene = TrackingSceneCfg(num_envs=num_envs, env_spacing=20.0, replicate_physics=True)
    scene.ground = None

    # 共享安全底面（使用离线巨型薄板，顶面精确位于 floor_z=-2.0 m，明确区别于合法支撑柱）
    scene.safety_floor = AssetBaseCfg(
        prim_path="/World/safety_floor",
        spawn=sim.CuboidCfg(size=(200.0, 200.0, 0.2), collision_props=sim.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, floor_z - 0.1)),
    )

    # 每环境预分配 K 根水平圆柱碰撞体，初始置于停放区，由 NewtonCylinderBridge 按需 GPU 同步
    for k in range(cap):
        cyl_cfg = AssetBaseCfg(
            prim_path=f"/World/envs/env_.*/m82_cyl_{k}",
            spawn=sim.CylinderCfg(
                radius=max_r,
                height=h,
                axis="Z",
                collision_props=sim.CollisionPropertiesCfg(),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, parked - 0.5 * h)),
        )
        setattr(scene, f"m82_cyl_{k}", cyl_cfg)
    return scene
