"""M8.3 Phase 5/8 统一圆柱地形强化学习环境、3 阶段课程、Replay 与独立 Holdout 评估套件。

核心组件：
1. UnifiedCylinderCurriculum：严格按有效真实 Transition 数同步推进的 3 阶段统一课程，确保 A/B/C
   看到完全相同的地形与指令分布，并记录实际采样分布。
2. CylinderTerrainReward：将 M8.2 AnalyticCylinderTerrain 无缝接入原 SuperMimic Reward，
   完整保留原奖励公式、权重与物理含义。
3. CylinderReplayBuffer：在原 ReplayBuffer 基础上扩展真实物理接触标签（contact_t/contact_t1）、
   episode/terrain_version 与不可变历史 TerrainSnapshotPool 行对齐索引。
4. CylinderTrainingEnv：集成 BPTTSafeCylinderPool、ProceduralMotionGenerator、NewtonCylinderBridge、
   CylinderTermination 与 EpisodeSnapshots，支持 A/B/C 公平训练。
5. CylinderHoldoutEvaluator：7 组未参与训练的独立圆柱测试集，与训练环境完全状态隔离，
   输出 M8.3 §11.2 全部 14 项落脚与运动稳定指标。
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from math import cos, sin
from time import perf_counter
from typing import Any

import numpy as np
import torch

from supermimic.buffer import ReplayBuffer
from supermimic.integration.m60_task import EpisodeProvider, EpisodeSnapshots
from supermimic.mdp import flatten_state, normalize_xi, unflatten_state
from supermimic.rotations import quat_to_mat

from .m3_11 import setup as setup_roban
from .m311_kinematics import qrot
from .m313_reference import REWARD_FIELDS, SnapshotPool, StaticBank, WIDTH
from .m313_reward import make_task
from .m72_bridge import TerrainReward
from .m73_runtime import TerrainCache, TerrainSim
from .m82_runtime import (
    NewtonCylinderBridge,
    ProceduralMotionGenerator,
    TerrainSnapshotPool,
    build_newton_cylinder_scene,
)
from .m82_sampler import GaitCommandSpec, GoalFirstSampler
from .m82_terrain import AnalyticCylinderTerrain, CylinderTerrainGeometry
from .m83_terrain_window import (
    BPTTSafeCylinderPool,
    CylinderTermination,
    TerminationReason,
)


# =============================================================================
# 1. 统一 3 阶段课程（严格按有效真实 Transition 数推进，A/B/C 分布严格一致）
# =============================================================================

class UnifiedCylinderCurriculum:
    """按有效真实 Transition 计数同步推进的 3 阶段 Goal-first 圆柱课程学习。"""

    def __init__(self, cfg: dict[str, Any], sampler: GoalFirstSampler):
        self.cfg = cfg
        self.sampler = sampler
        cc = cfg["curriculum_transitions"]
        self.stage_1_end = int(cc["stage_1_end"])
        self.stage_2_end = int(cc["stage_2_end"])
        self.stage = 0 if "stage_0_end" in cc else 1
        self.stage_0_end = int(cc.get("stage_0_end", 0))
        self.stage_cap = 3
        self.actual_counts: Counter = Counter()
        self.actual_params: list[tuple[float, float, float, float]] = []

    def update_stage(self, valid_transitions: int) -> int:
        """按有效真实 Transition 总数更新课程阶段（1→2→3）。"""
        if valid_transitions >= self.stage_2_end:
            self.stage = 3
        elif valid_transitions >= self.stage_1_end:
            self.stage = 2
        elif valid_transitions >= self.stage_0_end:
            self.stage = 1
        else:
            self.stage = 0
        self.stage = min(self.stage, self.stage_cap)
        return self.stage

    def sample_spec(self, rng: np.random.Generator, *, num_steps: int = 10, current_z: float = 0.0) -> GaitCommandSpec | None:
        """按当前课程阶段采样合法 Goal-first 指令并记录真实采样统计。"""
        if self.stage == 0:
            if rng.random() < .5:
                self.actual_counts["s0_standing"] += 1
                return None
            self.actual_counts["s0_start_stop"] += 1
            return GaitCommandSpec("flat_straight", .15, .70, num_steps=2,
                                   radius_range=(.16, .18), first_foot=int(rng.integers(2)), stop_at_end=True)
        if self.stage == 1:
            # Stage 1：等高支撑柱适应（较短步幅、较低步频、宽裕半径）
            mode = "flat_straight"
            step_len = float(rng.uniform(0.15, 0.19))
            step_freq = float(rng.uniform(0.65, 0.82))
            yaw_rate = 0.0
            dz_range = (0.0, 0.0)
            foot_yaw = 0.0
            r_range = (0.150, 0.180)
        elif self.stage == 2:
            # Stage 2：低高度差（±1–2.5 cm），保留 30% 等高样本防遗忘
            modes = ["flat_straight", "flat_straight", "continuous_up", "continuous_down", "alternating_height", "random_height"]
            if current_z > 0.18:
                modes = [m for m in modes if m != "continuous_up"] + ["continuous_down"]
            elif current_z < -0.18:
                modes = [m for m in modes if m != "continuous_down"] + ["continuous_up"]
            mode = str(rng.choice(modes))
            step_len = float(rng.uniform(0.15, 0.22))
            step_freq = float(rng.uniform(0.65, 0.90))
            yaw_rate = float(rng.uniform(-0.08, 0.08)) if mode in ("flat_straight", "random_height") else 0.0
            stage_two_max = float(self.cfg["curriculum_transitions"].get("stage_2_height_m", .025))
            if mode == "continuous_up":
                dz_range = (0.010, stage_two_max)
            elif mode == "continuous_down":
                dz_range = (-stage_two_max, -0.010)
            elif mode in ("alternating_height", "random_height"):
                dz_range = (-stage_two_max, stage_two_max)
            else:
                dz_range = (0.0, 0.0)
            foot_yaw = 4.0 if mode != "flat_straight" else 0.0
            r_range = (0.142, 0.175)
        else:
            # Stage 3：完整 M8.2 可行域（±5 cm、转向、收窄支撑余量、动态改令）
            modes = [
                "flat_straight", "variable_gait", "continuous_up", "continuous_down",
                "alternating_height", "random_height", "turn_left", "turn_right",
            ]
            if current_z > 0.22:
                modes = [m for m in modes if m != "continuous_up"] + ["continuous_down", "continuous_down"]
            elif current_z < -0.22:
                modes = [m for m in modes if m != "continuous_down"] + ["continuous_up", "continuous_up"]
            mode = str(rng.choice(modes))
            step_len = float(rng.uniform(0.15, 0.25))
            step_freq = float(rng.uniform(0.60, 1.00))
            if mode == "turn_left":
                yaw_rate = float(rng.uniform(0.08, 0.15))
            elif mode == "turn_right":
                yaw_rate = float(rng.uniform(-0.15, -0.08))
            elif mode in ("random_height", "variable_gait"):
                yaw_rate = float(rng.uniform(-0.12, 0.12))
            else:
                yaw_rate = 0.0
            if mode == "continuous_up":
                dz_range = (0.015, 0.050)
            elif mode == "continuous_down":
                dz_range = (-0.050, -0.015)
            elif mode in ("alternating_height", "random_height"):
                dz_range = (-0.050, 0.050)
            else:
                dz_range = (0.0, 0.0)
            foot_yaw = 8.0 if mode in ("random_height", "alternating_height", "variable_gait") else 0.0
            r_range = (0.135, 0.175)

        self.actual_counts[f"s{self.stage}_{mode}"] += 1
        self.actual_params.append((step_len, step_freq, max(abs(dz_range[0]), abs(dz_range[1])), 0.5 * (r_range[0] + r_range[1])))
        return GaitCommandSpec(
            mode=mode,
            step_length=step_len,
            step_frequency=step_freq,
            yaw_rate=yaw_rate,
            delta_z_range=dz_range,
            foot_yaw_deg=foot_yaw,
            radius_range=r_range,
            num_steps=num_steps,
            first_foot=int(rng.integers(0, 2)),
            stop_at_end=False,
        )

    def summary(self) -> dict[str, Any]:
        arr = np.asarray(self.actual_params) if self.actual_params else np.zeros((1, 4))
        return {
            "current_stage": self.stage,
            "mode_counts": dict(self.actual_counts),
            "mean_step_length_m": round(float(arr[:, 0].mean()), 4),
            "mean_step_freq_hz": round(float(arr[:, 1].mean()), 4),
            "mean_max_dz_m": round(float(arr[:, 2].mean()), 4),
            "mean_radius_m": round(float(arr[:, 3].mean()), 4),
        }


# =============================================================================
# 2. 圆柱地形 Reward 适配器（完整保留原 SuperMimic Reward 公式与权重）
# =============================================================================

class CylinderTerrainReward(TerrainReward):
    """将 AnalyticCylinderTerrain 绑定至原 SuperMimic Reward，支持按批绑定当前柱池或历史快照。"""

    def __init__(self, generator, task, default_terrain: AnalyticCylinderTerrain):
        super().__init__(generator, task)
        self.terrain = default_terrain
        self._bound_terrain: AnalyticCylinderTerrain | None = None
        self._bound_ids: torch.Tensor | None = None

    @contextmanager
    def bind_terrain(self, terrain_obj: AnalyticCylinderTerrain, env_ids: torch.Tensor | None = None):
        """绑定指定时刻的不可变地形对象（当前柱池或历史快照）供 Reward 计算使用。"""
        old_t, old_i = self._bound_terrain, self._bound_ids
        self._bound_terrain = terrain_obj
        self._bound_ids = env_ids
        try:
            yield
        finally:
            self._bound_terrain = old_t
            self._bound_ids = old_i

    def _active_terrain(self) -> AnalyticCylinderTerrain:
        return self.terrain if self._bound_terrain is None else self._bound_terrain

    def _expand_ids(self, batch_rows: int, device: torch.device) -> torch.Tensor:
        t = self._active_terrain()
        if self._bound_ids is not None:
            base = self._bound_ids
        else:
            base = torch.arange(t.count, device=device, dtype=torch.long)
        if batch_rows == len(base):
            return base
        if batch_rows % len(base) == 0:
            return base.repeat(batch_rows // len(base))
        raise RuntimeError(f"地形批次维度不匹配：请求 {batch_rows}，绑定地形数 {len(base)}")

    def sample(self, xy: torch.Tensor):
        t = self._active_terrain()
        ids = self._expand_ids(xy.shape[0], xy.device)
        if xy.ndim == 3:
            ids = ids[:, None].expand(xy.shape[0], xy.shape[1])
        return t.query(xy, ids)

    def clearance(self, sole: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """使用当前绑定圆柱集合计算双足精确三维净空（保留对 sole 位置的平滑梯度）。"""
        t = self._active_terrain()
        ids = self._expand_ids(sole.shape[0], sole.device)
        # 在 Roban 足底碰撞边界上取 5 点代表足底四角+中心，计算到有效圆柱的精确最小三维 SDF 净空
        pts_local = sole.new_tensor([
            [0.0475, 0.0, 0.0],
            [0.145, 0.038, 0.0],
            [0.145, -0.038, 0.0],
            [-0.050, 0.038, 0.0],
            [-0.050, -0.038, 0.0],
        ])  # [5, 3]
        # [B, 2, 5, 3]
        world = sole[:, :, None, :] + torch.einsum("bfij,gj->bfgi", rotation, pts_local)
        cq = t.query_clearance(world.reshape(sole.shape[0], -1, 3), env_ids=ids)
        return cq.clearance.reshape(sole.shape[0], 2, 5).amin(dim=-1)


# =============================================================================
# 3. 扩展 ReplayBuffer（支持真实接触标签、地形快照行与 Episode 隔离）
# =============================================================================

class CylinderReplayBuffer(ReplayBuffer):
    """与 TerrainSnapshotPool 行对齐的 GPU Replay Buffer，严格记录真实物理接触与地形版本。"""

    def __init__(self, steps: int, num_envs: int, device: str | torch.device):
        super().__init__(steps, num_envs, str(device), action_context=True)
        extra = {
            "contact_t": (2, torch.float32),
            "contact_t1": (2, torch.float32),
            "side_force": (2, torch.float32),
            "floor_force": (2, torch.float32),
            "episode": ((), torch.long),
            "terrain_version": ((), torch.long),
            "snap_row": ((), torch.long),
            "task_category": ((), torch.long),
        }
        for k, (shape, dt) in extra.items():
            self.fields[k] = (shape, dt)
            shp = (steps, num_envs) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)

    def sample_windows(self, B: int, k: int, *, include_frames=False, include_reward=False, return_indices=False):
        batch, (rows, envs) = super().sample_windows(
            B, k, include_frames=include_frames, include_reward=include_reward, return_indices=True
        )
        # 严格禁止跨越 Episode 边界
        ep = self.data["episode"][rows, envs]
        same_ep = (ep[:, 1:] == ep[:, :-1])
        ep_mask = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), same_ep.float()), dim=-1), dim=-1)
        batch["mask"] = batch["mask"] * ep_mask
        valid = batch["mask"].bool()
        for name in ("contact_t", "contact_t1", "side_force", "floor_force"):
            val = self.data[name][rows, envs]
            batch[name] = torch.where(valid[..., None], val, torch.zeros_like(val))
        batch["episode"] = ep[:, 0]
        batch["terrain_version"] = self.data["terrain_version"][rows, envs]
        batch["snap_row"] = self.data["snap_row"][rows, envs]
        batch["env_id"] = envs[:, 0]
        batch["task_category"] = self.data["task_category"][rows, envs]
        if "source_category" in self.data:
            batch["source_category"] = self.data["source_category"][rows, envs]
        for name in ("s1", "a_exec", "xi"):
            val = batch[name]
            batch[name] = torch.where(valid[..., None], val, val[:, :1])
        return (batch, (rows, envs)) if return_indices else batch

    def sample_starts(self, B: int, hist: int, *, return_indices=False):
        start, history, (row, env, hrows) = super().sample_starts(B, hist, return_indices=True)
        start["contact_t"] = self.data["contact_t"][row, env]
        start["episode"] = self.data["episode"][row, env]
        start["terrain_version"] = self.data["terrain_version"][row, env]
        start["snap_row"] = self.data["snap_row"][row, env]
        start["env_id"] = env
        start["task_category"] = self.data["task_category"][row, env]
        return (start, history, (row, env, hrows)) if return_indices else (start, history)


# =============================================================================
# 4. 统一 Goal-first 圆柱 Newton 训练环境
# =============================================================================

class LargeEpisodeSnapshots(EpisodeSnapshots):
    """支持自定义节点池容量的 EpisodeSnapshots，适配 Goal-first 周期性提交新足步引发的版本更新。"""

    def __init__(self, provider, replay_steps: int, *, capacity: int):
        SnapshotPool.__init__(self, provider, replay_steps, capacity=capacity)
        self.data = self.data.new_empty((*self.data.shape[:-1], WIDTH + 6))


class CylinderTrainingEnv:
    """整合 BPTTSafeCylinderPool、ProceduralMotionGenerator、Newton 仿真与历史快照的统一训练环境。"""

    def __init__(
        self,
        num_envs: int,
        cfg: dict[str, Any],
        m82_cfg: dict[str, Any],
        original_task,
        motion,
        pars,
        *,
        device: str = "cuda:0",
        seed: int = 183,
        max_episode_steps: int = 400,
        bptt_protect_steps: int | None = None,
        curriculum_type=UnifiedCylinderCurriculum,
    ):
        from argparse import Namespace
        from isaaclab.app import launch_simulation
        from supermimic.integration.m4_task import make_m4_sim
        from supermimic.integration.m50_task import MultiReferenceSim

        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.m82_cfg = m82_cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(int(seed))
        self.max_episode_steps = int(max_episode_steps)

        # 构造带 BPTT-safe 保护的圆柱配置（K=16 槽位）
        merged_m82 = copy(m82_cfg)
        merged_pool = dict(m82_cfg["cylinder_pool"])
        merged_pool.update(cfg["cylinder_pool"])
        merged_m82["cylinder_pool"] = merged_pool
        self.merged_m82 = merged_m82

        cpu = setup_roban()[2]
        self.pmg = ProceduralMotionGenerator(cpu, self.num_envs, merged_m82, device=device, use_cuda_graphs=True)
        # 替换为 BPTT-safe 保护柱池（K=16 + 时间/空间双锁）
        protect_steps = int(bptt_protect_steps or cfg["cylinder_pool"]["bptt_protect_steps"])
        bp_pool = BPTTSafeCylinderPool(
            num_envs=self.num_envs,
            capacity=int(merged_pool["capacity"]),
            bptt_protect_steps=protect_steps,
            spatial_protect_radius_m=float(merged_pool["spatial_protect_radius_m"]),
            cylinder_height=float(merged_pool["cylinder_height_m"]),
            parked_z=float(merged_pool["parked_z_m"]),
            safety_floor_z=float(merged_pool["safety_floor_z_m"]),
            device=self.device,
            dtype=torch.float64,
        )
        self.pmg.pool = bp_pool
        self.pmg.terrain = AnalyticCylinderTerrain(
            bp_pool,
            dense_spec=merged_m82["dense_heightmap"],
            sparse_spec=merged_m82["sparse_terrain"],
        )
        cyl_geom = CylinderTerrainGeometry(self.pmg.generator.fk, self.pmg.terrain)
        from .m82_runtime import _patch_fast_self_depth
        _patch_fast_self_depth(cyl_geom)
        self.pmg.generator.terrain_geometry = cyl_geom
        self.pmg.generator.solver.geometry = cyl_geom
        self.pmg.generator.solver.original.geometry = cyl_geom
        self.pmg.generator.foothold.terrain = self.pmg.terrain
        self.pmg.swing_cache.pool = bp_pool

        g = self.pmg.generator
        self.terrain_reward = CylinderTerrainReward(g, original_task, self.pmg.terrain)
        self.task = make_task(original_task, terrain=self.terrain_reward)
        # 复用 make_task 构造的分层 LayeredKinematics，消除 Sparse 足底 FK 的逐刚体循环开销
        self.terrain_reward.kin = self.task.kin
        self.curriculum = curriculum_type(cfg, self.pmg.sampler)
        self.termination = CylinderTermination(
            floor_force_thresh_n=float(cfg["contact_head"]["force_threshold_n"]),
        )

        # 建立 EpisodeProvider（复用原有 TerrainCache 与 EpisodeSnapshots 契约）
        lengths = torch.full((self.num_envs,), self.max_episode_steps + 200, device=self.device, dtype=torch.long)
        finite = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.bank = StaticBank(torch.empty((0, WIDTH + 6), device=self.device, dtype=torch.float32), lengths * 0, lengths, online_semantics=True)
        self.provider = EpisodeProvider(self.bank, TerrainCache(g, self.task.kin, motion, original_task), finite, self.num_envs, self.device)

        # 启动真实 Newton 圆柱物理仿真环境（与 M8.2 E3 验证通过的启动路径完全一致）
        scene = build_newton_cylinder_scene(self.num_envs, merged_m82)
        physics_cfg = make_m4_sim(device, pars)
        physics_cfg.physics.use_cuda_graph = False
        self._sim_ctx = launch_simulation(physics_cfg, Namespace(device=device, visualizer=None, headless=True))
        self._sim_ctx.__enter__()
        self.sim = MultiReferenceSim(
            physics_cfg,
            self.num_envs,
            motion,
            original_task,
            seed=int(seed),
            gamma=pars.gamma,
            goals=original_task.goals,
            scene_cfg=scene,
        )
        self.sim.perturb_probability = 0.0
        self._gc = self.sim.ground_contacts()
        self.bridge = NewtonCylinderBridge(
            self.sim.physics.get_model(),
            self.sim.physics._solver,
            num_envs=self.num_envs,
            capacity=bp_pool.capacity,
            top_nz_min=float(merged_pool.get("contact_top_nz_min", 0.70)),
            side_nxy_min=float(merged_pool.get("contact_side_nxy_min", 0.50)),
            force_thresh=float(cfg["contact_head"]["force_threshold_n"]),
        )
        perf = cfg.get("perf", ())
        self.bridge.dirty_check = "dirty" in perf
        self.accumulator = None
        if "contacts" in perf:
            from .m832_contacts import ContactAccumulator
            self.accumulator = ContactAccumulator(self.bridge, self._gc.contacts)
        self.substep_graph = None
        if "graph" in perf:
            from .m832_contacts import SubstepGraph
            self.substep_graph = SubstepGraph(self.sim.physics, self.accumulator)
        self.env_origins = self.sim.scene.env_origins.clone()

        # Replay、Reference 快照池与不可变历史地形快照池（行索引严格一一对应）
        # Goal-first 周期性提交新足步与早期高频跌落复位会持续生成新版本，按 max(2400, 12*(T+90)) 预留充足槽位
        buf_steps = int(cfg["training"]["buffer_steps"])
        self.replay = CylinderReplayBuffer(buf_steps, self.num_envs, self.device)
        snap_cap = max(2400, 12 * (buf_steps + 90))
        self.ref_snapshots = LargeEpisodeSnapshots(self.provider, buf_steps, capacity=snap_cap)
        self.terrain_snapshots = TerrainSnapshotPool(
            capacity_steps=buf_steps,
            num_envs=self.num_envs,
            cyl_capacity=bp_pool.capacity,
            safety_floor_z=bp_pool.safety_floor_z,
            dense_spec=merged_m82["dense_heightmap"],
            sparse_spec=merged_m82["sparse_terrain"],
            device=self.device,
            dtype=torch.float32,
        )

        self.hist_len = int(pars.hist)
        self.history = torch.zeros((self.num_envs, self.hist_len, self.task.obs_dim), device=self.device, dtype=torch.float32)
        self.last_contact = torch.ones((self.num_envs, 2), device=self.device, dtype=torch.float32)
        self.ep_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.episodes = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.valid_transitions = 0
        self.reason_counts = {r.name: 0 for r in TerminationReason}
        self.total_steps = 0
        self.task_category = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if cfg.get("command_mix"):
            self.source_category = torch.zeros_like(self.task_category)
            self.replay.fields["source_category"] = ((), torch.long)
            self.replay.data["source_category"] = torch.zeros_like(self.replay.data["task_category"])

        self.reset_envs(g.envs)

    def close(self):
        if getattr(self, "_sim_ctx", None) is not None:
            try:
                self._sim_ctx.__exit__(None, None, None)
            finally:
                self._sim_ctx = None
        self.sim = None

    def _sim_state(self) -> tuple[torch.Tensor, ...]:
        """读取 Newton 机器人局部环境坐标系状态（MultiReferenceSim.state() 已扣除 env_origins）。"""
        return self.sim.state()

    def advance_control(self, before, target, timing=None):
        """每控制步只推进一次仿真，在原八个求解器子步内读取接触。"""
        from .m313_training import checked_physics

        sim, manager = self.sim, self.sim.physics
        original_step = manager._step_solver
        acc, graph = self.accumulator, self.substep_graph
        # 捕获时不能在子步中插入主机计时栅栏。图内接触包含在总物理耗时。
        profile_contacts = timing is not None and graph is None
        if acc is None:
            force = [target.new_zeros((self.num_envs, 2)) for _ in range(3)]
            real = torch.zeros_like(force[0], dtype=torch.bool)
            slots = torch.zeros_like(self.pmg.pool.active)
        else:
            if acc.contacts is not self._gc.contacts or acc.bridge.solver is not manager._solver:
                raise RuntimeError("Newton 求解器或接触对象已更换，需要重新初始化环境")
            acc.clear()
        substeps = 0

        def observe(s0, s1, control, contacts, dt):
            nonlocal substeps
            original_step(s0, s1, control, contacts, dt)
            if profile_contacts:
                torch.cuda.synchronize(self.device)
                sense_start = perf_counter()
            if acc is not None:
                acc.observe(s1, substeps)
            else:
                reading = self.bridge.read_contacts(s1, contacts_obj=self._gc.contacts)
                for dest, key in zip(force, ("top_force", "side_force", "floor_force"), strict=True):
                    dest.copy_(torch.maximum(dest, reading[key]))
                real.logical_or_(reading["real_contact"])
                slots.logical_or_(reading["slot_contact"])
            if profile_contacts:
                torch.cuda.synchronize(self.device)
                timing["contact"] = timing.get("contact", 0.) + perf_counter()-sense_start
            substeps += 1

        if graph is not None:
            manager._run_solver_substeps = graph
        manager._step_solver = observe
        try:
            after, valid = checked_physics(sim, before, target, isolate_recoverable=True)
        finally:
            manager._step_solver = original_step
            if graph is not None:
                manager._run_solver_substeps = graph.run
        # 图重放不会再次进入 Python，真实执行次数由 GPU 计数器逐控制步核验。
        if (acc is None and substeps != 8) or abs(8 * manager._solver_dt - .02) > 1e-9:
            raise RuntimeError(f"物理时钟错误：{substeps} 个子步，子步时长 {manager._solver_dt:g} s")
        if acc is not None:
            return after, valid, *acc.result()
        return after, valid, *force, real, slots

    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor, *, specs: list[GaitCommandSpec | None] | None = None):
        """异步复位指定环境（柱池、在线生成器、Newton 物理机器人、观测历史与 Episode 计数）。"""
        if not len(env_ids):
            return
        ids_list = env_ids.tolist()
        if specs is None:
            specs = [self.curriculum.sample_spec(self.rng, num_steps=10) for _ in ids_list]

        self.pmg.reset_envs(env_ids, specs, self.rng)
        g = self.pmg.generator
        bad = env_ids[(g.motion_failure[env_ids] != 0) | (g.ring.tail[env_ids]-g.ring.head[env_ids]<66)]
        if len(bad):
            self.reason_counts["REFERENCE_FAULT"] += len(bad)
            self.pmg.reset_envs(bad, [None]*len(bad), self.rng)
            if bool(((g.motion_failure[bad] != 0) | (g.ring.tail[bad]-g.ring.head[bad]<66)).any()):
                raise RuntimeError("独立站姿复位仍无法建立合法参考窗")
        if self.cfg.get("mixed_curriculum", False):
            self.refresh_task_categories(ids_list)
        self.episodes[env_ids] += 1
        self.ep_step[env_ids] = 0
        self.provider.reset(env_ids, env_ids, torch.ones_like(env_ids, dtype=torch.bool))

        # 同步最新圆柱碰撞体至 Newton GPU 并放置机器人到初始参考位姿
        self.bridge.sync_from_pool(self.pmg.pool, env_origins=self.sim.scene.env_origins)
        f0 = g.ring.frames.read(env_ids, g.ring.head[env_ids])
        init_state = (
            f0.root_position.float(),
            quat_to_mat(f0.root_orientation.float()),
            f0.root_velocity.float(),
            f0.root_angular_velocity.float(),
            f0.joint_position.float(),
            f0.joint_velocity.float(),
        )
        orig_prep = self.sim.prepare_motion_reset
        self.sim.prepare_motion_reset = lambda st, fr: orig_prep(init_state, fr)
        try:
            self.sim.reset(env_ids, self.sim.motion.clip_start[0].expand_as(env_ids))
        finally:
            self.sim.prepare_motion_reset = orig_prep
        self.sim.f[env_ids] = 0
        self.sim.ep_step[env_ids] = 0

        # 用初始帧填满 10 步本体观测历史（与 M7.7.1 一致）
        st = self._sim_state()
        ticket = self.provider.issue(self.ep_step)
        o0 = self.task.goals.obs(self.task, st, self.sim.a_prev, self.sim.xi, self.ep_step, ticket)
        self.history[env_ids] = o0[env_ids, None, :].expand(-1, self.hist_len, -1)
        self.last_contact[env_ids] = 1.0

    def refresh_task_categories(self, env_ids):
        ids = list(env_ids)
        specs = [self.pmg.env_specs[i] for i in ids]
        limit = self.cfg["curriculum_transitions"].get("stage_2_height_m", .025)
        if self.cfg.get("command_mix"):
            raw = [0 if s is None else s.source_category for s in specs]
            if any(k not in range(5) for k in raw):
                raise ValueError("课程指令缺少来源类别")
            self.source_category[ids] = torch.as_tensor(raw, device=self.device)
        categories = [0 if s is None or s.stop_at_end else 1 if s.delta_z_range == (0., 0.) and not s.yaw_rate
                      else 2 if max(map(abs, s.delta_z_range)) <= limit and abs(s.yaw_rate) <= .08 else 3
                      for s in specs]
        self.task_category[ids] = torch.as_tensor(categories, device=self.device, dtype=torch.long)

    @torch.no_grad()
    def step(
        self,
        actor,
        *,
        action_noise: float = 0.0,
        record_replay: bool = True,
        allow_dynamic_replan: bool = True,
        diagnostic=None,
        timing=None,
    ) -> dict[str, Any]:
        """推进 1 个 50 Hz 控制步（8 个 Newton Substep），返回诊断并写入对齐 Replay/Snapshot。"""
        g = self.pmg.generator
        mark = 0.

        def measure(name=None):
            nonlocal mark
            if timing is not None:
                torch.cuda.synchronize(self.device)
                now = perf_counter()
                if name is not None:
                    timing[name] = timing.get(name, 0.) + now - mark
                mark = now

        measure()
        st_before = self._sim_state()
        a_prev_before = self.sim.a_prev.clone()
        a_prev2_before = self.sim.a_prev2.clone()
        startup_q_before = self.sim.startup_q.clone()
        xi_before = self.sim.xi.clone()
        f_before = self.ep_step.clone()
        contact_before = self.last_contact.clone()
        ep_before = self.episodes.clone()
        task_before = self.task_category.clone()
        source = self.source_category.clone() if self.cfg.get("command_mix") else None
        tv_before = self.pmg.pool.terrain_version.clone()

        # 1) 发放当前票据并保存 Reference Snapshot 与不可变 Terrain Snapshot（行号与 Replay 严格对齐）
        ticket = self.provider.issue(f_before)
        goal = self.task.goals.goal(st_before, f_before, f_before, ticket)
        obs_in = self.task.add_noise(self.history) if diagnostic is None else self.history
        action = actor(obs_in, goal, action_noise=action_noise)
        pd_target = self.task.executed_target(action, startup_q_before, f_before)
        a_exec = self.task.effective_action(pd_target)
        measure("actor_inference")

        # 2) 在 8 个物理 Substep 中推进 Newton 并聚合真实柱顶/柱侧/安全底面接触
        self.bridge.sync_from_pool(self.pmg.pool, env_origins=self.sim.scene.env_origins)
        measure("terrain_update")
        q_des = self.sim.pd_target(action)
        if diagnostic is not None:
            torch.testing.assert_close(pd_target, q_des, rtol=0, atol=0)
        st_after, physics_valid, sub_top, sub_side, sub_floor, sub_real, sub_slot = self.advance_control(st_before, q_des, timing)
        measure("physics_including_contact")

        self.sim.a_prev2.copy_(a_prev_before)
        self.sim.a_prev.copy_(action)
        self.ep_step += 1
        self.sim.ep_step.copy_(self.ep_step)
        self.sim.f.copy_(self.ep_step)
        if physics_valid is not None:
            st_after = tuple(torch.where(physics_valid.reshape((-1,) + (1,)*(s.ndim-1)), s, old)
                             for s, old in zip(st_after, st_before, strict=True))
        contact_after = sub_real.float()
        self.last_contact.copy_(contact_after)

        # 3) 计算原 SuperMimic Reward（绑定当前真实柱池，零修改公式与权重）
        with self.terrain_reward.bind_terrain(self.pmg.terrain, g.envs):
            reward = self.task.reward(
                st_after, self.ep_step, action, a_prev_before,
                terms=diagnostic is not None,
                command=ticket, ep_step=self.ep_step, a_prev2=a_prev2_before, pd_target=pd_target,
            )
        rew = reward if diagnostic is None else reward[0]
        measure("reward")

        # 3.5) 必须在 pmg.step() 推进参考环之前捕获 Reference Snapshot 与不可变历史 Terrain Snapshot！
        snap_row = 0
        if record_replay:
            snap_row = self.terrain_snapshots.record(self.pmg.pool, ep_before, g.ring.revision, f_before)
            self.ref_snapshots.add(ticket)
        measure("snapshot")

        # 4) 推进在线生成器（带 BPTT 空间+时间双保护与流式续采）
        # 先用当前 Root XY 与真实接触槽位刷新保护锁
        self.pmg.pool.update_lifecycle(
            g.envs, g.ring.head, protect_frames=g.protect,
            actual_contact_slots=sub_slot, root_xy=st_after[0][:, :2],
        )
        # Stage 3 下每 120 步对 4 个活跃环境注入合法动态改令
        if allow_dynamic_replan and self.curriculum.stage >= 3 and self.total_steps > 0 and self.total_steps % 120 == 0:
            n_rep = min(4, self.num_envs)
            d_ids = torch.tensor(self.rng.choice(self.num_envs, size=n_rep, replace=False), device=self.device, dtype=torch.long)
            ok_d = d_ids[g.motion_failure[d_ids] == 0]
            if len(ok_d):
                d_specs = [self.curriculum.sample_spec(self.rng, num_steps=8) for _ in range(len(ok_d))]
                chosen = [i for i, spec in enumerate(d_specs) if spec is not None]
                if chosen:
                    self.pmg.replan_envs(ok_d[chosen], [d_specs[i] for i in chosen], self.rng)
                    if self.cfg.get("mixed_curriculum", False):
                        self.refresh_task_categories(ok_d[chosen].tolist())

        ready = self.pmg.step(
            torch.ones(self.num_envs, device=self.device, dtype=torch.bool),
            actual_contact_slots=sub_slot,
            auto_replenish_rng=self.rng if self.curriculum.stage and diagnostic is None else None,
            replenish_spec=self.curriculum.sample_spec,
            timing=timing,
            on_replenished=self.refresh_task_categories if self.cfg.get("mixed_curriculum", False) else None,
        )
        measure("online_generator")
        ref_fault = (~ready) | (g.motion_failure != 0)
        terr_fault = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if physics_valid is not None:
            terr_fault |= ~physics_valid
        if self.bridge.teleport_violations > 0:
            terr_fault[:] = True

        # 5) 严格 5 类终止与跌落判定（修复 M8.2 活跃柱判据 Bug）
        max_s = torch.full((self.num_envs,), self.max_episode_steps, device=self.device, dtype=torch.long)
        term_info = self.termination.evaluate(
            self.pmg.pool,
            st_after[0],
            st_after[1],
            floor_force=sub_floor,
            reference_fault=ref_fault,
            terrain_fault=terr_fault,
            ep_step=self.ep_step,
            max_steps=max_s,
        )
        if diagnostic is not None:
            diagnostic(st_before, st_after, action, q_des, goal, ticket, f_before, ep_before,
                       sub_top, sub_side, sub_floor, term_info, reward)

        # 6) 写入与快照行严格对齐的 ReplayBuffer
        if record_replay:
            self.replay.add({
                "s": flatten_state(st_before),
                "s1": flatten_state(st_after),
                "a": action,
                "a_prev": a_prev_before,
                "a_prev2": a_prev2_before,
                "a_exec": a_exec,
                "startup_q": startup_q_before,
                "pd_target": pd_target,
                "xi": xi_before,
                "r": rew,
                "f": f_before,
                "ep_step": f_before.to(torch.int32),
                "done": term_info["done"],
                "term": term_info["term"],
                "timeout": term_info["truncation"],
                "valid": term_info["valid_transition"],
                "contact_t": contact_before,
                "contact_t1": contact_after,
                "side_force": sub_side,
                "floor_force": sub_floor,
                "episode": ep_before,
                "terrain_version": tv_before,
                "snap_row": torch.full((self.num_envs,), snap_row, device=self.device, dtype=torch.long),
                "task_category": task_before,
                **({"source_category": source} if source is not None else {}),
            })
        measure("replay")

        # 更新有效 Transition 计数与课程阶段
        n_valid = int(term_info["valid_transition"].sum())
        self.valid_transitions += n_valid
        self.curriculum.update_stage(self.valid_transitions)
        self.total_steps += 1
        for r_enum in TerminationReason:
            if r_enum != TerminationReason.NONE:
                self.reason_counts[r_enum.name] += int((term_info["reason"] == int(r_enum)).sum())

        # 更新滚动本体观测历史，并对结束的环境执行异步单环境复位
        reset_ids = g.envs[term_info["done"]]
        if len(reset_ids):
            self.reset_envs(reset_ids)
            # 复位必须先恢复批次 Reference，避免准备存活环境票据时读取坏行。
            st_after = self._sim_state()
        alive_ids = g.envs[~term_info["done"]]
        if len(alive_ids):
            next_ticket = self.provider.issue(self.ep_step)
            o_next = self.task.goals.obs(self.task, st_after, action, self.sim.xi, self.ep_step, next_ticket)
            self.history[alive_ids] = torch.cat((self.history[alive_ids, 1:], o_next[alive_ids, None, :]), dim=1)

        measure("reset")

        return {
            "mean_reward": float(rew[term_info["valid_transition"]].mean()) if n_valid else 0.0,
            "n_valid": n_valid,
            "n_fall": int(term_info["policy_fall"].sum()),
            "n_ref_fault": int(term_info["reference_fault"].sum()),
            "n_terrain_fault": int((term_info["reason"] == int(TerminationReason.TERRAIN_FAULT)).sum()),
            "n_time_limit": int(term_info["time_limit"].sum()),
            **(dict(episodes=len(reset_ids), episode_steps=int((f_before[reset_ids]+1).sum()),
                    source_valid=torch.stack([((source == k) & term_info["valid_transition"]).sum()
                                              for k in range(5)])) if source is not None else {}),
            **{f"task_valid_{k}": int(((task_before == k) & term_info["valid_transition"]).sum())
               for k in range(4) if self.cfg.get("mixed_curriculum", False)},
            "top_force": sub_top,
            "side_force": sub_side,
            "floor_force": sub_floor,
            "real_contact": sub_real,
        }


# =============================================================================
# 5. 独立 7 场景 Holdout 评估套件（与训练环境完全隔离）
# =============================================================================

HOLDOUT_SCENARIOS: tuple[tuple[str, GaitCommandSpec, tuple[int, GaitCommandSpec] | None], ...] = (
    ("holdout_flat_equal", GaitCommandSpec("flat_straight", 0.18, 0.80, 0.0, (0.0, 0.0), 0.0, (0.145, 0.165), 8, 0, False), None),
    ("holdout_cont_up", GaitCommandSpec("continuous_up", 0.18, 0.80, 0.0, (0.020, 0.035), 0.0, (0.145, 0.165), 7, 0, False), None),
    ("holdout_cont_down", GaitCommandSpec("continuous_down", 0.18, 0.80, 0.0, (-0.035, -0.020), 0.0, (0.145, 0.165), 7, 0, False), None),
    ("holdout_random_height", GaitCommandSpec("random_height", 0.19, 0.80, 0.0, (-0.040, 0.040), 5.0, (0.142, 0.165), 8, 1, False), None),
    ("holdout_turn_height", GaitCommandSpec("continuous_up", 0.18, 0.80, 0.12, (0.015, 0.030), 3.0, (0.142, 0.162), 7, 0, False), None),
    ("holdout_narrow_support", GaitCommandSpec("random_height", 0.18, 0.80, 0.0, (-0.025, 0.025), 4.0, (0.130, 0.142), 8, 0, False), None),
    (
        "holdout_dynamic_switch",
        GaitCommandSpec("flat_straight", 0.18, 0.82, 0.0, (0.0, 0.0), 0.0, (0.145, 0.165), 8, 0, False),
        (3, GaitCommandSpec("continuous_up", 0.18, 0.80, 0.10, (0.015, 0.030), 0.0, (0.145, 0.165), 5, 1, False)),
    ),
)


@torch.no_grad()
def run_holdout_evaluation(
    actors: dict[str, torch.nn.Module],
    cfg: dict[str, Any],
    m82_cfg: dict[str, Any],
    original_task,
    motion,
    pars,
    *,
    device: str = "cuda:0",
    eval_seed: int = 83099,
    max_steps: int = 240,
    record_media: bool = False,
    scenarios=HOLDOUT_SCENARIOS,
    common_steps: int = 20,
    full_sequence: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """在完全独立的 7 场景 Holdout 圆柱环境中公平评估 A/B/C，所有组使用相同初始状态、地形与随机种子。"""
    n_sc = len(scenarios)
    env = CylinderTrainingEnv(
        n_sc, cfg, m82_cfg, original_task, motion, pars,
        device=device, seed=eval_seed, max_episode_steps=max_steps,
    )
    rows: list[dict[str, Any]] = []
    media_tracks: dict[str, dict[str, np.ndarray]] = {}

    try:
        for group_name, actor in actors.items():
            actor.eval()
            # 每组使用完全相同的随机种子重建 7 个独立 Holdout 场景
            env.rng = np.random.default_rng(eval_seed)
            specs = [s[1] for s in scenarios]
            switches = {i: s[2] for i, s in enumerate(scenarios) if s[2] is not None}
            g = env.pmg.generator
            schedules = env.pmg.reset_envs(g.envs, specs, env.rng, command_switches=switches)
            planned_steps = [len(plan) if full_sequence else sum(step.touchdown <= max_steps for step in plan)
                             for plan in schedules]
            initial_fault = (g.motion_failure != 0) | (g.ring.tail - g.ring.head < 66)
            invalid_ids = g.envs[initial_fault]
            if len(invalid_ids):
                env.pmg.reset_envs(invalid_ids, [None] * len(invalid_ids), env.rng)
            env.episodes.zero_()
            env.ep_step.zero_()
            env.provider.reset(g.envs, g.envs, torch.ones_like(g.envs, dtype=torch.bool))
            env.bridge.sync_from_pool(env.pmg.pool, env_origins=env.sim.scene.env_origins)
            f0 = g.ring.frames.read(g.envs, g.ring.head)
            init_state = (
                f0.root_position.float(),
                quat_to_mat(f0.root_orientation.float()),
                f0.root_velocity.float(),
                f0.root_angular_velocity.float(),
                f0.joint_position.float(),
                f0.joint_velocity.float(),
            )
            orig_prep = env.sim.prepare_motion_reset
            env.sim.prepare_motion_reset = lambda st, fr: orig_prep(init_state, fr)
            try:
                env.sim.reset(g.envs, env.sim.motion.clip_start[0].expand_as(g.envs))
            finally:
                env.sim.prepare_motion_reset = orig_prep
            env.sim.f.zero_()
            env.sim.ep_step.zero_()
            st0 = env._sim_state()
            tk0 = env.provider.issue(env.ep_step)
            o0 = env.task.goals.obs(env.task, st0, env.sim.a_prev, env.sim.xi, env.ep_step, tk0)
            env.history.copy_(o0[:, None, :].expand(-1, env.hist_len, -1))
            env.last_contact.fill_(1.0)

            alive = ~initial_fault
            fell = torch.zeros(n_sc, device=env.device, dtype=torch.bool)
            ref_faulted = initial_fault.clone()
            physics_faulted = torch.zeros_like(fell)
            survived_steps = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            sidewall_hits = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            floor_hits = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            premature_hits = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            scuff_hits = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            foot_pos_sq = torch.zeros(n_sc, device=env.device, dtype=torch.float64)
            common_pos_sq = torch.zeros_like(foot_pos_sq)
            foot_ori_sq = torch.zeros(n_sc, device=env.device, dtype=torch.float64)
            support_cov_sum = torch.zeros(n_sc, device=env.device, dtype=torch.float64)
            stance_drift_sum = torch.zeros(n_sc, device=env.device, dtype=torch.float64)
            stance_samples = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            strict_steps_ok = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            strict_steps_total = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            td_err_sum = torch.zeros(n_sc, device=env.device, dtype=torch.float64)
            td_err_cnt = torch.zeros(n_sc, device=env.device, dtype=torch.long)
            lo_err_sum = torch.zeros_like(td_err_sum)
            lo_err_cnt = torch.zeros_like(td_err_cnt)

            prev_ref_c = torch.ones((n_sc, 2), device=env.device, dtype=torch.bool)
            prev_real_c = torch.ones((n_sc, 2), device=env.device, dtype=torch.bool)
            prev_fp = env.terrain_reward.foot_state(st0)[0].clone()
            last_td_tick = torch.full((n_sc, 2), -999, device=env.device, dtype=torch.long)
            last_lo_tick = last_td_tick.clone()

            rec = {k: [] for k in ("root_pos", "root_quat", "joint_pos", "foot_pos", "cyl_cx", "cyl_cy", "cyl_tz", "cyl_bz", "cyl_r", "cyl_act", "cyl_st", "top_force", "real_contact")}
            if cfg.get("record_action"):
                rec.update(action=[], ref_joint=[])

            for step_i in range(max_steps):
                st_b = env._sim_state()
                # 票据保留发放时钟，计算后状态时另增实际步数。
                tk = env.provider.issue(env.ep_step.clone())
                goal = env.task.goals.goal(st_b, env.ep_step, env.ep_step, tk)
                action = actor(env.history, goal, action_noise=0.0)
                # 已结束的环境复位为固定站姿并持续发零残差，避免影响同批其他试次。
                action = torch.where(alive[:, None], action, torch.zeros_like(action))

                env.bridge.sync_from_pool(env.pmg.pool, env_origins=env.sim.scene.env_origins)
                q_des = env.sim.pd_target(action)
                st_a, physics_valid, sub_top, sub_side, sub_floor, sub_real, sub_slot = env.advance_control(st_b, q_des)
                if physics_valid is not None:
                    st_a = tuple(torch.where(physics_valid.reshape((-1,) + (1,)*(s.ndim-1)), s, old)
                                 for s, old in zip(st_a, st_b, strict=True))

                env.sim.a_prev2.copy_(env.sim.a_prev)
                env.sim.a_prev.copy_(action)
                env.ep_step += alive.long()
                env.sim.ep_step.copy_(env.ep_step)
                env.sim.f.copy_(env.ep_step)
                fp_a, fr_a, fv_a, _ = env.terrain_reward.foot_state(st_a)
                next_ref = tk.sample(env.ep_step[:, None], ("foot_p", "foot_R", "contact"))
                ref_fp = next_ref["foot_p"][:, 0]
                ref_fr = next_ref["foot_R"][:, 0]
                ref_c = next_ref["contact"][:, 0].bool()

                # 记录视频轨迹（取场景 3 holdout_random_height 与场景 1 holdout_cont_up）
                if record_media:
                    from scipy.spatial.transform import Rotation
                    rec["root_pos"].append(st_a[0].cpu().numpy().copy())
                    rec["root_quat"].append(Rotation.from_matrix(st_a[1].cpu().numpy()).as_quat()[:, [3, 0, 1, 2]])
                    rec["joint_pos"].append(st_a[4].cpu().numpy().copy())
                    if "action" in rec:
                        rec["action"].append(action.cpu().numpy().copy())
                        ref = g.ring.frames.read(g.envs, g.ring.head + alive.long())
                        rec["ref_joint"].append(ref.joint_position.cpu().numpy().copy())
                    rec["foot_pos"].append(fp_a.cpu().numpy().copy())
                    rec["cyl_cx"].append(env.pmg.pool.center_x.cpu().numpy().copy())
                    rec["cyl_cy"].append(env.pmg.pool.center_y.cpu().numpy().copy())
                    rec["cyl_tz"].append(env.pmg.pool.top_z.cpu().numpy().copy())
                    rec["cyl_bz"].append(env.pmg.pool.bottom_z.cpu().numpy().copy())
                    rec["cyl_r"].append(env.pmg.pool.radius.cpu().numpy().copy())
                    rec["cyl_act"].append(env.pmg.pool.active.cpu().numpy().copy())
                    rec["cyl_st"].append(env.pmg.pool.state.cpu().numpy().copy())
                    rec["top_force"].append(sub_top.cpu().numpy().copy())
                    rec["real_contact"].append(sub_real.cpu().numpy().copy())

                # 计算各项落脚与稳定统计（仅在 alive 环境下累计）
                sp_out = env.pmg.terrain.query_sparse_grid((st_a[0], st_a[1]), (fp_a, fr_a), pose_source="actual")
                cov = 1.0 - sp_out.unsupported_share  # [N, 2]
                pos_err = (fp_a - ref_fp).square().sum(dim=-1)  # [N, 2]
                ori_dot = (fr_a * ref_fr).sum(dim=(-1, -2)).clamp(-1.0, 3.0)
                ori_ang = torch.acos(((ori_dot - 1.0) * 0.5).clamp(-1.0, 1.0))

                # 触地时刻对齐与严格落脚判定（真实触地且距参考足端 < 0.05 m、覆盖率 >= 0.70、无侧碰）
                real_td = (~prev_real_c) & sub_real
                real_lo = prev_real_c & ~sub_real
                last_td_tick = torch.where(real_td, torch.full_like(last_td_tick, step_i), last_td_tick)
                last_lo_tick = torch.where(real_lo, torch.full_like(last_lo_tick, step_i), last_lo_tick)
                ref_td = (~prev_ref_c) & ref_c
                ref_lo = prev_ref_c & ~ref_c
                for i_e in range(n_sc):
                    if not bool(alive[i_e]):
                        continue
                    survived_steps[i_e] += 1
                    foot_pos_sq[i_e] += float(pos_err[i_e].mean())
                    if step_i < common_steps:
                        common_pos_sq[i_e] += float(pos_err[i_e].mean())
                    foot_ori_sq[i_e] += float(ori_ang[i_e].square().mean())
                    support_cov_sum[i_e] += float(cov[i_e].mean())
                    sidewall_hits[i_e] += int((sub_side[i_e] > 10.0).any())
                    floor_hits[i_e] += int((sub_floor[i_e] > 10.0).any())
                    # 摆动相提前触地与负重擦地
                    premature_hits[i_e] += int(((~ref_c[i_e]) & sub_real[i_e]).any())
                    scuff_hits[i_e] += int((sub_real[i_e] & (fv_a[i_e, :, :2].norm(dim=-1) > 0.25)).any())
                    for side in range(2):
                        if bool(ref_lo[i_e, side]):
                            dt_lo = abs(step_i - int(last_lo_tick[i_e, side]))
                            if dt_lo <= 12:
                                lo_err_sum[i_e] += dt_lo
                                lo_err_cnt[i_e] += 1
                        if bool(sub_real[i_e, side] & prev_real_c[i_e, side]):
                            stance_drift_sum[i_e] += float((fp_a[i_e, side, :2] - prev_fp[i_e, side, :2]).norm())
                            stance_samples[i_e] += 1
                        if bool(ref_td[i_e, side]):
                            strict_steps_total[i_e] += 1
                            dt_td = abs(step_i - int(last_td_tick[i_e, side]))
                            if dt_td <= 12:
                                td_err_sum[i_e] += dt_td
                                td_err_cnt[i_e] += 1
                            # 严格落脚：距参考 <= 5 cm、有效覆盖 >= 70%、且触地前后 8 步内有真实柱顶接触
                            if (float(pos_err[i_e, side].sqrt()) <= .05 and float(cov[i_e, side]) >= .70
                                    and float(sub_side[i_e,side]) <= 10. and (bool(sub_real[i_e,side]) or dt_td <= 8)):
                                strict_steps_ok[i_e] += 1

                prev_ref_c.copy_(ref_c)
                prev_real_c.copy_(sub_real)
                prev_fp.copy_(fp_a)

                # 推进生成器并执行修复后的跌落判定（同步 ep_step 与参考时钟，避免已跌倒环境时钟漂移）
                env.pmg.pool.update_lifecycle(g.envs, g.ring.head, protect_frames=g.protect, actual_contact_slots=sub_slot, root_xy=st_a[0][:, :2])
                ready = env.pmg.step(alive, actual_contact_slots=sub_slot)
                rf = alive & ((~ready) | (g.motion_failure != 0))
                pf = alive & ~physics_valid if physics_valid is not None else torch.zeros_like(alive)
                env.ep_step.copy_(g.ring.head)
                env.sim.ep_step.copy_(env.ep_step)
                env.sim.f.copy_(env.ep_step)
                t_info = env.termination.evaluate(
                    env.pmg.pool, st_a[0], st_a[1],
                    floor_force=sub_floor, reference_fault=rf, terrain_fault=pf,
                    ep_step=env.ep_step, max_steps=torch.full((n_sc,), max_steps, device=env.device, dtype=torch.long),
                )
                fell |= alive & t_info["policy_fall"]
                ref_faulted |= rf
                physics_faulted |= pf
                stopped = alive & (t_info["policy_fall"] | rf | pf)
                alive &= ~stopped
                if not bool(alive.any()):
                    break
                if bool(stopped.any()):
                    env.reset_envs(g.envs[stopped], specs=[None] * int(stopped.sum()))

                # 更新观测历史
                tk_n = env.provider.issue(env.ep_step)
                o_n = env.task.goals.obs(env.task, env._sim_state(), env.sim.a_prev, env.sim.xi, env.ep_step, tk_n)
                env.history = torch.cat((env.history[:, 1:], o_n[:, None, :]), dim=1)

            for i_e, (sc_name, _, _) in enumerate(scenarios):
                n_s = max(int(survived_steps[i_e]), 1)
                n_st = int(strict_steps_total[i_e])
                n_plan = planned_steps[i_e]
                rows.append({
                    "group": group_name,
                    "scenario": sc_name,
                    "survived_steps": int(survived_steps[i_e]),
                    "max_steps": max_steps,
                    "survived": int(bool(alive[i_e])),
                    "fell": int(bool(fell[i_e])),
                    "completed": int(bool(alive[i_e]) and n_plan > 0 and int(strict_steps_ok[i_e]) >= n_plan),
                    "strict_footstep_rate": round(int(strict_steps_ok[i_e]) / n_st, 4) if n_st else "",
                    "strict_steps_ok": int(strict_steps_ok[i_e]),
                    "strict_steps_total": n_st,
                    "planned_steps": n_plan,
                    "planned_step_completion_rate": round(int(strict_steps_ok[i_e])/n_plan, 4) if n_plan else "",
                    "foot_pos_rmse_mm": round(float(np.sqrt(float(foot_pos_sq[i_e]) / n_s)) * 1000.0, 2),
                    "common_window_foot_rmse_mm": round(float(np.sqrt(float(common_pos_sq[i_e]) / common_steps))*1000,2)
                    if int(survived_steps[i_e]) >= common_steps else "",
                    "foot_ori_rmse_deg": round(float(np.degrees(np.sqrt(float(foot_ori_sq[i_e]) / n_s))), 2),
                    "support_coverage": round(float(support_cov_sum[i_e]) / n_s, 4),
                    "stance_drift_mm": round(float(stance_drift_sum[i_e]) / max(int(stance_samples[i_e]), 1) * 1000.0, 3),
                    "td_timing_err_ms": round(float(td_err_sum[i_e] / td_err_cnt[i_e]) * 20.0, 2) if td_err_cnt[i_e] else "",
                    "lo_timing_err_ms": round(float(lo_err_sum[i_e] / lo_err_cnt[i_e]) * 20.0, 2) if lo_err_cnt[i_e] else "",
                    "premature_contact_steps": int(premature_hits[i_e]),
                    "loaded_scuff_steps": int(scuff_hits[i_e]),
                    "sidewall_collision_steps": int(sidewall_hits[i_e]),
                    "safety_floor_contact_steps": int(floor_hits[i_e]),
                    "reference_fault": int(bool(ref_faulted[i_e])),
                    "physics_fault": int(bool(physics_faulted[i_e])),
                })
            if record_media:
                media_tracks[group_name] = {k: np.stack(v, axis=0) for k, v in rec.items()}
                media_tracks[group_name]["survived_steps"] = survived_steps.cpu().numpy()
    finally:
        env.close()

    return rows, media_tracks
