"""显式逐帧 warm start、有限恢复和原始 IK 候选的连续性选择。"""

from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch
from curobo.types import GoalToolPose, JointState, Pose, ToolPoseCriteria

from .backend import CuroboBackend
from .reference import MotionReference, continuous_quaternions, joint_derivatives


class ContinuousIK:
    """复用一个 27 DoF 求解器，不修改解、不做破坏脚接触的后处理平滑。"""

    def __init__(
        self, backend: CuroboBackend, sample_rate: float = 50.0, candidates: int = 4
    ):
        if not backend.floating:
            raise ValueError("连续全身 IK 需要已验证的 27 DoF 浮动根模型")
        self.backend, self.dt, self.candidates = backend, 1 / sample_rate, candidates
        self.motor = [backend.joint_names.index(n) for n in backend.model.joint_names]
        self.linear = [backend.joint_names.index("root_" + a) for a in "xyz"]
        self.upper_body = [
            backend.joint_names.index(n)
            for n in backend.model.joint_names
            if n.startswith("zarm_")
        ]
        start = perf_counter()
        self.template = backend.fk(backend.nominal[None]).clone().tool_poses.to_dict()
        self.ik = backend.make_ik(
            seeds=candidates,
            position_tolerance=5e-4,
            orientation_tolerance=1e-3,
            optimization_dt=self.dt,
            seed_velocity_weight=1e-8,
            seed_acceleration_weight=1e-9,
        )
        # 当前版本对多 link 强制分配 64 个 LM 种子；只读检查实际容量，填满以避免隐式全局随机补种。
        self.seed_count = self.ik.seed_ik_solver.config.num_seeds
        criteria = ToolPoseCriteria(
            terminal_position_projector=np.eye(3),
            terminal_rotation_projector=np.eye(3),
            terminal_position_axis_scale=(0.3, 0.3, 0.3),
            terminal_rotation_axis_scale=(1.0, 1.0, 1.0),
            terminal_tolerance=(0.001, 1e-5),
        )
        # 同一个胸根 frame：XYZ 是XYZ 残差先缩放 0.3 再应用 1mm 死区的先验，朝向是主任务。
        self.ik.update_tool_pose_criteria({backend.model.base: criteria})
        torch.cuda.synchronize()
        self.initialization_s = perf_counter() - start
        self._nominal_snapshot = backend.nominal.clone()
        self.initial_seed = backend.nominal.clone()
        # 原零位处于近伸直、膝反弯分支附近；仅首帧使用确定性的屈膝分支种子。
        # Raw Reference 仍是已验证的零位；以下数值只是求解初值，输出必须重新验证。
        for side, sign in (("l", -1), ("r", 1)):
            for suffix, value in (
                ("1", sign * 0.35),
                ("3", sign * 0.25),
                ("4", 0.5),
                ("5", -0.25),
            ):
                self.initial_seed[
                    backend.joint_names.index(f"leg_{side}{suffix}_joint")
                ] = value
        self._initial_snapshot = self.initial_seed.clone()
        self.warmup_s = None
        self.kernel_profile_ms = None

    def goals(self, targets) -> GoalToolPose:
        """一次建立驻留 GPU 的完整布局；无关 link 的残差已由后端关闭。"""
        count = len(targets.time)
        poses = {
            name: Pose(
                position=p.position.expand(count, -1).contiguous().clone(),
                quaternion=p.quaternion.expand(count, -1).contiguous().clone(),
            )
            for name, p in self.template.items()
        }
        for side, link in zip(("left", "right"), self.backend.model.feet):
            foot = int(side == "right")
            link_position = targets.raw_reference.link_positions(
                getattr(targets, side + "_foot_position"),
                getattr(targets, side + "_foot_quaternion"),
                foot,
            )
            poses[link] = Pose(
                position=torch.as_tensor(
                    link_position, device="cuda", dtype=torch.float32
                ),
                quaternion=torch.as_tensor(
                    getattr(targets, side + "_foot_quaternion"),
                    device="cuda",
                    dtype=torch.float32,
                ),
            )
        poses[self.backend.model.base] = Pose(
            position=torch.as_tensor(
                targets.root_position, device="cuda", dtype=torch.float32
            ),
            quaternion=torch.as_tensor(
                targets.root_quaternion, device="cuda", dtype=torch.float32
            ),
        )
        return GoalToolPose.from_poses(
            poses, ordered_tool_frames=self.ik.tool_frames, num_goalset=1
        )

    def current_state(
        self, position: torch.Tensor, velocity: torch.Tensor
    ) -> JointState:
        """显式 dt/速度激活源码中相对 current_state 的正则和限速。"""
        return JointState(
            # 当前 cuRobo registry 会保留首个输入并在后续 copy_，必须隔离外部状态。
            position=position[None].clone(),
            velocity=velocity[None].clone(),
            joint_names=self.backend.joint_names,
            dt=torch.tensor([self.dt], device="cuda", dtype=torch.float32),
        )

    def warmup(self, goal: GoalToolPose) -> None:
        """首次编译和图捕获只执行一次，单独记录而不混入生成吞吐。"""
        if self.warmup_s is not None:
            return
        goal = goal.clone()
        q = self.initial_seed.clone()
        nominal_before = self.backend.nominal.clone()
        initial_before = self.initial_seed.clone()
        generator = torch.Generator(device="cuda").manual_seed(8701)
        seeds = q.expand(self.seed_count, -1).contiguous().clone()
        noise = 0.002 * torch.randn(seeds.shape, device="cuda", generator=generator)
        noise[:, self.linear] *= 0.1
        noise[:, self.upper_body] = 0
        seeds += noise
        seeds[0] = q
        seeds[1] = q
        seeds = torch.maximum(
            torch.minimum(seeds, self.backend.upper), self.backend.lower
        )[None].contiguous()
        state = self.current_state(q, torch.zeros_like(q))
        torch.cuda.synchronize()
        start = perf_counter()
        calls = []
        for _ in range(3):
            call_start = perf_counter()
            self.ik.solve_pose(
                goal,
                current_state=state,
                seed_config=seeds,
                return_seeds=self.candidates,
            )
            torch.cuda.synchronize()
            calls.append(perf_counter() - call_start)
        self.warmup_s = perf_counter() - start
        self.first_call_s = calls[0]
        self.additional_warmup_s = sum(calls[1:])
        if not torch.equal(self.backend.nominal, nominal_before) or not torch.equal(
            self.initial_seed, initial_before
        ):
            raise RuntimeError("IK 预热覆写了外部名义状态")

    def profile_kernels(self, goal: GoalToolPose) -> float:
        """仅用代表性预热调用统计设备内核总时间，不导出 profiler trace。"""
        self.warmup(goal)
        goal = goal.clone()
        state = self.current_state(
            self.backend.nominal, torch.zeros_like(self.backend.nominal)
        )
        seeds = self.backend.nominal.expand(1, self.seed_count, -1).contiguous().clone()
        with torch.profiler.profile(
            acc_events=True,
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        ) as profile:
            torch.cuda.synchronize()
            profile_start = perf_counter()
            for _ in range(3):
                self.ik.solve_pose(
                    goal,
                    current_state=state,
                    seed_config=seeds,
                    return_seeds=self.candidates,
                )
            torch.cuda.synchronize()
            self.kernel_profile_wall_ms = 1000 * (perf_counter() - profile_start) / 3
        # 排除 GPU 上的 NVTX 用户区间，避免把嵌套求解范围当作内核重复累计。
        device_events = [
            event
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and not event.is_user_annotation
        ]
        self.kernel_event_count = len(device_events)
        total_us = sum(event.self_device_time_total for event in device_events)
        self.kernel_profile_ms = total_us / 3000
        if not torch.equal(self.backend.nominal, self._nominal_snapshot):
            raise RuntimeError("IK profiler 覆写了外部名义状态")
        return self.kernel_profile_ms

    def solve(
        self,
        targets,
        command,
        config,
        scenario: str,
        strategy: str = "warm",
        com_target: torch.Tensor | None = None,
    ) -> MotionReference:
        """重建完整序列；未解决帧以 NaN 和失败掩码保留，不删除也不复制旧解。"""
        if com_target is not None:
            raise NotImplementedError("M2 仅诊断 CoM；联合目标留给 M3")
        if strategy not in ("warm", "independent"):
            raise ValueError("初始化策略只能为 warm 或 independent")
        import curobo

        # 也隔离目标缓存，防止原生 registry 覆写整条轨迹的首个 view。
        all_goals = self.goals(targets)
        self.warmup(all_goals[0].clone())
        backend = self.backend
        count = len(targets.time)
        q = torch.full((count, len(backend.joint_names)), float("nan"), device="cuda")
        success, first_success = (
            np.zeros(count, dtype=bool),
            np.zeros(count, dtype=bool),
        )
        attempts, selected = np.zeros(count, dtype=int), np.full(count, -1, dtype=int)
        wall_ms, event_ms = np.zeros(count), np.zeros(count)
        native_count = np.zeros(count, dtype=int)
        best_errors = np.full((count, 4), np.nan)
        native_feasible = np.zeros((count, self.candidates), bool)
        native_errors = np.full((count, self.candidates, 2), np.nan)
        failed_candidates = np.full(
            (count, self.candidates, len(backend.joint_names)), np.nan
        )
        previous, velocity = (
            self.initial_seed.clone(),
            torch.zeros_like(backend.nominal),
        )
        generator = torch.Generator(device="cuda").manual_seed(8701)
        start_event, end_event = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        velocity_limits = torch.as_tensor(
            backend.model.velocity_limits, device="cuda", dtype=torch.float32
        )
        reconstruction_start = perf_counter()
        for i in range(count):
            goal = all_goals[i].clone()
            goal_many = GoalToolPose(
                tool_frames=goal.tool_frames,
                position=goal.position.expand(
                    self.candidates, -1, -1, -1, -1
                ).contiguous(),
                quaternion=goal.quaternion.expand(
                    self.candidates, -1, -1, -1, -1
                ).contiguous(),
            )
            state = self.current_state(previous, velocity)
            candidates = previous[None].expand(self.candidates, -1)
            for attempt in range(2):
                attempts[i] += 1
                if strategy == "warm":
                    center = previous.clone()
                    noise = 0.002 if attempt == 0 else 0.025
                else:
                    center = backend.nominal.clone()
                    center[self.linear] = torch.as_tensor(
                        targets.root_position[i], device="cuda", dtype=torch.float32
                    )
                    center[backend.joint_names.index("root_yaw")] = float(
                        2
                        * np.arctan2(
                            targets.root_quaternion[i, 3], targets.root_quaternion[i, 0]
                        )
                    )
                    noise = 0.06 if attempt == 0 else 0.12
                seeds = center.expand(self.seed_count, -1).clone()
                perturb = noise * torch.randn(
                    seeds.shape, device="cuda", generator=generator
                )
                perturb[:, self.linear] *= 0.1
                # 手臂不添加随机扰动，并通过预测种子和候选评分约束冗余姿态漂移。
                perturb[:, self.upper_body] = 0
                seeds += perturb
                if strategy == "warm":
                    seeds[0] = previous
                    seeds[1] = previous + velocity * self.dt
                    seeds[1, self.upper_body] = backend.nominal[self.upper_body]
                    if i:
                        seeds[2] = previous
                        seeds[2, self.linear] += torch.as_tensor(
                            targets.root_position[i] - targets.root_position[i - 1],
                            device="cuda",
                            dtype=torch.float32,
                        )
                    if attempt:
                        # 第二次调用从上次近解继续迭代，同时保留名义站姿恢复种子。
                        finite_candidates = torch.isfinite(candidates).all(dim=-1)
                        for j in range(self.candidates):
                            if bool(finite_candidates[j]):
                                seeds[3 + j] = candidates[j]
                        seeds[-1] = backend.nominal
                        seeds[-1, self.linear] = torch.as_tensor(
                            targets.root_position[i], device="cuda", dtype=torch.float32
                        )
                seeds = torch.maximum(
                    torch.minimum(seeds, backend.upper), backend.lower
                )[None].contiguous()
                torch.cuda.synchronize()
                start_event.record()
                start = perf_counter()
                result = self.ik.solve_pose(
                    goal,
                    current_state=state,
                    seed_config=seeds,
                    return_seeds=self.candidates,
                )
                end_event.record()
                torch.cuda.synchronize()
                wall_ms[i] += 1000 * (perf_counter() - start)
                event_ms[i] += start_event.elapsed_time(end_event)
                candidates = result.solution[0].clone()
                errors = backend.errors(candidates, goal_many)
                native_count[i] = int(result.success.sum().item())
                native_feasible[i] = result.feasible[0].cpu().numpy()
                native_errors[i, :, 0] = result.position_error[0].cpu().numpy()
                native_errors[i, :, 1] = result.rotation_error[0].cpu().numpy()
                best = int(errors["feet_m"].max(dim=-1).values.argmin().item())
                best_errors[i] = [
                    *errors["feet_m"][best].cpu().tolist(),
                    errors["torso_rad"][best].item(),
                    (candidates[best, self.motor] - previous[self.motor])
                    .abs()
                    .max()
                    .item(),
                ]
                valid = result.success.reshape(-1).clone() & errors["finite"]
                valid &= (errors["feet_m"].max(dim=-1).values <= 0.001) & (
                    errors["feet_rad"].max(dim=-1).values <= 0.01
                )
                valid &= (
                    (errors["torso_rad"] <= 0.01)
                    & (errors["limit_rad"] <= 1e-6)
                    & (errors["translation_limit_m"] <= 1e-6)
                )
                prior_distance = torch.linalg.vector_norm(
                    candidates[:, self.linear]
                    - torch.as_tensor(
                        targets.root_position[i], device="cuda", dtype=torch.float32
                    ),
                    dim=-1,
                )
                valid &= prior_distance <= 0.01
                delta = candidates - previous
                implied_velocity = delta / self.dt
                if i:
                    valid &= (
                        implied_velocity[:, self.motor].abs() <= velocity_limits + 1e-4
                    ).all(dim=-1)
                    valid &= delta[:, self.motor].abs().max(dim=-1).values <= 0.12
                # 只在原始合格解之间选取，不对关节位置做滤波或投影修补。
                score = delta[:, self.motor].square().sum(dim=-1)
                score += 0.25 * (
                    delta[:, self.motor] - velocity[self.motor] * self.dt
                ).square().sum(dim=-1)
                score += 0.02 * (
                    candidates[:, self.upper_body] - backend.nominal[self.upper_body]
                ).square().sum(dim=-1)
                score += (
                    (
                        candidates[:, self.linear]
                        - torch.as_tensor(
                            targets.root_position[i], device="cuda", dtype=torch.float32
                        )
                    )
                    .square()
                    .sum(dim=-1)
                )
                score[~valid] = torch.inf
                if bool(valid.any()):
                    index = int(score.argmin().item())
                    q[i] = candidates[index]
                    velocity = (q[i] - previous) / self.dt
                    previous = q[i].clone()
                    selected[i], success[i], first_success[i] = (
                        index,
                        True,
                        attempt == 0,
                    )
                    break
            if not success[i]:
                failed_candidates[i] = candidates.cpu().numpy()
                if np.count_nonzero(~success[: i + 1]) <= 3:
                    print(
                        f"{scenario}: 帧{i} t={targets.time[i]:.3f}s 未解决，native={native_count[i]}，候选最佳[脚L/脚R/胸部/Δq]={best_errors[i].tolist()}",
                        flush=True,
                    )
        torch.cuda.synchronize()
        reconstruction_s = perf_counter() - reconstruction_start
        root = np.full((count, 3), np.nan)
        root_q = np.full((count, 4), np.nan)
        feet = np.full((count, 2, 3), np.nan)
        feet_q = np.full((count, 2, 4), np.nan)
        com = np.full((count, 3), np.nan)
        valid_indices = np.flatnonzero(success)
        torch.cuda.synchronize()
        start = perf_counter()
        if len(valid_indices):
            state = backend.fk(q[valid_indices]).clone()
            torch.cuda.synchronize()
            root[valid_indices] = (
                state.tool_poses[backend.model.base].position.cpu().numpy()
            )
            root_q[valid_indices] = (
                state.tool_poses[backend.model.base].quaternion.cpu().numpy()
            )
            for foot, link in enumerate(backend.model.feet):
                feet_q[valid_indices, foot] = (
                    state.tool_poses[link].quaternion.cpu().numpy()
                )
                feet[valid_indices, foot] = targets.raw_reference.sole_positions(
                    state.tool_poses[link].position.cpu().numpy(),
                    feet_q[valid_indices, foot],
                    foot,
                )
            com[valid_indices] = state.robot_com[:, 0, :3].cpu().numpy()
            root_q[valid_indices] = continuous_quaternions(root_q[valid_indices])
            for foot in range(2):
                feet_q[valid_indices, foot] = continuous_quaternions(
                    feet_q[valid_indices, foot]
                )
        com_s = perf_counter() - start
        if not torch.equal(backend.nominal, self._nominal_snapshot) or not torch.equal(
            self.initial_seed, self._initial_snapshot
        ):
            raise RuntimeError("连续 IK 覆写了外部名义状态")
        motors = backend.physical_q(q)
        metadata = {
            "schema_version": "roban_motion_v2",
            "robot_model": "roban_s22_0901",
            "joint_names": backend.model.joint_names,
            "frame": "world_Z_up_m",
            "quaternion_order": "wxyz",
            "sample_rate_hz": config.sample_rate,
            "curobo_version": curobo.__version__,
            "scenario": scenario,
            "initialization_strategy": strategy,
            "solver_joint_names": backend.joint_names,
            "returned_candidates": self.candidates,
            "internal_lm_seeds": self.seed_count,
            "root_prior_deadband_m": 0.001,
            "root_prior_physical_deadband_m": 0.001 / 0.3,
            "root_prior_axis_scale": 0.3,
            "initial_seed": self.initial_seed.cpu().numpy(),
            "ik_position_tolerance_m": 5e-4,
            "ik_orientation_tolerance_rad": 1e-3,
            "seed_velocity_weight": 1e-8,
            "seed_acceleration_weight": 1e-9,
            "recovery_budget": 2,
            "initialization_s": self.initialization_s,
            "first_call_warmup_s": self.warmup_s,
            "first_call_compile_capture_s": self.first_call_s,
            "additional_warmup_s": self.additional_warmup_s,
            "reconstruction_s": reconstruction_s,
            "ik_call_s": wall_ms.sum() / 1000,
            "ik_device_span_s": event_ms.sum() / 1000,
            "fk_com_and_transfer_s": com_s,
        }
        metadata.update(
            {
                "foot_frame": "sole_projection_of_link_origin",
                "sole_offset_local": targets.raw_reference.sole_offset,
                "nominal_root_height": targets.raw_reference.root_position[2],
                "nominal_sole_position": targets.raw_reference.foot_position,
                "nominal_hip_offset": targets.raw_reference.hip_offset,
                "hip_ankle_reach": targets.raw_reference.hip_ankle_reach,
                "gait_convention": "alternating_TD_Hz; foot_period=2/f; swing=2*r/f; nominal_v=L*f",
                "joint_derivative_convention": "forward intervals; acceleration central second difference; endpoint nearest copy",
                "support_weight_semantics": "planned C2 confidence, zero in swing, not measured force",
            }
        )
        for prefix, values in (
            ("command_", asdict(command)),
            ("effective_", asdict(targets.actual_command)),
            ("config_", asdict(config)),
            ("timing_", targets.timings),
        ):
            metadata.update({prefix + name: value for name, value in values.items()})
        diagnostics = {
            "ik_success": success,
            "ik_first_success": first_success,
            "ik_attempts": attempts,
            "ik_native_success_count": native_count,
            "ik_native_feasible": native_feasible,
            "ik_native_errors": native_errors,
            "ik_failed_candidates": failed_candidates,
            "ik_best_candidate_errors": best_errors,
            "ik_selected_candidate": selected,
            "ik_wall_ms": wall_ms,
            "ik_device_span_ms": event_ms,
            "root_prior_position": targets.root_position,
            "root_prior_quaternion": targets.root_quaternion,
            "left_target_position": targets.left_foot_position,
            "right_target_position": targets.right_foot_position,
            "left_target_quaternion": targets.left_foot_quaternion,
            "right_target_quaternion": targets.right_foot_quaternion,
            "solver_joint_position": q.cpu().numpy(),
            "swing_id": targets.swing_id,
            "step_foot_id": np.array([s.foot_id for s in targets.steps], dtype="U5"),
            "step_lift_off_time": np.array([s.lift_off_time for s in targets.steps]),
            "step_touchdown_time": np.array([s.touchdown_time for s in targets.steps]),
            "step_target_position": np.array(
                [s.target_position for s in targets.steps]
            ).reshape(-1, 3),
            "step_target_quaternion": np.array(
                [s.target_quaternion for s in targets.steps]
            ).reshape(-1, 4),
        }
        diagnostics.update(targets.root_diagnostics)
        diagnostics["right_gait_phase"] = targets.right_phase
        return MotionReference(
            targets.time,
            root,
            root_q,
            motors,
            joint_derivatives(motors, targets.time)[0],
            feet[:, 0],
            feet_q[:, 0],
            feet[:, 1],
            feet_q[:, 1],
            com,
            targets.left_contact,
            targets.right_contact,
            targets.left_support_weight,
            targets.right_support_weight,
            targets.gait_phase,
            metadata,
            diagnostics,
        )
