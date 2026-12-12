"""M8.2 Goal-first 三维足步与随机步态指令采样器。

根据 Roban 足底真实碰撞尺寸、双足间距与腿长可达域，
从随机步态指令（直行、转向、步幅/步频、连续升降、交替/随机高度、动态改令）
生成合法三维 Footstep 与对应支撑柱参数，并记录提议/接受/拒绝分布。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import cos, radians, sin
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GaitCommandSpec:
    """单段 Goal-first 步态指令定义。"""

    mode: str
    step_length: float
    step_frequency: float
    yaw_rate: float = 0.0
    delta_z_range: tuple[float, float] = (0.0, 0.0)
    foot_yaw_deg: float = 0.0
    radius_range: tuple[float, float] = (0.135, 0.175)
    num_steps: int = 10
    first_foot: int = 0
    stop_at_end: bool = True
    source_category: int = -1  # 记录原始课程，避免从高度反推类别


@dataclass(frozen=True)
class SamplerTailState:
    """步态序列末尾的精确双足、航向与活跃柱状态，用于无跳变流式续采与运行期动态改令。"""

    center_xy: tuple[float, float]
    heading: float
    feet_xy: tuple[tuple[float, float], tuple[float, float]]
    feet_z: tuple[float, float]
    feet_yaw: tuple[float, float]
    last_top_z: float
    next_foot: int
    prev_touchdown: int
    active_cyls: tuple[tuple[tuple[float, float], float, float], ...]


@dataclass(frozen=True)
class PlannedStep:
    """单个通过全部几何/可达/重叠校验的三维足步与对应支撑柱描述。"""

    index: int
    foot: int
    sole_xyz: tuple[float, float, float]
    yaw: float
    liftoff: int
    touchdown: int
    cyl_center_xy: tuple[float, float]
    cyl_top_z: float
    cyl_radius: float
    delta_z: float
    step_length_used: float
    step_frequency_used: float
    tail_state: SamplerTailState | None = None


@dataclass
class SamplingStats:
    """记录采样提议分布、接受分布、拒绝原因与重采样次数，避免训练分布隐式退化。"""

    proposals: list[dict[str, float]] = field(default_factory=list)
    accepted: list[dict[str, float]] = field(default_factory=list)
    reject_reasons: Counter = field(default_factory=Counter)
    resamples_per_step: list[int] = field(default_factory=list)
    failed_steps: int = 0

    def summary(self) -> dict[str, Any]:
        n_prop = len(self.proposals)
        n_acc = len(self.accepted)
        return {
            "total_proposals": n_prop,
            "total_accepted": n_acc,
            "acceptance_rate": (n_acc / n_prop) if n_prop else 0.0,
            "failed_steps": self.failed_steps,
            "mean_resamples": float(np.mean(self.resamples_per_step)) if self.resamples_per_step else 0.0,
            "reject_reasons": dict(self.reject_reasons),
        }


class GoalFirstSampler:
    """基于 Roban 几何约束的 Goal-first 三维足步采样器。"""

    def __init__(self, cfg: dict[str, Any]):
        rob = cfg["robot"]
        smp = cfg["sampler"]
        pool = cfg["cylinder_pool"]

        self.sole_center_offset = np.asarray(rob["sole_center_offset_xy_m"], dtype=float)
        self.sole_circumradius = float(rob["sole_circumradius_m"])
        self.stance_width = float(rob["stance_width_m"])
        self.foot_clearance = float(rob["foot_clearance_m"])

        self.step_length_range = tuple(float(x) for x in smp["step_length_m"])
        self.step_freq_range = tuple(float(x) for x in smp["step_frequency_hz"])
        self.rel_height_range = tuple(float(x) for x in smp["relative_step_height_m"])
        self.foot_yaw_deg_range = tuple(float(x) for x in smp["foot_yaw_deg"])
        self.yaw_rate_range = tuple(float(x) for x in smp["turn_yaw_rate_rad_s"])
        self.radius_range = tuple(float(x) for x in smp["cylinder_radius_m"])
        self.min_edge_margin = float(smp["min_edge_margin_m"])
        self.min_cyl_gap = float(smp["min_cylinder_gap_m"])
        self.max_cum_z = float(smp["max_cumulative_height_m"])
        self.min_cum_z = float(smp["min_cumulative_height_m"])
        self.max_3d_disp = float(smp["max_3d_swing_disp_m"])
        self.max_stance_x = float(smp["max_stance_x_span_m"])
        self.min_stance_y = float(smp["min_stance_y_gap_m"])
        self.max_resamples = int(smp["max_resamples_per_step"])

        self.start_radius = float(pool["start_platform_radius_m"])
        # 完整支撑 Roban 足底所需的最小圆柱半径
        self.min_valid_radius = self.sole_circumradius + self.min_edge_margin

    def _sole_to_cyl_center(self, sole_xy: np.ndarray, heading: float) -> np.ndarray:
        """将足底原点 XY 偏移至足底几何中心，以最小半径完整包络 Roban 不对称足底。"""
        c, s = cos(heading), sin(heading)
        ox, oy = self.sole_center_offset
        return sole_xy + np.array([c * ox - s * oy, s * ox + c * oy], dtype=float)

    def _check_overlap(
        self,
        cyl_xy: np.ndarray,
        top_z: float,
        cand_r: float,
        existing: list[tuple[np.ndarray, float, float]],
        *,
        allow_coplanar_union: bool = False,
    ) -> tuple[bool, float]:
        """检查新支撑柱与已有共存柱子的几何关系；必要时在合法最小半径内自动裁剪半径防重叠。"""
        r_use = cand_r
        for old_xy, old_z, old_r in existing:
            dist = float(np.linalg.norm(cyl_xy - old_xy))
            same_height = abs(top_z - old_z) <= 1e-4
            if same_height and allow_coplanar_union:
                continue
            need = r_use + old_r + self.min_cyl_gap
            if dist < need:
                # 优先尝试在 [min_valid_radius, cand_r] 内收缩新柱半径以消除重叠
                max_fit = dist - old_r - self.min_cyl_gap
                if max_fit >= self.min_valid_radius:
                    r_use = min(r_use, max_fit)
                elif same_height and dist >= self.min_valid_radius:
                    # 仅同高邻接允许共面合并（收步/极短步幅），异高严格禁止重叠
                    continue
                else:
                    return False, cand_r
        return True, r_use

    def _sample_delta_z(self, mode: str, step_idx: int, dz_range: tuple[float, float], rng: np.random.Generator) -> float:
        """按工况模式采样当前步相对上一支撑面的高度差。"""
        lo, hi = dz_range
        if mode in ("flat_straight", "variable_gait", "turn_left", "turn_right"):
            return 0.0
        if mode == "continuous_up":
            return float(rng.uniform(max(0.010, lo), max(0.015, hi)))
        if mode == "continuous_down":
            return float(rng.uniform(min(-0.015, lo), min(-0.010, hi)))
        if mode == "alternating_height":
            mag = float(rng.uniform(max(0.015, abs(lo) * 0.5), max(abs(lo), abs(hi), 0.025)))
            return mag if (step_idx % 2 == 0) else -mag
        # random_height / mixed / dynamic_command
        return float(rng.uniform(lo, hi))

    def sample_sequence(
        self,
        spec: GaitCommandSpec,
        rng: np.random.Generator,
        *,
        start_pose: tuple[np.ndarray, float] | None = None,
        tail_state: SamplerTailState | None = None,
        start_tick: int = 28,
        stats: SamplingStats | None = None,
        command_switch: tuple[int, GaitCommandSpec] | None = None,
    ) -> tuple[list[PlannedStep], SamplingStats]:
        """根据步态指令与 Roban 约束采样整条三维足步与支撑柱序列。"""
        if stats is None:
            stats = SamplingStats()

        half_w = 0.5 * self.stance_width
        if tail_state is not None:
            # 从精确尾步状态无缝续接（保留真实双足位置、高度、偏航及最近活跃柱集合）
            center_xy = np.array(tail_state.center_xy, dtype=float)
            heading = float(tail_state.heading)
            feet_xy = [np.array(tail_state.feet_xy[0], dtype=float), np.array(tail_state.feet_xy[1], dtype=float)]
            feet_z = [float(tail_state.feet_z[0]), float(tail_state.feet_z[1])]
            feet_yaw = [float(tail_state.feet_yaw[0]), float(tail_state.feet_yaw[1])]
            active_cyls: list[tuple[np.ndarray, float, float]] = [
                (np.array(c[0], dtype=float), float(c[1]), float(c[2])) for c in tail_state.active_cyls
            ]
            cur_tick = max(int(start_tick), int(tail_state.prev_touchdown) + 4)
            prev_touchdown = int(tail_state.prev_touchdown)
            last_top_z = float(tail_state.last_top_z)
            first_foot = int(tail_state.next_foot)
            from_standing = False
        else:
            # 初始双足位置与共面起始支撑柱
            if start_pose is None:
                center_xy = np.array([0.0, 0.0], dtype=float)
                heading = 0.0
                start_z = 0.0
            else:
                center_xy = np.asarray(start_pose[0][:2], dtype=float).copy()
                start_z = float(start_pose[0][2])
                heading = float(start_pose[1])

            c0, s0 = cos(heading), sin(heading)
            feet_xy = [
                center_xy + np.array([-s0 * half_w, c0 * half_w], dtype=float),
                center_xy + np.array([s0 * half_w, -c0 * half_w], dtype=float),
            ]
            feet_z = [start_z, start_z]
            feet_yaw = [heading, heading]

            # 初始双足各自脚下的共面起始支撑柱（r=0.128 m，覆盖 0.110 m 足底并留 1.8 cm 裕量）
            init_r = 0.128
            active_cyls = [
                (self._sole_to_cyl_center(feet_xy[0], heading), start_z, init_r),
                (self._sole_to_cyl_center(feet_xy[1], heading), start_z, init_r),
            ]
            cur_tick = int(start_tick)
            prev_touchdown = cur_tick - 6
            last_top_z = start_z
            first_foot = int(spec.first_foot)
            from_standing = start_pose is None

        steps: list[PlannedStep] = []
        cur_spec = spec

        # 仅在纯平地序列末尾插入并脚收步；三维变高序列直接在最终双支撑柱上自然停稳，避免收步柱与前一步异高柱重叠
        has_height_var = (abs(spec.delta_z_range[0]) > 1e-6) or (abs(spec.delta_z_range[1]) > 1e-6)
        do_closing = spec.stop_at_end and (not has_height_var)
        extra_launch = 1 if from_standing else 0
        total_steps = spec.num_steps + extra_launch + (1 if do_closing else 0)
        for i in range(total_steps):
            if command_switch is not None and i == command_switch[0] + extra_launch:
                cur_spec = command_switch[1]
            is_launch = from_standing and (i == 0)
            is_closing = do_closing and (i == total_steps - 1)
            side = (first_foot + i) % 2
            other = 1 - side

            accepted_step: PlannedStep | None = None
            draws = 0
            for attempt in range(self.max_resamples):
                draws += 1
                # 1) 提议步幅、步频、转向角、高度差、足偏航扰动、柱半径
                if is_closing:
                    step_len = 0.0
                    freq = cur_spec.step_frequency
                    yaw_rate = 0.0
                    dz = 0.0
                    yaw_pert = 0.0
                else:
                    if cur_spec.mode == "variable_gait":
                        step_len = float(rng.uniform(*self.step_length_range))
                        freq = float(rng.uniform(*self.step_freq_range))
                    else:
                        step_len = float(cur_spec.step_length)
                        freq = float(cur_spec.step_frequency)
                    yaw_rate = 0.0 if is_launch else float(cur_spec.yaw_rate)
                    dz = 0.0 if is_launch else self._sample_delta_z(cur_spec.mode, i - extra_launch, cur_spec.delta_z_range, rng)
                    yaw_pert = 0.0 if is_launch else (radians(float(rng.uniform(-cur_spec.foot_yaw_deg, cur_spec.foot_yaw_deg))) if cur_spec.foot_yaw_deg > 0 else 0.0)

                cand_r = float(rng.uniform(*cur_spec.radius_range))
                period = max(25, int(round(50.0 / max(freq, 0.25))))
                # 限制单步摆动期 <= 46 帧，确保 [0.6, 1.0] Hz 全频段在 86/26 窗口内均留足 >=13 帧批提交缓冲
                swing_dur = min(46, max(18, int(round(period * 0.72))))
                ds_dur = max(4, period - swing_dur)
                liftoff = max(cur_tick, prev_touchdown + ds_dur)
                touchdown = liftoff + swing_dur

                # 沿当前航向前进并转向
                d_yaw = yaw_rate * (period * 0.02)
                new_heading = heading + d_yaw
                mid_yaw = heading + 0.5 * d_yaw
                new_center = center_xy + step_len * np.array([cos(mid_yaw), sin(mid_yaw)], dtype=float)

                # 左右足相对中心横向偏移 ±stance_width/2
                lat_sign = 1.0 if side == 0 else -1.0
                cn, sn = cos(new_heading), sin(new_heading)
                sole_xy = new_center + lat_sign * half_w * np.array([-sn, cn], dtype=float)
                foot_yaw = new_heading + yaw_pert
                top_z = last_top_z + dz
                cyl_xy = self._sole_to_cyl_center(sole_xy, foot_yaw)

                prop_rec = {
                    "step_length": step_len,
                    "step_frequency": freq,
                    "yaw_rate": yaw_rate,
                    "delta_z": dz,
                    "foot_yaw_deg": float(np.degrees(yaw_pert)),
                    "radius": cand_r,
                    "top_z": top_z,
                    "mode_id": float(hash(cur_spec.mode) % 1000),
                }
                stats.proposals.append(prop_rec)

                # 2) 严格检查：累计高度边界
                if not (self.min_cum_z <= top_z <= self.max_cum_z):
                    stats.reject_reasons["cumulative_height"] += 1
                    continue

                # 3) 严格检查：足底完整支撑
                if cand_r < self.min_valid_radius:
                    stats.reject_reasons["foot_support"] += 1
                    continue

                # 4) 严格检查：接触时序合法性
                if liftoff <= prev_touchdown or touchdown - liftoff < 16 or touchdown - liftoff > 58:
                    stats.reject_reasons["contact_timing"] += 1
                    continue

                # 5) 严格检查：运动学可达性与防交叉脚
                stance_xy = feet_xy[other]
                stance_z = feet_z[other]
                old_xy = feet_xy[side]
                old_z = feet_z[side]
                rel_xy = sole_xy - stance_xy
                # 投影到新航向局部坐标系
                local_x = cn * rel_xy[0] + sn * rel_xy[1]
                local_y = -sn * rel_xy[0] + cn * rel_xy[1]
                swing_disp = float(np.linalg.norm(np.array([sole_xy[0] - old_xy[0], sole_xy[1] - old_xy[1], top_z - old_z])))
                rel_z_stance = abs(top_z - stance_z)
                if (
                    abs(local_x) > self.max_stance_x
                    or lat_sign * local_y < self.min_stance_y
                    or swing_disp > self.max_3d_disp
                    or rel_z_stance > 0.065
                ):
                    stats.reject_reasons["kinematic_reach"] += 1
                    continue

                # 6) 严格检查：相邻支撑柱防不合法重叠（异高严格无重叠）
                # 仅检查最近共存的 6 根柱子
                overlap_ok, final_r = self._check_overlap(
                    cyl_xy, top_z, cand_r, active_cyls[-6:], allow_coplanar_union=is_closing
                )
                if not overlap_ok:
                    stats.reject_reasons["cylinder_overlap"] += 1
                    continue

                center_xy = new_center
                heading = new_heading
                feet_xy[side] = sole_xy
                feet_z[side] = top_z
                feet_yaw[side] = foot_yaw
                last_top_z = top_z
                prev_touchdown = touchdown
                cur_tick = touchdown
                active_cyls.append((cyl_xy, top_z, final_r))
                tail = SamplerTailState(
                    center_xy=(float(center_xy[0]), float(center_xy[1])),
                    heading=float(heading),
                    feet_xy=((float(feet_xy[0][0]), float(feet_xy[0][1])), (float(feet_xy[1][0]), float(feet_xy[1][1]))),
                    feet_z=(float(feet_z[0]), float(feet_z[1])),
                    feet_yaw=(float(feet_yaw[0]), float(feet_yaw[1])),
                    last_top_z=float(last_top_z),
                    next_foot=int(other),
                    prev_touchdown=int(prev_touchdown),
                    active_cyls=tuple(((float(c[0][0]), float(c[0][1])), float(c[1]), float(c[2])) for c in active_cyls[-6:]),
                )
                accepted_step = PlannedStep(
                    index=i,
                    foot=side,
                    sole_xyz=(float(sole_xy[0]), float(sole_xy[1]), float(top_z + self.foot_clearance)),
                    yaw=float(foot_yaw),
                    liftoff=liftoff,
                    touchdown=touchdown,
                    cyl_center_xy=(float(cyl_xy[0]), float(cyl_xy[1])),
                    cyl_top_z=float(top_z),
                    cyl_radius=float(final_r),
                    delta_z=float(dz),
                    step_length_used=float(step_len),
                    step_frequency_used=float(freq),
                    tail_state=tail,
                )
                stats.accepted.append(prop_rec | {"radius": float(final_r)})
                stats.resamples_per_step.append(draws)
                break

            if accepted_step is None:
                stats.failed_steps += 1
                break
            steps.append(accepted_step)

        return steps, stats

    def sample_random_command(
        self,
        rng: np.random.Generator,
        *,
        mode: str | None = None,
        num_steps: int = 10,
        current_z: float = 0.0,
        stop_at_end: bool = True,
    ) -> GaitCommandSpec:
        """采样一组随机步态指令，覆盖直行、转向、升降、交替及随机高度，并在高程接近边界时自动回折。"""
        modes = [
            "flat_straight",
            "variable_gait",
            "continuous_up",
            "continuous_down",
            "alternating_height",
            "random_height",
            "turn_left",
            "turn_right",
        ]
        if mode is None:
            if current_z > 0.20:
                modes = [m for m in modes if m != "continuous_up"] + ["continuous_down", "continuous_down"]
            elif current_z < -0.20:
                modes = [m for m in modes if m != "continuous_down"] + ["continuous_up", "continuous_up"]
            chosen = str(rng.choice(modes))
        else:
            chosen = mode
        step_len = float(rng.uniform(*self.step_length_range))
        step_freq = float(rng.uniform(*self.step_freq_range))
        yaw_rate = 0.0
        if chosen == "turn_left":
            yaw_rate = float(rng.uniform(0.08, self.yaw_rate_range[1]))
        elif chosen == "turn_right":
            yaw_rate = float(rng.uniform(self.yaw_rate_range[0], -0.08))
        elif chosen in ("random_height", "variable_gait"):
            yaw_rate = float(rng.uniform(-0.12, 0.12))

        if chosen == "continuous_up":
            dz_range = (0.015, min(0.035, self.rel_height_range[1]))
        elif chosen == "continuous_down":
            dz_range = (max(-0.035, self.rel_height_range[0]), -0.015)
        elif chosen in ("alternating_height", "random_height"):
            dz_range = (-0.030, 0.030)
        else:
            dz_range = (0.0, 0.0)

        yaw_deg = float(min(6.0, self.foot_yaw_deg_range[1])) if chosen in ("random_height", "alternating_height", "variable_gait") else 0.0
        return GaitCommandSpec(
            mode=chosen,
            step_length=step_len,
            step_frequency=step_freq,
            yaw_rate=yaw_rate,
            delta_z_range=dz_range,
            foot_yaw_deg=yaw_deg,
            radius_range=self.radius_range,
            num_steps=num_steps,
            first_foot=int(rng.integers(0, 2)),
            stop_at_end=stop_at_end,
        )
