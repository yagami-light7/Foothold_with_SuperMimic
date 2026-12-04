"""统一四参数步态、单脚相位与连续支撑权重。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def smooth(value):
    """五次 C2 过渡；用于支撑权重，不解释为接触力。"""
    u = np.clip(value, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


@dataclass
class GaitParameters:
    step_length: float
    step_frequency: float
    swing_ratio: float
    wz: float

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("步态参数必须为有限数值")
        if self.step_frequency < 0 or not 0 < self.swing_ratio <= 0.5:
            raise ValueError("交替步频须非负，单脚摆动比例须位于 (0,0.5]")
        if self.step_frequency == 0 and (self.step_length != 0 or self.wz != 0):
            raise ValueError("零步频只支持步长和偏航速度均为零的站立")

    @property
    def standing(self):
        return self.step_length == 0 and self.wz == 0

    @property
    def step_period(self):
        return math.inf if self.step_frequency == 0 else 1 / self.step_frequency

    @property
    def gait_period(self):
        return 2 * self.step_period

    @property
    def swing_duration(self):
        return self.swing_ratio * self.gait_period


@dataclass(frozen=True)
class GaitConfig:
    """几何和起止时序配置；左右脚共用所有步态参数。"""

    duration: float = 5.0
    sample_rate: float = 50.0
    start_delay: float = 0.6
    end_delay: float = 0.6
    swing_height: float = 0.015
    max_yaw_per_step: float = 0.25
    first_swing: str = "left"

    def __post_init__(self):
        numeric = [v for v in vars(self).values() if isinstance(v, (int, float))]
        if not np.isfinite(numeric).all() or self.sample_rate != 50.0:
            raise ValueError("M2 要求有限配置和 50 Hz 采样")
        if self.duration <= 0 or round(self.duration * self.sample_rate) < 2:
            raise ValueError("参考至少需要三个样本")
        if not math.isclose(
            self.duration * self.sample_rate,
            round(self.duration * self.sample_rate),
            abs_tol=1e-8,
        ):
            raise ValueError("时长必须对齐采样网格")
        if (
            min(self.start_delay, self.end_delay, self.swing_height) < 0
            or self.start_delay + self.end_delay > self.duration
        ):
            raise ValueError("起止双支撑时长或摆高不合法")
        if not 0 < self.max_yaw_per_step <= math.pi / 2 or self.first_swing not in (
            "left",
            "right",
        ):
            raise ValueError("转角上限或首摆脚不合法")


@dataclass(frozen=True)
class SwingEvent:
    foot_id: str
    lift_off_time: float
    touchdown_time: float
    step_index: int


class PhaseManager:
    """累计交替步时钟 a；单脚相位为 a/2，两脚相差半周期。"""

    def __init__(self, swing_ratio=0.35, first_swing="left"):
        if not 0 < swing_ratio <= 0.5 or first_swing not in ("left", "right"):
            raise ValueError("相位参数不合法")
        self.swing_ratio, self.first = swing_ratio, int(first_swing == "right")
        self.phase, self.time = 0.0, 0.0

    @property
    def lift_phase(self):
        return 1 - 2 * self.swing_ratio

    @property
    def touch_phase(self):
        return 1.0

    def advance(self, dt, frequency):
        """变频时累计相位，不重置时钟；事件采用开左闭右区间。"""
        if not np.isfinite([dt, frequency]).all() or min(dt, frequency) < 0:
            raise ValueError("时间步和频率须为非负有限数")
        before, after = self.phase, self.phase + dt * frequency
        events = []
        if frequency:
            for k in range(math.floor(before) - 1, math.floor(after) + 1):
                foot = "left" if (k + self.first) % 2 == 0 else "right"
                for name, fraction in (
                    ("lift_off", self.lift_phase),
                    ("touchdown", self.touch_phase),
                ):
                    if before < k + fraction <= after:
                        events.append(
                            (
                                name,
                                foot,
                                self.time + (k + fraction - before) / frequency,
                            )
                        )
        self.phase, self.time = after, self.time + dt
        local = after % 1
        swing = (
            (math.floor(after) + self.first) % 2
            if self.lift_phase < local < self.touch_phase
            else -1
        )
        phase = (after / 2 + self.first * 0.5) % 1
        weights = np.ones(2)
        # 完整单脚周期内：摆动严格为零，支撑两端以五次曲线渐入渐出。
        for foot in (0, 1):
            a = (after + self.first - foot) % 2
            if self.lift_phase <= a <= self.touch_phase:
                weights[foot] = 0.0
            else:
                since = (a - self.touch_phase) % 2
                until = (self.lift_phase - a) % 2
                # 初始边界不继承负时间的虚构触地事件。
                previous_touch = after - since
                incoming = 1.0 if previous_touch <= 0 else smooth(since / 0.15)
                weights[foot] = float(incoming * smooth(until / 0.15))
        return {
            "gait_phase": phase,
            "left_phase": phase,
            "right_phase": (phase + 0.5) % 1,
            "phase_unwrapped": after / 2,
            "left_contact": swing != 0,
            "right_contact": swing != 1,
            "left_support_weight": weights[0],
            "right_support_weight": weights[1],
            "swing_id": swing,
            "events": tuple(sorted(events, key=lambda e: e[2])),
        }


@dataclass(frozen=True)
class Schedule:
    time: np.ndarray
    left_contact: np.ndarray
    right_contact: np.ndarray
    left_support_weight: np.ndarray
    right_support_weight: np.ndarray
    gait_phase: np.ndarray
    right_phase: np.ndarray
    swing_id: np.ndarray
    steps: tuple[SwingEvent, ...]
    actual_command: GaitParameters
    motion_start: float
    motion_end: float

    @property
    def contacts(self):
        return np.column_stack((self.left_contact, self.right_contact))


def build_schedule(command: GaitParameters, config: GaitConfig):
    """只生成完整摆动，首末保留双支撑；参数越界显式拒绝，不静默裁剪。"""
    command.__post_init__()
    if (
        command.step_frequency
        and abs(command.wz) / command.step_frequency > config.max_yaw_per_step
    ):
        raise ValueError("每交替步转角超过配置上限")
    time = (
        np.arange(round(config.duration * config.sample_rate) + 1) / config.sample_rate
    )
    clock = PhaseManager(command.swing_ratio, config.first_swing)
    period = command.step_period
    span = config.duration - config.start_delay - config.end_delay
    count = 0 if command.standing else math.floor((span + 1e-10) / period)
    if not command.standing and count == 0:
        raise ValueError("时长不足以完成一个交替步周期")
    end = config.start_delay + count * period if count else config.start_delay
    left, right = np.ones(len(time), bool), np.ones(len(time), bool)
    weights = np.ones((len(time), 2))
    phase = np.full(len(time), clock.first * 0.5)
    swing = np.full(len(time), -1, int)
    steps = []
    if count:
        elapsed = np.clip(time - config.start_delay, 0, count * period)
        phase = np.mod(elapsed * command.step_frequency / 2 + clock.first * 0.5, 1.0)
    for k in range(count):
        foot = (k + clock.first) % 2
        lo = config.start_delay + (k + clock.lift_phase) * period
        td = config.start_delay + (k + clock.touch_phase) * period
        steps.append(SwingEvent("left" if foot == 0 else "right", lo, td, k))
        mask = (time > lo + 1e-10) & (time < td - 1e-10)
        (left if foot == 0 else right)[mask] = False
        swing[mask] = foot
        ramp = 0.15 * period
        weight = np.where(
            time < lo,
            smooth((lo - time) / ramp),
            np.where(time > td, smooth((time - td) / ramp), 0.0),
        )
        weights[:, foot] = np.minimum(weights[:, foot], weight)
    return Schedule(
        time,
        left,
        right,
        weights[:, 0],
        weights[:, 1],
        phase,
        (phase + 0.5) % 1,
        swing,
        tuple(steps),
        command,
        config.start_delay,
        end,
    )
