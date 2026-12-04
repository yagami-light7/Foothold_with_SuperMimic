"""显式追加准备双支撑，保留 M2 相位、事件与轨迹的统一时间映射。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .gait import Schedule, SwingEvent


class SupportMode(IntEnum):
    """逻辑支撑状态；左右名称指支撑脚而非摆动脚。"""

    STANDING = 0
    PRE_SHIFT = 1
    LEFT_SINGLE_SUPPORT = 2
    DOUBLE_SUPPORT = 3
    RIGHT_SINGLE_SUPPORT = 4


@dataclass(frozen=True)
class ExtendedContactSchedule(Schedule):
    """与 M2 Schedule 兼容，额外携带准备时间及只读基线对齐映射。"""

    source_time: np.ndarray
    source_index: np.ndarray
    support_mode: np.ndarray
    pre_shift_duration: float

    def source_time_at(self, time):
        """连续查询原时间：准备段冻结于零，后续原轨迹整体平移。"""
        query = np.asarray(time, dtype=float)
        if not np.isfinite(query).all():
            raise ValueError("查询时间必须有限")
        if np.any(query < -1e-10) or np.any(query > self.time[-1] + 1e-10):
            raise ValueError("查询时间超出扩展参考区间")
        result = np.clip(query - self.pre_shift_duration, 0, self.source_time[-1])
        return float(result) if result.ndim == 0 else result

    def align_baseline(self, values: np.ndarray) -> np.ndarray:
        """对齐逐帧基线量，初始准备只保持第一帧，不进行 CoM 或全身优化。"""
        values = np.asarray(values)
        source_length = int(self.source_index[-1]) + 1
        if values.ndim == 0 or len(values) != source_length:
            raise ValueError(f"基线数组首维须与原时间一致：{source_length}")
        # 此映射适用于状态值；速度应由保持后的状态重新求导，不能视为已优化参考。
        return values[self.source_index].copy()


def extend_contact_schedule(
    schedule: Schedule, pre_shift_duration: float = 0.0
) -> ExtendedContactSchedule:
    """向上取整准备时长到原网格，不更改任意名义摆动或双支撑时长。"""
    duration = float(pre_shift_duration)
    time = np.asarray(schedule.time, dtype=float)
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("准备时长须为非负有限数")
    if (
        time.ndim != 1
        or len(time) < 3
        or not np.isfinite(time).all()
        or not math.isclose(time[0], 0.0, abs_tol=1e-10)
    ):
        raise ValueError("原接触时序必须从零开始并含至少三个有限样本")
    dt = float(time[1] - time[0])
    if dt <= 0 or not np.allclose(np.diff(time), dt, rtol=0, atol=1e-10):
        raise ValueError("准备扩展要求严格递增的等间隔原时间网格")
    if not schedule.contacts[0].all():
        raise ValueError("初始准备要求原轨迹首帧处于双支撑")
    # 浮点边界容差只消除已对齐时长的表示误差，不吞掉真实的短准备请求。
    grid_steps = duration / dt
    nearest = round(grid_steps)
    count = int(
        nearest if abs(grid_steps - nearest) < 1e-10 else math.ceil(grid_steps)
    )
    if duration > 0:
        count = max(count, 1)
    duration = count * dt
    source_index = np.concatenate((np.zeros(count, dtype=int), np.arange(len(time))))
    source_time = time[source_index].copy()
    extended_time = np.concatenate((np.arange(count) * dt, time + duration))

    def prepend(values, initial):
        values = np.asarray(values)
        return np.concatenate((np.full(count, initial, dtype=values.dtype), values))

    left = prepend(schedule.left_contact, True)
    right = prepend(schedule.right_contact, True)
    mode = np.full(len(extended_time), SupportMode.DOUBLE_SUPPORT, dtype=np.int8)
    mode[left & ~right] = SupportMode.LEFT_SINGLE_SUPPORT
    mode[right & ~left] = SupportMode.RIGHT_SINGLE_SUPPORT
    if schedule.steps:
        mode[extended_time >= schedule.steps[-1].touchdown_time + duration - 1e-10] = (
            SupportMode.STANDING
        )
    else:
        mode[:] = SupportMode.STANDING
    mode[:count] = SupportMode.PRE_SHIFT
    steps = tuple(
        SwingEvent(
            event.foot_id,
            event.lift_off_time + duration,
            event.touchdown_time + duration,
            event.step_index,
        )
        for event in schedule.steps
    )
    return ExtendedContactSchedule(
        time=extended_time,
        left_contact=left,
        right_contact=right,
        left_support_weight=prepend(schedule.left_support_weight, 1.0),
        right_support_weight=prepend(schedule.right_support_weight, 1.0),
        gait_phase=prepend(schedule.gait_phase, schedule.gait_phase[0]),
        right_phase=prepend(schedule.right_phase, schedule.right_phase[0]),
        swing_id=prepend(schedule.swing_id, -1),
        steps=steps,
        actual_command=schedule.actual_command,
        motion_start=schedule.motion_start + duration,
        motion_end=schedule.motion_end + duration,
        source_time=source_time,
        source_index=source_index,
        support_mode=mode,
        pre_shift_duration=duration,
    )
