"""初始化唯一的周期先验，并核对整个三次样条的实际速度极值。"""

from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline

from .m39_prior import TAU, _periodic_spline, build_prior


def _peak_derivative(spline):
    """逐段求二次导数多项式的端点及内部极值，避免采样漏掉窄峰。"""
    a, b, c = spline.derivative().c
    dt = np.diff(spline.x)[:, None]
    vertex = np.divide(-b, 2*a, out=np.zeros_like(b), where=a != 0)
    vertex = np.clip(vertex, 0., dt)
    points = (c, (a*dt+b)*dt+c, (a*vertex+b)*vertex+c)
    return np.maximum.reduce([abs(value).max(axis=0) for value in points])


def fixed_prior(robot, library, *, source="forward_012", standing="standing_011"):
    """保留原周期化，按关节只选择能通过原源速度峰值的最小接缝窗口。"""
    prior = build_prior(robot, library, preferred_clip=source, standing_clip=standing)
    duration = prior.source_time[-1]-prior.source_time[0]
    rate = TAU/duration
    raw_peak = _peak_derivative(CubicSpline(prior.phase_grid, prior.raw))[:21]
    widths = np.full(prior.raw.shape[1], .24)
    configured = np.zeros(21, dtype=bool)
    widths_to_try = [.24, *np.arange(.25, .601, .01), *np.arange(.23, .119, -.01)]
    for width in widths_to_try:
        candidate = _periodic_spline(prior.phase_grid, prior.raw, width*rate)
        passed = _peak_derivative(candidate)[:21] <= raw_peak+1e-7
        widths[:21][passed & ~configured] = width
        configured |= passed
        if configured.all():
            break
    if not configured.all():
        raise ValueError(f"{prior.source_clip} 周期化无法同时通过各关节原速度峰值")
    spline = _periodic_spline(prior.phase_grid, prior.raw, widths*rate)
    peak = _peak_derivative(spline)[:21]
    if np.any(peak > raw_peak+1e-7):
        raise ValueError("周期化后速度峰值核对失败")
    return replace(prior, spline=spline, selection=prior.selection | dict(
        requested_source_clip=source, channel_seam_width_s=widths,
        raw_joint_peak_rad_s=raw_peak*rate, periodic_joint_peak_rad_s=peak*rate,
    ))
