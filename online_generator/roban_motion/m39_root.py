"""从持续足步中心线和周期局部姿态重建全局浮根导向。"""

import numpy as np

from .footstep import quaternion_multiply, rotate_xy, yaw_quaternion
from .m36_root import reconstruct_root_guide


def _smooth_center(pose, half_width=10):
    """小范围预瞄连续中心线，去掉命令生效处的平移与角速度折点。"""
    offsets = np.arange(-half_width, half_width + 1)
    kernel = .5 + .5*np.cos(np.pi*offsets/half_width)
    kernel /= kernel.sum()
    padded = np.pad(pose, ((half_width, half_width), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(axis, kernel, mode="valid") for axis in padded.T])


def _local_root_xy(foot, prior, standing):
    """后退时按运动方向镜像躯干纵向偏置，横向摆动和源关节保持原相位。"""
    starts = foot["step_start_frame"]
    lengths = foot["active_command"][starts, 0]
    signed = np.flatnonzero(lengths != 0.)
    if not np.any(lengths < 0.):
        return prior["root_local_xy"]
    # 零步长和收步承接最近一次方向，平滑权重避免直接切换时姿态导向跳变。
    direction = np.zeros((len(foot["time"]), 1))
    for i in signed:
        direction[starts[i]:] = lengths[i] < 0.
    weight = _smooth_center(direction)[:, 0]
    result = prior["root_local_xy"].copy()
    result[:, 0] += 2*weight*(standing["root_local_xy"][0]-result[:, 0])
    return result


def continuous_root_guide(foot, prior, standing, solver, preview_fraction):
    """重复的是局部姿态，世界根导向通过连续足锚与原 TCRS 一次重建。"""
    center = foot["center_pose"]
    source_center = _smooth_center(center)
    source_center[0] = center[0]
    heading = source_center[:, 2]
    target_feet, target_q = foot["position"], foot["quaternion"]
    ground = foot["support_height"]
    weights = foot["support_weight"]
    support_z = np.sum(weights*ground, axis=1)/weights.sum(axis=1)
    height = prior["root_height"] + support_z
    roots = np.column_stack((source_center[:, :2] + rotate_xy(_local_root_xy(foot, prior, standing), heading), height))
    root_q = quaternion_multiply(yaw_quaternion(heading), prior["root_local_quaternion"])
    initial = standing["root_position"], standing["root_quaternion"]
    roots[0], root_q[0] = initial

    # 以从平滑中心线预测的落脚为源锚，用原 SE(2) 预瞄消除与实际落脚的偏差。
    source_feet, source_q = target_feet.copy(), target_q.copy()
    land = foot["touchdown_frame"]
    side = (foot["swing_foot"] == "right").astype(int)
    anchor = foot["step_center_pose"]
    dyaw = heading[land]-anchor[:, 2]
    source_feet[land, side, :2] = source_center[land, :2] + rotate_xy(
        target_feet[land, side, :2]-anchor[:, :2], dyaw,
    )
    source_q[land, side] = quaternion_multiply(yaw_quaternion(dyaw), target_q[land, side])
    waist = prior["joint_position"][:, solver.tasks.robot.joint_names.index("waist_yaw_joint")]
    return reconstruct_root_guide(
        foot["time"], roots, root_q, source_feet, source_q, target_feet, target_q,
        foot["contacts"], foot["lift_off_time"], foot["touchdown_time"], foot["swing_foot"],
        solver.raw, strategy="preview", preview_fraction=preview_fraction,
        support_weights=weights, support_height=ground, initial_root=initial, source_waist_yaw=waist,
    )
