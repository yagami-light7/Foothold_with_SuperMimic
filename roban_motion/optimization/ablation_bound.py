"""利用原 MJCF 几何外包检验准备末端的 Root–CoM 横向兼容性。"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..root import NominalReference


def _rotation(quaternion):
    return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])


def _chord(angle):
    return 2.0*np.sin(angle/2.0)


def _ancestors(model, body):
    result = []
    while body:
        result.append(body)
        body = int(model.body_parentid[body])
    return result


def _ball_intersection_support(center, radius, other, other_radius, direction):
    """两球顶点若无法直接取到，则极值位于两球交圆。"""
    delta = other-center
    distance = np.linalg.norm(delta, axis=-1)
    axis = np.divide(delta, distance[:, None], out=np.zeros_like(delta),
                     where=distance[:, None] > 0)
    circle_offset = np.divide(
        distance**2+radius**2-other_radius**2, 2*distance,
        out=np.zeros_like(distance), where=distance > 0,
    )
    circle_radius = np.sqrt(np.maximum(0.0, radius**2-circle_offset**2))
    axial_component = axis @ direction
    cap = (center+circle_offset[:, None]*axis) @ direction
    cap += circle_radius*np.sqrt(np.maximum(0.0, 1-axial_component**2))
    support = np.where(
        np.linalg.norm(center+radius*direction-other, axis=1) <= other_radius,
        center @ direction+radius,
        np.where(np.linalg.norm(other+other_radius*direction-center, axis=1) <= radius,
                 other @ direction+other_radius, cap),
    )
    # 这里只用明确无交集的外包球排除整个腰偏航区间。
    return np.where(distance <= radius+other_radius, support, np.nan)


def root_com_lateral_bound(
    model, root_pos, root_quat, foot_sole_pos, foot_sole_quat, com_target, *,
    root_position_tolerance_m=0.010, root_orientation_tolerance_rad=0.01,
    foot_position_tolerance_m=0.001, foot_orientation_tolerance_rad=0.01,
    yaw_bins=1200,
):
    """在根与足跟踪误差盒的外包上界定质心横向分量。

    同时按腰偏航分区约束两髋，按逐体质量加权。各质心可在独立外包球内
    取值，所以此上界覆盖所有实际姿态。忽略碰撞、速度和其余转角限位只会
    扩大上界。若上界比目标横向分量小，则差值也是三维误差的下界。
    """
    mj = model.mj
    root_pos = np.asarray(root_pos, dtype=float)
    foot_sole_pos = np.asarray(foot_sole_pos, dtype=float)
    foot_sole_quat = np.asarray(foot_sole_quat, dtype=float)
    com_target = np.asarray(com_target, dtype=float)
    tolerances = np.array([root_position_tolerance_m, root_orientation_tolerance_rad,
                           foot_position_tolerance_m, foot_orientation_tolerance_rad])
    if (yaw_bins < 1 or not np.isfinite(tolerances).all() or np.any(tolerances < 0)
            or max(root_orientation_tolerance_rad, foot_orientation_tolerance_rad) > np.pi):
        raise ValueError("几何证书需要非负有限的位姿容差和至少一个腰偏航区间")

    base = mj.body(model.base).id
    waist_joint = mj.joint("waist_yaw_joint").id
    waist = int(mj.jnt_bodyid[waist_joint])
    feet = [mj.body(name).id for name in model.feet]
    fixed_base = mj.jnt_type == mujoco.mjtJoint.mjJNT_FREE
    joints = mj.jnt_bodyid[~fixed_base]
    if (not np.all(mj.jnt_type[~fixed_base] == mujoco.mjtJoint.mjJNT_HINGE)
            or np.any(mj.jnt_pos[~fixed_base] != 0)
            or mj.body_parentid[waist] != base or not mj.jnt_limited[waist_joint]
            or np.unique(joints).size != joints.size):
        raise ValueError("模型不满足证书要求的零锚点单铰链机构")
    moving_bodies = set(joints)
    foot_paths = [_ancestors(mj, foot) for foot in feet]
    if any(waist not in path or base not in path for path in foot_paths):
        raise ValueError("脚连杆必须分别位于原腰部下方的两条链上")

    nominal = mujoco.MjData(mj)
    mujoco.mj_kinematics(mj, nominal)
    base_origin = nominal.xpos[base]
    to_base = _rotation(nominal.xquat[base]).inv()
    root_rotation = _rotation(root_quat)
    waist_offset = to_base.apply(nominal.xpos[waist]-base_origin)
    waist_axis = to_base.apply(nominal.xaxis[waist_joint])
    yaw_lo, yaw_hi = mj.jnt_range[waist_joint]
    bins = np.linspace(yaw_lo, yaw_hi, yaw_bins+1)
    half_width = (bins[1]-bins[0])/2
    # 腰的旋转由绝对关节限位覆盖，并相对于原 MJCF 名义参考计算。
    yaw_midpoints = (bins[1:]+bins[:-1])/2
    yaw_nominal = mj.qpos0[mj.jnt_qposadr[waist_joint]]
    yaw_rotation = Rotation.from_rotvec((yaw_midpoints-yaw_nominal)[:, None]*waist_axis)
    yaw_uncertainty = _chord(half_width)
    lengths = np.linalg.norm(mj.body_pos, axis=1)
    raw = NominalReference.from_model(model)
    foot_origin = [raw.link_positions(foot_sole_pos[i], foot_sole_quat[i], i) for i in range(2)]
    direction = np.array([0.0, -1.0 if com_target[1] < root_pos[1] else 1.0, 0.0])
    root_chord = _chord(root_orientation_tolerance_rad)
    foot_chord = _chord(foot_orientation_tolerance_rad)
    # 对外包半径加入亚纳米级舍入余量，不改变实验验收。
    expansion = 1e-10
    weighted_support = np.zeros(yaw_bins)
    mass = 0.0

    def static_point_support(offset, radius=0.0):
        anchor = root_pos+root_rotation.apply(offset)
        return (anchor @ direction+radius+root_position_tolerance_m
                +root_chord*np.linalg.norm(offset)+expansion)

    def waist_point_ball(offset, radius=0.0):
        anchor = root_pos+root_rotation.apply(waist_offset+yaw_rotation.apply(offset))
        offset_length = np.linalg.norm(offset)
        uncertainty = (root_position_tolerance_m+root_chord*np.linalg.norm(waist_offset)
                       +(root_chord+yaw_uncertainty)*offset_length)
        return anchor, radius+uncertainty+expansion

    for body in range(1, mj.nbody):
        body_mass = mj.body_mass[body]
        if body_mass <= 0:
            continue
        chain = _ancestors(mj, body)
        if base not in chain:
            raise ValueError("原质量模型存在胸根外的实体质量")
        moving = [link for link in chain[:chain.index(base)] if link in moving_bodies]
        leg = next((i for i, path in enumerate(foot_paths)
                    if body in path[:path.index(waist)]), None)
        inertial_radius = np.linalg.norm(mj.body_ipos[body])
        if body == waist:
            center, radius = waist_point_ball(to_base.apply(nominal.xipos[body]-nominal.xpos[waist]))
            upper = center @ direction+radius
        elif leg is not None:
            foot = feet[leg]
            # 足位姿约束的是 sole，转换到 ankle 后需计入旋转误差的弦长。
            foot_error = foot_position_tolerance_m+foot_chord*np.linalg.norm(raw.sole_offset[leg])
            if body == foot:
                anchor = foot_origin[leg]+_rotation(foot_sole_quat[leg]).apply(mj.body_ipos[body])
                upper = anchor @ direction+foot_error+foot_chord*inertial_radius+expansion
            else:
                hip_idx = chain.index(waist)-1
                hip = chain[hip_idx]
                hip_offset = to_base.apply(nominal.xpos[hip]-nominal.xpos[waist])
                hip_radius = inertial_radius+lengths[chain[:hip_idx]].sum()
                center, radius = waist_point_ball(hip_offset, hip_radius)
                foot_path = foot_paths[leg]
                foot_radius = (inertial_radius+lengths[foot_path[:foot_path.index(body)]].sum()
                               +foot_error+expansion)
                upper = _ball_intersection_support(center, radius, foot_origin[leg], foot_radius, direction)
        elif not moving:
            upper = static_point_support(to_base.apply(nominal.xipos[body]-base_origin))
        else:
            first = moving[-1]
            if first == waist:
                raise ValueError("原腰部下存在未纳入两条足链的活动实体质量")
            offset = to_base.apply(nominal.xpos[first]-base_origin)
            upper = static_point_support(offset, inertial_radius+lengths[chain[:chain.index(first)]].sum())
        mass += body_mass
        weighted_support += body_mass*upper

    possible = np.isfinite(weighted_support)
    if not np.isclose(mass, mj.body_subtreemass[base], rtol=0, atol=1e-12):
        raise ValueError("证书质量与原胸根子树的质量不相符")
    upper_m = float(np.max(weighted_support[possible])/mass) if possible.any() else -np.inf
    desired_projection = float(com_target @ direction)
    return dict(
        root_position_tolerance_m=root_position_tolerance_m,
        root_orientation_tolerance_rad=root_orientation_tolerance_rad,
        foot_position_tolerance_m=foot_position_tolerance_m,
        foot_orientation_tolerance_rad=foot_orientation_tolerance_rad,
        lateral_direction=direction, com_projection_target_m=desired_projection,
        com_projection_upper_m=upper_m,
        com_error_lower_m=max(0.0, desired_projection-upper_m),
        yaw_range_rad=np.array([yaw_lo, yaw_hi]), yaw_bins=int(yaw_bins),
        possible_yaw_bins=int(possible.sum()), mjcf_mass_kg=float(mass),
    )
