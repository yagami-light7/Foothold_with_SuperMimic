"""Roban 原 MJCF 上的设备驻留 FK、解析 Jacobian 和批量几何验收。"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import mujoco
import numpy as np
import torch

from .collision import CollisionDiagnostics


def qmul(a, b):
    av, bv = a[..., 1:], b[..., 1:]
    return torch.cat((a[..., :1]*b[..., :1]-(av*bv).sum(-1, keepdim=True),
                      a[..., :1]*bv+b[..., :1]*av+torch.linalg.cross(av, bv)), dim=-1)


def qinv(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def qrot(q, v):
    t = 2*torch.linalg.cross(q[..., 1:], v)
    return v+q[..., :1]*t+torch.linalg.cross(q[..., 1:], t)


def qexp(vector):
    half = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)*.5
    return torch.cat((half.cos(), .5*torch.sinc(half/pi)*vector), dim=-1)


def qlog(value):
    value = torch.where(value[..., :1] < 0., -value, value)
    axis = value[..., 1:]
    norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    factor = 2*torch.atan2(norm, value[..., :1])/norm.clamp_min(1e-15)
    return torch.where(norm > 1e-12, factor, 2.)*axis


def qyaw(angle):
    half = angle*.5
    zero = torch.zeros_like(half)
    return torch.stack((half.cos(), zero, zero, half.sin()), dim=-1)


def yaw(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def euler(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((yaw(q), torch.asin((2*(w*y-z*x)).clamp(-1., 1.)),
                        torch.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))), dim=-1)


def from_euler(angles):
    z, y, x = (angles*.5).unbind(-1)
    cz, cy, cx, sz, sy, sx = z.cos(), y.cos(), x.cos(), z.sin(), y.sin(), x.sin()
    return torch.stack((cz*cy*cx+sz*sy*sx, cz*cy*sx-sz*sy*cx,
                        cz*sy*cx+sz*cy*sx, sz*cy*cx-cz*sy*sx), dim=-1)


def choose(mask, new, old):
    """仅替换指定环境，其余维度按该环境广播。"""
    return torch.where(mask.reshape(mask.shape+(1,)*(new.ndim-mask.ndim)), new, old)


def rotation_residual_jacobian(error, angular):
    vector = error.unsqueeze(-2)
    theta = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    half = (.5*theta).clamp_min(1e-12)
    c = torch.where(theta < 1e-4, 1/12+theta.square()/720,
                    (1-half/half.tan())/(4*half.square()))
    axes = angular.transpose(-1, -2)
    cross = torch.linalg.cross(vector, axes)
    return (axes-.5*cross+c*torch.linalg.cross(vector, cross)).transpose(-1, -2)


@dataclass(slots=True)
class WorldPose:
    link_position: torch.Tensor
    link_orientation: torch.Tensor
    foot_link_position: torch.Tensor
    foot_position: torch.Tensor
    foot_orientation: torch.Tensor
    com: torch.Tensor


class BatchedKinematics:
    """浮基位姿采用世界系位置和 WXYZ，Jacobian 列沿用实际求解器命名。"""

    def __init__(self, cpu_solver, device="cpu", dtype=torch.float64):
        self.robot = robot = cpu_solver.tasks.robot
        self.model = model = robot.mj
        self.device, self.dtype = torch.device(device), dtype
        self.solver_names = cpu_solver.names
        self.joint_names = tuple(robot.joint_names)
        self.translate = self.index(cpu_solver.tasks.translation)
        self.angles = self.index(cpu_solver.tasks.angles)
        self.motor = self.index(cpu_solver.tasks.motor)
        self.base = int(cpu_solver.tasks.root_body)
        self.feet = self.index(cpu_solver.tasks.foot_bodies)
        self.motor_body = self.index(model.jnt_bodyid[robot.joint_ids])
        self.motor_anchor = self.tensor(model.jnt_pos[robot.joint_ids])
        self.motor_axis = self.tensor(model.jnt_axis[robot.joint_ids])
        self.sole_offset = self.tensor(cpu_solver.raw.sole_offset)
        self.eye = torch.eye(3, dtype=dtype, device=device)
        self.mass = self.tensor(model.body_mass/model.body_mass.sum())
        self.inertia_origin = self.tensor(model.body_ipos)
        self.limits = self.tensor(robot.limits)
        self.speed_limit = self.tensor(robot.velocity_limits)

        parent = np.asarray(model.body_parentid)
        paths = {}
        for body in range(model.nbody):
            node, chain = body, [body]
            while node:
                node = int(parent[node])
                chain.append(node)
            paths[body] = chain
        self.levels = []
        motor_by_body = {model.jnt_bodyid[j]: (i, j) for i, j in enumerate(robot.joint_ids)}
        for depth in range(3, max(map(len, paths.values()))+1):
            bodies = np.array([b for b, path in paths.items() if len(path) == depth])
            motor_ids, axes, anchors, refs = [], [], [], []
            for b in bodies:
                if b in motor_by_body:
                    i, j = motor_by_body[b]
                    motor_ids.append(i)
                    axes.append(model.jnt_axis[j])
                    anchors.append(model.jnt_pos[j])
                    refs.append(model.qpos0[model.jnt_qposadr[j]])
                else:
                    motor_ids.append(len(robot.joint_names))
                    axes.append(np.zeros(3))
                    anchors.append(np.zeros(3))
                    refs.append(0.)
            self.levels.append((self.index(bodies), self.index(parent[bodies]), self.index(motor_ids),
                                self.tensor(model.body_pos[bodies]), self.tensor(model.body_quat[bodies]),
                                self.tensor(np.asarray(axes)), self.tensor(np.asarray(anchors)), self.tensor(refs)))
        self.foot_ancestor = self.tensor([[int(b in paths[foot]) for b in model.jnt_bodyid[robot.joint_ids]]
                                          for foot in cpu_solver.tasks.foot_bodies])

    def tensor(self, values):
        return torch.as_tensor(np.array(values, copy=True), device=self.device, dtype=self.dtype)

    def index(self, values):
        return torch.as_tensor(np.array(values, copy=True), device=self.device, dtype=torch.int64)

    def pack(self, position, angles, joints):
        shape = position.shape[:-1]+(27,)
        q = position.new_empty(shape)
        q[..., self.translate], q[..., self.angles], q[..., self.motor] = position, angles, joints
        return q

    def forward(self, root_position, root_orientation, joint_position):
        """只沿固定拓扑层循环，层内所有分支和所有环境一起计算。"""
        batch = root_position.shape[0]
        position = root_position.new_zeros((batch, self.model.nbody, 3))
        orientation = root_orientation.new_zeros((batch, self.model.nbody, 4))
        orientation[:, 0, 0] = 1.
        position[:, self.base], orientation[:, self.base] = root_position, root_orientation
        angles = torch.cat((joint_position, joint_position.new_zeros((batch, 1))), dim=-1)
        for body, parent, motor, local_p, rest_q, axis, anchor, ref in self.levels:
            local_q = qmul(rest_q[None], qexp((angles[:, motor]-ref)[..., None]*axis))
            local_p = local_p+qrot(rest_q, anchor)-qrot(local_q, anchor[None])
            ancestor = orientation[:, parent]
            position[:, body] = position[:, parent]+qrot(ancestor, local_p)
            orientation[:, body] = qmul(ancestor, local_q)
        foot_p, foot_q = position[:, self.feet], orientation[:, self.feet]
        com = ((position+qrot(orientation, self.inertia_origin[None]))*self.mass[None, :, None]).sum(1)
        return WorldPose(position, orientation, foot_p, foot_p+qrot(foot_q, self.sole_offset[None]), foot_q, com)

    def configuration(self, q):
        return self.forward(q[:, self.translate], from_euler(q[:, self.angles]), q[:, self.motor])

    def jacobian(self, pose, angles, *, sole=False):
        """输出 [B, 2, 6, 27] 世界系几何 Jacobian，线速度在前。"""
        point = pose.foot_position if sole else pose.foot_link_position
        roots = pose.link_position[:, self.base]
        orient = pose.link_orientation[:, self.motor_body]
        anchor = pose.link_position[:, self.motor_body]+qrot(orient, self.motor_anchor[None])
        axis = qrot(orient, self.motor_axis[None])[:, None]*self.foot_ancestor[..., None]
        # 两脚祖先掩码不同，按 B×足×驱动关节广播。
        linear_motor = torch.linalg.cross(axis, point[:, :, None]-anchor[:, None])
        z, y, _ = angles.unbind(-1)
        zero, one = torch.zeros_like(z), torch.ones_like(z)
        world = torch.stack((torch.stack((zero, zero, one), -1), torch.stack((-z.sin(), z.cos(), zero), -1),
                             torch.stack((z.cos()*y.cos(), z.sin()*y.cos(), -y.sin()), -1)), dim=1)
        linear_root = torch.linalg.cross(world[:, None], (point-roots[:, None])[:, :, None])
        jac = point.new_zeros((len(point), 2, 6, 27))
        jac[:, :, :3, self.translate] = self.eye
        jac[:, :, :3, self.angles] = linear_root.transpose(-1, -2)
        jac[:, :, 3:, self.angles] = world[:, None].transpose(-1, -2)
        jac[:, :, :3, self.motor] = linear_motor.transpose(-1, -2)
        jac[:, :, 3:, self.motor] = axis.transpose(-1, -2)
        return jac

    def pose_jacobians(self, pose, angles, foot_error, root_error):
        foot = self.jacobian(pose, angles)
        foot[..., 3:, :] = rotation_residual_jacobian(foot_error, foot[..., 3:, :])
        root = foot.new_zeros((len(foot), 6, 27))
        root[:, :3, self.translate] = self.eye
        z, y, _ = angles.unbind(-1)
        one, zero = torch.ones_like(z), torch.zeros_like(z)
        world = torch.stack((zero, -z.sin(), z.cos()*y.cos(), zero, z.cos(), z.sin()*y.cos(),
                             one, zero, -y.sin()), dim=-1).reshape(-1, 3, 3)
        root[:, 3:, self.angles] = rotation_residual_jacobian(root_error, world)
        return foot.reshape(-1, 12, 27), root


class BatchedGeometry:
    """复用原碰撞对。用真实几何的支撑函数给出保守分离证据。"""

    def __init__(self, fk):
        self.fk = fk
        model = fk.model
        original = CollisionDiagnostics(fk.robot)
        geoms = original.geom_ids
        local = {g: i for i, g in enumerate(geoms)}
        self.pairs = fk.index([[local[a], local[b]] for a, b, _ in original.pairs])
        self.feet = fk.index([[local[g] for g in values] for values in original.foot_geom_ids.values()])
        self.body = fk.index(model.geom_bodyid[list(geoms)])
        self.position, self.quat = fk.tensor(model.geom_pos[list(geoms)]), fk.tensor(model.geom_quat[list(geoms)])
        self.size = fk.tensor(model.geom_size[list(geoms)])
        self.kind = fk.index(model.geom_type[list(geoms)])
        allowed = (2, 3, 5, 6)
        if any(int(model.geom_type[g]) not in allowed for g in geoms):
            raise ValueError("原碰撞体存在尚未实现的支撑函数")
        self.depth_tolerance = original.penetration_tolerance

    @staticmethod
    def radius(axes, size, kind):
        # axes 是世界方向在几何局部坐标中的投影，支持球、胶囊、圆柱和盒。
        norm = torch.linalg.vector_norm(axes, dim=-1)
        z = axes[..., 2].abs()
        r, half = size[..., 0:1], size[..., 1:2]
        radial = torch.linalg.vector_norm(axes[..., :2], dim=-1)
        return torch.where(kind[..., None] == 6, (axes.abs()*size[..., None, :]).sum(-1),
                           torch.where(kind[..., None] == 5, r*radial+half*z,
                                       r*norm+torch.where(kind[..., None] == 3, half*z, 0.)))

    def geom_pose(self, pose):
        link_q = pose.link_orientation[:, self.body]
        p = pose.link_position[:, self.body]+qrot(link_q, self.position[None])
        q = qmul(link_q, self.quat[None])
        return p, qrot(q[:, :, None], self.fk.eye[None, None])

    def clearance(self, pose):
        p, basis = self.geom_pose(pose)
        direction = basis[..., 2].unsqueeze(-2)
        bottom = p[..., 2]-self.radius(direction, self.size, self.kind).squeeze(-1)
        minimum_z = bottom[:, self.feet].amin(-1)

        return minimum_z, self.self_depth(p, basis)

    def self_depth(self, p, basis):
        a, b = self.pairs.unbind(-1)
        pa, pb = p[:, a], p[:, b]
        ba, bb = basis[:, a], basis[:, b]
        delta = pb-pa
        cross = torch.linalg.cross(ba[..., :, None, :], bb[..., None, :, :]).flatten(-3, -2)
        axes = torch.cat((ba, bb, cross, delta[..., None, :]), dim=-2)
        unit = axes/torch.linalg.vector_norm(axes, dim=-1, keepdim=True).clamp_min(1e-12)
        da = (unit @ ba.transpose(-1, -2))
        db = (unit @ bb.transpose(-1, -2))
        separation = (unit*delta[..., None, :]).sum(-1).abs()
        separation -= self.radius(da, self.size[a], self.kind[a])+self.radius(db, self.size[b], self.kind[b])
        # 退化轴不贡献分离证据。短于容差的最小平移深度仍遵循原阈值。
        usable = torch.linalg.vector_norm(axes, dim=-1) > 1e-9
        depth = (-torch.where(usable, separation, -torch.inf).amax(-1)).clamp_min(0.).amax(-1)
        return depth
