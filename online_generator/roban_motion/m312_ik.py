"""Roban 双腿快速 IK、局部浮基修正及原 SQP 回退。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .m311_kinematics import WorldPose, choose, euler, from_euler, qinv, qlog, qmul, qrot
from .m311_kinematics import rotation_residual_jacobian
from .m311_solver import BatchedSQP, ContinuousTerrainTarget, Failure, SolvedFrame, geometry_clearance


@dataclass(frozen=True, slots=True)
class IKSettings:
    iterations: int = 4
    position_m: float = 1e-5
    orientation_rad: float = 1e-4
    damping: float = 2e-4
    joint_step: float = .30
    predict: bool = True
    dtype: torch.dtype = torch.float32
    world_dtype: torch.dtype = torch.float64


@dataclass(slots=True)
class BatchSolution(SolvedFrame):
    solver_level: torch.Tensor
    fallback_mask: torch.Tensor
    fixed_success: torch.Tensor
    local_success: torch.Tensor
    root_position: torch.Tensor
    root_orientation: torch.Tensor
    joint_position: torch.Tensor


def norms(error):
    return tuple(torch.linalg.vector_norm(x, dim=-1) for x in (error[..., :3], error[..., 3:]))


def bounded(x, lower, upper):
    return torch.minimum(torch.maximum(x, lower), upper)


def damped_step(jac, error, eye, damping):
    # Jac 在带尺度的坐标空间计算，使用线性求解保留近奇异位形的阻尼。
    dual, _ = torch.linalg.solve_ex(jac @ jac.mT + damping**2*eye, -error.unsqueeze(-1))
    return (jac.mT @ dual).squeeze(-1)


class LegChains:
    """从原 MJCF 提取两条六铰链链，脚端点取实际足底。"""

    def __init__(self, fk):
        model = fk.model
        names = [fk.solver_names[i] for i in fk.motor.tolist()]
        waist = model.joint("waist_yaw_joint").id
        waist_body = model.jnt_bodyid[waist]
        chains = []
        for foot in fk.feet.tolist():
            chain = []
            body = foot
            while body != waist_body and body != 0:
                if model.body_jntnum[body] != 1:
                    raise ValueError("快速腿链要求每个腿部体恰有一个铰链")
                chain.append(int(model.body_jntadr[body]))
                body = model.body_parentid[body]
            if body != waist_body or len(chain) != 6:
                raise ValueError("快速腿链要求腰部到脚端各有六个铰链")
            chains.append(chain[::-1])
        joints = np.array(chains)
        bodies = model.jnt_bodyid[joints]
        supported = np.r_[waist, joints.ravel()]
        if (np.any(model.jnt_type[supported] != 3) or np.any(model.jnt_pos[supported])
                or np.any(model.qpos0[model.jnt_qposadr[supported]])
                or not np.allclose(model.body_quat[model.jnt_bodyid[supported]], [1, 0, 0, 0])
                or model.body_parentid[waist_body] != fk.base):
            raise ValueError("MJCF 腰腿固定变换与 Roban 快速链的假设不符")
        self.fk = fk
        self.columns = fk.index([[fk.solver_names.index(model.joint(j).name) for j in chain] for chain in joints])
        self.motor = fk.index([[names.index(model.joint(j).name) for j in chain] for chain in joints])
        self.waist = fk.solver_names.index("waist_yaw_joint")
        self.axes = fk.tensor(model.jnt_axis[joints])
        self.offsets = fk.tensor(model.body_pos[bodies])
        self.waist_offset = fk.tensor(model.body_pos[waist_body])
        self.waist_axis = fk.tensor(model.jnt_axis[waist])
        self.sole = fk.sole_offset
        self.reach = torch.linalg.vector_norm(self.offsets[:, 1:], dim=-1).sum(-1)
        self.scale = fk.tensor([1., 1., 1., .2, .2, .2])

    @staticmethod
    def _hinge(angle, axis):
        half = angle[..., None]*.5
        return torch.cat((half.cos(), axis*half.sin()), -1)

    def waist_pose(self, root, root_q, posture):
        offset = qrot(root_q, self.waist_offset[None].to(root))
        return root+offset, qmul(root_q, self._hinge(posture[:, self.waist], self.waist_axis.to(root)))

    def local_targets(self, target, dtype, world_dtype=torch.float64):
        p, r = self.waist_pose(target.root.to(world_dtype), target.root_q.to(world_dtype), target.posture.to(world_dtype))
        inv = qinv(r)[:, None]
        # 世界坐标先以原 FP64 相减，FP32 只承担腰局部的短距离运算。
        return qrot(inv, target.sole.to(world_dtype)-p[:, None]).to(dtype), qmul(inv, target.sole_q.to(world_dtype)).to(dtype)

    def forward(self, joints, *, jacobian=False):
        axes, offsets, sole = (x.to(joints) for x in (self.axes, self.offsets, self.sole))
        pos = joints.new_zeros(joints.shape[:-1]+(3,))
        rot = joints.new_zeros(joints.shape[:-1]+(4,))
        rot[..., 0] = 1.
        anchors, directions = [], []
        for i in range(6):
            pos = pos+qrot(rot, offsets[None, :, i])
            if jacobian:
                anchors.append(pos)
                directions.append(qrot(rot, axes[None, :, i]))
            rot = qmul(rot, self._hinge(joints[..., i], axes[:, i]))
        pos = pos+qrot(rot, sole[None])
        if not jacobian:
            return pos, rot, None
        angular = torch.stack(directions, -2)
        linear = torch.linalg.cross(angular, pos.unsqueeze(-2)-torch.stack(anchors, -2))
        return pos, rot, torch.cat((linear, angular), -1).mT

    def residual(self, q, goal_p, goal_r, *, jacobian=False):
        p, r, jac = self.forward(q, jacobian=jacobian)
        rotation = qlog(qmul(r, qinv(goal_r)))
        if jacobian:
            jac = torch.cat((jac[..., :3, :], rotation_residual_jacobian(rotation, jac[..., 3:, :])), -2)
        return torch.cat((p-goal_p, rotation), -1), jac

    def solve(self, seed, goal_p, goal_r, low, high, settings):
        q = bounded(seed.to(settings.dtype), low.to(settings.dtype), high.to(settings.dtype))
        low, high = low.to(q), high.to(q)
        scale = self.scale.to(q)
        eye = torch.eye(6, dtype=q.dtype, device=q.device)
        iterations = torch.zeros(q.shape[:-1], dtype=torch.long, device=q.device)
        for _ in range(settings.iterations):
            error, jac = self.residual(q, goal_p, goal_r, jacobian=True)
            pos, ang = norms(error)
            active = (pos > settings.position_m) | (ang > settings.orientation_rad)
            step = damped_step(jac*scale[:, None], error*scale, eye, settings.damping)
            # 若下降方向把关节推出盒边界，则冻结该方向并将剩余误差交给其余轴。
            blocked = ((q <= low+1e-7) & (step < 0.)) | ((q >= high-1e-7) & (step > 0.))
            free = jac*scale[:, None]*(~blocked).unsqueeze(-2)
            projected = damped_step(free, error*scale, eye, settings.damping)
            step = choose(blocked.any(-1), projected, step)
            trial = bounded(q+step.clamp(-settings.joint_step, settings.joint_step), low, high)
            q = choose(active & torch.isfinite(trial).all(-1), trial, q)
            iterations += active
        # 将 FP32 解投回原 FP64 速度盒，验收在裁剪后的构型执行。
        return q, iterations


class HybridIK:
    """以 M3.11 输入/输出为公共接口，按环境验收并按需升级。"""

    def __init__(self, fk, cpu_solver, *, settings=IKSettings(), local_limits=(), fallback=True, original=None):
        self.fk, self.settings = fk, settings
        self.yaw_column = fk.solver_names.index("root_yaw")
        self.original = original if original is not None else BatchedSQP(fk, cpu_solver)
        self.geometry = self.original.geometry
        self.chains = LegChains(fk)
        self.local_limits = fk.tensor(local_limits)
        self.local_axes = fk.index([i for i, value in enumerate(local_limits) if value > 0.])
        self.fallback = fallback
        self.leg_solve = self.chains.solve
        self.fast_stage = self._fixed_stage
        self.level_counts = None
        self.branch_consistent = False
        self.branch_counts = fk.index([0, 0, 0])
        self.smooth_local = False
        self.smooth_counts = fk.index([0, 0])

    def branch_risk(self, q, target, previous):
        """只在先验要求屈膝而解快速伸直时路由；近伸直本身不是机械失败。"""
        cols = self.chains.columns
        knee, prior, before = (x[:, cols[:, 3]] for x in (q, target.posture, previous))
        gap = prior-knee
        leg_gap = (q[:, cols]-target.posture[:, cols]).abs().amax(-1)
        approaching = (knee < .24) & (gap > .30) & ((before-knee > .035) | (knee < .13) | (leg_gap > .60))
        return approaching.any(-1)

    def _slew(self, q, prev, older, *, continuous=False):
        cols = self.chains.columns.flatten()
        step = (q[:, cols]-prev[:, cols])/self.original.speed[cols]
        last = (prev[:, cols]-older[:, cols])/self.original.speed[cols]
        velocity = step.abs().amax(-1)
        bend = (step-last).abs().amax(-1)
        v_lim, b_lim = (.72, .35) if continuous else (.82, 1.)
        return velocity+.8*bend, (velocity > v_lim) | (bend > b_lim)

    def fixed(self, target, previous, older, low, high, *, blend=0.):
        cfg, chains = self.settings, self.chains
        seed = previous + (previous-older) if cfg.predict else previous
        if blend:
            seed = bounded((1-blend)*seed+blend*target.posture, low, high)
        goal_p, goal_r = chains.local_targets(target, cfg.dtype, cfg.world_dtype)
        cols = chains.columns
        joints, count = self.leg_solve(seed[:, cols], goal_p, goal_r, low[:, cols], high[:, cols], cfg)
        return self.compose(target, joints, low, high), count.amax(-1)

    def compose(self, target, joints, low, high):
        cols = self.chains.columns
        q = target.posture.clone()
        q[:, self.fk.translate] = target.root.to(self.settings.world_dtype).to(q)
        ang = euler(target.root_q.to(self.settings.world_dtype)).to(q)
        ang[:, 0] += 2*torch.pi*((target.posture[:, self.yaw_column]-ang[:, 0])/(2*torch.pi)).round()
        q[:, self.fk.angles] = ang
        q[:, cols] = bounded(joints.to(q), low[:, cols], high[:, cols])
        return q

    def correct(self, q, target, previous, low, high, *, protect_branch=None, older=None, smooth_seed=False):
        """在少量失败环境上联立双足，修正实测量级内的 Root 和可行腿轴。"""
        fk, axes, legs = self.fk, self.local_axes, self.chains.columns.flatten()
        root = torch.cat((fk.translate, fk.angles))
        base = q[:, root].clone()
        cap = self.local_limits[axes]
        temporal = previous[:, root]+.02*target.prior_velocity[:, root]-base
        preferred = bounded(.65*temporal[:, axes], -cap, cap)
        cols = torch.cat((root[axes], legs))
        q = q.clone()
        q[:, root[axes]] += preferred
        low, high = low[:, cols].clone(), high[:, cols].clone()
        n = len(axes)
        if isinstance(target, ContinuousTerrainTarget):
            low[:, :n] = torch.maximum(low[:, :n], base[:, axes]-cap)
            high[:, :n] = torch.minimum(high[:, :n], base[:, axes]+cap)
            q[:, cols] = bounded(q[:, cols], low, high)
        else:
            low[:, :n] = base[:, axes]-cap
            high[:, :n] = base[:, axes]+cap
        eye = torch.eye(12, dtype=q.dtype, device=q.device)
        # 位置与姿态共享米制残差，Root 正则使最小修正优先留在腿部。
        weight = torch.cat((torch.where(axes < 3, .32, .70).to(q), q.new_ones(12)))
        scale = self.chains.scale.repeat(2)
        count = torch.zeros(len(q), dtype=torch.long, device=q.device)
        if protect_branch is not None:
            rate, history_mix, prior_mix = (.45, .95, .05) if smooth_seed else (.7, .82, .18)
            pred = previous[:, legs]+(rate*(previous[:, legs]-older[:, legs])).clamp(-.06, .06)
            objective = torch.cat((base[:, axes], history_mix*pred+prior_mix*target.posture[:, legs]), -1)
        for _ in range(9 if protect_branch is not None else 5):
            pose = fk.configuration(q)
            angle = qlog(qmul(pose.foot_orientation, qinv(target.sole_q)))
            error = torch.cat((pose.foot_position-target.sole, angle), -1)
            ep, er = norms(error)
            need = (ep.amax(-1) > self.settings.position_m) | (er.amax(-1) > self.settings.orientation_rad)
            jac = fk.jacobian(pose, q[:, fk.angles], sole=True)[..., cols]
            jac = torch.cat((jac[..., :3, :], rotation_residual_jacobian(angle, jac[..., 3:, :])), dim=-2)
            jac = jac.flatten(1, 2)*scale[:, None]*weight
            err = error.flatten(1)*scale
            step = damped_step(jac, err, eye, self.settings.damping)*weight
            cur = q[:, cols]
            blocked = ((cur <= low+1e-8) & (step < 0.)) | ((cur >= high-1e-8) & (step > 0.))
            free = jac*(~blocked).unsqueeze(-2)
            projected = damped_step(free, err, eye, self.settings.damping)*weight
            step = choose(blocked.any(-1), projected, step)
            if protect_branch is not None:
                # 在原 XYZ+十二腿轴内，用完整行秩的自由 Jacobian 分离足部恢复和姿态零空间。
                # 先做零空间投影再查 Jz，近奇异和活跃盒上的不可靠步保持阻尼足部解。
                bias = ((objective-cur)/weight).clamp(-.35, .35)*(~blocked)
                system = free @ free.mT
                rhs = torch.stack((-err, (free @ bias[..., None]).squeeze(-1)), -1)
                dual, info = torch.linalg.solve_ex(system, rhs)
                pair = free.mT @ dual
                null = bias-pair[..., 1]
                safe = (info == 0) & torch.isfinite(pair).all(dim=(-2, -1)) & (
                    (free @ null[..., None]).squeeze(-1).abs().amax(-1) <= 1e-8)
                mixed = (pair[..., 0]+.65*null)*weight
                bounded_step = mixed.clamp(-.12, .12)
                safe &= (bounded_step-mixed).abs().amax(-1) < .08
                step = choose(protect_branch & safe, mixed, step)
            q[:, cols] = choose(need, bounded(cur+step.clamp(-.12, .12), low, high), cur)
            count += need
        return q, count

    def _validate(self, q, target, low, high, age, active, previous_sole, previous_contacts, *, block=False):
        fk, cfg = self.fk, self.settings
        pose = fk.configuration(q)
        err_p = torch.linalg.vector_norm(pose.foot_position-target.sole, dim=-1).amax(-1)
        err_r = torch.linalg.vector_norm(qlog(qmul(pose.foot_orientation, qinv(target.sole_q))), dim=-1).amax(-1)
        box = torch.maximum(low-q, q-high).clamp_min(0.).amax(-1)
        ground, depth = geometry_clearance(self.geometry, pose, target)
        drift = torch.zeros_like(err_p)
        if previous_sole is not None:
            if block:
                # 复位试算块按环境、时间排列。首帧继承已发布足位，其余取真实 FK 的上一帧。
                feet = pose.foot_position.reshape(len(previous_sole), -1, 2, 3)
                previous_sole = torch.cat((previous_sole[:, None], feet[:, :-1]), 1).flatten(0, 1)
            lock = previous_contacts & target.contacts & (age > 0)[:, None]
            dist = torch.linalg.vector_norm(pose.foot_position-previous_sole, dim=-1)
            drift = torch.where(lock, dist, 0.).amax(-1)
        # 验收使用实际 FK、完整碰撞对、原地面和硬约束阈值。
        ok = (active & target.reachable & torch.isfinite(q).all(-1) & torch.isfinite(pose.com).all(-1)
              & (q[:, self.original.upper_body] == target.posture[:, self.original.upper_body]).all(-1)
              & (err_p <= cfg.position_m) & (err_r <= cfg.orientation_rad)
              & (box <= 1e-7) & (ground.amin(-1) >= -.001)
              & (depth <= self.geometry.depth_tolerance) & (drift <= .0002))
        return pose, ok, err_p, err_r, box, ground.amin(-1), depth, drift

    def _fixed_stage(self, guess, target, previous, older, age, active_mask, previous_sole, previous_contacts,
                     *, trial=None):
        low, high = self.original._bounds(previous, age, target)
        finite = torch.isfinite(torch.cat((guess, previous, older, target.root, target.root_q, target.posture,
                                           target.sole.flatten(1), target.sole_q.flatten(1),
                                           target.prior_velocity, target.prior_acceleration), -1)).all(-1)
        finite &= ((torch.linalg.vector_norm(target.sole_q, dim=-1)-1.).abs() <= 2e-6).all(-1)
        finite &= (torch.linalg.vector_norm(target.root_q, dim=-1)-1.).abs() <= 2e-6
        box = (low <= high).all(-1)
        eligible = active_mask & finite & box
        # 外部试算已按相同的边界和暖启顺序求解，仅合并各帧的验收工作。
        q, it = self.fixed(target, previous, older, low, high) if trial is None else trial
        q = choose(age == 0, guess, q)
        it = torch.where((age > 0) & eligible, it, 0)
        state = self._validate(q, target, low, high, age, eligible, previous_sole, previous_contacts,
                               block=trial is not None)
        if self.branch_consistent:
            # 捕获分块和普通路径使用同一判据，异常构型不能进入下一帧暖启。
            state = (state[0], state[1] & ~((age > 0) & self.branch_risk(q, target, previous)), *state[2:])
        return q, it, state, eligible, finite, box, low, high

    @torch.no_grad()
    def solve_batch(self, guess, target, previous, older, age, active_mask, *, previous_sole=None,
                    previous_contacts=None):
        with torch.profiler.record_function("m312.fixed"):
            q, it, state, eligible, finite, box, low, high = self.fast_stage(
                guess, target, previous, older, age, active_mask, previous_sole, previous_contacts)
        state = list(state)
        danger = None
        if self.branch_consistent:
            danger = self.branch_risk(q, target, previous)
            retry = eligible & ~state[1] & (age > 0) & target.reachable
            ids = retry.nonzero(as_tuple=True)[0]
            if len(ids):
                with torch.profiler.record_function("m3141.branch_retry"):
                    local = self._target(target, ids)
                    fixed_q, added = self.fixed(local, previous[ids], older[ids], low[ids], high[ids], blend=.5)
                    candidate = self._validate(fixed_q, local, low[ids], high[ids], age[ids], eligible[ids],
                                               self._slice(previous_sole, ids), self._slice(previous_contacts, ids))
                    take = candidate[1] & ~self.branch_risk(fixed_q, local, previous[ids])
                    self._merge(state, ids, candidate, take)
                    q[ids] = choose(take, fixed_q, q[ids])
                    it[ids] += added
                    self.branch_counts += torch.stack((danger[ids].sum(), retry.sum(), take.sum()))
        fixed_success = state[1].clone()
        level = fixed_success.long()
        local_success = torch.zeros_like(fixed_success)
        objective = q.new_full((len(q),), torch.nan)
        pg = objective.clone()
        failure = torch.where(active_mask, Failure.VALIDATION, Failure.INACTIVE)
        failure = torch.where(active_mask & ~box, Failure.BOX_INFEASIBLE, failure)
        failure = torch.where(active_mask & ~finite, Failure.INVALID_INPUT, failure)
        fallback_mask = torch.zeros_like(fixed_success)
        if len(self.local_axes):
            ids = (eligible & ~state[1] & (age > 0)).nonzero(as_tuple=True)[0]
            if len(ids):
                local = self._target(target, ids)
                with torch.profiler.record_function("m312.local"):
                    start = q[ids]
                    protect = None
                    continuous_smooth = self.smooth_local and isinstance(target, ContinuousTerrainTarget)
                    if danger is not None and bool(danger[ids].any()):
                        protect = danger[ids]
                        legs = self.chains.columns
                        prev_leg = previous[ids][:, legs]
                        blend = prev_leg+(.25*(local.posture[:, legs]-prev_leg)).clamp(-.07, .07)
                        start = choose(protect, self.compose(local, blend, low[ids], high[ids]), start)
                    candidate, count = self.correct(start, local, previous[ids], low[ids], high[ids],
                                                    protect_branch=protect, older=older[ids] if protect is not None else None)
                    corrected = self._validate(candidate, local, low[ids], high[ids], age[ids], eligible[ids],
                                               self._slice(previous_sole, ids), self._slice(previous_contacts, ids))
                chosen = corrected[1]
                if danger is not None:
                    chosen &= ~self.branch_risk(candidate, local, previous[ids])
                if self.smooth_local:
                    # 候选触及高速度或出现快速反向时，只重试这些行。更平顺的解也须完整通过原验收。
                    score, severe = self._slew(candidate, previous[ids], older[ids], continuous=continuous_smooth)
                    retry_rows = (chosen & severe & (age[ids] > 1)).nonzero(as_tuple=True)[0]
                    if len(retry_rows):
                        gidx = ids[retry_rows]
                        prior_local = self._target(target, gidx)
                        old, prev = older[gidx], previous[gidx]
                        cols = self.chains.columns
                        seed = prev[:, cols]+(.45*(prev[:, cols]-old[:, cols])).clamp(-.06, .06)
                        with torch.profiler.record_function("m3141.local_slew_retry"):
                            q0 = self.compose(prior_local, seed, low[gidx], high[gidx])
                            qnew, extra = self.correct(q0, prior_local, prev, low[gidx], high[gidx],
                                                       protect_branch=eligible[gidx], older=old, smooth_seed=True)
                            valid = self._validate(qnew, prior_local, low[gidx], high[gidx], age[gidx], eligible[gidx],
                                                   self._slice(previous_sole, gidx), self._slice(previous_contacts, gidx))
                            better = self._slew(qnew, prev, old)[0]+.02 < score[retry_rows]
                            take = valid[1] & better & ~self.branch_risk(qnew, prior_local, prev)
                            candidate[retry_rows] = choose(take, qnew, candidate[retry_rows])
                            self._merge(corrected, retry_rows, valid, take)
                            count[retry_rows] += extra
                            self.smooth_counts += torch.stack((severe.new_tensor(len(retry_rows), dtype=torch.long), take.sum()))
                it[ids] += count
                local_success[ids] = chosen
                level[ids] = torch.where(chosen, 2, 0)
                q[ids] = choose(chosen, candidate, q[ids])
                self._merge(state, ids, corrected, chosen)
        if self.fallback:
            ids = (eligible & ~state[1]).nonzero(as_tuple=True)[0]
            if len(ids):
                fallback_mask[ids] = True
                level[ids] = 3
                # 保持原 SQP 的初值策略，回退帧由实际通过校验的构型承接。
                with torch.profiler.record_function("m312.fallback"):
                    old = self.original.solve_batch(guess[ids], self._target(target, ids), previous[ids],
                                                    older[ids], age[ids], eligible[ids],
                                                    previous_sole=self._slice(previous_sole, ids),
                                                    previous_contacts=self._slice(previous_contacts, ids))
                q[ids], objective[ids], pg[ids] = old.q, old.objective, old.projected_gradient
                failure[ids] = old.failure
                it[ids] += old.iterations
                fields = (old.pose, old.success, old.foot_position_error, old.foot_orientation_error,
                          old.box_error, old.ground_z, old.collision_depth, old.support_drift)
                self._merge(state, ids, fields, torch.ones_like(old.success))
        pose, ok, ep, er, excess, ground, depth, drift = state
        failure = torch.where(ok, Failure.OK, failure)
        if self.level_counts is not None:
            self.level_counts += torch.stack((active_mask, fixed_success, local_success, fallback_mask, ok)).sum(-1)
        return BatchSolution(q, pose, ok, it, objective, pg, ep, er, excess, ground, depth, drift,
                             failure, level, fallback_mask, fixed_success, local_success,
                             pose.link_position[:, self.fk.base], pose.link_orientation[:, self.fk.base],
                             q[:, self.fk.motor])

    @staticmethod
    def _target(target, ids):
        return type(target)(*(getattr(target, k)[ids] for k in target.__dataclass_fields__))

    @staticmethod
    def _slice(value, ids):
        return None if value is None else value[ids]

    @staticmethod
    def _merge(state, ids, fields, mask):
        for field in WorldPose.__dataclass_fields__:
            dest, src = getattr(state[0], field), getattr(fields[0], field)
            dest[ids] = choose(mask, src, dest[ids])
        for dest, src in zip(state[1:], fields[1:], strict=True):
            dest[ids] = choose(mask, src, dest[ids])
