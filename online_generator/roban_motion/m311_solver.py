"""按环境独立收敛的批量全身 SQP，沿用 M3.10 目标、信赖域及验收阈值。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import torch

from .m311_kinematics import BatchedGeometry, choose, qinv, qlog, qmul, qrot
from .m311_qp import matvec, qp_batch


DT = .02


class Failure(IntEnum):
    OK = 0
    INACTIVE = 1
    INVALID_INPUT = 2
    BOX_INFEASIBLE = 3
    FOOT_LINEARIZATION = 4
    QP_FAILED = 5
    LINE_SEARCH = 6
    ITERATION_LIMIT = 7
    TERMINAL_PROJECTION = 8
    VALIDATION = 9


@dataclass(slots=True)
class BatchTarget:
    sole: torch.Tensor
    sole_q: torch.Tensor
    root: torch.Tensor
    root_q: torch.Tensor
    posture: torch.Tensor
    prior_velocity: torch.Tensor
    prior_acceleration: torch.Tensor
    contacts: torch.Tensor
    reachable: torch.Tensor


@dataclass(slots=True)
class TerrainTarget(BatchTarget):
    terrain_id: torch.Tensor


@dataclass(slots=True)
class ContinuousTerrainTarget(TerrainTarget):
    root_z_box: torch.Tensor


def geometry_clearance(geometry, pose, target):
    if isinstance(target, TerrainTarget):
        return geometry.clearance(pose, target.terrain_id)
    return geometry.clearance(pose)


@dataclass(slots=True)
class SolvedFrame:
    q: torch.Tensor
    pose: object
    success: torch.Tensor
    iterations: torch.Tensor
    objective: torch.Tensor
    projected_gradient: torch.Tensor
    foot_position_error: torch.Tensor
    foot_orientation_error: torch.Tensor
    box_error: torch.Tensor
    ground_z: torch.Tensor
    collision_depth: torch.Tensor
    support_drift: torch.Tensor
    failure: torch.Tensor


@dataclass(frozen=True, slots=True)
class SQPNumericalConfig:
    """SQP/QP 数值配置；清晰区分冻结基线版本 A（M3.14）与数值加固版本 B（M3.14.1）。"""

    hardened: bool = True
    qp_inset: float = 2e-9
    primal_tolerance: float = 5e-10
    kkt_tolerance: float = 5e-10
    qp_budget: int = 36
    qp_retry_budget: int = 48
    normalize_kkt: bool = False
    regularization_retries: tuple[float, ...] = (1e-12, 1e-10, 1e-8)
    bound_tolerance: float = 5e-13
    trust_tolerance: float = 1e-7


M314_FROZEN_CONFIG = SQPNumericalConfig(
    hardened=False,
    qp_inset=2e-8,
    primal_tolerance=5e-10,
    kkt_tolerance=1e-11,
    qp_budget=36,
    qp_retry_budget=36,
    normalize_kkt=False,
    regularization_retries=(),
    bound_tolerance=5e-13,
    trust_tolerance=1e-7,
)
M3141_HARDENED_CONFIG = SQPNumericalConfig()


@dataclass(slots=True)
class _Space:
    shift: torch.Tensor
    null: torch.Tensor
    identity: torch.Tensor
    consistent: torch.Tensor


class BatchedSQP:
    """只消元逐帧固定的上身等式，所有下肢盒约束仍进入每一次 QP。"""

    def __init__(self, fk, cpu_solver):
        if fk.dtype != torch.float64 or cpu_solver.upper_settings.mode != "preserve":
            raise ValueError("严格 SQP 使用 FP64 和 M3.10 的固定上身等式")
        self.fk, self.geometry = fk, BatchedGeometry(fk)
        self.strict_bound_qp = False
        # 历史调用保持 A，阶段入口显式切换到 B。
        self.numerical = M314_FROZEN_CONFIG
        self.last_diagnostics = None
        self.trace = None
        cpu = cpu_solver.optimizer
        self.settings = cpu.settings
        self.upper_body = fk.index(cpu_solver.upper_indices)
        self.free = fk.index([i for i in range(27) if i not in set(cpu_solver.upper_indices)])
        self.lower, self.upper = fk.tensor(cpu.lower), fk.tensor(cpu.upper)
        self.speed = fk.tensor([0.]*27)
        self.speed[fk.motor] = fk.speed_limit*DT
        self.trust = fk.tensor([self.settings.trust_joint_rad]*27)
        self.trust[fk.translate], self.trust[fk.angles] = self.settings.trust_translation_m, self.settings.trust_rotation_rad
        eye = torch.eye(27, dtype=fk.dtype, device=fk.device)
        self.motor_selector = eye[fk.motor][:, self.free]
        self.root_selector = eye[fk.translate][:, self.free]
        w = cpu.weights
        self.w_base = fk.tensor([w.root_xy, w.root_xy, w.root_z, *([w.root_orientation]*3), *([w.posture]*21)])
        self.w_v = fk.tensor([*([w.velocity]*21), *([w.root_velocity]*3)])
        self.w_a = fk.tensor([*([w.acceleration]*21), *([w.root_acceleration]*3)])
        motor_name = list(cpu_solver.tasks.robot.joint_names)
        upper_motor = fk.index([i for i, name in enumerate(motor_name) if not name.startswith("leg_")])
        for weights in (self.w_base[6:], self.w_v, self.w_a):
            weights[upper_motor] = 0.
        self.velocity_columns = torch.cat((self.motor_selector, self.root_selector), dim=0)
        self.trajectory_columns = torch.cat((fk.motor, fk.translate))

    @property
    def hardened_sqp(self):
        return bool(self.numerical.hardened)

    @hardened_sqp.setter
    def hardened_sqp(self, enabled: bool):
        self.numerical = M3141_HARDENED_CONFIG if enabled else M314_FROZEN_CONFIG

    @property
    def _use_hardened(self):
        return bool(self.strict_bound_qp and self.numerical.hardened)

    def set_version(self, version: str):
        """按名称切换 SQP 数值模式：legacy(M3.13-R2) / A(冻结 M3.14) / B(M3.14.1 加固)。"""
        key = version.strip().lower()
        if key in ("legacy", "m313", "m3.13", "m3.13-r2"):
            self.strict_bound_qp = False
            self.numerical = M314_FROZEN_CONFIG
        elif key in ("a", "m314", "m3.14"):
            self.strict_bound_qp = True
            self.numerical = M314_FROZEN_CONFIG
        elif key in ("b", "m3141", "m3.14.1"):
            self.strict_bound_qp = True
            self.numerical = M3141_HARDENED_CONFIG
        else:
            raise ValueError(f"未知 SQP 版本模式: {version}")

    def _canonical(self, q, target):
        value = q.clone()
        value[:, self.upper_body] = target.posture[:, self.upper_body]
        return value

    def _bounds(self, previous, age, target):
        low, high = self.lower.expand_as(previous).clone(), self.upper.expand_as(previous).clone()
        motor, upper = self.fk.motor, self.upper_body
        low[:, motor] = choose(age > 0, torch.maximum(low[:, motor], previous[:, motor]-self.speed[motor]), low[:, motor])
        high[:, motor] = choose(age > 0, torch.minimum(high[:, motor], previous[:, motor]+self.speed[motor]), high[:, motor])
        fixed = target.posture[:, upper]
        low[:, upper], high[:, upper] = torch.maximum(low[:, upper], fixed), torch.minimum(high[:, upper], fixed)
        if isinstance(target, ContinuousTerrainTarget):
            z = self.fk.solver_names.index("root_z")
            low[:, z] = torch.maximum(low[:, z], target.root_z_box[:, 0])
            high[:, z] = torch.minimum(high[:, z], target.root_z_box[:, 1])
        return low, high

    @staticmethod
    def _box_violation(value, lower, upper):
        """计算构型相对双边盒约束的最大越界量，与终验 box_error 定义完全一致。"""
        return torch.maximum(lower-value, value-upper).clamp_min(0.).amax(-1)

    @staticmethod
    def _in_box(value, lower, upper):
        return ((value >= lower-1e-7) & (value <= upper+1e-7)).all(-1)

    def _in_box_hardened(self, value, phys_low, phys_high, trust_low, trust_high, *, phys_tol=None):
        """统一物理盒终验语义（bound_tol）与未内缩信赖域容差，消除线搜索与终验之间的缝隙。"""
        tol = self.numerical.bound_tolerance if phys_tol is None else phys_tol
        return ((self._box_violation(value, phys_low, phys_high) <= tol)
                & (self._box_violation(value, trust_low, trust_high) <= self.numerical.trust_tolerance))

    def _qp_box(self, q, phys_low, phys_high, trust_low, trust_high, *, use_inset):
        """构造自由坐标相对增量盒；inset 仅作用于真实物理位置/速度盒，绝不收缩信赖域。"""
        if use_inset:
            inset = torch.minimum((phys_high-phys_low)*.25, self.trust*.25).clamp(0., self.numerical.qp_inset)
            lo = torch.maximum(phys_low+inset, trust_low)
            hi = torch.minimum(phys_high-inset, trust_high)
        else:
            lo = torch.maximum(phys_low, trust_low)
            hi = torch.minimum(phys_high, trust_high)
        return lo[:, self.free]-q[:, self.free], hi[:, self.free]-q[:, self.free]

    def _evaluate(self, q, target, foot_link, *, jacobians=False):
        fk = self.fk
        pose = fk.configuration(q)
        fr = qlog(qmul(pose.foot_orientation, qinv(target.sole_q)))
        rr = qlog(qmul(pose.link_orientation[:, fk.base], qinv(target.root_q)))
        error = torch.cat((pose.foot_link_position-foot_link, fr), -1)
        root = torch.cat((pose.link_position[:, fk.base]-target.root, rr), -1)
        if not jacobians:
            return pose, error, root, None, None
        fj, rj = fk.pose_jacobians(pose, q[:, fk.angles], fr, rr)
        return pose, error, root, fj[..., self.free], rj[..., self.free]

    def _foot_ok(self, error, *, restoring=False):
        s = self.settings
        pos = s.foot_restoration_position_m if restoring else s.foot_position_tolerance_m
        rot = s.foot_restoration_orientation_rad if restoring else s.foot_orientation_tolerance_rad
        return ((torch.linalg.vector_norm(error[..., :3], dim=-1).amax(-1) <= pos)
                & (torch.linalg.vector_norm(error[..., 3:], dim=-1).amax(-1) <= rot))

    def _space(self, jacobian, error):
        s = self.settings
        u, sig, vt = torch.linalg.svd(jacobian, full_matrices=True)
        keep = sig > torch.maximum(sig[:, :1]*s.rank_relative_tolerance, sig.new_tensor(s.rank_absolute_tolerance))
        e = error.flatten(1)
        k = sig.shape[1]
        inverse = torch.where(keep, sig.clamp_min(1e-30).reciprocal(), 0.)
        shift = -matvec(vt[:, :k].mT, matvec(u.mT, e)*inverse)
        error_norm = torch.linalg.vector_norm(e, dim=-1)
        consistent = torch.linalg.vector_norm(matvec(jacobian, shift)+e, dim=-1) <= (
            s.rank_absolute_tolerance+s.rank_relative_tolerance*error_norm)
        if bool(keep.all()):
            z = vt[:, k:].mT
            diagonal = z.new_zeros((len(z), z.shape[-1]))
        else:
            # 秩不同仍保留统一形状，固定被消元坐标，不借用其他环境的零空间。
            pad = torch.zeros_like(vt[:, k:, 0], dtype=torch.bool)
            diagonal = torch.cat((keep, pad), -1).to(vt.dtype)
            z = vt.mT*(1.-diagonal[:, None])
        identity = torch.eye(z.shape[-1], device=z.device, dtype=z.dtype)
        return _Space(shift, z, identity, consistent), diagonal

    def _reduce(self, space, disabled, hessian, gradient, low, high, mask, *, physical_box=False):
        z, shift = space.null, space.shift
        if hessian is None:
            reduced_h = space.identity.expand(len(z), -1, -1)
            reduced_g = matvec(z.mT, gradient)
        else:
            reduced_h = z.mT @ hessian @ z+torch.diag_embed(disabled)
            reduced_g = matvec(z.mT, gradient+matvec(hessian, shift))
        if self._use_hardened and physical_box:
            cfg = self.numerical
            result = qp_batch(reduced_h, reduced_g, z, low-shift, high-shift, mask & space.consistent,
                              budget=cfg.qp_budget, primal_tolerance=cfg.primal_tolerance,
                              kkt_tolerance=cfg.kkt_tolerance, normalize_kkt=cfg.normalize_kkt,
                              regularization_retries=cfg.regularization_retries, retry_budget=cfg.qp_retry_budget)
        elif self.strict_bound_qp:
            # 只给内点 QP 留舍入余量，原机械/速度盒仍用于验收。
            inset = ((high-low)*.25).clamp(0., 2e-8)
            result = qp_batch(reduced_h, reduced_g, z, low+inset-shift, high-inset-shift,
                              mask & space.consistent, budget=36, primal_tolerance=5e-10, kkt_tolerance=1e-11)
        else:
            result = qp_batch(reduced_h, reduced_g, z, low-shift, high-shift, mask & space.consistent)
        if self.trace is not None:
            self.last_diagnostics = result
        null_motion = matvec(z, result.solution)
        return shift+null_motion, result.success, torch.linalg.vector_norm(null_motion, dim=-1)

    def _cost_model(self, q, root, root_jac, target, previous, older, age):
        j, c = self.fk.motor, self.trajectory_columns
        r0 = torch.cat((root, q[:, j]-target.posture[:, j]), dim=-1)
        v = (q[:, c]-previous[:, c])/DT-target.prior_velocity[:, c]
        a = (q[:, c]-2*previous[:, c]+older[:, c])/DT**2-target.prior_acceleration[:, c]
        r = torch.cat((r0, v, a), dim=-1)
        w = torch.cat((self.w_base.expand(len(q), -1), (age > 0)[:, None]*self.w_v,
                       (age > 1)[:, None]*self.w_a), dim=-1)
        if root_jac is None:
            return r, w, None
        base = torch.cat((root_jac, self.motor_selector.expand(len(q), -1, -1)), dim=1)
        columns = self.velocity_columns.expand(len(q), -1, -1)
        return r, w, torch.cat((base, columns/DT, columns/DT**2), dim=1)

    def _restore(self, q, active, target, foot_link, low, high, *, monotone, physical=None):
        for _ in range(self.settings.restoration_steps):
            _, e, _, j, _ = self._evaluate(q, target, foot_link, jacobians=True)
            need = active & ~self._foot_ok(e, restoring=True)
            if not bool(need.any()):
                break
            sp, disabled = self._space(j, e)
            box = self._qp_box(q, *physical, low, high, use_inset=True) if physical is not None else (
                low[:, self.free]-q[:, self.free], high[:, self.free]-q[:, self.free])
            d, ok, _ = self._reduce(sp, disabled, None, torch.zeros_like(sp.shift), *box, need,
                                    physical_box=physical is not None)
            candidate = q.clone()
            candidate[:, self.free] += d
            _, fresh, *_ = self._evaluate(candidate, target, foot_link)
            better = torch.linalg.vector_norm(fresh.flatten(1), dim=-1) < torch.linalg.vector_norm(e.flatten(1), dim=-1)
            in_box = self._in_box_hardened(candidate, *physical, low, high) if physical is not None else self._in_box(candidate, low, high)
            accepted = need & ok & in_box & (better if monotone else True)
            q = choose(accepted, candidate, q)
            active = accepted
            if not bool(active.any()):
                break
        return q

    def _search(self, q, active, delta, stage, target, previous, older, age, foot_link, lo, hi,
                res, w, foot, gradient, count, damping, *, physical=None):
        s = self.settings
        accepted = torch.zeros_like(active)
        chosen = q
        cost = .5*(w*res.square()).sum(-1)
        minimum_decrease = 16*(torch.nextafter(cost, torch.full_like(cost, torch.inf))-cost)
        in_box = (lambda x: self._in_box_hardened(x, *physical, lo, hi)) if physical is not None else (lambda x: self._in_box(x, lo, hi))
        for line in range(s.line_search_steps):
            trial = active & ~accepted
            if not bool(trial.any()):
                break
            candidate = q.clone()
            candidate[:, self.free] += (.5**line)*delta
            trial &= in_box(candidate)
            if not bool(trial.any()):
                continue
            candidate = self._restore(candidate, trial, target, foot_link, lo, hi, monotone=False, physical=physical)
            _, new_foot, new_root, *_ = self._evaluate(candidate, target, foot_link)
            new_res, _, _ = self._cost_model(candidate, new_root, None, target, previous, older, age)
            decrease = .5*(w*(res-new_res)*(res+new_res)).sum(-1)
            armijo = 1e-4*(-(gradient*(candidate-q)[:, self.free]).sum(-1)).clamp_min(0.)
            accept = (trial & self._foot_ok(new_foot, restoring=True) & in_box(candidate)
                      & ((decrease > torch.maximum(minimum_decrease, armijo)) | ~self._foot_ok(foot)))
            if self.trace is not None:
                self.trace(stage, age=age, active=trial, iteration=count, damping=damping, alpha=.5**line,
                           residual=new_foot, cost=cost, decrease=decrease, armijo=armijo,
                           rounding=minimum_decrease, accept=accept)
            chosen = choose(accept, candidate, chosen)
            accepted |= accept
        return chosen, accepted

    @torch.no_grad()
    def solve_batch(self, guess, target, previous, older, age, active_mask, *, previous_sole=None,
                    previous_contacts=None):
        """首节点冻结初值，后续暖启；缺少有效解的环境带明确失败码。"""
        fk, s = self.fk, self.settings
        valid = torch.isfinite(guess).all(-1) & torch.isfinite(previous).all(-1) & torch.isfinite(older).all(-1)
        for tensor in (target.sole, target.sole_q, target.root, target.root_q, target.posture,
                       target.prior_velocity, target.prior_acceleration):
            valid &= torch.isfinite(tensor.flatten(1)).all(-1)
        valid &= ((torch.linalg.vector_norm(target.sole_q, dim=-1)-1.).abs() <= 2e-6).all(-1)
        valid &= (torch.linalg.vector_norm(target.root_q, dim=-1)-1.).abs() <= 2e-6
        if not bool(valid.all()):
            # 无效行用有限占位值参与设备算子，始终标记为不可发布。
            unit = guess.new_tensor([1., 0., 0., 0.])
            zero = torch.zeros_like(guess)
            guess, previous, older = (choose(valid, x, zero) for x in (guess, previous, older))
            target = replace(target, sole=choose(valid, target.sole, 0.*guess[:, None, :3]),
                             sole_q=choose(valid, target.sole_q, unit), root=choose(valid, target.root, guess[:, :3]),
                             root_q=choose(valid, target.root_q, unit), posture=choose(valid, target.posture, zero),
                             prior_velocity=choose(valid, target.prior_velocity, zero),
                             prior_acceleration=choose(valid, target.prior_acceleration, zero))
        foot_link = target.sole-qrot(target.sole_q, fk.sole_offset[None])
        low, high = self._bounds(previous, age, target)
        physical = (low, high) if self._use_hardened else None
        box_exists = (low <= high).all(-1)
        initial = age == 0
        active = active_mask & valid & box_exists & ~initial
        failure = torch.full_like(age, Failure.ITERATION_LIMIT)
        failure = torch.where(active_mask, failure, Failure.INACTIVE)
        failure = torch.where(active_mask & ~box_exists, Failure.BOX_INFEASIBLE, failure)
        failure = torch.where(active_mask & ~valid, Failure.INVALID_INPUT, failure)
        q = choose(initial, guess, self._canonical(torch.minimum(torch.maximum(guess, low), high), target))
        count = torch.zeros_like(age)
        rejected = torch.zeros_like(age)
        damping = guess.new_full(age.shape, s.damping)
        identity = torch.eye(len(self.free), dtype=guess.dtype, device=guess.device)
        converged = active_mask & valid & box_exists & initial
        terminal_pg = guess.new_full(age.shape, torch.inf)

        for _ in range(s.maximum_iterations):
            if not bool(active.any()):
                break
            count += active
            lo, hi = torch.maximum(low, q-self.trust), torch.minimum(high, q+self.trust)
            q = self._restore(q, active, target, foot_link, lo, hi, monotone=True, physical=physical)
            if self.strict_bound_qp:
                # QP、线搜索和终止投影用恢复后同一信赖盒，避免旧中心误判驻点。
                lo, hi = torch.maximum(low, q-self.trust), torch.minimum(high, q+self.trust)
            _, foot, root, fj, rj = self._evaluate(q, target, foot_link, jacobians=True)
            res, w, j = self._cost_model(q, root, rj, target, previous, older, age)
            gradient = matvec(j.mT, w*res)
            hessian = j.mT @ (w[..., None]*j)+damping[:, None, None]*identity
            space, disabled = self._space(fj, foot)
            lower, upper = lo[:, self.free]-q[:, self.free], hi[:, self.free]-q[:, self.free]
            if physical is not None:
                interior = self._qp_box(q, low, high, lo, hi, use_inset=True)
                # 投影驻点针对真实物理盒；局部信赖域仅限制实际搜索步。
                projection = (low[:, self.free]-q[:, self.free], high[:, self.free]-q[:, self.free])
            else:
                interior = projection = (lower, upper)
            attempted = active if self.trace is None else active.clone()
            delta, qp_ok, _ = self._reduce(space, disabled, hessian, gradient, *interior, active,
                                            physical_box=physical is not None)
            qp_diagnostics = self.last_diagnostics if self.trace is not None else None
            failure = torch.where(active & ~space.consistent, Failure.FOOT_LINEARIZATION, failure)
            failure = torch.where(active & space.consistent & ~qp_ok, Failure.QP_FAILED, failure)
            active &= qp_ok
            feasible = self._foot_ok(foot, restoring=self.strict_bound_qp)
            small = active & (delta.abs().amax(-1) < s.step_tolerance) & feasible
            if bool(small.any()):
                _, ok, pg = self._reduce(space, disabled, None, gradient, *projection, small, physical_box=physical is not None)
                done = small & ok & (pg <= s.projected_gradient_tolerance)
                converged |= done
                terminal_pg = torch.where(done, pg, terminal_pg)
                active &= ~done
            if self.trace is not None:
                self.trace("sqp", age=age, active=attempted,
                           iteration=count, damping=damping, residual=foot,
                           jacobian=fj, delta=delta, gradient=gradient, q=q, low=low, high=high, qp=qp_ok,
                           qp_diagnostics=qp_diagnostics)
            chosen, accepted = self._search(q, active, delta, "line", target, previous, older, age, foot_link,
                                            lo, hi, res, w, foot, gradient, count, damping, physical=physical)
            stuck = active & ~accepted
            if bool(stuck.any()):
                projected, ok, pg = self._reduce(space, disabled, None, gradient, *projection, stuck, physical_box=physical is not None)
                done = stuck & ok & feasible & (pg <= s.projected_gradient_tolerance)
                converged |= done
                terminal_pg = torch.where(done, pg, terminal_pg)
                active &= ~done
                if self.strict_bound_qp:
                    # 高斯—牛顿方向停滞时，沿同一盒的可行投影梯度重试；验收条件相同。
                    retry = stuck & ~done & ok & feasible
                    if bool(retry.any()):
                        fresh, moved = self._search(q, retry, projected, "projected_line", target, previous, older,
                                                    age, foot_link, lo, hi, res, w, foot, gradient, count, damping, physical=physical)
                        chosen = choose(moved, fresh, chosen)
                        accepted |= moved
            q = chosen
            rejected = torch.where(accepted, 0, rejected+(active & ~accepted))
            damping = torch.where(accepted, (damping/3).clamp_min(s.damping), (damping*10).clamp_max(s.maximum_damping))
            exhausted = active & (rejected > s.damping_retries)
            failure = torch.where(exhausted, Failure.LINE_SEARCH, failure)
            active &= ~exhausted

        pose, foot, root, fj, rj = self._evaluate(q, target, foot_link, jacobians=True)
        res, w, j = self._cost_model(q, root, rj, target, previous, older, age)
        objective = .5*(w*res.square()).sum(-1)
        pg = guess.new_full(age.shape, torch.inf)
        need = converged & ~initial
        stationary = initial
        if self.strict_bound_qp:
            # 驻点证明针对已接受的同一构型；硬约束仍由最终真实 FK 独立复核。
            pg = terminal_pg
            stationary = initial | (pg <= s.projected_gradient_tolerance)
        elif bool(need.any()):
            space, disabled = self._space(fj, foot)
            gradient = matvec(j.mT, w*res)
            _, ok, values = self._reduce(space, disabled, None, gradient,
                                         torch.maximum(low-q, -self.trust)[:, self.free],
                                         torch.minimum(high-q, self.trust)[:, self.free], need)
            pg = torch.where(need & ok, values, pg)
            stationary = initial | (ok & (pg <= s.projected_gradient_tolerance))

        with torch.profiler.record_function("m311.geo_validation"):
            ground, depth = geometry_clearance(self.geometry, pose, target)
        pos_error = torch.linalg.vector_norm(pose.foot_position-target.sole, dim=-1)
        angle_error = torch.linalg.vector_norm(foot[..., 3:], dim=-1)
        box_error = torch.maximum(low-q, q-high).clamp_min(0.).amax(-1)
        drift = torch.zeros_like(pos_error)
        if previous_sole is not None:
            lock = previous_contacts & target.contacts & (age > 0)[:, None]
            drift = torch.where(lock, torch.linalg.vector_norm(pose.foot_position-previous_sole, dim=-1), 0.)
        bound_tol = self.numerical.bound_tolerance if self.strict_bound_qp else 1e-7
        acceptable = (self._foot_ok(foot, restoring=self.strict_bound_qp) & (pos_error.amax(-1) <= s.foot_position_tolerance_m)
                      & (box_error <= bound_tol) & (q[:, self.upper_body] == target.posture[:, self.upper_body]).all(-1)
                      & (depth <= self.geometry.depth_tolerance) & (ground.amin(-1) >= -.001)
                      & (drift.amax(-1) <= 2*s.foot_position_tolerance_m)
                      & target.reachable & torch.isfinite(q).all(-1) & torch.isfinite(pose.com).all(-1))
        success = converged & stationary & acceptable
        failure = torch.where(converged & ~stationary, Failure.TERMINAL_PROJECTION, failure)
        failure = torch.where(converged & stationary & ~acceptable, Failure.VALIDATION, failure)
        failure = torch.where(success, Failure.OK, failure)
        return SolvedFrame(q, pose, success, count, objective, pg, pos_error.amax(-1), angle_error.amax(-1),
                           box_error, ground.amin(-1), depth, drift.amax(-1), failure)
