"""保留原固定根路径，只给未通过的环境调用纯浮基零空间求解。"""

from dataclasses import replace
from functools import partial

import torch

from .m311_kinematics import choose
from .m311_solver import Failure
from .m312_ik import BatchSolution
from .m80_ik import AblationGenerator, FloatingIK, FloatingSettings, nullspace_step


A, B = MODES = ("hybrid_sqp", "floating_nullspace_fallback")


class HistoricalSeedIK(FloatingIK):
    def _seed(self, target, previous, older):
        # 根和双腿从上一帧验收解开始；上身仍严格固定在当前的先验。
        seed = previous.clone()
        seed[:, self.original.upper_body] = target.posture[:, self.original.upper_body]
        return seed


class PhaseAwareIK(HistoricalSeedIK):
    """单支撑分层诊断；双支撑和无支撑仍同时约束双足。"""

    def _direction(self, j, f, jb, b, damp, target):
        cfg, eye = self.config, self.jacobian.eye18
        both = target.contacts.sum(-1) != 1
        stance = (target.contacts | both[:, None]).repeat_interleave(6, -1)
        js = j * stance[..., None]
        u, s, vh = torch.linalg.svd(js, full_matrices=False)
        keep = s > s[:, :1]*cfg.rank_rtol
        gain = torch.where(keep, s/(s.square()+damp), 0.)
        d0 = (vh.mT @ (gain*(u.mT @ (-f*stance)[..., None]).squeeze(-1))[..., None]).squeeze(-1)
        n0 = eye-vh.mT @ (keep[..., None]*vh)
        d1, d2 = nullspace_step((j @ n0)*(~stance)[..., None],
                                (f+(j @ d0[..., None]).squeeze(-1))*(~stance),
                                jb @ n0, b+(jb @ d0[..., None]).squeeze(-1), damp, cfg.rank_rtol, eye)
        main = d0+(n0 @ d1[..., None]).squeeze(-1)
        secondary = (n0 @ d2[..., None]).squeeze(-1)
        return main, secondary

    def _merit(self, f, b, target):
        # 只用于离线难例诊断；支撑残差优先回溯，最终门槛仍完全共享。
        one = target.contacts.sum(-1) == 1
        w = torch.where(one[:, None] & target.contacts, 10., 1.)
        return ((f*self.jacobian.task_scale).square().sum(-1)*w).sum(-1)


class FallbackIK:
    def __init__(self, shared, config, *, warm="history"):
        self.shared = shared
        cls = {"history": HistoricalSeedIK, "m80": FloatingIK, "phase": PhaseAwareIK}[warm]
        self.null = cls(shared, "floating_nullspace", config)
        self.nominal_root = None
        # 最终分层与调用分开；保留原 level_counts 五列的语义。
        self.null_counts = shared.fk.index([0, 0])
        self.observe = None

    def __getattr__(self, name):
        return getattr(self.shared, name)

    @torch.no_grad()
    def solve_batch(self, guess, target, previous, older, age, active_mask, *, previous_sole=None,
                    previous_contacts=None):
        q, count, state, eligible, finite, box, _, _, _ = self.shared.fixed_with_retry(
            guess, target, previous, older, age, active_mask, previous_sole, previous_contacts)
        fixed = state[1].clone()
        called = eligible & ~fixed & (age > 0) & target.reachable
        ids = called.nonzero(as_tuple=True)[0]
        success = torch.zeros_like(fixed)
        level = fixed.long()
        failure = torch.where(active_mask, Failure.VALIDATION, Failure.INACTIVE)
        failure = torch.where(active_mask & ~box, Failure.BOX_INFEASIBLE, failure)
        failure = torch.where(active_mask & ~finite, Failure.INVALID_INPUT, failure)
        diagnostic = self.observe
        if diagnostic is not None:
            diagnostic(called, state[2], state[3], state[7])
        cost = q.new_full(age.shape, torch.nan)
        if len(ids):
            local = self._target(target, ids)
            if self.nominal_root is not None:
                local = replace(local, root=self.nominal_root[ids])
            # 浮基求解与原局部/SQP 没有调用关系；完整验收失败原样保留。
            with torch.profiler.record_function("m81.nullspace_fallback"):
                res = self.null.solve_batch(previous[ids], local, previous[ids], older[ids], age[ids],
                                            called[ids], previous_sole=self._slice(previous_sole, ids),
                                            previous_contacts=self._slice(previous_contacts, ids))
            state = list(state)
            self._merge(state, ids, (res.pose, res.success, res.foot_position_error, res.foot_orientation_error,
                                     res.box_error, res.ground_z, res.collision_depth, res.support_drift), called[ids])
            q[ids], cost[ids], failure[ids] = res.q, res.objective, res.failure
            count[ids] += res.iterations
            success[ids] = res.success
            level[ids] = 2
            self.null_counts += torch.stack((called.sum(), res.success.sum()))
        pose, ok, ep, er, excess, ground, depth, drift = state
        failure = torch.where(ok, Failure.OK, failure)
        off = torch.zeros_like(fixed)
        if self.level_counts is not None:
            self.level_counts.add_(torch.stack((active_mask, fixed, success, off, ok)).sum(-1))
        return BatchSolution(q, pose, ok, count, cost, torch.full_like(cost, torch.nan), ep, er, excess,
                             ground, depth, drift, failure, level, off, fixed, success,
                             pose.link_position[:, self.fk.base], pose.link_orientation[:, self.fk.base],
                             q[:, self.fk.motor])


class Generator(AblationGenerator):
    def __init__(self, *args, m81_mode=A, floating=FloatingSettings(), capture_nominal=False, **kwargs):
        super().__init__(*args, floating=floating, **kwargs)
        self.capture_nominal = capture_nominal
        self.use_fallback = m81_mode == B
        self.nominal_root = None
        if m81_mode == B:
            self.solver = FallbackIK(self.solver, floating)
        elif m81_mode != A:
            raise ValueError(m81_mode)

    def reset(self, *args, **kwargs):
        if self.use_fallback:
            self.solver.nominal_root = None
        return super().reset(*args, **kwargs)

    def _motion_target(self, foot, p, *args, **kwargs):
        if self.capture_nominal:
            self.nominal_root = p
        if self.use_fallback:
            self.solver.nominal_root = p
        return super()._motion_target(foot, p, *args, **kwargs)


def generator_type(mode, cfg, **kwargs):
    return partial(Generator, m81_mode=cfg["solver"] if mode is None else mode,
                   floating=FloatingSettings(**cfg["floating"]), **kwargs)
