"""跨环境张量化的足步事件、解析摆动及局部 Root 规划。"""

from __future__ import annotations

from math import pi
from typing import NamedTuple

import numpy as np
import torch

from .m311_kinematics import choose, qexp, qinv, qlog, qmul, qrot, qyaw, yaw
from .m311_qp import matvec, qp_batch
from .m311_solver import DT


def smooth(t):
    t = t.clamp(0., 1.)
    return t**3*(10-15*t+6*t.square())


def rotate(xy, angle):
    x, y = xy.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c*x-s*y, s*x+c*y), dim=-1)


def combine(a, b):
    return torch.cat((a[..., :2]+rotate(b[..., :2], a[..., 2]), (a[..., 2]+b[..., 2])[..., None]), dim=-1)


def inverse(a):
    return torch.cat((rotate(-a[..., :2], -a[..., 2]), -a[..., 2:]), dim=-1)


def se2_exp(x):
    angle = x[..., 2]
    c = torch.sinc(angle/pi)
    s = .5*angle*torch.sinc(.5*angle/pi).square()
    vx, vy = x[..., 0], x[..., 1]
    return torch.stack((c*vx-s*vy, s*vx+c*vy, angle), dim=-1)


def se2_log(x):
    angle = x[..., 2]
    c = torch.sinc(angle/pi)
    s = .5*angle*torch.sinc(.5*angle/pi).square()
    norm = (c.square()+s.square()).clamp_min(1e-18)
    vx, vy = x[..., 0], x[..., 1]
    return torch.stack(((c*vx+s*vy)/norm, (-s*vx+c*vy)/norm, angle), dim=-1)


class FixedPrior:
    """直接加载 M3.10 波形和导数，保存初始化所需的同一站姿。"""

    def __init__(self, fk, path):
        with np.load(path, allow_pickle=False) as data:
            if (data["source_clip"].item() != "forward_012" or data["standing_clip"].item() != "standing_011"
                    or tuple(data["joint_names"]) != fk.joint_names):
                raise ValueError("M3.11 需要 M3.10 的具名固定周期档案")
            np.testing.assert_allclose(data["source_time"][[0, -1]], (1.62, 3.62), atol=1e-10)
            self.phase = fk.tensor(data["phase"])
            self.events = fk.tensor(data["event_phase"])
            self.spline = fk.tensor(data["spline_coefficients"].transpose(1, 0, 2))
            self.derivative = fk.tensor(data["derivative_coefficients"].transpose(1, 0, 2))
            self.standing_p = fk.tensor(data["standing_root_position"])
            self.standing_q = fk.tensor(data["standing_root_quaternion"])
            self.standing_j = fk.tensor(data["standing_joint_position"])
            x = np.diff(data["event_phase"])
            self.touch_rate = min(pi, 1.8*float(np.min(x/np.tile([1.2*.20+DT, 1.2*.80+DT], 2))))

    def sample(self, phase):
        wrapped = phase.remainder(self.phase[-1])
        slot = (torch.searchsorted(self.phase, wrapped.contiguous(), right=True)-1).clamp(0, len(self.phase)-2)
        x = (wrapped-self.phase[slot])[..., None]
        a, b, c, d = self.spline[slot].unbind(-2)
        velocity = self.derivative[slot]
        return ((a*x+b)*x+c)*x+d, (velocity[..., 0, :]*x+velocity[..., 1, :])*x+velocity[..., 2, :]


class GaitState(NamedTuple):
    tick: torch.Tensor
    completed: torch.Tensor
    kind: torch.Tensor
    was_moving: torch.Tensor
    start: torch.Tensor
    lift: torch.Tensor
    end: torch.Tensor
    last_frequency: torch.Tensor
    remainder: torch.Tensor
    anchor: torch.Tensor
    stance: torch.Tensor
    stance_q: torch.Tensor
    stance_since: torch.Tensor
    goal: torch.Tensor
    goal_q: torch.Tensor
    command: torch.Tensor
    base_phase: torch.Tensor
    reverse: torch.Tensor


class FootNode(NamedTuple):
    sole: torch.Tensor
    sole_q: torch.Tensor
    contacts: torch.Tensor
    progress: torch.Tensor
    weight: torch.Tensor
    center: torch.Tensor
    landed: torch.Tensor
    phase: torch.Tensor
    clock: torch.Tensor
    prior_phase: torch.Tensor
    phase_rate: torch.Tensor
    style: torch.Tensor
    style_rate: torch.Tensor
    reverse: torch.Tensor


class RootPlan(NamedTuple):
    position: torch.Tensor
    orientation: torch.Tensor
    posture: torch.Tensor
    reachable: torch.Tensor
    stitch_tick: torch.Tensor
    stitch: torch.Tensor


class BatchedGait:
    def __init__(self, fk, prior, *, width=.24, height=.05, clearance=.003, prepare_s=.40):
        self.fk, self.prior = fk, prior
        self.width, self.height, self.clearance = width, height, clearance
        self.prepare = round(prepare_s/DT)
        self.side = fk.index([0, 1])

    def initial(self, pose, q, toe_yaw=None):
        b = len(q)
        zero = q.new_zeros(b)
        tick = torch.zeros(b, dtype=torch.long, device=q.device)
        heading = yaw(pose.link_orientation[:, self.fk.base])
        foot_center = pose.foot_position.mean(1)
        center = torch.cat((foot_center[:, :2], heading[:, None]), -1)
        toes = yaw(pose.foot_orientation)-heading[:, None] if toe_yaw is None else toe_yaw
        stance = pose.foot_position
        upper = q[:, self.fk.motor]
        standing_xy = rotate((q[:, self.fk.translate]-foot_center)[:, :2], -heading)
        standing_z = q[:, self.fk.translate][:, 2]-foot_center[:, 2]
        standing_rot = qlog(qmul(qinv(qyaw(heading)), pose.link_orientation[:, self.fk.base]))
        style = torch.cat((upper, standing_xy, standing_z[:, None], standing_rot), -1)
        state = GaitState(tick, tick, tick, tick.bool(), tick, tick, tick, zero, zero, center,
                          stance, pose.foot_orientation, tick[:, None].expand(b, 2)-6,
                          stance[:, 0], pose.foot_orientation[:, 0], q.new_zeros((b, 3)),
                          self.prior.events[2].expand(b), tick.bool())
        return state, self.observe(state, tick.bool(), self.side[0]), style, toes

    def _center(self, anchor, command, period, u):
        twist = torch.stack((command[:, 0], torch.zeros_like(u), command[:, 2]*period*DT), -1)
        return combine(anchor, se2_exp(u[:, None]*twist))

    def advance(self, s, request, toes):
        state, landed, old_side = self.advance_state(s, request, toes)
        return state, self.observe(state, landed, old_side)

    def advance_state(self, s, request, toes):
        tick = s.tick+1
        had = s.kind > 0
        landed = had & (tick == s.end)
        old_side = s.completed.remainder(2)
        land_mask = landed[:, None] & (self.side == old_side[:, None])
        stance = choose(land_mask, s.goal[:, None].expand_as(s.stance), s.stance)
        stance_q = choose(land_mask, s.goal_q[:, None].expand_as(s.stance_q), s.stance_q)
        stance_since = torch.where(land_mask, tick[:, None], s.stance_since)
        complete = s.completed+landed
        moving = torch.where(landed, s.kind != 3, s.was_moving)
        remainder = torch.where(landed & ~moving, 0., s.remainder)
        anchor = choose(landed, self._center(s.anchor, s.command, s.end-s.start, torch.ones_like(s.remainder)), s.anchor)
        carry = had & ~landed
        ready = ~carry & (tick >= self.prepare)
        start = ready & (request[:, 1] > 0.)
        close = ready & moving & ~start
        new = start | close
        closing = torch.stack((torch.zeros_like(s.last_frequency), s.last_frequency, torch.zeros_like(s.last_frequency)), -1)
        cmd = choose(close, closing, request)
        ideal = 50./cmd[:, 1].clamp_min(.1)+remainder
        period = ideal.round().to(torch.long)
        swing = (period*.8).round().to(torch.long).clamp_min(2)
        swing = torch.minimum(swing, period-1)
        side = complete.remainder(2)
        center = self._center(anchor, cmd, period, torch.ones_like(s.remainder))
        offset = rotate(torch.stack((torch.zeros_like(remainder), (.5-side.to(remainder.dtype))*self.width), -1),
                        center[:, 2])
        goal = torch.cat((center[:, :2]+offset, remainder.new_full((len(s.tick), 1), self.clearance)), -1)
        toe = toes.gather(1, side[:, None]).squeeze(1)
        goal_q = qyaw(center[:, 2]+toe)
        old_q = stance_q.gather(1, side[:, None, None].expand(-1, 1, 4)).squeeze(1)
        goal_q = choose((goal_q*old_q).sum(-1) < 0., -goal_q, goal_q)
        kind = torch.where(carry, s.kind, 0)
        kind = torch.where(start, torch.where(moving, 2, 1), kind)
        kind = torch.where(close, 3, kind)
        state = GaitState(tick, complete, kind, moving, torch.where(new, tick, s.start),
                          torch.where(new, tick+period-swing, s.lift), torch.where(new, tick+period, s.end),
                          torch.where(start, cmd[:, 1], s.last_frequency), torch.where(new, ideal-period, remainder),
                          anchor, stance, stance_q, stance_since, choose(new, goal, s.goal), choose(new, goal_q, s.goal_q),
                          choose(new, cmd, choose(carry, s.command, torch.zeros_like(s.command))),
                          s.base_phase+landed.to(remainder.dtype)*pi,
                          torch.where(new & (cmd[:, 0] != 0.), cmd[:, 0] < 0., s.reverse))
        return state, landed, old_side

    def observe(self, s, landed, old_side):
        active = s.kind > 0
        side = s.completed.remainder(2)
        this_side = self.side == side[:, None]
        tick, start, lift, end = s.tick, s.start, s.lift, s.end
        period = (end-start).clamp_min(1)
        elapsed = tick-start
        frac = torch.where(active, elapsed/period.to(s.remainder.dtype), 0.)
        center = choose(active, self._center(s.anchor, s.command, period, frac), s.anchor)
        swing = active & (tick >= lift)
        progress = ((tick-lift)/(end-lift).clamp_min(1).to(s.remainder.dtype)).clamp(0., 1.)
        span = smooth(progress)
        p = s.stance+(s.goal[:, None]-s.stance)*span[:, None, None]
        p[..., 2] += (self.height*64*progress**3*(1-progress)**3)[:, None]
        change = qlog(qmul(s.goal_q[:, None], qinv(s.stance_q)))
        q = qmul(qexp(change*span[:, None, None]), s.stance_q)
        swing_side = this_side & swing[:, None]
        p, q = choose(swing_side, p, s.stance), choose(swing_side, q, s.stance_q)
        contacts = ~(swing_side & (tick > lift)[:, None])
        foot_progress = torch.where(swing_side, progress[:, None], 0.)
        foot_progress = torch.where(landed[:, None] & (self.side == old_side[..., None]), 1., foot_progress)
        w = smooth((tick[:, None]-s.stance_since)/s.remainder.new_tensor(6.))
        before_lift = smooth((lift-tick)/s.remainder.new_tensor(6.))
        w = torch.where(this_side & active[:, None], torch.minimum(w, before_lift[:, None]), w)
        # 相位样条在当前步起点、离地、触地匹配真实动作事件，两端斜率固定。
        cuts = self.prior.events
        mid = torch.where(side == 0, cuts[3]-cuts[2], cuts[1]-cuts[0])
        ds = (lift-start).clamp_min(1).to(s.remainder.dtype)*DT
        ss = (end-lift).clamp_min(1).to(s.remainder.dtype)*DT
        rate = 2/(ds/mid+ss/(pi-mid))
        at_first = tick < lift
        length = torch.where(at_first, ds, ss)
        z = torch.where(at_first, elapsed, tick-lift).to(s.remainder.dtype)*DT/length
        z = z.clamp(0., 1.)
        lo, hi = torch.where(at_first, 0., mid), torch.where(at_first, mid, pi)
        m0 = torch.where(at_first, self.prior.touch_rate, rate)*length
        m1 = torch.where(at_first, rate, self.prior.touch_rate)*length
        c2, c3 = 3*(hi-lo)-2*m0-m1, 2*(lo-hi)+m0+m1
        clock_phase = s.base_phase+torch.where(active, lo+z*(m0+z*(c2+z*c3)), 0.)
        phase_rate = torch.where(active, (m0+z*(2*c2+3*z*c3))/length, 0.)
        blend = smooth(frac)
        derivative = 30*frac.square()*(1-frac).square()/(period.to(frac.dtype)*DT)
        style = torch.where(s.kind == 1, blend, torch.where(s.kind == 3, 1-blend, active))
        style_rate = torch.where(s.kind == 1, derivative, torch.where(s.kind == 3, -derivative, 0.))
        clock = pi*(s.completed+frac)
        phases = (.5*(s.completed+frac)[:, None]+.5*self.side).remainder(1.)
        return FootNode(p, q, contacts, foot_progress, w, center, landed, phases, clock, clock_phase,
                        phase_rate, style, style_rate, s.reverse)


def stack_nodes(nodes):
    return FootNode(*(torch.stack(field, dim=1) for field in zip(*nodes, strict=True)))


class BatchedRoot:
    """有限视窗的 SE(2) 足锚、TCRS 和原二阶差分高度盒约束。"""

    def __init__(self, fk, solver, prior, *, lookahead=10, refill=10):
        self.fk, self.prior = fk, prior
        self.look = self.height_look = lookahead
        self.history = 2*lookahead+3
        x = torch.arange(-lookahead, lookahead+1, device=fk.device, dtype=fk.dtype)
        window = .5+.5*(pi*x/lookahead).cos()
        self.kernel = window/window.sum()
        self.anchor_weight = smooth(1-x.abs()/lookahead)
        self.hip = fk.tensor(solver.raw.hip_offset)
        self.reach = fk.tensor(solver.raw.hip_ankle_reach)
        self.reach_scale = 1.
        self.waist = fk.joint_names.index("waist_yaw_joint")
        self.z_limit, self.accel_limit = .6*DT, 12*DT**2
        self.set_height_lookahead(lookahead, refill)

    def set_height_lookahead(self, horizon, refill):
        """高度前瞻独立于足步、横向滤波及历史长度。"""
        self.height_look = horizon
        self.matrices = {}
        for count in range(1, refill+1):
            n = count+horizon+2
            identity = torch.eye(n, device=self.fk.device, dtype=self.fk.dtype)
            self.matrices[count] = (identity[2:, 2:], torch.cat((identity[2:], identity.diff(dim=0),
                                                               identity.diff(n=2, dim=0)), dim=0))

    def _window(self, x):
        pad = lambda frame: frame.expand(-1, self.look, -1)
        return torch.cat((pad(x[:, :1]), x, pad(x[:, -1:])), dim=1).unfold(1, 2*self.look+1, 1)

    @staticmethod
    def _support_height(course, support_z):
        w = course.weight*course.contacts
        w = torch.where(w.sum(-1, keepdim=True) > 1e-10, w, course.contacts.to(w.dtype))
        return (w*support_z).sum(-1)/w.sum(-1).clamp_min(1e-10)

    def ideal(self, course, standing, support_z=None):
        # 触地间距大于修正窗口，两次触地的修正不会重叠，权重和保持原 SE(2) 结果。
        data = torch.cat((course.center, course.reverse[..., None].to(course.center.dtype)), dim=-1)
        filtered = (self._window(data)*self.kernel).sum(-1)
        center = filtered[..., :3]
        delta = se2_log(combine(course.center, inverse(center)))
        # 窗口外没有触地，修正项用零填充而非重复边界触地。
        left = delta.new_zeros((len(delta), self.look, 3))
        window = torch.cat((left, delta*course.landed[..., None], left), dim=1).unfold(1, 2*self.look+1, 1)
        center = combine(se2_exp((window*self.anchor_weight).sum(-1)), center)
        walking, _ = self.prior.sample(course.prior_phase)
        pose = standing[:, None]+course.style[..., None]*(walking-standing[:, None])
        x = pose[..., 21]+2*filtered[..., 3]*(standing[:, None, 21]-pose[..., 21])
        xy = torch.stack((x, pose[..., 22]), dim=-1)
        if support_z is None:
            z = pose[..., 23]+(course.weight*course.sole[..., 2]).sum(-1)/course.weight.sum(-1)
        else:
            # 高度以真实支撑 sole 为锚，摆脚抬升不参与，保留先验已有的 3 mm 约定。
            z = pose[..., 23]+self._support_height(course, support_z)
        root = torch.cat((center[..., :2]+rotate(xy, center[..., 2]), z[..., None]), -1)
        quat = qmul(qyaw(center[..., 2]), qexp(pose[..., 24:]))
        return root, quat, pose[..., :21]

    def plan(self, history, new, guide_p, guide_q, standing, count,
             stitch_tick, polynomial, renew, tail, active, *, support_z=None, height_trace=None,height_margin=None):
        course = FootNode(*(torch.cat((a, b), dim=1) for a, b in zip(history, new, strict=True)))
        roots, quat, posture = self.ideal(course, standing, support_z)
        before = history.center.shape[1]
        current = slice(before, before+count+self.height_look)
        if bool(renew.any()):
            past = slice(before-3, before)
            difference = torch.cat((guide_p[:, -3:, :2]-roots[:, past, :2],
                                    qlog(qmul(guide_q[:, -3:], qinv(quat[:, past])))), dim=-1)
            c0 = difference[:, -1]
            c1 = difference.diff(dim=1)[:, -1]*(.30/DT)
            c2 = .5*difference.diff(n=2, dim=1)[:, 0]*(.30/DT)**2
            coeff = torch.stack((c0, c1, c2, -10*c0-6*c1-3*c2, 15*c0+8*c1+3*c2, -6*c0-3*c1-c2), dim=1)
            polynomial = choose(renew, coeff, polynomial)
            stitch_tick = torch.where(renew, tail, stitch_tick)
        roots, quat, posture = roots[:, current].clone(), quat[:, current], posture[:, current]
        if height_margin is not None:
            # 只为已验收的连续楼梯在首 30 帧建立根高余量。原 QP 硬约束保持生效。
            ticks=tail[:,None]+torch.arange(1,roots.shape[1]+1,device=roots.device)
            roots[...,2]-=height_margin[:,None]*smooth(ticks.to(roots.dtype)/30.)
        if bool((active & (tail-stitch_tick < 15)).any()):
            steps = torch.arange(1, roots.shape[1]+1, device=roots.device)
            t = ((tail[:, None]+steps-stitch_tick[:, None]).to(roots.dtype)*DT/.30).clamp(0., 1.)
            a, b, c, d, e, f = (column[:, None] for column in polynomial.unbind(1))
            t = t[..., None]
            correction = ((((f*t+e)*t+d)*t+c)*t+b)*t+a
            roots[..., :2] += correction[..., :2]
            quat = qmul(qexp(correction[..., 2:]), quat)
        local_xy = rotate(self.hip[:, :2], posture[..., self.waist, None])
        local = torch.cat((local_xy, self.hip[:, 2:].expand(*local_xy.shape[:-1], 1)), dim=-1)
        hips = qrot(quat[:, :, None], local)
        feet, feet_q = course.sole[:, current], course.sole_q[:, current]
        ankles = feet-qrot(feet_q, self.fk.sole_offset[None, None])
        xy = torch.linalg.vector_norm(ankles[..., :2]-hips[..., :2]-roots[:, :, None, :2], dim=-1)
        reach = self.reach*self.reach_scale
        cap = (ankles[..., 2]-hips[..., 2]+(reach.square()-xy.square()).clamp_min(0.).sqrt()).amin(-1)
        fixed = guide_p[:, -2:, 2]
        nominal = roots[..., 2].clone() if height_trace is not None else None
        target = torch.cat((fixed, roots[..., 2]), dim=-1)
        eye, matrix = self.matrices[count]
        shift = matvec(matrix, target)
        lows = torch.cat((torch.full_like(cap, -torch.inf), torch.full_like(target[:, 1:], -self.z_limit),
                          torch.full_like(cap, -self.accel_limit)), dim=-1)
        highs = torch.cat((cap, torch.full_like(target[:, 1:], self.z_limit),
                           torch.full_like(cap, self.accel_limit)), dim=-1)
        bypass = ((shift <= highs+1e-10) & (shift >= lows-1e-10)).all(-1)
        ok = bypass
        if bool((active & ~bypass).any()):
            answer = qp_batch(eye.expand(len(roots), -1, -1), torch.zeros_like(cap),
                              matrix[:, 2:].expand(len(roots), -1, -1), lows-shift, highs-shift, active & ~bypass)
            roots[..., 2] += torch.where(answer.success[:, None], answer.solution, 0.)
            ok = ok | answer.success
            if self.height_look > self.look:
                # 长视界未收敛不能据此提交部分解；复核原线性可达、速度和二阶差分盒。
                z = torch.cat((fixed, roots[..., 2]), -1)
                measured = matvec(matrix, z)
                ok &= ((measured >= lows-5e-10) & (measured <= highs+5e-10)).all(-1)
        distance = torch.linalg.vector_norm(ankles-hips-roots[:, :, None], dim=-1)
        reachable = ((self.reach-distance).amin(-1) >= -1e-8) & ok[:, None]
        if height_trace is not None:
            raw = nominal if support_z is None else nominal-self._support_height(course, support_z)[:, current]+.003
            height_trace.update(nominal=nominal, flat_nominal=raw, adjusted=roots[..., 2], fixed=fixed, cap=cap,
                                qp_ok=ok, horizontal=(xy <= self.reach).all(-1),
                                matrix=matrix)
        return RootPlan(roots[:, :count], quat[:, :count], posture[:, :count], reachable[:, :count], stitch_tick, polynomial)
