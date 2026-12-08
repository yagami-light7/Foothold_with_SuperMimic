"""M8.0：只改变逐帧任务求解，复用原 FK、限位、碰撞和发布协议。"""

from dataclasses import dataclass
from functools import partial

import torch

from .m311_kinematics import choose, euler, from_euler, qexp, qinv, qlog, qmul, qrot
from .m311_kinematics import rotation_residual_jacobian
from .m311_solver import ContinuousTerrainTarget, Failure
from .m312_ik import BatchSolution, HybridIK, bounded, norms
from .m77_domain import Generator


MODES = ("hybrid_sqp", "floating_nullspace", "floating_wdls")


@dataclass(frozen=True)
class FloatingSettings:
    iterations: int = 6
    damping: float = 2e-4
    rank_rtol: float = 1e-8
    foot_weight: float = 100.
    # 欧拉角盒沿用 yaw/pitch/roll 顺序，角速度增量则使用世界 XYZ。
    rotation_caps: tuple = (.032, .061, .062)


class FloatingJacobian:
    def __init__(self, chains):
        self.chains = chains
        fk = chains.fk
        self.legs = chains.columns.flatten()
        self.eye3 = fk.eye
        self.eye18 = torch.eye(18, dtype=fk.dtype, device=fk.device)
        self.task_scale = fk.tensor([1., 1., 1., .2, .2, .2])
        # 每个归一化轴对应典型增量：平移 5 cm，旋转 0.1 rad，腿轴 0.25 rad。
        self.variable_scale = fk.tensor([.05]*3+[.10]*3+[.25]*12)

    def foot(self, p, r, q, *, jacobian=True):
        c = self.chains
        waist_p, waist_r = c.waist_pose(p, r, q)
        local_p, local_r, leg = c.forward(q[:, c.columns], jacobian=jacobian)
        pos, rot = waist_p[:, None]+qrot(waist_r[:, None], local_p), qmul(waist_r[:, None], local_r)
        if not jacobian:
            return pos, rot, None
        j = q.new_zeros((len(q), 2, 6, 18))
        j[..., :3, :3] = self.eye3
        # 左乘 Exp(δθ)：世界旋转轴与世界足臂叉乘。
        j[..., :3, 3:6] = torch.linalg.cross(self.eye3[None, None], (pos-p[:, None])[..., None, :]).mT
        j[..., 3:, 3:6] = self.eye3
        world = qrot(waist_r[:, None, None], leg[..., :3, :].mT).mT
        omega = qrot(waist_r[:, None, None], leg[..., 3:, :].mT).mT
        limb = torch.cat((world, omega), -2)
        j[:, 0, :, 6:12], j[:, 1, :, 12:18] = limb[:, 0], limb[:, 1]
        return pos, rot, j

    def evaluate(self, p, r, q, target, *, jacobian=True):
        pos, rot, j = self.foot(p, r, q, jacobian=jacobian)
        rf = qlog(qmul(rot, qinv(target.sole_q)))
        rb = qlog(qmul(r, qinv(target.root_q)))
        foot = torch.cat((pos-target.sole, rf), -1)
        root = torch.cat((p-target.root, rb), -1)
        if not jacobian:
            return foot, root
        # Log(Exp(δ)R R目标⁻¹) 的一阶项使用 SO(3) 左 Jacobian 的逆。
        j[..., 3:, :] = rotation_residual_jacobian(rf, j[..., 3:, :])
        jr = self.eye18[:6].expand(len(q), 6, 18).clone()
        jr[:, 3:] = rotation_residual_jacobian(rb, jr[:, 3:])
        return foot, root, j, jr


def solve(a, b):
    value, info = torch.linalg.solve_ex(a, b.unsqueeze(-1))
    value = value.squeeze(-1)
    return choose((info == 0) & torch.isfinite(value).all(-1), value, 0.)


def nullspace_step(j, f, jb, b, damping, rank_rtol, eye):
    # 只用未阻尼的有效右奇异向量构造投影；主任务、次任务各自使用阻尼。
    u, s, vh = torch.linalg.svd(j, full_matrices=False)
    keep = s > s[:, :1]*rank_rtol
    inv = torch.where(keep, s/(s.square()+damping), 0.)
    primary = (vh.mT @ (inv*(u.mT @ -f[..., None]).squeeze(-1))[..., None]).squeeze(-1)
    n = eye-vh.mT @ (keep[..., None]*vh)
    jn = jb @ n
    dual = solve(jn @ jn.mT+damping[..., None]*eye[:6, :6], -b-(jb @ primary[..., None]).squeeze(-1))
    secondary = (n @ jn.mT @ dual[..., None]).squeeze(-1)
    return primary, secondary


class FloatingIK:
    """外层保留历史站姿和硬验收；B/C 的非零帧不调用 SQP 或固定根 DLS。"""

    def __init__(self, original: HybridIK, mode, settings):
        if mode not in MODES[1:]:
            raise ValueError(mode)
        self.shared, self.mode, self.config = original, mode, settings
        self.jacobian = FloatingJacobian(original.chains)
        self.angle_caps = original.fk.tensor(settings.rotation_caps)
        self.box_columns = torch.cat((original.fk.translate, self.jacobian.legs))
        self.box_steps = original.fk.index([0, 1, 2, *range(6, 18)])
        self.diagnostics = False
        self.last = {}
        self.attempted = original.fk.index(0)
        self.accepted = original.fk.index(0)

    def __getattr__(self, name):
        # reset 的原始站姿构造、bounds、几何及足部阈值与 A 相同。
        return getattr(self.shared, name)

    def _bounds(self, previous, target, age):
        lo, hi = self.original._bounds(previous, age, target)
        xyz, angles = self.fk.translate, self.fk.angles
        if not isinstance(target, ContinuousTerrainTarget):
            lo[:, xyz] = torch.maximum(lo[:, xyz], target.root-self.local_limits[:3])
            hi[:, xyz] = torch.minimum(hi[:, xyz], target.root+self.local_limits[:3])
        # 不在已经包含时间条件的 XYZ 盒上重复施加中心化修正界。
        center = target.posture[:, angles]
        lo[:, angles] = torch.maximum(lo[:, angles], center-self.angle_caps)
        hi[:, angles] = torch.minimum(hi[:, angles], center+self.angle_caps)
        return lo, hi

    def _errors(self, q, target):
        return self.jacobian.evaluate(q[:, self.fk.translate], from_euler(q[:, self.fk.angles]), q, target,
                                      jacobian=False)

    def _seed(self, target, previous, older):
        fk, legs = self.fk, self.jacobian.legs
        seed = target.posture.clone()
        # 保留时间连续性；名义根仍作为每帧次任务。
        pred = previous+.65*(previous-older)
        seed[:, legs] = .95*pred[:, legs]+.05*target.posture[:, legs]
        seed[:, fk.translate] += .30*(pred[:, fk.translate]-seed[:, fk.translate])
        seed[:, fk.angles] += .30*(pred[:, fk.angles]-seed[:, fk.angles])
        return seed

    def _direction(self, j, f, jb, b, damp, target):
        cfg, jac = self.config, self.jacobian
        if self.mode == "floating_nullspace":
            return nullspace_step(j, f, jb, b, damp, cfg.rank_rtol, jac.eye18)
        weight = cfg.foot_weight**.5
        m, e = torch.cat((weight*j, jb), 1), torch.cat((weight*f, b), 1)
        v = solve(m.mT @ m+damp[..., None]*jac.eye18, -(m.mT @ e[..., None]).squeeze(-1))
        return v, torch.zeros_like(v)

    def _merit(self, f, b, target):
        scale = self.jacobian.task_scale
        cost = (f*scale).square().sum((1, 2))
        return cost if self.mode == "floating_nullspace" else (
            cost*self.config.foot_weight+(b*scale).square().sum(-1))

    def _apply(self, q, step, lo, hi, angle, scales):
        fk, legs = self.fk, self.jacobian.legs
        trial = q.clone()
        translation = q[:, fk.translate]+step[:, :3]*scales
        r = qmul(qexp(step[:, 3:6]*scales), from_euler(q[:, fk.angles]))
        ang = euler(r)
        ang[:, 0] += 2*torch.pi*((angle[:, 0]-ang[:, 0])/(2*torch.pi)).round()
        trial[:, fk.translate] = translation
        trial[:, fk.angles] = ang
        trial[:, legs] = q[:, legs]+step[:, 6:]*scales
        # 投影候选仍需完整非线性残差复核，最后另做世界 FK 和全部硬验收。
        return bounded(trial, lo, hi)

    @torch.no_grad()
    def solve_batch(self, guess, target, previous, older, age, active_mask, *, previous_sole=None,
                    previous_contacts=None):
        fk, cfg, jac = self.fk, self.config, self.jacobian
        lo, hi = self._bounds(previous, target, age)
        box = (lo <= hi).all(-1)
        finite = torch.isfinite(torch.cat((guess, previous, older, target.root, target.root_q, target.posture,
                                           target.sole.flatten(1), target.sole_q.flatten(1),
                                           target.prior_velocity, target.prior_acceleration), -1)).all(-1)
        finite &= ((torch.linalg.vector_norm(target.sole_q, dim=-1)-1.).abs() <= 2e-6).all(-1)
        finite &= (torch.linalg.vector_norm(target.root_q, dim=-1)-1.).abs() <= 2e-6
        eligible = active_mask & finite & box & target.reachable
        move = eligible & (age > 0)
        # 不让无效行进入 SVD；保留原数据用于逐行失败标记。
        if not bool(finite.all()):
            from dataclasses import replace
            zero = torch.zeros_like(guess)
            unit = guess.new_tensor([1., 0., 0., 0.])
            target = replace(target, root=choose(finite, target.root, zero[:, :3]),
                             root_q=choose(finite, target.root_q, unit), posture=choose(finite, target.posture, zero),
                             sole=choose(finite, target.sole, zero[:, None, :3]),
                             sole_q=choose(finite, target.sole_q, unit))
            lo, hi, guess, previous, older = (choose(finite, x, zero) for x in (lo, hi, guess, previous, older))
        self.attempted += active_mask.sum()
        count = torch.zeros_like(age)
        leak = guess.new_zeros(len(guess))
        leak_rad = leak.clone()
        primary_error = leak.clone()
        root_applied = leak.clone()
        branch = torch.zeros_like(move)
        cost = guess.new_full((len(guess),), torch.nan)
        q = guess
        if bool(move.any()):
            with torch.profiler.record_function("m80.floating"):
                q = choose(move, bounded(self._seed(target, previous, older), lo, hi), guess)
                angle = target.posture[:, fk.angles]
                scale = jac.task_scale
                dd = jac.variable_scale
                limits = guess.new_tensor([.025]*3+[.10]*3+[.20]*12)
                for _ in range(cfg.iterations):
                    with torch.profiler.record_function("m80.fk_jacobian"):
                        foot, root, jf, jr = jac.evaluate(q[:, fk.translate], from_euler(q[:, fk.angles]), q, target)
                    ep, er = norms(foot)
                    branch = self.branch_risk(q, target, previous)
                    still = move & ((ep.amax(-1) > self.settings.position_m*.75) |
                                    (er.amax(-1) > self.settings.orientation_rad*.75) | (branch & (count < 2)))
                    if not bool(still.any()):
                        break
                    count += still
                    f, b = (foot*scale).flatten(1), root*scale
                    j, jb = (jf*scale[:, None]).flatten(1, 2)*dd, jr*scale[:, None]*dd
                    damp = (cfg.damping*(1+4*f.abs().amax(-1))).square()[:, None]
                    d1, d2 = self._direction(j, f, jb, b, damp, target)
                    cols = self.box_columns
                    x = q[:, cols]
                    d = (d1+d2)[:, self.box_steps]
                    lower, upper = lo[:, cols], hi[:, cols]
                    lock = (((x <= lower+1e-9) & (d < 0.)) | ((x >= upper-1e-9) & (d > 0.)))
                    lock &= still[:, None]
                    if bool(lock.any()):
                        free = ~torch.cat((lock[:, :3], lock.new_zeros((len(q), 3)), lock[:, 3:]), -1)
                        a, z = self._direction(j*free[:, None], f, jb*free[:, None], b, damp, target)
                        select = lock.any(-1)
                        d1, d2 = choose(select, a*free, d1), choose(select, z*free, d2)
                    step = (d1+d2)*dd
                    if self.mode == "floating_nullspace":
                        if self.diagnostics:
                            linear = (jf.flatten(1, 2) @ (d2*dd)[..., None]).reshape(-1, 2, 6)
                            a, z = norms(linear)
                            leak = torch.maximum(leak, torch.where(still, a.amax(-1), 0.))
                            leak_rad = torch.maximum(leak_rad, torch.where(still, z.amax(-1), 0.))
                            root_applied = torch.maximum(root_applied, torch.where(still, (d2*dd).norm(dim=-1), 0.))
                            p1 = self._apply(q, d1*dd, lo, hi, angle, 1.)
                            p2 = self._apply(q, step, lo, hi, angle, 1.)
                            a1, _ = norms(self._errors(p1, target)[0])
                            a2, _ = norms(self._errors(p2, target)[0])
                            primary_error = torch.maximum(primary_error, torch.where(still, a2.amax(-1)-a1.amax(-1), 0.))
                    step = step / (step.abs()/limits).amax(-1, keepdim=True).clamp_min(1.)
                    trial = self._apply(q, step, lo, hi, angle, 1.)
                    foot_t, root_t = self._errors(trial, target)
                    # 若次任务或投影使主任务不降，回溯一次；B 再尝试纯主任务恢复。
                    start = self._merit(foot, root, target)
                    new = self._merit(foot_t, root_t, target)
                    needs = still & (new > start)
                    if bool(needs.any()):
                        short = self._apply(q, step, lo, hi, angle, .5)
                        fs, bs = self._errors(short, target)
                        short_cost = self._merit(fs, bs, target)
                        take = needs & (short_cost < new)
                        trial, new = choose(take, short, trial), torch.where(take, short_cost, new)
                    if self.mode == "floating_nullspace" and bool((still & (new > start)).any()):
                        gain = d1*dd
                        main = self._apply(q, gain/(gain.abs()/limits).amax(-1, keepdim=True).clamp_min(1.),
                                           lo, hi, angle, 1.)
                        fm, bm = self._errors(main, target)
                        main_cost = self._merit(fm, bm, target)
                        take = still & (new > start) & (main_cost < new)
                        trial, new = choose(take, main, trial), torch.where(take, main_cost, new)
                    q = choose(still & (new <= start), trial, q)
                    cost = torch.where(still, torch.minimum(start, new), cost)
        with torch.profiler.record_function("m80.validation"):
            pose, ok, ep, er, excess, ground, depth, drift = self._validate(
                q, target, lo, hi, age, eligible, previous_sole, previous_contacts)
            branch = move & self.branch_risk(q, target, previous)
            ok &= ~branch
        self.accepted += ok.sum()
        state = torch.full_like(age, Failure.VALIDATION)
        state = torch.where((ep > self.settings.position_m) | (er > self.settings.orientation_rad),
                            Failure.ITERATION_LIMIT, state)
        # 本组特有的失败细分沿用发布接口的整数 detail。
        state = torch.where(branch, 10, state)
        state = torch.where(ground < -.001, 11, state)
        state = torch.where(depth > self.geometry.depth_tolerance, 12, state)
        state = torch.where(drift > .0002, 13, state)
        state = torch.where(ok, Failure.OK, state)
        state = torch.where(~box, Failure.BOX_INFEASIBLE, state)
        state = torch.where(~finite, Failure.INVALID_INPUT, state)
        state = torch.where(~active_mask, Failure.INACTIVE, state)
        if self.diagnostics:
            self.last = dict(linear_leak_m=leak, linear_leak_rad=leak_rad,
                             nonlinear_leak_m=primary_error, secondary_step=root_applied)
        off = torch.zeros_like(ok)
        return BatchSolution(q, pose, ok, count, cost, torch.full_like(cost, torch.nan),
                             ep, er, excess, ground, depth, drift, state, ok.long(), off, off, off,
                             pose.link_position[:, fk.base], pose.link_orientation[:, fk.base], q[:, fk.motor])


class AblationGenerator(Generator):
    def __init__(self, *args, ik_mode="hybrid_sqp", floating=FloatingSettings(), expanded=False, **kwargs):
        if ik_mode not in MODES:
            raise ValueError(ik_mode)
        if ik_mode != "hybrid_sqp" and not kwargs.get("publish_terrain"):
            raise ValueError("M8.0 使用 M7.7 地形发布路径，包括平地")
        self.expanded = expanded
        super().__init__(*args, revision=kwargs.pop("revision", "F"), **kwargs)
        if ik_mode != "hybrid_sqp":
            self.solver = FloatingIK(self.solver, ik_mode, floating)

    def check_commands(self, command):
        if not self.expanded:
            return super().check_commands(command)
        # 复用 M6.4 公布的边界；该入口只用于三组共用的平地扩展域实验。
        length, frequency, yaw = command.unbind(-1)
        stop = (command == 0).all(-1)
        move = (((length == 0.) | ((length >= .05-1e-9) & (length <= .30+1e-9)))
                & (frequency >= .60-1e-9) & (frequency <= 1.50+1e-9)
                & ((yaw == 0.) | ((yaw.abs() >= .05-1e-9) & (yaw.abs() <= .40+1e-9)))
                & ((length > 0.) | (yaw != 0.))
                & (yaw.abs()*(50./frequency.clamp_min(.01)).ceil()*.02 <= .25+1e-8))
        if not bool((torch.isfinite(command).all(-1) & (stop | move)).all()):
            raise ValueError("指令不满足 M6.4 扩展域或单步偏航上限")


def generator_type(mode, config, **kwargs):
    settings = FloatingSettings(**config["floating"])
    return partial(AblationGenerator, ik_mode=config["solver"] if mode is None else mode,
                   floating=settings, **kwargs)
