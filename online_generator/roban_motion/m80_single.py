"""逐列差分、固定输入消融与独立权重选择。"""

from time import perf_counter

import numpy as np
import torch

from .m3_11 import sync
from .m311_kinematics import BatchedKinematics, euler, from_euler, qexp, qinv, qlog, qmul
from .m311_solver import BatchTarget, ContinuousTerrainTarget
from .m312_ik import LegChains
from .m3141_validation import write_csv
from .m80_ik import FloatingJacobian, FloatingIK, FloatingSettings, MODES
from .m80_trials import FLAT, Trial, Case, make, run_reference

def configurations(fk, chains):
    p = fk.tensor([[0., 0., .76], [2., -.4, .76], [.14, -.2, .73], [-.3, .3, .82]])
    r = from_euler(fk.tensor([[0., 0., 0.], [1.2, -.1, .08], [-.4, .07, -.08], [.2, -.03, .02]]))
    q = fk.pack(p, euler(r), fk.tensor([[0.]*21]*4))
    q[:, chains.waist] = fk.tensor([0., .21, -.17, -.12])
    q[:, chains.columns] = fk.tensor([
        [[0., 0., -.31, .65, -.34, 0.]]*2,
        [[.15, -.08, -.26, .59, -.28, .10], [-.14, .06, -.21, .46, -.20, -.05]],
        [[.05, -.04, -.70, .96, -.22, .05], [-.10, .09, -.07, .24, -.11, -.08]],
        [[0., 0., -.0005, .001, -.0005, 0.]]*2,
    ])
    return p, r, q


def jacobian_check(fk):
    chains = LegChains(fk)
    jac = FloatingJacobian(chains)
    p, r, q = configurations(fk, chains)
    expected = fk.configuration(q)
    pos, rot, geo = jac.foot(p, r, q)
    torch.testing.assert_close(pos, expected.foot_position, atol=1e-12, rtol=0)
    torch.testing.assert_close(rot, expected.foot_orientation, atol=1e-12, rtol=0)
    # 非零旋转残差同时验证 SO(3) 微分方向和尺度。
    target = BatchTarget(pos+.005, qmul(qexp(fk.tensor([[.15, -.09, .05]]))[:, None], rot),
                         p+.007, qmul(qexp(fk.tensor([[-.12, .07, .08]])), r),
                         q, q, q, torch.ones_like(pos[..., 0], dtype=torch.bool), q[:, 0] == q[:, 0])
    _, _, j, jr = jac.evaluate(p, r, q, target)
    h = 1e-6
    offsets = (torch.eye(18, dtype=fk.dtype, device=fk.device)*h).repeat(4, 1)
    pp, rr, qq = (x.repeat_interleave(18, dim=0) for x in (p, r, q))
    repeated = type(target)(*(getattr(target, k).repeat_interleave(18, 0) for k in target.__dataclass_fields__))

    def residual(sign):
        step = sign*offsets
        z = qq.clone()
        z[:, jac.legs] += step[:, 6:]
        return jac.evaluate(pp+step[:, :3], qmul(qexp(step[:, 3:6]), rr), z, repeated, jacobian=False)

    a, b = residual(1), residual(-1)
    fj = ((a[0]-b[0])/(2*h)).reshape(4, 18, 2, 6).permute(0, 2, 3, 1)
    rj = ((a[1]-b[1])/(2*h)).reshape(4, 18, 6).mT
    torch.testing.assert_close(j, fj, atol=3e-9, rtol=0.)
    torch.testing.assert_close(jr, rj, atol=3e-9, rtol=0.)
    return j, jr, geo, (j-fj).abs(), (jr-rj).abs()


def numerical(cpu, device, output):
    fk = BatchedKinematics(cpu, device)
    j, jr, geo, fe, re = jacobian_check(fk)
    chains = LegChains(fk)
    _, _, q = configurations(fk, chains)
    leg_sv = torch.linalg.svdvals(chains.forward(q[:,chains.columns],jacobian=True)[2])
    singular = torch.linalg.svdvals(geo.flatten(1, 2))
    root_foot = torch.cat((j.flatten(1, 2), jr), dim=1)
    combined = torch.linalg.svdvals(root_foot)
    rows = []
    for i, name in enumerate(("neutral", "turning", "long_stride", "near_extension")):
        s, h = singular[i], combined[i]
        row = dict(case=name, foot_error=float(fe[i].max()), root_error=float(re[i].max()),
                   rank=int((s > s[0]*1e-8).sum()), condition=float(s[0]/s[-1]),
                   combined_rank=int((h > h[0]*1e-8).sum()), combined_condition=float(h[0]/h[-1]),
                   min_fixed_root_leg_singular=float(leg_sv[i,:,-1].min()))
        row.update({f"s{n+1}":float(v) for n, v in enumerate(s)})
        row.update({f"combined_s{n+1}":float(v) for n, v in enumerate(h)})
        rows.append(row)
    write_csv(output/"jacobian_validation.csv", rows)


def compare(cpu, cases, device, configs, *, group, legacy=False, max_per_case=12):
    g = make(cpu, cases, device, MODES[0], configs[0][1])
    fk = g.fk
    # 逐项地形索引与冻结输入采集的一批一一对应。
    _, _, captures = run_reference(cpu, cases, device, MODES[0], configs[0][1], sample=True)
    fixed = [(i, t, rank, args, kw) for i, values in captures.items()
             for t, (rank, args, kw) in sorted(values.items(), key=lambda x: (-x[1][0], x[0]))[:max_per_case]]
    if group == "final":
        # 近伸直单帧由原模型 FK 冻结，单帧提升启动高度以排除地形误差。
        p, r, q = configurations(fk, g.solver.chains)
        q[:, fk.translate[2]] += .45
        j = fk.configuration(q)
        age = fk.index([1])
        active = age > 0
        synthetic = ("neutral", "turning_pose", "long_stride_pose", "near_extension")
        for k, name in enumerate(synthetic):
            i = slice(k, k+1)
            z = q[i]*0
            aim = BatchTarget(j.foot_position[i], j.foot_orientation[i], q[i][:, fk.translate], r[i],
                              q[i], z, z, active[:, None].expand(1, 2), active)
            goal = q[i].clone()
            goal[:, fk.translate[0]] += .006
            aim.root = goal[:, fk.translate]
            aim.posture = goal
            box = torch.stack((aim.root-.015, aim.root+.015), -1)
            ext = ContinuousTerrainTarget(*(getattr(aim, key) for key in aim.__dataclass_fields__),
                                          g.envs[:1], box)
            fixed.append((name, 1, 0, (q[i], ext, q[i], q[i], age, active), {}))
    rows = []
    comp = [(m, c) for m, c in configs]
    if legacy:
        comp += [("sqp_only", configs[0][1])]
    for mode, cfg in comp:
        if mode == MODES[0]:
            solver = g.solver
        elif mode == "sqp_only":
            solver = g.solver.original
        else:
            solver = FloatingIK(g.solver, mode, FloatingSettings(**cfg["floating"]))
        for n, (i, tick, difficulty, args, kw) in enumerate(fixed):
            if mode == "sqp_only" and n % max(1, len(fixed)//20):
                continue
            name = cases[i].case.name if isinstance(i, int) else i
            target = args[1]
            if n == 0:
                solver.solve_batch(*args, **kw)
                sync(device)
            sync(device)
            started = perf_counter()
            result = solver.solve_batch(*args, **kw)
            sync(device)
            latency = (perf_counter()-started)*1000
            metrics = {}
            if isinstance(solver, FloatingIK) and mode == MODES[1]:
                solver.diagnostics = True
                solver.solve_batch(*args, **kw)
                solver.diagnostics = False
                metrics = {k:float(v[0]) for k, v in solver.last.items()}
            j = FloatingJacobian(g.solver.chains)
            p, r, q = args[0][:, fk.translate], from_euler(args[0][:, fk.angles]), args[0]
            sync(device)
            started = perf_counter()
            foot, root, jac, rj = j.evaluate(p, r, q, target)
            sync(device)
            jac_ms = 1000*(perf_counter()-started)
            s = torch.linalg.svdvals(jac.flatten(1, 2))[0]
            lev = getattr(result, "solver_level", None)
            root_p = result.pose.link_position[:, fk.base]
            root_q = result.pose.link_orientation[:, fk.base]
            phase = "double" if target.contacts.all() else "left" if target.contacts[0,0] else "right"
            rows.append(dict(panel=group, solver=mode, foot_weight=cfg["floating"]["foot_weight"] if mode==MODES[2] else "",
                             case=name, tick=tick, support=phase, a_difficulty=difficulty,
                             passed=int(result.success[0]), iterations=int(result.iterations[0]),
                             level=int(lev[0]) if lev is not None else "",
                             tried_sqp=int(result.fallback_mask[0]) if lev is not None else int(mode=="sqp_only"),
                             failure=int(result.failure[0]), foot_mm=1000*float(result.foot_position_error[0]),
                             foot_rad=float(result.foot_orientation_error[0]),
                             root_mm=1000*float((root_p-target.root).norm()),
                             root_rad=float(qlog(qmul(root_q,qinv(target.root_q))).norm()),
                             leg_prior_rad=float((result.q[:,j.legs]-target.posture[:,j.legs]).norm()),
                             rank=int((s>s[0]*1e-8).sum()), condition=float(s[0]/s[-1]),
                             solver_ms=latency, fk_jacobian_ms=jac_ms, **metrics))
    return rows


def tuning(cpu, device, cfg):
    # 单独的命令、坡度及命名，终评不复用这些用例。
    trials = (Trial(Case("tune_turn", FLAT, (.183, .94, .107), end=165), "tune"),
              Trial(Case("tune_incline", (0.,0.,.02,.1228,0.,0.,0.), (.143, .97, 0.), end=165), "tune"),
              Trial(Case("tune_spin", FLAT, (0., .92, -.18), end=165), "tune"))
    candidates = [(MODES[2], cfg | {"floating": cfg["floating"] | {"foot_weight": w}}) for w in (1., 10., 100.)]
    rows = compare(cpu, trials, device, candidates, group="tuning")
    def score(w):
        group = [r for r in rows if r["foot_weight"] == w]
        return (sum(r["passed"] for r in group),
                -float(np.median([r["foot_mm"] for r in group])),
                -float(np.median([r["root_mm"] for r in group])))
    winner = max((1., 10., 100.), key=score)
    return cfg | {"floating": cfg["floating"] | {"foot_weight": winner}}, rows
