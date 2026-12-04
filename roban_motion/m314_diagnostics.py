"""原故障逐帧数据、运动包络热图和 Roban 对照视频。"""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .m3_11 import setup
from .m3_7 import _write_table
from .m311_kinematics import qinv, qlog, qmul, qrot
from .m311_planning import FootNode, stack_nodes
from .m311_solver import BatchTarget, DT
from .m312_media import archive, dynamics, snapshot, validate
from .m312_bench import configuration
from .m314_experiments import Case, FAULT, execute


def _columns(name, x):
    return {f"{name}_{i}": float(v) for i, v in enumerate(np.asarray(x).flatten())}


def _guide_motion(guide, quat, soles, sole_q, prior, older):
    """未发布节点也用规划 Root 的局部坐标和世界角速度做独立诊断。"""
    from scipy.spatial.transform import Rotation

    rotation = lambda q: Rotation.from_quat(q, scalar_first=True)
    base = rotation(quat)
    row = _columns("guide_local_sole", base.inv().apply(soles-guide))
    row |= _columns("guide_local_sole_rotvec", (base.inv()*rotation(sole_q)).as_rotvec())
    if prior is not None:
        p, q = prior
        prev = rotation(q)
        w = (base*prev.inv()).as_rotvec()/DT
        row |= _columns("guide_vel", (guide-p)/DT) | _columns("guide_omega", w)
        if older is not None:
            p0, q0 = older
            w0 = (prev*rotation(q0).inv()).as_rotvec()/DT
            row |= _columns("guide_acc", (guide-2*p+p0)/DT**2) | _columns("guide_alpha", (w-w0)/DT)
    return row


class Probe:
    """仅在故障邻域采样；基线仍执行原三级求解和发布逻辑。"""

    def __init__(self, variant):
        self.variant = variant
        self.records, self.iterations = {}, []
        self.failed = None
        self.fixed_rerun = None

    def bind(self, g):
        self.g = g
        self.qp = g.solver.original
        self.qp.trace = self.trace
        root_plan = g.root.plan
        def plan(history, new, guide_p, guide_q, *args):
            result = root_plan(history, new, guide_p, guide_q, *args)
            tail, count = args[-2], args[1]
            # 实际故障三场景分别运行，这样索引 0 恒为观测环境。
            start = int(tail[0])+1
            if 420-count <= start <= 437:
                for index in range(count):
                    node = start+index
                    if 419 <= node <= 437:
                        foot = FootNode(*(x[:, index] for x in new))
                        self.records[node] = dict(guide=result.position[0, index].cpu().numpy(),
                                                  quat=result.orientation[0, index].cpu().numpy(),
                                                  foot=tuple(x[0].cpu().numpy() for x in foot),
                                                  reachable=bool(result.reachable[0, index]))
            return result
        g.root.plan = plan
        old = g.solver.solve_batch
        def stages(guess, target, prev, older, age, active, **kw):
            result = old(guess, target, prev, older, age, active, **kw)
            tick = int(age[0])
            if not 419 <= tick <= 437 or not active[0]:
                return result
            g0 = g.solver
            first, _, v1, *rest = g0._fixed_stage(guess, target, prev, older, age, active,
                                                  kw["previous_sole"], kw["previous_contacts"])
            lo, hi = rest[-2:]
            xyz = None
            if not v1[1][0]:
                xyz, count = g0.correct(first, target, prev, lo, hi)
                xyz = self.metrics(g0, xyz, target, lo, hi) | dict(iterations=int(count[0]))
            row = self.records[tick]
            row.update(level=int(result.solver_level[0]), code=int(result.failure[0]),
                       result=self.metrics(g0, result.q, target, lo, hi), fixed=self.metrics(g0, first, target, lo, hi),
                       xyz=xyz, previous=prev[0].cpu().numpy(), older=older[0].cpu().numpy(),
                       guide_target=target.posture[0].cpu().numpy(), guide_v=target.prior_velocity[0].cpu().numpy(),
                       guide_a=target.prior_acceleration[0].cpu().numpy(),
                       warm_delta=(guess[0]-prev[0]).abs().max().item(), objective=float(result.objective[0]),
                       stationary=float(result.projected_gradient[0]))
            if tick == 428 and not g0.original.strict_bound_qp:
                self.failed = (guess, target, prev, older, age, active, kw, result)
            return result
        g.solver.solve_batch = stages

    def sample(self, g, i):
        node = int(g.ring.head[0])
        if node not in self.records or "published" in self.records[node]:
            return
        frame = g.ring.frames.read(g.envs, g.ring.head)
        row = self.records[node]
        foot = g.feet_history.read(g.envs, g.ring.head)
        previous = g.ring.frames.read(g.envs, g.ring.head-1)
        drift = (frame.foot_position-previous.foot_position).norm(dim=-1)*(frame.contacts & previous.contacts)
        pos, rot = frame.root_position[0], frame.root_orientation[0]
        relative = qrot(qinv(rot)[None], foot.sole[0]-pos)
        offset = qlog(qmul(qinv(rot)[None], foot.sole_q[0]))
        row["published"] = dict(**_columns("root", pos.cpu()), **_columns("root_quat", rot.cpu()),
                                **_columns("joint", frame.joint_position[0].cpu()),
                                **_columns("joint_velocity", frame.joint_velocity[0].cpu()),
                                **_columns("rel_soles", relative.cpu()), **_columns("rel_rotvec", offset.cpu()),
                                **_columns("actual_sole", frame.foot_position[0].cpu()),
                                stance_drift_m=float(drift.max()),
                                actual_level=row.get("level", 1), published=1)

    def trace(self, stage, **v):
        if v["age"].numel() != 1 or not bool(v["active"][0]):
            return
        node = int(v["age"][0])
        if not 419 <= node <= 437:
            return
        row = dict(variant=self.variant, tick=node, stage=stage, iteration=int(v["iteration"][0]),
                   damping=float(v["damping"][0]), foot_p_max_m=float(v["residual"][..., :3].norm(dim=-1).max()),
                   foot_rad_max=float(v["residual"][..., 3:].norm(dim=-1).max()))
        if stage != "sqp":
            row.update(alpha=v["alpha"], cost=float(v["cost"][0]), decrease=float(v["decrease"][0]),
                       armijo=float(v["armijo"][0]), min_decrease=float(v["rounding"][0]), accepted=int(v["accept"][0]))
        else:
            j = v["jacobian"].reshape(12, -1)
            sig = torch.linalg.svdvals(j).cpu().numpy()
            row.update(delta_inf=float(v["delta"].abs().max()), gradient_dot_delta=float((v["gradient"]*v["delta"]).sum()),
                       box_excess_rad=float(torch.maximum(v["low"]-v["q"], v["q"]-v["high"]).clamp_min(0).max()),
                       active_columns=" ".join(k for i, k in enumerate(self.g.fk.solver_names)
                                               if i in self.qp.free.tolist() and
                                               min(v["q"][0, i]-v["low"][0, i], v["high"][0, i]-v["q"][0, i]) < 1e-6),
                       **_columns("sigma", sig), condition=float(sig[0]/sig[-1]))
        self.iterations.append(row)

    @staticmethod
    def metrics(g, q, target, lo, hi):
        fk = g.fk
        pose = fk.configuration(q)
        v = (q-lo).minimum(hi-q)[0]
        p = (pose.foot_position-target.sole).norm(dim=-1)[0]
        r = qlog(qmul(pose.foot_orientation, qinv(target.sole_q))).norm(dim=-1)[0]
        j = fk.jacobian(pose, q[:, fk.angles], sole=True)
        s = np.asarray([torch.linalg.svdvals(j[0, side, :, g.chains.columns[side]]).cpu().numpy() for side in range(2)])
        return dict(**_columns("ep_m", p.cpu()), **_columns("er_rad", r.cpu()), **_columns("sigma", s),
                    **_columns("dxyz", (q[0, :3]-target.root[0]).cpu()),
                    **_columns("drot", qlog(qmul(pose.link_orientation[0, fk.base], qinv(target.root_q[0]))).cpu()),
                    box_excess_rad=float((-v).clamp_min(0).max()), active=" ".join(
                        k for i, k in enumerate(fk.solver_names) if v[i] < 1e-6 and i not in g.original.upper_body.tolist()))

    def verify_point(self):
        """独立 SLSQP 仅诊断固定输入可行性，禁止作为生产回退。"""
        if self.failed is None:
            return None
        from scipy.optimize import minimize

        _, target, prev, older, age, active, kw, old = self.failed
        cpu = setup()[2]
        g = type(self.g)(cpu, 1, "cpu", robust=False)
        s = g.solver.original
        target = BatchTarget(*(getattr(target, name).cpu() for name in target.__dataclass_fields__))
        prev, older, age, active = (x.cpu() for x in (prev, older, age, active))
        kw = {k: v.cpu() for k, v in kw.items()}
        lower, upper = s._bounds(prev, age, target)
        fl = target.sole-qrot(target.sole_q, s.fk.sole_offset[None])
        free = s.free
        def eval_x(x):
            q = target.posture.clone()
            q[:, free] = torch.as_tensor(x, dtype=torch.double)
            _, feet, root, fj, rj = s._evaluate(q, target, fl, jacobians=True)
            rr, w, j = s._cost_model(q, root, rj, target, prev, older, age)
            return (float(.5*(w*rr.square()).sum()), (j.mT @ (w*rr)[..., None])[0, :, 0].numpy(),
                    feet[0].flatten().numpy(), fj.reshape(12, -1).numpy(), q)
        solution = minimize(lambda x: eval_x(x)[:2], prev[0, free].numpy(), jac=True, method="SLSQP",
                            bounds=list(zip(lower[0, free].numpy(), upper[0, free].numpy(), strict=True)),
                            constraints=[dict(type="eq", fun=lambda x: eval_x(x)[2], jac=lambda x: eval_x(x)[3])],
                            options=dict(ftol=1e-13, maxiter=200))
        obj, gradient, residual, jac, q = eval_x(solution.x)
        _, valid, ep, er, box, ground, depth, drift = g.solver._validate(q, target, lower, upper, age, active, *kw.values())
        space, disabled = s._space(torch.from_numpy(jac[None]), torch.from_numpy(residual.reshape(1, 2, 6)))
        _, good, pg = s._reduce(space, disabled, None, torch.from_numpy(gradient[None]),
                                (lower-q)[:, free], (upper-q)[:, free], active)
        return dict(tick=428, scipy_ok=bool(solution.success), strict_fk_ok=bool(valid[0]), qp_ok=bool(good[0]),
                    independent_cost=obj, baseline_cost=float(old.objective[0]), projected_gradient=float(pg[0]),
                    foot_m=float(ep[0]), foot_rad=float(er[0]), box_error_rad=float(box[0]),
                    ground_m=float(ground[0].min()), collision_m=float(depth[0]), drift_m=float(drift[0]),
                    **_columns("q", q[0]))

    def rows(self):
        rows = []
        for i, r in sorted(self.records.items()):
            n = FootNode(*r["foot"])
            prior = self.records.get(i-1)
            older = self.records.get(i-2)
            row = dict(variant=self.variant, tick=i, time_s=i*DT, target_reachable=int(r["reachable"]),
                       contact_left=int(n.contacts[0]), contact_right=int(n.contacts[1]), clock_rad=float(n.clock),
                       prior_phase=float(n.prior_phase), yaw_accumulated_rad=float(n.center[2]),
                       liftoff_or_touch=int(n.landed), lateral_distance_m=float(np.linalg.norm(n.sole[0]-n.sole[1])),
                       **_columns("target_foot", n.sole), **_columns("target_foot_quat", n.sole_q),
                       **_columns("guide", r["guide"]), **_columns("guide_quat", r["quat"]))
            pq = lambda record: (record["guide"], record["quat"]) if record else None
            row |= _guide_motion(r["guide"], r["quat"], n.sole, n.sole_q, pq(prior), pq(older))
            row.update(r.get("published", dict(published=0)))
            if "level" in r:
                row |= {k: r[k] for k in ("level", "code", "objective", "stationary", "warm_delta")}
                for name in ("fixed", "xyz", "result"):
                    if r[name] is not None:
                        row |= {f"{name}_{k}": v for k, v in r[name].items()}
                for name in ("previous", "older", "guide_target", "guide_v", "guide_a"):
                    row |= _columns(name, r[name])
            rows.append(row)
        return rows


def fault(cpu, device, out):
    base = out/"diagnosis"
    rows, trace, proof, status = [], [], [], []
    for tag, fix, cmd in (("M3.13-R2 positive", False, FAULT), ("M3.14 positive", True, FAULT),
                          ("M3.13-R2 opposite", False, (*FAULT[:2], -FAULT[2]))):
        probe = Probe(tag)
        findings, counts, _, timeline = execute(cpu, [Case(tag, "turn", cmd, 12)], device, robust=fix,
                                                 observe=probe, keep=(0,), label=tag)
        if tag == "M3.13-R2 positive":
            candidate = probe.verify_point()
            if candidate:
                proof.append(candidate)
        rows.extend(probe.rows())
        trace.extend(probe.iterations)
        status.append(findings[0] | counts)
        print(tag, {k: findings[0][k] for k in ("end_tick", "failed_tick", "code", "accepted")}, flush=True)
    _write_table(base/"fault_frames.csv", rows)
    _write_table(base/"solver_steps.csv", trace)
    if proof:
        _write_table(base/"unchanged_constraints.csv", proof)
    _write_table(base/"reproduction.csv", status)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    validation = out/"validation"
    with (validation/"fixed.csv").open() as f:
        cases = list(csv.DictReader(f))
    grid = [r for r in cases if "_grid_" in r["case"]]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.1), constrained_layout=True)
    names = ("Forward", "Turn +", "Turn −", "Backward", "Spin +", "Spin −")
    panels = (("forward", 0), ("turn", 1), ("turn", -1), ("backward", 0), ("spin", 1), ("spin", -1))
    for ax, name, (mode, sign) in zip(axs.flat, names, panels, strict=True):
        chosen = [r for r in grid if r["mode"] == mode and (not sign or sign*float(r["yaw"]) > 0)]
        by_coord = {}
        for r in chosen:
            xi = float(r["frequency"])
            yi = abs(float(r["yaw"])) if sign else float(r["length"])
            by_coord.setdefault((xi, yi), []).append(r)
        x, y = (sorted(set(t[k] for t in by_coord)) for k in (0, 1))
        z = np.full((len(y), len(x)), np.nan)
        for (xi, yi), all_rows in by_coord.items():
            count = sum(int(r["accepted"]) for r in all_rows)
            k, j = y.index(yi), x.index(xi)
            z[k, j] = int(count == len(all_rows))
            ax.text(j, k, f"{count}/{len(all_rows)}", ha="center", va="center", fontsize=9, color="#252637")
        ax.imshow(z, origin="lower", aspect="auto", cmap=ListedColormap(["#ed8a7f", "#84d4b5"]), vmin=0, vmax=1)
        ax.set_xticks(range(len(x)), [f"{v:.3f}" for v in x], rotation=25)
        ax.set_yticks(range(len(y)), [f"{v:.3f}" for v in y])
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("Yaw magnitude [rad/s]" if sign else "Step length [m]")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_facecolor("#f0f0f4")
    fig.suptitle("M3.14  /  Fixed command grid, 30 s per run\nCells: passed / tested; turn cells pool tested step lengths; grey = not tested",
                 fontweight="bold", fontsize=15)
    destination = out/"figures"/"feasibility.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140, facecolor="white")
    plt.close(fig)


def media(cpu, device, output):
    from .m39_media import _check_video
    from .m310_demo import _scene
    from .m37_video import AMBER, BG, BOLD, FONT, MUTED, TEAL, WHITE
    from roban_newton_validation.media import VideoWriter
    from PIL import Image, ImageDraw, ImageFont

    positive = Case("Original long turn", "turn", FAULT, 12)
    opposite = Case("Opposite turn", "turn", (*FAULT[:2], -FAULT[2]), 12)
    spin = Case("Spin left", "spin", (0., 1.08, .20), 12)
    backward = Case("Backward", "backward", (-.09, .95, 0.), 12)
    old, _, _, baseline = execute(cpu, [positive], device, robust=False, keep=(0,), label="Video baseline")
    scenes = [positive, opposite, spin, backward]
    rows, _, _, fixed = execute(cpu, scenes, device, robust=True, keep=tuple(range(len(scenes))), label="Video fixed")
    samples = [("M3.13-R2  /  original turn", baseline, 0, old[0]),
               *((f"M3.14  /  {c.name}", fixed, i, rows[i]) for i, c in enumerate(scenes))]
    quality = []
    for label, data, j, result in samples:
        end = result["end_tick"]+1
        segment = {k: v[:end, j] for k, v in data.items()}
        quality.append(dict(sample=label, **validate(cpu, segment, configuration())))
    _write_table(output/"validation"/"independent_fk.csv", quality)
    # 以共同已发布时间段做逆动力学比较，避免对停播之后插值。
    common = old[0]["end_tick"]+1
    shared = {k: np.concatenate((baseline[k][:common], fixed[k][:common, 0:1]), axis=1) for k in baseline}
    dyn_rows = []
    with TemporaryDirectory(prefix="roban-m314-dynamics-") as temp:
        for data, names, label in ((shared, ("M3.13-R2 positive", "M3.14 positive"), "common"),
                                   (fixed, tuple(c.name for c in scenes), "complete")):
            d = data | dict(names=np.asarray(names), time=np.arange(len(data["tick"]))*DT)
            path = Path(temp)/f"{label}.csv"
            dynamics(cpu, d, path)
            with path.open() as f:
                dyn_rows.extend(dict(span=label, **r) for r in csv.DictReader(f))
    _write_table(output/"validation"/"dynamics.csv", dyn_rows)
    cell_w, cell_h, fps = 420, 304, 25
    width, height = 3*cell_w, 2*cell_h+70
    jpg = (292, 219)
    scene = _scene(cpu.tasks.robot, jpg)
    scene.camera.azimuth = 98.
    scene.camera.elevation = -15.
    scene.camera.distance = 1.66
    header, title, font = (ImageFont.truetype(path, size) for path, size in ((BOLD, 26), (BOLD, 17), (FONT, 14)))
    target = output/"videos"/"multidirectional_comparison.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    total = len(fixed['tick'])
    try:
        with TemporaryDirectory(prefix=".m314_video_", dir=target.parent) as temp:
            path = Path(temp)/target.name
            with VideoWriter(path, width, height, fps) as writer:
                for k in range(0, total, 2):
                    pic = Image.new("RGB", (width, height), BG)
                    pen = ImageDraw.Draw(pic)
                    pen.text((18, 9), "ROBAN  /  M3.14 MULTI-DIRECTIONAL REFERENCE", font=header, fill=WHITE)
                    pen.text((20, 43), f"{k*DT:05.2f} s  |  1x playback  |  cyan = left sole     amber = right sole",
                             font=font, fill=MUTED)
                    for i, (name, data, j, stats) in enumerate(samples):
                        x, y = i%3*cell_w+11, i//3*cell_h+72
                        l, f, w = data["requested_commands"][0, j]
                        pen.text((x, y), name, font=title, fill=WHITE)
                        pen.text((x, y+23), f"L {l:+.3f} m     f {f:.3f} Hz     yaw {w:+.3f} rad/s", font=font, fill=MUTED)
                        if k > stats["end_tick"]:
                            pen.rounded_rectangle((x, y+50, x+391, y+251), radius=9, fill=(39, 35, 49))
                            pen.text((x+14, y+73), f"FUTURE NODE {stats['failed_tick']} REJECTED", font=title, fill=AMBER)
                            pen.text((x+14, y+107), f"{stats.get('reason', 'reference rejected')}  |  code {stats['code']}", font=font, fill=WHITE)
                            pen.text((x+14, y+136), f"last consumed node {stats['end_tick']}  /  {stats['end_tick']*DT:.2f} s",
                                     font=font, fill=MUTED)
                            continue
                        p, r, q = (data[field][k, j] for field in ("root_position", "root_quaternion", "joints"))
                        scene.camera.lookat[:2] = p[:2]
                        pic.paste(scene.draw(p, r, q), (x, y+44))
                        o = x+352, y+139
                        coord = lambda a: (o[0]+(a[0]-p[0])*100, o[1]-(a[1]-p[1])*100)
                        pen.text((x+300, y+51), "XY plan / FK", font=font, fill=MUTED)
                        pen.line((o[0]-44, o[1], o[0]+44, o[1]), fill=(58, 61, 73))
                        pen.line((o[0], o[1]-46, o[0], o[1]+46), fill=(58, 61, 73))
                        for side, color in enumerate((TEAL, AMBER)):
                            a, b = coord(data["target_feet"][k, j, side]); u, v = coord(data["actual_feet"][k, j, side])
                            pen.ellipse((a-6, b-6, a+6, b+6), outline=color, width=2)
                            pen.ellipse((u-2, v-2, u+2, v+2), fill=color)
                        support = "".join(s for s, c in zip("LR", data["contacts"][k, j], strict=True) if c)
                        pen.text((x, y+268), f"node {k:4d}   support {support:2s}   root z {p[2]:.3f} m", font=font, fill=TEAL)
                    pen.text((2*cell_w+18, cell_h+101), "READING THIS COMPARISON", font=title, fill=WHITE)
                    for k0, text in enumerate(("Positions: world XY relative to Root", "Circles: planned; dots: solved foot pose",
                                               "L and R show the current support feet", "Baseline stops when the future window is rejected",
                                               f"Generation device: {device}")):
                        pen.text((2*cell_w+18, cell_h+141+25*k0), text, font=font, fill=MUTED)
                    writer.write(np.asarray(pic))
            _check_video(path, width, height, len(range(0, total, 2)))
            path.replace(target)
    finally:
        scene.renderer.close()
