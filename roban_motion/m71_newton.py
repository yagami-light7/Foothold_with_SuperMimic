"""用原 Newton SolverMuJoCo 做代表帧的短时接触诊断。"""

import mujoco
import numpy as np

from .m71_experiments import terrain_model


def contact_probe(robot, selected, path, device):
    import newton
    import warp as wp

    target = wp.get_device(device)
    records = []
    with np.load(path, allow_pickle=False) as archive:
        for case in selected:
            if case.name not in archive["names"]:
                continue
            data = {key.split("/", 1)[1]: archive[key] for key in archive.files
                    if key.startswith(case.name+"/")}
            builder = newton.ModelBuilder()
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.add_mjcf(str(robot.mjcf), parse_visuals=False, parse_meshes=False, parse_sites=False)
            reference = terrain_model(robot, case.surface, case.levels)
            for geom in np.flatnonzero(reference.geom_bodyid == 0):
                w, x, y, z = reference.geom_quat[geom]
                transform = wp.transform(wp.vec3(*reference.geom_pos[geom]), wp.quat(x, y, z, w))
                label = reference.geom(int(geom)).name
                if reference.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
                    builder.add_shape_plane(xform=transform, width=0., length=0., label=label)
                else:
                    hx, hy, hz = reference.geom_size[geom]
                    builder.add_shape_box(-1, xform=transform, hx=hx, hy=hy, hz=hz, label=label)
            model = builder.finalize(device=target)
            solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False, use_mujoco_contacts=True,
                                                 nconmax=128, njmax=500, integrator="implicitfast")
            initial, current = model.state(), model.state()
            control = model.control()
            starts = model.joint_q_start.numpy()
            names = [name.split("/")[-1] for name in model.joint_label]
            motors = [starts[names.index(name)] for name in robot.joint_names]
            free, = np.flatnonzero(model.joint_type.numpy() == int(newton.JointType.FREE))
            base = starts[free]
            # 选取站立、摆动和触地后的双支撑，独立投放 40 ms 诊断接触，不跑 PD 或策略。
            supports = data["contact"]
            valid_swing = np.flatnonzero(~supports.all(axis=1))
            lift = int(valid_swing[0])
            land = lift+int(np.argmax(supports[lift:].all(axis=1)))
            frames = (0, int((lift+land)/2), min(land+1, len(supports)-1))
            seen = finite = 0
            worst_penetration = 0.
            geom_map = solver.mjc_geom_to_newton_shape.numpy()[0]
            terrains = np.flatnonzero((geom_map >= 0) & (model.shape_body.numpy()[geom_map.clip(0)] == -1))
            for tick in frames:
                solver.reset(initial)
                coords = model.joint_q.numpy().copy()
                quat = data["root_quaternion"][tick]
                coords[base:base+7] = np.r_[data["root_position"][tick], quat[[1, 2, 3, 0]]]
                coords[motors] = data["joint_position"][tick]
                wp.copy(initial.joint_q, wp.array(coords, dtype=wp.float32, device=target))
                initial.joint_qd.zero_()
                newton.eval_fk(model, initial.joint_q, initial.joint_qd, initial)
                max_contact = 0
                for _ in range(16):
                    solver.step(initial, current, control, None, .0025)
                    initial, current = current, initial
                    n = int(solver.mjw_data.nacon.numpy()[0])
                    if n:
                        geoms = solver.mjw_data.contact.geom.numpy()[:n]
                        dist = solver.mjw_data.contact.dist.numpy()[:n]
                        ground = np.isin(geoms, tuple(terrains)).any(axis=1)
                        max_contact = max(max_contact, int(ground.sum()))
                        if ground.any():
                            worst_penetration = min(worst_penetration, float(dist[ground].min()))
                finite += int(np.isfinite(initial.joint_q.numpy()).all())
                seen += int(max_contact > 0)
            records.append(dict(case=case.name, samples=len(frames), finite=finite,
                                contact_samples=seen, max_penetration_mm=-1000*worst_penetration,
                                unforced_seconds=.04))
    return records
