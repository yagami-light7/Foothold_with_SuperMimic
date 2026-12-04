"""用原 Roban 网格呈现实际地形、落脚轮廓和验收曲线。"""

from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .collision import CollisionDiagnostics
from .m71_experiments import make_reference, terrain_model
from .root import NominalReference
from .support_geometry import SupportGeometry


LABELS = dict(flat="Flat reference", uphill_5="5 deg uphill", downhill_5="5 deg downhill",
              step_up_03="3 cm step ascent", step_down_03="3 cm step descent",
              stairs_up_05="3 x 5 cm stair ascent", stairs_down_05="3 x 5 cm stair descent")
COLORS = ("#117cad", "#d47625")


def _goals(robot, d, geometry):
    ref = make_reference(robot, d)
    feet = ref.diagnostics["step_foot_id"]
    tick = np.rint(ref.diagnostics["step_touchdown_time"]/.02).astype(int)
    result = []
    for k, side in zip(tick, feet, strict=True):
        foot = int(side == "right")
        p, q = d["target_position"][k, foot], d["target_quaternion"][k, foot]
        vertices = Rotation.from_quat(q, scalar_first=True).apply(geometry.local_polygons[foot])+p
        result.append((k, foot, p, np.vstack((vertices, vertices[:1]))))
    return result


def _surface(x, y, terrain, levels):
    ox, oy, z, dx, dy, run, rise = terrain
    return z+np.clip(np.floor((x-ox)/run), *levels)*rise if run else z+dx*(x-ox)+dy*(y-oy)


def _plot(path, robot, tracks, geometry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        for name, data in tracks.items():
            t = data["time"]
            fig = plt.figure(figsize=(12.5, 8.3), layout="constrained")
            fig.suptitle(f"M7.1 / {LABELS[name]} · motion and clearance", size=16)
            ax = fig.add_subplot(2, 3, 1, projection="3d")
            px = data["target_position"]
            x = np.linspace(px[..., 0].min()-.08, px[..., 0].max()+.19, 35)
            y = np.linspace(px[..., 1].min()-.08, px[..., 1].max()+.08, 9)
            run, origin = data["surface"][5], data["surface"][0]
            if run:
                xlo, xhi = x[0], x[-1]
                for level in range(int(np.floor((xlo-origin)/run)), int(np.floor((xhi-origin)/run))+1):
                    a, b = max(xlo, origin+level*run), min(xhi, origin+(level+1)*run)
                    xx, yy = np.meshgrid([a, b], y)
                    z = _surface((a+b)/2, 0., data["surface"], data["limits"])
                    ax.plot_surface(xx, yy, np.full_like(xx, z), alpha=.22, color="#89968a")
            else:
                xx, yy = np.meshgrid(x, y)
                ax.plot_surface(xx, yy, _surface(xx, yy, data["surface"], data["limits"]),
                                color="#89968a", alpha=.27)
            for side, color in enumerate(COLORS):
                ax.plot(*px[:, side].T, color=color, lw=1.7)
            for _, side, origin, poly in _goals(robot, data, geometry):
                ax.plot(*poly.T, color=COLORS[side], lw=1.)
                ax.scatter(*origin, color=COLORS[side], s=11)
            ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="Terrain, sole outlines and swing")
            ax.view_init(elev=32, azim=-65)
            az = fig.add_subplot(2, 3, 2)
            for col, label in (("root_flat", "Prior on flat"), ("root_nominal", "Support-weighted"),
                               ("root_guide", "Height QP"), ("root_position", "Actual Root")):
                values = data.get(col, data["root_nominal"])
                az.plot(t, values if values.ndim == 1 else values[:, 2],
                        label=label, lw=1.2, ls="--" if col == "root_position" else "-")
            az.set(title="Root Z", ylabel="m")
            az.legend(fontsize=8)
            ac = fig.add_subplot(2, 3, 3)
            for side, color in enumerate(COLORS):
                ac.plot(t, 1000*data["foot_clearance"][:, side], color=color, lw=1.3,
                        label=("Left foot", "Right foot")[side])
            ac.axhline(-1., color="#84292b", ls=":")
            ac.set(title="Foot geometry clearance", ylabel="mm")
            ac.legend(fontsize=8)
            af = fig.add_subplot(2, 3, 4)
            for side, color in enumerate(COLORS):
                af.fill_between(t, side, side+.65*data["contact"][:, side], step="post", color=color)
            af.set(yticks=[.3, 1.3], yticklabels=["Left", "Right"], title="Planned support")
            af.twinx().plot(t, data["root_position"][:, 2], color="#47634b", lw=1.)
            aj = fig.add_subplot(2, 3, 5)
            for order, label in enumerate(("Velocity [rad/s]", "Acceleration [rad/s²]", "Jerk [rad/s³]"), 1):
                peaks = np.abs(np.diff(data["joint_position"], n=order, axis=0)).max(axis=1)/.02**order
                aj.semilogy(t[order:], np.maximum(peaks, .0001), label=label)
            aj.set(title="Peak across 21 joints")
            aj.legend(fontsize=8)
            al = fig.add_subplot(2, 3, 6)
            al.step(t, data["level"], where="post", color="#47634b")
            counts = [int(np.sum(data["level"][1:] == i)) for i in (1, 2, 3)]
            al.set(title=f"Hybrid IK / L1 {counts[0]} · L2 {counts[1]} · L3 {counts[2]}", yticks=[1, 2, 3], ylim=(.75, 3.3))
            for axes in (az, ac, af, aj, al):
                axes.set_xlabel("Time (s)")
                axes.grid(alpha=.20)
            pdf.savefig(fig)
            plt.close(fig)


def _draw(scene, d, i, goals, *, shadows=False, decorate=None, follow=True):
    scene.data.qpos[:3] = d["root_position"][i]
    scene.data.qpos[3:7] = d["root_quaternion"][i]
    scene.data.qpos[scene.addresses] = d["joint_position"][i]
    mujoco.mj_kinematics(scene.model, scene.data)
    if follow:
        scene.camera.lookat[:] = d["root_position"][i]+[.09, 0., -.19]
    scene.renderer.update_scene(scene.data, camera=scene.camera, scene_option=scene.option)
    view = scene.renderer.scene
    view.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
    view.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    for tick, side, _, poly in goals:
        if abs(i-tick) > 100:
            continue
        rgba = (*((.12, .70, .96) if side == 0 else (.96, .47, .14)), .86 if i <= tick else .35)
        for a, b in zip(poly[1:], poly[:-1], strict=True):
            if view.ngeom >= view.maxgeom:
                break
            geom = view.geoms[view.ngeom]
            lift = np.array([0., 0., .002])
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                np.ones(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0027, a+lift, b+lift)
            view.ngeom += 1
    if decorate is not None:
        decorate(view)
    return scene.renderer.render()


def _video(path, robot, tracks, geometry):
    from PIL import Image, ImageDraw, ImageFont
    from roban_newton_validation.media import VideoWriter
    from .m37_video import _Scene, BOLD, FONT
    from .m39_media import _check_video

    size = (880, 574)
    width, height = 920, 700
    font = ImageFont.truetype(BOLD, 25)
    small = ImageFont.truetype(FONT, 17)
    frame_count = 0
    with TemporaryDirectory(dir=path.parent, prefix=".m71_video_") as directory:
        target = path.__class__(directory)/path.name
        with VideoWriter(target, width, height, 25) as writer:
            for chapter, (name, data) in enumerate(tracks.items(), 1):
                model = terrain_model(robot, data["surface"], data["limits"])
                scene = _Scene(robot, 126., (0., 0.), size, model=model)
                scene.camera.distance, scene.camera.elevation = 1.80, -25.
                goals = _goals(robot, data, geometry)
                try:
                    for i in range(0, len(data["time"]), 2):
                        canvas = Image.new("RGB", (width, height), "#152535")
                        pen = ImageDraw.Draw(canvas)
                        pen.text((20, 12), f"M7.1   /   {chapter:02d}    {LABELS[name]}", font=font, fill="#eaf2f4")
                        pen.text((21, 46), "Roban whole-body reference     /     Cyan left sole     /     Amber right sole",
                                 font=small, fill="#bbced8")
                        canvas.paste(Image.fromarray(_draw(scene, data, i, goals)), (20, 76))
                        support = "".join(x for x, y in zip("LR", data["contact"][i], strict=True) if y)
                        pen.text((21, 665), f"{data['time'][i]:4.2f} s     |     Support {support:2}     |     "
                                 f"Root Z {data['root_position'][i,2]:.3f} m     |     IK L{data['level'][i]}",
                                 font=small, fill="#eaf2f4")
                        writer.write(np.asarray(canvas))
                        frame_count += 1
                finally:
                    scene.renderer.close()
        _check_video(target, width, height, frame_count)
        target.replace(path)
    print(f"全身视频 {frame_count} 帧，25 fps", flush=True)


def render(robot, output, names):
    path = output/"references.npz"
    with np.load(path, allow_pickle=False) as bundle:
        missing = set(names)-set(bundle["names"])
        if missing:
            raise RuntimeError(f"下列视频场景未通过验收：{', '.join(sorted(missing))}")
        tracks = {n: {k.split("/", 1)[1]: bundle[k] for k in bundle.files if k.startswith(n+"/")} for n in names}
    geometry = CollisionDiagnostics(robot)
    support = SupportGeometry.from_collision(geometry, NominalReference.from_model(robot, geometry).sole_offset)
    _plot(output/"diagnostics.pdf", robot, tracks, support)
    _video(output/"reference_comparison.mp4", robot, tracks, support)
