"""综合诊断图和原 MJCF 基本几何的全身运动学回放。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from .reference import MotionReference


def primitive_faces(model, gid, sides=10):
    """离散显示原碰撞基本几何，仅用于回放，不替代碰撞判定。"""
    # pybind 枚举与 NumPy 整数的反向相等比较不对称，先转 Python int。
    kind, size = int(model.geom_type[gid]), model.geom_size[gid]
    types = mujoco.mjtGeom
    if kind == types.mjGEOM_BOX:
        points = np.array(
            [
                (x, y, z)
                for x in (-size[0], size[0])
                for y in (-size[1], size[1])
                for z in (-size[2], size[2])
            ]
        )
        return points[
            np.array(
                [
                    [0, 4, 6, 2],
                    [1, 3, 7, 5],
                    [0, 2, 3, 1],
                    [4, 5, 7, 6],
                    [0, 1, 5, 4],
                    [2, 6, 7, 3],
                ]
            )
        ]
    angle = np.arange(sides) * 2 * np.pi / sides
    if kind == types.mjGEOM_CYLINDER:
        radii = np.array([0, size[0], size[0], 0])
        heights = np.array([-size[1], -size[1], size[1], size[1]])
        rings = np.array(
            [
                np.column_stack(
                    (r * np.cos(angle), r * np.sin(angle), np.full(sides, z))
                )
                for r, z in zip(radii, heights)
            ]
        )
    elif kind in (types.mjGEOM_SPHERE, types.mjGEOM_ELLIPSOID, types.mjGEOM_CAPSULE):
        if kind == types.mjGEOM_CAPSULE:
            latitude = np.r_[
                np.linspace(-np.pi / 2, 0, 3), np.linspace(0, np.pi / 2, 3)
            ]
            offset = np.r_[np.full(3, -size[1]), np.full(3, size[1])]
        else:
            latitude = np.linspace(-np.pi / 2, np.pi / 2, 5)
            offset = np.zeros(5)
        rings = np.array(
            [
                np.column_stack(
                    (
                        np.cos(p) * np.cos(angle),
                        np.cos(p) * np.sin(angle),
                        np.full(sides, np.sin(p)),
                    )
                )
                for p in latitude
            ]
        )
        rings *= size if kind == types.mjGEOM_ELLIPSOID else size[0]
        rings[:, :, 2] += offset[:, None]
    else:
        return None
    following = np.roll(np.arange(sides), -1)
    return np.stack(
        (rings[:-1], rings[:-1, following], rings[1:, following], rings[1:]), axis=2
    ).reshape(-1, 4, 3)


def kinematic_animation(reference, robot, path, *, validation_mask=None, title=None):
    """抽样 10 Hz 运动学回放，不执行动力学，不写中间帧文件。"""
    model = robot.mj
    time = reference.time
    if validation_mask is not None:
        validation_mask = np.asarray(validation_mask, dtype=bool)
        if validation_mask.shape != time.shape:
            raise ValueError("回放验收掩码必须与参考时间逐帧对应")
    indices = np.unique(
        np.linspace(0, len(time) - 1, round((time[-1] - time[0]) * 10) + 1).astype(int)
    )
    valid = np.isfinite(reference.joint_position).all(1) & np.isfinite(
        reference.root_position
    ).all(1)
    primitives = []
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] and (
            model.geom_contype[gid] or model.geom_conaffinity[gid]
        ):
            faces = primitive_faces(model, gid)
            if faces is not None:
                primitives.append((gid, faces))
    edges = np.array(
        [
            (model.body_parentid[b], b)
            for b in range(1, model.nbody)
            if model.body_parentid[b]
        ],
        int,
    )
    frames = []
    bounds = []
    for i in indices:
        if not valid[i]:
            frames.append(None)
            continue
        data = robot.reference(
            reference.joint_position[i],
            reference.root_position[i],
            reference.root_quaternion[i],
        )
        faces = np.concatenate(
            [
                f @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                for g, f in primitives
            ]
        )
        frames.append((data.xpos.copy(), faces))
        points = np.vstack((data.xpos[1:], faces.reshape(-1, 3)))
        bounds.append([points.min(0), points.max(0)])
    bounds = (
        np.array(bounds) if bounds else np.array([[[-0.3, -0.3, 0], [0.3, 0.3, 1.2]]])
    )
    lower = bounds[:, 0].min(0) - 0.06
    upper = bounds[:, 1].max(0) + 0.06
    lower[2] = min(lower[2], -0.03)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set(
        xlim=(lower[0], upper[0]),
        ylim=(lower[1], upper[1]),
        zlim=(lower[2], upper[2]),
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
    )
    ax.set_box_aspect(upper - lower)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
    ax.tick_params(labelsize=7, pad=1)
    ax.view_init(18, -60)
    floor = np.array(
        [
            [lower[0], lower[1], 0],
            [upper[0], lower[1], 0],
            [upper[0], upper[1], 0],
            [lower[0], upper[1], 0],
        ]
    )
    ax.add_collection3d(Poly3DCollection([floor], facecolor="lightgray", alpha=0.25))
    geometry = Poly3DCollection(
        [],
        facecolor=to_rgba("steelblue", 0.5),
        edgecolor=(0.1, 0.15, 0.2, 0.15),
        linewidth=0.2,
    )
    ax.add_collection3d(geometry, autolim=False)
    skeleton = Line3DCollection([], colors="black", linewidths=1.0)
    ax.add_collection3d(skeleton, autolim=False)
    (marker,) = ax.plot([], [], [], "*", color="purple", markersize=9)
    label = ax.text2D(0.01, 0.94, "", transform=ax.transAxes, fontsize=9)
    ax.text2D(
        0.01,
        0.01,
        "Original MJCF collision geometry + body skeleton\nKinematic FK replay; no dynamics",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax.set_title(path.stem if title is None else title)

    def update(frame):
        i = indices[frame]
        item = frames[frame]
        if item is None:
            geometry.set_verts([])
            skeleton.set_segments([])
            marker.set_data_3d([], [], [])
        else:
            positions, faces = item
            geometry.set_verts(faces)
            skeleton.set_segments(positions[edges])
            marker.set_data_3d(*reference.com_position[i, :, None])
        if not valid[i]:
            status = "FAILED FRAME - no configuration"
        elif validation_mask is None:
            status = "OK"
        else:
            status = "VALIDATED" if validation_mask[i] else "BEST CANDIDATE - validation failed"
        label.set_text(
            f"t={time[i]:.2f}s | {status}\nContact L/R: {int(reference.left_contact[i])}/{int(reference.right_contact[i])}"
        )
        passed = valid[i] and (validation_mask is None or validation_mask[i])
        label.set_color("black" if passed else "red")
        return geometry, skeleton, marker, label

    fps = (len(indices) - 1) / (time[-1] - time[0])
    animation = FuncAnimation(
        fig, update, frames=len(indices), interval=1000 / fps, blit=False
    )
    try:
        animation.save(path, writer=PillowWriter(fps=fps), dpi=85)
    finally:
        plt.close(fig)


def visualize(reference, model, output_prefix):
    """每场仅一个综合 PNG 和一个 GIF；所有数值诊断来自同一 NPZ。"""
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t = reference.time
    d = reference.diagnostics
    failed = ~np.asarray(d["ik_success"], bool)
    fig, axes = plt.subplots(4, 3, figsize=(16, 13), constrained_layout=True)
    for dimension, ax in enumerate(axes[0]):
        for side, color in (("left", "tab:blue"), ("right", "tab:orange")):
            ax.plot(
                t,
                getattr(reference, side + "_foot_position")[:, dimension],
                color=color,
                label=side,
            )
            ax.plot(
                t,
                d[side + "_target_position"][:, dimension],
                "--",
                color=color,
                lw=0.7,
                alpha=0.7,
            )
        ax.set_title(f"Sole {'XYZ'[dimension]} (m): FK / dashed target")
        ax.legend(fontsize=7)
    ax = axes[1, 0]
    root, com = reference.root_position, reference.com_position
    ax.plot(root[:, 0], root[:, 1], label="root")
    ax.plot(com[:, 0], com[:, 1], label="CoM")
    outside = np.asarray(d.get("support_margin", np.zeros(len(t)))) < 0
    ax.plot(
        com[outside, 0],
        com[outside, 1],
        "rx",
        markersize=3,
        label="CoM outside support",
    )
    for side in ("left", "right"):
        foot = getattr(reference, side + "_foot_position")
        ax.plot(foot[:, 0], foot[:, 1], ":", alpha=0.7, label=side + " sole")
    ax.set(xlabel="X (m)", ylabel="Y (m)", title="Root / CoM / sole XY")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=6)
    ax = axes[1, 1]
    ax.plot(t, root[:, 2], label="FK root")
    ax.plot(t, d["root_prior_position"][:, 2], label="reconstructed prior")
    ax.axhline(model.standing_height, color="black", ls="--", label="nominal standing")
    ax.set_title("Root Z versus nominal (m)")
    ax.legend(fontsize=7)
    ax = axes[1, 2]
    ax.plot(t, com[:, 2], label="CoM Z (m)")
    twin = ax.twinx()
    twin.plot(
        t,
        np.linalg.norm(d["com_velocity"], axis=1),
        "--",
        color="purple",
        label="CoM speed",
    )
    twin.set_ylabel("CoM speed (m/s)")
    ax.set_title("CoM height / speed")
    ax.legend(fontsize=7)
    ax = axes[2, 0]
    for offset, side, color in ((0, "left", "tab:blue"), (1.3, "right", "tab:orange")):
        ax.step(
            t,
            getattr(reference, side + "_contact") + offset,
            where="post",
            color=color,
            label=side + " contact",
        )
        ax.plot(
            t,
            getattr(reference, side + "_support_weight") + offset,
            "--",
            color=color,
            label=side + " weight",
        )
    ax.set(title="Binary contacts / continuous weights", ylim=(-0.1, 2.4))
    ax.legend(fontsize=7, ncol=2)
    for ax, values, title in (
        (axes[2, 1], reference.joint_position, "Joint position (rad)"),
        (axes[2, 2], reference.joint_velocity, "Joint velocity (rad/s)"),
        (axes[3, 0], d["joint_acceleration"], "Joint acceleration (rad/s²)"),
    ):
        ax.plot(t, values, lw=0.7, alpha=0.6)
        ax.set_title(title)
    ax = axes[3, 1]
    ax.plot(t, d["root_velocity"][:, 2], label="FK Vz")
    ax.plot(t, d["root_prior_velocity"][:, 2], "--", label="prior Vz")
    twin = ax.twinx()
    twin.plot(t, d["root_acceleration"][:, 2], color="tab:orange", alpha=0.7)
    twin.set_ylabel("Az (m/s²)")
    ax.set(title="Root vertical smoothness", ylabel="Vz (m/s)")
    ax.legend(fontsize=7)
    ax = axes[3, 2]
    ax.plot(t, 1000 * d["foot_position_error"][:, 0], label="L foot error")
    ax.plot(t, 1000 * d["foot_position_error"][:, 1], label="R foot error")
    ax.set(title="Foot errors / support / collision", ylabel="Foot error (mm)")
    ax.legend(fontsize=6, loc="upper left")
    twin = ax.twinx()
    twin.plot(
        t, 1000 * d["support_margin"], "--", color="tab:green", label="support margin"
    )
    twin.plot(
        t,
        1000 * np.max(d["collision_depth"], axis=1),
        ":",
        color="tab:red",
        label="collision depth",
    )
    twin.set_ylabel("Support / collision (mm)")
    twin.legend(fontsize=6, loc="lower right")
    changes = np.diff(np.r_[False, failed, False].astype(int))
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        if ax is not axes[1, 0]:
            ax.set_xlabel("Time (s)")
            for start, end in zip(
                np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
            ):
                ax.axvspan(t[start], t[min(end, len(t) - 1)], color="red", alpha=0.1)
    fig.suptitle(
        f"{prefix.name} | failed IK frames {failed.sum()}/{len(t)} | diagnostic weights are not forces"
    )
    try:
        fig.savefig(prefix.with_suffix(".png"), dpi=135)
    finally:
        plt.close(fig)
    kinematic_animation(reference, model, prefix.with_suffix(".gif"))


def main():
    """从已导出的 NPZ 重新生成图，无需 GPU。"""
    import argparse

    from .robot import RobanModel

    parser = argparse.ArgumentParser(description="Roban NPZ 参考可视化")
    parser.add_argument("references", nargs="+", type=Path)
    args = parser.parse_args()
    model = RobanModel()
    for path in args.references:
        visualize(
            MotionReference.load(path, allow_failures=True), model, path.with_suffix("")
        )
        print(
            f"已生成 {path.with_suffix('.png')} 和 {path.with_suffix('.gif')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
