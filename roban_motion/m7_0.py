"""M7.0 统一验收、可视化与平地吞吐对照。"""

import argparse
import csv
import gc
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .foothold import Footstep
from .m3_11 import PROJECT, check_cuda, setup, sync
from .m311_kinematics import qyaw
from .m311_solver import DT
from .m314_experiments import M63ReferenceGenerator
from .m70_online import TerrainTemporalGenerator
from .terrain import AnalyticTerrain


class _TerrainGenerator(TerrainTemporalGenerator, M63ReferenceGenerator):
    """使用与已有监督接口相同的构造、参数和状态机。"""


def _benchmark(cpu, output, device, steps):
    records = []
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
        torch.empty(0, device=device)
    for batch in (256, 512):
        for new in (False, True):
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            if new:
                g = _TerrainGenerator(cpu, batch, device, terrain=AnalyticTerrain.flat(), preview_only=False)
            else:
                g = M63ReferenceGenerator(cpu, batch, device, revision="F")
            ids = g.envs
            active = torch.ones_like(ids, dtype=torch.bool)
            bank = g.fk.tensor([[.155, 1., 0.], [.17, .98, .12], [0., 1.08, -.16]])
            g.reset(ids, gait_commands=bank[ids % len(bank)])
            torch._assert_async(g.ensure_future().all(), "基线预热失败")
            sync(device)
            start = perf_counter()
            snapshots = 0
            for i in range(steps):
                if i == steps//4:
                    change = ids[::11]
                    g.set_commands(change, bank[(change+1) % len(bank)])
                if i == steps//2:
                    reset = ids[3::13]
                    g.reset(reset, gait_commands=bank[(reset+2) % len(bank)])
                torch._assert_async(g.ensure_future().all(), "压力中生成器拒绝参考")
                if new and i % 13 == 0:
                    snap = g.footstep_snapshot(ids)
                    torch._assert_async((~snap.present | snap.valid).all(), "平地快照有无效足步")
                    snapshots += 1
                g.step_training(active, refill=False)
            sync(device)
            seconds = perf_counter()-start
            record = dict(device=device, batch=batch, interface="terrain_flat" if new else "original",
                          vector_steps=steps, consumed=batch*steps, snapshots=snapshots,
                          seconds=round(seconds, 4), consumed_per_s=round(batch*steps/seconds, 1),
                          flat_storage_mib=round(g.storage_bytes/2**20, 3),
                          peak_alloc_mib=(round(torch.cuda.max_memory_allocated(device)/2**20, 3) if cuda else ""),
                          peak_reserved_mib=(round(torch.cuda.max_memory_reserved(device)/2**20, 3) if cuda else ""))
            print(record, flush=True)
            records.append(record)
            del g
    with (output/("benchmark_cuda.csv" if cuda else "benchmark_cpu.csv")).open("w", newline="") as data:
        writer = csv.DictWriter(data, records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def _examples(cpu, device):
    parameters = [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, .18, 0, 0, 0], [0, 0, .12, -.18, 0, 0, 0],
                  [0, 0, .03, 0, .20, 0, 0], [0, 0, 0, 0, 0, .32, .08],
                  [0, 0, .16, 0, 0, .32, -.08], [0, 0, .03, .09, -.13, 0, 0]]
    g = _TerrainGenerator(cpu, len(parameters), device, terrain=AnalyticTerrain(parameters),
                          terrain_ids=torch.arange(len(parameters), device=device))
    ids = g.envs
    command = g.fk.tensor([[.16, 1, 0], [.17, 1, .20], [.16, 1, 0], [.16, 1, 0], [.16, 1, 0],
                           [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    g.reset(ids, gait_commands=command)
    ext = ids[5:]
    xy = g.fk.tensor([[[.15, .12], [.47, -.12], [.79, .12]], [[.15, .12], [.47, -.12], [.79, .12]],
                     [[.13, .13], [.37, -.09], [.73, .18]]])
    orientation = qyaw(g.fk.tensor([[0, 0, 0], [0, 0, 0], [.1, -.2, .32]]))
    step = Footstep(g.fk.index([[0, 1, 0]]).expand(3, -1),
                    torch.cat((xy, torch.zeros_like(xy[..., :1])), -1), orientation,
                    g.fk.index([[29, 49, 69], [29, 49, 69], [30, 52, 69]]),
                    g.fk.index([[46, 66, 86], [46, 66, 86], [48, 66, 85]]))
    adapted = g.foothold.adapt(step, ext[:, None])
    # 外部接口接收指定的三维位姿，独立核验后按原值保存。
    token = g.footstep_token(ext)
    result = g.submit_footsteps(ext, adapted.step, torch.ones_like(step.foot, dtype=torch.bool),
                                episode=token.episode, version=token.version)
    if not bool(result.accepted.all()):
        raise RuntimeError(f"可视化示例的外部提交失败 {result}")
    offsets = torch.arange(g.future+1, device=device)
    windows = [g.footstep_window(ids, offsets)]
    for _ in range(55):
        g.advance_footsteps(ids < 5)
    g.ensure_footsteps()
    windows.append(g.footstep_window(ids, offsets))
    values = [[] for _ in parameters]
    for w in windows:
        area = g.foothold.corners(w.foothold.step).cpu().numpy()
        data = [x.cpu().numpy() for x in (*w.foothold.step, w.foothold.normal, w.present, w.valid)]
        for i in range(len(parameters)):
            for j in np.flatnonzero(data[-2][i]):
                side, xyz, _, lift, land, normal, _, valid = (x[i, j] for x in data)
                if any(lift == row[3] for row in values[i]):
                    continue
                if not valid:
                    raise RuntimeError(f"示例 {i} 的第 {lift} 节点不满足支撑")
                values[i].append((side, xyz, area[i, j], lift, land, normal))
    if any(len(rows) != 3 for rows in values):
        raise RuntimeError("八个场景均须各产生三个可见足步")
    return np.asarray(parameters), values


def _render(cpu, output, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    surfaces, examples = _examples(cpu, device)
    titles = ("Flat · forward", "Flat · turn", "Uphill", "Downhill", "Cross-slope",
              "Stairs · ascent", "Stairs · descent", "External · irregular")
    colors = ("#0967a2", "#c44a18")
    fig = plt.figure(figsize=(15.5, 9.4))
    fig.subplots_adjust(left=.045, right=.943, bottom=.09, top=.88, wspace=.36, hspace=.46)
    fig.suptitle("M7.0  |  Roban planned footholds", fontsize=19)
    legend = [Line2D([], [], color=c, lw=3, label=l) for c, l in zip(
        (*colors, "#22664a"), ("Left sole", "Right sole", "Terrain normal"), strict=True)]
    for i, (p, rows, title) in enumerate(zip(surfaces, examples, titles, strict=True)):
        ax = fig.add_subplot(2, 4, i+1, projection="3d")
        ax.set_title(title, fontsize=12, pad=5)
        x0, y0, z0, dx, dy, tread, rise = p
        points = np.concatenate([r[2] for r in rows])
        lo, hi = points.min(0)-[.03, .04, .0], points.max(0)+[.03, .04, .0]
        x = np.linspace(lo[0], hi[0], 9)
        y = np.linspace(lo[1], hi[1], 7)
        shade = "#bbc9b8"
        if tread:
            for col in range(int(np.floor(lo[0]/tread)), int(np.floor(hi[0]/tread))+1):
                left, right = col*tread+x0, (col+1)*tread+x0
                z = z0+col*rise
                y0p, y1p = y[0], y[-1]
                a, b = max(left, lo[0]), min(right, hi[0])
                faces = [[(a, y0p, z), (b, y0p, z), (b, y1p, z), (a, y1p, z)]]
                if right <= hi[0]:
                    faces.append([(right, y0p, z), (right, y1p, z),
                                  (right, y1p, z+rise), (right, y0p, z+rise)])
                for face in faces:
                    ax.add_collection3d(Poly3DCollection([face], alpha=.43, color=shade, edgecolor="#708575"))
        else:
            xx, yy = np.meshgrid(x, y)
            zz = z0+dx*(xx-x0)+dy*(yy-y0)
            ax.plot_surface(xx, yy, zz, color=shade, alpha=.28, edgecolor="#a1afa1", linewidth=.25)
        times = []
        for k, (side, xyz, verts, lift, land, normal) in enumerate(rows, 1):
            poly = np.vstack((verts, verts[0]))
            ax.plot(*poly.T, color=colors[side], lw=2.2)
            ax.scatter(*xyz, color=colors[side], s=22, depthshade=False)
            ax.quiver(*xyz, *normal, length=.065, color="#22664a", linewidth=1.45)
            ax.text(*(xyz+normal*.073), str(k), color=colors[side], fontsize=10)
            times.append(f"{k} {'LR'[side]}   {lift*DT:.2f} → {land*DT:.2f} s")
        ax.text2D(.06, -.16, "\n".join(times), transform=ax.transAxes, fontsize=9)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2]-.04, hi[2]+.08),
               xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_box_aspect((1, .60, .50))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=7, pad=0)
        ax.view_init(elev=46, azim=-65)
    fig.legend(handles=legend, loc="lower center", ncols=3, frameon=False)
    fig.savefig(output/"footholds.pdf")
    plt.close(fig)
    print("八场景共 24 个落脚全部通过实际足底覆盖检查", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("test", "render", "benchmark", "all"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=PROJECT/"outputs/m7_0")
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()
    if args.steps < 4:
        parser.error("压测至少需要四步")
    if torch.device(args.device).type == "cuda":
        check_cuda(args.device)
    torch.set_num_threads(1)
    if args.task in ("test", "all"):
        import pytest
        os.environ["ROBAN_M70_TEST_DEVICE"] = args.device
        code = pytest.main([str(PROJECT/"tests/test_m70_terrain.py")])
        if code:
            raise SystemExit(code)
    if args.task == "test":
        return
    args.output.mkdir(parents=True, exist_ok=True)
    cpu = setup()[2]
    if args.task in ("render", "all"):
        _render(cpu, args.output, args.device)
    if args.task in ("benchmark", "all"):
        _benchmark(cpu, args.output, args.device, args.steps)


if __name__ == "__main__":
    main()
