"""本地离线出图和同场景视频，不加载训练环境。"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
import numpy as np

from .m833_prior import OUT

NAMES = ("等高", "上行", "下行", "随机", "转向", "窄支撑", "动态改令")
COLORS = ("#607388", "#008477", "#b24c19")


def read(path):
    with (OUT/path).open(newline="") as f:
        return list(csv.DictReader(f))


def comparison():
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fontManager.addfont(font)
    plt.rcParams.update({"font.family": FontProperties(fname=font).get_name(), "axes.unicode_minus": False,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#cad3da",
                         "axes.titlelocation": "left", "axes.titlepad": 14, "figure.facecolor": "white"})
    frozen = read("initialization/frozen.csv")
    groups = {"A · 原先验复测": frozen[:7], "A · 新先验冻结": frozen[11:18]}
    final = OUT/"evaluation/policy.csv"
    if final.is_file():
        groups["M8.3.3 · 终点"] = [r for r in read("evaluation/policy.csv") if r["group"] == "final"][:7]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    for ax, (key, title, unit) in zip(axes.flat, (
        ("strict_steps_ok", "严格成功落脚 / 全部计划", "%"),
        ("foot_pos_rmse_mm", "足端位置误差 RMSE", "mm"),
        ("arm_leg_corr", "手脚前后位移差的相关系数", ""),
        ("arm_rmse_rad", "手臂相对各自参考的跟踪误差 RMSE", "rad")), strict=True):
        for i, (name, rows) in enumerate(groups.items()):
            assert [r["scenario"] for r in rows] == [r["scenario"] for r in frozen[:7]]
            values = [float(r[key]) * (100/int(r["planned_steps"]) if key == "strict_steps_ok" else 1) for r in rows]
            x = np.arange(7) + (i-(len(groups)-1)/2)*.25
            ax.bar(x, values, width=.23, label=name, color=COLORS[i])
        ax.set_xticks(np.arange(7), NAMES)
        ax.set_title(title, weight="bold")
        ax.set_ylabel(unit, rotation=0, labelpad=16)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6ecef")
        ax.axhline(0, color="#9cabb7", lw=.8)
    fig.suptitle("Roban   /   固定圆柱场景的 Newton 闭环表现", x=.06, ha="left", size=17, weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=len(groups), frameon=False)
    fig.text(.06, .025, "种子 83271    ·    每场 760 步    ·    提前结束仍按计划数计算落脚率，其余指标取存活区间    ·    手脚负相关表示交替摆动", color="#445564")
    fig.subplots_adjust(left=.09, right=.98, bottom=.11, top=.85, wspace=.25, hspace=.43)
    (OUT/"figures").mkdir(exist_ok=True)
    fig.savefig(OUT/"figures/footsteps.png", dpi=155)
    plt.close(fig)


def policies():
    from PIL import Image, ImageDraw
    from supermimic.roban import MODEL_ROOT
    from roban_newton_validation.media import VideoWriter
    from .m832_media import BG, label, _draw, _decorate_cylinders, _make_clean_mujoco_scene, RobanModel

    with np.load(OUT/"initialization/old.npz") as old, np.load(OUT/"evaluation/final.npz") as new:
        tracks = [dict(old), dict(new)]
    scene = _make_clean_mujoco_scene(RobanModel(asset_root=MODEL_ROOT), 116., (636, 544),
                                     distance=2.18, elevation=-17.)
    try:
        with VideoWriter(OUT/"videos/policy_comparison.mp4", 1280, 672, 25) as writer:
            for i, name in enumerate((*NAMES, "站立")):
                for t in range(0, 760, 2):
                    img = Image.new("RGB", (1280, 672), BG)
                    draw = ImageDraw.Draw(img)
                    label(draw, 24, 18, f"Newton   /   {name}    ·    seed 83271", 28)
                    label(draw, 1030, 21, f"{(t+1)*.02:.2f} / 15.20 s", 22)
                    for j, track in enumerate(tracks):
                        n = int(track["survived_steps"][i])
                        if n:
                            k = min(t, n-1)
                            pose = dict(root_position=track["root_pos"][:, i], root_quaternion=track["root_quat"][:, i],
                                        joint_position=track["joint_pos"][:, i])
                            def decorate(view):
                                columns = [track["cyl_"+key][k, i] for key in ("cx", "cy", "tz", "bz", "r", "act", "st")]
                                _decorate_cylinders(view, *columns, sole=track["foot_pos"][k, i])
                            img.paste(Image.fromarray(_draw(scene, pose, k, (), decorate=decorate)), (j*644, 66))
                        title = ("M8.3.2 A  /  原先验复测", "M8.3.3  /  新先验终点")[j]
                        label(draw, j*644+20, 630, title, 23, ("#b3cdf2", "#52ddba")[j])
                        if t >= n:
                            label(draw, j*644+388, 630, f"已结束   {n*.02:.2f} s", 22, "#ffb687")
                    writer.write(np.asarray(img))
    finally:
        scene.renderer.close()


if __name__ == "__main__":
    comparison()
    if (OUT/"evaluation/final.npz").exists():
        policies()
