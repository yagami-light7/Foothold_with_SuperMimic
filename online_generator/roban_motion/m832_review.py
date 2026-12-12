"""只读核验正式归档，按真实预算绘制 M8.3.2 消融图。无需 Newton 或训练环境。"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

GROUPS = ("A_dense", "B_sparse", "C_sparse_cut")
PHASES = ("adaptation", "pre_branch", "early_end", "middle_end", "final")
LABELS = ("A  Dense", "B  Sparse", "C  Sparse + Cut")
COLORS = ("#2363a1", "#078875", "#cf532f")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    # 完整恢复点带有 NumPy 的 uint32 随机状态，限定本次加载所需的类型。
    rng_types = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(rng_types if path.name in ("branch.pt", "last.pt") else []):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def same_state(a, b):
    assert a.keys() == b.keys()
    for name, value in a.items():
        assert torch.isfinite(value).all() and torch.equal(value, b[name]), name


def check_resume(point, run):
    """正式协议冻结前 300 轮的策略，恢复点应保留三个优化器的真实步数。"""
    assert point["milestone"] == "M8.3.2" and point["commit"] == run["commit"]
    assert point["physics_clock"] == "8x2.5ms" and point["controlled_reset"]
    assert all(point[k] for k in ("replay", "reference", "terrain", "rng"))
    assert point["replay"]["ptr"] == point["reference"]["ptr"] == point["terrain"]["ptr"]
    faults = sum(point["reasons"][k] for k in ("REFERENCE_FAULT", "TERRAIN_FAULT"))
    assert point["total_steps"] * int(run["batch"]) - faults == point["valid_transitions"]
    iteration = point["iter"]
    for key, steps in (("opt_pi", iteration-300), ("opt_wm", iteration*4), ("opt_critic", iteration*16)):
        assert point[key]["state"] and point[key]["param_groups"]
        for slot in point[key]["state"].values():
            assert slot["step"].item() == steps
            assert torch.isfinite(slot["exp_avg"]).all() and torch.isfinite(slot["exp_avg_sq"]).all()


def verify(root):
    """用协议与每一阶段的实际转移数交叉检查。C 的共享前缀只在 B 记录。"""
    if not __debug__:
        raise RuntimeError("归档核验需要启用 Python 断言")
    training = root / "training"
    run = dict(row.split("=") for row in (training / "run.txt").read_text().splitlines())
    assert [int(run[k]) for k in ("seed", "batch", "adapt", "branch", "joint")] == [
        183, 512, 192000, 192000, 1920000]
    assert (root / "train.exitcode").read_text().strip() == "0"
    protocol = read(training / "protocol.csv")
    targets = dict(zip(PHASES, (192000, 384000, 672000, 1248000, 2112000), strict=True))
    assert [(r["phase"], r["group"], int(r["target"]), r["result"]) for r in protocol] == [
        (p, g, targets[p], "finished") for p in PHASES for g in (GROUPS[:2] if p in PHASES[:2] else GROUPS)]
    tables = {k: read(root / "evaluation" / f"{k}.csv") for k in ("policy", "wm", "critic")}
    assert [len(v) for v in tables.values()] == [83, 65, 39]
    optional = {"strict_footstep_rate", "planned_step_completion_rate", "td_timing_err_ms", "lo_timing_err_ms"}
    for name, rows in tables.items():
        for r in rows:
            assert all(v or (name == "policy" and k in optional) for k, v in r.items())
            assert all(np.isfinite(float(v)) for k, v in r.items()
                       if v and k not in ("group", "phase", "scenario", "subset", "wm_type"))
    shared = load(root / "shared_warmup/branch.pt")
    check_resume(shared, run)
    assert shared["iter"] == 600
    assert shared["valid_transitions"] == 384000 and shared["cfg"]["group"] == GROUPS[1]
    branch = load(training / GROUPS[1] / "pre_branch.pt")
    for key in ("pi", "wm", "critic"):
        same_state(shared[key], branch[key])
    pairs = read(root / "gradient_validation/paired_cut.csv")
    assert [(r["phase"], int(r["cut"])) for r in pairs] == [(p, k) for p in ("pre_branch", "final") for k in (0, 1)]
    assert all(np.isfinite(float(v)) for r in pairs for k, v in r.items() if k != "phase")
    short = {f"stand_{i}" for i in range(4)} | {"holdout_flat_equal"}
    full = short | {f"holdout_{s}" for s in ("cont_up", "cont_down", "random_height", "turn_height",
                                             "narrow_support", "dynamic_switch")}
    for i, group in enumerate(GROUPS):
        folder = training / group
        metrics = read(folder / "metrics.csv")
        assert [int(r["iteration"]) for r in metrics] == list(range(601 if i == 2 else 1, 3303))
        assert np.all(np.diff([int(r["valid_transitions"]) for r in metrics]) > 0)
        for r in metrics:
            assert all(v or k == "actor_update_norm" for k, v in r.items())
            assert r["group"] == group and all(np.isfinite(float(v)) for k, v in r.items()
                                                if v and k not in ("group", "phase"))
        phases = PHASES[2:] if i == 2 else PHASES
        assert [r["phase"] for r in read(folder / "progress_checks.csv")] == list(phases)
        for phase in phases:
            point = load(folder / f"{phase}.pt")
            count = point["valid_transitions"]
            assert targets[phase] <= count < targets[phase] + int(run["batch"])
            last_row = [r for r in metrics if r["phase"] == phase][-1]
            assert (int(last_row["iteration"]), int(last_row["valid_transitions"])) == (point["iter"], count)
            stage = {}
            for name, records in tables.items():
                rows = [r for r in records if r["group"] == group and r["phase"] == phase]
                assert all((int(r["iteration"]), int(r["transitions"]), int(r["target"])) ==
                           (point["iter"], count, targets[phase]) for r in rows)
                stage[name] = rows
            assert sorted((int(r["horizon"]), int(r["val_windows"])) for r in stage["wm"]) == [
                (1, 451), (4, 448), (8, 437), (16, 391), (32, 280)]
            assert all(r["wm_type"] == point["cfg"]["wm_type"] for r in stage["wm"])
            assert {r["subset"]: int(r["samples"]) for r in stage["critic"]} == {
                "danger": 248, "all": 859, "near_fall": 144}
            policy = stage["policy"]
            assert {r["scenario"] for r in policy} == (full if phase == "final" else short)
            for r in policy:
                assert int(r["max_steps"]) == (760 if phase == "final" else 100)
                assert 0 < int(r["survived_steps"]) <= int(r["max_steps"])
                assert 0 <= int(r["strict_steps_ok"]) <= int(r["strict_steps_total"]) <= int(r["planned_steps"])
        cfg = point["cfg"]
        assert (cfg["group"], cfg["wm_type"], cfg["gradient_cut"]) == (group, "sparse" if i else "dense", i == 2)
        assert (cfg["seed"], cfg["training"]["num_envs"]) == (int(run["seed"]), int(run["batch"]))
        assert (cfg["training"]["wm_window"], cfg["training"]["horizon"]) == (8, 16)
        best, last = load(folder / "best.pt"), load(folder / "last.pt")
        check_resume(last, run)
        assert last["cfg"] == cfg
        assert all(point[k] == last[k] == best[k] for k in ("iter", "valid_transitions"))
        for key in ("pi", "wm", "critic"):
            same_state(point[key], last[key])
        same_state(point["pi"], best["pi"])
        assert tuple(best["rank"]) == (1, *(sum(int(r[k]) for r in policy)
                                         for k in ("completed", "strict_steps_ok", "survived_steps")))
        print(group, last["commit"], point["iter"], count, best["rank"], last["wall_s"], last["reasons"])
        del last, best


def figures(root):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#bbc8cc", "axes.titlelocation": "left",
                         "axes.titleweight": "bold", "axes.titlepad": 10, "text.color": "#162e40",
                         "axes.unicode_minus": False})
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    charts = [
        ("wm_prediction_comparison", "固定验证窗上的世界模型预测", "合法窗口数依次为 451、448、437、391、280。位置误差取终点，事件 F1 覆盖对应前缀。"),
        ("abc_learning_curves", "从共同起点到策略分化", "绘制每 50 轮的中位数，末尾保留不足 50 轮的区间。虚线为 B/C 分叉，冻结期无 Actor 更新。"),
        ("eval_and_throughput", "精确落脚与正式训练效率", "生存和落脚仅统计 7 个行走场景。分叉后吞吐均从 384,000 条有效转移开始计时，剔除共享时间。"),
    ]
    paths = [directory / f"{name}.png" for name, _, _ in charts]
    if any(path.exists() for path in paths):
        raise FileExistsError("已有补充图表，请保留原件或使用独立目录")
    metrics = [read(root / "training" / g / "metrics.csv") for g in GROUPS]
    wm = read(root / "evaluation/wm.csv")
    policy = read(root / "evaluation/policy.csv")
    critic = read(root / "evaluation/critic.csv")
    for page, (_, title, note) in enumerate(charts):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.subplots_adjust(top=.82, bottom=.13, left=.08, right=.96, wspace=.22, hspace=.48)
        fig.text(.06, .945, f"M8.3.2    /    0{page+1}       {title}", fontsize=19, weight="bold", va="top")
        fig.text(.06, .035, note, fontsize=10, color="#456171")
        for ax in axes.flat:
            ax.grid(axis="y", alpha=.23)
            ax.set_axisbelow(True)
        for i, (group, label, color) in enumerate(zip(GROUPS, LABELS, COLORS, strict=True)):
            style = dict(color=color, label=label)
            if page == 0:
                rows = sorted((r for r in wm if r["group"] == group and r["phase"] == "final"),
                              key=lambda r: int(r["horizon"]))
                for ax, key, text in zip(axes.flat, ("foot_pos_rmse_mm", "root_pos_rmse_mm", "contact_f1", "td_f1"),
                                         ("足端位置 RMSE（mm）", "根部位置 RMSE（mm）", "接触状态 F1", "触地事件 F1"), strict=True):
                    ax.plot([float(r[key]) for r in rows], "o-", **style)
                    ax.set(xticks=range(5), xticklabels=("H1", "H4", "H8", "H16", "H32"), title=text)
            elif page == 1:
                rows = metrics[i]
                for ax, key, text in zip(axes.flat, ("mean_reward", "wm_loss", "pi_gradnorm", "cut_trigger_rate"),
                                         ("采集步平均奖励", "世界模型损失", "裁剪前 Actor 梯度范数（对数）", "事件截断比例"), strict=True):
                    data = [r for r in rows if key != "pi_gradnorm" or r["phase"] != "adaptation"]
                    bins = [data[j:j+50] for j in range(0, len(data), 50)]
                    ax.plot([int(b[-1]["valid_transitions"])/1e6 for b in bins],
                            [np.median([float(r[key]) for r in b]) for b in bins], **style)
                    ax.set(title=text, xlabel="有效转移（百万）")
                    if i == 0:
                        ax.axvline(.384, color="#79909c", ls="--", lw=1)
                    if key == "pi_gradnorm":
                        ax.set_yscale("log")
            else:
                rows = [r for r in policy if r["group"] == group and r["phase"] == "final"
                        and r["scenario"].startswith("holdout")]
                m = metrics[i][-1]
                base = metrics[min(i, 1)][599]
                tps = (int(m["valid_transitions"])-384000)/(float(m["wall_s"])-float(base["wall_s"]))
                vals = [np.mean([float(r["survived_steps"]) for r in rows]),
                        sum(int(r["strict_steps_ok"]) for r in rows), tps]
                for ax, val, text in zip(list(axes.flat)[:3], vals,
                                         ("平均生存步数（上限 760）", "严格成功落脚数（计划 60）", "分叉后有效转移 / 秒"), strict=True):
                    ax.bar(i, val, width=.55, color=color)
                    ax.text(i, val, f"{val:.1f}", ha="center", va="bottom")
                    ax.set(xticks=range(3), xticklabels=LABELS, title=text)
                    ax.margins(y=.15)
                rows = [r for r in critic if r["group"] == group and r["subset"] == "danger"]
                axes[1, 1].plot([int(r["transitions"])/1e6 for r in rows], [float(r["bias"]) for r in rows], "o-", **style)
                axes[1, 1].set(title="危险状态价值偏差（预测减真实）", xlabel="有效转移（百万）")
        handles = axes[1, 1].get_legend_handles_labels()
        fig.legend(*handles, loc="upper right", bbox_to_anchor=(.97, .96), ncol=3, frameon=False)
        fig.savefig(paths[page], dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "figures", "videos"))
    parser.add_argument("--output", type=Path, default=Path("outputs/m8_3_2"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "videos":
        from .m832_media import videos
        videos(args.output)
    elif args.mode == "figures":
        figures(args.output)
    else:
        verify(args.output)
