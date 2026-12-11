"""将 M8.3.1 核心诊断与训练曲线汇总到一份 PDF。"""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def render_figures(out, history=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.rcParams.update({"figure.figsize": (10, 5.8), "axes.grid": True, "grid.alpha": .2})
    target = out / "figures"
    target.mkdir(parents=True, exist_ok=True)

    def save(pdf, fig, title):
        fig.suptitle(title, fontsize=15)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    with PdfPages(target / ("diagnostics.pdf" if history else "training.pdf")) as pdf:
        rows = read_csv(out / "actor_diagnosis/summary.csv")
        prior = read_csv(out / "actor_diagnosis/before/summary.csv")
        if history and rows and prior:
            fig, ax = plt.subplots(layout="constrained")
            tests = [f"D{i}" for i in range(5)]
            x = np.arange(len(tests))
            for offset, data, label in ((-.17, prior, "Original"), (.17, rows, "Corrected")):
                steps = [np.mean([int(r["steps"]) for r in data if r["test"] == test]) for test in tests]
                ax.bar(x+offset, steps, .33, label=label)
            ax.set(xticks=x, xticklabels=tests, ylabel="Survival (control steps)")
            ax.legend()
            save(pdf, fig, "Actor initialization and physics clock")

        wm = read_csv(out / ("wm_validation/horizon_metrics.csv" if history else "evaluation/wm.csv"))
        if wm:
            fig, axes = plt.subplots(1, 2, layout="constrained")
            key = "checkpoint" if history else "group"
            names = ("A_clock_fixed", "B_clock_fixed") if history else sorted({r[key] for r in wm})
            for name in names:
                picks = [r for r in wm if r[key] == name]
                if not history:
                    latest = max(int(r["iteration"]) for r in picks)
                    picks = [r for r in picks if int(r["iteration"]) == latest]
                for ax, metric in zip(axes, ("foot_pos_rmse_mm", "td_f1"), strict=True):
                    rows = {int(r["horizon"]): float(r[metric]) for r in picks if r.get(metric)}
                    ax.plot(list(rows), list(rows.values()), "o-", label=name)
            for ax, label in zip(axes, ("Foot endpoint RMSE (mm)", "Touchdown event F1"), strict=True):
                ax.set(xlabel="Prediction horizon (steps)", ylabel=label, xticks=[1, 4, 8, 16, 32])
                ax.legend()
            save(pdf, fig, "Shared Newton validation windows")

        if not history:
            critic = [r for r in read_csv(out / "evaluation/critic.csv") if r["subset"] == "danger"]
            if critic:
                fig, axes = plt.subplots(1, 2, layout="constrained")
                for group in sorted({r["group"] for r in critic}):
                    records = [r for r in critic if r["group"] == group]
                    x = [int(r["transitions"]) for r in records]
                    axes[0].plot(x, [float(r["bias"]) for r in records], "o-", label=group)
                    axes[1].plot(x, [float(r["correlation"]) for r in records], "o-")
                axes[0].set(ylabel="Predicted minus Newton return", xlabel="Valid transitions")
                axes[1].set(ylabel="Pearson correlation", xlabel="Valid transitions")
                axes[0].legend()
                save(pdf, fig, "Critic calibration on held-out danger states")

        if history:
            critic = [r for r in read_csv(out / "critic_calibration/real_return.csv") if r["subset"] == "danger"]
            grad = read_csv(out / "gradient_diagnosis/paired_cut.csv")
            if critic and grad:
                fig, axes = plt.subplots(1, 2, layout="constrained")
                labels = [r["checkpoint"].split("_")[0] for r in critic]
                axes[0].bar(labels, [float(r["signed_bias"]) if r["signed_bias"] else np.nan for r in critic])
                axes[0].set(ylabel="Mean prediction minus Newton return", title="Danger states")
                for enabled in ("0", "1"):
                    picks = [r for r in grad if r["cut_enabled"] == enabled]
                    axes[1].plot([int(r["step"]) for r in picks], [float(r["action_gradient_norm"]) for r in picks],
                                 "o-", label="Cut on" if enabled == "1" else "Cut off")
                axes[1].set(xlabel="Imagined step", ylabel="Action gradient L2")
                axes[1].legend()
                save(pdf, fig, "Critic bias and fixed-checkpoint gradient comparison")

            path = out / "server_preflight/preflight/preflight_benchmark.csv"
            bench = [r for r in read_csv(path) if r["status"] == "OK"]
            if bench:
                fig, axes = plt.subplots(1, 2, layout="constrained")
                for title in sorted({r["group"] for r in bench}):
                    picks = sorted((r for r in bench if r["group"] == title), key=lambda r: int(r["batch"]))
                    x = [int(r["batch"]) for r in picks]
                    axes[0].plot(x, [float(r["valid_tps"]) for r in picks], "o-", label=title)
                    axes[1].plot(x, [float(r["peak_vram_mib"]) / 1024 for r in picks], "o-", label=title)
                axes[0].set(xlabel="Batch", ylabel="Valid transitions / s")
                axes[1].set(xlabel="Batch", ylabel="Peak VRAM (GiB)")
                axes[0].legend()
                save(pdf, fig, "RTX 4090 paired preflight")
                selected = [r for r in bench if int(r["batch"]) == 512]
                if selected:
                    fig, ax = plt.subplots(layout="constrained")
                    y = np.arange(len(selected))
                    left = np.zeros(len(selected))
                    for label, keys in (
                        ("Newton physics", ("physics_including_contact_ms",)),
                        ("Reference / reset", ("online_generator_ms", "reset_ms")),
                        ("Actor inference", ("actor_inference_ms",)),
                        ("Terrain / replay", ("terrain_update_ms", "replay_ms", "snapshot_ms")),
                        ("Reward", ("reward_ms",)),
                    ):
                        values = [sum(float(r.get(k) or 0) for k in keys) for r in selected]
                        ax.barh(y, values, left=left, label=label)
                        left += values
                    ax.set(yticks=y, yticklabels=[r["group"] for r in selected], xlabel="ms / control step")
                    ax.legend()
                    save(pdf, fig, "B512 measured rollout components (contact inside physics)")

        if not history:
            bench = [row for p in sorted((out / "server_preflight").glob("*_B*.csv")) for row in read_csv(p)]
            if bench:
                fig, axes = plt.subplots(1, 2, layout="constrained")
                labels = [f'{r["group"]} B{r["batch"]}' for r in bench]
                axes[0].barh(labels, [float(r["valid_tps"]) for r in bench])
                axes[1].barh(labels, [float(r["peak_vram_mib"]) / 1024 for r in bench])
                axes[0].set(xlabel="Valid transitions / second")
                axes[1].set(xlabel="Peak device memory (GiB)")
                save(pdf, fig, "Independent-process RTX 4090 preflight")

        curves = sorted(((history or out) / "training").glob("*/metrics.csv"))
        if curves:
            fig, axes = plt.subplots(1, 2, layout="constrained")
            for path in curves:
                rows = read_csv(path)
                steps = [int(r["valid_transitions"]) for r in rows]
                axes[0].plot(steps, [float(r["mean_reward"]) if r["mean_reward"] else np.nan for r in rows], label=path.parent.name)
                axes[1].plot(steps, [float(r.get("pi_gradnorm") or 0) for r in rows], label=path.parent.name)
            axes[0].set(xlabel="Valid transitions", ylabel="Mean per-step reward")
            axes[1].set(xlabel="Valid transitions", ylabel="Actor gradient L2", yscale="symlog")
            axes[0].legend()
            title = "M8.3 historical learning curves (original clock)" if history else f"{out.name} learning curves"
            save(pdf, fig, title)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    render_figures(args.output, args.history)
