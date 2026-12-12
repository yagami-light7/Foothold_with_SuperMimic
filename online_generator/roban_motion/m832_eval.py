"""独立评估最终权重，并汇总 M8.3.2 图表和同场景视频。"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from .m3141_validation import write_csv
from .m831_figures import render_figures
from .m832_learner import GROUPS, config
from .m832_training import evaluate_policy
from .m83_trainer import _load_task_source, load_shared_actor_and_critic


def finish_media(out):
    from .m83_media import render_video_abc_comparison

    tracks = {}
    for group in GROUPS:
        with np.load(out / "evaluation" / f"{group}.npz") as raw:
            tracks[group] = dict(raw)
    render_video_abc_comparison(out, tracks, milestone="M8.3.2", seed=83271, max_frames=None,
                                scenes=((7, "Standing"), (0, "Equal cylinders"), (1, "Continuous ascent"),
                                        (2, "Continuous descent"), (3, "Random heights"),
                                        (4, "Turn and height change"), (6, "Dynamic command switch")))
    print("[M8.3.2] 对比视频已完成，开始生成训练图表", flush=True)
    render_figures(out)
    for group in GROUPS:
        (out / "evaluation" / f"{group}.npz").unlink()
    print("[M8.3.2] 已生成 videos/abc_comparison.mp4 和 figures/training.pdf", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for group in GROUPS:
        cfg, _ = config(group)
        _, pars, _, task = _load_task_source(args.device)
        actor, _, _ = load_shared_actor_and_critic(cfg, task, pars, args.device)
        saved = torch.load(args.output / "training" / group / "final.pt", map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["pi"])
        data, media = evaluate_policy(args, actor, full=True)
        rows.extend(r | {"group": group} for r in data)
        np.savez_compressed(args.output / "evaluation" / f"{group}.npz", **media["eval"])
    write_csv(args.output / "evaluation/final_recheck.csv", rows)
    finish_media(args.output)


if __name__ == "__main__":
    main()
