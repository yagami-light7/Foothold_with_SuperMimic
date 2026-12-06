"""M7.7.1 审计、工程验收、对照训练和诊断入口。"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import torch


PROJECT=Path(__file__).resolve().parents[1]


def config(experiment,historical):
    from .m7_7 import config as previous

    root=PROJECT/"configs/roban/m7"
    common=json.loads((root/"m7_7_1_a.json").read_text())
    group={} if experiment=="A" else json.loads((root/f"m7_7_1_{experiment.lower()}.json").read_text())
    # A 的采样与优化契约取自实际生效配置。三组共享预算，配置文件只保存差异。
    recorded=json.loads((historical/"effective_config.json").read_text())
    inherited={k:recorded[k] for k in ("terrain_probabilities","actor_lr","wm_lr","critic_lr","utd",
        "utd_reference_envs","wm_window","horizon","buffer_steps","warmup_steps","actor_bootstrap_beta","seed",
        "course_stages","wm_batch","pi_batch")}
    return previous() | inherited | common | group


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("audit","boundary","smoke","integrity","lifecycle","train","eval-worker","diagnostics","final","render"))
    p.add_argument("--output",type=Path,default=PROJECT/"outputs/m7_7_1")
    p.add_argument("--historical",type=Path,default=Path(os.getenv("M771_HISTORICAL",PROJECT/"outputs/m7_7")))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--experiment",choices=("A","B","C"),default="A")
    p.add_argument("--panel",choices=("mini","short","medium","full","holdout"),default="short")
    p.add_argument("--actor",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--iteration",type=int,default=0)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--wm-contact",action="store_true")
    p.add_argument("--fall-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    cfg=config(args.experiment,args.historical)
    if args.mode=="audit":
        from .m771_audit import historical

        src=Path(os.getenv("M77_M76_OUTPUT",PROJECT/"outputs/m7_6"))/"checkpoints/best_unified_final.pt"
        historical(args.historical,src,args.output/"audit",cfg)
        return
    if args.mode in ("boundary","smoke","integrity","lifecycle"):
        from .m771_audit import write
        from .m771_checks import boundary_contract, compare, lifecycle, smoke

        if args.mode=="boundary":
            values=boundary_contract()
            write(args.output/"preflight/replay_boundary_audit.json",
                  {k:v for k,v in values.items() if "bootstrap" not in k})
            write(args.output/"preflight/bootstrap_audit.json",values)
        else:
            values={"smoke":smoke,"integrity":compare,"lifecycle":lifecycle}[args.mode](args,cfg)
        print(values,flush=True)
        return
    if args.mode=="eval-worker":
        from .m771_evaluation import eval_worker

        eval_worker(args,cfg)
        return
    if args.mode=="train":
        from .m771_training import train

        train(args,cfg)
        return
    from .m771_diagnostics import dispatch

    dispatch(args,cfg)


if __name__=="__main__":
    main()
