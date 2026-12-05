"""M7.6 接触感知奖励实验入口。"""

from argparse import ArgumentParser
import json
from functools import partial
from pathlib import Path

import torch

from .m3_11 import PROJECT
from .m7_5 import config as previous


OUT=PROJECT/"outputs/m7_6"


def config():
    return previous() | json.loads((PROJECT/"configs/roban/m7/m7_6.json").read_text())


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("baseline","smoke","train","eval-worker","final","render"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--resume-batch",type=int,choices=(128,256))
    parser.add_argument("--actor",type=Path)
    parser.add_argument("--result",type=Path)
    parser.add_argument("--iteration",type=int)
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    cfg = config()
    if args.mode == "baseline":
        from .m76_eval import baseline
        baseline(args,cfg)
    elif args.mode == "smoke":
        from .m76_training import smoke
        if args.batch not in (32,128,256):
            parser.error("短测批量须为 32、128 或 256")
        smoke(args,cfg)
    elif args.mode == "train":
        from .m7_4 import verify_start
        from .m7_5 import BASE
        from .m73_training import train
        from .m76_training import advance, create, cycle, effective, release, select
        if args.resume_batch is not None and not args.resume:
            parser.error("缩批恢复需要 --resume")
        args.adaptation_iterations = cfg["adaptation_iterations"]
        hooks = (create,verify_start,partial(release,batch=args.resume_batch or cfg["num_envs"]),effective,
                 partial(cycle,args),partial(advance,args.output),select)
        train(args,cfg,hooks=hooks,milestone="M7.6",fixture_path=BASE/"wm_validation.pt",
              allow_batch_reduction=args.resume_batch is not None)
    elif args.mode == "eval-worker":
        from .m76_eval import evaluation_worker
        if args.actor is None or args.result is None or args.iteration is None:
            parser.error("周期评估需要 --actor、--result 和 --iteration")
        evaluation_worker(args,cfg)
    elif args.mode == "final":
        from .m76_eval import final
        final(args,cfg)
    else:
        from .m76_media import render
        render(args,cfg)


if __name__=="__main__":
    main()
