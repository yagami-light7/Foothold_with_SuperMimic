"""M7.7 连续楼梯本地验收与服务器训练入口。"""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from .m3_11 import PROJECT, setup
from .m3141_validation import write_csv


def config():
    from .m7_6 import config as previous

    return previous() | json.loads((PROJECT/"configs/roban/m7/m7_7.json").read_text())


def probe(args):
    from .m71_experiments import generate, root_failure_kind
    from .m72_online import RefinedTerrainGenerator
    from .m74_domain import courses

    keys={"stairs_up_02_2_L","stairs_up_03_2_L","stairs_down_03_2_R","stairs_down_03_2_L",
          "stairs_up_05_3_L","stairs_down_05_3_R"}
    selected=[c.ref for c in courses() if c.ref.name in keys]
    g,_,rejected=generate(setup()[2],selected,args.device,generator_type=RefinedTerrainGenerator)
    faults={x.environment:x for x in g.failures()}
    rows=[]
    for i,case in enumerate(selected):
        failure=faults.get(i)
        row=dict(case=case.name,published=int(g.ring.tail[i]),consumed=int(g.ring.head[i]),expected=case.end,
                 reason=failure.reason.name if failure else "FOOTHOLD" if i in rejected else "",
                 first_bad_tick=failure.tick if failure else "",
                 independent_lp=root_failure_kind(g,i))
        rows.append(row)
        print(row,flush=True)
    write_csv(args.output/"preflight/root_height_probe.csv",rows)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("probe","domain","refine","stress","zero-shot","smoke","render","preflight","benchmark","train","eval-worker","finish"))
    p.add_argument("--output",type=Path,default=PROJECT/"outputs/m7_7")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--steps",type=int)
    p.add_argument("--actor",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--iteration",type=int)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--full",action="store_true")
    p.add_argument("--mini",action="store_true")
    args=p.parse_args()
    (args.output/"preflight").mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if args.mode=="probe":
        probe(args)
    elif args.mode in ("domain","refine"):
        from .m77_domain import domain,refine
        (domain if args.mode=="domain" else refine)(args,setup()[2])
    elif args.mode in ("stress","smoke","benchmark"):
        from .m77_benchmark import smoke,stress
        if args.mode=="stress":
            stress(args,config())
        else:
            smoke(args,config(),performance=args.mode=="benchmark")
    elif args.mode in ("zero-shot","eval-worker"):
        from .m77_eval import run
        rows=run(args,config(),actor_path=args.actor,iteration=args.iteration or 3000,full=args.full,mini=args.mini)
        if args.result:
            args.result.write_text(json.dumps(rows,default=lambda x:x.item()))
    elif args.mode=="render":
        from .m77_media import render
        render(args)
    else:
        from .m77_training import dispatch
        dispatch(args,config())


if __name__=="__main__":
    main()
