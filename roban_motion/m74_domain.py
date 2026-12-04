"""低台阶三维足步目录及独立验收。"""
from dataclasses import dataclass
from pathlib import Path

from .m3141_validation import write_csv
from .m71_experiments import Case, generate, validate_reference
from .m72_online import RefinedTerrainGenerator


@dataclass(frozen=True)
class Course:
    ref: Case
    cm: int
    sign: int
    first: int
    levels: int


def courses():
    for cm, levels in [(h,1) for h in range(1,6)]+[(h,n) for h in (2,3,5) for n in (2,3)]:
        for sign,direction in ((1,"up"),(-1,"down")):
            for first,side in ((0,"L"),(1,"R")):
                width=.36
                edge=.27 if levels==1 else .145
                if levels==1:
                    xs=(.085,.105,.35,.39)
                else:
                    xs=tuple(edge+width*(i//2)+(.15 if i%2==0 else .19) for i in range(2*levels))
                aims=tuple(((i+first)%2,x, (.12,-.12)[(i+first)%2],0.,30+41*i,66+41*i)
                           for i,x in enumerate(xs))
                surface=(edge-width,0.,0. if sign>0 else cm*.01*levels,0.,0.,width,sign*cm*.01)
                name=f"{'step' if levels==1 else 'stairs'}_{direction}_{cm:02d}_{levels}_{side}"
                yield Course(Case(name,surface,aims=aims,levels=(0,levels),end=aims[-1][-1]+30),
                             cm,sign,first,levels)


def verify(cpu,device,destination):
    cases=list(courses())
    rows=[]
    # 先完整写出低阶验收，再探查扩展域；每批独立复位，不修改已承诺的目标。
    for start in range(0,len(cases),8):
        batch=cases[start:start+8]
        g,bundle,rejected=generate(cpu,[x.ref for x in batch],device,generator_type=RefinedTerrainGenerator)
        failures={x.environment:x for x in g.failures()}
        for i,item in enumerate(batch):
            c=item.ref; fail=failures.get(i); head=int(g.ring.head[i])
            raw=bundle.get(c.name,{})
            data={k:(v if k in ("surface","limits") else v[:head+1]) for k,v in raw.items()}
            checks=validate_reference(cpu.tasks.robot,data,c,actual_root=True) if head>=1 else {}
            ok=head==c.end and not fail and i not in rejected and checks.get("kinematics")==1
            rows.append(dict(case=c.name,cm=item.cm,direction="up" if item.sign==1 else "down",
                 first="L" if item.first==0 else "R",levels=item.levels,tread_m=c.surface[5],
                 target_x_m=" ".join(str(round(a[1],3)) for a in c.aims),consumed=head,expected=c.end,
                 passed=int(ok),reason=fail.reason.name if fail else rejected.get(i,"" if ok else "验收未通过"),
                 tick=fail.tick if fail else "",**checks))
        write_csv(destination,rows)
        print(f"台阶参考 {len(rows)}/{len(cases)}，通过 {sum(r['passed'] for r in rows)}",flush=True)
    return rows


if __name__=="__main__":
    from argparse import ArgumentParser
    import torch
    from .m3_11 import setup
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    verify(setup()[2],args.device,args.output)
