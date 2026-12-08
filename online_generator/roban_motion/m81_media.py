"""共用原对照渲染和 Newton 闭环，数据仅进入 M8.1。"""

from .m80_media import figures as shared_figures, video
from .m80_newton import smoke
from .m80_trials import artifact
from .m81_ik import A, B, MODES, FloatingSettings, Generator

LABELS = ("A | M7.7 Hybrid + SQP", "B | Fixed-root + Null-space")
CASES = ("D0_0", "D0_5", "D0_3", "D2_step_up_03_1_L", "D2_step_down_03_1_L",
         "D6_long_up_10_35_0.6_8_L")


def render(args,cpu,trials):
    return video(args,cpu,trials,modes=MODES,labels=LABELS,recenter_on_failure=True)


def figures(args):
    return shared_figures(args.output,modes=MODES,labels=LABELS,solve_key="solve_ms",root_key="root_nominal_mm",
                          directories=args.directories)


def newton(args,cfg):
    from .m8_0 import load

    def generator(mode,cfg):
        class NewtonGenerator(Generator):
            def __init__(self,*a,**kw):
                super().__init__(*a,m81_mode=mode,floating=FloatingSettings(**cfg["floating"]),**kw)
        return NewtonGenerator

    results=load(artifact(args.output,"feasible_domain_comparison.csv",args.directories))
    if len(results)!=408:
        raise RuntimeError("Newton 冒烟须先完成两组完整参考评估")
    if args.solver:
        modes=args.solver
    else:
        import json
        state=json.loads((args.output/"selection.json").read_text())
        modes=(A,B) if state["coverage_pass"] and state["endurance_pass"] else (A,)
    skip=(B,) if B not in modes else ()
    smoke(args,cfg,generator=generator,cases=CASES,modes=modes,skip_modes=skip)
