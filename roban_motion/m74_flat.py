"""复测 M7.3 参考中断的平地长脚本，分开原 F 与混合地形路径。"""
from collections import Counter
import json
import torch

from .m3_11 import setup
from .m71_experiments import Case, make_generator
from .m72_online import RefinedTerrainGenerator
from .m7_3 import PEER
from .m3141_validation import write_csv


@torch.no_grad()
def regression(output, device):
    from supermimic.integration.m64_domain import ExpandedAPI

    class Generator(ExpandedAPI,RefinedTerrainGenerator):
        """仅扩大已验收的平地指令输入范围。"""

    lock=json.loads((PEER/"outputs/m6_4/final_evaluation/selection.json").read_text())
    scripts=[x for x in lock["cases"] if x.get("switches")]
    cpu=setup()[2]
    selected=[Case(s["name"],(0.,)*7,tuple(s["command"]),end=s["steps"]) for s in scripts]
    values=[]
    for flat in (True,False):
        g=make_generator(cpu,selected,device,flat=flat,generator_type=Generator)
        initial=g.fk.tensor([c.command for c in selected])
        g.reset(g.envs,gait_commands=initial)
        ends=g.fk.index([c.end for c in selected])
        changes={}
        for i,s in enumerate(scripts):
            for tick,_,cmd in s["switches"]:
                changes.setdefault(tick,[]).append((i,cmd))
        issued=Counter(); effective=Counter()
        last=g.request.clone()
        for tick in range(int(ends.max())+1):
            ready=g.ensure_future()
            active=ready & (g.ring.head<ends)
            if not bool(active.any()):
                break
            picks=[(i,cmd) for i,cmd in changes.get(tick,()) if bool(active[i])]
            if picks:
                ids=g.fk.index([i for i,_ in picks])
                g.set_commands(ids,g.fk.tensor([cmd for _,cmd in picks]))
                issued.update(i for i,_ in picks)
                ready=g.ensure_future()
            frame=g.ring.frames.read(g.envs,g.ring.head)
            cmd=frame.active_command
            altered=((cmd-last).abs().amax(-1)>1e-9)&active&ready
            if bool(altered.any()):
                effective.update(g.envs[altered].tolist())
                last[altered]=cmd[altered]
            g.step_training(active&ready,refill=False)
        failures=g.failures() if not flat else ()
        labels={x.environment:x.reason.name for x in failures}
        for i,s in enumerate(scripts):
            # 名义/扰动改变的是物理初态，不改变同一脚本的生成参考。
            for seed in ((74101,74109) if not s["perturb"] else (74103,74109)):
                frame=int(g.ring.head[i])
                values.append(dict(path="F" if flat else "M7.2_mixed",case=s["name"],seed=seed,
                    expected=s["steps"],published=frame,commands=issued[i],effective=effective[i],
                    passed=int(frame==s["steps"]),reason=labels.get(i,"" if frame==s["steps"] else "参考窗口中断")))
        write_csv(output/"flat_reference.csv",values)
        print("F 平地路径" if flat else "混合地形平地路径",sum(r["passed"] for r in values[-8:]),"/8",flush=True)
