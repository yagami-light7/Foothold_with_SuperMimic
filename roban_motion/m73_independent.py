"""M7.3 冻结的新种子配对评估；仿真期间只读策略权重。"""
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
import csv
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .m7_3 import PEER, OUT, SOURCE, config, setup, source
from .m73_domain import audit_geometry, origins, scene_config
from .m73_runtime import Entry, Runtime, TerrainSim


SEEDS = (76021, 76031, 76039)


@dataclass(frozen=True)
class Trial(Entry):
    suite: str = ""
    ticks: int = 0
    script: tuple = ()


def candidates(extra=None):
    folder = OUT/"checkpoints"
    paths = {"M6.4 J6000": SOURCE/"checkpoints/last.pt", "J3500":folder/"best_flat.pt",
             "J5000":extra or folder/"iter_05500.pt", "J6000":folder/"last.pt"}
    result = {}
    for name,path in paths.items():
        if not path.is_file() and name=="J5000":
            print(f"缺少 {name} 断点：{path}",flush=True)
            continue
        ck = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
        assert ck["progress"]["joint"]==int(name.rsplit("J",1)[1]), (name,path)
        if name.startswith("J"):
            assert ck["progress"]["adaptation"]==500 and ck["terrain_version"]==1, (name,path)
        result[name] = (path,ck)
        print(name,path,flush=True)
    return result


def protocol():
    frozen = json.loads((PEER/"outputs/m6_4/final_evaluation/selection.json").read_text())["cases"]
    assert len(frozen)==74
    base = {}
    for d in frozen:
        base[d["name"]] = d
    trials = []
    for d in base.values():
        script = tuple((int(t),tuple(cmd)) for t,_,cmd in d.get("switches",()))
        name = d["name"]
        # 动态脚本的名称不同，分别保留两份已冻结的序列。
        seeds=SEEDS if not script else (SEEDS[1 if d["perturb"] else 0],SEEDS[2])
        for seed in seeds:
            trials.append(Trial(0,tuple(d["command"]),0 if d["finite"] else d["steps"]//50,
                bool(script),name,seed,seed!=SEEDS[0],"M64-"+d["suite"],int(d["steps"]),script))

    def add(suite, tides, lengths, command):
        for terrain in tides:
            for s in lengths:
                for seed in SEEDS if suite!="Explore" else SEEDS[:2]:
                    script=()
                    if suite=="Dynamic":
                        script=tuple((t, (.12,.85,0.) if i%2==0 else (.16,1.,0.))
                                     for i,t in enumerate(range(250,s*50-180,250)))
                    short = "four" if not s else str(s)
                    trials.append(Trial(terrain,command,s,bool(script),f"{suite}_{terrain}_{short}",
                        seed,seed!=SEEDS[0],suite,0,script))

    for i,cmd in enumerate(((.17,1.1,0.),(.17,1.,-.15),(.17,1.,.15),(0.,1.1,.15),(0.,1.1,-.15))):
        for seed in SEEDS:
            trials.append(Trial(0,cmd,name=f"FlatShort_{i}",seed=seed,perturb=seed!=SEEDS[0],suite="FlatShort"))
    add("Gentle",(1,2,3,6,7,8),(0,),(.16,1.,0.))
    add("Long",(3,5,8,10),(30,60,120),(.16,1.,0.))
    add("Cross",(11,12,13,16,17,18),(0,30),(.16,1.,0.))
    add("Held",(4,9,11,13,16,18),(12,),(.12,.85,0.))
    add("Dynamic",(3,5,8,10),(60,120),(.16,1.,0.))
    add("Explore",(15,20),(0,30),(.16,1.,0.))
    with (OUT/"generator.csv").open() as f:
        accepted={(int(r["terrain"]),float(r["step_length"]),float(r["frequency"]),float(r["yaw"]))
                  for r in csv.DictReader(f) if r["passed"]=="1"}
    assert all(not t.terrain or (t.terrain,*t.command) in accepted for t in trials)
    assert len({(t.name,t.seed) for t in trials})==len(trials)
    return trials


class EvaluationRuntime(Runtime):
    def __init__(self,cpu,motion,original,batch,entries,device):
        from supermimic.integration.m64_domain import ExpandedAPI
        from .m72_online import RefinedTerrainGenerator

        class EvaluationGenerator(ExpandedAPI,RefinedTerrainGenerator):
            """沿用验收的扩展指令入口，保持 M7.2 轨迹和安全检查。"""

        super().__init__(cpu,motion,original,batch,entries,device,generator_type=EvaluationGenerator)
        ticks = self.generator.fk.index([e.ticks for e in entries])
        self.lengths.copy_(torch.where(ticks>0,ticks,self.lengths))
        self.script = {}

    def reset(self,ids,clip):
        initial=super().reset(ids,clip)
        if len(ids)!=self.generator.batch:
            return initial
        self.script={}
        # 相同试次的所有 Actor 接受完全一致的指令序列。
        for i,j in zip(ids.tolist(),clip.tolist(),strict=True):
            for tick,cmd in self.entries[j].script:
                self.script.setdefault(tick,[]).append((i,cmd))
        self.script={t:(self.generator.fk.index([x for x,_ in v]),
                        self.generator.fk.tensor([x for _,x in v])) for t,v in self.script.items()}
        self.tick=0
        return initial

    def commands_now(self,running):
        g=self.generator
        tick=self.tick
        self.tick+=1
        clips=self.provider.clips
        stop=g.envs[running & self.finite[clips] & (g.ring.head==self.stop_tick[clips])]
        if len(stop):
            g.set_commands(stop,g.request[stop]*0)
        if tick+1 in self.script:
            ids,command=self.script[tick+1]
            g.set_commands(ids[running[ids]],command[running[ids]])


def csv_write(path, rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("part",choices=("short","medium","long","long-flat","wm-cross","smoke"))
    ap.add_argument("--j5000",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1)
    device="cuda:0"
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import make_m4_sim
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.integration.m4_evaluation import read_only_pose
    from supermimic.networks import Policy

    from .m73_assessment import _cycle_batch
    from .m73_final_metrics import Capture, world_models

    saved=candidates(args.j5000)
    all_trials=protocol()
    choices={"short":[t for t in all_trials if not t.seconds],
             "medium":[t for t in all_trials if 0<t.seconds<=30],
             "long":[t for t in all_trials if t.seconds>30],
             "long-flat":[t for t in all_trials if t.suite=="M64-D3"],
             "wm-cross":[t for t in all_trials if t.suite=="Cross" and not t.seconds],
             "smoke":[t for t in all_trials if t.suite=="FlatShort"][:3]}
    trials=choices[args.part]
    entries=trials*len(saved)
    width=len(trials)
    args.output.mkdir(parents=True,exist_ok=True)
    _,pars,motion,task=source(device,config())
    actors=[]
    for _,ck in saved.values():
        actor=Policy(task.obs_dim,task.goals.spec.dim,hist=pars.hist,obs_adapter=pars.obs_adapter).to(device).eval()
        actor.load_state_dict(ck["pi"])
        actors.append(actor)
    c=SimpleNamespace(pars=pars,learner=SimpleNamespace(pi=lambda h,g:torch.cat(
        [actor(x,y) for actor,x,y in zip(actors,h.split(width),g.split(width),strict=True)])))
    cpu=setup()[2]
    cfg=make_m4_sim(device,pars)
    start=perf_counter()
    with launch_simulation(cfg,Namespace(device=device,visualizer=None,headless=True)):
        n=len(entries)
        c.ref=EvaluationRuntime(cpu,motion,task,n,entries,device)
        tiles=origins("cpu")
        # 120 秒会越过训练碰撞盒的 12 m 端线。只延长平面，不改局部坡度或材质。
        long=args.part in ("long","long-flat")
        terrain_span=32. if long else 12.
        tiles[:,0]*=(2*terrain_span+2)/26.
        # 冻结的 120 秒平地转向脚本会离开原地块的 Y 边界。
        if long:
            tiles[0,1]=-30.
        c.sim=TerrainSim(cfg,n,motion,task,seed=76021,gamma=pars.gamma,goals=task.goals,
                        scene_cfg=scene_config(n,tile_origins=tiles.numpy(),half_length=terrain_span,
                                               flat_half_width=20. if long else 3.5))
        c.sim.tile_origins=tiles.to(device)
        c.task=c.ref.task
        c.sim.perturb_probability=0.
        audit_geometry(c.sim)
        capture=Capture(c,list(saved),trials)
        print(f"{args.part}：{width} 试次 × {len(saved)} 权重；真实 Newton",flush=True)
        rows=_cycle_batch(c,0,list(enumerate(entries)),apply_perturbation,read_only_pose,capture=capture)
        if args.part!="wm-cross":
            csv_write(args.output/f"trials_{args.part}.csv",rows)
            csv_write(args.output/f"footsteps_{args.part}.csv",capture.events)
            csv_write(args.output/f"commands_{args.part}.csv",capture.commands)
            np.savez_compressed(args.output/f"visual_{args.part}.npz",**capture.visuals)
        wm=world_models(c,capture,saved,args.output/f"wm_windows_{args.part}.pt")
        if args.part!="wm-cross":
            csv_write(args.output/f"wm_{args.part}.csv",wm)
    print(f"{args.part} 完成，{perf_counter()-start:.1f} 秒",flush=True)


if __name__=="__main__":
    main()
