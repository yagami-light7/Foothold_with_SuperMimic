"""冻结 M7.6 策略的 M8.0 Newton 冒烟；复用 M7.7 的任务和控制器。"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from .m3141_validation import write_csv
from .m80_ik import MODES, AblationGenerator, FloatingSettings
from .m80_trials import HISTORY, artifact


def smoke(args, cfg, *, generator=None, cases=("D0_0","D2_step_up_03_1_L"),
          modes=None, skip_modes=()):
    from supermimic.integration.m4_evaluation import read_only_pose
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.mdp import flatten_state, unflatten_state

    from .m7_4 import OUT, simulation
    from .m7_7 import config as historical_config
    from .m73_assessment import _cycle_batch
    from .m75_networks import HeightPolicy
    from .m74_runtime import StairCollection
    from .m77_runtime import components, initialization, runtime

    selected = json.loads((args.output/"selection.json").read_text())
    modes = modes or args.solver or (MODES[0], selected.get("best_pure_candidate") or MODES[1])
    original_cfg = historical_config()
    catalogue = json.loads((HISTORY/"feasible_domain.json").read_text())
    stair_source = Path(os.getenv("M80_M74_CATALOGUE", str(OUT)))
    if not (stair_source/"generator.csv").is_file():
        stair_source = OUT.parents[3]/"Humanoid_Online_Motion_Generator/outputs/m7_4"
    pars, motion, original = components(args.device, original_cfg)
    saved = initialization(original_cfg)["pi"]
    rows=[dict(solver=m,status="COVERAGE_GATE",case=name) for m in skip_modes for name in cases]
    for mode in modes:
        batch=len(cases)
        if generator is None:
            class NewtonGenerator(AblationGenerator):
                def __init__(self,*a,**kw):
                    super().__init__(*a,ik_mode=mode,floating=FloatingSettings(**cfg["floating"]),**kw)
        else:
            NewtonGenerator=generator(mode,cfg)

        cpu, ref = runtime(args,original_cfg,batch,motion,original,catalogue=catalogue,
                           generator_type=NewtonGenerator,stair_source=stair_source)
        # 选择冻结协议目标，难工况无合法窗口时记为接入失败。
        entries=[next((i,e) for i,e in enumerate(ref.entries) if e.name==name and not e.perturb)
                 for name in cases]
        budget=args.steps or 100
        for i,_ in entries:
            ref.lengths[i] = min(int(ref.lengths[i]),budget)
        actor=HeightPolicy(ref.task,pars,ref.heightmap).to(args.device).eval()
        actor.load_state_dict(saved)
        with simulation(args,original_cfg,batch,pars,motion,original,cpu,ref,observe_substeps=False) as (sim,_,gap):
            lanes=ref.generator.envs
            clips=ref.generator.fk.index([i for i,e in entries])
            start=ref.reset(lanes,clips)
            tid=ref.entry_terrain[clips]
            sim.place(lanes,tid,start)
            ready=ref.generator.ensure_future()
            if not bool(ready.all()):
                # 不让候选的失败伪装成零物理故障；单独保留接入失败。
                rows.append(dict(solver=mode,status="REFERENCE_INIT",failed=int((~ready).sum()),
                                 failures=str(ref.generator.failures())))
            else:
                ticket=ref.provider.issue(ref.generator.ring.head)
                state=sim.state()
                f=ref.generator.ring.head
                goal=ref.task.goals.goal(state,f,f,ticket)
                critic=ref.task.critic_features(state,f,sim.xi,command=ticket,ep_step=f)
                pool=StairCollection.snapshot_type(ref.provider,8)
                pool.add(ticket)
                old=pool.load(torch.zeros_like(lanes),lanes)
                fields=("root_p","root_R","foot_p","contact","landing_goal")
                torch.testing.assert_close(ticket.sample(f[:,None],fields),old.sample(f[:,None],fields),atol=0.,rtol=0.)
                ctx=SimpleNamespace(sim=sim,ref=ref,task=ref.task,pars=pars)
                ctx.eval_action=lambda state,tid,obs,goal: actor(obs,goal,ref.heightmap(*unflatten_state(flatten_state(state))[:2],tid))
                try:
                    trials=_cycle_batch(ctx,0,entries,apply_perturbation,read_only_pose)
                except FloatingPointError as error:
                    rows.append(dict(solver=mode,status="REFERENCE_OR_PHYSICS_GUARD",error=str(error),
                                     actor_goal_dim=goal.shape[-1],critic_features_dim=critic.shape[-1],
                                     geometry_error_m=gap,snapshot_equal=1))
                else:
                    rows.extend(dict(solver=mode,status="EXECUTED",actor_goal_dim=goal.shape[-1],
                                     critic_features_dim=critic.shape[-1],
                                     geometry_error_m=gap,snapshot_equal=1,**r) for r in trials)
        write_csv(artifact(args.output,"newton_smoke.csv",getattr(args,"directories",None)),rows)
        print(f"{mode} Newton 冒烟：{[r.get('termination',r['status']) for r in rows if r['solver']==mode]}",flush=True)
