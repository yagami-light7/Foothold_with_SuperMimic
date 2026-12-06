"""Newton 配对采集、Replay 边界和长 Reference 生命周期验收。"""

from argparse import Namespace
from time import perf_counter

import torch

from supermimic.integration.m60_training import OnlineLearner,episode_flags,reference_end_tick
from supermimic.mdp import flatten_state
from .m7_4 import verify_start
from .m7_3 import memory_mib
from .m74_runtime import StairCollection
from .m75_diagnostics import audit_history,audit_imagination
from .m771_audit import write,table
from .m771_evaluation import evaluate_live
from .m771_runtime import capture_training,create,load_catalogue
from .m77_runtime import components,runtime


@torch.no_grad()
def boundary_contract():
    from .m73_runtime import TerrainReplay

    replay=TerrainReplay(8,2,"cpu")
    ticks=([0,0],[1,1],[2,2],[0,3],[1,-1],[2,0],[3,1],[0,2])
    episodes=([1,1],[1,1],[1,1],[2,1],[2,1],[2,2],[2,2],[3,2])
    for i,(tick,identity) in enumerate(zip(ticks,episodes,strict=True)):
        fields={k:x[i].clone() for k,x in replay.data.items()}
        fields["ep_step"]=torch.tensor(tick)
        fields["done"]=torch.tensor((i in (2,6),i==4))
        fields["timeout"]=torch.tensor((i==2,False))
        fields["term"]=torch.tensor((i==6,False))
        fields["valid"]=fields["ep_step"]>=0
        fields["episode"]=torch.tensor(identity)
        fields["terrain"]=fields["episode"]+3
        fields["terrain_version"].fill_(5)
        fields["s1"].fill_(20+i)
        replay.add(fields)
    windows,(rows,envs)=replay.sample_windows(8192,4,return_indices=True)
    active=windows["mask"].bool()
    assert bool(((replay.data["ep_step"][rows,envs]>=0)|~active).all())
    assert bool(((replay.data["episode"][rows,envs]==windows["episode"][:,None])|~active).all())
    assert bool(((~replay.data["done"][rows[:,:-1],envs[:,:-1]])|~active[:,1:]).all())
    assert torch.equal(replay.data["s1"][2,0],torch.full_like(replay.data["s1"][2,0],22))
    starts,history,index=replay.sample_starts(8192,4,return_indices=True)
    assert bool((replay.data["episode"][index[2],index[1][:,None]]==starts["episode"][:,None]).all())
    natural,timeout,done=episode_flags(torch.tensor((10,10,9,9)),torch.full((4,),10),
        torch.tensor((True,False,True,True)),torch.tensor((False,False,True,False)),
        torch.tensor((False,False,False,True)))
    assert natural.tolist()==[True,False,False,False]
    assert timeout.tolist()==[False,True,False,True]
    assert done.all()
    bank=Namespace(final_tick=lambda clips:torch.full_like(clips,10))
    provider=Namespace(bank=bank,finite=torch.tensor((True,False)))
    end=reference_end_tick(provider,torch.arange(2))
    assert end[0]==10 and end[1]==torch.iinfo(end.dtype).max
    # 取原 Critic 递推，不另写回报公式。物理终止和自然终点停止价值，非有限任务继续。
    x=Namespace(horizon=2,critic=lambda f:f,value_upper=10.,config=Namespace(gamma=.9,lam=1.))
    reward=torch.ones(2,3)
    terminal=torch.tensor(((0.,0.,0.),(1.,0.,1.)))
    y=OnlineLearner.critic_targets(x,torch.full((3,3),2.),reward,terminal)
    torch.testing.assert_close(y,torch.tensor(((1.9,3.52,1.9),(1.,2.8,1.))))
    return dict(wm_windows=8192,actor_history_starts=8192,false_links=0,
        natural_end_bootstrap=False,time_limit_bootstrap=True,fall_bootstrap=False,
        stored_s1_before_reset=True,imagination_requires_real_future=False)


def compare(args,cfg):
    traces=[]
    observations=[]
    for mode in ("A","A_repeat","B"):
        with create(args,cfg,args.batch,smoke=True) as (c,saved,original,_):
            verify_start(c,saved,original)
            sim=c.sim
            c.rollout_observer.load_enabled=False
            sim.perturb_probability=0.
            # 对照组使用相同的确定性动作，状态与真实 Newton 更新仍走正式采集器。
            c.policy_action=lambda state,terrain,history,goal:torch.zeros_like(sim.a_prev)
            for _ in range(10):
                c.step()
            if mode=="B":
                rows,n=evaluate_live(args,c,cfg,0,"mini")
                observations.append(dict(state_fields_equal=n,evaluation_trials=len(rows),
                                         evaluation_reset=0,min_tick=int(sim.ep_step.min())))
            subsequent=[]
            for _ in range(6):
                c.step(audit=True)
                subsequent.append(tuple(x.cpu() for x in sim.state()))
            traces.append(tuple(torch.stack(series) for series in zip(*subsequent,strict=True)))
            if mode=="B":
                from .m76_training import ContactCollection

                before=int(sim.ep_step.max())
                old=c.ref.provider.episode.clone()
                old_history=c.history.clone()
                # 独立评估后接上旧逻辑，复现训练现场同步清零。
                ContactCollection.reset(c,c.ref.generator.envs)
                assert bool((c.ref.provider.episode==old+1).all()) and not bool(sim.ep_step.any())
                assert torch.equal(old_history,c.history)
                c.step()
                assert torch.equal(c.history,c.history[:,:1].expand_as(c.history))
                observations.append(dict(historical_reset_count=c.sim.N,tick_before=before,tick_after=0,
                                         history_refilled_on_next_step=True))
    keys=("root_m","rotation_matrix","linear_m_s","angular_rad_s","joint_rad","joint_rad_s")
    scatter={k:float((x-y).abs().max()) for k,x,y in zip(keys,traces[0],traces[1],strict=True)}
    differences={k:float((x-y).abs().max()) for k,x,y in zip(keys,traces[1],traces[2],strict=True)}
    # 独立实例的 Newton 重建存在微小散差。使用无评估重复组估算，并保留绝对 Root 上限。
    limit=min(.012,max(.004,scatter["root_m"]+.004))
    if differences["root_m"]>limit:
        raise RuntimeError(f"A/B 后续 Newton Root 差异超限：{differences}，无评估重复差异 {scatter}")
    evidence=dict(batch=args.batch,followup_steps=6,root_tolerance_m=limit,
                  control_repeat_delta=scatter,after_evaluation_delta=differences,
                  comparison=observations)
    write(args.output/f"preflight/b{args.batch}_evaluation_state_integrity.json",evidence)
    return evidence


def smoke(args,cfg):
    from .m771_training import fixed_actor_input

    with create(args,cfg,args.batch,smoke=True) as (c,ck,original,_):
        started=perf_counter()
        verify_start(c,ck,original)
        before={key:value.clone() for key,value in c.learner.pi.state_dict().items()}
        c.learner.pi.eval()
        probe=fixed_actor_input(c)
        with torch.no_grad():
            initial_action=c.learner.pi(*probe).clone()
        for step in range(128):
            c.step(audit=step in (0,127),force_reset=step==40)
            if step==40:
                row=(c.replay.ptr-1)%c.replay.T
                data=c.replay.data
                assert bool(data["timeout"][row,0] & data["done"][row,0] & ~data["term"][row,0])
                assert int(data["ep_step"][row,0])==40 and int(c.sim.ep_step[0])==0
                assert int(data["episode"][row,0])+1==int(c.ref.provider.episode[0])
                assert not torch.equal(data["s1"][row,0],flatten_state(c.sim.state())[0])
        audit_history(c,(c.replay.ptr-1)%c.replay.T)
        adaptation=c.learner.update(c.replay,c.snapshots,c.timing,actor=False)
        assert all(torch.equal(v,before[k]) for k,v in c.learner.pi.state_dict().items())
        with torch.no_grad():
            torch.testing.assert_close(c.learner.pi(*probe),initial_action,rtol=0.,atol=0.)
        maps=audit_imagination(c)
        c.learner.pi.train()
        joint=c.learner.update(c.replay,c.snapshots,c.timing,actor=True)
        assert all(joint[key].isfinite() and joint[key]>0 for key in ("pi_gradnorm","wm_gradnorm","critic_gradnorm"))
        assert adaptation["pi_gradnorm"]==0
        assert c.reference_failures==c.physics_failures==0
        c.rollout_observer.dump(args.output/f"preflight/b{args.batch}_smoke")
        values=dict(batch=args.batch,steps=c.steps,valid=c.valid_total,
                    cuda_used_mib=memory_mib(),elapsed_s=perf_counter()-started,
                    pre_reset_successor_preserved=True,adaptation_action_max_delta=0.,
                    **c.rollout_observer.row(),**maps,
                    **{k:float(joint[k]) for k in ("pi_gradnorm","wm_gradnorm","critic_gradnorm")})
    write(args.output/f"preflight/b{args.batch}_smoke.json",values)
    return values


def lifecycle(args,cfg):
    pars,motion,original=components(args.device,cfg)
    _,ref=runtime(args,cfg,max(args.batch,6),motion,original,catalogue=load_catalogue(args.historical))
    g=ref.generator
    wanted=(320,548,699,866,1699)
    catalogue={int(ref.lengths[i]):i for i,(e,x) in enumerate(zip(ref.entries,ref.courses,strict=True))
               if x and not e.name and x.levels>1}
    chosen=[catalogue[t] for t in wanted]
    ids=g.envs
    clip=g.fk.index(chosen+[chosen[0]]*(len(ids)-len(chosen)))
    ref.reset(ids,clip)
    available=ref.lengths[clip]
    period=tuple(round(i*cfg["short_evaluation_every"]*cfg["utd_reference_envs"]/cfg["utd"]/512)
                 for i in range(1,6))
    pool=StairCollection.snapshot_type(ref.provider,pars.buffer_steps)
    samples=[]; examined=0
    for tick in range(max(wanted)):
        clock=g.ring.head.clone()
        active=(clock<available)
        assert bool(g.ensure_future().all())
        ticket=ref.provider.issue(clock)
        pool.add(ticket)
        assert bool(ref.advance(active)[active].all())
        if tick+1 in period:
            old=pool.load(torch.full_like(clock,(pool.ptr-1)%pool.steps),ids)
            state=old.sample(old.first[:,None],("foot_p","landing_goal","phase"))
            assert all(bool(x.isfinite().all()) for x in state.values())
            assert bool((g.ring.head[:len(wanted)]==available[:len(wanted)].clamp_max(tick+1)).all())
            examined+=len(ids)
        if tick%5==0 or tick+1 in period or tick+1==max(wanted):
            for i,length in enumerate(wanted):
                stop=int(g.ring.head[i])
                aims=ref.courses[chosen[i]].ref.aims
                previous=max((x for x in period if x<=tick+1),default=0)
                samples.append(dict(case=ref.courses[chosen[i]].ref.name,total=length,control=tick+1,tick=stop,
                    episode=int(ref.provider.episode[i]),footstep=sum(a[5]<=stop for a in aims),
                    reset="none",historical_tick=tick+1-previous,historical_episode=sum(x<=tick+1 for x in period)+1,
                    historical_footstep=sum(a[5]<=tick+1-previous for a in aims),
                    boundary=int(tick+1 in period)))
        if tick%113==112:
            ref.reset(ids[len(wanted):],clip[len(wanted):])
    assert bool((g.ring.head[:len(wanted)]==available[:len(wanted)]).all())
    assert pool.counts()["reclaimed_nodes"]>0
    dest=args.output/"rollout_integrity"
    table(dest/"controlled_reference.csv",samples)
    result=dict(batch=len(ids),durations=wanted,checked_snapshots=examined,**pool.counts(),
                experiment="生成器真实推进，评估边界按历史控制步重放，旧版 Tick 用同步复位规则计算")
    write(dest/"lifecycle.json",result)
    return result
