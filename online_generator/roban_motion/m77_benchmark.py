"""参考发布压力、真实更新及服务器单卡吞吐测量。"""

from pathlib import Path
from os import environ, sched_getaffinity
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import torch

from .m7_3 import memory_mib
from .m7_4 import verify_start
from .m72_bridge import merge_results
from .m73_training import restore,snapshot
from .m74_runtime import StairCollection
from .m75_diagnostics import audit_history,audit_imagination
from .m77_runtime import Curriculum, components, create, runtime


def audit_target_tread(c):
    ref,terrain=c.ref,c.ref.terrain
    i=next(i for i,m in enumerate(ref.courses) if m is not None and m.ref.profile)
    edge,height=ref.courses[i].ref.profile[0]
    td=ref.entry_terrain[i:i+1]
    goal=ref.commands.new_tensor([[[edge+.14,.12,height+.003],[edge+.14,-.12,height+.003]]]).float()
    pose=torch.eye(3,device=goal.device).expand(1,2,3,3)
    ones=torch.ones_like(goal[...,0])
    record={k:v[:,None] for k,v in dict(landing_goal=goal,foot_p=goal,foot_R=pose,phase=ones*.9,
        contact=ones.bool(),contact_valid=ones.bool(),landing_mix=ones,landing_window=ones).items()}
    left=goal.clone()
    right=goal.clone()
    left[...,0]=edge-.025
    right[...,0]=edge+.025
    with terrain.bind(td):
        a=terrain.sample(left[...,:2]).height
        b=terrain.sample(right[...,:2]).height
        assert bool(((a-b).abs()>.019).all())
        first=terrain.contact_reward(left,pose,record)[0]
        second=terrain.contact_reward(right,pose,record)[0]
        torch.testing.assert_close(first["contact_height"],second["contact_height"],atol=0.,rtol=0.)
    return float((b-a).abs().max())


def stress(args,cfg):
    pars,motion,original=components(args.device,cfg)
    _,ref=runtime(args,cfg,args.batch,motion,original)
    g=ref.generator
    pool=StairCollection.snapshot_type(ref.provider,pars.buffer_steps)
    sampler=Curriculum(ref,cfg,True)
    roll=args.steps or (660 if args.batch==256 else 160)
    before=memory_mib()
    torch.cuda.reset_peak_memory_stats(g.fk.device)
    reset_clips=sampler(g.envs,ref.provider.clips,False)
    if args.batch==1:
        reset_clips=sampler.pools[7][:1]
    ref.reset(g.envs,reset_clips)
    latencies=[]
    consumed=0
    stable=[]
    checked=0
    c0=process_time()
    started=perf_counter()
    for step in range(roll):
        tick=perf_counter()
        valid=g.ensure_future()
        if not bool(valid.all()):
            raise RuntimeError(f"压力测试遇到已验收目录的生成中断：{g.failures()[:4]}")
        selection=g.ring.get(g.envs,g.ring.head)
        assert bool(selection.valid.all()) and bool(selection.frame.joint_position.isfinite().all())
        ticket=ref.provider.issue(g.ring.head)
        origin=ref.entry_terrain[ticket.clip].clone()
        pool.add(ticket)
        clock=g.ring.head.clone()
        phase=g.feet_history.read(g.envs,clock).clock
        row=step%pars.buffer_steps
        if step%29==0:
            reset=((g.envs+step//29)%7==0)&(clock>5)
        else:
            reset=torch.zeros_like(valid)
        reset|=clock+1>=ref.lengths[ref.provider.clips]
        working=~reset
        ok=ref.advance(working)
        if not bool(ok[working].all()):
            raise RuntimeError(f"在线补窗失败：{g.failures()[:4]}")
        assert bool((g.ring.head[working]==clock[working]+1).all())
        updated_phase=g.feet_history.read(g.envs,g.ring.head).clock
        assert bool((updated_phase[working]>=phase[working]-1e-8).all())
        if bool(reset.any()):
            ids=g.envs[reset]
            clips=sampler(ids,ref.provider.clips[ids],True)
            ref.reset(ids,clips)
            saved=pool.load(torch.full_like(ids,row),ids)
            cached=saved.sample(saved.first[:,None],("phase","landing_goal","foot_p"))
            assert bool((ref.entry_terrain[saved.clip]==origin[ids]).all())
            assert bool((saved.episode!=ref.provider.episode[ids]).all())
            assert all(bool(x.isfinite().all()) for x in cached.values())
            checked+=len(ids)
        consumed+=int(working.sum())
        torch.cuda.synchronize()
        latencies.append(perf_counter()-tick)
        if step%25==0:
            stable.append(memory_mib())
        if roll>512 and (step+1)%100==0:
            print(f"B{args.batch}｜{step+1}/{roll} 控制步｜历史核对 {checked}",flush=True)
    elapsed=perf_counter()-started
    valid_fraction=consumed/(roll*args.batch)
    q=np.percentile(latencies,[50,95,99])*1000
    row=dict(batch=args.batch,steps=roll,effective=consumed,fps=consumed/elapsed,cpu_s=process_time()-c0,
             p50_ms=q[0],p95_ms=q[1],p99_ms=q[2],valid_fraction=valid_fraction,reset_snapshot_checks=checked,
             pool_reclaimed=int(pool.reclaimed),gpu_peak_mib=max(stable),gpu_initial_mib=before,
             gpu_last_mib=stable[-1],torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,
             status="ok")
    merge_results(args.output/"preflight/stress.csv",[row],("batch","steps"))
    print(row,flush=True)


def smoke(args,cfg,*,performance=False):
    if args.steps and args.steps<2:
        raise ValueError("短测至少包含两轮联合更新")
    with TemporaryDirectory() as work, create(args,cfg,args.batch,smoke=True) as (c,ck,original,geometry):
        reset=verify_start(c,ck,original)
        tread_jump=audit_target_tread(c)
        c.sim.perturb_probability=.5
        torch.cuda.reset_peak_memory_stats(c.sim.device)
        prefill=perf_counter()
        capture_first=0.
        for i in range(cfg["warmup_steps"]):
            c.step(audit=i in (0,40,127),force_reset=i==40)
            if i==0:
                torch.cuda.synchronize()
                capture_first=perf_counter()-prefill
        torch.cuda.synchronize()
        warm=perf_counter()-prefill
        audit_history(c,(c.replay.ptr-1)%c.replay.T)
        replay=c.replay
        profiles=c.ref.generator.fk.index([i for i,surface in enumerate(c.ref.surfaces) if surface.profile])
        variable=torch.isin(replay.data["terrain"][:replay.size],profiles)&(replay.data["ep_step"][:replay.size]>=0)
        variable_count=int(variable.sum())
        if not variable_count:
            raise RuntimeError("预填充缺少已验收的逐级随机楼梯转移")
        if not performance:
            row=int(variable.nonzero()[0,0])
            audit_history(c,row)
        actor=c.learner.pi
        frozen={k:x._version for k,x in actor.state_dict().items()}
        for _ in range(2):
            rec=c.learner.update(c.replay,c.snapshots,c.timing,actor=False)
        if any(x._version!=frozen[k] for k,x in actor.state_dict().items()):
            raise RuntimeError("价值适应阶段出现 Actor 参数变化")
        maps=audit_imagination(c) if args.batch==32 else {}
        before=c.valid_total
        c.timing.on=performance
        seconds=perf_counter()
        cpu=process_time()
        budget=cfg["utd_reference_envs"]/cfg["utd"]/args.batch
        iterations=args.steps or (32 if performance else 6)
        memory=memory_mib()
        gpu_load=[]
        for i in range(iterations):
            for _ in range(round((i+1)*budget)-round(i*budget)):
                c.step(actor=True)
            rec=c.learner.update(c.replay,c.snapshots,c.timing,actor=True)
            memory=max(memory,memory_mib())
            if performance and (i+1)%8==0 and environ.get("M77_PHYSICAL_GPU"):
                value=subprocess.check_output(["nvidia-smi","-i",environ["M77_PHYSICAL_GPU"],
                    "--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],text=True).strip()
                gpu_load.append(float(value))
        torch.cuda.synchronize()
        elapsed=perf_counter()-seconds
        cpu_seconds=process_time()-cpu
        valid=c.valid_total-before
        assert not c.reference_failures and not c.physics_failures
        norms={k:float(rec[k]) for k in ("wm_gradnorm","critic_gradnorm","pi_gradnorm")}
        for name in ("pi","wm"):
            cnn=getattr(c.learner,name).terrain_encoder
            norms[name+"_cnn_grad"]=float(torch.stack([p.grad.norm() for p in cnn.parameters()]).norm())
        if not all(np.isfinite(x) and x>0 for x in norms.values()):
            raise FloatingPointError(f"更新梯度异常：{norms}")
        phases={f"{x['module']}_stream_s":x["stream_s"] for x in c.timing.results()} if performance else {}
        if performance:
            phases.update({f"{x['module']}_host_s":x["host_s"] for x in c.timing.results()})
        result=dict(batch=args.batch,steps=iterations,adaptation=2,prefill_s=warm,update_s=elapsed/iterations,
                    effective=valid,transitions_per_s=valid/elapsed,cpu_s=cpu_seconds,
                    first_collection_graph_s=capture_first,cpu_equivalent_cores=cpu_seconds/elapsed,
                    cpu_affinity_percent=100*cpu_seconds/(elapsed*len(sched_getaffinity(0))),
                    physics_failures=c.physics_failures,reference_failures=c.reference_failures,
                    gpu_used_mib=memory,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    geometry_error=geometry,target_tread_verified_jump_m=tread_jump,
                    variable_replay_transitions=variable_count,status="ok",**reset,**maps,**norms,**phases)
        if performance:
            result.update(affinity=environ.get("M77_BENCH_TAG","default"),
                          cpu_set=environ.get("M77_CPUSET",""),numa_node=environ.get("M77_NUMA_NODE",""),
                          gpu_util_sample_avg_pct=float(np.mean(gpu_load)) if gpu_load else "",
                          gpu_util_samples=len(gpu_load),
                          generator_fps=valid/max(phases["reference_window_host_s"]+
                                                  phases["reference_advance_host_s"],1e-6),
                          newton_fps=valid/max(phases["newton_stream_s"],1e-6))
        if args.batch==32:
            path=Path(work)/"round_trip.pt"
            p=dict(adaptation=2,joint=iterations,stage=0,wide=False,dynamic=False,rollback=0,best={},
                   probabilities=c.sample.pr.tolist())
            snapshot(c,p,path)
            value=next(actor.parameters())
            expected=value.detach().clone()
            with torch.no_grad():
                value.zero_()
            restored=restore(c,path)
            assert restored==p and torch.equal(value,expected)
            result["checkpoint_round_trip"]=1
        if performance or args.batch==128:
            panel=Path(work)/"actor.pt"
            torch.save({k:v.detach().cpu() for k,v in actor.state_dict().items()},panel)
            trace=Path(work)/"evaluation.json"
            command=["python","-u","-m","roban_motion.m7_7","eval-worker","--mini","--batch","8","--output",
                     str(args.output),"--device",str(c.sim.device),"--actor",str(panel),"--result",str(trace)]
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            begin=perf_counter()
            subprocess.run(command,check=True)
            from json import loads
            panel_rows=loads(trace.read_text())
            if len(panel_rows)!=2 or any(r["termination"] in ("reference","physics_guard") for r in panel_rows):
                raise RuntimeError("独立小批量评估出现参考或物理守卫异常")
            result["eval_cases"]=len(panel_rows)
            result["eval_s"]=perf_counter()-begin
            torch.cuda.reset_peak_memory_stats(c.sim.device)
            c.reset(c.ref.generator.envs)
            c.step(actor=False)
            torch.cuda.synchronize()
            result["eval_resume_gpu_mib"]=memory_mib()
            result["eval_resume_torch_peak_mib"]=torch.cuda.max_memory_allocated()/2**20
        if performance:
            from torch.profiler import ProfilerActivity,profile
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as profiler:
                c.learner.update(c.replay,c.snapshots,c.timing,actor=True)
            timings={e.key:e.device_time_total/1000 for e in profiler.key_averages()}
            result.update(heightmap_ms=timings.get("m75.height_query",0.),cnn_ms=timings.get("m75.terrain_encoder",0.))
        target="benchmark.csv" if performance else "smoke.csv"
        key=("batch","steps","affinity") if performance else ("batch","steps")
        merge_results(args.output/f"preflight/{target}",[result],key)
        print(result,flush=True)
