"""在真实发布环上测量吞吐、延迟及跨版本快照。"""

from collections import Counter
import gc
import os
import subprocess
from time import perf_counter, process_time

import numpy as np
import torch

from .m3_11 import sync
from .m311_replay import ReferenceSnapshot, VersionedSnapshotReplay, snapshot_values
from .m3141_validation import write_csv
from .m71_experiments import _commands, _plans, replace_second_touchdown, submit_available
from .m71_foot import TerrainFailure
from .m80_ik import MODES
from .m80_trials import artifact, make


def percentiles(values):
    return {name:float(np.percentile(values,p)) if values else "" for name,p in
            (("p50_ms",50),("p95_ms",95),("p99_ms",99),("max_ms",100))}


def gpu_sample():
    try:
        dev = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        text = subprocess.check_output(["nvidia-smi","-i",dev,"--query-gpu=utilization.gpu,memory.used",
                                        "--format=csv,noheader,nounits"], text=True)
        return tuple(map(float,text.strip().split(",")))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def snapshots(g, ids):
    start = g.ring.head[ids]
    offsets = torch.arange(67,device=ids.device)
    row = g.provider.get_future(ids,start,offsets,episode_id=g.ring.episode[ids])
    data = g.snapshot_foot_data(ids,row.tick)
    return ReferenceSnapshot(start.clone(),g.ring.episode[ids].clone(),row.version,snapshot_values(row.frame,*data))


def equal(a,b):
    return all(torch.equal(x,y) for x,y in zip((*a[:3],*a.values),(*b[:3],*b.values),strict=True))


def execute_run(cpu, trials, device, mode, cfg, size, steps, repeat, *, long=False, profile=False, factory=make):
    preferred = ("low_down_03", "uphill_5", "downhill_5", "low_up_03", "flat_turn_left", "flat_spin_right")
    bank = {t.case.name:t for t in trials}
    core = [bank[k] for k in preferred]
    if long:
        core += [bank[k] for k in ("long_up_10_35_0.6_8_L", "long_down_03_35_0.6_8_L",
                                  "variable_up_02_31_0.84_6_R_17811")]
    # 单环境先测三组可跟踪的短直行，另用混合批覆盖外部足步与失败分母。
    selected = [bank["flat_short"]] if size == 1 else [core[i%len(core)] for i in range(size)]
    choices = [t.case for t in selected]
    cuda = torch.device(device).type == "cuda"
    gc.collect()
    if cuda:
        # 显式初始化 CUDA 上下文，再清零本次测量的分配器峰值。
        torch.cuda.set_device(device)
        torch.empty(0, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    g = factory(cpu,selected,device,mode,cfg)
    ids = g.envs
    external = g.fk.index([i for i,c in enumerate(choices) if c.aims])
    internal = g.fk.index([i for i,c in enumerate(choices) if not c.aims])
    original_maps = g.terrain_ids.clone()
    commands = _commands(g,choices)
    g.reset(ids,gait_commands=commands)
    plan,present,_ = _plans(g,choices)
    attempts = ids.new_zeros(2)
    events = []
    stage_events = {}
    sol = g.solver.solve_batch
    fixed = g.solver.fixed_with_retry if factory is not make else None
    null = g.solver.null.solve_batch if hasattr(g.solver,"null") else None

    def timed_stage(name,fn):
        measurements=stage_events.setdefault(name,[])
        def call(*a,**kw):
            if cuda:
                beg,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                beg.record()
                ans=fn(*a,**kw)
                end.record()
                measurements.append((beg,end))
            else:
                started=perf_counter()
                ans=fn(*a,**kw)
                measurements.append((perf_counter()-started)*1000)
            return ans
        return call

    def timed(*a,**kw):
        if cuda:
            beg,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            beg.record()
        else:
            t0 = perf_counter()
        with torch.profiler.record_function("m80.ik"):
            res = sol(*a,**kw)
        if cuda:
            end.record()
            events.append((beg,end))
        else:
            events.append((perf_counter()-t0)*1000)
        attempts.add_(torch.stack((a[5].sum(),res.success.sum())))
        return res
    g.solver.solve_batch = timed
    schedule = {max(0,step[-1]-g.future) for case in choices for step in case.aims}

    def submit(lanes):
        if not len(lanes):
            return 0
        return int((~submit_available(g,lanes,plan,present).accepted).sum())

    # 每次复用同一批生成器做冷启动与一次完整预热，再回到同样起点。
    submit(external)
    ready = g.ensure_future()
    sync(device)
    cold = perf_counter()-started
    for _ in range(30):
        g.step_training(ready,refill=False)
        ready = g.ensure_future()
    g.reset(ids,gait_commands=commands,terrain_ids=original_maps)
    rejections = submit(external)
    g.ensure_future()
    sync(device)
    warm = perf_counter()-started-cold
    events.clear()
    attempts.zero_()
    if factory is not make:
        # M8.1 的层级分母仅含稳态，不含预热和首次补窗。
        g.solver.level_counts.zero_()
        if hasattr(g.solver,"null_counts"):
            g.solver.null_counts.zero_()
        owner=getattr(g.solver,"shared",g.solver)
        owner.fixed_with_retry=timed_stage("fixed",fixed)
        if null is not None:
            g.solver.null.solve_batch=timed_stage("null",null)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    cap_before = sum(getattr(x,"capture_s",0.) for x in
                     (g.solver.fast_stage,g.sweep_graph,g.preview_graph,g.forecast_graph))
    pool = None
    snapshot_lanes = None
    counts = Counter()
    counts["submission_errors"] = rejections
    breakdown = Counter()
    been_bad = torch.zeros_like(ids,dtype=torch.bool)
    refill, utilization, memory = [], [], []
    publish = ids.new_zeros(())
    continuity = g.neutral.new_zeros(4)
    dq_prev = g.neutral.new_zeros((size,21))
    previous_move = torch.zeros_like(ids,dtype=torch.bool)
    phase_prev = g.ring.frames.read(ids,g.ring.head).phase_unwrapped
    commands_changed = (g.fk.tensor([.15,1.,.10]),g.fk.tensor([.16,1.08,-.12]),g.fk.tensor([.10,.9,0.]))
    profile_items = {}
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]+
           ([torch.profiler.ProfilerActivity.CUDA] if cuda else [])) if profile else None
    proc, begin = process_time(), perf_counter()
    for step in range(steps):
        if profile and step==(8 if factory is make else 0):
            prof.start()
        if step and step in schedule and len(external):
            live=external[g.motion_failure[external]==0]
            token=g.footstep_token(live)
            # 只提交本控制步新进入发布窗的目标；无项的行不会清除原外部后缀。
            due=present[live] & (torch.clamp(plan.touchdown[live]-g.future,min=0)==step)
            due &= plan.liftoff[live]>=token.earliest_liftoff[:,None]
            counts["submission_errors"] += submit(live[due.any(-1)])
        if step==5 and len(external):
            # 只对单级原协议做 86 帧内的第二个触地更新；长楼梯使用后续流式提交。
            live = external[(g.motion_failure[external]==0)&(plan.touchdown[external,1]<=g.future)]
            if len(live):
                token = g.provider.get_future(live,None,torch.arange(g.protect+1,device=ids.device))
                reply = replace_second_touchdown(g,live,plan)
                counts["replacements"] += int(reply.accepted.sum())
                counts["submission_errors"] += int((~reply.accepted).sum())
                guarded=(live,token)
            else:
                guarded=None
        else:
            guarded=None
        if len(internal) and step%101==34:
            live=internal[(ids[internal]+step//101)%5==0]
            g.set_commands(live,commands_changed[(step//101)%3].expand(len(live),-1))
            counts["changes"] += len(live)
        if len(internal) and step%131==73:
            reset=internal[(ids[internal]+step//131)%7==1]
            if len(reset):
                before=g.ring.episode[reset].clone()
                alternate = internal[(torch.arange(len(internal),device=ids.device)+1)%len(internal)]
                alternate_map = torch.where(g.terrain_ids[internal]==original_maps[internal],
                                            original_maps[alternate],original_maps[internal])
                maps=alternate_map[torch.isin(internal,reset)]
                g.reset(reset,gait_commands=commands[reset],terrain_ids=maps)
                counts["terrain_changes"] += int((maps!=original_maps[reset]).sum())
                counts["resets"] += len(reset)
                counts["version_errors"] += int((g.ring.episode[reset]!=before+1).sum())
                phase_prev[reset]=0.
                been_bad[reset]=False
        head=g.ring.head.clone()
        tail=g.ring.tail.clone()
        changed=((g.request!=g.planned).any(-1)|(g.motion_version!=g.ring.revision)) & (g.motion_failure==0)
        cut=torch.where(changed,torch.minimum(head+g.protect,tail),tail)
        sync(device)
        t0=perf_counter()
        ready=g.ensure_future()
        sync(device)
        ms=(perf_counter()-t0)*1000
        if guarded is not None:
            live,token=guarded
            post=g.provider.get_future(live,None,torch.arange(g.protect+1,device=ids.device))
            mask=token.valid
            counts["prefix_errors"] += int(not torch.equal(token.version[mask],post.version[mask]))
            counts["prefix_errors"] += sum(not torch.equal(x[mask],y[mask]) for x,y in
                                            zip(token.frame,post.frame,strict=True))
        new=(g.ring.tail-cut).clamp_min(0)
        if bool((new>0).any()) or bool((g.motion_failure.ne(0)&~been_bad).any()):
            refill.append(ms)
        # 用补窗前剩余合法节点估算墙钟余量；冷启动的 0 节点等待另计。
        mature=(head>0)&(new>0)
        if bool(mature.any()):
            available_ms=float((cut-head)[mature].min())*20
            counts["refills_past_buffer"]+=int(ms>available_ms)
        publish += new.sum()
        first=(g.motion_failure!=0)&~been_bad
        if bool(first.any()):
            breakdown.update(g.motion_failure[first].tolist())
        been_bad |= first
        margin=g.ring.tail-head
        counts["underflow"] += int(((margin<1)&~ready).sum())
        counts["window_missing"] += int((~ready).sum())
        if step%23==0 and bool(ready.any()):
            picked=ids[ready][:8]
            snap=snapshots(g,picked)
            if len(picked):
                key=tuple(picked.tolist())
                if pool is None:
                    # 按实测每 23 步取窗，而非逐帧采集；为 8 份互不相交的历史窗留足槽。
                    pool=VersionedSnapshotReplay(snap,8,g.ring.capacity,pool_frames=10*67)
                    snapshot_lanes=key
                if key==snapshot_lanes:
                    slot=pool.ptr
                    if pool.size and slot != previous_slot:
                        kept=pool.load(torch.full_like(picked,previous_slot),ids[:len(picked)])
                        counts["snapshot_errors"]+=int(not equal(previous_snapshot,kept))
                    pool.add(snap)
                    if not equal(snap,pool.load(torch.full_like(picked,slot),ids[:len(picked)])):
                        counts["snapshot_errors"]+=1
                    counts["snapshots"]+=1
                    previous_slot,previous_snapshot=slot,snap
        result=g.ring.get(ids,head)
        counts["invalid"]+=int((ready&(~result.valid|~result.frame.joint_position.isfinite().all(-1))).sum())
        counts["consumed"]+=int(ready.sum())
        g.step_training(ready,refill=False)
        current=g.ring.frames.read(ids,g.ring.head)
        phase=current.phase_unwrapped
        if long:
            dq=current.joint_position-result.frame.joint_position
            dp=current.root_position-result.frame.root_position
            both=ready & previous_move & (head>0)
            root_xy=dp[:,:2].norm(dim=-1).masked_fill(~ready,0.).max()
            root_z=dp[:,2].abs().masked_fill(~ready,0.).max()
            speed=dq.abs().max(-1).values.masked_fill(~ready,0.).max()
            accel=(dq-dq_prev).abs().amax(-1).masked_fill(~both,0.).max()
            continuity=torch.maximum(continuity,torch.stack((root_xy,root_z,speed,accel)))
            dq_prev,previous_move=dq,ready
        counts["phase_errors"]+=int(((phase<phase_prev-1e-8)&ready).sum())
        phase_prev=phase
        if profile and step==min(18,steps-1):
            prof.stop()
        if step%97==0 or step==steps-1:
            sample=gpu_sample() if cuda else None
            if sample:
                utilization.append(sample[0])
                memory.append(sample[1])
        if long and (step+1)%500==0:
            print(f"{mode} B{size}：{step+1}/{steps}，消费 {counts['consumed']}，失败 {sum(breakdown.values())}",flush=True)
    sync(device)
    wall,cpu_s=perf_counter()-begin,process_time()-proc
    if profile:
        keys=prof.key_averages()
        for tag in ("m80.ik","m312.fixed","m3141.branch_retry","m312.local","m312.fallback","m81.nullspace_fallback","m80.fk_jacobian",
                    "terrain.root_height","terrain.swept","m80.validation"):
            stat=next((s for s in keys if s.key==tag),None)
            if stat:
                profile_items[tag+"_cpu_ms"]=stat.cpu_time_total/1000
                profile_items[tag+"_device_ms"]=getattr(stat,"device_time_total",0.)/1000
                profile_items[tag+"_calls"]=stat.count
        profile_items["cuda_kernel_events"]=sum(str(e.device_type).endswith("CUDA") for e in prof.events())
        profile_items["launch_calls"]=sum(s.count for s in keys if "launchkernel" in s.key.lower()
                                          or "graphlaunch" in s.key.lower() or "kernellaunch" in s.key.lower())
        profile_items["synchronization_calls"]=sum(s.count for s in keys if "synchronize" in s.key.lower())
    caps=sum(getattr(x,"capture_s",0.) for x in (g.solver.fast_stage,g.sweep_graph,g.preview_graph,g.forecast_graph))
    called, ik_valid = attempts.tolist()
    valid=int(publish)
    valid_ik_ms=sum(a.elapsed_time(b) for a,b in events) if cuda else sum(events)
    stats=dict(solver=mode,batch=size,repeat=repeat,steps=steps,kind="profile" if profile else "endurance" if long else "steady",
               device=device,expected=size*steps,consumed=counts["consumed"],fps=counts["consumed"]/wall,
               wall_s=wall,cpu_s=cpu_s,cpu_core_pct=100*cpu_s/wall,wall_us_per_env=1e6*wall/(size*steps),
               attempted_ik=called,valid_ik=ik_valid,published_nodes=valid,attempted_ik_per_s=called/wall,
               valid_nodes_per_s=valid/wall,ik_total_ms=valid_ik_ms,ik_ms_per_call=valid_ik_ms/max(len(events),1),
               cold_s=cold,warmup_s=warm,warmup_graph_capture_s=cap_before,additional_graph_capture_s=caps-cap_before,
               failures=sum(breakdown.values()),
               failure_types=";".join(f"{TerrainFailure(k).name}={v}" for k,v in sorted(breakdown.items())),
               peak_mib=torch.cuda.max_memory_reserved(device)/2**20 if cuda else "",
               gpu_util_pct=np.mean(utilization) if utilization else "",vram_first_mib=memory[0] if memory else "",
               vram_last_mib=memory[-1] if memory else "",refills=len(refill),**percentiles(refill),
               **{k:counts[k] for k in ("changes","resets","terrain_changes","replacements","snapshots","snapshot_errors",
                                         "version_errors","underflow","window_missing","invalid","prefix_errors",
                                         "submission_errors","phase_errors","refills_past_buffer")},**profile_items)
    if g.solver.level_counts is not None:
        stats.update(dict(zip(("hybrid_attempted","level1","level2","level3_called","hybrid_valid"),
                              g.solver.level_counts.tolist(),strict=True)))
    if hasattr(g.solver,"null_counts"):
        stats["null_called"],stats["null_success"]=g.solver.null_counts.tolist()
    for name,measurements in stage_events.items():
        values=[a.elapsed_time(b) for a,b in measurements] if cuda else measurements
        stats.update({name+"_batch_calls":len(values),
                      name+"_mean_ms":float(np.mean(values)) if values else "",
                      **{name+"_"+k:v for k,v in percentiles(values).items()}})
    if long:
        xy,z,joint,accel=continuity.tolist()
        stats.update(max_root_xy_step_mm=xy*1000,max_root_z_speed_m_s=z/.02,
                     max_joint_speed_rad_s=joint/.02,max_joint_accel_rad_s2=accel/.02**2)
    # 断开计时闭包，避免同一进程累计上一组 Graph 与环形表。
    g.solver.solve_batch=sol
    if fixed is not None:
        owner.fixed_with_retry=fixed
    if null is not None:
        g.solver.null.solve_batch=null
    return stats


def execute(args,cpu,trials,cfg,choose_result,*,factory=make,modes=MODES,screen_all=False):
    import csv

    modes=args.solver or modes
    path=artifact(args.output,"endurance.csv" if args.stage=="endurance" else "online_benchmark.csv",
                  getattr(args,"directories",None))
    if path.is_file():
        with path.open() as f:
            rows=list(csv.DictReader(f))
    else:
        rows=[]
    def save(row):
        key=("solver","batch","repeat","steps","kind","device")
        stamp=tuple(str(row.get(k,"")) for k in key)
        rows[:]=[old for old in rows if tuple(str(old.get(k,"")) for k in key)!=stamp]
        rows.append(row)
        write_csv(path,rows)
    def complete(mode,size,repeat,steps,kind):
        return any(r["solver"]==mode and int(r["batch"])==size and int(r["repeat"])==repeat
                   and int(r["steps"])==steps and r["kind"]==kind and r["device"]==args.device for r in rows)
    if args.stage=="endurance":
        import json
        selected=json.loads((args.output/"selection.json").read_text())
        if not screen_all or (args.steps or 1000)>1000:
            modes=[m for m in modes if m==MODES[0] or m in selected["eligible_for_endurance"]]
        steps=args.steps or 1000
        batches=[args.batch]
    else:
        steps=args.steps or 108
        batches=args.batches
    for size in batches:
        for mode in modes:
            runs=3 if args.stage=="benchmark" else 1
            for repeat in range(runs):
                kind="steady" if args.stage=="benchmark" else "endurance"
                if complete(mode,size,repeat,steps,kind):
                    continue
                try:
                    row=execute_run(cpu,trials,args.device,mode,cfg,size,steps,repeat,long=args.stage=="endurance",factory=factory)
                except torch.OutOfMemoryError:
                    row=dict(solver=mode,batch=size,repeat=repeat,steps=steps,device=args.device,
                             kind="steady" if args.stage=="benchmark" else "endurance",status="CUDA_OOM")
                save(row)
                print(f"{mode} B{size} 重复 {repeat+1}：{row.get('fps','OOM')} 帧/s，失败 {row.get('failures','—')}",flush=True)
    if args.stage=="benchmark" and 32 in batches:
        for mode in modes:
            if not complete(mode,32,0,min(steps,40),"profile"):
                save(execute_run(cpu,trials,args.device,mode,cfg,32,min(steps,40),0,profile=True,factory=factory))
    choose_result(args,cfg)
