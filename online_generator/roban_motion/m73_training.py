"""M7.3 正式训练、课程推进和断点恢复。"""

from dataclasses import asdict
import csv
import json
import math
import subprocess
import tarfile
from time import perf_counter

import torch

from supermimic.integration.m60_training import dependencies, link_checkpoint, restore_models, save_checkpoint

from .m73_assessment import cycle, score, wm_panel
from .m73_domain import GROUPS, TERRAIN_VERSION, TERRAINS, surfaces


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def release(output):
    generator = read_table(output/"generator.csv")
    records = {int(row["batch"]):row for row in read_table(output/"smoke.csv")}
    if len(generator)!=80 or not all(row["passed"]=="1" for row in generator):
        raise ValueError("80 组生成器门禁尚未通过")
    if not all(n in records for n in (8,32,128,256,512)):
        raise ValueError("混合地形工程门禁尚未完成")
    for n,row in records.items():
        if row.get("status")=="oom" and n in (256,512):
            continue
        if not (int(row["wm_dim"])==109 and float(row["replay_error"])<=2e-6
                and float(row["actor_update"])>0 and all(int(row[k])==0 for k in
                    ("reference_failures","physics_failures","invalid_replay"))):
            raise ValueError(f"B{n} 工程门禁未通过")
    preflight=read_table(output/"evaluation.csv")
    if {r["terrain"] for r in preflight if r["iteration"]=="0" and int(r["planned"])>0}!={"flat","up","down"}:
        raise ValueError("独立周期评估入口门禁尚未完成")
    b8=records[8]
    if int(b8["reclaimed"])<=0 or not (output/"wm_validation.pt").is_file():
        raise ValueError("缺少环回或固定 WM 验证集证据")
    available=[row for n,row in records.items() if n in (256,512) and row.get("status")!="oom"
               and float(row["gpu_used_mib"])<=7500]
    if not available:
        raise ValueError("B256/B512 都未在显存预算内通过训练对照")
    return max(available,key=lambda row:float(row["transitions_per_s"]))


def append(path,row):
    exists=path.exists()
    with path.open("a",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def rewind(path,key,step):
    if not path.exists():
        return
    rows=read_table(path)
    if not rows or all(int(r[key])<=step for r in rows):
        return
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if int(r[key])<=step)
    temp.replace(path)


def git_revision(root):
    try:
        p=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],capture_output=True,text=True,check=False)
    except FileNotFoundError:
        return None
    return p.stdout.strip() if p.returncode==0 else None


def effective(args,c,cfg,choice):
    from .m7_3 import PEER, PROJECT, SOURCE

    p=c.pars
    keep=("hist","gamma","lam","buffer_steps","warmup_steps","utd","wm_window","wm_batch","wm_batches","pi_batch",
          "horizon","critic_epochs","critic_minibatches","action_noise","lr_decay_iters","no_compile","actor_lr",
          "critic_lr","lr","newton_substeps","control_dt","dt","kp","kd","physics","action_scale")
    fields={k:vars(p)[k] for k in keep if k in vars(p)}
    fields.update(source=str(SOURCE.relative_to(PEER)/"checkpoints/last.pt"),source_joint=6000,num_envs=c.sim.N,
        online_probability=1.,wm_dim=109,actor_obs_dim=c.task.obs_dim,goal_contract=c.task.goals.spec.contract(),
        hardware=torch.cuda.get_device_name(c.sim.device),dependencies=dependencies(),
        collected_transitions_per_update=cfg["utd_reference_envs"]/cfg["utd"],
        schedule={k:cfg[k] for k in ("seed","adaptation_iterations","joint_iterations","checkpoint_every",
                  "short_evaluation_every","long_evaluation_every","stage_boundaries","terrain_probabilities","release")},
        replay={"fields":sorted(c.replay.fields),"ref_schema":"67 结点及各结点版本","terrain_version":TERRAIN_VERSION},
        terrains=[{"terrain_id":i,"group":t[0],"degrees_xy":t[1:],"surface":s}
                  for i,(t,s) in enumerate(zip(TERRAINS,surfaces(),strict=True))],
        generator_commit=git_revision(PROJECT),supermimic_commit=git_revision(PEER),
        selected_smoke={k:choice[k] for k in ("transitions_per_s","gpu_used_mib","torch_peak_mib")},
        reference_candidates=[asdict(e) for e in c.ref.entries],
        normalizer={"legacy_dims":101,"fresh_dims":8,"stores":"各 checkpoint 的模型 state_dict"},
        periodic_checkpoint_keep=3)
    # 未跟踪的工作区仍可复现。只打包本轮入口和直接依赖，不保存缓存或数据。
    with tarfile.open(args.output/"training_source.tar.gz","w:gz") as tar:
        for pattern in ("m7_3.py","m73_*.py","m72_*.py","m313_reward.py","m313_reference.py","m313_support.py"):
            for f in sorted((PROJECT/"roban_motion").glob(pattern)):
                tar.add(f,arcname=str(f.relative_to(PROJECT)))
        for name in ("tools/run_m73_training.sh","configs/roban/m7/m7_3.json",
                     "supermimic/integration/m60_training.py","supermimic/integration/m60_task.py"):
            tar.add(PEER/name,arcname="MySupermimic/"+name)
    (args.output/"effective_config.json").write_text(json.dumps(fields,ensure_ascii=False,indent=2,default=str)+"\n")


def snapshot(c,progress,path):
    payload={name:getattr(c.learner,name).state_dict() for name in ("pi","wm","critic")}
    payload.update(optimizer={k:v.state_dict() for k,v in c.learner.optimizers.items()},
        progress=progress,batch=c.sim.N,terrain_version=c.ref.terrain_version,
        retention="500轮、阶段边界及历史最佳" if c.ref.terrain_version!=TERRAIN_VERSION else "最近三次及逐组最佳",
        rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(c.sim.device),
        reset_rng=c.sim.curriculum_state(),terrain_rng=c.sample.rng.get_state(),
        reset_counts=c.sample.resets.cpu())
    if c.ref.terrain_version!=TERRAIN_VERSION:
        payload["terrain_catalogue"]=c.ref.resume_catalogue()
    save_checkpoint(path,payload)


def restore(c,path,*,allow_batch_reduction=False):
    saved=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
    saved_batch=saved["batch"]
    compatible_batch=saved_batch==c.sim.N or (allow_batch_reduction and 0<c.sim.N<saved_batch)
    if not compatible_batch or saved["terrain_version"]!=c.ref.terrain_version:
        raise ValueError("断点的批次或地形版本与当前工程门禁不一致")
    if c.ref.terrain_version!=TERRAIN_VERSION and saved.get("terrain_catalogue")!=c.ref.resume_catalogue():
        raise ValueError("断点地形目录或外部足步顺序已变化")
    restore_models(c.learner,saved)
    torch.set_rng_state(saved["rng_cpu"])
    torch.cuda.set_rng_state(saved["rng_cuda"],c.sim.device)
    c.sim.restore_curriculum(saved["reset_rng"])
    c.sample.rng.set_state(saved["terrain_rng"])
    # Replay 与世界实例在恢复时重建。缩批只保留继续使用的环境复位计数。
    c.sample.resets.copy_(saved["reset_counts"][:c.sim.N])
    progress=saved["progress"]
    c.sample.set_stage(progress["stage"],wide=progress["wide"],dynamic=progress["dynamic"])
    c.sample.pr=c.sample.pr.new_tensor(progress["probabilities"])
    c.reset(c.ref.generator.envs)
    return progress


def select(rows,progress):
    groups={tag:[r for r in rows if r["terrain"] in kinds] for tag,kinds in
            {"flat":("flat",),"uphill":("up",),"downhill":("down",),"cross_slope":("left","right"),
             "terrain":("up","down","left","right"),"unified":GROUPS}.items()}
    chosen=[]
    for name,records in groups.items():
        value=score(records)
        if records and value>tuple(progress["best"].get(name,(-1.,))):
            progress["best"][name]=value
            chosen.append(name)
    return chosen


def advance(rows,p,cfg):
    def ok(records, *, flat=False):
        if not records:
            return False
        bounds=cfg["release"]
        survival,touchdown,foot,tilt=score(records)
        if flat:
            return survival>=bounds["flat_min_survival"] and touchdown>=bounds["flat_min_touchdown"]
        return (survival>=bounds["survival"] and touchdown>=bounds["touchdown"]
                and -foot<=bounds["foot_rmse_m"] and -tilt<=bounds["tilt_deg"])

    flat_ok=ok([r for r in rows if r["suite"]=="D0"],flat=True)
    if not flat_ok:
        return
    stage=p["stage"]
    suite="D1" if stage==1 else "D2"
    both=all(ok([r for r in rows if r["suite"]==suite and r["terrain"]==kind]) for kind in ("up","down"))
    if stage in (1,2) and p["joint"]>=cfg["stage_boundaries"][stage-1] and both:
        p["stage"]+=1
    elif stage==3 and both:
        cross=all(ok([r for r in rows if r["suite"]=="D3" and r["terrain"]==kind]) for kind in ("left","right"))
        p["wide"]|=cross
        p["dynamic"]=True
    if stage in (2,3) and p["stage"]==stage:
        recent=[r for r in rows if r["suite"]=="D2"]
        if recent:
            p["rollback"]=p["rollback"]+1 if score(recent)[0]<.50 else 0
            if p["rollback"]>=2 and stage==3:
                p.update(stage=2,wide=False,dynamic=False,rollback=0)


def metrics(c,p,result,before,seconds):
    control,old_counts,old_sample,old_sums=before
    groups=(c.counts-old_counts).cpu().tolist()
    samples=(c.learner.sample_counts-old_sample).cpu().tolist()
    total=sum(groups[1])
    rewards,foot,root=(c.metric_sums-old_sums).tolist()
    stage=c.sample.pr.tolist()
    row=dict(iteration=p["adaptation"]+p["joint"],adaptation=p["adaptation"],joint=p["joint"],stage=p["stage"],
        cross_wide=int(p["wide"]),slope_dynamic=int(p["dynamic"]),online_probability=1.,
        transitions=total,transitions_per_s=total/max(seconds,1e-6),
        invalid_replay=(c.steps-control)*c.sim.N-total,reference_failure=c.reference_failures,
        physics_failure=c.physics_failures,reward=rewards/max(total,1),foot_rmse_m=math.sqrt(foot/max(total,1)),
        root_rmse_m=math.sqrt(root/max(total,1)),actor_lr=c.learner.optimizers["pi"].param_groups[0]["lr"],
        wm_lr=c.learner.optimizers["wm"].param_groups[0]["lr"],
        **{k:float(result[k]) for k in ("wm_loss","v_loss","pi_loss","wm_gradnorm","critic_gradnorm","pi_gradnorm",
           "imag_rew","actor_imagined_return","actor_bootstrap","critic_target","online_sample_ratio")})
    for i,group in enumerate(c.ref.groups):
        vals=(groups[0][i],groups[1][i],groups[2][i]/max(groups[3][i],1),groups[3][i],groups[4][i],
              samples[0][i],samples[1][i],samples[2][i],samples[3][i],stage[i])
        row.update({f"{group}/{k}":v for k,v in zip(("reset","transition","episode_steps","ended","fall",
                   "wm_windows","wm_valid_steps","actor_starts","critic_starts","reset_probability"),vals,strict=True)})
    return row


def train(args,cfg,*,hooks=None,milestone=None,fixture_path=None,allow_batch_reduction=False):
    from .m7_3 import create, merge_results, verify_start

    if hooks is None:
        release_run,write_config,cycle_run,advance_run,select_run=release,effective,cycle,advance,select
        milestone=milestone or "M7.3"
    else:
        create,verify_start,release_run,write_config,cycle_run,advance_run,select_run=hooks
        milestone=milestone or "M7.4"

    output=args.output
    choice=release_run(output)
    batch=int(choice["batch"])
    fixture=torch.load(fixture_path or output/"wm_validation.pt",map_location="cpu",weights_only=True)
    extended = "contact_reward" in cfg
    if extended:
        fixture.pop("r", None)
    checkpoints=output/"checkpoints"
    last=checkpoints/"last.pt"
    if args.resume!=last.exists():
        raise ValueError("已有 last.pt 时使用 --resume；恢复前须存在 last.pt")
    progress=dict(adaptation=0,joint=0,stage=0,wide=False,dynamic=False,best={},rollback=0)
    with create(args,cfg,batch) as (c,ck,original,_):
        verify_start(c,ck,original)
        if args.resume:
            progress=restore(c,last,allow_batch_reduction=allow_batch_reduction)
            rewind(output/"train.csv","iteration",progress["adaptation"]+progress["joint"])
            rewind(output/"wm_validation.csv","iteration",progress["adaptation"]+progress["joint"])
            rewind(output/"evaluation.csv","iteration",progress["joint"])
        else:
            write_config(args,c,cfg,choice)
        c.sim.perturb_probability=.5
        print(f"正式 {milestone}: B{batch}，课程 {progress['stage']}，开始 128 步 Replay 预填",flush=True)
        for i in range(cfg["warmup_steps"]):
            c.step(actor=False,audit=i in (0,cfg["warmup_steps"]-1))
        if c.reference_failures or c.physics_failures:
            raise FloatingPointError("正式预填出现 Reference 或物理异常，请检查第一条故障快照")
        if args.resume and allow_batch_reduction:
            snapshot(c,progress,last)
            print(f"缩批断点已保存｜总 {progress['adaptation']+progress['joint']} 轮｜B{batch}",flush=True)
        # 预填和独立评估仍使用原检查；只在正式训练采集时隔离罕见的单环境故障。
        c.recover_single_nonfinite=True
        unit=cfg["utd_reference_envs"]/cfg["utd"]/batch
        recent_counts=c.counts[1].clone()
        fault_streak=0

        def run_panel(stage,adapt,sub,step):
            nonlocal recent_counts
            wm=wm_panel(c,fixture,step,extended=extended)
            merge_results(output/"wm_validation.csv",wm,("iteration","terrain","horizon"))
            finite=all(math.isfinite(float(v)) for r in wm for key,v in r.items() if key.endswith("_rmse"))
            sane=finite and all(r["root_position_rmse"]<.20 and r["foot_position_rmse"]<.20
                               and r["root_rotation_rmse"]<.5 for r in wm if r["horizon"]==16)
            if adapt and sub==cfg["adaptation_iterations"]:
                if not sane:
                    raise FloatingPointError("课程 0 固定集 16 步预测未通过，保留上一断点")
                progress["stage"]=1
            chosen=[]
            if not adapt:
                full=sub%cfg["long_evaluation_every"]==0
                rows=cycle_run(c,sub,full=full)
                merge_results(output/"evaluation.csv",rows,("iteration","case","seed"))
                if full:
                    chosen=select_run(rows,progress)
                if sane:
                    advance_run(rows,progress,cfg)
            pending_counts=progress.pop("evaluation_pending",None)
            c.sample.set_stage(progress["stage"],wide=progress["wide"],dynamic=progress["dynamic"])
            if progress["stage"]==stage:
                counts=c.counts[1]-recent_counts if pending_counts is None else c.counts[1].new_tensor(pending_counts)
                c.sample.rebalance(counts)
            recent_counts=c.counts[1].clone()
            return chosen

        def commit(stage,step,chosen):
            progress["probabilities"]=c.sample.pr.tolist()
            snapshot(c,progress,last)
            if step==1:
                check=torch.load(last,map_location="cpu",mmap=True,weights_only=True)
                assert check["progress"]["adaptation"]==1 and check["batch"]==batch
                print(f"正式训练已完成首次 WM/Critic 更新；可恢复断点：{last}",flush=True)
            if step%cfg["checkpoint_every"]==0:
                link_checkpoint(last,checkpoints/f"iter_{step:05d}.pt")
                periodic=sorted(checkpoints.glob("iter_*.pt"))
                if hooks is not None:
                    # 只滚动非 500 轮整点；阶段边界和历史最佳还保留专名或整点链接。
                    periodic=[path for path in periodic if int(path.stem.split("_")[-1])%500]
                for stale in periodic[:-3]:
                    stale.unlink()
            if hooks is not None and progress["stage"]!=stage:
                link_checkpoint(last,checkpoints/f"stage_{progress['stage']}_at_{step:05d}.pt")
            joint=progress["joint"]
            if extended and joint and joint%cfg["long_evaluation_every"]==0:
                # M7.6 的适应轮数不是 500 的整数倍，按实际联合轮次保留整点权重。
                link_checkpoint(last,checkpoints/f"joint_{joint:05d}.pt")
            for name in chosen:
                link_checkpoint(last,checkpoints/f"best_{name}.pt")

        # 评估失败时续完同一轮的门禁，再允许采集下一批训练数据。
        if "evaluation_pending" in progress:
            stage,sub=progress["stage"],progress["joint"]
            step=progress["adaptation"]+sub
            print(f"从第 {step} 轮断点补跑 J{sub} 周期评估",flush=True)
            commit(stage,step,run_panel(stage,False,sub,step))

        while progress["joint"]<cfg["joint_iterations"] and not progress.get("stop_training"):
            stage=progress["stage"]
            adapt=progress["adaptation"]<cfg["adaptation_iterations"]
            k=progress["adaptation"]+progress["joint"]
            t=perf_counter()
            before=(c.steps,c.counts.clone(),c.learner.sample_counts.clone(),c.metric_sums.clone())
            if extended:
                contact_before = c.contact_totals()
            c.learner.learning_rate(progress["joint"])
            for _ in range(round((k+1)*unit)-round(k*unit)):
                c.step(actor=not adapt,audit=k%250==0)
            result=c.learner.update(c.replay,c.snapshots,c.timing,actor=not adapt)
            progress["adaptation" if adapt else "joint"]+=1
            sub=progress["adaptation" if adapt else "joint"]
            rec=metrics(c,progress,result,before,perf_counter()-t)
            if extended:
                rec.update(c.contact_metrics(contact_before,rec["transitions"]))
            append(output/"train.csv",rec)
            fault_streak=fault_streak+1 if rec["invalid_replay"] else 0
            if fault_streak>=3 or rec["invalid_replay"]>max(4,rec["transitions"]*.02):
                raise FloatingPointError("连续或成批无效 Transition，保留上次健康断点")
            if k==0 or (k+1)%25==0:
                pool = c.snapshots
                usage = f"｜快照 {pool.capacity-pool.available}/{pool.capacity}" if hooks is not None else ""
                print(f"迭代 {k+1}｜课程 {stage}｜WM {rec['wm_loss']:.4f}｜Critic {rec['v_loss']:.4f}"
                      f"｜有效 Transition {rec['transitions']}｜异常 {rec['invalid_replay']}{usage}",flush=True)
            panel = (adapt and sub in (100,250,cfg["adaptation_iterations"])) or (
                not adapt and sub%cfg["short_evaluation_every"]==0)
            protect_eval=hooks is not None and panel and not adapt
            if protect_eval:
                # 保存本轮更新和采样计数，便于独立评估中断后原地恢复。
                progress["evaluation_pending"]=(c.counts[1]-recent_counts).tolist()
                progress["probabilities"]=c.sample.pr.tolist()
                snapshot(c,progress,last)
            chosen=run_panel(stage,adapt,sub,k+1) if panel else []
            if k==0 or (k+1)%cfg["checkpoint_every"]==0 or chosen or progress["stage"]!=stage or protect_eval:
                commit(stage,k+1,chosen)
