"""M8.1：冻结单帧消融、完整参考验收及实际发布基准。"""

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .m3_11 import PROJECT, check_cuda, sync
from .m311_kinematics import qinv, qlog, qmul
from .m311_solver import ContinuousTerrainTarget
from .m3141_validation import write_csv
from .m71_experiments import make_generator
from .m77_terrain import TreadTerrain
from .m80_single import configurations
from .m80_trials import FAIL, VIDEO, artifact, panel, robot_solver, run_reference, write_summary
from .m8_0 import load
from .m81_ik import A, B, MODES, FallbackIK, FloatingSettings, generator_type


DIRECTORIES = {
    "solver_comparison.csv": "single_frame",
    "level_distribution.csv": "single_frame",
    "continuity_comparison.csv": "reference_validation",
    "reference_video_tracks.npz": "reference_validation",
    "feasible_domain_comparison.csv": "feasible_domain",
    "failure_breakdown.csv": "feasible_domain",
    "online_benchmark.csv": "online_benchmark",
    "endurance.csv": "endurance",
    "newton_smoke.csv": "newton_smoke",
}


def make(cpu, trials, device, mode, cfg, *, capture_nominal=False):
    cases = [t.case for t in trials]
    return make_generator(cpu, cases, device, ids=torch.arange(len(cases), device=device),
                          terrain=TreadTerrain.from_cases(cases),
                          generator_type=generator_type(mode,cfg,expanded=True,capture_nominal=capture_nominal))


def frozen_inputs(cpu, trials, device, cfg, history):
    old = [r for r in load(history/"solver_comparison.csv") if r["solver"]==A and r["panel"]=="final"]
    assert len(old)==147 and len({(r["case"],r["tick"]) for r in old})==147
    names = {r["case"] for r in old if r["case"] in {t.case.name for t in trials}}
    selected = [t for t in trials if t.case.name in names]
    lane = {t.case.name:i for i,t in enumerate(selected)}
    expected = {i:{int(r["tick"]):int(r["a_difficulty"]) for r in old if r["case"]==t.case.name}
                for i,t in enumerate(selected)}
    nominals={}
    _,_,snap=run_reference(cpu,selected,device,A,cfg,sample=True,
                          factory=partial(make,capture_nominal=True),identities=expected,nominals=nominals)
    g=make(cpu,selected,device,A,cfg)
    fk=g.fk
    _,r,q=configurations(fk,g.solver.chains)
    q[:,fk.translate[2]]+=.45
    poses=fk.configuration(q)
    age=fk.index([1])
    active=age>0
    synthetic={}
    for i,name in enumerate(("neutral","turning_pose","long_stride_pose","near_extension")):
        j=slice(i,i+1)
        goal=q[j].clone()
        goal[:,fk.translate[0]]+=.006
        xyz=goal[:,fk.translate]
        target=ContinuousTerrainTarget(poses.foot_position[j],poses.foot_orientation[j],xyz,r[j],goal,q[j]*0,q[j]*0,
               active[:,None].expand(1,2),active,g.envs[:1],torch.stack((xyz-.015,xyz+.015),-1))
        synthetic[name]=(xyz,(q[j],target,q[j],q[j],age,active),{})
    probes=[]
    for row in old:
        case,tick=row["case"],int(row["tick"])
        if case in lane:
            k=lane[case]
            _,args,kw=snap[k][tick]
            blob=(nominals[k,tick],args,kw)
        else:
            blob=synthetic[case]
        probes.append((row,*blob))
    return g,probes


def time_call(device, function):
    sync(device)
    t=perf_counter()
    out=function()
    sync(device)
    return out,1000*(perf_counter()-t)


def single(args,cpu,trials,cfg):
    g,probes=frozen_inputs(cpu,trials,args.device,cfg,args.m80)
    g.solver.solve_batch(*probes[0][2],**probes[0][3])
    records=[]
    settings=FloatingSettings(**cfg["floating"])
    for name,warm in ((A,None),(B,"history"),("diagnostic_m80_seed","m80"),("diagnostic_phase","phase")):
        solver=g.solver if warm is None else FallbackIK(g.solver,settings,warm=warm)
        for old,nominal,inputs,kw in probes:
            guess,target,prev,older,age,active=inputs
            level1, l1_ms=time_call(args.device,lambda:solver.fixed_with_retry(
                guess,target,prev,older,age,active,kw.get("previous_sole"),kw.get("previous_contacts")))
            fixed=bool(level1[2][1][0])
            if name.startswith("diagnostic") and fixed:
                continue
            stage_ms=""
            if warm is not None:
                solver.nominal_root=nominal
                if not fixed:
                    local=replace(target, root=nominal)
                    _,stage_ms=time_call(args.device,lambda:solver.null.solve_batch(prev,local,prev,older,age,active,**kw))
            out,ms=time_call(args.device,lambda:solver.solve_batch(*inputs,**kw))
            level=int(out.solver_level[0])
            delta=1000*float(out.foot_position_error[0])-float(old["foot_mm"])
            agrees=int(level==int(old["level"]) and int(out.success[0])==int(old["passed"])
                       and abs(delta)<2e-5) if name==A else ""
            if name==B and fixed:
                # 正常行成品与原固定根输出逐值一致。
                torch.testing.assert_close(out.q,level1[0],atol=0,rtol=0)
            records.append(dict(solver=name,case=old["case"],tick=old["tick"],support=old["support"],
                historical_level=old["level"],level=level,passed=int(out.success[0]),fixed_success=int(fixed),
                history_agrees=agrees,history_foot_delta_mm=delta if name==A else "",
                null_called=int(warm is not None and level==2),sqp_called=int(out.fallback_mask[0]),
                failure=FAIL.get(int(out.failure[0]),str(int(out.failure[0]))),
                iterations=int(out.iterations[0]),foot_mm=1000*float(out.foot_position_error[0]),
                foot_rad=float(out.foot_orientation_error[0]),fixed_candidate_mm=1000*float(level1[2][2][0]),
                fixed_candidate_rad=float(level1[2][3][0]),drift_mm=1000*float(out.support_drift[0]),
                root_nominal_mm=1000*float((out.root_position-nominal).norm()),
                root_fixed_mm=1000*float((out.root_position-target.root).norm()),
                root_rad=float(qlog(qmul(out.root_orientation,qinv(target.root_q))).norm()),
                solve_ms=ms,fixed_ms=l1_ms,null_ms=stage_ms))
        write_csv(artifact(args.output,"solver_comparison.csv",DIRECTORIES),records)
        subset=[r for r in records if r["solver"]==name]
        print(f"{name}：{sum(r['passed'] for r in subset)}/{len(subset)} 单帧通过",flush=True)


def selection(args,cfg):
    refs=load(artifact(args.output,"feasible_domain_comparison.csv",DIRECTORIES))
    baseline={r["case"] for r in refs if r["solver"]==A and r["passed"]=="1"}
    candidates={r["case"] for r in refs if r["solver"]==B and r["passed"]=="1"}
    target=cfg["selection"]
    stairs=sum(r["solver"]==B and r["passed"]=="1" and r["historical"]=="M7.7" for r in refs)
    valid=len(baseline)==167 and len(baseline & candidates)/len(baseline)>=target["min_preserved_fraction"]
    perf=load(artifact(args.output,"online_benchmark.csv",DIRECTORIES))
    endurance=load(artifact(args.output,"endurance.csv",DIRECTORIES))
    newton=load(artifact(args.output,"newton_smoke.csv",DIRECTORIES))
    coverage=valid and stairs>=target["stairs_target"]
    errors=("failures","window_missing","underflow","invalid","prefix_errors","snapshot_errors",
            "version_errors","submission_errors","phase_errors")
    stable=any(r["solver"]==B and int(r["steps"])>=1000 and r.get("consumed")==r.get("expected")
               and not any(int(r.get(k) or 0) for k in errors) for r in endurance)
    smoke=[r for r in newton if r["solver"]==B]
    connected=len(smoke)>=6 and all(r["status"]=="EXECUTED" and r.get("termination")=="time_limit" for r in smoke)
    ratios={}
    for size in (1,32,128,256,512):
        paired=[[r for r in perf if r["solver"]==mode and int(r["batch"])==size and r["kind"]=="steady"
                 and r.get("fps")] for mode in MODES]
        if all(len(rows)==3 for rows in paired):
            ratios[str(size)]={metric:round(float(np.median([float(r[metric]) for r in paired[1]]) /
                       np.median([float(r[metric]) for r in paired[0]])),4)
                  for metric in ("fps","p95_ms","p99_ms") if all(r.get(metric) for rows in paired for r in rows)}
    performance=any((r["fps"]>=target["speed_target_ratio"]) or
                    (r.get("p95_ms",1.)<=.80 and r.get("p99_ms",1.)<=.80) for r in ratios.values())
    recommend=bool(coverage and stable and connected and performance)
    # 只记录推荐结论，配置不会在实验过程中自动改默认。
    data=dict(default=A,recommend_merge=recommend,eligible_for_endurance=[B] if coverage and stable else [],
              A_passed=len(baseline),B_passed=len(candidates),B_preserved=len(baseline & candidates),
              B_stairs_passed=stairs,online_rows=len(perf),endurance_rows=len(endurance),newton_rows=len(newton),
              gates=target,coverage_pass=coverage,endurance_pass=stable,newton_pass=connected,
              performance_pass=performance,online_B_over_A=ratios,
              reason="覆盖率或连续楼梯未达标" if not coverage else "检查耐久、接入及性能门槛")
    (args.output/"selection.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    return data


def level_summary(output):
    rows=[]
    for r in load(artifact(output,"feasible_domain_comparison.csv",DIRECTORIES)):
        rows.append(dict(domain="reference_lookahead",solver=r["solver"],case=r["case"],batch="",repeat="",
                        attempted=r["attempted"],fixed_success=r["fixed_success"],
                        level2_success=r["level2_success"],null_called=r["null_called"],
                        sqp_called=r["sqp_called"],published=r["published"]))
    for fname in ("online_benchmark.csv","endurance.csv"):
        for r in load(artifact(output,fname,DIRECTORIES)):
            if r["kind"]=="profile" or not r.get("hybrid_attempted"):
                continue
            rows.append(dict(domain=r["kind"],solver=r["solver"],case="",batch=r["batch"],repeat=r["repeat"],
                             attempted=r["hybrid_attempted"],fixed_success=r["level1"],level2_success=r["level2"],
                             null_called=r.get("null_called") or "0",sqp_called=r["level3_called"],published=r["published_nodes"]))
    for r in rows:
        r["level1_failed"]=int(r["attempted"])-int(r["fixed_success"])
        r["null_failed"]=int(r["null_called"])-int(r["level2_success"]) if r["solver"]==B else 0
    if rows:
        write_csv(artifact(output,"level_distribution.csv",DIRECTORIES),rows)


def reference(args,cpu,trials,cfg):
    out=args.output
    csv_path=artifact(out,"feasible_domain_comparison.csv",DIRECTORIES)
    archive=artifact(out,"reference_video_tracks.npz",DIRECTORIES)
    data=load(csv_path)
    tracks={}
    if archive.is_file():
        with np.load(archive) as z:
            tracks={k:z[k] for k in z.files}
    historical={r["case"]:r for r in load(args.m80/"feasible_domain_comparison.csv") if r["solver"]==A}
    for mode in args.solver or MODES:
        existing={r["case"] for r in data if r["solver"]==mode}
        for k in range(0,len(trials),args.batch):
            chunk=trials[k:k+args.batch]
            print(f"{mode}｜开始 {k+1}–{k+len(chunk)}/{len(trials)}",flush=True)
            if all(t.case.name in existing and (t.case.name not in VIDEO or
                   f"{mode}/{t.case.name}/time" in tracks) for t in chunk):
                continue
            result,motion,_=run_reference(cpu,chunk,args.device,mode,cfg,wanted=VIDEO,factory=make,levels=True)
            for row in result:
                if mode==A:
                    old=historical[row["case"]]
                    assert all(str(row[key])==old[key] for key in ("passed","consumed","failure","first_bad_tick")), row
            names={r["case"] for r in result}
            data=[r for r in data if r["solver"]!=mode or r["case"] not in names]+result
            tracks.update({f"{mode}/{case}/{k}":v for case,d in motion.items() for k,v in d.items()})
            temp=archive.with_suffix(".tmp.npz")
            np.savez_compressed(temp,**tracks)
            temp.replace(archive)
            write_summary(out,data,DIRECTORIES)
            level_summary(out)
            print(f"{mode}｜{min(k+len(chunk),len(trials))}/{len(trials)}，本批通过 {sum(r['passed'] for r in result)}/{len(result)}",flush=True)
            gc.collect()
    selection(args,cfg)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("single","reference","benchmark","endurance","render","figures","newton","summary"))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output",type=Path,default=PROJECT/"outputs/m8_1")
    p.add_argument("--m80",type=Path,default=PROJECT/"outputs/m8_0")
    p.add_argument("--asset-root",type=Path,default=os.getenv("M80_ROBAN_ASSETS"))
    p.add_argument("--m64",type=Path,default=PROJECT.parent.parent/"MySupermimic/outputs/m6_4/preflight.json")
    p.add_argument("--config",type=Path,default=PROJECT/"configs/roban/m8_1.json")
    p.add_argument("--solver",nargs="+",choices=MODES)
    p.add_argument("--case",nargs="+")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--steps",type=int)
    p.add_argument("--batches",nargs="+",type=int,default=(1,32,128,256,512))
    args=p.parse_args()
    args.directories=DIRECTORIES
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(args.config.read_text())
    if cfg["solver"] not in MODES or cfg["floating"]["iterations"]!=6:
        p.error("配置须选择 A/B，且浮基迭代上限固定为 6")
    if args.stage=="summary":
        level_summary(args.output)
        return selection(args,cfg)
    if args.stage not in ("render","figures"):
        check_cuda(args.device)
    cpu=robot_solver(args.asset_root)
    if args.stage=="newton":
        from .m81_media import newton
        newton(args,cfg)
        return selection(args,cfg)
    trials=panel(cpu,args.m64)
    if args.case:
        trials=[t for t in trials if t.case.name in args.case]
        if {t.case.name for t in trials}!=set(args.case):
            p.error("冻结目录缺少选定场景")
    if args.stage=="single":
        return single(args,cpu,trials,cfg)
    if args.stage=="reference":
        artifact(args.output,"reference_video_tracks.npz",DIRECTORIES).parent.mkdir(exist_ok=True)
        return reference(args,cpu,trials,cfg)
    if args.stage in ("benchmark","endurance"):
        from .m80_benchmark import execute
        execute(args,cpu,trials,cfg,selection,factory=make,modes=MODES,screen_all=True)
        return level_summary(args.output)
    from .m81_media import render,figures
    return render(args,cpu,trials) if args.stage=="render" else figures(args)


if __name__=="__main__":
    main()
