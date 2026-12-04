"""M7.2 冻结对照、真实 Root 验收、性能和长时生成入口。"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .m3_11 import PROJECT, check_cuda, setup, sync
from .m3_4 import _atomic_npz
from .m311_replay import capture_reference
from .m311_solver import DT
from .m3141_validation import write_csv
from .m71_experiments import (_commands, _plans, benchmark, cases, generate, make_generator,
                              replace_second_touchdown, root_failure_kind, submit_available, validate_reference)
from .m71_online import TerrainMotionGenerator
from .m72_online import RefinedTerrainGenerator


BASELINE = PROJECT/"outputs/m7_1/references.npz"
DYNAMICS_CASES = frozenset(("flat", "uphill_5", "downhill_5", "uphill_15", "downhill_15",
                            "cross_slope", "step_up_03", "step_down_03", "stairs_up_05"))


def load_bundle(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(name+"/")} for name in z["names"]}


def _signals(data):
    z, joint = data["root_position"][:, 2], data["joint_position"]
    return {key: np.abs(np.diff(values, n=order, axis=0))/DT**order for key, values, order in (
        ("root_v", z, 1), ("root_a", z, 2), ("joint_v", joint, 1), ("joint_a", joint, 2), ("joint_jerk", joint, 3))}


def _stats(s):
    return [float(x) for x in (np.sqrt(np.mean(s*s)), *np.percentile(s, [95, 99]), np.max(s))]


def motion_rows(name, version, data, paired):
    for label, signal in _signals(data).items():
        if signal.size:
            n = paired-(len(data["time"])-len(signal))
            common = signal[:max(0, n)]
            row = dict(case=name, version=version, signal=label, frames=len(data["time"]))
            row.update(zip(("rms", "p95", "p99", "peak"), _stats(signal), strict=True))
            if common.size:
                row.update(zip(("paired_rms", "paired_p95", "paired_p99", "paired_peak"),
                               _stats(common), strict=True))
            yield row


def peak_rows(robot, tracks):
    for case, data in tracks.items():
        for key, order in (("root_v", 1), ("root_a", 2), ("joint_a", 2), ("joint_jerk", 3)):
            signal = _signals(data)[key]
            i = np.unravel_index(signal.argmax(), signal.shape)
            tick = i[0]+order
            j = i[-1] if len(i) > 1 else int(np.abs(data["joint_velocity"][tick]/robot.velocity_limits).argmax())
            before = data["joint_position"][max(0, tick-3):tick+1, j]
            box = np.abs(data["joint_velocity"][max(0,tick-2):tick+1])/robot.velocity_limits
            actual = data["root_position"][max(0,tick-2):tick+1]
            guide = data["root_guide"][max(0,tick-2):tick+1]
            yield dict(case=case, signal=key, tick=tick, peak=signal[i],
                       contacts=" ".join("".join(s for s,b in zip("LR", row) if b) for row in
                                         data["contact"][max(0,tick-2):tick+1]),
                       layers=" ".join(str(x) for x in data["level"][max(0,tick-2):tick+1]),
                       root_actual_z=json.dumps(actual[:, 2].tolist()), root_guide_z=json.dumps(guide[:, 2].tolist()),
                       correction_x_m=actual[-1,0]-guide[-1,0], correction_y_m=actual[-1,1]-guide[-1,1],
                       correction_z_m=actual[-1,2]-guide[-1,2], speed_box_fraction=box.max(),
                       joint=robot.joint_names[j], joint_sequence=json.dumps(before.tolist()),
                       prior_step_delta=before[-2]-before[-3] if len(before)>2 else 0.)


def slope_probe(robot, source):
    import mujoco
    from .dynamics_model import RobanDynamics
    from .m71_experiments import make_reference, terrain_model

    selection = next(c for c in cases() if c.name == "uphill_15")
    model = terrain_model(robot, selection.surface, selection.levels)
    data = mujoco.MjData(model)
    data.qpos[:] = RobanDynamics(robot).reference_qpos(make_reference(robot, source))[145]
    mujoco.mj_forward(model, data)
    floor = model.geom("floor").id
    normal = data.geom_xmat[floor].reshape(3, 3)[:, 2]
    origin = data.geom_xpos[floor]
    count = sum(floor in (x.geom1, x.geom2) and x.dist < -.001 for x in data.contact)
    for i in np.flatnonzero((model.geom_bodyid != 0) & (model.geom_contype != 0)):
        observed = mujoco.mj_geomDistance(model, data, int(i), floor, .1, None)
        if observed >= -.001:
            continue
        local = data.geom_xmat[i].reshape(3, 3).T @ normal
        size = model.geom_size[i]
        ty = model.geom_type[i]
        radius = {2:size[0], 3:size[0]+size[1]*abs(local[2]),
                  5:size[0]*np.linalg.norm(local[:2])+size[1]*abs(local[2]),
                  6:size@abs(local)}[ty]
        gap = (data.geom_xpos[i]-origin) @ normal-radius
        yield dict(case="uphill_15", signal="native_mujoco_distance", tick=145,
                   collision_geom=int(i), raw_mm=observed*1e3, analytic_mm=gap*1e3,
                   negative_physical_contacts=count)


def validate(cpu, selected, device, output):
    source = load_bundle(BASELINE)
    g, trajectories, rejected = generate(cpu, selected, device, generator_type=RefinedTerrainGenerator)
    failures = {f.environment: f for f in g.failures()}
    rows, stats, valid = [], [], {}
    for i, c in enumerate(selected):
        d = trajectories.get(c.name)
        end = min(len(d["time"]), c.end+1) if d else 0
        if d:
            d = {k: (v[:end] if k not in ("surface", "limits") else v) for k, v in d.items()}
        stats.extend(motion_rows(c.name, "M7.1", source[c.name], end))
        fault = failures.get(i)
        row = dict(case=c.name, expected=c.end+1, nodes=end, consumed=int(g.ring.head[i]),
                   reason=fault.reason.name if fault else "",
                   tick=fault.tick if fault else "", stage_code=fault.detail if fault else "",
                   root_diagnostic=root_failure_kind(g, i), submission=rejected.get(i, ""),
                   complete=int(end==c.end+1 and i not in rejected and int(g.ring.head[i])==c.end))
        if end > 1:
            row.update(validate_reference(cpu.tasks.robot, d, c, actual_root=True,
                                          dynamics=bool(row["complete"]) and c.name in DYNAMICS_CASES))
            stats.extend(motion_rows(c.name, "M7.2", d, end))
            if row["kinematics"] and row["complete"]:
                valid[c.name] = d
        rows.append(row)
        print({k: row[k] for k in ("case", "nodes", "complete", "reason", "tick", "root_diagnostic")}, flush=True)
    write_csv(output/"validation.csv", rows)
    write_csv(output/"continuity.csv", stats)
    if valid:
        _atomic_npz(output/"references.npz", lambda p: np.savez_compressed(p, names=np.asarray(list(valid)),
            joint_names=np.asarray(cpu.tasks.robot.joint_names), sample_rate_hz=50., frame="world_Z_up_m",
            quaternion_order="wxyz", **{f"{name}/{k}": v for name,d in valid.items() for k,v in d.items()}))


def profile(cpu, device, output):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.device(device).type=="cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    rows = []
    selection = [next(c for c in cases() if c.name=="uphill_5")]
    for tag, kind in (("M7.1", TerrainMotionGenerator), ("M7.2", RefinedTerrainGenerator)):
        g = make_generator(cpu, selection, device, generator_type=kind)
        g.reset(g.envs, gait_commands=_commands(g, selection))
        ready = g.ensure_future()
        g.step_training(ready, refill=False)
        sync(device)
        with torch.profiler.profile(activities=activities) as prof:
            for _ in range(27):
                ready = g.ensure_future()
                g.step_training(ready, refill=False)
        selected = ("terrain.", "m312.", "m3141.", "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaLaunchKernel",
                    "aten::nonzero", "aten::item")
        for event in prof.key_averages():
            if event.key.startswith(selected):
                rows.append(dict(version=tag, op=event.key, calls=event.count,
                                 cpu_ms=event.cpu_time_total/1000, self_cpu_ms=event.self_cpu_time_total/1000,
                                 device_ms=getattr(event,"device_time_total",0)/1000))
    write_csv(output/"profile.csv", rows)


def endurance(cpu, device, output, *, steps=10000, batches=(1,512)):
    catalog = {c.name:c for c in cases()}
    rows = []
    for batch in batches:
        target = 6000 if batch==1 else steps
        modes = ("uphill_5", "downhill_5", "cross_slope", "step_up_03", "step_down_03")
        selected = [catalog["uphill_5"]] if batch==1 else [catalog[modes[i%len(modes)]] for i in range(batch)]
        g = make_generator(cpu, selected, device, ids=torch.arange(batch,device=device) % len(modes),
                           generator_type=RefinedTerrainGenerator)
        g.diagnose_height = True
        cmd = _commands(g, selected)
        g.reset(g.envs, gait_commands=cmd)
        plans, mask, _ = _plans(g, selected)
        external = g.fk.index([i for i,c in enumerate(selected) if c.aims])
        internal = g.fk.index([i for i,c in enumerate(selected) if not c.aims])
        if len(external):
            assert submit_available(g, external, plans, mask).accepted.all()
        ready = g.ensure_future()
        snapshot = capture_reference(g) if bool(ready.all()) else None
        copied = None if snapshot is None else tuple(x.clone() for x in (*snapshot[:3], *snapshot.values))
        phase = g.ring.frames.read(g.envs, g.ring.head).phase_unwrapped
        scores = g.envs.new_zeros(3)
        reset_count = requests = replacements = snapshots = versions = 0
        start = perf_counter()
        first_error = None
        completed = 0
        for control in range(target):
            if batch>1 and control>=97 and control%17==12:
                ids = g.envs[(g.envs+control).remainder(11)==0]
                g.reset(ids, gait_commands=cmd[ids])
                changed = ids[torch.isin(ids, external)]
                if len(changed):
                    ans = submit_available(g, changed, plans, mask)
                    if not bool(ans.accepted.all()):
                        first_error = dict(control=control, environment=int(changed[(~ans.accepted).nonzero()[0,0]]),
                                           reason="submission", detail=int(ans.issue.max()))
                        break
                    requests += len(changed)
                phase[ids] = 0
                reset_count += len(ids)
            if batch>1:
                changed = external[g.ring.head[external]==5]
                if len(changed):
                    answer = replace_second_touchdown(g, changed, plans)
                    if not bool(answer.accepted.all()):
                        i = (~answer.accepted).nonzero()[0,0]
                        first_error = dict(control=control,environment=int(changed[i]),reason="suffix_replacement",
                                           detail=int(answer.issue[i]))
                        break
                    replacements += len(changed)
            if batch>1 and control%41==6:
                # 先检验在低难度坡域改步长，再检查新的发布版本。
                ids = internal[(internal+control).remainder(13)==0]
                command = cmd[ids].clone()
                command[:, 0] = .15 if (control//41)%2==0 else .16
                g.set_commands(ids, command)
                requests += len(ids)
            ready = g.ensure_future()
            if not bool(ready.all()):
                error = g.failures()
                first_error = dict(control=control, **(error[0]._asdict() if error else {"reason":"missing_window"}))
                if error:
                    first_error["reason"] = error[0].reason.name
                else:
                    first_error["environment"] = int((~ready).nonzero()[0,0])
                scores[1] += (~ready).sum()
                # 只记录本轮仍被真实消费的帧。
                g.step_training(ready, refill=False)
                scores[0] += ready.sum()
                completed = control+1
                break
            if control%43==0:
                snap = capture_reference(g)
                snapshots += 1
                versions += int((snap.versions.diff(dim=-1)<0).any(-1).sum())
            g.step_training(ready, refill=False)
            current = g.ring.frames.read(g.envs, g.ring.head).phase_unwrapped
            scores += torch.stack((ready.sum(), (~ready).sum(), (current < phase-1e-10).sum()))
            phase = current
            completed = control+1
            if completed%1000==0:
                print(f"B{batch} 在线 {completed}/{target}", flush=True)
                progress = dict(batch=batch, target=target, steps=completed, complete=0,
                                consumed=int(scores[0]), missing=int(scores[1]), seconds=perf_counter()-start,
                                resets=reset_count,requests=requests,replacements=replacements,snapshots=snapshots)
                write_csv(output/"endurance.csv", [*rows,progress])
        sync(device)
        consumed, missing, phase_error = scores.tolist()
        frozen = int(snapshot is not None and all(torch.equal(a,b) for a,b in zip(
            copied, (*snapshot[:3], *snapshot.values),strict=True)))
        row = dict(batch=batch,target=target,steps=completed,complete=int(completed==target and not first_error),
                   consumed=consumed,missing=missing,seconds=perf_counter()-start,phase_errors=phase_error,
                   version_errors=versions,resets=reset_count,requests=requests,snapshots=snapshots,
                   replacements=replacements,frozen_snapshot=frozen)
        if first_error:
            row.update({f"first_{k}":v for k,v in first_error.items()})
            env = first_error.get("environment")
            if env is not None:
                i = torch.tensor([env],device=device)
                tail = g.ring.tail[i]
                h = g.trajectory.read(i,(tail[:,None]+g.history_offsets[-3:]).clamp_min(0)).solution
                row.update(first_case=selected[env].name, first_command=json.dumps(g.request[env].tolist()),
                           first_height_diagnostic=root_failure_kind(g, env),
                           first_root_history=json.dumps(h[0,:,g.fk.translate].tolist()),
                           first_joint_history=json.dumps(h[0,:,g.fk.motor].tolist()))
        rows.append(row)
        write_csv(output/"endurance.csv",rows)
        print(row,flush=True)
        del g


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("test","diagnose","refine","validate","profile","benchmark","endurance","render"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output",type=Path,default=PROJECT/"outputs/m7_2")
    parser.add_argument("--case",nargs="+")
    parser.add_argument("--steps",type=int,default=None)
    parser.add_argument("--batch",nargs="+",type=int)
    parser.add_argument("--variant",choices=("both","m71","m72"),default="both")
    args=parser.parse_args()
    if torch.device(args.device).type=="cuda":
        check_cuda(args.device)
    torch.set_num_threads(1)
    if args.task=="test":
        import os,pytest
        os.environ["ROBAN_M72_TEST_DEVICE"]=args.device
        raise SystemExit(pytest.main([str(PROJECT/"tests/test_m72.py")]))
    if args.output.resolve().is_relative_to(BASELINE.parent.resolve()):
        parser.error("M7.1 归档只作为基线读取")
    args.output.mkdir(parents=True,exist_ok=True)
    cpu=setup()[2]
    selected=tuple(c for c in cases() if not args.case or c.name in args.case)
    if args.task=="diagnose":
        tracks=load_bundle(BASELINE)
        write_csv(args.output/"peaks.csv",[*peak_rows(cpu.tasks.robot,tracks),
                                          *slope_probe(cpu.tasks.robot,tracks["uphill_15"])])
    if args.task in ("validate","refine"):
        validate(cpu,selected,args.device,args.output)
    if args.task=="profile":
        profile(cpu,args.device,args.output)
    if args.task=="benchmark":
        path=args.output/"benchmark.csv"
        batches=args.batch or ((1,32,128,256,512) if torch.device(args.device).type=="cuda" else (1,32))
        rows={}
        if path.is_file():
            with path.open() as stream:
                rows={(r["version"],int(r["batch"]),r["device"]):r for r in csv.DictReader(stream)}
        for name,cls,key in (("M7.1",TerrainMotionGenerator,"m71"),("M7.2",RefinedTerrainGenerator,"m72")):
            if args.variant not in ("both",key):
                continue
            for batch in batches:
                result,=benchmark(cpu,args.device,args.steps or 108,generator_type=cls,
                                  trace_timing=True,batches=(batch,))
                rows[name,batch,args.device]=dict(version=name,**result)
                write_csv(path,list(rows.values()))
    if args.task=="endurance":
        endurance(cpu,args.device,args.output,steps=args.steps or 10000,batches=args.batch or (1,512))
    if args.task=="render":
        from .m72_media import render
        render(cpu.tasks.robot,load_bundle(BASELINE),args.output)


if __name__=="__main__":
    main()
