"""M7.5 高程图条件训练入口。"""

from argparse import ArgumentParser, Namespace
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from supermimic.mdp import flatten_state, unflatten_state

from .m3_11 import PROJECT, setup
from .m313_support import PhaseTiming
from .m7_3 import memory_mib, source
from .m7_4 import OUT as BASE, Curriculum, advance, config as previous_config, periodic_evaluation, recipe, runtime, score, select, simulation
from .m7_4 import verify_start as verify_physics
from .m71_experiments import STAIR_TILE_HALF_LENGTH, STAIR_TILE_HALF_WIDTH
from .m72_bridge import merge_results
from .m73_assessment import _cycle_batch, wm_panel
from .m73_domain import TILE_HALF_LENGTH, TILE_HALF_WIDTH
from .m73_training import read_table, train
from .m74_evaluation import Evaluation, evaluate, evaluation_entries
from .m74_runtime import StairCollection, StairRuntime
from .m75_heightmap import LocalHeightMap
from .m75_learning import HeightLearner
from .m75_networks import HeightPolicy
from .terrain import AnalyticTerrain


OUT = PROJECT / "outputs/m7_5"
CANDIDATES = {2500: "best_best_unified.pt", 3500: "iter_04000.pt", 5000: "iter_05500.pt", 6000: "last.pt"}


def config():
    return previous_config() | json.loads((PROJECT / "configs/roban/m7/m7_5.json").read_text())


def historical(joint):
    ck = torch.load(BASE / "checkpoints" / CANDIDATES[joint], weights_only=True, map_location="cpu", mmap=True)
    progress = ck["progress"]
    if (progress["joint"], progress["adaptation"], ck["terrain_version"], ck["wm"]["net.0.weight"].shape[1]) != (
            joint, 500, 2, 109):
        raise ValueError(f"M7.4 J{joint} 权重轮次或网络维度不符")
    return ck


def paired(args, cfg):
    from supermimic.integration.m4_evaluation import read_only_pose
    from supermimic.integration.m451_perturb import apply_perturbation
    from supermimic.networks import Policy

    _, pars, motion, original = source(args.device, cfg)
    base_args = Namespace(device=args.device, output=BASE)
    batch = 32
    cpu, ref = runtime(base_args, batch, motion, original)
    frozen = evaluation_entries(ref, True)
    focus = {"D0_3", "D0_5", "D1_3", "D1_8"}
    cases = [(lane, i, replace(entry, seed=75103 if entry.perturb else 75101))
             for lane, (i, entry) in enumerate(frozen) if entry.name.startswith("D2") or entry.name in focus]
    assert len(cases) == batch
    entries = [(i, e) for _, i, e in cases]
    task = ref.task
    actor = Policy(task.obs_dim, task.goals.spec.dim, hist=pars.hist, obs_adapter=pars.obs_adapter).to(args.device).eval()
    with simulation(base_args, cfg, batch, pars, motion, original, cpu, ref) as (sim, expected, _):
        session = Namespace(ref=ref, sim=sim, task=task, pars=pars, learner=Namespace(pi=actor))
        for joint in CANDIDATES:
            actor.load_state_dict(historical(joint)["pi"])
            capture = Evaluation(session, entries, expected, [lane for lane, _, _ in cases])
            rows = _cycle_batch(session, joint, entries, apply_perturbation, read_only_pose, capture=capture)
            if any(row["termination"] in ("reference", "physics_guard") for row in rows):
                raise FloatingPointError(f"M7.4 J{joint} 配对评估出现参考或物理护栏异常")
            merge_results(args.output / "initialization.csv", rows, ("iteration", "case", "seed"))
            step = [r for r in rows if r["suite"] == "D2"]
            print(f"J{joint}｜{len(rows)} 项｜台阶严格完整 {sum(r['strict_complete'] for r in step)}/{len(step)}"
                  f"｜最大阶沿力 {max(r['edge_peak_n'] for r in step):.1f} N", flush=True)


def initialization(output):
    rows = read_table(output / "initialization.csv")
    panels = {j: [r for r in rows if int(r["iteration"]) == j] for j in CANDIDATES}
    if any(len(panel) != 32 for panel in panels.values()):
        raise ValueError("候选权重需要完整的新种子配对评估")
    keys=lambda panel:{(r["case"],r["seed"]) for r in panel}
    if len(keys(panels[2500]))!=32 or any(keys(panel)!=keys(panels[2500]) for panel in panels.values()):
        raise ValueError("候选权重的配对工况或种子不一致")

    def summary(panel):
        steps = [r for r in panel if r["suite"] == "D2"]
        healthy = sum(int(r["survived"]) for r in panel if r["suite"] != "D2")
        return (sum(int(r["survived"]) for r in steps), healthy,
                sum(int(r["strict_complete"]) for r in steps), mean(float(r["edge_peak_n"]) for r in steps),
                sum(int(r["swing_scrape"]) for r in steps))

    survival, original, complete, impact, scrapes = summary(panels[2500])
    options = {}
    for joint, panel in panels.items():
        a, b, c, d, e = summary(panel)
        if a >= survival and b >= original and c >= complete + 3 and d <= impact and e <= scrapes:
            options[joint] = (c, a, b, -d, -e)
    return max(options,key=options.get) if options else 2500


class HeightRuntime(StairRuntime):
    terrain_version = 3

    def resume_catalogue(self):
        return super().resume_catalogue(), self.heightmap.spec


def height_runtime(args, cfg, batch, motion, original, *, runtime_type=HeightRuntime):
    cpu = setup()[2]
    terrain, groups, entries, meta = recipe(BASE)
    ref = runtime_type(cpu, motion, original, batch, entries, args.device, terrain, groups, meta)
    query = ref.terrain.terrain
    p = query.parameters
    stair = p[:, 5] > 0
    # 平面碰撞盒倾斜后的水平投影，与台阶有限踏面共用有效性掩码。
    halves = p.new_tensor((TILE_HALF_LENGTH, TILE_HALF_WIDTH)) / (1 + p[:, 3:5].square()).sqrt()
    halves = torch.where(stair[:, None], p.new_tensor((STAIR_TILE_HALF_LENGTH, STAIR_TILE_HALF_WIDTH)), halves)
    bounded = AnalyticTerrain(p, levels=query.levels, bounds=torch.stack((-halves, halves), 1))
    ref.heightmap = LocalHeightMap(bounded, cfg["heightmap"])
    return cpu, ref


class HeightCollection(StairCollection):
    def policy_action(self, packed_state, terrain, history, goal):
        # 采集和 Replay 解码同一份 Root 四元数，阶沿上的格点不因表示往返而换面。
        height = self.ref.heightmap(*unflatten_state(packed_state)[:2],terrain)
        return self.learner.pi(history,goal,height,action_noise=self.pars.action_noise)


@contextmanager
def create(args, cfg, batch, *, smoke=False):
    torch.manual_seed(cfg["seed"] + int(smoke))
    _, pars, motion, original = source(args.device, cfg)
    saved = historical(initialization(args.output))
    if smoke and args.mode=="audit":
        pars.wm_batch = pars.pi_batch = 32
    cpu, ref = height_runtime(args, cfg, batch, motion, original)
    if ref.resume_catalogue()[0] != saved["terrain_catalogue"]:
        raise ValueError("M7.5 地形目录与历史 Replay/固定 WM 集不一致")
    learner = HeightLearner(ref, saved, pars, cfg)
    timing = PhaseTiming(args.device)
    timing.on = False
    with simulation(args, cfg, batch, pars, motion, original, cpu, ref) as (sim, expected, geometry):
        curriculum = Curriculum(ref, cfg, cfg["seed"] + 73, smoke)
        fault = None if smoke else args.output / "first_fault.pt"
        collector = HeightCollection(sim, ref, learner, pars, timing, curriculum, fault)
        collector.expected_geometry = expected
        yield collector, saved, original, geometry


@torch.no_grad()
def verify_start(c, saved, original):
    from supermimic.mdp import normalize_xi
    from supermimic.networks import Critic, Policy, WorldModel
    from .m73_runtime import TerrainNorm

    errors = verify_physics(c, saved, original, weights=False)
    actor, wm, critic = c.learner.pi, c.learner.wm, c.learner.critic
    task, device = c.task, c.sim.device
    legacy_pi = Policy(task.obs_dim, task.goals.spec.dim,hist=c.pars.hist,obs_adapter=c.pars.obs_adapter).to(device)
    legacy_wm = WorldModel(terrain_provider=c.ref.terrain).to(device)
    legacy_wm.in_norm = TerrainNorm(legacy_wm.in_norm)
    legacy_pi.load_state_dict(saved["pi"])
    legacy_wm.load_state_dict(saved["wm"])
    legacy_critic = Critic(task.critic_dim + task.goals.spec.dim).to(device)
    legacy_critic.load_state_dict(saved["critic"])
    for net,key,layer in ((actor,"pi","dec.0.weight"),(wm,"wm","net.0.weight"),(critic,"critic",None)):
        current = net.state_dict()
        for name, old in saved[key].items():
            value = current[name]
            if name==layer:
                assert torch.count_nonzero(value[:,old.shape[1]:])==0
                value = value[:,:old.shape[1]]
            torch.testing.assert_close(value,old.to(value),atol=0.,rtol=0.)
    f=c.sim.ep_step
    full_state=c.sim.state()
    ticket=c.ref.provider.issue(f)
    ids = c.ref.entry_terrain[ticket.clip][:16]
    state = tuple(x[:len(ids)] for x in full_state)
    height = c.ref.heightmap(*state[:2],ids)
    obs=task.goals.obs(task,full_state,c.sim.a_prev,c.sim.xi,f,ticket)[:len(ids),None]
    obs=obs.expand(-1,c.pars.hist,-1)
    goal=task.goals.goal(full_state,f,f,ticket)[:len(ids)]
    action = legacy_pi(obs,goal)
    xi = normalize_xi(c.sim.xi[:len(ids)])
    with c.ref.terrain.bind(ids):
        old = legacy_wm.step(state,action,xi)
        new = wm.step(state,action,xi,height)
    critic_input=torch.randn((len(ids),task.critic_dim+task.goals.spec.dim),device=device)
    critic_error=float((critic(critic_input)-legacy_critic(critic_input)).abs().max())
    errors.update(migration_actor=float((action-actor(obs,goal,height)).abs().max()),
                  migration_wm=max(float((a-b).abs().max()) for a,b in zip(old,new,strict=True)),
                  migration_critic=critic_error)
    if max(errors[k] for k in ("migration_actor","migration_wm","migration_critic")) > 5e-6:
        raise FloatingPointError(f"迁移后的初始输出超过容差：{errors}")
    return errors


def benchmark(args, cfg, *, audit=False):
    from .m75_diagnostics import audit_history, audit_imagination, draw_heightmap

    batch = 8 if audit else args.batch
    with create(args,cfg,batch,smoke=True) as (c,saved,original,geometry):
        record = verify_start(c,saved,original)
        if audit:
            record["wm_live_windows"]=draw_heightmap(c,args.output / "heightmap.png")
            c.reset(c.ref.generator.envs)
            fixture=torch.load(BASE/"wm_validation.pt",map_location="cpu",weights_only=True)
            merge_results(args.output/"wm_validation.csv",wm_panel(c,fixture,0),("iteration","terrain","horizon"))
        c.sim.perturb_probability = .5
        torch.cuda.reset_peak_memory_stats()
        prefill_start=perf_counter()
        for i in range(c.replay.T+13 if audit else cfg["warmup_steps"]):
            if audit and i==20:
                packed=flatten_state(c.sim.state())
                real_pose=unflatten_state(packed)
                terrain=c.ref.entry_terrain[c.ref.provider.clips]
                original_map=c.ref.heightmap(*real_pose[:2],terrain)
            c.step(actor=False,audit=i in (0,22,128,512),force_reset=audit and i in (23,63))
            if audit and i==20:
                earlier = audit_history(c,20)
                torch.testing.assert_close(earlier[-1],original_map,atol=0.,rtol=0.)
            if audit and i==24:
                assert c.ref.provider.episode[0]!=earlier[1][0]
        if audit:
            for a,b in zip(earlier,audit_history(c,20),strict=True):
                torch.testing.assert_close(a,b,rtol=0.,atol=0.)
            audit_history(c, (c.replay.ptr-1)%c.replay.T)
            if not int(c.snapshots.reclaimed):
                raise RuntimeError("环回复位回归没有回收快照")
        torch.cuda.synchronize()
        prefill_s=perf_counter()-prefill_start
        pi,wm = c.learner.pi,c.learner.wm
        pack = lambda model: torch.cat([p.detach().flatten() for p in model.terrain_encoder.parameters()])
        pi_before,wm_before = pack(pi),pack(wm)
        first = {k:v._version for k,v in pi.state_dict().items()}
        for _ in range(2):
            c.learner.update(c.replay,c.snapshots,c.timing,actor=False)
        assert all(v._version==first[k] for k,v in pi.state_dict().items())
        if audit:
            record.update(audit_imagination(c))
        start=perf_counter()
        before=c.valid_total
        unit=cfg["utd_reference_envs"]/cfg["utd"]/batch
        c.timing.on=True
        used=memory_mib()
        for i in range(8 if not audit else 3):
            for _ in range(round((i+1)*unit)-round(i*unit) if not audit else 1):
                c.step(actor=True)
            c.learner.update(c.replay,c.snapshots,c.timing,actor=True)
            used=max(used,memory_mib())
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        grad = lambda model: float(torch.stack([p.grad.norm() for p in model.terrain_encoder.parameters()]).norm())
        gradients=dict(actor_cnn_grad=grad(pi),wm_cnn_grad=grad(wm),
                       actor_cnn_update=float((pack(pi)-pi_before).norm()),wm_cnn_update=float((pack(wm)-wm_before).norm()))
        assert all(0 < x < float("inf") for x in gradients.values()),gradients
        errors=dict(invalid_replay=c.steps*batch-c.valid_total,physics_failure=c.physics_failures,reference_failure=c.reference_failures)
        if any(errors.values()):
            raise FloatingPointError(f"M7.5 混合短测异常：{errors}")
        torch.cuda.empty_cache()
        free,_=torch.cuda.mem_get_info()
        phases={row["module"]:row["stream_s"] for row in c.timing.results()}
        record.update(batch=batch,status="ok",wm_dim=wm.in_dim,actor_dim=pi.dec[0].in_features,
                      steps=c.steps,reclaimed=int(c.snapshots.reclaimed),prefill_s=prefill_s,
                      transitions_per_s=(c.valid_total-before)/elapsed,gpu_used_mib=used,free_after_cache_mib=free/2**20,
                      torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,geometry_error=geometry,
                      wm_update_s=phases["wm_update"],actor_bptt_s=phases["actor_bptt"],
                      replay_rebuild_s=phases["snapshot_read"],**gradients,**errors)
        if audit:
            from torch.profiler import ProfilerActivity, profile

            c.timing.on=False
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as profiler:
                c.learner.update(c.replay,c.snapshots,c.timing,actor=True)
            times={event.key:event.device_time_total/1000 for event in profiler.key_averages()}
            record.update(map_query_ms=times.get("m75.height_query",0.),
                          cnn_forward_ms=times.get("m75.terrain_encoder",0.),
                          conv_backward_ms=times.get("aten::convolution_backward",0.))
        merge_results(args.output/"smoke.csv",[record],("batch",))
        print(record,flush=True)


def release(output,*,resume=False,resume_batch=None):
    initialization(output)
    measured={int(r["batch"]):r for r in read_table(output / "smoke.csv")}
    if (set(measured)!={8,128,256,512} or int(measured[8]["reclaimed"])<=0 or
        int(measured[8]["imagined_maps"])!=16 or int(measured[8].get("wm_live_windows") or 0)<=0 or
        not (output/"heightmap.png").is_file()):
        raise ValueError("需要 R0–R3 与 B128/B256/B512 实测结果")
    safe=[row for batch,row in measured.items() if batch>=128 and row["status"]=="ok"
          and float(row["gpu_used_mib"])<=7300 and float(row["free_after_cache_mib"])>=1200]
    if resume:
        saved=torch.load(output/"checkpoints"/"last.pt",map_location="cpu",weights_only=True,mmap=True)
        batch=saved["batch"] if resume_batch is None else resume_batch
        if batch>saved["batch"]:
            raise ValueError("恢复时的环境数须小于或等于断点环境数")
        safe=[row for row in safe if int(row["batch"])==batch]
    if not safe:
        raise RuntimeError("未找到具备独立评估显存余量的训练批量")
    return max(safe,key=lambda r:float(r["transitions_per_s"]))


def effective(args,c,cfg,choice):
    from supermimic.integration.m60_training import dependencies

    j=initialization(args.output)
    checkpoint=str((BASE/"checkpoints"/CANDIDATES[j]).relative_to(PROJECT))
    data=dict(source=checkpoint,source_joint=j,source_total=500+j,
              training=cfg | {"source":checkpoint,"source_joint":j},replay_terrain_version=c.ref.terrain_version,selected=choice,
              software=dependencies(),device=torch.cuda.get_device_name(c.sim.device))
    (args.output/"effective_config.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def evaluation_worker(args,cfg):
    from .m75_diagnostics import WindowCapture

    _,pars,motion,original=source(args.device,cfg)
    cpu,ref=height_runtime(args,cfg,args.batch,motion,original)
    actor=HeightPolicy(ref.task,pars,ref.heightmap).to(device=args.device,memory_format=torch.channels_last).eval()
    actor.load_state_dict(torch.load(args.actor,weights_only=True,map_location="cpu"))
    windows=[]
    with simulation(args,cfg,args.batch,pars,motion,original,cpu,ref) as (sim,expected,_):
        session=Namespace(ref=ref,sim=sim,task=ref.task,pars=pars,expected_geometry=expected)
        session.eval_action=lambda state,tid,obs,goal:actor(
            obs,goal,ref.heightmap(*unflatten_state(flatten_state(state))[:2],tid))
        rows=evaluate(session,args.iteration,full=args.full,independent=True,capture_type=WindowCapture,
                      after_batch=lambda capture:windows.extend(capture.windows))
    if windows:
        data=WindowCapture.dataset(windows)
        data.update(joint=args.iteration,terrain_version=ref.terrain_version)
        torch.save(data,args.result.parent/"wm_current.pt")
    args.result.write_text(json.dumps(rows,default=lambda value:value.item()))


def cycle(args,c,iteration,*,full):
    from supermimic.integration.m60_training import save_checkpoint

    def collect(directory,_):
        path=directory/"wm_current.pt"
        if path.is_file():
            data=torch.load(path,map_location="cpu",weights_only=True)
            assert data["joint"]==iteration and data["terrain_version"]==c.ref.terrain_version
            metrics=wm_panel(c,data,args.adaptation_iterations+iteration)
            merge_results(args.output/"wm_validation.csv",metrics,("iteration","terrain","horizon"))
            save_checkpoint(args.output/"wm_current.pt",data)
            print(f"J{iteration} 当前策略 WM 验证｜{len(data['panel'])} 个窗口",flush=True)

    rows=periodic_evaluation(args,c,iteration,full=full,module="roban_motion.m7_5",receive=collect)
    # WM 验证在训练进程中进行，回到 Newton 前释放刚结束的评估分配。
    torch.cuda.synchronize(c.sim.device)
    torch.cuda.empty_cache()
    return rows


def advance_course(rows,p,cfg):
    if p["stage"]==2 and p["joint"]>=cfg["stage_boundaries"][1]:
        for terrain in ("step_up","step_down"):
            for side in ("L","R"):
                valid=[r for r in rows if r["suite"]=="D3" and r["terrain"]==terrain and r["first"]==side]
                if not valid or any(r["termination"] in ("physics_guard","reference") for r in valid):
                    return
                s,complete,landing,foot,tilt=score(valid,True)
                g=cfg["release"]
                if not (s>=g["survival"] and complete>=g["completion"] and landing>=g["strict_landing"]
                        and -foot<=g["foot_rmse_m"] and -tilt<=g["tilt_deg"]):
                    return
    advance(rows,p,cfg)


def choose(rows,progress):
    return [name.removeprefix("best_") for name in select(rows,progress)]


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("pair","audit","smoke","train","eval-worker"))
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch",type=int,default=128)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--resume-batch",type=int,choices=(128,256,512),help="从断点恢复时可减少环境数")
    ap.add_argument("--actor",type=Path)
    ap.add_argument("--result",type=Path)
    ap.add_argument("--iteration",type=int)
    ap.add_argument("--full",action="store_true")
    args = ap.parse_args()
    if args.resume_batch is not None and (args.mode!="train" or not args.resume):
        ap.error("--resume-batch 须与 train --resume 一起使用")
    if args.mode=="eval-worker" and (args.actor is None or args.result is None or args.iteration is None):
        ap.error("eval-worker 需要待测 Actor、结果路径和轮次")
    if args.mode=="smoke" and args.batch not in (128,256,512):
        ap.error("smoke 批量须为 128、256 或 512")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg=config()
    if args.mode=="pair":
        paired(args,cfg)
    elif args.mode in ("audit","smoke"):
        try:
            benchmark(args,cfg,audit=args.mode=="audit")
        except (torch.cuda.OutOfMemoryError,RuntimeError) as error:
            if args.mode!="smoke" or "out of memory" not in str(error).lower():
                raise
            merge_results(args.output/"smoke.csv",[dict(batch=args.batch,status="oom")],("batch",))
            print(f"B{args.batch} 显存不足",flush=True)
    elif args.mode=="eval-worker":
        evaluation_worker(args,cfg)
    else:
        args.adaptation_iterations=cfg["adaptation_iterations"]
        release_run=partial(release,resume=args.resume,resume_batch=args.resume_batch)
        train(args,cfg,hooks=(create,verify_start,release_run,effective,partial(cycle,args),advance_course,choose),milestone="M7.5",
              fixture_path=BASE/"wm_validation.pt",allow_batch_reduction=args.resume_batch is not None)


if __name__ == "__main__":
    main()
