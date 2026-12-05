"""从 M7.5 完整继承模型的接触奖励短测、课程与周期选模。"""

from contextlib import contextmanager
import json
import math
from time import perf_counter

import torch

from supermimic.integration.m60_training import dependencies, reference_end_tick, save_checkpoint

from .m313_reference import REWARD_FIELDS
from .m313_reward import make_task
from .m313_support import PhaseTiming
from .m7_3 import memory_mib, source
from .m7_4 import Curriculum, periodic_evaluation, simulation, terrain_audit, verify_start
from .m7_5 import HeightCollection, HeightRuntime, height_runtime
from .m72_bridge import merge_results
from .m73_assessment import wm_panel
from .m73_training import read_table
from .m74_runtime import StairTerrain
from .m75_diagnostics import audit_history, audit_imagination
from .m75_learning import HeightLearner
from .m76_eval import BASE_SEEDS, historical
from .m76_reward import ContactTerrain, contact_components


CONTACT_TERMS = ("contact_tilt", "contact_heading", "contact_height")
LOG_TERMS = ("m75_reward", "m76_reward_delta", *CONTACT_TERMS,
             *(name + "_contribution" for name in CONTACT_TERMS))
DIRECTIONS = ("step_up", "step_down")
SIDES = ("up_L", "up_R", "down_L", "down_R")


class ContactRuntime(HeightRuntime):
    terrain_version = 4
    terrain_batch_type = ContactTerrain

    def resume_catalogue(self):
        return super().resume_catalogue(), self.terrain.contact_spec


def runtime(args, cfg, batch, motion, original):
    cpu, ref = height_runtime(args, cfg, batch, motion, original, runtime_type=ContactRuntime)
    ref.terrain.contact_spec = cfg["contact_reward"]
    return cpu, ref


class ContactCurriculum(Curriculum):
    def set_stage(self, stage, *, wide=False, dynamic=False):
        if (stage,wide,dynamic) == getattr(self, "current", None):
            return
        super().set_stage(stage,wide=wide,dynamic=dynamic)
        # 同一高度保留双脚先跨。右脚候选抽样比例 4/7，下台阶占单级任务的 55%。
        for i in (5, 6):
            pool = self.pools[i].tolist()
            self.pools[i] = self.ref.generator.fk.index(
                [clip for clip in pool for _ in range(3+self.ref.courses[clip].first)])
        self.base[5:7] *= self.base.new_tensor((.9, 1.1))
        self.pr = self.base.clone()


class ContactLearner(HeightLearner):
    def __init__(self, runtime, saved, pars, cfg):
        super().__init__(runtime, saved, pars, cfg, conditioned=True)
        self.side_index = runtime.generator.fk.index([
            0 if course is None else 1 + 2 * int(course.sign < 0) + course.first for course in runtime.courses])
        self.contact_samples = self.side_index.new_zeros(5)

    def audit_sample(self, mode, clip, mask=None, index=None, actor=True):
        super().audit_sample(mode, clip, mask, index, actor)
        if mode == "actor" and actor:
            idx = self.side_index[clip]
            self.contact_samples.scatter_add_(0, idx, torch.ones_like(idx))


class ContactCollection(HeightCollection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_sums = torch.zeros(len(LOG_TERMS), dtype=torch.float64, device=self.sim.device)
        self.contact_transitions = torch.zeros_like(self.learner.contact_samples)

    def record_reward(self, terms, valid, clip):
        self.reward_sums += torch.stack([terms[name][valid].sum() for name in LOG_TERMS])
        self.contact_transitions.scatter_add_(0, self.learner.side_index[clip], valid.long())

    def contact_totals(self):
        return self.reward_sums.clone(), self.contact_transitions.clone(), self.learner.contact_samples.clone()

    def contact_metrics(self, before, transitions):
        raw, collected, replay = [(a-b).tolist() for a, b in zip(self.contact_totals(), before, strict=True)]
        out = dict(zip(LOG_TERMS, (x/max(1,transitions) for x in raw), strict=True))
        for key, values in (("transition", collected), ("actor_starts", replay)):
            out.update({f"{side}/{key}": count for side,count in zip(SIDES,values[1:],strict=True)})
        return out


@contextmanager
def create(args, cfg, batch, *, smoke=False):
    torch.manual_seed(cfg["seed"] + int(smoke))
    _, pars, motion, original = source(args.device, cfg)
    saved = historical(cfg["source_joint"])
    if smoke and batch == 32:
        pars.wm_batch = pars.pi_batch = 32
    cpu, ref = runtime(args, cfg, batch, motion, original)
    if saved["terrain_catalogue"] != ref.resume_catalogue()[0]:
        raise ValueError("M7.5 地形目录与 M7.6 不一致")
    learner = ContactLearner(ref, saved, pars, cfg)
    timing = PhaseTiming(args.device)
    timing.on = False
    with simulation(args, cfg, batch, pars, motion, original, cpu, ref) as (sim, expected, geometry):
        curriculum = ContactCurriculum(ref, cfg, cfg["seed"] + 73, smoke)
        fault = None if smoke else args.output / "first_fault.pt"
        c = ContactCollection(sim, ref, learner, pars, timing, curriculum, fault)
        c.expected_geometry = expected
        yield c, saved, original, geometry


def audit_actor(c):
    learner = c.learner
    start, history, ticket = learner.sample(c.replay, c.snapshots, batch=32)
    learner.reward_audit = {}
    learner.wm.requires_grad_(False)
    learner.critic.requires_grad_(False)
    try:
        end = reference_end_tick(c.ref.provider, ticket.clip)
        learner.simulation(start, history, ticket, end)
        params = tuple(learner.pi.parameters())
        vectors = {}
        for key, score in learner.reward_audit.items():
            grads = torch.autograd.grad(score, params, retain_graph=True, allow_unused=True)
            vectors[key] = torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                                      for p, g in zip(params, grads, strict=True)])
        base = vectors["m75_reward"]
        rows = []
        for key, vector in vectors.items():
            norm = float(vector.norm())
            if not 0 < norm < math.inf:
                raise FloatingPointError(f"{key} 没有有限的 Actor BPTT 梯度")
            rows.append(dict(kind="actor_bptt",term=key,value=float(learner.reward_audit[key].detach()),gradient=norm,
                             cosine_m75=float(torch.nn.functional.cosine_similarity(vector, base, dim=0))))
        return rows
    finally:
        learner.reward_audit = None
        learner.wm.requires_grad_(True)
        learner.critic.requires_grad_(True)


def verify_rewards(c, original):
    from supermimic.mdp import unflatten_state

    terrain = c.ref.terrain
    old_terrain = StairTerrain(c.ref.generator, original)
    old_task = make_task(original, terrain=old_terrain)
    ids = c.ref.generator.envs
    worst = 0.
    for offset in range(1,min(c.replay.size,120),5):
        row = (c.replay.ptr - offset) % c.replay.T
        ticket = c.snapshots.load(torch.full_like(ids, row), ids)
        data = {k: v[row] for k, v in c.replay.data.items()}
        state = unflatten_state(data["s1"])
        clock = data["f"] + 1
        with terrain.bind(data["terrain"]), old_terrain.bind(data["terrain"]):
            kwargs = dict(command=ticket, ep_step=clock, a_prev2=data["a_prev2"], pd_target=data["pd_target"])
            base = old_task.reward(state, clock, data["a"], data["a_prev"], **kwargs)
            new, detail = c.task.reward(state, clock, data["a"], data["a_prev"], terms=True, **kwargs)
            torch.testing.assert_close(base, detail["m75_reward"], atol=0., rtol=0.)
            stair = terrain.stair_rows(len(ids), ids.device)
            torch.testing.assert_close(base[~stair], new[~stair], atol=0., rtol=0.)
            torch.testing.assert_close(new, data["r"], atol=2e-6, rtol=0.)
            assert bool(stair.any()) and bool((~stair).any()) and bool((new[stair] <= base[stair]+1e-7).all())
        worst = max(worst,float((new-base).abs().max()))
    assert worst > 0.
    return worst


def audit_gate(spec,device):
    from supermimic.rotations import so3_exp

    ref_pos=torch.tensor([0.,0.,.003],device=device).expand(1,2,3)
    normal=ref_pos.new_tensor([0.,0.,1.]).expand_as(ref_pos)
    zeros=torch.zeros_like(ref_pos[...,0])
    contact=zeros.bool()
    rotation=torch.eye(3,device=device).expand(1,2,3,3)
    positive=torch.tensor([.14,.09,.18,.014],device=device)
    for sign in (-1.,1.):
        perturbed=(sign*positive).requires_grad_()
        sole=ref_pos+perturbed[-1]*normal
        actual=so3_exp(perturbed[:3])@rotation
        def sample(phase,support,window,mix,eligible=True):
            ref=dict(foot_p=ref_pos,landing_goal=ref_pos,foot_R=rotation,
                     phase=zeros+phase,contact=contact|support,contact_valid=~contact,
                     landing_window=zeros+window,landing_mix=zeros+mix)
            return contact_components(sole,actual,{k:v[:,None] for k,v in ref.items()},normal,zeros,
                                      contact|eligible,spec)
        for phase,stance,window,mix,eligible in ((.69,False,0.,0.,True),
                                                  (1.,True,0.,0.,True),(.95,False,0.,0.,False)):
            assert all(float(x.detach())==0. for x in sample(phase,stance,window,mix,eligible).values())
        grad,=torch.autograd.grad(sum(sample(.95,False,0.,0.).values()).sum(),perturbed)
        assert bool((grad*perturbed<0.).all()),grad
        swing=sum(sample(1.,False,0.,0.).values())
        initial=sum(sample(0.,True,1.,0.).values())
        torch.testing.assert_close(swing,initial,atol=0.,rtol=0.)
        ref=dict(foot_p=ref_pos,landing_goal=ref_pos,foot_R=rotation,phase=zeros,contact=~contact,
                 contact_valid=~contact,landing_window=zeros+.5,landing_mix=zeros+1.)
        loaded=contact_components(ref_pos-.003*normal,rotation,{k:v[:,None] for k,v in ref.items()},
                                  normal,zeros,~contact,spec)
        assert all(float(x)==0. for x in loaded.values())


def audit_sole(c):
    from supermimic.mdp import unflatten_state
    from supermimic.rotations import so3_exp

    probes = []
    terrain = c.ref.terrain
    for age in range(0, c.replay.size, 4):
        row = (c.replay.ptr-1-age) % c.replay.T
        ids = c.ref.generator.envs
        ticket = c.snapshots.load(torch.full_like(ids, row), ids)
        data = {k: v[row] for k, v in c.replay.data.items()}
        clock = data["f"]+1
        reference = ticket.sample(clock[:, None], REWARD_FIELDS)
        late = (~reference["contact"][:,0]) & (reference["phase"][:,0]>.78)
        initial = reference["contact"][:,0] & (reference["landing_window"][:,0]>.2)
        with terrain.bind(data["terrain"]):
            stair = terrain.stair_rows(len(ids), ids.device)
            selected = (stair & (late | initial).any(-1)).nonzero(as_tuple=True)[0][:4]
            if not len(selected):
                continue
            foot, rotation, *_ = terrain.foot_state(unflatten_state(data["s1"]))
        ref = {k:v[selected] for k,v in reference.items()}
        foot, rotation = foot[selected].detach(), rotation[selected].detach()
        ids = data["terrain"][selected]
        with terrain.bind(ids):
            def reward(x):
                p = foot + x[..., :3]
                R = so3_exp(x[..., 3:]) @ rotation
                raw, weighted = terrain.contact_reward(p, R, ref)
                # 原足部姿态、切换目标、摆动净空和支撑门控使用原 M7.5 实现。
                c0 = c.task.cfg
                gap = terrain.clearance(p,R)
                envelope = ref["swing_envelope"][:,0]
                reference_gap = terrain.clearance(ref["foot_p"][:,0],ref["foot_R"][:,0])
                swing_clear = (envelope/(1+((gap-reference_gap)/c0.swing_clearance_std).square())).mean(-1)
                error = (R-ref["foot_R"][:,0]).square().sum((-1,-2))/2
                swing_r = (envelope*torch.exp(-error/c0.foot_orientation_std**2)).mean(-1)
                contact = torch.sigmoid((c0.contact_height-gap)/c0.contact_height_std)
                land = ref["landing_goal"][:,0]
                allowed = terrain.foot_patch(p,R,ref["stance_p"][:,0])[0]
                supported = (allowed.height.amax(-1)-allowed.height.amin(-1)<1e-5) & allowed.valid.all(-1)
                same = terrain.foot_patch(p,R,land)[1]
                clear_match = (1+((gap-reference_gap)/c0.swing_clearance_std).square()).reciprocal()
                quality = torch.lerp(clear_match,contact*supported*same,ref["landing_mix"][:,0])
                td = (ref["landing_window"][:,0] * quality
                      / (1+(p-land).square().sum(-1)/c0.swing_position_std**2)).mean(-1)
                return {"m75_swing_orientation": .02*c0.swing_orientation*swing_r,
                        "m75_swing_clearance": .02*c0.swing_clearance*swing_clear,
                        "m75_touchdown": .02*c0.touchdown*td,"geometry_gap": gap.mean(-1), **weighted}

            x = torch.zeros((*foot.shape[:-1],6),device=foot.device,requires_grad=True)
            values = reward(x)
            for name,y in values.items():
                grad = torch.autograd.grad(y.sum(),x,retain_graph=True)[0]
                for axis,label in ((0,"edge_x"),(2,"sole_z"),(3,"roll"),(4,"pitch"),(5,"yaw")):
                    d = torch.zeros_like(x)
                    d[...,axis] = 1e-4
                    with torch.no_grad():
                        fd = (reward(d)[name]-reward(-d)[name])/.0002
                    g = grad[...,axis].sum(-1).detach()
                    for j,(a,b) in enumerate(zip(g.tolist(),fd.tolist(),strict=True)):
                        probes.append(dict(kind="newton_sole",term=name,axis=label,terrain=int(ids[j]),
                                           clock=int(clock[selected[j]]),phase="initial_support" if bool(initial[selected[j]].any())
                                           else "late_swing",value=float(y[j].detach()),gradient=a,finite_diff=b))
        if age>=84 and probes:
            break
    if not probes or not all(math.isfinite(row["gradient"]) and math.isfinite(row["finite_diff"]) for row in probes):
        raise FloatingPointError("真实闭环接触梯度缺失或非有限")
    return probes


def smoke(args, cfg):
    batch = args.batch
    with create(args, cfg, batch, smoke=True) as (c, saved, original, geometry):
        record = verify_start(c, saved, original)
        record.update(terrain_audit(c) if batch==32 else {})
        audit_gate(cfg["contact_reward"],c.sim.device)
        c.sim.perturb_probability = .5
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        prefill_steps = c.replay.T + 13 if batch == 32 else cfg["warmup_steps"]
        for step in range(prefill_steps):
            c.step(audit=step in (0,22,127,512),force_reset=batch==32 and step in (23,63))
            if batch==32 and step==20:
                earlier = audit_history(c,20)
            if batch==32 and step==24:
                assert c.ref.provider.episode[0]!=earlier[1][0]
        if batch==32:
            for a,b in zip(earlier,audit_history(c,20),strict=True):
                torch.testing.assert_close(a,b,atol=0.,rtol=0.)
            assert int(c.snapshots.reclaimed)>0
        record["m75_stair_reward_delta_max"] = verify_rewards(c,original)
        prefill = perf_counter()-started
        actor = c.learner.pi
        versions = {key: value._version for key,value in actor.state_dict().items()}
        update = c.learner.update(c.replay,c.snapshots,c.timing,actor=False)
        assert all(v._version==versions[k] for k,v in actor.state_dict().items())
        if batch==32:
            record.update(audit_imagination(c))
            audits = audit_actor(c) + audit_sole(c)
            merge_results(args.output/"reward_gradients.csv",[dict(row,sample=i) for i,row in enumerate(audits)],("sample",))
        start = perf_counter()
        before = c.valid_total
        unit = cfg["utd_reference_envs"]/cfg["utd"]/batch
        used = memory_mib()
        for i in range(8):
            for _ in range(round((i+1)*unit)-round(i*unit)):
                c.step(actor=True)
            update = c.learner.update(c.replay,c.snapshots,c.timing,actor=True)
            used = max(used,memory_mib())
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        assert not (c.physics_failures or c.reference_failures)
        assert all(0 < float(update[k]) < math.inf for k in ("wm_gradnorm","critic_gradnorm","pi_gradnorm"))
        row = record | dict(batch=batch,status="ok",steps=c.steps,reclaimed=int(c.snapshots.reclaimed),
                            prefill_s=prefill,update_s=elapsed/8,transitions_per_s=(c.valid_total-before)/elapsed,
                            gpu_used_mib=used,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                            geometry_error=geometry,**{k:float(update[k]) for k in ("wm_gradnorm","critic_gradnorm","pi_gradnorm")})
        merge_results(args.output/"smoke.csv",[row],("batch",))
        print(f"M7.6 B{batch} 通过｜每次更新 {elapsed/8:.3f} s｜GPU 显存 {used:.0f} MiB",flush=True)


def release(output, batch=256):
    rows = read_table(output/"smoke.csv")
    successful = {int(r["batch"]): r for r in rows if r["status"]=="ok"}
    if not {32,128,256}.issubset(successful):
        raise ValueError("正式训练前须通过 B32/B128/B256 短测")
    baseline = read_table(output/"baseline.csv")
    if any(sum(int(r["seed"]) in BASE_SEEDS and r["suite"]=="D2" and int(r["iteration"])==j
               for r in baseline)!=36 for j in (4000,5500,6000)):
        raise ValueError("缺少完整的新种子 M7.5 配对基线")
    return successful[batch]


def effective(args,c,cfg,choice):
    data = dict(training=cfg, reward="M7.6 Contact-aware Reward", initialized_total=6000,
                replay_terrain_version=c.ref.terrain_version,generator="M7.2 RefinedTerrainGenerator / F",
                selected=choice,software=dependencies(),device=torch.cuda.get_device_name(c.sim.device),
                m75_reward_parameters=vars(c.task.cfg), source_checkpoint=cfg["source"])
    (args.output/"effective_config.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def average(rows,key):
    values = [float(r[key]) for r in rows if r.get(key) not in ("",None)]
    return sum(values)/len(values) if values else 0.


def rate(rows, key):
    return sum(int(r[key]) for r in rows)/max(1,sum(int(r["planned"]) for r in rows))


def rank(rows):
    low = [r for r in rows if r["suite"]=="D2"]
    groups = [[r for r in low if r["terrain"]==direction and r["first"]==side]
              for direction in DIRECTIONS for side in ("L","R")]
    regression = [r for r in rows if r["suite"] in ("D0","D1")]
    return (min(average(g,"survived") for g in groups), min(average(g,"strict_complete") for g in groups),
            average(low,"strict_complete"), min(rate(g,"strict_matched") for g in groups),
            rate(low,"strict_matched"), average(low,"both_transferred"),
            -sum(float(r["edge_peak_n"])>=100 for r in low),-average(low,"swing_scrape"),
            -average(low,"landing_tilt_deg"),-average(low,"landing_z_rmse_mm"),
            average(regression,"survived"),rate(regression,"matched"),
            -average(low,"foot_rmse_m"),-average(low,"root_tilt_deg"),-average(low,"joint_jerk"))


def select(rows, progress):
    values = rank(rows)
    if values > tuple(progress["best"].get("unified", (-1.,))):
        progress["best"]["unified"] = values
        return ["unified"]
    return []


def advance(output, rows, p, cfg):
    if p["joint"] != cfg["decision_joint"]:
        return
    low = [r for r in rows if r["suite"]=="D2"]
    value = rank(rows)
    g = cfg["release"]
    passed = (value[0]>=g["survival"] and value[1]>=g["completion"] and value[3]>=g["strict_landing"]
              and all(average(subset,"foot_rmse_m")<=g["foot_rmse_m"] and average(subset,"root_tilt_deg")<=g["tilt_deg"]
                      for direction in DIRECTIONS for side in ("L","R")
                      if (subset:=[r for r in low if r["terrain"]==direction and r["first"]==side])))
    history = read_table(output/"evaluation.csv")
    previous = [rank([r for r in history if int(r["iteration"])==j]) for j in (750,1000,1250,1500)]
    decayed = all(b[2]<=a[2]-1/24+1e-8 and b[4]<=a[4]+1e-8 for a,b in zip(previous,previous[1:]))
    p["decision"] = "已达各方向核心门槛" if passed else "连续三个周期接触退化" if decayed else "低台阶巩固至 J3000"
    p["stop_training"] = passed or decayed
    if not p["stop_training"]:
        p["stage"] = 2
    print(f"M7.6 J{p['joint']} 决策｜{p['decision']}",flush=True)


def cycle(args,c,iteration,*,full):
    def collect(directory,_):
        path = directory/"wm_current.pt"
        if path.is_file():
            data = torch.load(path,map_location="cpu",weights_only=True)
            scores = wm_panel(c,data,args.adaptation_iterations+iteration,extended=True)
            merge_results(args.output/"wm_validation.csv",scores,("iteration","terrain","horizon"))
            save_checkpoint(args.output/"wm_current.pt",data)
    rows = periodic_evaluation(args,c,iteration,full=full,module="roban_motion.m7_6",receive=collect)
    torch.cuda.synchronize(c.sim.device)
    torch.cuda.empty_cache()
    return rows
