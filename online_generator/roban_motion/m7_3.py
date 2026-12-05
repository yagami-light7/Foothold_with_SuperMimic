"""M7.3 工程验收与在线训练入口。"""

from argparse import ArgumentParser, Namespace
from contextlib import chdir, contextmanager
import csv
import json
from pathlib import Path
from time import perf_counter

import torch

from .m3_11 import PROJECT, setup
from .m313_reference import REWARD_FIELDS
from .m313_reward import make_task
from .m313_support import PhaseTiming
from .m72_bridge import merge_results
from .m73_domain import GROUPS, TERRAINS, audit_geometry, scene_config, verify_generator
from .m73_runtime import Collection, Entry, Learner, Runtime, TerrainSim


PEER = PROJECT.parent/"MySupermimic"
OUT = PEER/"outputs/m7_3"
SOURCE = PEER/"outputs/m6_4/online_multidirectional"
FLAT = ((.17,1.10,0.),(.17,1.,.15),(.17,1.,-.15),(0.,1.10,.15),(0.,1.10,-.15))
FLAT_EXTRA = ((.14,.85,0.),(.20,1.10,0.),(.16,.95,.12),(.16,.95,-.12),
              (.18,1.10,.18),(.18,1.10,-.18),(0.,1.10,.22),(0.,1.10,-.22))


def config():
    base = json.loads((SOURCE/"config.json").read_text())
    m73 = json.loads((PEER/"configs/roban/m7/m7_3.json").read_text())
    return {**base, **m73}


def freeze_catalogue(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    accepted = {(int(r["terrain"]),(float(r["step_length"]),float(r["frequency"]),0.))
                for r in rows if r["passed"]=="1"}
    startup = {(i,(step,1.,0.)) for i in (1,2,3,6,7,8) for step in (.15,.16)}
    if not startup<=accepted:
        raise RuntimeError(f"初始坡域生成器验收缺项 {sorted(startup-accepted)}")
    entries = [Entry(0,cmd,duration,dynamic) for cmd in (*FLAT,*FLAT_EXTRA) for duration,dynamic in
               ((0,False),(12,False),(30,False),(24,True))]
    for tid, cmd in sorted(accepted):
        entries.extend(Entry(tid,cmd,s) for s in (0,12,30))
        if TERRAINS[tid][1] and cmd==(.16,1.,0.) and (tid,(.12,.85,0.)) in accepted:
            entries.append(Entry(tid,cmd,30,True))
    return entries


class Curriculum:
    def __init__(self, runtime, cfg, seed, *, smoke=False):
        self.ref, self.cfg, self.smoke = runtime,cfg,smoke
        self.device = runtime.commands.device
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.resets = torch.zeros_like(runtime.generator.envs)
        self.stage = -1
        self.wide = self.dynamic = False
        self.set_stage(0)

    def set_stage(self, stage, *, wide=False, dynamic=False):
        if (stage,wide,dynamic)==(self.stage,self.wide,self.dynamic):
            return
        self.stage,self.wide,self.dynamic = stage,wide,dynamic
        groups = [[] for _ in GROUPS]
        for i, entry in enumerate(self.ref.entries):
            if entry.name:
                continue
            side,x,y = TERRAINS[entry.terrain]
            # D3 固定留出联合组合，推进到第三阶段后也不把它们收入训练池。
            if entry.terrain in (4,9,11,13,16,18) and (entry.command==(.12,.85,0.) or entry.dynamic):
                continue
            if entry.terrain==0:
                groups[0].append(i)
            elif x and abs(x)<=(3 if stage<2 else 5) and (stage==3 or entry.command[0] in (.15,.16)):
                if entry.seconds<= (12 if stage<2 else 30) and (not entry.dynamic or dynamic):
                    # 早期多采四步；进入 5° 阶段后，优先 12 s 再延长到 30 s。
                    weight=1 if self.smoke else (3 if (entry.seconds==0 and stage<2) or
                        (entry.seconds==12 and stage==2) else 1)
                    groups[GROUPS.index(side)].extend([i]*weight)
            elif y and stage==3 and abs(y)<=(5 if wide else 3):
                groups[GROUPS.index(side)].append(i)
        self.pools = [torch.tensor(x,device=self.device,dtype=torch.long) for x in groups]
        self.pr = torch.tensor(self.cfg["terrain_probabilities"][stage],device=self.device)
        if any(p>0 and not len(x) for p,x in zip(self.pr.tolist(),self.pools,strict=True)):
            raise ValueError("课程地形组无可用参考")

    def rebalance(self, counts):
        # 只提高短 Episode 坡域的复位机会，避免在 Replay 反复抽同一批失败样本。
        base = torch.tensor(self.cfg["terrain_probabilities"][self.stage],device=self.device)
        fraction=counts.to(base)/counts.sum().clamp_min(1)
        active=base>0
        factor=(base/fraction.clamp_min(.01)).sqrt().clamp(.75,1.65)
        adjusted=base*torch.where(active,factor,1.)
        self.pr=adjusted/adjusted.sum()

    def __call__(self, ids, old, different):
        if self.smoke:
            group = ((ids+self.resets[ids])%3).long()
        else:
            group = torch.multinomial(self.pr,len(ids),replacement=True,generator=self.rng)
        if different:
            previous = self.ref.terrain_groups[self.ref.entry_terrain[old]]
            group = torch.where(group==previous,(previous+1)%3,group)
        chosen = torch.zeros_like(ids)
        for slot,pool in enumerate(self.pools):
            rows = (group==slot).nonzero().flatten()
            if len(rows):
                chosen[rows] = pool[torch.randint(len(pool),(len(rows),),device=self.device,generator=self.rng)]
        self.resets[ids] += 1
        return chosen


def source(device, cfg, *, checkpoint=None):
    from supermimic.integration.m50_reference import MANIFEST
    from supermimic.integration.m50_task import build_m50_task
    from supermimic.kinematics import RobotKinematics

    ck = torch.load(checkpoint or SOURCE/"checkpoints/last.pt",map_location="cpu",mmap=True,weights_only=False)
    if ck["progress"]["joint"]!=6000:
        raise ValueError("初始化要求冻结的 M6.4 J6000 last.pt")
    p = Namespace(**ck["args"])
    for key in ("buffer_steps","warmup_steps","utd","wm_window","wm_batch","wm_batches","pi_batch",
                "horizon","critic_epochs","critic_minibatches","action_noise","lr_decay_iters","no_compile"):
        setattr(p,key,cfg[key])
    p.m50_reference_root, p.m50_library = str(PROJECT/"outputs"), str(MANIFEST)
    motion,goals,task,_ = build_m50_task(p,RobotKinematics(device),device)
    if (task.contract()!=ck["task_contract"] or goals.spec.contract()!=ck["goal_contract"]
            or task.physics_contract(p)!=ck["physical_contract"]):
        raise ValueError("当前 Reward、目标、模型或 Newton 版本与 M6.4 J6000 不一致")
    return ck,p,motion,task


@contextmanager
def create(args, cfg, count, *, smoke=False):
    from isaaclab.app import launch_simulation
    from supermimic.integration.m4_task import make_m4_sim

    device=args.device
    torch.manual_seed(cfg["seed"]+int(smoke))
    ck,p,motion,original = source(device,cfg)
    if smoke and count<=128:
        p.wm_batch,p.pi_batch = min(p.wm_batch,32),min(p.pi_batch,32)
    from .m73_assessment import evaluation_entries

    entries = freeze_catalogue(args.output/"generator.csv")+list(evaluation_entries((*FLAT,*FLAT_EXTRA)))
    cpu = setup()[2]
    runtime = Runtime(cpu,motion,original,count,entries,device)
    learner = Learner(runtime,ck,p,cfg)
    timing = PhaseTiming(device)
    timing.on = False
    simcfg = make_m4_sim(device,p)
    with launch_simulation(simcfg,Namespace(device=device,visualizer=None,headless=True)):
        sim = TerrainSim(simcfg,count,motion,original,seed=cfg["seed"],gamma=p.gamma,
                         goals=original.goals,scene_cfg=scene_config(count))
        error = audit_geometry(sim)
        sim.perturb_probability = 0.
        collect = Collection(sim,runtime,learner,p,timing,Curriculum(runtime,cfg,cfg["seed"]+73,smoke=smoke),
                             args.output/("smoke_fault.pt" if smoke else "first_fault.pt"))
        yield collect,ck,original,error


def verify_start(collect, ck, original):
    from supermimic.mdp import normalize_xi
    from supermimic.networks import WorldModel
    from supermimic.rotations import mat_to_6d, yaw_mat

    sim, ref = collect.sim, collect.ref
    ready = ref.generator.ensure_future()
    if not bool(ready.all()):
        raise RuntimeError(f"首个未来窗不可用 {ref.generator.failures()[:8]}")
    state = sim.state()
    f = sim.ep_step
    ticket = ref.provider.issue(f)
    terrain = ref.entry_terrain[ticket.clip]
    data = ticket.sample(f[:,None],("root_p","root_R","q","foot_p","foot_R","stance_p"))
    with ref.terrain.bind(terrain):
        sole,R,_,_ = ref.terrain.foot_state(state)
        gap = ref.terrain.clearance(sole,R)
        term = ref.task.termination(state,f)
    p_err = float((data["root_p"][:,0]-state[0]).abs().max())
    q_err = float((data["q"][:,0]-state[4]).abs().max())
    sole_err = float((data["foot_p"][:,0]-sole).abs().max())
    angle_err = float((data["root_R"][:,0]-state[1]).abs().max())
    assert p_err<3e-5 and q_err<3e-5 and angle_err<3e-5 and sole_err<3e-5
    assert not bool(term.any()) and float(gap.min())>.0005 and float(gap.max())<.006
    assert float((data["foot_R"][:,0]-R).abs().max())<3e-5
    assert float((sim.motion.sole_offsets-ref.terrain.fk.sole_offset.float()).abs().max())<1e-6
    future = ticket.sample(ticket.indices(f,ref.task.goals.spec.frames,ref.task.goals.spec.dt), ("foot_p","foot_R"))
    heading = yaw_mat(state[1]).mT[:,None,None]
    position = (heading@(future["foot_p"]-state[0][:,None,None])[...,None]).squeeze(-1)
    rotation = mat_to_6d(heading@future["foot_R"])
    goal = ref.task.goals.goal(state,f,f,ticket).unflatten(-1,(ref.task.goals.spec.frames,-1))
    feet = goal[...,:22].unflatten(-1,(2,11))
    torch.testing.assert_close(feet[...,:3],position,atol=2e-6,rtol=0.)
    torch.testing.assert_close(feet[...,3:9],rotation,atol=2e-6,rtol=0.)
    flat = WorldModel().to(sim.device)
    flat.load_state_dict(ck["wm"])
    with torch.no_grad(), ref.terrain.bind(terrain):
        previous = flat.step(state,sim.a_prev,normalize_xi(sim.xi))
        current = collect.learner.wm.step(state,sim.a_prev,normalize_xi(sim.xi))
        wm_parity=max(float((old-new).abs().max()) for old,new in zip(previous,current,strict=True))
    assert wm_parity<3e-6
    return dict(reset_root_m=p_err,reset_joint_rad=q_err,reset_sole_m=sole_err,reset_root_matrix=angle_err,
                sole_gap_min_m=float(gap.min()),sole_gap_max_m=float(gap.max()),wm_initial_max=wm_parity)


def replay_row(collect, row, ids):
    from supermimic.mdp import normalize_xi, unflatten_state

    ref, replay = collect.ref, collect.replay
    ticket = collect.snapshots.load(torch.full_like(ids,row),ids)
    fields = {k:x[row,ids] for k,x in replay.data.items()}
    f = fields["f"]
    chosen = ref.entry_terrain[ticket.clip]
    assert torch.equal(chosen,fields["terrain"]) and torch.equal(ticket.episode,fields["episode"])
    ticks = ticket.first[:,None]+torch.arange(67,device=ids.device)
    with ref.terrain.bind(chosen):
        s, after = unflatten_state(fields["s"]),unflatten_state(fields["s1"])
        goal = ref.task.goals.goal(s,f,f,ticket)
        critic = ref.task.critic_features(s,f,normalize_xi(fields["xi"]),command=ticket,ep_step=f)
        reward = ref.task.reward(after,f+1,fields["a"],fields["a_prev"],command=ticket,ep_step=f+1,
                                 a_prev2=fields["a_prev2"],pd_target=fields["pd_target"])
    torch.testing.assert_close(reward,fields["r"],atol=2e-6,rtol=0.)
    ref_data = ticket.sample(ticks,(*REWARD_FIELDS,"elbow_local"))
    return (chosen,ticket.episode,ticket.versions,goal,critic,reward,*ref_data.values())


def gradient_check(collect, original):
    from supermimic.mdp import unflatten_state

    r, ref = collect.replay,collect.ref
    ids = ref.generator.envs
    row = (r.ptr-1)%r.T
    data = {k:x[row,ids] for k,x in r.data.items()}
    ticket = collect.snapshots.load(torch.full_like(ids,row),ids)
    terrain = data["terrain"]
    state = unflatten_state(data["s1"])
    tick = data["f"]+1
    options = dict(command=ticket,ep_step=tick,a_prev2=data["a_prev2"],pd_target=data["pd_target"])
    direction = torch.zeros_like(state[0]); direction[:,2] = 1.
    zero = torch.zeros_like(state[0],requires_grad=True)
    target = make_task(original)
    with ref.terrain.bind(terrain):
        base,terms = ref.task.reward((state[0]+zero,*state[1:]),tick,data["a"],data["a_prev"],True,**options)
        by = ("swing_clearance","contact_schedule","touchdown","stance_position","collision","root_height")
        chosen = [k for k in by if k in terms]
        slope = terrain!=0
        grad = torch.stack([torch.autograd.grad(terms[k][slope].sum(),zero,retain_graph=True)[0][:,2]
                            for k in chosen])
        eps = 5e-5
        def values(sign):
            return ref.task.reward((state[0]+eps*sign*direction,*state[1:]),tick,data["a"],data["a_prev"],True,**options)[1]
        with torch.no_grad():
            a,b = values(1),values(-1)
            finite = torch.stack([(a[k]-b[k])/(2*eps) for k in chosen])
            flat = target.reward(state,tick,data["a"],data["a_prev"],**options)
    torch.testing.assert_close(grad[:,slope],finite[:,slope],atol=.02,rtol=.02)
    parity = float((base.detach()[~slope]-flat[~slope]).abs().max())
    assert parity<2e-6
    return dict(reward_fd_max=float((grad[:,slope]-finite[:,slope]).abs().max()),flat_reward_max=parity)


def memory_mib():
    free,total = torch.cuda.mem_get_info()
    return (total-free)/2**20


def smoke(args,cfg,count,*,factory=create, verify=verify_start, wm_groups=None, terrain_audit=None):
    with factory(args,cfg,count,smoke=True) as (c,ck,original,geometry):
        start = verify(c,ck,original)
        c.sim.perturb_probability = .5
        steps = c.replay.T+12 if count==8 else cfg["warmup_steps"] if count>=256 else 42
        frozen = None
        timer = perf_counter()
        for i in range(steps):
            c.step(audit=i in (0,6,31,steps-1),force_reset=i in (6,23))
            if count==8 and i in (4,5,7):
                row = (c.replay.ptr-1)%c.replay.T
                if i==4:
                    frozen = replay_row(c,row,c.ref.generator.envs[:3])
                elif i==7:
                    after = replay_row(c,4,c.ref.generator.envs[:3])
                    assert all(torch.equal(a,b) for a,b in zip(frozen,after,strict=True))
        if count==8:
            assert c.replay.size==c.replay.T and int(c.snapshots.reclaimed)>0
            replay_row(c,(c.replay.ptr+2)%c.replay.T,c.ref.generator.envs[:3])
            from .m73_assessment import freeze_wm, wm_panel

            fixture = args.output/"wm_validation.pt"
            freeze_wm(c,fixture,groups=None if wm_groups is None else wm_groups(c))
            baseline = wm_panel(c,torch.load(fixture,weights_only=True),0)
            merge_results(args.output/"wm_validation.csv",baseline,("iteration","terrain","horizon"))
        derivatives = gradient_check(c,original) if count==8 else {}
        if count==8 and terrain_audit is not None:
            derivatives.update(terrain_audit(c))
        actor_before={k:v._version for k,v in c.learner.pi.state_dict().items()}
        adaptation = c.learner.update(c.replay,c.snapshots,c.timing,actor=False)
        assert all(c.learner.pi.state_dict()[k]._version==v for k,v in actor_before.items())
        sync = torch.cuda.synchronize
        sync()
        prefill = perf_counter()-timer
        before = c.valid_total
        timer = perf_counter()
        unit = cfg["utd_reference_envs"]/cfg["utd"]/count
        for i in range(8 if count>=256 else 1):
            for _ in range(round((i+1)*unit)-round(i*unit) if count>=256 else 1):
                c.step(actor=True)
            result = c.learner.update(c.replay,c.snapshots,c.timing,actor=True,gradient_audit=i==0)
            if i==0:
                update=float(result["actor_update_norm"])
        sync()
        secs=perf_counter()-timer
        values={name:float(result[name]) for name in ("wm_loss","v_loss","pi_loss","wm_gradnorm","critic_gradnorm","pi_gradnorm")}
        if not all(torch.isfinite(torch.tensor(list(values.values())))) or min(values[k] for k in
                ("wm_gradnorm","critic_gradnorm","pi_gradnorm"))<=0. or update<=0.:
            raise FloatingPointError("三网真实学习更新未通过")
        if c.reference_failures or c.physics_failures or c.valid_total!=count*c.steps:
            raise FloatingPointError(f"混合链路拒绝项 reference={c.reference_failures} physics={c.physics_failures}")
        record = dict(batch=count,steps=c.steps,transitions=c.valid_total,reference_failures=c.reference_failures,
                      physics_failures=c.physics_failures,invalid_replay=count*c.steps-c.valid_total,
                      replay_error=float(c.audit.max()),reclaimed=int(c.snapshots.reclaimed),geometry_error=geometry,
                      terrain_counts=c.counts[1].tolist(),wm_dim=c.learner.wm.in_dim,actor_update=update,
                      adaptation_wm=float(adaptation["wm_loss"]),prefill_s=prefill,seconds=secs,
                      transitions_per_s=(c.valid_total-before)/secs,gpu_used_mib=memory_mib(),
                      torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,**values,**start,**derivatives)
        print(record,flush=True)
        merge_results(args.output/"smoke.csv",[record],("batch",))


@torch.no_grad()
def fault_recovery_smoke(c):
    from unittest.mock import patch
    from warp import to_torch

    sim,replay = c.sim,c.replay
    assert sim.N>=4
    c.fault = None
    c.recover_single_nonfinite = True
    for _ in range(8):
        assert c.step()==sim.N
    row = replay.ptr
    failed = min(60,sim.N-1)
    g = c.ref.generator
    episode = g.ring.episode.clone()
    backend = sim.physics._solver.mjw_data
    buffers = [to_torch(x) for x in (backend.qpos,backend.qvel,backend.qacc_warmstart)]
    advance = sim.advance_physics

    def inject(target):
        result = advance(target)
        # 在真实仿真完成一步后注入单世界故障，同时污染底层状态和读回。
        for buf in buffers:
            buf[failed].fill_(float('nan'))
        sim._solver_overflow[failed] = sim._solver_nefc[failed] = 0
        for field in result:
            field[failed].fill_(float('nan'))
        return result

    with patch.object(sim,"advance_physics",inject):
        assert c.step()==sim.N-1
    assert c.physics_failures==1 and c.reference_failures==0
    assert bool((g.ring.episode==episode+g.envs.eq(failed)).all())
    assert bool(buffers[-1][failed].isfinite().all())
    assert bool((replay.data['ep_step'][row]<0).eq(g.envs.eq(failed)).all())
    assert not bool(replay.imagination_allowed[:row+1,failed].any())
    for _ in range(8):
        assert c.step()==sim.N
        assert all(bool(buf[failed].isfinite().all()) for buf in buffers)
    batch,(rows,envs) = replay.sample_windows(2048,4,return_indices=True)
    assert not bool(((rows==row)&(envs==failed)&batch['mask'].bool()).any())
    _,_,(rows,envs,_) = replay.sample_starts(2048,c.pars.hist,return_indices=True)
    assert not bool(((rows==row)&(envs==failed)).any())

    def rejects(ids, overflow=0):
        before = sim.state()
        after = tuple(x.clone() for x in before)
        for field in after:
            field[ids] = float('nan')
        sim._solver_overflow[ids] = overflow
        sim._solver_nefc[ids] = 0
        try:
            c._validate_collection(before,after,sim.pd_target(sim.a_prev))
        except FloatingPointError:
            return
        raise AssertionError('守卫未拦截不可隔离的物理异常')

    rejects([failed])  # 冷却窗口内再次出现单世界故障。
    c.last_nonfinite = -128
    rejects([0,failed])
    rejects([failed],int(sim._overflow_type.NEFC))
    print(f'M7.3 物理故障回归通过：B{sim.N}，坏行未参与 Replay 采样，局部复位后连续采集 8 步',flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("generator","smoke","eval-smoke","train"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--fault-recovery",action="store_true",help="用 eval-smoke 检查单环境故障隔离")
    args = parser.parse_args()
    if args.fault_recovery and args.mode!="eval-smoke":
        parser.error("--fault-recovery 只适用于 eval-smoke")
    torch.set_num_threads(1)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    with chdir(PROJECT):
        if args.mode=="generator":
            verify_generator(setup()[2],args.device,args.output/"generator.csv")
        elif args.mode=="smoke":
            smoke(args,config(),args.batch)
        elif args.mode=="eval-smoke":
            from .m73_assessment import cycle
            with create(args,config(),args.batch,smoke=True) as (collector,ck,original,_):
                if args.fault_recovery:
                    fault_recovery_smoke(collector)
                    return
                measured=cycle(collector,0,full=False,subset={"D0_0_0","D1_1","D1_6"})
                assert len(measured)==3 and all(r["planned"]>0 and r["steps"]>0 for r in measured)
                # 复现 M7.2 最困难的 5° 起步姿态，只验对齐，不以走完为放行条件。
                ref=collector.ref
                ids=ref.generator.envs[:2]
                five=[next(i for i,e in enumerate(ref.entries) if e.name==name and not e.perturb)
                      for name in ("D2_5","D2_10")]
                clip=ref.generator.fk.index(five)
                collector.sim.place(ids,ref.entry_terrain[clip],ref.reset(ids,clip))
                alignment=verify_start(collector,ck,original)
                merge_results(args.output/"evaluation.csv",measured,("iteration","case","seed"))
                print(f"评估入口：{len(measured)} 组完成；±5° 初态对齐：{alignment}",flush=True)
        else:
            from .m73_training import train
            train(args,config())


if __name__=="__main__":
    main()
