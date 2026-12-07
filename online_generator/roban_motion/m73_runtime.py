"""真实 Newton 采集、混合地形条件、不可变三维快照及训练更新。"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from supermimic.buffer import ReplayBuffer
from supermimic.integration.m50_task import MultiReferenceSim
from supermimic.integration.m60_task import ELBOW, ElbowCache, EpisodeProvider, EpisodeSnapshots
from supermimic.integration.m60_training import OnlineLearner, episode_flags
from supermimic.integration.m61_sampling import schedule
from supermimic.mdp import flatten_state, normalize_xi, unflatten_state
from supermimic.networks import RunningNorm
from supermimic.rotations import quat_to_mat

from .m311_online import ReferenceFrame
from .m311_replay import snapshot_values
from .m313_reference import FUTURE, WIDTH, StaticBank, encode, from_legacy
from .m313_reward import make_task
from .m313_training import _record_audit, checked_physics
from .m71_experiments import make_generator
from .m72_bridge import TerrainReward, _conditioned_wm
from .m72_online import RefinedTerrainGenerator
from .m73_domain import GROUPS, TERRAINS, TERRAIN_VERSION, origins, plan


class TerrainBatch(TerrainReward):
    def __init__(self, generator, task):
        super().__init__(generator, task)
        self.active = None

    @contextmanager
    def bind(self, ids):
        old, self.active = self.active, ids
        try:
            yield
        finally:
            self.active = old

    def terrain_ids(self, shape, device):
        if self.active is None or shape[0] % len(self.active):
            raise RuntimeError("地形查询缺少当前批的不可变采集条件")
        # 想象 Reward 的时间维在批次外侧展开，每步使用同一组地形。
        ids = self.active.repeat(shape[0]//len(self.active))
        return ids.reshape(-1, *([1]*(len(shape)-1))).expand(shape)

    def flat_rows(self, shape, device):
        return self.terrain_ids(shape,device) == 0


class TerrainCache(ElbowCache):
    @torch.no_grad()
    def prepare(self, envs):
        g, ring = self.g, self.g.ring
        ticks = ring.head[envs,None]+self.offsets
        slots = ticks.remainder(ring.capacity)
        ids = envs[:,None]
        versions = ring.slot_version[ids,slots]
        tags = torch.stack((ring.episode[ids].expand_as(ticks),ticks,versions),-1)
        quality = ring.frames.data[ReferenceFrame._fields.index("quality")]
        valid = (ring.slot_tick[ids,slots]==ticks) & (ticks<=ring.tail[ids]) & quality[ids,slots]
        torch._assert_async(valid.all(), "训练缓存读取到未承诺的参考")
        row,col = (self.tags[ids,slots]!=tags).any(-1).nonzero(as_tuple=True)
        if len(row):
            env, tick = envs[row], ticks[row,col]
            frame = ring.frames.read(env,tick)
            value = snapshot_values(frame,*g.snapshot_foot_data(env,tick))
            previous = (tick-1).clamp_min(0).remainder(ring.capacity)
            old = ring.frames.data[ReferenceFrame._fields.index("foot_position")][env,previous].float()
            packed = encode(from_legacy(value,(tick,old),self.kin,self.feet,self.hands,self.landing_seconds))
            self.data[env,slots[row,col]] = torch.cat((packed,self.kin.elbow.flatten(-2).float()),-1)
            self.tags[env,slots[row,col]] = tags[row,col]
            self.computed += len(row)
        self.requested += ticks.numel()
        return versions


@dataclass(frozen=True)
class Entry:
    terrain: int
    command: tuple
    seconds: int = 0
    dynamic: bool = False
    name: str = ""
    seed: int = 0
    perturb: bool = False


class Runtime:
    terrain_version = TERRAIN_VERSION
    groups = GROUPS
    terrain_batch_type = TerrainBatch

    def __init__(self, cpu, motion, original, count, entries, device, *, generator_type=RefinedTerrainGenerator,
                 terrain_cases=None, terrain_group_ids=None, terrain_bank=None):
        self.entries = tuple(entries)
        initial = [plan("",i,(.16,1.,0.),245) for i in range(len(TERRAINS))] if terrain_cases is None else terrain_cases
        # 地形目录独立于环境数，B8 也可复位到目录任意已验收地形。
        from .terrain import AnalyticTerrain
        bank = terrain_bank if terrain_bank is not None else AnalyticTerrain(
            [c.surface for c in initial],levels=[c.levels for c in initial])
        self.generator = make_generator(cpu,[initial[0]]*count,device,terrain=bank,
                                        generator_type=generator_type)
        g = self.generator
        self.terrain = self.terrain_batch_type(g,original)
        self.task = make_task(original,terrain=self.terrain)
        self.commands = g.fk.tensor([x.command for x in entries])
        self.entry_terrain = g.fk.index([x.terrain for x in entries])
        self.terrain_groups = g.fk.index([GROUPS.index(x[0]) for x in TERRAINS] if terrain_group_ids is None else terrain_group_ids)
        self.dynamic = torch.tensor([x.dynamic for x in entries],device=device)
        duration = g.fk.index([x.seconds for x in entries])
        _, touchdown, end = schedule(self.commands[:,1])
        self.finite = duration==0
        self.lengths = torch.where(self.finite,end,50*duration)
        # 保护窗结束于第三次触地之前，原状态机自行产生第四次收步。
        self.stop_tick = touchdown[:,2]-g.protect-1
        self.bank = StaticBank(self.commands.new_empty((0,WIDTH+6)).float(),self.lengths*0,self.lengths,
                               online_semantics=True)
        self.provider = EpisodeProvider(self.bank,TerrainCache(g,self.task.kin,motion,original),
                                        self.finite,count,device)
        self.next_change = torch.zeros_like(g.envs)
        self.switches = torch.zeros_like(g.envs)
        self.command_lanes = None

    def reset(self, ids, clip):
        g = self.generator
        terrain = self.entry_terrain[clip]
        self.provider.reset(ids,clip,torch.ones_like(ids,dtype=torch.bool))
        g.reset(ids,gait_commands=self.commands[clip],terrain_ids=terrain)
        self.next_change[ids] = 210+(ids*17+self.provider.episode[ids]*13).remainder(81)
        self.switches[ids] = 0
        f = g.ring.frames.read(ids,g.ring.head[ids])
        return (f.root_position.float(),quat_to_mat(f.root_orientation.float()),f.root_velocity.float(),
                f.root_angular_velocity.float(),f.joint_position.float(),f.joint_velocity.float())

    def commands_now(self, running):
        g, clips = self.generator, self.provider.clips
        stop = g.envs[running & self.finite[clips] & (g.ring.head==self.stop_tick[clips])]
        if len(stop):
            g.set_commands(stop,g.request[stop]*0)
        change = g.envs[running & self.dynamic[clips] & (g.ring.head==self.next_change)
                        & (g.ring.head+180<self.lengths[clips])]
        if len(change):
            index = self.switches[change]
            lanes = change if self.command_lanes is None else self.command_lanes[change]
            saved = self.commands[clips[change]]
            flat = self.entry_terrain[clips[change]]==0
            choices = g.fk.tensor(((.17,1.10,0.),(.16,1.,.15),(0.,1.10,-.15),(.16,1.,-.15),(0.,1.10,.15)))
            slope = torch.stack((torch.where(index.remainder(2)==0,.12,.16).to(saved),
                                 torch.where(index.remainder(2)==0,.85,1.).to(saved), saved[:,2]*0),-1)
            cmd = torch.where(flat[:,None],choices[(lanes+index+1).remainder(len(choices))],slope)
            g.set_commands(change,cmd)
            self.switches[change] += 1
            self.next_change[change] += 205+(lanes*19+index*23).remainder(91)

    def advance(self, running):
        self.generator.step_training(running,refill=False)
        self.commands_now(running)
        return self.generator.ensure_future()


class TerrainSim(MultiReferenceSim):
    def __init__(self, *args, **kwargs):
        self.reset_pose = None
        super().__init__(*args,**kwargs)
        self.tile_origins = origins(self.device)
        self.perturb_probability, self.perturb_scale = .5, 1.

    def place(self, ids, terrain, state):
        self.scene.env_origins[ids] = self.tile_origins[terrain]
        self.reset_pose = state
        try:
            self.reset(ids,self.motion.clip_start[0].expand_as(ids))
        finally:
            self.reset_pose = None

    def prepare_motion_reset(self, state, frames):
        return super().prepare_motion_reset(state if self.reset_pose is None else self.reset_pose,frames)


def _finite_physics_rows(state):
    return torch.cat(tuple(x.flatten(1) for x in state),dim=1).isfinite().all(dim=1)


class TerrainReplay(ReplayBuffer):
    def __init__(self, steps, count, device):
        super().__init__(steps,count,device,action_context=True)
        for name in ("terrain", "terrain_version", "episode"):
            self.fields[name] = ((),torch.long)
            self.data[name] = torch.empty((steps,count),dtype=torch.long,device=device)

    def sample_windows(self, *args, return_indices=False, **kwargs):
        batch,(rows,envs) = super().sample_windows(*args,return_indices=True,**kwargs)
        valid = batch["mask"].bool()
        for name in ("terrain", "terrain_version", "episode"):
            values = self.data[name][rows,envs]
            torch._assert_async(((values==values[:,:1])|~valid).all(), "WM 有效时间窗跨越地形版本或 Episode")
            batch[name] = values[:,0]
        # 被屏蔽的窗口尾部不使用其他 Episode 的物理输入。
        for name in ("s1", "a_exec", "xi"):
            value = batch[name]
            batch[name] = torch.where(valid[...,None],value,value[:,:1])
        return (batch,(rows,envs)) if return_indices else batch

    def sample_starts(self, *args, return_indices=False, **kwargs):
        values, history,(row,env,previous) = super().sample_starts(*args,return_indices=True,**kwargs)
        for name in ("episode","terrain","terrain_version"):
            current = self.data[name][row,env]
            old = self.data[name][previous,env[:,None]]
            torch._assert_async((old==current[:,None]).all(), "Actor 历史跨越地形版本或 Episode")
            values[name] = current
        return (values,history,(row,env,previous)) if return_indices else (values,history)


class TerrainNorm(RunningNorm):
    def __init__(self, old):
        super().__init__(old.mean.numel(),max_count=old.max_count,eps=old.eps)
        self.to(old.mean.device)
        self.load_state_dict(old.state_dict())
        self.register_buffer("terrain_count",self.count.new_zeros(()))

    @torch.no_grad()
    def update(self, x):
        x = x.flatten(0,-2).float()
        for cols,count in ((slice(0,101),self.count),(slice(101,None),self.terrain_count)):
            if count >= self.max_count:
                continue
            values = x[:,cols]
            n = len(values)
            m, v = values.mean(0),values.var(0,unbiased=False)
            delta, total = m-self.mean[cols],count+n
            self.mean[cols] += delta*n/total
            self.var[cols] = (self.var[cols]*count + v*n + delta.square()*count*n/total)/total
            count.copy_(total)


class Learner(OnlineLearner):
    def __init__(self, runtime, saved, pars, config):
        if "in_norm.terrain_count" in saved["wm"]:
            # 恢复 109 维已有统计；构造 Optimizer 时仍只传模型张量。
            state = {k:v for k,v in saved["wm"].items() if k!="in_norm.terrain_count"}
        else:
            state = _conditioned_wm(saved,runtime.terrain,runtime.commands.device).state_dict()
        super().__init__(runtime.task,saved | {"wm":state},pars,config)
        self.wm.in_norm = TerrainNorm(self.wm.in_norm)
        if "in_norm.terrain_count" in saved["wm"]:
            self.wm.in_norm.load_state_dict({k.removeprefix("in_norm."):v for k,v in saved["wm"].items()
                                            if k.startswith("in_norm.")})
        self.runtime = runtime
        self.sample_counts = runtime.generator.envs.new_zeros((4,len(runtime.groups)))
        self.sample_audit = self.audit_sample

    def audit_sample(self, mode, clip, mask=None, index=None, actor=True):
        group = self.runtime.terrain_groups[self.runtime.entry_terrain[clip]]
        ones = torch.ones_like(group)
        if mode=="wm":
            self.sample_counts[0].scatter_add_(0,group[:,0],ones[:,0])
            self.sample_counts[1].scatter_add_(0,group[:,0],mask.sum(1).long())
        else:
            if actor:
                self.sample_counts[2].scatter_add_(0,group,ones)
            self.sample_counts[3].scatter_add_(0,group,ones)

    def world_loss(self, window):
        with self.runtime.terrain.bind(window["terrain"]):
            return super().world_loss(window)

    def simulation(self, start, history, ticket, end, *, task=None):
        with self.runtime.terrain.bind(self.runtime.entry_terrain[ticket.clip]):
            return super().simulation(start,history,ticket,end,task=task)


class Collection:
    snapshot_type = EpisodeSnapshots

    def __init__(self, sim, runtime, learner, pars, timing, sample, fault):
        self.sim,self.ref,self.learner,self.pars = sim,runtime,learner,pars
        self.task,self.timing,self.sample,self.fault = runtime.task,timing,sample,fault
        self.replay = TerrainReplay(pars.buffer_steps,sim.N,sim.device)
        self.snapshots = self.snapshot_type(runtime.provider,pars.buffer_steps)
        self.replay.imagination_allowed = torch.ones_like(self.replay.data["done"])
        g = runtime.generator
        self.history = torch.zeros(sim.N,pars.hist,self.task.obs_dim,device=sim.device)
        self.counts = g.envs.new_zeros((5,len(runtime.groups)))
        self.metric_sums = torch.zeros(3,device=sim.device,dtype=torch.float64)
        self.audit = torch.zeros(5,device=sim.device)
        self.steps = self.valid_total = self.physics_failures = self.reference_failures = 0
        self.recover_single_nonfinite = False
        self.last_nonfinite = -128
        self.reset(g.envs)

    def reset(self, ids, *, different=False):
        old = self.ref.provider.clips[ids]
        clip = self.sample(ids,old,different)
        initial = self.ref.reset(ids,clip)
        terrain = self.ref.entry_terrain[clip]
        self.sim.place(ids,terrain,initial)
        self.sim.f[ids] = 0
        group = self.ref.terrain_groups[terrain]
        self.counts[0].scatter_add_(0,group,torch.ones_like(group))

    def _fault(self, ticket, failed, cause, before, after, *, action=None, pd=None):
        if self.fault is not None and not self.fault.is_file():
            from supermimic.integration.m60_training import save_checkpoint

            g = self.ref.generator
            save_checkpoint(self.fault,dict(reason=cause,control=self.steps,env=failed.cpu(),
                terrain=g.terrain_ids[failed].cpu(),episode=ticket.episode[failed].cpu(),
                clock=ticket.first[failed].cpu(),versions=ticket.versions[failed].cpu(),
                cmd=g.request[failed].cpu(),
                action=None if action is None else action[failed].cpu(),
                pd=None if pd is None else pd[failed].cpu(),
                failure=g.motion_failure[failed].cpu(),before=flatten_state(before)[failed].cpu(),
                after=flatten_state(after)[failed].cpu()))

    def _validate_collection(self, before, after, target):
        sim, strict = self.sim,self.sim.validate_physics_step
        if self.steps-self.last_nonfinite < 128 or sim._solver_overflow is None or sim.N < 2:
            return strict(before,after,target)
        good = _finite_physics_rows(after)
        if bool(good.all()):
            return strict(before,after,target)
        bad = (~good).nonzero(as_tuple=True)[0]
        # 只允许与本次故障相符的孤立非有限行；其余情况交给原 M4 检查。
        if len(bad)!=1 or sim.physics._solver.update_data_interval!=1 or not bool(
                (sim._solver_overflow[bad]==0).all() & (sim._solver_nefc[bad]==0).all()
                                  & _finite_physics_rows(before).all() & target.isfinite().all()):
            return strict(before,after,target)
        checked = tuple(x.clone() for x in after)
        for x, start in zip(checked,before,strict=True):
            x[bad] = start[bad]
        if strict(before,checked,target) is not None:
            return strict(before,after,target)
        self.last_nonfinite = self.steps
        return good

    def policy_action(self, packed_state, terrain, history, goal):
        return self.learner.pi(history, goal, action_noise=self.pars.action_noise)

    def record_reward(self, terms, valid, clip):
        pass

    @torch.no_grad()
    def step(self, *, actor=False, audit=False, force_reset=False):
        sim,ref,task,timing = self.sim,self.ref,self.task,self.timing
        g = ref.generator
        with timing.phase("reference_window"):
            ready = g.ensure_future()
            if not bool(ready.all()):
                raise FloatingPointError(f"复位后的未来窗未通过，{g.failures()[:8]}")
            before = sim.state()
            packed = flatten_state(before)
            clock,previous,xi = sim.ep_step.clone(),sim.a_prev.clone(),sim.xi
            ticket = ref.provider.issue(clock)
        terrain = ref.entry_terrain[ticket.clip]
        with timing.phase("actor"):
            obs = task.add_noise(task.goals.obs(task,before,previous,xi,clock,ticket))
            goal = task.goals.goal(before,clock,clock,ticket)
            self.history = torch.where((clock==0)[:,None,None],obs[:,None],
                                       torch.cat((self.history[:,1:],obs[:,None]),1))
            policy = self.learner.pi
            if actor:
                policy.obs_norm.update(obs)
                policy.goal_norm.update(goal)
            action = self.policy_action(packed,terrain,self.history,goal)
            pd = sim.pd_target(action)
        with timing.phase("newton"):
            try:
                validator = self._validate_collection if self.recover_single_nonfinite else None
                after,good = checked_physics(sim,before,pd,isolate_recoverable=True,validator=validator)
            except FloatingPointError:
                self._fault(ticket,g.envs,"physics_fatal",before,sim.state(),action=action,pd=pd)
                raise
        if good is None:
            good = torch.ones_like(ready)
        failed = g.envs[~good]
        isolated = self.last_nonfinite==self.steps
        failed_command = g.request[failed] if isolated else None
        self.physics_failures += len(failed)
        if len(failed):
            self._fault(ticket,failed,"physics_nonfinite" if isolated else "physics",before,after,action=action,pd=pd)
            after = tuple(torch.where(good.reshape(-1,*([1]*(x.ndim-1))),x,old)
                          for x,old in zip(after,before,strict=True))
        with timing.phase("reward"), ref.terrain.bind(terrain):
            context, fields = sim.action_context(pd,previous)
            saved = flatten_state(after)
            af = unflatten_state(saved)
            reward,terms = task.reward(af,clock+1,action,previous,terms=True,command=ticket,ep_step=clock+1,**context)
            fall = task.termination(after,clock+1)&good
            end, timeout, reset = episode_flags(clock+1,ref.lengths[ticket.clip],ref.finite[ticket.clip],
                                                fall,(g.envs==0)&force_reset)
            reset |= ~good
            torch._assert_async(saved.isfinite().all() & reward.isfinite().all(), "状态或 Reward 非有限")
        with timing.phase("snapshot"):
            row = self.replay.ptr
            self.snapshots.add(ticket)
            if audit:
                restored = self.snapshots.load(torch.full_like(clock,row),g.envs)
                recover = ref.entry_terrain[restored.clip]
                with ref.terrain.bind(recover):
                    parity = _record_audit(task,ticket,restored,before,af,clock,clock,xi,action,previous,context,goal,reward)
                parity = torch.cat((parity,(restored.versions!=ticket.versions).any()[None],
                                    (terrain!=recover).any()[None]))
                torch._assert_async((parity<=2e-6).all(), "历史复位票据或版本不一致")
                self.audit = torch.maximum(self.audit,parity)
        with timing.phase("reference_advance"):
            ready = ref.advance(~reset)
        unavailable = g.envs[(~reset)&~ready]
        self.reference_failures += len(unavailable)
        if len(unavailable):
            self._fault(ticket,unavailable,"reference",before,after,action=action,pd=pd)
        valid = good & (reset | ready)
        reset |= ~valid
        self.replay.imagination_allowed[row].fill_(True)
        invalid = g.envs[~valid]
        if len(invalid):
            recent = (row-torch.arange(self.pars.horizon,device=sim.device))%self.replay.T
            same = self.snapshots.keys[recent[:,None],invalid,1]==ticket.episode[invalid]
            self.replay.imagination_allowed[recent[:,None],invalid] &= ~same
            self.replay.imagination_allowed[row,invalid] = False
        self.replay.add(dict(s=packed,s1=saved,f=clock,ep_step=clock,xi=xi,a=action,
                             a_prev=previous,r=reward,term=fall,done=reset,timeout=timeout&valid,valid=valid,
                             terrain=terrain,terrain_version=torch.full_like(terrain,ref.terrain_version),
                             episode=ticket.episode,**fields))
        observer = getattr(self, "rollout_observer", None)
        if observer is not None:
            with timing.phase("coverage"):
                observer.transition(ticket,clock,valid,dict(natural_completion=end&valid,fall=fall,
                    time_limit=timeout&valid&~((g.envs==0)&force_reset),
                    manual_reset=timeout&valid&((g.envs==0)&force_reset),
                    reference_fault=good&~valid,physics_fault=~good))
        with timing.phase("normalizer"), ref.terrain.bind(terrain[valid]):
            wm = self.learner.wm
            count = int(valid.sum())
            if count:
                start = tuple(x[valid] for x in before)
                wm.in_norm.update(wm.inputs(start,fields["a_exec"][valid],normalize_xi(xi[valid])))
                wm.out_norm.update(wm.targets(start,tuple(x[valid] for x in af)))
        group = ref.terrain_groups[terrain]
        for dest, data in zip(self.counts[1:],(valid,(clock+1)*(valid&reset),valid&reset,valid&fall),strict=True):
            dest.scatter_add_(0,group,data.long())
        self.metric_sums += torch.stack((reward[valid].sum(),terms["foot_rmse"][valid].square().sum(),
                                        terms["root_position_error"][valid].square().sum()))
        self.record_reward(terms, valid, ticket.clip)
        self.valid_total += count
        sim.ep_step,sim.f,sim.a_prev = clock+1,clock+1,action.clone()
        if bool(reset.any()):
            self.reset(g.envs[reset],different=force_reset)
        if isolated:
            from warp import to_torch

            # 复位立即写回 Newton 状态并清空暖启动；MJWarp 在下一子步读取复位位姿。
            warmstart = to_torch(sim.physics._solver.mjw_data.qacc_warmstart)
            if not bool(_finite_physics_rows(tuple(x[failed] for x in sim.state())).all()
                        & warmstart[failed].isfinite().all() & (sim.ep_step[failed]==0).all()):
                raise FloatingPointError(f"M7.3 Newton 局部复位后仍异常：env={failed.tolist()}")
            print(f"M7.3 隔离并复位 Newton 非有限行：control={self.steps+1} env={failed.tolist()} "
                  f"terrain={terrain[failed].tolist()} episode={ticket.episode[failed].tolist()} "
                  f"tick={(clock[failed]+1).tolist()} command={failed_command.tolist()} "
                  f"action_abs_max={float(action[failed].abs().max()):.4g}",flush=True)
        self.steps += 1
        return count
