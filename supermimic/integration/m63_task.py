"""多方向课程、不可变 Episode 票据及实际回放样本统计。"""

from functools import partial

import torch

from ..motion import CONTROL_DT as DT
from .m60_training import Collector, OnlineLearner
from .m61_sampling import ANCHORS, MAX_END, MIN_END, schedule
from .m60_task import effective_config
from .m61_task import CountedGenerator, solver_stats
from .m621_task import KIND_FIELD
from .m622_task import ACTIVE_FIELD, CommandClock, DynamicReference, seconds_bounds
from .m63_reference import MODES

SOURCES = ('transition', 'actor', 'critic', 'wm_window', 'wm')
COLUMNS = ('curriculum_stage', 'curriculum_stage_start', 'curriculum_range_fraction',
           'reference_ready_ms', 'reset_refill_ms', 'snapshot_publish_ms', 'command_replan_ms',
           *(f'{mode}/{key}' for mode in MODES for key in ('reset', 'fall', *SOURCES)),
           *(f'active_{mode}/{key}' for mode in MODES[:4] for key in SOURCES),
           'commands/requested', 'commands/effective', 'commands/canceled', 'commands/max_delay_ms')


def describe(group, cfg, ck, pars):
    values = effective_config(group, cfg, ck, pars)
    values.pop('command_probability')
    if cfg.get('generator_revision') == 'F':
        values['reference_provider'] = 'M3.14.1-F'
    return values | dict(
        transitions_per_update=cfg['utd_reference_envs']/pars.utd,
        effective_vector_utd=pars.utd*cfg['num_envs']/cfg['utd_reference_envs'],
        actor_obs_dim=69, actor_goal_dim=320, critic_state_dim=650,
        long_end='time_limit_truncation_with_bootstrap', short_end='four_steps_and_stand',
        reference_capacity_future=86, reference_protected=26)


def mode_of(cmd):
    length, _, yaw = cmd.unbind(-1)
    return torch.where(yaw != 0, torch.where(length == 0, 2, 1), torch.where(length < 0, 3, 0))


def draw_commands(mode, rng, cfg, fraction, signs=None):
    u = torch.rand((len(mode), 4), device=mode.device, generator=rng, dtype=torch.float64)
    bounds = cfg['command_range']
    f0, f1 = bounds['frequency']
    t0, t1 = bounds['turning_frequency']
    s0, s1 = bounds['spin_frequency']
    l0, l1 = bounds['forward_length']
    w0, w1 = bounds['yaw_magnitude']
    base_w = min(w1, cfg['gentle_yaw_magnitude'])
    f = torch.where(mode == 2, s0+(s1-s0)*u[:, 1], f0+(f1-f0)*u[:, 1])
    f = torch.where(mode == 1, t0+(t1-t0)*u[:, 1], f)
    length = l0+(l1-l0)*u[:, 0]
    if 'backward_length' in bounds:
        b0, b1 = bounds['backward_length']
        base_b = max(b0, cfg['gentle_backward_length'])
        backward = base_b+fraction*(b0-base_b)
        backward = backward+(b1-backward)*u[:, 0]
        length = torch.where(mode == 3, backward, length)
    else:
        torch._assert_async((mode < 3).all(), '当前训练范围不允许后退步态')
    high = torch.where(mode == 1, f.new_tensor(bounds['turning_yaw_max']), f.new_tensor(w1))
    yaw_cap = torch.minimum(cfg['yaw_per_step_rad']/((50./f).ceil()*DT), high)
    gentle = yaw_cap.clamp_max(base_w)
    yaw = w0+((gentle+fraction*(yaw_cap-gentle))-w0)*u[:, 2]
    direction = torch.where(u[:, 3] < .5, -1., 1.) if signs is None else signs
    return torch.stack((torch.where(mode == 2, 0., length), f,
                        torch.where((mode == 1) | (mode == 2), direction*yaw, 0.)), -1)


class DirectionClock(CommandClock):
    change_count = 16

    def request(self, ids):
        old = self.g.request[ids]
        source = mode_of(old)
        draw = torch.rand(len(ids), generator=self.what, device=ids.device)
        # 转弯保留一部分左右反向切换，其他情况均改变运动模式。
        count = self.cfg.get('active_mode_count', 4)
        reversible = (source != 0) if count == 3 else (source == 1)
        flip = reversible & (draw < .25)
        shift = torch.randint(1, count, ids.shape, generator=self.what, device=ids.device)
        mode = torch.where(flip, source, (source+shift).remainder(count))
        negative = torch.rand(len(ids), generator=self.what, device=ids.device) < .5
        signs = torch.where(flip, -old[:, 2].sign(), torch.where(negative, -1., 1.))
        commands = draw_commands(mode, self.what, self.cfg, 1., signs)
        self.enqueue(ids, commands, 4*source+mode)


class DirectionCollector(Collector):
    bank_details = None

    def __init__(self, sim, runtime, original, learner, pars, timing, fault, *, cfg, layout,
                 solver_torque=False, start_stage=0):
        self.cfg, self.stage, self.stage_start, self.joint = cfg, start_stage, 0, 0
        self.history_stages = []
        self.recorder = torch.Generator(device=sim.device).manual_seed(cfg['seed']+cfg['duration_seed_offset'])
        self.clip_modes, self.clip_stages, self.stride, self.short_count = layout
        self.short_min_tick = cfg.get('short_min_tick', MIN_END)
        self.probabilities = runtime.commands.new_tensor(cfg['reset_probabilities']).cumsum(dim=-1)
        self.probabilities[:, -1] = 1.
        self.counts_by_stage = {k: self.clip_modes.new_zeros(4, 5) for k in ('reset', 'fall', *SOURCES)}
        self.active_counts = {k: self.clip_modes.new_zeros(4, 4) for k in SOURCES}
        self.replay_modes = self.clip_modes.new_zeros(pars.buffer_steps, sim.N)
        self.anchor_by_env = self.clip_modes.new_zeros(sim.N)
        learner.sample_audit = self.record_sample
        learner.measure_reward_gap = True
        super().__init__(sim, runtime, original, learner, pars, timing, fault, solver_torque=solver_torque)

    @property
    def fraction(self):
        if self.stage == 2:
            return min(1., (self.joint-self.stage_start)/1000)
        return float(self.stage == 3)

    def set_training_phase(self, joint, actor):
        self.joint = joint
        if actor and self.stage == 0:
            self.stage = 1
            self.history_stages.append(dict(stage=1, iteration=joint, accepted='adaptation'))

    def advance_curriculum(self, joint, gate):
        # 评估结果及轮次写入同一个检查点，恢复后重复读取也不会再次推进。
        if self.stage not in (1, 2) or joint < self.cfg['stage_boundaries'][self.stage-1]:
            return False
        if self.stage == 2 and joint < self.stage_start+1000:
            return False
        if self.history_stages and self.history_stages[-1]['iteration'] == joint:
            return False
        previous = self.stage
        accepted = bool(gate.get('accepted'))
        self.history_stages.append(dict(stage=previous, iteration=joint, accepted=accepted, gate=gate))
        if accepted:
            self.stage, self.stage_start = previous+1, joint
            self.joint = joint
        print(f'课程第 {previous} 阶段，联合轮次 {joint}，验收 {accepted}，后续阶段 {self.stage}', flush=True)
        return True

    @torch.no_grad()
    def reset_commands(self, ids, kind, initial_kind, draw):
        cmd = draw_commands(initial_kind, self.recorder, self.cfg, self.fraction)
        anchor = (3*draw[:, 2]).long()
        anchored = (kind == 0) & (draw[:, 1] < .20)
        cmd = torch.where(anchored[:, None], cmd.new_tensor(ANCHORS)[anchor], cmd)
        initial = torch.where(anchored, anchor, 0)
        return cmd, initial

    @torch.no_grad()
    def reset(self, ids, *, dynamic_forward=False):
        draw = torch.rand((len(ids), 5), generator=self.recorder, device=ids.device, dtype=torch.float64)
        kind = (draw[:, :1] >= self.probabilities[self.stage]).sum(1).clamp_max(4)
        dynamic = kind == 4
        active_modes = self.cfg.get('active_mode_count', 4)
        initial_kind = torch.where(dynamic, (active_modes*draw[:, 1]).long(), kind)
        if dynamic_forward:
            kind = torch.full_like(kind, 4)
            dynamic = kind == 4
            initial_kind = torch.zeros_like(kind)
        cmd, initial = self.reset_commands(ids, kind, initial_kind, draw)
        self.anchor_by_env[ids] = initial
        frames = self.sim.motion.clip_start[initial]
        short_end = schedule(cmd[:, 1])[-1]
        fixed_lo, fixed_hi = seconds_bounds(self.cfg['fixed_duration_s'])
        dynamic_lo, dynamic_hi = seconds_bounds(self.cfg['dynamic_duration_s'])
        lo = torch.where(dynamic, dynamic_lo, fixed_lo)
        hi = torch.where(dynamic, dynamic_hi, fixed_hi)
        due = (draw[:, 4]*(hi-lo+1)).long()+lo
        long = dynamic | (draw[:, 3] < self.cfg['fixed_long_probability'][self.stage])
        slot = torch.where(long, self.short_count+due-fixed_lo, short_end-self.short_min_tick)
        clips = (self.stage*5+kind)*self.stride+slot
        self.sim.reset(ids, frames)
        nominal = self.sim.motion.ref_state(frames)
        with self.timing.phase('multidirectional_reset'):
            failed = self.ref.reset(ids, clips, nominal, commands=cmd)
        self.sim.f[ids] = 0
        self.counts_by_stage['reset'][self.stage].scatter_add_(0, kind, torch.ones_like(kind))
        return failed

    @torch.no_grad()
    def record_transition(self, ticket, f, end, fall, terms, *, timeout=None, valid=None):
        g = self.ref.generator
        slot = f.remainder(g.ring.capacity)
        command = g.ring.frames.data[ACTIVE_FIELD][ticket.envs, slot]
        kind = g.gait_history.data[KIND_FIELD][ticket.envs, slot]
        # 初始准备与末步静止仍归入所在运动任务，动态步使用发布节点的活动指令。
        active = mode_of(torch.where(((kind == 1) | (kind == 2))[:, None], command, g.request[ticket.envs]))
        self.replay_modes[(self.replay.ptr-1) % self.pars.buffer_steps].copy_(active)
        self.record('transition', ticket.clip, active, valid)
        index = 5*self.clip_stages[ticket.clip]+self.clip_modes[ticket.clip]
        self.counts_by_stage['fall'].flatten().scatter_add_(0, index, fall.long())
        self.counts.scatter_add_(0, self.anchor_by_env, torch.ones_like(f) if valid is None else valid.long())

    def record(self, name, clips, active, weights=None):
        # WM 窗的掩码可含空槽。索引先限位，零权重随后不计入分布。
        clips = clips.clamp_min(0)
        stage = self.clip_stages[clips]
        weights = torch.ones_like(active) if weights is None else weights.long()
        self.counts_by_stage[name].flatten().scatter_add_(
            0, (5*stage+self.clip_modes[clips]).flatten(), weights.flatten())
        self.active_counts[name].flatten().scatter_add_(0, (4*stage+active).flatten(), weights.flatten())

    def record_sample(self, name, clips, weights=None, *, index, actor=True):
        active = self.replay_modes[index]
        if name == 'wm':
            self.record('wm', clips, active, weights)
            self.record('wm_window', clips[:, 0], active[:, 0])
        else:
            self.record('critic', clips, active)
            if actor:
                self.record('actor', clips, active)

    def sampling_state(self):
        return dict(stage=self.stage, stage_start=self.stage_start, joint=self.joint, history=self.history_stages,
                    resets=self.recorder.get_state(), counts=self.counts_by_stage, active=self.active_counts,
                    clock=self.ref.clock.state())

    def restore_sampling(self, saved):
        self.stage, self.stage_start, self.joint = saved['stage'], saved['stage_start'], saved['joint']
        self.history_stages = saved['history']
        self.recorder.set_state(saved['resets'].cpu())
        for key, x in self.counts_by_stage.items():
            x.copy_(saved['counts'][key])
        for key, x in self.active_counts.items():
            x.copy_(saved['active'][key])
        self.ref.clock.restore(saved['clock'])

    def metrics(self):
        values = super().metrics()
        counts = {k: x.tolist() for k, x in self.counts_by_stage.items()}
        active = {k: x.tolist() for k, x in self.active_counts.items()}
        clock = self.ref.clock.report()
        ratios = {k: [[v/max(1, sum(row)) for v in row] for row in rows]
                  for k, rows in counts.items()}
        active_ratios = {k: [[v/max(1, sum(row)) for v in row] for row in rows]
                         for k, rows in active.items()}
        values.update(solver_stats(self.ref.generator, values['valid_transitions']))
        values.update(curriculum_stage=self.stage, curriculum_stage_start=self.stage_start,
                      curriculum_range_fraction=self.fraction, command_distribution=clock,
                      gait_distribution=dict(counts=counts, active=active, ratios=ratios, active_ratios=active_ratios,
                                             modes=list(MODES),
                                             history=self.history_stages, commands=clock))
        for label, by_stage in counts.items():
            values.update({f'{mode}/{label}': sum(row[i] for row in by_stage) for i, mode in enumerate(MODES)})
        for label, by_stage in active.items():
            values.update({f'active_{mode}/{label}': sum(row[i] for row in by_stage)
                           for i, mode in enumerate(MODES[:4])})
        values.update({f'commands/{label}': sum(clock[label]) for label in ('requested', 'effective', 'canceled')})
        values['commands/max_delay_ms'] = clock['max_delay_ms']
        return values


def setup_collector(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque, *, start_stage=0,
                    reference_type=DynamicReference, collector_type=DirectionCollector, generator_class=CountedGenerator,
                    clock_type=DirectionClock):
    device = motion.q.device
    # 票据编码采样阶段、运动类别与结束 Tick，重置或改令不会重写旧票据。
    short = torch.arange(cfg.get('short_min_tick', MIN_END), cfg.get('short_max_tick', MAX_END)+1, device=device)
    lo = seconds_bounds(cfg['fixed_duration_s'])[0]
    hi = seconds_bounds(cfg['dynamic_duration_s'])[1]
    durations = torch.cat((short, torch.arange(lo, hi+1, device=device)))
    stride = len(durations)
    size = 4*5
    bounds = durations.repeat(size)
    finite = (torch.arange(stride, device=device) < len(short)).repeat(size)
    clip_modes = torch.arange(size, device=device).repeat_interleave(stride).remainder(5)
    clip_stages = torch.arange(size, device=device).repeat_interleave(stride)//5
    gtype = partial(generator_class, graph_slots=cfg['graph_cache_slots'])
    runtime = reference_type(original, motion, cpu, sim.N, device, ANCHORS, bounds, finite,
                               generator_type=gtype, kinds=torch.where(clip_modes == 4, 2, 0),
                               clock_type=clock_type, cfg=cfg, timing=timing)
    learner = OnlineLearner(runtime.task, ck, pars, cfg)
    return collector_type(sim, runtime, original, learner, pars, timing, fault, cfg=cfg,
                              layout=(clip_modes, clip_stages, stride, len(short)), solver_torque=solver_torque,
                              start_stage=start_stage)
