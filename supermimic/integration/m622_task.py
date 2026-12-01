"""动态训练的独立时钟、重规划队列与回放采样统计。"""

from functools import partial
import json

import torch

from roban_motion.m311_online import ReferenceFrame

from ..motion import CONTROL_DT as DT
from .m50_reference import REPO
from .m60_task import OnlineReference, ReferenceGenerationError
from .m60_training import OnlineLearner
from .m61_sampling import ANCHORS, HIGH, LOW, N_BINS, bins, episode_ids, episode_metadata, frequency_at_end
from .m61_task import CountedGenerator
from .m621_task import EXTRA_COLUMNS as MIXED_COLUMNS, MixedCollector, STAGES
from .m621_task import config_for as mixed_config, effective_config as mixed_effective


OUTPUT = REPO/'outputs/m6_2_2'
RUN = 'online_dynamic'
KINDS = ('short', 'fixed', 'dynamic')
CHANGES = ('length', 'frequency', 'both')
ACTIVE_FIELD = ReferenceFrame._fields.index('active_command')
COLUMNS = (*MIXED_COLUMNS, 'real_rew_at_actor_starts', 'imag_real_reward_gap', 'command_replan_ms',
           *(f'{kind}/{stage}' for kind in KINDS for stage in ('reset', *STAGES)),
           *(f'commands/{k}' for k in ('requested', 'published', 'effective', 'canceled', 'pending',
                                     'effective_delay_ms', 'max_delay_ms')))


def config_for(*, envs=None, joint=None, seed=None):
    cfg = mixed_config(envs=envs, seed=seed)
    cfg.update(json.loads((REPO/'configs/roban/m6/m6_2_2.json').read_text()))
    cfg.pop('long_probability')
    cfg.pop('first_joint_budget')
    if joint is not None:
        cfg['joint_iterations'] = joint
    if not 1 <= cfg['joint_iterations'] <= cfg['max_joint_iterations']:
        raise ValueError('联合轮次需在 1–6000')
    return cfg


def effective_config(group, cfg, ck, pars):
    return mixed_effective(group, cfg, ck, pars) | dict(
        reference_capacity_future=86, reference_protected=26, command_change_probability=[1/3]*3,
        command_interval_seed=cfg['seed']+cfg['schedule_seed_offset'],
        command_change_seed=cfg['seed']+cfg['change_seed_offset'],
        command_queue='每环境一条待生效命令，到期重新装填，跌倒或复位时取消并计数',
        command_bin_statistics='初始指令分箱，改令与实际生效另计',
        sweep_tail='尾次请求至 Episode 时限至少 3.6 秒')


def seconds_bounds(values):
    return tuple(round(s/DT) for s in values)


def sample_episode(n, rng, cfg):
    u = torch.rand((n, 2), generator=rng, device=rng.device, dtype=torch.float64)
    p, fixed, _ = cfg['episode_probabilities']
    mode = (u[:, 0] >= p).long()+(u[:, 0] >= p+fixed).long()
    low, high = cfg['long_duration_s']
    seconds = low+(high-low)*u[:, 1]
    return mode, seconds, (seconds/DT).round().long()


def intervals(n, rng, cfg):
    lo, hi = seconds_bounds(cfg['command_interval_s'])
    return torch.randint(lo, hi+1, (n,), generator=rng, device=rng.device)


def changed_parameters(previous, rng, minimum, kind=None):
    # 在去除旧指令附近死区后对剩余区间等密度采样，两个参数独立抽取。
    u = torch.rand((len(previous), 3), device=previous.device, generator=rng, dtype=previous.dtype)
    low, high, margin = (previous.new_tensor(x) for x in (LOW, HIGH, minimum))
    old = previous[:, :2]
    left = (old-margin-low).clamp_min(0.)
    right = (high-old-margin).clamp_min(0.)
    sample = u[:, :2]*(left+right)
    new = torch.where(sample < left, low+sample, old+margin+sample-left).clamp(low, high)
    kind = (u[:, 2]*len(CHANGES)).long() if kind is None else kind
    command = previous.clone()
    command[:, :2] = torch.where(torch.stack((kind != 1, kind != 0), -1), new, old)
    return command, kind


def episode_table(device, cfg):
    short_end, request, effective, category = episode_metadata(device)
    lo, hi = seconds_bounds(cfg['long_duration_s'])
    count = hi-lo+1
    labels = (3+N_BINS**2)*N_BINS
    labels = torch.arange(labels, device=device).repeat_interleave(count)
    end = torch.arange(lo, hi+1, device=device).repeat(len(labels)//count)
    category_id = labels//N_BINS
    req = torch.where(category_id < 3, request[category_id.clamp_max(2)], category_id-3)
    eff = labels.remainder(N_BINS)*N_BINS+req.remainder(N_BINS)
    def add(orig, other):
        return torch.cat((orig, other, other))
    kind = torch.cat((torch.zeros_like(short_end), torch.ones_like(end), torch.full_like(end, 2)))
    return len(short_end), len(end), kind, add(short_end, end), (
        add(request, req), add(effective, eff), add(category, category_id.clamp_max(3)))


def episode_id(mode, duration, short_end, category, requested, offset, stride, cfg):
    lo, hi = seconds_bounds(cfg['long_duration_s'])
    freq = frequency_at_end(short_end)
    applied = bins(freq.new_full(freq.shape, LOW[0]), freq)//N_BINS
    label = torch.where(category < 3, category, requested+3)
    long = offset+(mode-1)*stride+(label*N_BINS+applied)*(hi-lo+1)+duration-lo
    return torch.where(mode == 0, episode_ids(category, requested, short_end), long), torch.where(
        mode == 0, short_end, duration)


class CommandClock:
    change_count = len(CHANGES)

    def __init__(self, generator, cfg):
        self.g, self.cfg = generator, cfg
        ids = generator.envs
        self.when = torch.Generator(device=ids.device).manual_seed(cfg['seed']+cfg['schedule_seed_offset'])
        self.what = torch.Generator(device=ids.device).manual_seed(cfg['seed']+cfg['change_seed_offset'])
        self.due = torch.full_like(ids, -1)
        self.pending = self.due.clone()
        self.version = self.due.clone()
        self.change = torch.zeros_like(ids)
        self.limit = torch.zeros_like(ids)
        self.counts = ids.new_zeros((4, self.change_count))
        self.direction = ids.new_zeros(9)
        self.delays = ids.new_zeros((self.change_count, generator.future+generator.protect+generator.refill+1))
        self.tail = round(cfg['command_tail_s']/DT)

    def reset(self, ids, end, mode):
        canceled = self.pending[ids] >= 0
        self.counts[3].scatter_add_(0, self.change[ids], canceled.long())
        self.pending[ids] = -1
        self.limit[ids] = end-self.tail
        start = intervals(len(ids), self.when, self.cfg)
        self.due[ids] = torch.where(mode == 2, start, -1)

    def consume(self, running):
        g, ids = self.g, self.g.envs
        tick = g.ring.head
        elapsed = tick-self.pending
        slots = tick.remainder(g.ring.capacity)
        value = g.ring.frames.data[ACTIVE_FIELD][ids, slots]
        wait = running & (self.pending >= 0)
        active = wait & (g.ring.slot_version[ids, slots] == self.version) & (value == g.request).all(-1)
        still_waiting = wait & ~active
        torch._assert_async((~wait | (elapsed < self.delays.shape[1])).all(), '动态指令超过生效时限')
        self.counts[2].scatter_add_(0, self.change, active.long())
        index = self.change*self.delays.shape[1]+elapsed.clamp(0, self.delays.shape[1]-1)
        self.delays.flatten().scatter_add_(0, index, active.long())
        self.pending.masked_fill_(active, -1)
        return ids[running & ~still_waiting & (self.due >= 0) & (self.due <= tick) & (tick <= self.limit)]

    def request(self, ids):
        old = self.g.request[ids]
        commands, kind = changed_parameters(old, self.what, self.cfg['command_min_delta'])
        self.enqueue(ids, commands, kind)

    def enqueue(self, ids, commands, kind):
        g = self.g
        old = g.request[ids]
        ones = torch.ones_like(kind)
        self.counts[0].scatter_add_(0, kind, ones)
        direction = (commands[:, :2]-old[:, :2]).sign().long()+1
        self.direction.scatter_add_(0, direction[:, 0]*3+direction[:, 1], ones)
        self.pending[ids] = g.ring.head[ids]
        self.version[ids] = g.ring.revision[ids]+1
        self.change[ids] = kind
        self.due[ids] = self.pending[ids]+intervals(len(ids), self.when, self.cfg)
        g.set_commands(ids, commands)

    def published(self, ids):
        torch._assert_async((self.g.ring.revision[ids] == self.version[ids]).all(), '改令未收到新发布版本')
        self.counts[1].scatter_add_(0, self.change[ids], torch.ones_like(ids))

    def report(self):
        requested, published, effective, canceled = self.counts.tolist()
        histogram = self.delays.tolist()
        count = sum(effective)
        occupied = [i for i, n in enumerate(map(sum, zip(*histogram, strict=True))) if n]
        return dict(requested=requested, published=published, effective=effective, canceled=canceled,
                    pending=int((self.pending >= 0).sum()), direction=self.direction.reshape(3, 3).tolist(),
                    delay_histogram=histogram,
                    mean_delay_ms=DT*1000*sum(i*n for row in histogram for i,n in enumerate(row))/max(1, count),
                    max_delay_ms=DT*1000*max(occupied, default=0))

    def state(self):
        return dict(when=self.when.get_state(), what=self.what.get_state(), counts=self.counts,
                    direction=self.direction, delays=self.delays)

    def restore(self, data):
        self.when.set_state(data['when'].cpu())
        self.what.set_state(data['what'].cpu())
        for key in ('counts','direction','delays'):
            getattr(self,key).copy_(data[key])
        # 复位前的未生效指令随旧 Episode 结束，保留取消数以便核算。
        self.counts[3] += self.counts[0]-self.counts[2]-self.counts[3]
        self.pending.fill_(-1)


class DynamicReference(OnlineReference):
    def __init__(self, *args, cfg, timing, kinds, clock_type=CommandClock, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock = clock_type(self.generator, cfg)
        self.timing, self.kinds = timing, kinds

    @torch.no_grad()
    def reset(self, envs, clips, nominal, *, commands=None):
        self.clock.reset(envs, self.lengths[clips], self.kinds[clips])
        return super().reset(envs, clips, nominal, commands=commands)

    def advance(self, running):
        self.generator.step_training(running, refill=False)
        due = self.clock.consume(running)
        if len(due):
            with self.timing.phase('command_replan'):
                self.clock.request(due)
                self.check_window(self.provider.envs[running])
                self.clock.published(due)
        else:
            self.check_window(self.provider.envs[running])


class DynamicCollector(MixedCollector):
    def __init__(self, *args, stride, **kwargs):
        self.stride = stride
        super().__init__(*args, **kwargs)

    def choose_episode(self, category, static_ids, requested_bin, short_end):
        mode, requested, duration = sample_episode(len(short_end), self.duration_rng, self.cfg)
        self.pending_reset = category, requested
        return episode_id(mode, duration, short_end, category, requested_bin, self.offset, self.stride, self.cfg)

    def sampling_state(self):
        return super().sampling_state() | dict(commands=self.ref.clock.state())

    def restore_sampling(self, saved):
        super().restore_sampling(saved)
        self.ref.clock.restore(saved['commands'])

    def metrics(self):
        data = super().metrics()
        groups = data['episode_distribution']
        command = self.ref.clock.report()
        data['gait_distribution']['commands'] = command
        data['command_distribution'] = command
        for i, kind in enumerate(KINDS):
            data[f'{kind}/reset'] = groups['resets'][i]
            for name, rows in groups['samples'].items():
                data[f'{kind}/{name}'] = sum(rows[i])
        for label in ('requested', 'published', 'effective', 'canceled'):
            data[f'commands/{label}'] = sum(command[label])
        data.update({'commands/pending':command['pending'], 'commands/effective_delay_ms':command['mean_delay_ms'],
                     'commands/max_delay_ms':command['max_delay_ms']})
        return data


def setup_collector(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque):
    device = motion.q.device
    offset, stride, kinds, bounds, mapping = episode_table(device, cfg)
    torch.testing.assert_close(bounds[:3], motion.clip_end-motion.clip_start, rtol=0, atol=0)
    gtype = partial(CountedGenerator, graph_slots=cfg['graph_cache_slots'])
    runtime = DynamicReference(original, motion, cpu, sim.N, device, ANCHORS, bounds, kinds == 0,
                               generator_type=gtype, kinds=kinds, cfg=cfg, timing=timing)
    learner = OnlineLearner(runtime.task, ck, pars, cfg)
    learner.measure_reward_gap = True
    return DynamicCollector(sim, runtime, original, learner, pars, timing, fault, cfg=cfg, mapping=mapping,
                            offset=offset, stride=stride, episode_kind=kinds, solver_torque=solver_torque)
