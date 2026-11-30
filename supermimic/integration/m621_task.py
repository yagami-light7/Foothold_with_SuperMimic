"""长短 Episode 的不可变时限、训练样本及实际步态阶段统计。"""

from functools import partial
import json

import torch

from roban_motion.m311_planning import GaitState

from ..motion import CONTROL_DT
from .m50_reference import REPO
from .m60_task import FUTURE, OnlineReference
from .m60_training import OnlineLearner, reference_end_tick
from .m61_sampling import ANCHORS, N_BINS, PREPARE, bins, episode_ids, episode_metadata, frequency_at_end
from .m61_task import ContinuousCollector, CountedGenerator, EXTRA_COLUMNS as CONTINUOUS_COLUMNS
from .m61_task import config_for as continuous_config, effective_config as continuous_effective_config


OUTPUT = REPO/'outputs/m6_2_1'
RUN = 'online_mixed'
MIN_TICK, MAX_TICK = (round(s/CONTROL_DT) for s in (12., 20.))
DURATION_COUNT = MAX_TICK-MIN_TICK+1
PHASES = ('startup', 'steady', 'closing', 'standing')
STAGES = ('transition', 'actor', 'critic', 'wm_window', 'wm')
EXTRA_COLUMNS = (*CONTINUOUS_COLUMNS, 'short/resets', 'long/resets', 'long/perturbed_resets',
                 'reference_timeouts', 'manual_resets', 'long/request_duration_s', 'long/effective_duration_s',
                 *(f'long/{stage}' for stage in STAGES),
                 *(f'{stage}/{phase}' for stage in STAGES for phase in PHASES))
KIND_FIELD = GaitState._fields.index('kind')


def config_for(group='online', *, envs=None, adaptation=None, joint=None, seed=None):
    cfg = continuous_config(group, envs=envs, adaptation=adaptation, joint=joint, seed=seed)
    cfg.update(json.loads((REPO/'configs/roban/m6/m6_2_1.json').read_text()))
    if joint is not None:
        cfg['joint_iterations'] = joint
    for key in ('catalogue_seed', 'catalogue_size', 'paired_catalogue'):
        cfg.pop(key)
    if cfg['long_duration_s'] != [MIN_TICK*CONTROL_DT, MAX_TICK*CONTROL_DT] or cfg['long_probability'] != .5:
        raise ValueError('正式分布必须为各半长短任务及 12–20 秒长段')
    return cfg


def effective_config(group, cfg, ck, pars):
    return continuous_effective_config(group, cfg, ck, pars) | dict(
        duration_rng_seed=cfg['seed']+cfg['duration_seed_offset'],
        long_end='time_limit_truncation_with_bootstrap', short_end='finite_reference_end',
        cadence_measure='按同一指令的前四拍计算，长段全程步频另作独立诊断')


def sample_duration(n, rng, probability):
    draw = torch.rand((n, 2), device=rng.device, generator=rng, dtype=torch.float64)
    requested = MIN_TICK*CONTROL_DT+(MAX_TICK-MIN_TICK)*CONTROL_DT*draw[:, 1]
    return draw[:, 0] < probability, requested, (requested/CONTROL_DT).round().long()


def mixed_metadata(device):
    end, request, effective, category = episode_metadata(device)
    offset = len(end)
    # 保留连续指令的请求/生效分箱，并在 ID 中编码实际步数供回放查询。
    label = torch.arange((3+N_BINS**2)*N_BINS, device=device).repeat_interleave(DURATION_COUNT)
    long_end = torch.arange(MIN_TICK, MAX_TICK+1, device=device).repeat((3+N_BINS**2)*N_BINS)
    anchor = label//N_BINS < 3
    req = torch.where(anchor, request[(label//N_BINS).clamp_max(2)], label//N_BINS-3)
    return (offset, torch.cat((end, long_end)),
            torch.cat((request, req)),
            torch.cat((effective, label.remainder(N_BINS)*N_BINS+req.remainder(N_BINS))),
            torch.cat((category, (label//N_BINS).clamp_max(3))))


def mixed_clip(short_end, category, request, duration, is_long, offset):
    short = episode_ids(category, request, short_end)
    label = torch.where(category < 3, category, 3+request)
    y = bins(short_end.new_full(short_end.shape, ANCHORS[0][0], dtype=torch.float64),
             frequency_at_end(short_end))//N_BINS
    long = offset+(label*N_BINS+y)*DURATION_COUNT+duration-MIN_TICK
    return torch.where(is_long, long, short), torch.where(is_long, duration, short_end)


def gait_phase(kind, tick):
    return torch.where(kind >= 2, kind-1, torch.where((kind == 0) & (tick >= PREPARE), 3, 0))


class EpisodeAudit:
    def __init__(self, runtime, steps, *, kind=None):
        self.long = ~runtime.finite
        self.kind = self.long.long() if kind is None else kind
        self.meta = runtime.lengths
        groups = int(self.kind.max())+1
        self.samples = {k: self.meta.new_zeros((groups, len(PHASES))) for k in STAGES}
        self.reset_kind = self.meta.new_zeros((groups, 4))
        self.perturbed = self.meta.new_zeros(groups)
        self.ends = self.meta.new_zeros(4)
        self.duration = self.meta.new_zeros(2, dtype=torch.float64)
        self.phase = self.meta.new_zeros((steps, len(runtime.provider.envs)), dtype=torch.uint8)

    def reset(self, clips, category, end, requested, perturbed):
        kind = self.kind[clips]
        self.reset_kind.flatten().scatter_add_(0, kind*4+category, torch.ones_like(clips))
        self.perturbed.scatter_add_(0, kind, perturbed.long())
        self.duration += torch.stack((requested, end*CONTROL_DT)).mul(kind != 0).sum(-1)

    def record(self, stage, clips, phase, weights=None):
        index = self.kind[clips]*len(PHASES)+phase.long()
        weights = torch.ones_like(index) if weights is None else weights.long()
        self.samples[stage].flatten().scatter_add_(0, index.flatten(), weights.flatten())

    def state(self):
        return dict(samples=self.samples, reset_kind=self.reset_kind, perturbed=self.perturbed,
                    ends=self.ends, duration=self.duration)

    def restore(self, state):
        for name in ('reset_kind', 'perturbed', 'ends', 'duration'):
            getattr(self, name).copy_(state[name])
        for name in STAGES:
            self.samples[name].copy_(state['samples'][name])

    def report(self):
        samples = {k: v.tolist() for k, v in self.samples.items()}
        commands = self.reset_kind.tolist()
        resets = [sum(g) for g in commands]
        ending, timed, fall, manual = self.ends.tolist()
        perturb = self.perturbed.tolist()
        n_long = sum(resets[1:])
        duration = (self.duration/max(1, n_long)).tolist()
        return dict(samples=samples, phases=list(PHASES), reset_commands=commands, resets=resets,
                    perturbed_resets=perturb, reference_end=ending, time_limit=timed, fall=fall, forced_reset=manual,
                    requested_duration_s=duration[0] if n_long else None,
                    effective_duration_s=duration[1] if n_long else None)


class MixedCollector(ContinuousCollector):
    def __init__(self, sim, runtime, original, learner, pars, timing, fault, *, cfg, mapping, offset,
                 solver_torque=False, episode_kind=None):
        self.duration_rng = torch.Generator(device=sim.device).manual_seed(cfg['seed']+cfg['duration_seed_offset'])
        self.offset = offset
        self.episodes = EpisodeAudit(runtime, pars.buffer_steps, kind=episode_kind)
        super().__init__(sim, runtime, original, learner, pars, timing, fault, cfg=cfg, catalogue=None,
                         mapping=mapping, bank_details=None, solver_torque=solver_torque)
        learner.sample_audit = self.record_sample

    def choose_episode(self, category, static_ids, requested_bin, short_end):
        long, requested, duration = sample_duration(len(short_end), self.duration_rng, self.cfg['long_probability'])
        self.pending_reset = category, requested
        return mixed_clip(short_end, category, requested_bin, duration, long, self.offset)

    def record_reset(self, clips, end, perturbed):
        self.episodes.reset(clips, self.pending_reset[0], end, self.pending_reset[1], perturbed)

    def record_transition(self, ticket, f, end, fall, terms, *, timeout=None):
        super().record_transition(ticket, f, end, fall, terms, timeout=timeout)
        g = self.ref.generator
        kind = g.gait_history.data[KIND_FIELD][ticket.envs, f.remainder(g.ring.capacity)]
        phase = gait_phase(kind, f)
        self.episodes.phase[(self.replay.ptr-1) % self.pars.buffer_steps].copy_(phase)
        self.episodes.record('transition', ticket.clip, phase)
        timed = timeout & (f+1 >= self.ref.lengths[ticket.clip]) & self.episodes.long[ticket.clip]
        self.episodes.ends += torch.stack((end.sum(), timed.sum(), fall.sum(), (timeout & ~timed).sum()))

    def record_sample(self, stage, clips, weights=None, *, index, actor=True):
        self.gait_audit.add(stage, clips, weights)
        phase = self.episodes.phase[index]
        if stage == 'actor':
            self.episodes.record('critic', clips, phase)
            if actor:
                self.episodes.record('actor', clips, phase)
        else:
            self.episodes.record(stage, clips, phase, weights)
            self.episodes.record('wm_window', clips[:, 0], phase[:, 0])

    def sampling_state(self):
        return super().sampling_state() | dict(episode_audit=self.episodes.state(), duration_rng=self.duration_rng.get_state())

    def restore_sampling(self, saved):
        super().restore_sampling(saved)
        self.duration_rng.set_state(saved['duration_rng'].cpu())
        self.episodes.restore(saved['episode_audit'])

    def metrics(self):
        result = super().metrics()
        data = self.episodes.report()
        result['gait_distribution']['episodes'] = data
        result['episode_distribution'] = data
        result.update({'short/resets': data['resets'][0], 'long/resets': sum(data['resets'][1:]),
                       'long/perturbed_resets': sum(data['perturbed_resets'][1:]),
                       'reference_timeouts': data['time_limit'], 'manual_resets': data['forced_reset'],
                       'long/request_duration_s': data['requested_duration_s'],
                       'long/effective_duration_s': data['effective_duration_s']})
        for stage, groups in data['samples'].items():
            result[f'long/{stage}'] = sum(map(sum, groups[1:]))
            result.update({f'{stage}/{label}': sum(row[i] for row in groups) for i, label in enumerate(PHASES)})
        return result

    @torch.no_grad()
    def audit_time_limits(self):
        replay, snapshots = self.replay, self.snapshots
        data, clips = replay.data, snapshots.keys[..., 2].clamp_min(0)
        time_limit = self.episodes.long[clips] & (data['f']+1 == self.ref.lengths[clips]) & ~data['term']
        row, env = time_limit.nonzero(as_tuple=True)
        if not len(row):
            raise RuntimeError('回放中未保留真实长段时限转移')
        assert_flags = data['done'][row, env] & data['timeout'][row, env] & ~data['term'][row, env]
        # 逐项核对 Replay 末状态仍有可查询的未来窗且不触发自然终止掩码。
        ticket = snapshots.load(row[:64], env[:64])
        tensors = ticket.sample(ticket.first[:, None]+torch.arange(FUTURE+1, device=ticket.first.device),
                                ('quality', 'q'))
        end = reference_end_tick(snapshots.provider, ticket.clip)
        torch._assert_async(assert_flags.all() & (end > ticket.first+1).all() &
                            tensors['quality'].bool().all() & tensors['q'].isfinite().all(),
                            '长段时限写入或末状态 Bootstrap 掩码异常')
        torch.cuda.synchronize()
        return dict(rows=len(row), audited_snapshots=len(ticket.first), nodes=FUTURE+1,
                    done=True, timeout=True, term=False, natural_end_mask=False)


def setup_collector(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque):
    device = motion.q.device
    if (original.obs_dim, original.critic_dim, original.goals.spec.dim, pars.hist) != (69, 650, 320, 10):
        raise ValueError('A1750 的 Actor、Critic 或目标维度不一致')
    offset, ends, *mapping = mixed_metadata(device)
    torch.testing.assert_close(ends[:3], motion.clip_end-motion.clip_start, rtol=0, atol=0)
    finite = torch.arange(len(ends), device=device) < offset
    runtime = OnlineReference(original, motion, cpu, sim.N, device, ANCHORS, ends, finite,
                              generator_type=partial(CountedGenerator, graph_slots=cfg['graph_cache_slots']))
    learner = OnlineLearner(runtime.task, ck, pars, cfg)
    return MixedCollector(sim, runtime, original, learner, pars, timing, fault, cfg=cfg,
                          mapping=mapping, offset=offset, solver_torque=solver_torque)
