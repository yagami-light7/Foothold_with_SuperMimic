"""连续指令的采集、实际学习采样统计及同源静态对照。"""

from functools import partial
import json
from time import perf_counter

import torch

from roban_motion.m313_reference import StaticBank
from roban_motion.m313_temporal import BlockGraph

from .m50_reference import REPO
from .m60_task import FiniteGenerator, OnlineReference, effective_config as inherited_config
from .m60_training import Collector, OnlineLearner, make_bank
from .m61_sampling import (ANCHORS, HIGH, LOW, N_BINS, PREPARE, bins, commands, continuous,
                           episode_ids, episode_metadata, frequency_at_end, schedule)


OUTPUT = REPO/'outputs/m6_1'
RUNS = dict(online='online_continuous', offline_fixed='offline_fixed_control',
            offline_continuous='offline_continuous_control', online_paired='online_paired_control')
GROUP_NAMES = ('F1', 'F2', 'F3', 'continuous')
SOLVER_FIELDS = ('direct_ik_success', 'root_xyz_corrected', 'sqp_attempt', 'sqp_success', 'sqp_failure',
                 'invalid_reference_nodes', 'generated_nodes', 'consumed_nodes')
EXTRA_COLUMNS = (*SOLVER_FIELDS, 'online_generation_attempts', 'graph_captures', 'graph_replays',
                 'reference_ready_ms', 'reset_refill_ms', 'snapshot_publish_ms',
                 'continuous/resets', 'continuous/transitions', 'continuous/actor', 'continuous/wm',
                 'continuous/perturb_fraction', 'request_length_m', 'effective_length_m',
                 'request_frequency_hz', 'effective_frequency_hz',
                 *(f'{g}/{k}' for g in GROUP_NAMES[:3] for k in ('actor', 'wm')))


def config_for(group='online', *, envs=None, adaptation=None, joint=None, seed=None, graph_slots=None):
    directory = REPO/'configs/roban/m6'
    cfg = json.loads((directory/'m6_1_online_continuous.json').read_text())
    if group.startswith('offline_'):
        cfg.update(json.loads((directory/f'm6_1_{RUNS[group]}.json').read_text()))
    for name, value in (('num_envs', envs), ('adaptation_iterations', adaptation), ('joint_iterations', joint), ('seed', seed),
                        ('graph_cache_slots', graph_slots)):
        if value is not None:
            cfg[name] = value
    if not 1 <= cfg['num_envs'] <= 1024 or not 1 <= cfg['adaptation_iterations'] <= 200:
        raise ValueError('M6.1 环境数须为 1–1024，适应预算须为 1–200')
    if not 1000 <= cfg['joint_iterations'] <= 2000 or cfg['seed'] < 0:
        raise ValueError('M6.1 联合预算须为 1000–2000，种子须为非负整数')
    if not 1 <= cfg['graph_cache_slots'] <= 32:
        raise ValueError('CUDA Graph 缓存槽须为 1–32')
    cfg['paired_catalogue'] = group in ('offline_continuous', 'online_paired')
    return cfg


def effective_config(group, cfg, checkpoint, pars):
    return inherited_config(group, cfg, checkpoint, pars) | dict(
        reference_provider='M3.13-R2 Online' if cfg['online_probability'] else 'M3.13-R2 静态内存库',
        command_probability=[(1-cfg['continuous_probability'])/3]*3+[cfg['continuous_probability']],
        command_bounds=dict(step_length_m=[LOW[0], HIGH[0]], alternating_frequency_hz=[LOW[1], HIGH[1]],
                            yaw_rad_s=0.),
        actor_obs_dim=69, actor_goal_dim=pars.goal_frames*32, critic_state_dim=650, critic_goal_dim=pars.goal_frames*32,
        wm_dimensions={name: int(checkpoint['wm'][name].numel()) for name in ('in_norm.mean', 'out_norm.mean')
                       if name in checkpoint['wm']},
        updates=dict(wm_batches=pars.wm_batches, actor_batches=1,
                     critic_steps=pars.critic_epochs*pars.critic_minibatches),
        command_rng_seed=50_003+cfg['seed'], perturb_rng_seed=50_021+cfg['seed'])


def solver_stats(generator, consumed):
    attempted, direct, local, fallback, ok = map(int, generator.solver.level_counts.tolist())
    recovered = ok-direct-local
    if not 0 <= recovered <= fallback <= attempted or ok > attempted:
        raise RuntimeError('求解分支计数不一致')
    # 生成量包含已发布的前视节点。每个复位的第零节点也计入发布量。
    published = ok
    graph = generator.block_graph
    captures = graph.capture_count if graph else 0
    replays = getattr(graph, 'calls', 0)
    return dict(zip(SOLVER_FIELDS, (direct, local, fallback, recovered, fallback-recovered, attempted-ok,
                                   published, consumed), strict=True),
                online_generation_attempts=attempted, graph_captures=captures, graph_replays=replays,
                graph_reuses=replays-captures, graph_capture_s=graph.capture_s if graph else 0.,
                graph_cache_slots=graph.limit if graph else 0,
                graph_unique_shapes=len(graph.shapes) if graph else 0,
                discarded_future=int(generator.accounting[0]), temporal_retried_nodes=int(generator.duplicates))


class CountedGraph(BlockGraph):
    def __init__(self, method, device, *, limit):
        super().__init__(method, device, limit=limit)
        self.calls = 0
        self.shapes = set()

    def __call__(self, *args):
        self.calls += 1
        ticks = args[0]
        self.shapes.add((1 << (len(ticks)-1).bit_length(), ticks.shape[1]))
        return super().__call__(*args)


class CountedGenerator(FiniteGenerator):
    def __init__(self, *args, graph_slots=16, **kwargs):
        super().__init__(*args, **kwargs)
        if self.gait.prepare != PREPARE:
            raise ValueError('Generator 启动时钟与有限任务不符')
        if self.block_graph is not None:
            self.block_graph = CountedGraph(self._solve_block, self.fk.device, limit=graph_slots)


def build_bank(source, motion, cpu, catalogue, lengths):
    at = perf_counter()
    initial = list(range(3))+[0]*(len(lengths)-3)
    records = []
    for i in range(0, len(lengths), 128):
        stop = i+128
        bank = make_bank(source, motion, cpu, catalogue[i:stop], lengths[i:stop], initial=initial[i:stop])
        records.append(bank.records)
    first = torch.as_tensor([0, *lengths[:-1]], device=motion.q.device).cumsum(0)
    first += torch.arange(len(first), device=first.device)
    bank = StaticBank(torch.cat(records), first, first+first.new_tensor(lengths), online_semantics=True)
    torch.cuda.synchronize()
    return bank, dict(sequences=len(lengths), unique_commands=len(torch.unique(catalogue, dim=0)),
                      command_bounds=[catalogue.amin(0).tolist(), catalogue.amax(0).tolist()],
                      generated_seconds=perf_counter()-at, bytes=bank.nbytes, nodes=len(bank.records))


class GaitAudit:
    def __init__(self, ends, mapping):
        self.requested, self.effective, self.category = mapping
        self.histograms = {name: ends.new_zeros((2, N_BINS**2)) for name in ('reset', 'transition', 'actor', 'wm')}
        self.groups = {name: ends.new_zeros(4) for name in self.histograms}
        self.perturbed = ends.new_zeros(4)
        self.moments = ends.new_zeros(4, dtype=torch.float64)
        self.performance = ends.new_zeros((N_BINS**2, 5), dtype=torch.float64)

    def add(self, stage, ids, weights=None, *, index=None, actor=True):
        ids = ids.flatten()
        weights = torch.ones_like(ids) if weights is None else weights.flatten().long()
        a, b = self.histograms[stage]
        a.scatter_add_(0, self.requested[ids], weights)
        b.scatter_add_(0, self.effective[ids], weights)
        self.groups[stage].scatter_add_(0, self.category[ids], weights)

    def reset(self, ids, selected, end, perturbed):
        self.add('reset', ids)
        self.perturbed.scatter_add_(0, self.category[ids], perturbed.long())
        length = selected[:, 0]
        self.moments += torch.stack((length, length, selected[:, 1], frequency_at_end(end))).sum(-1)

    def transition(self, ids, end, fall, terms):
        self.add('transition', ids)
        values = (torch.ones_like(ids), end & ~fall, fall, terms['foot_rmse'].square(),
                  terms['root_position_error'].square())
        self.performance.index_add_(0, self.requested[ids], torch.stack(values, -1).double())

    def state(self):
        return dict(histograms=self.histograms, groups=self.groups, perturbed=self.perturbed,
                    moments=self.moments, performance=self.performance)

    def restore(self, saved):
        for name, target in self.state().items():
            if isinstance(target, dict):
                for stage, values in target.items():
                    values.copy_(saved[name][stage])
            else:
                target.copy_(saved[name])

    def report(self):
        groups = {name: value.tolist() for name, value in self.groups.items()}
        reset = groups['reset']
        result = dict(gait_distribution=dict(
            bins=N_BINS, bounds=[LOW, HIGH], groups=groups,
            histograms={k: v.view(2, N_BINS, N_BINS).tolist() for k, v in self.histograms.items()},
            conditioned_sums=self.performance.view(N_BINS, N_BINS, 5).tolist(),
            conditioned_fields=['transitions', 'reference_ends', 'falls', 'foot_error_sq', 'root_error_sq']),
            reset_counts=reset, perturbed_resets=self.perturbed.tolist(), transition_counts=groups['transition'],
            invalid_commands=0, rejected_commands=0)
        result.update(zip(('request_length_m', 'effective_length_m', 'request_frequency_hz', 'effective_frequency_hz'),
                          (self.moments/max(1, sum(reset))).tolist(), strict=True))
        result.update({f'{group}/{stage}': groups[stage][i] for i, group in enumerate(GROUP_NAMES)
                       for stage in ('actor', 'wm')})
        result.update({'continuous/resets': reset[3], 'continuous/transitions': groups['transition'][3],
                       'continuous/perturb_fraction': result['perturbed_resets'][3]/max(1, reset[3])})
        return result


class ContinuousCollector(Collector):
    def __init__(self, sim, runtime, original, learner, pars, timing, fault, *,
                 cfg, catalogue, mapping, bank_details, solver_torque=False):
        self.cfg, self.catalogue = cfg, catalogue
        self.gait_audit = GaitAudit(runtime.lengths, mapping)
        self.bank_details = bank_details
        self.usage = torch.zeros(len(catalogue), device=sim.device, dtype=torch.long) if catalogue is not None else None
        learner.sample_audit = self.gait_audit.add
        super().__init__(sim, runtime, original, learner, pars, timing, fault, solver_torque=solver_torque)

    def choose_episode(self, category, static_ids, requested_bin, short_end):
        clips = static_ids if self.ref.generator is None else episode_ids(category, requested_bin, short_end)
        return clips, short_end

    def record_reset(self, clips, end, perturbed):
        pass

    @torch.no_grad()
    def reset(self, ids):
        picked, category, static_ids = commands(len(ids), self.sim.clip_generator,
                                                fixed=self.cfg['continuous_probability'] == 0., catalogue=self.catalogue)
        initial = torch.where(category < 3, category, 0)
        flags = self.sim.motion.clip_start[initial]
        short_end = schedule(picked[:, 1])[-1]
        clips, end = self.choose_episode(category, static_ids, bins(*picked[:, :2].T), short_end)
        torch._assert_async((end == self.ref.lengths[clips]).all(), '连续指令的终止 Tick 与票据不一致')
        self.sim.reset(ids, flags)
        nominal = self.sim.motion.ref_state(flags)
        perturbed = (self.sim.state()[0][ids, 2]-nominal[0][:, 2]).abs() > .003
        suffix = ('1' if len(ids) == 1 else '2_7' if len(ids) < 8 else '8_31' if len(ids) < 32
                  else '32_127' if len(ids) < 128 else '128_plus')
        with self.timing.phase(f'reset_batch_{suffix}'):
            self.ref.reset(ids, clips, nominal, commands=picked)
        self.sim.f[ids] = 0
        self.gait_audit.reset(clips, picked, short_end, perturbed)
        self.record_reset(clips, end, perturbed)
        if self.usage is not None:
            self.usage.scatter_add_(0, static_ids, torch.ones_like(static_ids))

    def requested_bins(self, clips):
        return self.gait_audit.requested[clips]

    @property
    def bin_count(self):
        return N_BINS**2

    def record_transition(self, ticket, f, end, fall, terms, *, timeout=None):
        self.gait_audit.transition(ticket.clip, end, fall, terms)

    def sampling_state(self):
        return dict(gait=self.gait_audit.state(), catalogue_usage=self.usage)

    def restore_sampling(self, saved):
        self.gait_audit.restore(saved['gait'])
        if self.usage is not None:
            self.usage.copy_(saved['catalogue_usage'])

    def metrics(self):
        data = super().metrics() | self.gait_audit.report()
        if self.ref.generator is not None:
            data.update(solver_stats(self.ref.generator, data['valid_transitions']))
        if self.usage is not None:
            used = int(self.usage.count_nonzero())
            data['reference_reuse'] = dict(unique_seen=used, episode_count=sum(data['reset_counts']),
                                           reused_fraction=1-used/max(1, sum(data['reset_counts'])))
        if self.bank_details is not None:
            data['offline_bank'] = self.bank_details
        return data


def setup_collector(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque):
    device = motion.q.device
    if (original.obs_dim, original.critic_dim, original.goals.spec.dim, pars.hist) != (69, 650, 320, 10):
        raise ValueError('A1750 的 Actor、Critic 或目标维度不一致')
    anchors = motion.q.new_tensor(ANCHORS, dtype=torch.float64)
    catalogue = None
    if cfg['paired_catalogue'] or not cfg['online_probability']:
        catalogue = torch.cat((anchors, continuous(cfg['catalogue_size'], cfg['catalogue_seed'], device=device)))
    ends, *mapping = episode_metadata(device)
    torch.testing.assert_close(ends[:3], motion.clip_end-motion.clip_start, rtol=0, atol=0)
    bank, bank_details = None, None
    if not cfg['online_probability']:
        ends = schedule(catalogue[:, 1])[-1]
        requested = bins(*catalogue[:, :2].T)
        mapping = (requested, bins(catalogue[:, 0], frequency_at_end(ends)),
                   torch.arange(len(ends), device=device).clamp_max(3))
        bank, bank_details = build_bank(original, motion, cpu, catalogue, ends.tolist())
    runtime = OnlineReference(original, motion, cpu, sim.N, device, anchors, ends,
                              torch.ones_like(ends, dtype=torch.bool), bank=bank,
                              generator_type=partial(CountedGenerator, graph_slots=cfg['graph_cache_slots']))
    learner = OnlineLearner(runtime.task, ck, pars, cfg)
    return ContinuousCollector(sim, runtime, original, learner, pars, timing, fault, cfg=cfg, catalogue=catalogue,
                               mapping=mapping, bank_details=bank_details, solver_torque=solver_torque)
