"""冻结 M5 控制契约，并接入 M3.13-R2 在线参考和不可变回放。"""

from argparse import Namespace
from contextlib import chdir
from dataclasses import replace
import json
from pathlib import Path

import torch

from roban_motion.m3_11 import PROJECT, setup
from roban_motion.m311_online import ReferenceFrame
from roban_motion.m311_replay import snapshot_values
from roban_motion.m312_bench import configuration, local_limits, settings
from roban_motion.m313_reference import (FUTURE, WIDTH, HybridReference, LiveCache, SnapshotPool,
                                        StaticBank, Ticket, decode, encode, from_legacy)
from roban_motion.m313_reward import make_task
from roban_motion.m313_temporal import TemporalGenerator
from roban_motion.m313_training import pack_initial

from ..kinematics import RobotKinematics
from ..motion import CONTROL_DT
from ..roban import assert_checkpoint
from ..rotations import mat_to_quat
from ..transfer import assert_policy_checkpoint
from .m50_reference import MANIFEST, REPO, REFERENCE_ROOT, read_manifest
from .m50_task import MultiReferenceSim, build_m50_task
from .m53_task import ArmKeypoints


OUTPUT = REPO/'outputs/m6_0'
GROUPS = {'a': 'a_c1000_online', 'b': 'b_b500_online'}
TRAIN_KEYS = ('buffer_steps', 'warmup_steps', 'utd', 'wm_window', 'wm_batches', 'wm_batch',
              'pi_batch', 'hist', 'horizon', 'goal_frames', 'goal_dt', 'gamma', 'lam',
              'critic_epochs', 'critic_minibatches', 'lr_decay_iters', 'action_noise',
              'recovery_wm_iters', 'amp', 'no_compile', 'obs_adapter', 'max_device_memory_mib')
MOTION_KEYS = ('step_length', 'step_frequency', 'yaw_rate')
ELBOW = 'elbow_local'


def config_for(group, *, envs=None, adaptation=None, joint=None):
    cfg = json.loads((REPO/f'configs/roban/m6/m6_0_{group}.json').read_text())
    for key, value in (('num_envs', envs), ('adaptation_iterations', adaptation), ('joint_iterations', joint)):
        if value is not None:
            cfg[key] = value
    if (cfg['online_probability'] != 1. or not 1 <= cfg['num_envs'] <= 1024
            or not 1 <= cfg['adaptation_iterations'] <= 500 or not 1 <= cfg['joint_iterations'] <= 2000):
        raise ValueError('M6.0 环境规模、在线比例或训练预算超出契约')
    return cfg


def load_source(group, cfg, device, reference_root=REFERENCE_ROOT):
    checkpoint = torch.load(REPO/cfg['source'], map_location='cpu', weights_only=False, mmap=True)
    assert_checkpoint(checkpoint)
    if checkpoint['iteration'] != cfg['source_iteration']:
        raise ValueError(f'{group.upper()} 的冻结初始化轮次不符')
    pars = Namespace(**checkpoint['args'])
    pars.m50_reference_root, pars.m50_library = str(reference_root), str(MANIFEST)
    kin = RobotKinematics(device)
    motion, goals, original, _ = build_m50_task(pars, kin, device)
    if (original.contract() != checkpoint['task_contract'] or goals.spec.contract() != checkpoint['goal_contract']
            or original.physics_contract(pars) != checkpoint['physical_contract']):
        raise ValueError('加载后的 Reward、物理或目标契约与历史检查点不符')
    assert_policy_checkpoint(checkpoint, pars.hist, pars.obs_adapter, not pars.freeze_decoder,
                             obs_dim=original.obs_dim, observation_mode=original.observation_mode)
    if (getattr(original.cfg, 'elbow_position', 0.) != cfg['elbow_position']
            or pars.horizon+pars.goal_frames*round(pars.goal_dt/CONTROL_DT) != FUTURE
            or pars.m4_substeps != 8 or pars.no_critic or pars.critic_real_batch or pars.freeze_decoder
            or not original.action_history_enabled):
        raise ValueError('M6.0 源配置不符合 67 节点、物理或历史学习契约')
    return checkpoint, pars, motion, original


def effective_config(group, cfg, checkpoint, pars):
    return cfg | {key: getattr(pars, key) for key in TRAIN_KEYS} | dict(
        group=group, reference_provider='M3.13-R2', reference_nodes=FUTURE+1, control_dt=CONTROL_DT,
        task_contract=checkpoint['task_contract'], goal_contract=checkpoint['goal_contract'],
        physical_contract=checkpoint['physical_contract'], policy_contract=checkpoint.get('policy_contract'),
        perturb_probability=.5, perturb_scale=1., command_probability=[1/3]*3,
        commands={row['clip_id']: [row[k] for k in MOTION_KEYS] for row in read_manifest()['train']})


def solver():
    with chdir(PROJECT):
        return setup()[2]


class FiniteGenerator(TemporalGenerator):
    """高层步态指令固定，末步调用原状态机的收步分支。"""

    def __init__(self, cpu, batch, device, *, capture=True):
        cfg = configuration()
        opts = cfg['online']
        backend = cfg['ik']['cuda_backend'] if torch.device(device).type == 'cuda' else 'torch'
        super().__init__(cpu, PROJECT/cfg['prior'], batch, device=device, backend=backend,
                         settings=settings(cfg), local_limits=local_limits(cfg), future=opts['future_frames'],
                         protect=opts['protected_frames'], refill=opts['refill_frames'], capture=capture, sparse=True)
        self.finite = torch.zeros_like(self.envs, dtype=torch.bool)

    def _predict(self, scope, tail, count):
        s = self.gait_history.read(scope, tail)
        planned, toes, finite = self.planned[scope], self.toes[scope], self.finite[scope]
        states, nodes = [], []
        for _ in range(count+2*self.root.look):
            third_lands = (s.completed == 2) & (s.kind > 0) & (s.tick+1 == s.end)
            stop = finite & ((s.completed >= 3) | third_lands)
            s, foot = self.gait.advance(s, torch.where(stop[:, None], 0., planned), toes)
            states.append(s)
            nodes.append(foot)
        return states, nodes


class ReferenceFK:
    """取已有参考 FK 的局部刚体结果，供同一节点的肘点派生使用。"""

    def __init__(self, kin, arm):
        self.kin, self.arm = kin, arm
        self.elbow = None

    def forward(self, *state):
        result = self.kin.forward(*state)
        self.elbow = self.arm.elbows(*result[:2])
        return result


class ElbowCache(LiveCache):
    def __init__(self, generator, kin, motion, task):
        super().__init__(generator, kin, motion, task)
        self.data = self.data.new_empty((*self.data.shape[:-1], WIDTH+6))
        self.kin = ReferenceFK(kin, ArmKeypoints(kin))
        self.force_recompute = False

    @torch.no_grad()
    def prepare(self, envs):
        g, ring = self.g, self.g.ring
        ticks = ring.head[envs, None]+self.offsets
        slots = ticks.remainder(ring.capacity)
        ids = envs[:, None]
        versions = ring.slot_version[ids, slots]
        tags = torch.stack((ring.episode[envs, None].expand_as(ticks), ticks, versions), -1)
        quality = ring.frames.data[ReferenceFrame._fields.index('quality')]
        valid = (ring.slot_tick[ids, slots] == ticks) & (ticks <= ring.tail[envs, None]) & quality[ids, slots]
        torch._assert_async(valid.all(), 'M6.0 查询到未发布或不可用的参考')
        misses = (self.tags[ids, slots] != tags).any(-1)
        rows, cols = (torch.ones_like(misses) if self.force_recompute else misses).nonzero(as_tuple=True)
        if len(rows):
            chosen, local = envs[rows], ticks[rows, cols]
            frame, plan = ring.frames.read(chosen, local), g.gait_history.read(chosen, local)
            landing_side = self.offsets[:2] == plan.completed.remainder(2)[:, None]
            goal = torch.where(landing_side[..., None], plan.goal[:, None], plan.stance)
            prev = (local-1).clamp_min(0).remainder(ring.capacity)
            old = ring.frames.data[ReferenceFrame._fields.index('foot_position')][chosen, prev].float()
            values = snapshot_values(frame, plan.stance, plan.stance_since, goal)
            packed = encode(from_legacy(values, (local, old), self.kin, self.feet, self.hands, self.landing_seconds))
            self.data[chosen, slots[rows, cols]] = torch.cat((packed, self.kin.elbow.flatten(-2).float()), -1)
            self.tags[chosen, slots[rows, cols]] = tags[rows, cols]
            self.computed += len(rows)
        self.requested += ticks.numel()
        return versions


class OnlineTicket(Ticket):
    @property
    def clip_id(self):
        return self.clip

    def sample(self, ticks, fields):
        kept = torch.minimum(ticks, self.limit[:, None])
        offset = self.offsets(kept)
        record = self.reader(self, kept, offset)
        result = decode(record, tuple(key for key in fields if key != ELBOW))
        if ELBOW in fields or 'hand' in fields:
            result[ELBOW] = record[..., WIDTH:].unflatten(-1, (2, 3))
        if 'foot_v' in result:
            zero = (offset == 0) & self.velocity_at_start_zero[:, None]
            result['foot_v'] = torch.where(zero[..., None, None], 0., result['foot_v'])
        return result

    def repeat(self, count):
        size = len(self.first)

        def read(_, ticks, offset):
            nodes = ticks.shape[-1]
            arrange = lambda x: x.reshape(count, size, nodes).transpose(0, 1).reshape(size, count*nodes)
            values = self.reader(self, arrange(ticks), arrange(offset))
            return values.reshape(size, count, nodes, -1).transpose(0, 1).flatten(0, 1)

        values = {key: getattr(self, key).repeat(count) for key in
                  ('envs', 'first', 'episode', 'clip', 'online', 'limit', 'velocity_at_start_zero')}
        versions = None if self.versions is None else self.versions.repeat(count, 1)
        return replace(self, **values, versions=versions, reader=read)


class EpisodeProvider(HybridReference):
    def __init__(self, bank, cache, finite, batch, device):
        super().__init__(bank, cache, batch, device)
        self.finite = finite

    def ticket(self, ids, first, episode, clip, online, versions, reader):
        clip_end = self.bank.final_tick(clip)
        limit = torch.where(self.finite[clip] | ~online, torch.minimum(first+FUTURE, clip_end), first+FUTURE)
        return OnlineTicket(ids, first, episode, clip, online, limit, versions, reader, online | self.bank.online_semantics)


class EpisodeSnapshots(SnapshotPool):
    def __init__(self, provider, replay_steps):
        super().__init__(provider, replay_steps)
        # 保留原节点身份及引用回收，只扩展六个肘部派生值。
        self.data = self.data.new_empty((*self.data.shape[:-1], WIDTH+6))


class ReferenceGenerationError(FloatingPointError):
    """参考节点失败，与物理解算异常分开记录。"""


class OnlineReference:
    def __init__(self, task, motion, cpu, batch, device, commands, lengths, finite, *, bank=None, capture=True,
                 generator_type=FiniteGenerator):
        self.task = make_task(task)
        self.commands = torch.as_tensor(commands, device=device, dtype=torch.float64)
        self.lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
        self.finite = torch.as_tensor(finite, device=device, dtype=torch.bool)
        self.generator = None if bank is not None else generator_type(cpu, batch, device, capture=capture)
        cache = None
        if bank is None:
            cache = ElbowCache(self.generator, self.task.kin, motion, task)
            bank = StaticBank(self.commands.new_empty((0, WIDTH+6)).float(), self.lengths*0, self.lengths,
                              online_semantics=True)
        self.provider = EpisodeProvider(bank, cache, self.finite, batch, device)

    @torch.no_grad()
    def reset(self, envs, clips, nominal, *, commands=None):
        online = self.generator is not None
        self.provider.reset(envs, clips, torch.full_like(envs, online, dtype=torch.bool))
        if online and len(envs):
            g = self.generator
            g.finite[envs] = self.finite[clips]
            command = self.commands[clips] if commands is None else commands
            g.reset(envs, pack_initial(g, nominal, g.envs[:len(envs)], mat_to_quat), command)
            return self.check_window(envs)

    def check_window(self, envs):
        g = self.generator
        good = g.ensure_future()
        if not bool(good[envs].all()):
            failed = envs[~good[envs]]
            raise ReferenceGenerationError(f'在线参考补窗失败，环境 {failed.tolist()}，'
                                           f'步态 {g.request[failed].tolist()}，节点 {g.failure_tick[failed].tolist()}，'
                                           f'原因 {g.failure[failed].tolist()}')

    def advance(self, running):
        if self.generator is not None:
            self.generator.step_training(running, refill=False)
            self.check_window(self.provider.envs[running])


class TrainingScene(MultiReferenceSim):
    def set_iteration(self, iteration):
        # 延用 M5.1–M5.3 的等概率抽片和全幅 Reset 扰动。
        self.sample_probabilities.fill_(1/3)
        self.perturb_probability, self.perturb_scale = .5, 1.


def training_clips():
    return read_manifest()['train']


def clip_parameters(entries):
    return ([tuple(row[k] for k in MOTION_KEYS) for row in entries], [row['num_frames']-1 for row in entries])
