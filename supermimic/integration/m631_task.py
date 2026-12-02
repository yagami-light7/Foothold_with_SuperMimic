"""隔离单环境参考故障，并保留原课程和回放时钟。"""

from dataclasses import fields
from functools import partial
from time import time_ns
from weakref import ref

import torch
from roban_motion.m311_solver import Failure

from ..mdp import flatten_state
from .m48_evaluation import save_archive
from .m61_task import CountedGenerator
from .m622_task import DynamicReference
from .m63_task import COLUMNS, DirectionCollector, setup_collector as setup_direction

COLUMNS = (*(k for k in COLUMNS if 'backward' not in k), 'reference_failures', 'reference_checks',
           'reference_failure_rate', 'reference_bad_steps', 'invalid_replay', 'physics_failures')


class AuditedGenerator(CountedGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.revision, self.future, self.protect) != ('F', 86, 26):
            raise RuntimeError('在线生成器版本或窗口契约不符')
        self.rejected = {}
        self.scope = self.envs[:0]
        self.solve_original = self.solver.solve_batch
        owner = ref(self)

        def capture(*args, **kwargs):
            return owner().solve_with_failure_context(*args, **kwargs)

        self.solver.solve_batch = capture

    def reset(self, env_ids, *args, **kwargs):
        self.scope = env_ids
        return super().reset(env_ids, *args, **kwargs)

    def _append_plan(self, scope, *args, **kwargs):
        self.scope = scope
        return super()._append_plan(scope, *args, **kwargs)

    def solve_with_failure_context(self, guess, target, previous, older, age, active_mask, **kwargs):
        result = self.solve_original(guess, target, previous, older, age, active_mask, **kwargs)
        bad = (active_mask & ~result.success).nonzero().flatten()
        if len(bad):
            for row, env in zip(bad.tolist(), self.scope[bad].tolist(), strict=True):
                tensors = dict(guess=guess[row], previous=previous[row], older=older[row], solution=result.q[row])
                tensors.update({f'target_{f.name}': getattr(target, f.name)[row] for f in fields(target)})
                for name in ('objective', 'projected_gradient', 'foot_position_error', 'foot_orientation_error',
                             'box_error', 'ground_z', 'collision_depth', 'support_drift'):
                    tensors[f'solver_{name}'] = getattr(result, name)[row]
                self.rejected[env] = (int(result.solver_level[row]), int(result.iterations[row]),
                                      {k: v.detach().cpu().numpy().copy() for k, v in tensors.items()})
        return result


class IsolatedReference(DynamicReference):
    def __init__(self, *args, sim, fault_directory, **kwargs):
        super().__init__(*args, **kwargs)
        self.sim, self.fault_directory = sim, fault_directory
        self.count, self.checks = 0, 0
        self.inject = None
        self.last_fault = []

    def reset(self, envs, clips, nominal, *, commands=None):
        torch._assert_async((commands[:, 0] >= 0).all(), '复位指令有负步长')
        return super().reset(envs, clips, nominal, commands=commands)

    def check_window(self, envs, *, phase='reset'):
        g = self.generator
        good = g.ensure_future()
        self.checks += len(envs)
        if self.inject is not None and phase == self.inject[0]:
            # 仅冒烟时注入一次真实接口可读的拒绝记录。
            ids = self.inject[1]
            g.failure[ids] = Failure.LINE_SEARCH
            g.failure_tick[ids] = g.ring.tail[ids]+1
            g.failure_commands[ids] = g.request[ids]
            good[ids] = False
            self.inject = None
        bad = envs[~good[envs]]
        if len(bad):
            rejected = {f.environment: f for f in g.failures(bad)}
            state = flatten_state(self.sim.state())[bad].cpu().numpy()
            details, archive = [], {}
            for i, env in enumerate(bad.tolist()):
                fault = rejected.get(env)
                level, iterations, arrays = g.rejected.pop(env, (None, None, {}))
                head, tail = int(g.ring.head[env]), int(g.ring.tail[env])
                event = dict(environment=env, episode=int(g.ring.episode[env]), live_tick=head, tail=tail,
                             version=int(g.ring.revision[env]), phase=phase, level=level, iterations=iterations,
                             node=fault.tick if fault else tail+1, code=fault.code.name if fault else 'SHORT_WINDOW',
                             gait_phase=fault.phase if fault else None,
                             command=list(fault.command) if fault else g.request[env].tolist(),
                             requested_command=g.request[env].tolist())
                self.count += 1
                details.append(event)
                if self.fault_directory is not None:
                    ids = bad[i:i+1]
                    ticks = torch.arange(max(0, min(head, tail-3)), tail+1, device=ids.device)
                    samples = g.ring.get(ids, ticks[None])
                    arrays.update(newton_state=state[i], ticks=ticks.cpu().numpy(),
                                  valid=samples.valid.cpu().numpy(), versions=samples.version.cpu().numpy())
                    arrays.update({name: x.cpu().numpy() for name, x in samples.frame._asdict().items()})
                    archive.update({f'env_{env}_{key}': value for key, value in arrays.items()})
            if archive:
                save_archive(self.fault_directory/f'reference_{time_ns()}.npz', dict(failures=details), archive)
            self.last_fault = details
            print(f'参考故障隔离 {details}', flush=True)
        return bad

    def advance(self, running):
        g = self.generator
        g.step_training(running, refill=False)
        due = self.clock.consume(running)
        ids = self.provider.envs[running]
        if not len(due):
            return self.check_window(ids, phase='advance')
        with self.timing.phase('command_replan'):
            self.clock.request(due)
            torch._assert_async((g.request[due, 0] >= 0).all(), '动态指令有负步长')
            bad = self.check_window(ids, phase='advance')
            self.clock.published(due[~torch.isin(due, bad)] if len(bad) else due)
            return bad


class IsolatedCollector(DirectionCollector):
    isolate_reference = True

    def __init__(self, *args, **kwargs):
        self.bad_steps = 0
        super().__init__(*args, **kwargs)

    def reset(self, ids, *, dynamic_forward=False):
        # 已失败的新 Episode 整个丢弃，并只对这些行重新抽签。
        for _ in range(self.cfg['fault_retries']):
            ids = super().reset(ids, dynamic_forward=dynamic_forward)
            if not len(ids):
                return
        self.collection_stop = f'{len(ids)} 个环境连续复位验收失败'

    def step(self, **kwargs):
        if self.collection_stop:
            raise RuntimeError(self.collection_stop)
        previous = self.ref.count
        replay = super().step(**kwargs)
        self.bad_steps = self.bad_steps+1 if self.ref.count > previous else 0
        rate = self.ref.count/max(1, self.ref.checks)
        if self.bad_steps >= self.cfg['fault_consecutive_batches'] or (
                self.ref.count >= self.cfg['fault_min_rate_events'] and rate > self.cfg['fault_max_rate']):
            self.collection_stop = f'参考故障达到停机门槛，连续 {self.bad_steps} 步，累计 {self.ref.count}/{self.ref.checks}'
        return replay

    def sampling_state(self):
        return super().sampling_state() | dict(reference_count=self.ref.count, reference_checks=self.ref.checks,
                                                consecutive_bad_steps=self.bad_steps)

    def restore_sampling(self, saved):
        super().restore_sampling(saved)
        self.ref.count = saved['reference_count']
        self.ref.checks = saved['reference_checks']
        self.bad_steps = saved['consecutive_bad_steps']

    def metrics(self):
        values = super().metrics()
        counts = dict(reference_failures=self.ref.count, reference_checks=self.ref.checks,
                      reference_failure_rate=self.ref.count/max(1, self.ref.checks),
                      reference_bad_steps=self.bad_steps, invalid_replay=0, physics_failures=0)
        values['gait_distribution']['failure_counters'] = counts
        return values | counts


def setup_collector(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque, *,
                    start_stage=0, diagnostics=False):
    reference = partial(IsolatedReference, sim=sim, fault_directory=None if diagnostics or not fault
                        else fault.parent/'reference_faults')
    return setup_direction(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque,
                           start_stage=start_stage, reference_type=reference, collector_type=IsolatedCollector,
                           generator_class=AuditedGenerator)
