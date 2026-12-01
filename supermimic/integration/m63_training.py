"""M6.3 的前置验收、统一训练及复评入口。"""

from argparse import ArgumentParser
from functools import partial
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import torch

from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import load_source, solver
from .m60_training import DEVICE, measure, smoke, train, update_info, write_json
from .m61_training import provenance
from .m623_training import config_for as previous_config

OUTPUT = REPO/'outputs/m6_3'
RUN = 'online_multidirectional'


def config_for(*, envs=None):
    options = json.loads((REPO/'configs/roban/m6/m6_3.json').read_text())
    cfg = previous_config('a', envs=envs or options['num_envs']) | options
    for name in ('episode_probabilities', 'long_duration_s', 'command_min_delta',
                 'continuous_probability', 'paired_catalogue'):
        cfg.pop(name, None)
    if envs is not None:
        cfg['num_envs'] = envs
    return cfg


def generator_check(out, root, cpu, cfg):
    from .m63_reference import validate

    values = validate(cfg, root, cpu, DEVICE)
    values['range'] = cfg['command_range']
    update_info(out/'preflight.json', 'reference', values)
    print(f'CUDA 参考 {values["counts"]}，失败 {len(values["failures"])}，'
          f'动态生效 {values["dynamic_timing"]["switches"]} 次', flush=True)
    for row in values['failures'][:8]:
        print(row['case'], row['command'], row['failure_tick'], row['failed'], flush=True)
    return values


def state(out):
    path = out/'preflight.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def release(out):
    from .m63_evaluation import protocol

    info, cfg = state(out), config_for()
    if info.get('protocol') != protocol(cfg):
        raise RuntimeError('缺少训练前锁定的评估协议')
    reference = info.get('reference', {})
    if (reference.get('range') != cfg['command_range'] or reference.get('failures') != [] or
            reference['maxima']['root_step_max'] >= .05):
        raise RuntimeError('当前训练边界未通过 CUDA 参考验收')
    if set(info.get('smoke', {})) != {'8', '32', '256'}:
        raise RuntimeError('缺少真实 Newton 和学习更新的冒烟数据')
    bench = info.get('benchmark', {})
    if set(bench) != {'256', '512'} or info.get('selected_envs') not in (256, 512):
        raise RuntimeError('缺少可比更新预算的环境规模测试')
    if not info.get('evaluation_smoke'):
        raise RuntimeError('缺少周期评估的真实 Newton 接口检查')
    return info


def preflight(out, root, cfg):
    from .m63_checks import check_distribution, exercise
    from .m63_evaluation import compact, protocol, roll, short_protocol, switch_cases
    from .m63_task import setup_collector

    cpu, info = solver(), state(out)
    reference = info.get('reference', {})
    range_changed = reference.get('range') != cfg['command_range']
    if range_changed:
        # 边界切换后，旧的蒙特卡洛及吞吐记录不用于新配置放行。
        info = {}
        write_json(out/'preflight.json', info)
    if range_changed or reference.get('failures') != []:
        reference = generator_check(out, root, cpu, cfg)
    if reference['failures']:
        raise RuntimeError('多方向参考验收发现失败，保留对应指令和原因')
    frozen = protocol(cfg)
    if info.get('protocol', frozen) != frozen:
        if (out/RUN/'checkpoints'/'last.pt').exists():
            raise RuntimeError('正式训练已经锁定周期评估协议')
        # 评估用例的调整只重测评估接口，保留同一训练范围的冒烟和吞吐测量。
        info.pop('evaluation_smoke', None)
        write_json(out/'preflight.json', info)
    update_info(out/'preflight.json', 'protocol', frozen)
    setup = partial(setup_collector, start_stage=3)
    smokes = info.get('smoke', {})
    for n in (8, 32, 256):
        if str(n) in smokes:
            continue
        row = smoke('online', config_for(envs=n), root, cpu, out, correct=n == 8,
                    setup=setup, exercise=exercise)
        check_distribution(row)
        keep = ('envs', 'valid_transitions', 'online_transitions', 'coordinate_max', 'replay_parity',
                'snapshot', 'replan_snapshot_exact', 'revised_nodes', 'command_effective', 'command_canceled',
                'weights_frozen', 'optimizer_restore', 'updates', 'gpu_used_mib', 'parity', 'world_prediction',
                'gait_distribution', 'invalid_reference_nodes')
        smokes[str(n)] = {key: row[key] for key in keep}
        update_info(out/'preflight.json', 'smoke', smokes)
        print(f'Newton {n} 环境：{row["valid_transitions"]} 条在线转移，'
              f'Actor/WM/Critic 梯度与旧快照检查通过', flush=True)
        torch.cuda.empty_cache()
    benchmarks = info.get('benchmark', {})
    # 96 次联合更新与 61,440 条真实转移，两个环境规模均保留 128 步预填。
    for n in (256, 512):
        if str(n) in benchmarks:
            continue
        try:
            row = measure('online', config_for(envs=n), root, cpu, out, online=True,
                          steps=61440//n, setup=setup, solver_torque=True)
            check_distribution(row)
            if row['updates'] != 96:
                raise RuntimeError(f'测得更新 {row["updates"]} 次，应为 96 次')
            keep = ('envs', 'measured_steps', 'updates', 'prefill_s', 'total_fps', 'collection_fps',
                    'gpu_used_mib', 'torch_peak_mib', 'snapshot_bytes', 'falls', 'valid_transitions',
                    'invalid_reference_nodes', 'replay_parity', 'gait_distribution')
            value = {key: row[key] for key in keep}
            value['reset_host_ms'] = next((r['host_s']*1000/r['calls'] for r in row['phases']
                                          if r['module'] == 'reset_refill'), None)
            value['max_device_memory_mib'] = 7500
            value['accepted'] = row['gpu_used_mib'] < value['max_device_memory_mib'] and not row['invalid_reference_nodes']
            print(f'{n} 环境 {row["total_fps"]:.1f} FPS，显存 {row["gpu_used_mib"]:.0f} MiB，更新 96 次', flush=True)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            if n == 256:
                raise
            value = dict(envs=n, accepted=False, error=str(exc))
            print(f'512 环境未通过：{exc}', flush=True)
        benchmarks[str(n)] = value
        update_info(out/'preflight.json', 'benchmark', benchmarks)
        torch.cuda.empty_cache()
    if not benchmarks['256']['accepted']:
        raise RuntimeError('256 环境未通过资源或参考验收')
    compared, baseline = benchmarks['512'], benchmarks['256']
    faster = compared.get('total_fps', 0.) >= baseline['total_fps']
    envs = 512 if compared['accepted'] and faster else 256
    update_info(out/'preflight.json', 'selected_envs', envs)
    if not info.get('evaluation_smoke'):
        fixed = [next(c for key, c in short_protocol(cfg) if key == mode)
                 for mode in ('forward', 'turning', 'spin', 'backward')]
        mixed = switch_cases(cfg, [(63101, False)])[:1]
        rows, steps, switches, _, _ = roll({'A1750': ('online', None)}, fixed+mixed, root, cpu)
        if len(rows) != 5 or len(switches) != 5 or any(
                r['termination'] in ('reference_error', 'physics_error') for r in rows):
            raise RuntimeError('周期评估接口出现严重物理或参考错误')
        update_info(out/'preflight.json', 'evaluation_smoke',
                    dict(cases=compact(rows), touchdown_records=len(steps), switches=len(switches)))
    release(out)
    print(f'M6.3 前置验收通过，选择 {envs} 环境', flush=True)


def dispatch(args, cfg):
    from . import m63_evaluation
    from .m63_task import COLUMNS, describe, setup_collector

    if args.mode == 'preflight':
        return preflight(args.out, args.reference_root, cfg)
    info = release(args.out)
    if args.mode == 'ready':
        print(f'M6.3 CUDA 放行检查通过，{info["selected_envs"]} 个环境', flush=True)
        return
    if args.mode in ('evaluate', 'render'):
        return getattr(m63_evaluation, args.mode)(args.out, args.reference_root, interrupted=args.interrupted)

    def metadata(directory, effective, collector):
        return provenance(directory, effective, collector, evaluation_protocol=lambda: m63_evaluation.protocol(cfg),
                          checksums=False, launcher='run_m63_training.sh')

    return train(args, cfg=config_for(envs=info['selected_envs']), directory=args.out/RUN, setup=setup_collector,
                 release=release, describe=describe, schema='m6.3', evaluation='m63_evaluation', metadata=metadata,
                 extra_columns=COLUMNS, joint_wm_guard=False, on_phase=lambda c, i, actor: c.set_training_phase(i, actor),
                 on_assessment=lambda c, i, record: c.advance_curriculum(i, record['gate']))

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dry-run', 'generator-check', 'preflight', 'ready', 'train', 'evaluate', 'render'))
    parser.add_argument('--group', choices=('online',), default='online')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--interrupted', action='store_true', help='评估异常退出后已落盘的权重')
    argv = ['dry-run', *sys.argv[2:]] if sys.argv[1:2] == ['--dry-run'] else sys.argv[1:]
    args = parser.parse_args(argv)
    if args.interrupted and args.mode not in ('evaluate', 'render'):
        parser.error('--interrupted 只可用于 evaluate 或 render')
    torch.set_num_threads(2)
    cfg = config_for()
    if args.mode == 'dry-run':
        from .m63_task import describe

        selected = state(args.out).get('selected_envs')
        cfg = config_for(envs=selected)
        ck, pars, _, task = load_source('online', cfg, 'cpu', args.reference_root)
        effective = describe('online', cfg, ck, pars)
        values = {k: v for k, v in effective.items() if not k.endswith('_contract')}
        values.update(actor_obs_dim=task.obs_dim, actor_goal_dim=task.goals.spec.dim, critic_state_dim=task.critic_dim)
        print(json.dumps(values, ensure_ascii=False, indent=2))
    elif args.mode == 'generator-check':
        result = generator_check(args.out, args.reference_root, solver(), cfg)
        return int(bool(result['failures']))
    else:
        return dispatch(args, cfg)


if __name__ == '__main__':
    sys.exit(main())
