"""M6.2.1 的 CUDA 验收、性能对照及正式训练入口。"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import torch

from roban_motion import m313_temporal

from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import load_source, solver
from .m60_training import dependencies, measure, smoke, train, update_info
from .m61_training import _write_stage, git_state, provenance
from .m621_task import EXTRA_COLUMNS, OUTPUT, RUN, MixedCollector, config_for, effective_config, setup_collector


BENCHMARK_STEPS = 900


def read_preflight(out):
    path = out/'preflight.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def check_release(out):
    from .m621_evaluation import protocol

    info = read_preflight(out)
    generation = info.get('generator', {})
    if generation.get('cases') != 64 or generation.get('failures') != [] or generation['invalid_reference_nodes']:
        raise RuntimeError('连续长段 Generator 验收尚未通过')
    if not {8, 32, 256} <= {r['envs'] for r in info.get('smoke', [])}:
        raise RuntimeError('缺少 8/32/256 环境 CUDA 冒烟')
    if not any(r['envs'] == 256 and r['wraps'] >= 2 and r['episode_distribution']['time_limit'] > 0
               and r['memory_stable'] for r in info.get('lifecycle', [])):
        raise RuntimeError('缺少两次完整回绕和真实长段时限验收')
    measured = {(r['profile'], r['envs']) for r in info.get('benchmark', [])
                if r['measured_steps'] == BENCHMARK_STEPS and r['graph_cache_slots'] == config_for()['graph_cache_slots']}
    if not {(tag, envs) for tag in ('P0', 'P1') for envs in (256, 512)} <= measured:
        raise RuntimeError('缺少同预算 P0/P1 CUDA 性能对照')
    if not any(r.get('time_limit_audit', {}).get('audited_snapshots', 0)
               for key in ('lifecycle', 'benchmark') for r in info.get(key, [])):
        raise RuntimeError('缺少时限末行、末状态快照与 Bootstrap 掩码核对')
    if info.get('protocol') != protocol() or 'selection_zero' not in info:
        raise RuntimeError('尚未锁定当前评估协议和第零周期 A1750 基线')
    if not (out/'wm_diagnostic.npz').is_file() or not info.get('diagnostics', {}).get('wm'):
        raise RuntimeError('缺少固定真实轨迹的 WM 与失败工况诊断')
    warnings = [w for stage in ('smoke', 'lifecycle', 'benchmark') for r in info.get(stage, [])
                for w in r.get('cast_warnings', [])]
    if any(w.get('field') != 'efm_fluid' for w in warnings):
        raise RuntimeError('验收记录中存在待定位的 Warp 转换警告')
    return info


def dry_run(args, cfg):
    ck, pars, _, task = load_source(args.group, cfg, 'cpu', args.reference_root)
    imported = Path(m313_temporal.__file__).resolve()
    dimensions = dict(obs=task.obs_dim, critic=task.critic_dim, goal=task.goals.spec.dim,
                      critic_network_input=task.critic_dim+task.goals.spec.dim)
    result = effective_config(args.group, cfg, ck, pars) | dict(
        versions=dependencies(), dimensions=dimensions, reward_normalizer=task.max_step_reward,
        repositories=dict(supermimic=git_state(REPO, 'M61_SUPERMIMIC'),
                          generator=git_state(imported.parents[1], 'M61_GENERATOR')),
        generator_module=str(imported))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def validate_distribution(row, *, long=True, timed=False):
    data = row['episode_distribution']
    if (row['invalid_reference_nodes'] or row['online_transitions'] != row['valid_transitions'] or
            row['reference_ends'] != data['reference_end'] or row['falls'] != data['fall'] or
            row['timeout'] != data['time_limit']+data['forced_reset']):
        raise RuntimeError('实际在线采集的边界或参考有效性不符合契约')
    if bool(data['resets'][1]) != long or any(sum(pair[1][2:]) for pair in data['samples'].values()):
        raise RuntimeError('混合采样或长段阶段不符合契约')
    if timed and not data['time_limit']:
        raise RuntimeError('未观察到长段自然走到时间上限')
    if sum(map(sum, data['samples']['transition'])) != row['valid_transitions']:
        raise RuntimeError('采集样本阶段计数不完整')


def checks(args, cfg):
    out = args.out
    if args.mode == 'dry-run':
        return dry_run(args, cfg)
    if args.mode == 'ready':
        check_release(out)
        print('M6.2.1 CUDA 训练前验收通过', flush=True)
        return
    cpu = solver()
    if args.mode in ('generator-check', 'preflight'):
        from .m621_generator import generator_check

        previous = read_preflight(out).get('generator', {})
        if args.mode == 'generator-check' or previous.get('failures') != []:
            result = generator_check(out, args.reference_root, cpu)
            if result['failures']:
                raise RuntimeError(f'长段 Generator 检查失败 {result["failures"]}')
    if args.mode in ('smoke', 'preflight'):
        for n in (args.num_envs,) if args.num_envs else (8, 32, 256):
            previous = {r['envs'] for r in read_preflight(out).get('smoke', [])}
            if args.mode == 'preflight' and n in previous:
                continue
            row = smoke('online', cfg | dict(num_envs=n), args.reference_root, cpu, out,
                        correct=n in (8, 256), setup=setup_collector, describe=effective_config)
            validate_distribution(row)
            _write_stage(out, 'smoke', row)
            print(f'冒烟 {n} 环境，{row["valid_transitions"]} 个在线转移，快照与优化器恢复通过', flush=True)
    if args.mode in ('lifecycle', 'preflight'):
        n = args.num_envs or 256
        previous = {r['envs'] for r in read_preflight(out).get('lifecycle', []) if r['wraps'] >= 2}
        if args.mode == 'lifecycle' or n not in previous:
            row = measure('online', cfg | dict(num_envs=n), args.reference_root, cpu, out, online=True,
                          steps=1536, lifecycle=True, setup=setup_collector, verify=MixedCollector.audit_time_limits)
            validate_distribution(row, timed=True)
            memory = row['memory_samples']
            row['memory_stable'] = max(x['torch_allocated_mib'] for x in memory) - min(
                x['torch_allocated_mib'] for x in memory) < 16 and memory[-1]['gpu_used_mib'] <= max(
                    x['gpu_used_mib'] for x in memory[:-1])+128
            if not row['memory_stable']:
                _write_stage(out, 'lifecycle', row)
                raise RuntimeError('回放回绕期间出现持续显存增长')
            _write_stage(out, 'lifecycle', row)
    if args.mode in ('diagnostics', 'preflight'):
        from .m621_diagnostics import diagnostics
        from .m621_evaluation import freeze_selection

        if args.mode == 'diagnostics' or not read_preflight(out).get('diagnostics'):
            diagnostics(out, args.reference_root, cpu)
        freeze_selection(out, args.reference_root, cpu)
    if args.mode == 'benchmark':
        for n in (args.num_envs,) if args.num_envs else (256, 512):
            for tag in ('P0', 'P1'):
                row = measure('online', cfg | dict(num_envs=n, long_probability=cfg['long_probability'] if tag == 'P1' else 0.),
                              args.reference_root, cpu, out, online=True, steps=BENCHMARK_STEPS, setup=setup_collector,
                              verify=MixedCollector.audit_time_limits if tag == 'P1' else None)
                validate_distribution(row, long=tag == 'P1', timed=tag == 'P1')
                reset = row['episode_distribution']
                row.update(profile=tag, resets_per_million=1e6*sum(reset[k] for k in ('reference_end', 'time_limit', 'fall'))
                           /row['valid_transitions'])
                _write_stage(out, 'benchmark', row, identity=('profile', 'envs', 'graph_cache_slots'))
                print(f'{tag} {n} 环境，采集 {row["collection_fps"]:.0f}、含更新 {row["total_fps"]:.0f} FPS，'
                      f'显存 {row["gpu_used_mib"]:.0f} MiB', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dry-run', 'preflight', 'generator-check', 'diagnostics', 'smoke', 'lifecycle',
                                        'benchmark', 'ready', 'train', 'evaluate', 'render'))
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--group', choices=('online',), default='online')
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--joint', type=int, choices=(1000, 1250, 1500, 1750, 2000))
    parser.add_argument('--resume', action='store_true')
    argv = ['dry-run', *sys.argv[2:]] if sys.argv[1:2] == ['--dry-run'] else sys.argv[1:]
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    saved = {}
    if args.mode == 'train' and args.resume:
        checkpoint = args.out/RUN/'checkpoints/last.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)['effective']
    cfg = config_for(envs=args.num_envs or saved.get('num_envs'), joint=args.joint or saved.get('joint_iterations'),
                     seed=args.seed if args.seed is not None else saved.get('seed'))
    if args.mode == 'train':
        from .m621_diagnostics import fixed_predictions
        from .m621_evaluation import protocol

        def metadata(directory, effective, collector):
            return provenance(directory, effective, collector, evaluation_protocol=protocol, checksums=False,
                              launcher='run_m621_training.sh')

        return train(args, cfg=cfg, directory=args.out/RUN, setup=setup_collector, release=check_release,
                     describe=effective_config, schema='m6.2.1', evaluation='m621_evaluation', metadata=metadata,
                     extra_columns=EXTRA_COLUMNS, fixed_diagnostic=fixed_predictions)
    if args.mode in ('evaluate', 'render'):
        from . import m621_evaluation

        return getattr(m621_evaluation, args.mode)(args.out, args.reference_root)
    return checks(args, cfg)


if __name__ == '__main__':
    sys.exit(main())
