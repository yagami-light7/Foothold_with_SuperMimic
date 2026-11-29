"""M6.1 训练前验收、实际配置和连续训练入口。"""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import torch

from roban_motion import m313_temporal
from roban_motion.m312_bench import configuration

from ..roban import ROBOT_ID, SOURCE_MJCF, URDF_PATH
from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import load_source, solver
from .m60_training import dependencies, measure, smoke, train, update_info
from .m61_generator import generator_check
from .m61_task import EXTRA_COLUMNS, OUTPUT, RUNS, config_for, effective_config, setup_collector


def git_state(root, label):
    host_status = os.getenv(f'{label}_STATUS')
    if host_status is not None:
        return dict(path=os.environ[f'{label}_ROOT'], mount_path=str(root), commit=os.getenv(f'{label}_COMMIT') or None,
                    working_tree=host_status.splitlines())

    def read(*args):
        result = subprocess.run(['git', '-C', str(root), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=os.environ | {'GIT_OPTIONAL_LOCKS': '0'})
        return result.stdout.strip() if result.returncode == 0 else None

    commit = read('rev-parse', '--verify', 'HEAD')
    working_tree = read('status', '--porcelain', '--untracked-files=normal')
    if working_tree is None:
        raise RuntimeError(f'无法获取工作树状态 {root}')
    return dict(path=str(root), commit=commit, working_tree=working_tree.splitlines())


def provenance(directory, effective, collector, *, evaluation_protocol=None, checksums=True,
               launcher='run_m61_training.sh'):
    if evaluation_protocol is None:
        from .m61_evaluation import protocol as evaluation_protocol

    imported = Path(m313_temporal.__file__).resolve()
    generator = imported.parents[1]

    def checksum(path):
        if not checksums:
            return dict(path=str(path))
        with path.open('rb') as stream:
            return dict(path=str(path), sha256=hashlib.file_digest(stream, 'sha256').hexdigest())

    repositories = dict(supermimic=git_state(REPO, 'M61_SUPERMIMIC'), generator=git_state(generator, 'M61_GENERATOR'))
    archive = directory/'sources.tar.gz'
    with TemporaryDirectory(dir=directory) as scratch:
        temporary = Path(scratch)/archive.name
        with tarfile.open(temporary, 'w:gz') as output:
            for checkout, project, folders in (
                (REPO, 'supermimic', ('supermimic', 'configs/roban/m6')),
                (generator, 'generator', ('roban_motion', 'configs')),
            ):
                for folder in folders:
                    for path in sorted((checkout/folder).rglob('*')):
                        if path.is_file() and path.suffix in ('.py', '.json', '.yaml', '.yml'):
                            output.add(path, arcname=f'{project}/{path.relative_to(checkout)}')
            for name in dict.fromkeys(('run_m61_training.sh', launcher, 'sync_swanlab.py')):
                output.add(REPO/'tools'/name, arcname=f'supermimic/tools/{name}')
        temporary.replace(archive)
    return dict(repositories=repositories, generator_module=str(imported), source_archive=archive.name,
                initial_checkpoint=checksum(REPO/effective['source']),
                motion_prior=checksum(generator/configuration()['prior']),
                model_asset=dict(robot=ROBOT_ID, mjcf=str(SOURCE_MJCF.resolve()), urdf=str(URDF_PATH.resolve()),
                                 sim_mjcf_version=effective['physical_contract']['sim_mjcf_sha256']),
                host_command=os.getenv('M61_COMMAND'), python_command=sys.argv, evaluation=evaluation_protocol(),
                swanlab=dict(mode='independent', initial_status='not_started'),
                offline_bank=collector.bank_details)


def check_release(out):
    from .m61_evaluation import baseline_complete, protocol

    path = out/'preflight.json'
    info = json.loads(path.read_text()) if path.is_file() else {}
    generation = info.get('generator', {})
    if generation.get('grid') != 49 or generation.get('random', 0) < 256 or generation.get('failures') != []:
        raise RuntimeError('连续参数生成验收尚未通过')
    if not baseline_complete(out) or info.get('baseline', {}).get('invalid') != []:
        raise RuntimeError('冻结 A1750 的完整网格与历史基线尚未完成')
    if info.get('protocol') != protocol():
        raise RuntimeError('训练前锁定的评估协议与当前入口不一致')
    if not {8, 32, 256} <= {row['envs'] for row in info.get('smoke', [])}:
        raise RuntimeError('需要 8、32、256 环境的在线冒烟验收')
    slots = config_for()['graph_cache_slots']
    if not {(p, n) for p in ('P0', 'P1') for n in (256, 512)} <= {
            (row['profile'], row['envs']) for row in info.get('benchmark', []) if row.get('graph_cache_slots', 4) == slots}:
        raise RuntimeError('缺少 256/512 环境离散与连续在线配对性能')
    if not any(r['envs'] == 256 and r['wraps'] >= 2 and r.get('graph_cache_slots', 4) == slots
               for r in info.get('lifecycle', [])):
        raise RuntimeError('缺少连续指令下两次完整 Replay 回绕')
    warnings = [w for stage in ('smoke', 'benchmark', 'lifecycle') for r in info.get(stage, [])
                for w in r.get('cast_warnings', [])]
    if any(w.get('field') != 'efm_fluid' for w in warnings):
        raise RuntimeError('复测出现新的 Warp 类型转换警告')
    return info


def _write_stage(out, key, row, *, identity=('envs',)):
    path = out/'preflight.json'
    previous = json.loads(path.read_text()).get(key, []) if path.is_file() else []
    previous = [old for old in previous if any(old.get(field) != row.get(field) for field in identity)]
    update_info(path, key, previous+[row])


def checks(args, cfg):
    if args.mode == 'dry-run':
        ck, pars, _, task = load_source(args.group, cfg, 'cpu', args.reference_root)
        effective = effective_config(args.group, cfg, ck, pars)
        dimensions = dict(obs=task.obs_dim, critic=task.critic_dim, goal=task.goals.spec.dim,
                          critic_network_input=task.critic_dim+task.goals.spec.dim)
        imported = Path(m313_temporal.__file__).resolve()
        sources = dict(supermimic=git_state(REPO, 'M61_SUPERMIMIC'),
                       generator=git_state(imported.parents[1], 'M61_GENERATOR'))
        print(json.dumps(effective | dict(versions=dependencies(), dimensions=dimensions,
                                         reward_normalizer=task.max_step_reward, repositories=sources,
                                         generator_module=str(imported)),
                         ensure_ascii=False, indent=2), flush=True)
        return
    if args.mode == 'ready':
        check_release(args.out)
        print('M6.1 训练前验收已通过', flush=True)
        return
    if args.mode == 'generator-check':
        record = generator_check(args.out, args.reference_root)
        return int(bool(record['failures']))
    cpu = solver()
    if args.mode == 'smoke':
        for n in (args.num_envs,) if args.num_envs else (8, 32, 256):
            row = smoke('online', cfg | dict(num_envs=n), args.reference_root, cpu, args.out,
                        correct=n in (8, 256), setup=setup_collector, describe=effective_config)
            if not row['reset_counts'][3] or row['invalid_reference_nodes']:
                raise RuntimeError('冒烟未覆盖连续 Reset 或存在无效参考节点')
            _write_stage(args.out, 'smoke', row)
            print(f'M6.1 冒烟 {n} 环境，{row["valid_transitions"]} 个有效转移，快照及梯度检查通过', flush=True)
        return
    if args.mode == 'lifecycle':
        n = args.num_envs or 256
        row = measure('online', cfg | dict(num_envs=n), args.reference_root, cpu, args.out, online=True,
                      steps=1536, lifecycle=True, setup=setup_collector)
        if not row['reset_counts'][3] or row['invalid_reference_nodes']:
            raise RuntimeError('生命周期未覆盖连续 Reset 或存在无效参考节点')
        _write_stage(args.out, 'lifecycle', row)
        return
    if args.mode == 'benchmark':
        for n in (args.num_envs,) if args.num_envs else (256, 512):
            for name, ratio in (('P0', 0.), ('P1', .8)):
                test = cfg | dict(num_envs=n, continuous_probability=ratio)
                row = measure('online', test, args.reference_root, cpu, args.out, online=True, setup=setup_collector)
                _write_stage(args.out, 'benchmark', row | dict(profile=name),
                             identity=('profile', 'envs', 'graph_cache_slots'))
                print(f'{name} {n} 环境，采集 {row["collection_fps"]:.0f}、含更新 {row["total_fps"]:.0f} FPS，'
                      f'显存 {row["gpu_used_mib"]:.0f} MiB', flush=True)
        return
    if args.mode == 'control-check':
        for group in ('offline_fixed', 'offline_continuous'):
            control = config_for(group, envs=8)
            # 用小目录验证静态入口和更新，正式连续对照仍使用配置中的 1,024 个随机参数。
            if group == 'offline_continuous':
                control['catalogue_size'] = 16
            row = measure(group, control, args.reference_root, cpu, args.out, online=False,
                          steps=12, setup=setup_collector)
            if row['online_transitions'] or bool(row['reset_counts'][3]) != (group == 'offline_continuous'):
                raise RuntimeError('同源静态对照的实际数据来源或分布有误')
            _write_stage(args.out, 'controls', row, identity=('group',))
            print(f'{group} 静态库 {row["offline_bank"]["sequences"]} 条，短程采集及更新通过', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['dry-run', 'generator-check', 'benchmark', 'smoke', 'lifecycle', 'ready',
                                        'train', 'baseline', 'evaluate', 'render', 'plot', 'control-check'])
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--group', choices=RUNS, default='online')
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--adaptation', type=int)
    parser.add_argument('--joint', type=int)
    parser.add_argument('--graph-cache-slots', type=int)
    parser.add_argument('--wall-seconds', type=float)
    parser.add_argument('--fixed-budget', action='store_true')
    parser.add_argument('--resume', action='store_true')
    argv = sys.argv[1:]
    if argv[:1] == ['--dry-run']:
        argv = ['dry-run', *argv[1:]]
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    cfg = config_for(args.group, envs=args.num_envs, adaptation=args.adaptation, joint=args.joint, seed=args.seed,
                     graph_slots=args.graph_cache_slots)
    if args.mode == 'train':
        if args.wall_seconds is not None and not 0 < args.wall_seconds < float('inf'):
            parser.error('--wall-seconds 必须为正的有限值')
        cfg.update(fixed_budget=args.fixed_budget or args.group != 'online', wall_seconds=args.wall_seconds)
        return train(args, cfg=cfg, directory=args.out/RUNS[args.group], setup=setup_collector,
                     release=check_release, describe=effective_config, schema='m6.1', evaluation='m61_evaluation',
                     metadata=provenance, extra_columns=EXTRA_COLUMNS)
    if args.mode in ('baseline', 'evaluate', 'render', 'plot'):
        from . import m61_evaluation

        return getattr(m61_evaluation, args.mode)(args.out, args.reference_root, args.group)
    return checks(args, cfg)


if __name__ == '__main__':
    sys.exit(main())
