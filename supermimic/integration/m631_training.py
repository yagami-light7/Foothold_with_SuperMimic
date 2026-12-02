"""M6.3.1 的 CUDA 验收与单策略训练入口。"""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
import sys

import torch

from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import solver
from .m63_training import RUN, config_for as previous_config, state
from .m631_reference import generator_check, revision_info

OUTPUT = REPO/'outputs/m6_3_1'


def config_for(*, envs=None):
    cfg = previous_config(envs=envs)
    cfg.update(json.loads((REPO/'configs/roban/m6/m6_3_1.json').read_text()))
    cfg['command_range'].pop('backward_length')
    cfg.pop('gentle_backward_length')
    return cfg



def candidates(cfg):
    return {'A1750': (cfg['source'], 1750),
            'J250': ('outputs/m6_3/online_multidirectional/checkpoints/iter_0250.pt', 250),
            'J400': ('outputs/m6_3/online_multidirectional/checkpoints/iter_0400.pt', 400)}


def use_weights(cfg, name):
    path, index = candidates(cfg)[name]
    return cfg | dict(source=path, source_iteration=index, initialization=name)


def selection(out, root, cfg, cpu):
    from .m60_evaluation import Case
    from .m622_dynamic import serialized
    from .m63_evaluation import compact, enabled_modes, ranking, roll, short_protocol
    from .m63_reference import course

    modes = enabled_modes(cfg)
    entries = short_protocol(cfg)
    entries += [(name, Case(f'{name}_init_15s_{sign}', course(mode, cfg, .44, .60, .42, sign),
                            750, 63103, 0, True))
                for mode, name in enumerate(modes) for sign in ((1,) if mode == 0 else (-1, 1))]
    paths = historical_paths(cfg)
    rows = roll(paths, [c for _, c in entries], root, cpu)[0]
    if any(r['termination'] in ('physics_error', 'reference_error') for r in rows):
        raise RuntimeError('初始化配对复评存在严重物理或参考错误')
    tags = {c.name: k for k, c in entries}
    totals, details = {}, {}
    for name in paths:
        pack = [r for r in rows if r['group'] == name]
        details[name] = compact(pack)
        totals[name] = {mode: ranking([r for r in pack if tags[r['case']] == mode]) for mode in modes}
    baseline = totals['A1750']
    score = lambda model: tuple(sum(v[i] for v in model.values())/len(modes) for i in range(4))
    base = score(baseline)
    passing = []
    for name in ('J250', 'J400'):
        forward = totals[name]['forward']
        value = score(totals[name])
        keep = (forward[1] >= baseline['forward'][1]-.05 and forward[2] >= baseline['forward'][2]-.05 and
                -forward[3] <= max(.015, -1.20*baseline['forward'][3]))
        gains = value[2] >= base[2]+.05 and (value[0] >= base[0]+.05 or value[1] >= base[1]+.10)
        if keep and gains:
            passing.append(name)
    winner = max(passing, key=lambda n: score(totals[n])) if passing else 'A1750'
    result = dict(selected=winner, trials_per_policy=len(entries), candidates=details, ranks=totals,
                  eligible=passing, cases=[dict(mode=k, **serialized(c)) for k, c in entries])
    print(f'初始化三组各 {len(entries)} 个配对试次，采用 {winner}，分项 {totals}', flush=True)
    return result


def historical_paths(cfg):
    # 原初始模型由基线加载器读取，仍保留它在 M6.0 中的组别语义。
    return {name: ('online', None if name == 'A1750' else REPO/path)
            for name, (path, _) in candidates(cfg).items()}


def release(out, cfg, gen):
    from .m63_evaluation import protocol

    data = state(out)
    if data.get('revision') != gen or data.get('protocol') != protocol(cfg):
        raise RuntimeError('生成器版本或冻结评估协议与验收记录不同')
    if set(data.get('generator', {})) != {'fixed', 'dynamic', 'batch_256', 'batch_512'}:
        raise RuntimeError('缺少 F 的回归或在线短测')
    if set(data.get('smoke', {})) != {'8', '32', '256', '512'} or any(
            not data['smoke'][str(n)]['accepted'] for n in (8, 32, 256)):
        raise RuntimeError('缺少真实 Newton 冒烟')
    bench = data.get('benchmark', {})
    chosen = str(data.get('selected_envs'))
    if set(bench) != {'256', '512'} or chosen not in bench or not bench[chosen]['accepted']:
        raise RuntimeError('缺少等预算吞吐对照')
    if data.get('initialization', {}).get('selected') not in candidates(cfg):
        raise RuntimeError('缺少配对初始化选择')
    return data


def preflight(out, root, cfg, gen):
    from .m60_training import measure, smoke, update_info
    from .m63_evaluation import protocol
    from .m631_checks import exercise, verify_sampling
    from .m631_task import setup_collector

    data, cpu = state(out), solver()
    if data.get('revision', gen) != gen or data.get('protocol', protocol(cfg)) != protocol(cfg):
        raise RuntimeError('当前源码或协议与已有预检记录不同')
    generator_check(out, cfg, cpu, data.get('generator', {}))
    update_info(out/'preflight.json', 'revision', gen)
    update_info(out/'preflight.json', 'protocol', protocol(cfg))
    setup = partial(setup_collector, start_stage=3, diagnostics=True)
    smokes = data.get('smoke', {})
    for n in (8, 32, 256, 512):
        if str(n) in smokes:
            continue
        try:
            row = smoke('online', config_for(envs=n), root, cpu, out, correct=n == 8,
                        setup=setup, exercise=exercise)
            verify_sampling(row)
            if row['invalid_reference_nodes'] or row['injected'] != (3 if n == 8 else 2):
                raise RuntimeError('冒烟出现真实拒绝节点或隔离用例计数不符')
            keep = ('envs', 'valid_transitions', 'online_transitions', 'weights_frozen', 'snapshot', 'gpu_used_mib',
                    'updates', 'optimizer_restore', 'parity', 'replay_parity', 'coordinate_max', 'replan_snapshot_exact',
                    'revised_nodes', 'command_effective', 'failure_terminal', 'old_snapshot_exact',
                    'healthy_clock_unchanged', 'reset_retry', 'bptt_cut', 'wm_mask', 'injected')
            value = {k: row[k] for k in keep} | dict(accepted=True)
            print(f'{n} 环境真实 Newton 学习和故障隔离通过，{row["valid_transitions"]} 条有效转移', flush=True)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            if n != 512:
                raise
            value = dict(envs=n, accepted=False, reason=str(exc))
        smokes[str(n)] = value
        update_info(out/'preflight.json', 'smoke', smokes)
        torch.cuda.empty_cache()
    initial = data.get('initialization')
    if initial is None:
        initial = selection(out, root, cfg, cpu)
        update_info(out/'preflight.json', 'initialization', initial)
    benchmark = data.get('benchmark', {})
    for n in (256, 512):
        if str(n) in benchmark:
            continue
        try:
            row = measure('online', use_weights(config_for(envs=n), initial['selected']), root, cpu, out, online=True,
                          steps=61440//n, setup=setup, solver_torque=True)
            verify_sampling(row)
            keep = ('envs', 'measured_steps', 'updates', 'total_fps', 'collection_fps', 'gpu_used_mib',
                    'torch_peak_mib', 'valid_transitions', 'reference_failures', 'invalid_reference_nodes')
            value = {k: row[k] for k in keep}
            value['accepted'] = not row['reference_failures'] and row['updates'] == 96 and row['gpu_used_mib'] < 7500
            value['reset_host_ms'] = next((r['host_s']*1000/r['calls'] for r in row['phases']
                                          if r['module'] == 'reset_refill'), None)
            print(f'{n} 环境，96 次更新，实测 {row["total_fps"]:.1f} 转移/秒，显存 {row["gpu_used_mib"]:.0f} MiB', flush=True)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            if n != 512:
                raise
            value = dict(envs=n, accepted=False, reason=str(exc))
        benchmark[str(n)] = value
        update_info(out/'preflight.json', 'benchmark', benchmark)
        torch.cuda.empty_cache()
    base, faster = benchmark['256'], benchmark['512']
    envs = 512 if smokes['512']['accepted'] and faster['accepted'] and (
        not base['accepted'] or faster['total_fps'] >= base['total_fps']) else 256
    update_info(out/'preflight.json', 'selected_envs', envs)
    release(out, cfg, gen)
    print(f'M6.3.1 前置验收完成，采用 {envs} 环境和 {initial["selected"]}', flush=True)


def dispatch(args, cfg, gen):
    from . import m63_evaluation
    from .m60_task import load_source
    from .m60_training import train
    from .m61_training import provenance
    from .m63_task import describe
    from .m631_task import COLUMNS, setup_collector

    if args.mode == 'dry-run':
        info = state(args.out)
        cfg = use_weights(config_for(envs=info.get('selected_envs')), info.get('initialization', {}).get('selected', 'A1750'))
        ck, pars, _, _ = load_source(args.group, cfg, 'cpu', args.reference_root)
        print(json.dumps({k: v for k, v in describe(args.group, cfg, ck, pars).items()
                          if not k.endswith('_contract')}, ensure_ascii=False, indent=2))
        return
    if args.mode == 'preflight':
        return preflight(args.out, args.reference_root, cfg, gen)
    info = release(args.out, cfg, gen)
    if args.mode == 'ready':
        print(f'M6.3.1 F 已放行，{info["selected_envs"]} 环境，{info["initialization"]["selected"]}', flush=True)
        return
    if args.mode == 'periodic':
        if not args.iteration:
            raise ValueError('周期评估需要有效轮次')
        return m63_evaluation.periodic(args.out, args.reference_root, args.iteration, last=args.last, cfg=cfg)
    if args.mode == 'evaluate':
        return m63_evaluation.evaluate(args.out, args.reference_root, cfg=cfg, historical=historical_paths(cfg))
    if args.mode == 'render':
        return m63_evaluation.render(args.out, args.reference_root)
    if args.mode == 'unified-evaluate':
        from .m631_unified import evaluate

        return evaluate(args.out, args.reference_root, cfg)
    if args.mode == 'unified-render':
        from .m631_unified_report import finish

        return finish(args.out, args.reference_root)

    def metadata(directory, effective, collector):
        return provenance(directory, effective, collector, evaluation_protocol=lambda: m63_evaluation.protocol(cfg),
                          checksums=False, launcher='run_m631_training.sh') | dict(
            generator=gen, initialization_semantics='继承三网及 Normalizer，重建 Adam、学习率时钟和在线回放')

    effective = use_weights(config_for(envs=info['selected_envs']), info['initialization']['selected'])
    return train(args, cfg=effective, directory=args.out/RUN, setup=setup_collector,
                 release=lambda out: release(out, cfg, gen), describe=describe, schema='m6.3.1',
                 evaluation='m631_training', metadata=metadata, extra_columns=COLUMNS, joint_wm_guard=False,
                 on_phase=lambda c, i, active: c.set_training_phase(i, active),
                 on_assessment=lambda c, i, record: c.advance_curriculum(i, record['gate']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dry-run', 'generator-check', 'preflight', 'ready', 'train', 'periodic',
                                         'evaluate', 'render', 'unified-evaluate', 'unified-render'))
    parser.add_argument('--group', choices=('online',), default='online')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--iteration', type=int)
    parser.add_argument('--last', action='store_true')
    argv = ['dry-run', *sys.argv[2:]] if sys.argv[1:2] == ['--dry-run'] else sys.argv[1:]
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    cfg = config_for()
    gen = revision_info(cfg)
    print('M3.14.1 实际生成器配置 ' + json.dumps(gen, ensure_ascii=False), flush=True)
    if args.mode == 'generator-check':
        generator_check(args.out, cfg, solver(), state(args.out).get('generator', {}))
    else:
        return dispatch(args, cfg, gen)


if __name__ == '__main__':
    sys.exit(main())
