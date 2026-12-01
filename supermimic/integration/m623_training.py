"""从公共适应点启动三组 Actor Bootstrap 消融。"""

from argparse import ArgumentParser, Namespace
from dataclasses import fields
import json
import os
from pathlib import Path
from subprocess import CalledProcessError
import sys
import traceback

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import torch

from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import FUTURE, OnlineTicket, load_source, solver
from .m60_training import (reference_end_tick, restore_models, restore_training,
                           save_checkpoint, scene, train, training_state, update_info, write_json)
from .m61_training import provenance
from .m622_task import COLUMNS, OUTPUT as HISTORY, RUN, config_for as dynamic_config, effective_config, setup_collector
from .m622_training import adaptive_check, check_release as history_release, save_update_fault


OUTPUT = REPO/'outputs/m6_2_3'
SHARED = HISTORY/RUN/'checkpoints'/'adapt_0300.pt'
GROUPS = ('a', 'b', 'c')
AUDITS = (100, 250, 500, 750, 1000)
FIXED_BATCH = 'actor_batch.pt'
AUDIT_KEYS = ('actor_reward_gradnorm', 'actor_bootstrap_gradnorm', 'actor_weighted_bootstrap_gradnorm',
              'actor_bootstrap_reward_ratio', 'actor_raw_bootstrap_reward_ratio', 'actor_grad_cosine')
EXTRA_COLUMNS = (*COLUMNS, *AUDIT_KEYS[2:5], 'actor_update_norm', 'actor_imagined_return',
                 *('fixed_'+key for key in (*AUDIT_KEYS, 'actor_total_gradnorm', 'actor_imagined_return',
                                             'actor_bootstrap')))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def config_for(branch, *, envs=None):
    cfg = dynamic_config(envs=envs)
    options = json.loads((REPO/'configs/roban/m6/m6_2_3.json').read_text())
    betas = options.pop('actor_bootstrap_beta')
    return cfg | options | dict(actor_bootstrap_beta=betas[branch])


def read_preflight(out):
    path = out/'preflight.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def open_shared(path):
    ck = load(path)
    original = load(REPO/dynamic_config()['source'])
    keys = ('task_contract', 'goal_contract', 'physical_contract', 'policy_contract')
    required = {'pi', 'wm', 'critic', 'optimizer', 'rng_cpu', 'rng_cuda', 'reset_rng', 'effective', 'progress'}
    if not required <= ck.keys() or ck.get('group') != 'online':
        raise ValueError('公共检查点缺少完整训练状态')
    progress = ck['progress']
    configs = dynamic_config()
    different = [k for k in configs if k not in ('joint_iterations',) and ck['effective'].get(k) != configs[k]]
    if progress.get('adapt') != configs['adaptation_iterations'] or progress.get('joint') != 0 or not progress.get(
            'adaptation_accepted') or 'sampling_state' not in progress or different:
        raise ValueError(f'公共检查点的适应阶段或采样配置不符：{different}')
    if set(ck['optimizer']) != {'pi', 'wm', 'critic'} or any(ck.get(k) != original.get(k) for k in keys):
        raise ValueError('公共检查点的契约或 Adam 状态不符')
    if ck['pi'].keys() != original['pi'].keys() or any(
            not torch.equal(ck['pi'][k], original['pi'][k]) for k in ck['pi']):
        raise ValueError('公共适应阶段改变了 A1750 Actor 或 Normalizer')
    return ck


def shared_checkpoint(out, root, *, prepare=False):
    fallback = out/'shared'/'checkpoints'/'adapt_0300.pt'
    for path in (SHARED, fallback):
        try:
            return path, open_shared(path)
        except (FileNotFoundError, ValueError) as exc:
            if path.is_file():
                print(f'公共适应点无法复用 {path.name}，{exc}', flush=True)
    if not prepare:
        raise RuntimeError('缺少可用公共适应点，请先执行 preflight')
    from .m622_diagnostics import fixed_diagnostic
    from .m622_evaluation import protocol

    args = Namespace(group='online', out=HISTORY, reference_root=root, resume=(fallback.parent/'last.pt').exists())
    directory = fallback.parent.parent
    cfg = dynamic_config() | dict(joint_iterations=0)
    rc = train(args, cfg=cfg, directory=directory, setup=setup_collector, release=history_release,
               describe=effective_config, schema='m6.2.3-common', extra_columns=COLUMNS,
               fixed_diagnostic=fixed_diagnostic, adaptation_check=adaptive_check, update_fault=save_update_fault,
               metadata=lambda folder, effective, collector: provenance(
                   folder, effective, collector, evaluation_protocol=protocol, checksums=False,
                   launcher='run_m623_ablation.sh'))
    if rc != 0:
        raise RuntimeError('公共适应阶段中断或未通过验收')
    return fallback, open_shared(fallback)


def freeze_batch(collector):
    learner, snapshots = collector.learner, collector.snapshots
    start, history, ticket = learner.sample(collector.replay, snapshots)
    indices = torch.arange(FUTURE+1, device=ticket.first.device)
    ticks = torch.minimum(ticket.first[:, None]+indices, ticket.limit[:, None])
    nodes = ticket.reader(ticket, ticks, ticket.offsets(ticks))
    values = {f.name: getattr(ticket, f.name) for f in fields(ticket) if f.name != 'reader'}
    return dict(start=start, history=history, ticket=values, nodes=nodes,
                end=reference_end_tick(snapshots.provider, ticket.clip))


def unpack_batch(batch, device):
    move = lambda obj: {key: value.to(device) for key, value in obj.items()}
    records = batch['nodes'].to(device)
    envs = torch.arange(len(records), device=device)

    def read(_, ticks, offsets):
        return records[envs[:, None], offsets]

    ticket = OnlineTicket(**move(batch['ticket']), reader=read)
    return move(batch['start']), move(batch['history']), ticket, batch['end'].to(device)


def vector(value, params, *, retain=True):
    grad = torch.autograd.grad(value, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grad, strict=True)])


def control_rng(device):
    # 固定批次使用局部 CUDA 随机状态，诊断结束后恢复训练随机流。
    torch.cuda.default_generators[device.index].manual_seed(62300)


def fixed_audit(learner, batch):
    device = learner.task.default_q.device
    with torch.random.fork_rng(devices=[device]), torch.enable_grad():
        control_rng(device)
        loss, _, _, _, r, b = learner.simulation(*batch)
        stats = learner.actor_gradient_metrics(r, b)
        stats.update(actor_total_gradnorm=vector(loss, tuple(learner.pi.parameters()), retain=False).norm(),
                     actor_imagined_return=r.detach().mean(), actor_bootstrap=b.detach().mean())
    return {'fixed_'+key: x.detach() for key, x in stats.items()}


def gradient_check(learner, batch):
    device = learner.task.default_q.device
    parameters = tuple(learner.pi.parameters())
    other = (*learner.wm.parameters(), *learner.critic.parameters())
    learner.wm.requires_grad_(False)
    learner.critic.requires_grad_(False)
    captured = []
    hook = learner.critic.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    try:
        with torch.random.fork_rng(devices=[device]):
            control_rng(device)
            _, _, _, _, r, b = learner.simulation(*batch)
        hook.remove()
        reward = vector(-r.mean(), parameters)
        bootstrap = vector(-b.mean(), parameters)
        value_input_grad, = torch.autograd.grad(-b.mean(), captured[0], retain_graph=True)
        critic_path = vector(learner.critic(captured[0]).mean(), parameters)
        if not (value_input_grad.norm() > 0 and critic_path.norm() > 0 and bootstrap.norm() > 0):
            raise FloatingPointError('冻结 Critic 的末端值未通过预测状态传播到 Actor')
        original = -(r+b).mean()
        original_grad = vector(original, parameters)
        result = {}
        for branch in GROUPS:
            beta = learner.actor_bootstrap_beta = config_for(branch)['actor_bootstrap_beta']
            loss = learner.actor_objective(r, b)
            weighted = vector(-(beta*b).mean(), parameters)
            total = vector(loss, parameters)
            expected = reward+beta*bootstrap
            torch.testing.assert_close(weighted, beta*bootstrap, atol=3e-6, rtol=3e-4)
            torch.testing.assert_close(total, expected, atol=3e-6, rtol=3e-4)
            if beta == 1.:
                torch.testing.assert_close(loss, original, atol=0, rtol=0)
                torch.testing.assert_close(total, original_grad, atol=0, rtol=0)
            if beta == 0.:
                if weighted.count_nonzero():
                    raise AssertionError('零系数仍存在 Bootstrap 对 Actor 的梯度')
                torch.testing.assert_close(total, reward, atol=0, rtol=0)
            result[branch] = dict(beta=beta, reward=float(reward.norm()), bootstrap=float(bootstrap.norm()),
                                  weighted=float(weighted.norm()), total=float(total.norm()),
                                  cosine=float(torch.nn.functional.cosine_similarity(reward, bootstrap, dim=0)),
                                  linear_max_error=float((total-expected).abs().max()))
        if any(p.requires_grad or p.grad is not None for p in other):
            raise AssertionError('Actor 验证污染 WM/Critic 参数梯度')
        return dict(groups=result, value_input_grad=float(value_input_grad.norm()),
                    critic_value_path_grad=float(critic_path.norm()), original_loss_grad_exact=True,
                    extra_actor_regularizer=False)
    finally:
        hook.remove()
        learner.wm.requires_grad_(True)
        learner.critic.requires_grad_(True)


def smoke(out, root, cpu, path, saved, envs):
    cfg = config_for('a', envs=envs)
    with scene('online', cfg, root, cpu, setup=setup_collector, fault=out/'physics_fault.npz',
               solver_torque=True) as (collector, _, _, _):
        learner, timing = collector.learner, collector.timing
        timing.on = False
        restore_training(collector, saved)
        for index in range(collector.pars.warmup_steps):
            collector.step(actor=False, audit=index in (0, collector.pars.warmup_steps-1))
        count = collector.metrics()
        if count['valid_transitions'] != envs*collector.pars.warmup_steps or (
                count['valid_transitions'] != count['online_transitions'] or count['invalid_reference_nodes']):
            raise RuntimeError('共享 Replay 预填未得到完整的在线转移')
        proof = None
        if envs == 256:
            with torch.random.fork_rng(devices=[learner.task.default_q.device]):
                packed = freeze_batch(collector)
            proof = gradient_check(learner, unpack_batch(packed, learner.task.default_q.device))
            save_checkpoint(out/FIXED_BATCH, packed)
        results = {}
        original = None
        for branch in ('original', *GROUPS):
            seed = load(path)
            restore_models(learner, seed)
            learner.actor_bootstrap_beta = config_for('a' if branch == 'original' else branch)['actor_bootstrap_beta']
            if branch == 'original':
                learner.actor_objective = lambda r, b: -(r+b).mean()
            with torch.random.fork_rng(devices=[learner.task.default_q.device]):
                stats = learner.update(collector.replay, collector.snapshots, timing, gradient_audit=True)
            record = {k: float(v) for k, v in stats.items()}
            if not all(torch.isfinite(v).all() for v in stats.values()) or min(
                    record[k] for k in ('actor_update_norm', 'wm_gradnorm', 'critic_gradnorm')) <= 0:
                raise FloatingPointError(f'{branch} 组未完成有效联合更新')
            if not any(not torch.equal(v.cpu(), seed['critic'][k]) for k, v in learner.critic.named_parameters()):
                raise AssertionError('消融测试中的 Critic 参数未发生更新')
            if branch == 'original':
                original = {n: {k: v.detach().clone() for k, v in values.items()}
                            for n, values in training_state(learner).items()}
                del learner.actor_objective
            else:
                results[branch] = record
                if branch == 'a':
                    for name, values in training_state(learner).items():
                        for key, value in values.items():
                            torch.testing.assert_close(value, original[name][key], atol=0, rtol=0)
                    del original
        del seed
        return dict(envs=envs, transitions=count['valid_transitions'], a_original_one_update_exact=True,
                    groups=results, gradient=proof)


def release(out):
    from .m623_evaluation import D3_ARCHIVE, protocol

    info = read_preflight(out)
    if set(info.get('smoke', {})) != {'8', '32', '256'} or not info['smoke']['256']['gradient'] or (
            info.get('protocol') != protocol() or not info.get('baseline', {}).get('rank') or
            not info.get('D3') or not (out/FIXED_BATCH).is_file() or not (out/D3_ARCHIVE).is_file()):
        raise RuntimeError('缺少 M6.2.3 公共适应点、配对梯度、冒烟或冻结诊断验收')
    if any(v['beta'] != config_for(g)['actor_bootstrap_beta'] for g,v in info['smoke']['256']['gradient']['groups'].items()):
        raise RuntimeError('正式系数与预检实测不一致')
    return info


def preflight(out, root):
    from .m623_evaluation import D3_ARCHIVE, assess, prepare_d3, protocol, selection_cases

    history_release(HISTORY)
    path, saved = shared_checkpoint(out, root, prepare=True)
    out.mkdir(parents=True, exist_ok=True)
    rules = protocol()
    history = read_preflight(out)
    shared = str(path.relative_to(REPO))
    if history and (history.get('shared') != shared or history.get('protocol') != rules):
        raise ValueError('预检续跑的公共状态或冻结评估协议发生变化')
    if not history:
        write_json(out/'preflight.json', dict(shared=shared, protocol=rules))
    cpu = solver()
    smokes = history.get('smoke', {})
    for n in (8, 32, 256):
        if str(n) not in smokes:
            smokes[str(n)] = smoke(out, root, cpu, path, saved, n)
            update_info(out/'preflight.json', 'smoke', smokes)
            print(f'M6.2.3 {n} 环境，三组 Actor、WM、Critic 更新通过', flush=True)
    if not history.get('D3') or not (out/D3_ARCHIVE).is_file():
        update_info(out/'preflight.json', 'D3', prepare_d3(out, root, cpu))
    if not history.get('baseline'):
        baseline = assess({'A1750': ('online', None)}, selection_cases(), root, cpu)
        if baseline.get('error'):
            raise RuntimeError(f'A1750 配对复评异常：{baseline["error"]}')
        update_info(out/'preflight.json', 'baseline', baseline)
    release(out)
    print('M6.2.3 预检全部通过', flush=True)


def run_branch(args):
    from .m623_evaluation import fixed_diagnostic, protocol

    root = args.out
    info = release(root)
    path, shared = shared_checkpoint(root, args.reference_root)
    if str(path.relative_to(REPO)) != info['shared']:
        raise RuntimeError('公共权重与预检记录不一致')
    branch = args.branch
    cfg = config_for(branch) | dict(ablation_branch=branch, shared_adaptation=info['shared'])
    args.out = root/branch
    batch = unpack_batch(load(root/FIXED_BATCH), torch.device('cuda:0'))

    def metadata(directory, effective, collector):
        return provenance(directory, effective, collector, evaluation_protocol=protocol, checksums=False,
                          launcher='run_m623_ablation.sh') | dict(
            branch_initialization='延续公共网络、Normalizer、Adam、轮次和随机流，重新预填 128 步',
            shared_checkpoint=info['shared'])

    return train(args, cfg=cfg, directory=args.out, setup=setup_collector, release=lambda _: release(root),
                 describe=effective_config, schema='m6.2.3', evaluation='m623_evaluation', metadata=metadata,
                 extra_columns=EXTRA_COLUMNS, fixed_diagnostic=lambda _, wm, task: fixed_diagnostic(root, wm, task),
                 joint_wm_guard=False, initial_aliases=('best_dynamic',), initialize=lambda: shared,
                 gradient_audit_at=AUDITS, fixed_actor_audit=lambda learner: fixed_audit(learner, batch),
                 update_fault=save_update_fault)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dry-run', 'preflight', 'ready', 'train', 'evaluate', 'render'))
    parser.add_argument('--group', choices=('online',), default='online')
    parser.add_argument('--branch', choices=GROUPS)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--resume', action='store_true')
    argv = ['dry-run', *sys.argv[2:]] if sys.argv[1:2] == ['--dry-run'] else sys.argv[1:]
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.mode == 'dry-run':
        source, params, _, _ = load_source('online', config_for('a'), 'cpu', args.reference_root)
        path, ck = shared_checkpoint(args.out, args.reference_root)
        effective = effective_config('online', config_for('a'), source, params)
        print(json.dumps(dict(shared=str(path.relative_to(REPO)), adapt=ck['progress']['adapt'],
                              groups={k: config_for(k)['actor_bootstrap_beta'] for k in GROUPS},
                              config={k: v for k, v in effective.items() if not k.endswith('_contract')}),
                         ensure_ascii=False, indent=2))
    elif args.mode == 'ready':
        release(args.out)
    elif args.mode == 'preflight':
        preflight(args.out, args.reference_root)
    elif args.mode == 'train':
        if args.branch is None:
            parser.error('训练进程必须指定分组')
        try:
            return run_branch(args)
        except (FloatingPointError, CalledProcessError, RuntimeError) as exc:
            numerical = isinstance(exc, RuntimeError) and any(
                term in str(exc) for term in ('非有限', 'non-finite', 'device-side assert'))
            if isinstance(exc, FloatingPointError) or numerical or (
                    isinstance(exc, CalledProcessError) and exc.returncode == 76):
                traceback.print_exc()
                return 76
            raise
    else:
        from . import m623_evaluation
        return getattr(m623_evaluation, args.mode)(args.out, args.reference_root)


if __name__ == '__main__':
    sys.exit(main())
