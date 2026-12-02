"""M6.4 扩展域验收、课程训练和周期评价入口。"""

from argparse import ArgumentParser
from functools import partial
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import load_source,solver
from .m60_training import measure,smoke,train,update_info
from .m61_sampling import PREPARE,TAIL
from .m61_training import provenance
from .m63_task import describe
from .m631_checks import exercise,verify_sampling
from .m631_reference import revision_info
from .m631_training import config_for as baseline_config


OUTPUT = REPO/'outputs/m6_4'
RUN = 'online_multidirectional'


def config_for():
    cfg = baseline_config()
    cfg.update(json.loads((REPO/'configs/roban/m6/m6_4.json').read_text()))
    return cfg


def state(out):
    path = out/'preflight.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def effective_config(cfg,catalogue):
    minimum,maximum = cfg['expansion']['frequency']
    return cfg | dict(train_catalogue=catalogue, command_api='m64_command_api_v1',
                      short_min_tick=PREPARE+4*math.floor(50/maximum)+TAIL,
                      short_max_tick=PREPARE+4*math.ceil(50/minimum)+TAIL)


@torch.no_grad()
def check_physics_isolation(collector):
    from .m60_training import checked_physics

    result = exercise(collector)
    ids = collector.ref.provider.envs[:2]
    episode = collector.ref.provider.episode.clone()
    row = collector.replay.ptr
    bad = collector.physics_failures

    def rejected(sim,before,target,**options):
        after,valid = checked_physics(sim,before,target,**options)
        if valid is not None and not bool(valid.all()):
            raise FloatingPointError('Newton 隔离演练时出现真实物理拒绝')
        return after,ids.new_ones(sim.N,dtype=torch.bool).index_fill_(0,ids[:1],False)

    # 在真实 Newton 推进后注入一行隔离标志，验证该行被剔除且另一行继续。
    with patch('supermimic.integration.m60_training.checked_physics',rejected), patch.object(collector,'fault',None):
        collector.step(actor=False,audit=True)
    replay = collector.replay
    assert collector.physics_failures==bad+1 and collector.last_valid_count==collector.sim.N-1
    assert collector.ref.provider.episode[0]==episode[0]+1
    assert collector.ref.provider.episode[1]==episode[1]
    assert int(replay.data['ep_step'][row,0])==-1 and not bool(replay.data['term'][row,0])
    assert not bool(replay.imagination_allowed[(row-1)%replay.T,0])
    return result | dict(physics_isolation=True, injected_physics=1)


def preflight(args,cfg,gen):
    from .m64_domain import check_evaluation_reference,domain_check,plot_domain
    from .m64_evaluation import d0_baseline,freeze,split_catalogue
    from .m64_task import setup_collector

    out,root = args.out,args.reference_root
    out.mkdir(parents=True,exist_ok=True)
    data = state(out)
    if data.get('revision',gen)!=gen:
        raise ValueError('M6.4 验收记录与当前生成器不符')
    update_info(out/'preflight.json','revision',gen)
    cpu = solver()
    domain = data.get('domain') or domain_check(out,root,cpu,cfg)
    if not (out/'feasible_domain.pdf').is_file():
        plot_domain(out)
    catalogue = domain['catalogue']
    train_pool,held = split_catalogue(catalogue)
    effective = effective_config(cfg,train_pool)
    protocol = freeze(cfg,catalogue,train_pool,held)
    if data.get('evaluation',protocol)!=protocol or data.get('effective_cfg',effective)!=effective:
        raise ValueError('现有验收的复评协议或训练采样发生变化')
    update_info(out/'preflight.json','evaluation',protocol)
    update_info(out/'preflight.json','effective_cfg',effective)
    history = REPO/'outputs/m6_3_1/unified_evaluation/trials.csv'
    update_info(out/'preflight.json','d0_baseline',d0_baseline(history,protocol))
    if not data.get('evaluation_reference'):
        audit = check_evaluation_reference(out,root,cpu,effective,protocol)
        update_info(out/'preflight.json','evaluation_reference',audit)
    setup = partial(setup_collector,start_stage=3,diagnostics=True)
    smokes = data.get('smoke',{})
    for n in (8,256,512):
        if str(n) in smokes and smokes[str(n)]['accepted']:
            continue
        current = effective | dict(num_envs=n)
        try:
            row = smoke('online', current,root,cpu,out,correct=n==8,setup=setup,
                        describe=describe,exercise=check_physics_isolation)
            verify_sampling(row)
            keep = ('valid_transitions','updates','weights_frozen','snapshot','gpu_used_mib','replay_parity',
                    'replan_snapshot_exact','command_effective','old_snapshot_exact','bptt_cut','wm_mask',
                    'physics_isolation','physics_failures','reference_failures','invalid_reference_nodes','injected')
            expected_injections = 3 if n==8 else 2
            value = {k:row[k] for k in keep} | dict(accepted=(row['physics_failures']==1 and
                    row['reference_failures']==row['injected']==expected_injections and not row['invalid_reference_nodes']))
            if not value['accepted'] and n!=512:
                raise RuntimeError(f'{n} 个 Newton 环境出现真实物理或参考拒绝：{value}')
        except (torch.cuda.OutOfMemoryError,FloatingPointError) as exc:
            if n!=512:
                raise
            value = dict(accepted=False,reason=str(exc))
        smokes[str(n)] = value
        update_info(out/'preflight.json','smoke',smokes)
        print(f'M6.4 Newton B{n} 冒烟 {value["accepted"]}',flush=True)
        torch.cuda.empty_cache()
    benchmark = data.get('benchmark',{})
    for n in (256,512):
        if not smokes[str(n)]['accepted'] or (str(n) in benchmark and benchmark[str(n)]['accepted']):
            continue
        try:
            row = measure('online',effective | dict(num_envs=n),root,cpu,out,online=True,
                          steps=30720//n,setup=setup,solver_torque=True)
            verify_sampling(row)
            keep = ('measured_steps','updates','total_fps','collection_fps','gpu_used_mib',
                    'reference_failures','physics_failures','invalid_reference_nodes')
            value = {k:row[k] for k in keep}
            value['accepted'] = (row['updates']==48 and row['gpu_used_mib']<7500 and
                                  not any(row[k] for k in ('physics_failures','reference_failures','invalid_reference_nodes')))
        except (torch.cuda.OutOfMemoryError,FloatingPointError) as exc:
            if n!=512:
                raise
            value = dict(accepted=False,reason=str(exc))
        benchmark[str(n)] = value
        update_info(out/'preflight.json','benchmark',benchmark)
        print(f'M6.4 Newton B{n} 吞吐 {value}',flush=True)
        torch.cuda.empty_cache()
    valid = [(n,benchmark[str(n)]['total_fps']) for n in (256,512)
             if benchmark.get(str(n),{}).get('accepted')]
    if not valid:
        raise RuntimeError('没有通过可用性及吞吐验收的环境规模')
    update_info(out/'preflight.json','selected_envs',max(valid,key=lambda x:(x[1],x[0]))[0])
    return release(out,cfg,gen)


def release(out,cfg,gen):
    from .m64_evaluation import freeze,split_catalogue

    data = state(out)
    eligible = data.get('selected_envs')
    if data.get('revision')!=gen or eligible not in (256,512):
        raise RuntimeError('等待已验证的 M6.4 目录及 Newton 验收')
    catalogue = data['domain']['catalogue']
    pool,held = split_catalogue(catalogue)
    effective = effective_config(cfg,pool)
    if data['evaluation']!=freeze(cfg,catalogue,pool,held) or data['effective_cfg']!=effective:
        raise ValueError('训练、恢复和周期复评须沿用验收协议')
    if not all(data['smoke'][str(n)]['accepted'] for n in (8,eligible)) or not data['benchmark'][str(eligible)]['accepted']:
        raise RuntimeError('选定规模的 Newton 验收不完整')
    if not data['evaluation_reference'] or not (out/'feasible_domain.pdf').is_file():
        raise RuntimeError('缺少冻结动态参考或可行域图')
    return effective | dict(num_envs=eligible)


def dispatch(args,cfg,gen):
    from .m64_evaluation import periodic
    from .m64_task import COLUMNS,setup_collector

    if args.mode=='preflight':
        return preflight(args,cfg,gen)
    if args.mode=='dry-run':
        ck,pars,_,_ = load_source(args.group,cfg,'cpu',args.reference_root)
        print(json.dumps({k:v for k,v in describe(args.group,cfg,ck,pars).items()
                          if not k.endswith('_contract')},ensure_ascii=False,indent=2))
        return
    effective = release(args.out,cfg,gen)
    if args.mode=='ready':
        print(f'M6.4 已通过验收，{effective["num_envs"]} 环境，J4500 初始化',flush=True)
        return
    if args.mode=='periodic':
        return periodic(args.out,args.reference_root,args.iteration,args.last)
    if args.mode in ('evaluate','render'):
        from .m64_final import evaluate,render

        if args.mode=='evaluate':
            return evaluate(args.out,args.reference_root,effective)
        return render(args.out,args.reference_root,args.policy)

    def metadata(directory,config,collector):
        return provenance(directory,config,collector,checksums=False,launcher='run_m64_training.sh',
                          evaluation_protocol=lambda:state(args.out)['evaluation']) | dict(
            generator=gen,initialization_semantics='继承 J4500 三网及 Normalizer，重建优化器、调度和在线回放')

    return train(args,cfg=effective,directory=args.out/RUN,setup=setup_collector,
                 release=lambda out:release(out,cfg,gen),describe=describe,schema='m6.4',
                 evaluation='m64_training',metadata=metadata,extra_columns=COLUMNS,joint_wm_guard=False,
                 on_phase=lambda c,i,active:c.set_training_phase(i,active),
                 on_assessment=lambda c,i,record:c.advance_curriculum(i,record['gate']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generator-check','preflight','dry-run','ready','train','periodic','evaluate','render'))
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--group', choices=('online',), default='online')
    parser.add_argument('--iteration', type=int)
    parser.add_argument('--last', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--policy', help='渲染独立复评中指定的权重')
    argv = ['dry-run', *sys.argv[2:]] if sys.argv[1:2] == ['--dry-run'] else sys.argv[1:]
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    cfg = config_for()
    gen = revision_info(cfg)
    print('M3.14.1 实际生成器配置 '+json.dumps(gen,ensure_ascii=False), flush=True)
    if args.mode=='generator-check':
        from .m64_domain import domain_check
        data = state(args.out)
        if data.get('revision',gen) != gen:
            raise ValueError('验收源码与现有记录不同')
        update_info(args.out/'preflight.json','revision',gen)
        return domain_check(args.out,args.reference_root,solver(),cfg)
    dispatch(args,cfg,gen)


if __name__=='__main__':
    main()
