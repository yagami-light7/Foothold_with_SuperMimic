"""M6.2.2 CUDA 动态预检、性能实测与正式训练入口。"""

from argparse import ArgumentParser
import json
from math import isfinite
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ['SUPERMIMIC_ROBOT'] = 'roban'

import torch

from roban_motion import m313_temporal
from roban_motion.m313_reference import REWARD_FIELDS

from .m48_evaluation import save_archive
from .m50_reference import REPO, REFERENCE_ROOT
from .m60_task import ELBOW, FUTURE, load_source, solver
from .m60_training import dependencies, measure, smoke, train
from .m61_training import _write_stage, git_state, provenance
from .m622_task import COLUMNS, OUTPUT, RUN, config_for, effective_config, setup_collector


BENCHMARK_STEPS = 600


def preflight(out):
    path = out/'preflight.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def check_release(out):
    from .m622_evaluation import protocol

    info = preflight(out)
    g = info.get('generator', {})
    if g.get('cases',0) < 32 or not all(g.get('checks',{}).values()) or g.get('invalid_reference_nodes'):
        raise RuntimeError('尚未通过异构改令参考验收')
    if not {8,32,256} <= {r['envs'] for r in info.get('smoke', []) if r.get('replan_snapshot_exact')}:
        raise RuntimeError('缺少实际改令的 8/32/256 CUDA 冒烟')
    if not any(r['envs']==256 and r['wraps']>=2 and r.get('memory_stable') and r.get('time_limit_audit')
               for r in info.get('lifecycle', [])):
        raise RuntimeError('缺少动态 Replay 两次回绕与时限快照验收')
    if not {256,512} <= {r['envs'] for r in info.get('benchmark', []) if r['measured_steps']==BENCHMARK_STEPS}:
        raise RuntimeError('缺少 256/512 正式更新设计的动态性能实测')
    if info.get('protocol') != protocol() or not info.get('baseline', {}).get('rank'):
        raise RuntimeError('缺少锁定的随机动态协议和 A1750 第零轮')
    if not info.get('wm_diagnostics') or not (out/'wm_dynamic.npz').is_file():
        raise RuntimeError('缺少锁定的 D0/D1/D2 诊断集和历史权重结果')
    return info


def dry_run(args, cfg):
    ck, pars, _, task = load_source('online', cfg, 'cpu', args.reference_root)
    imported = Path(m313_temporal.__file__).resolve()
    result = effective_config('online', cfg, ck, pars) | dict(
        versions=dependencies(), dimensions=dict(obs=task.obs_dim, critic=task.critic_dim, goal=task.goals.spec.dim),
        repositories=dict(supermimic=git_state(REPO, 'M61_SUPERMIMIC'),
                          generator=git_state(imported.parents[1], 'M61_GENERATOR')),
        generator_module=str(imported))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def validate(row):
    commands = row['command_distribution']
    data = row['episode_distribution']
    if row['invalid_reference_nodes'] or row['valid_transitions'] != row['online_transitions']:
        raise RuntimeError('发现无效参考或离线训练样本')
    if any(w.get('field') != 'efm_fluid' for w in row.get('cast_warnings', [])):
        raise RuntimeError('动态预检出现未定位的 Warp 浮点警告')
    requested, published, effective, canceled = (sum(commands[k]) for k in ('requested','published','effective','canceled'))
    if not effective or requested != published or requested != effective+canceled+commands['pending']:
        raise RuntimeError('动态改令未成功生效或队列计数不一致')
    if data['time_limit']+data['forced_reset'] != row['timeout'] or sum(
            map(sum,data['samples']['transition'])) != row['valid_transitions']:
        raise RuntimeError('Episode 统计没有覆盖实际采集')


@torch.no_grad()
def exercise_replan(collector):
    runtime, g = collector.ref, collector.ref.generator
    clock, provider = runtime.clock, runtime.provider
    ids = g.envs[(clock.due >= 0) & (g.ring.head > 60)]
    # 小批预填可能恰好没有动态段，经过正常 Replay 终止路径抽到可测 Episode。
    for _ in range(32):
        if len(ids):
            break
        collector.step(actor=False, force_reset=True)
        ids = g.envs[clock.due >= 0]
    if not len(ids):
        raise RuntimeError('冒烟初始抽样缺少可验证的动态长段')
    wait = max(1, 200-int(g.ring.head[ids].min()))
    clock.due[ids] = g.ring.head[ids]+wait
    for _ in range(wait-1):
        collector.step(actor=False)
    first = collector.sim.ep_step.clone()
    ticket = provider.issue(first)
    offsets = torch.arange(FUTURE+1, device=first.device)
    ticks = first[:, None]+offsets
    old = ticket.sample(ticks, (*REWARD_FIELDS, ELBOW))
    rev = g.ring.revision.clone()
    row = collector.replay.ptr
    collector.step(actor=False, audit=True)
    saved = collector.snapshots.load(torch.full_like(first,row),g.envs)
    after = saved.sample(ticks, (*REWARD_FIELDS, ELBOW))
    torch.testing.assert_close(saved.versions, ticket.versions, atol=0, rtol=0)
    for key in old:
        torch.testing.assert_close(old[key], after[key], atol=0, rtol=0)
    changed = g.envs[(g.ring.revision == rev+1) & (clock.pending >= 0)]
    if not len(changed):
        raise RuntimeError('旧快照验证没有实际触发重规划')
    rewrites = g.ring.get(changed, ticks[changed]).version != ticket.versions[changed]
    if not bool(rewrites.any()):
        raise RuntimeError('冒烟没有在 67 节点快照内覆盖新版本')
    # 在真实物理步中消费改令节点，后续联合更新使用已改令的回放。
    for _ in range(clock.delays.shape[1]-1):
        collector.step(actor=False)
        if not bool((clock.pending[changed] >= 0).any()):
            break
    return dict(replan_snapshot_exact=True, simultaneous=len(changed),
                rewritten_snapshot_nodes=int(rewrites.sum()), snapshot_nodes=FUTURE+1)


def checks(args,cfg):
    out = args.out
    if args.mode == 'dry-run':
        return dry_run(args,cfg)
    if args.mode == 'ready':
        check_release(out)
        print('M6.2.2 动态 CUDA 放行检查通过',flush=True)
        return
    cpu = solver()
    generation = preflight(out).get('generator', {})
    if args.mode == 'generator-check' or (args.mode == 'preflight' and
                                          (not generation or not all(generation['checks'].values()))):
        from .m622_dynamic import generator_check
        generator_check(out,args.reference_root,cpu)
    if args.mode in ('smoke','preflight'):
        previous = {r['envs'] for r in preflight(out).get('smoke', [])}
        for n in (args.num_envs,) if args.num_envs else (8,32,256):
            if args.mode=='preflight' and n in previous:
                continue
            row = smoke('online',cfg | dict(num_envs=n),args.reference_root,cpu,out,correct=n in (8,256),
                        setup=setup_collector,describe=effective_config,exercise=exercise_replan)
            validate(row)
            _write_stage(out,'smoke',row)
            print(f'动态冒烟 {n} 环境，改令批 {row["simultaneous"]}，转移 {row["valid_transitions"]}',flush=True)
    n = args.num_envs or 256
    finished = any(r['envs'] == n and r['wraps'] >= 2 and r.get('memory_stable') and r.get('time_limit_audit')
                   for r in preflight(out).get('lifecycle', []))
    if args.mode == 'lifecycle' or (args.mode == 'preflight' and not finished):
        from .m622_task import DynamicCollector
        row=measure('online',cfg|dict(num_envs=n),args.reference_root,cpu,out,online=True,
                    steps=1536,lifecycle=True,setup=setup_collector,verify=DynamicCollector.audit_time_limits)
        validate(row)
        memory=row['memory_samples']
        row['memory_stable']=max(m['torch_allocated_mib'] for m in memory)-min(m['torch_allocated_mib'] for m in memory)<16 and (
            memory[-1]['gpu_used_mib']<=max(m['gpu_used_mib'] for m in memory[:-1])+128)
        _write_stage(out,'lifecycle',row)
        if not row['memory_stable']:
            raise RuntimeError('两次 Replay 回绕出现持续显存增长')
    if args.mode in ('baseline','preflight'):
        from .m622_evaluation import freeze_baseline
        freeze_baseline(out,args.reference_root,cpu)
    if args.mode in ('diagnostics','preflight'):
        from .m622_diagnostics import prepare
        if args.mode=='diagnostics' or 'wm_diagnostics' not in preflight(out):
            prepare(out,args.reference_root,cpu)
    if args.mode=='benchmark':
        for n in (args.num_envs,) if args.num_envs else (256,512):
            torch.cuda.empty_cache()
            row=measure('online',cfg|dict(num_envs=n),args.reference_root,cpu,out,online=True,
                        steps=BENCHMARK_STEPS,setup=setup_collector,solver_torque=True)
            validate(row)
            _write_stage(out,'benchmark',row)
            print(f'{n} 环境，采集 {row["collection_fps"]:.1f}、含更新 {row["total_fps"]:.1f} FPS，'
                  f'显存 {row["gpu_used_mib"]:.0f} MiB',flush=True)


def adaptive_check(initial, updated, stats):
    packs=updated['datasets']
    healthy=0
    for name,current in packs.items():
        h=current['step16']
        before=initial['datasets'][name]['step16']
        healthy += int(all(isfinite(v) for v in h.values()) and h['normalized']<=max(2.,1.5*before['normalized'])
                       and h['reward_gap']<=max(.02,3*before['reward_gap']))
    losses=all(isfinite(float(stats[k])) for k in ('v_loss','wm_loss','imag_real_reward_gap','critic_gradnorm'))
    return losses and healthy>=2


def save_update_fault(collector, error, stage, iteration):
    replay = collector.replay
    slot = (replay.ptr-1) % replay.T
    detail = dict(stage=stage, iteration=iteration, replay_slot=slot, reason=str(error))
    try:
        sample = {k: replay.data[k][slot].detach().cpu().numpy() for k in ('s','s1','a','r','f','done','timeout')}
        sample['reference_key'] = collector.snapshots.keys[slot].cpu().numpy()
    except RuntimeError:
        detail['device_snapshot_available'] = False
        sample = {}
    save_archive(collector.fault,detail,sample)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('dry-run','preflight','generator-check','benchmark','smoke','lifecycle',
                                        'diagnostics','baseline','ready','train','evaluate','render'))
    parser.add_argument('--group',choices=('online',),default='online')
    parser.add_argument('--out',type=Path,default=OUTPUT)
    parser.add_argument('--reference-root',type=Path,default=REFERENCE_ROOT)
    parser.add_argument('--num-envs',type=int)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--joint',type=int)
    parser.add_argument('--resume',action='store_true')
    argv=['dry-run',*sys.argv[2:]] if sys.argv[1:2]==['--dry-run'] else sys.argv[1:]
    args=parser.parse_args(argv)
    torch.set_num_threads(2)
    saved={}
    if args.mode=='train' and args.resume:
        saved=torch.load(args.out/RUN/'checkpoints/last.pt',map_location='cpu',mmap=True,weights_only=False)['effective']
    cfg=config_for(envs=args.num_envs or saved.get('num_envs'),joint=args.joint or saved.get('joint_iterations'),
                   seed=args.seed if args.seed is not None else saved.get('seed'))
    if args.mode=='train':
        from .m622_diagnostics import fixed_diagnostic
        from .m622_evaluation import ALIASES, protocol

        def metadata(directory, effective, collector):
            return provenance(directory,effective,collector,evaluation_protocol=protocol,
                              checksums=False,launcher='run_m622_training.sh')

        return train(args,cfg=cfg,directory=args.out/RUN,setup=setup_collector,release=check_release,
                     describe=effective_config,schema='m6.2.2',evaluation='m622_evaluation',metadata=metadata,
                     extra_columns=COLUMNS,fixed_diagnostic=fixed_diagnostic,adaptation_check=adaptive_check,
                     joint_wm_guard=False,extra_short_eval=(),initial_aliases=ALIASES,update_fault=save_update_fault)
    if args.mode in ('evaluate','render'):
        from . import m622_evaluation
        return getattr(m622_evaluation,args.mode)(args.out,args.reference_root)
    return checks(args,cfg)


if __name__=='__main__':
    sys.exit(main())
