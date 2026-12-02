"""锁定的 M3.14.1-F 及无后退参考验收。"""

import os
from pathlib import Path

from roban_motion import m313_temporal
from roban_motion.m312_bench import configuration
from roban_motion.m314_experiments import Case as GeneratorCase, FAULT, execute, pressure

from ..motion import CONTROL_DT as DT
from .m60_training import DEVICE, update_info
from .m622_dynamic import ScriptedCase
from .m63_reference import MODES, course


def revision_info(cfg):
    commit = os.getenv('M61_GENERATOR_COMMIT')
    revision = os.getenv('ROBAN_REFERENCE_REVISION')
    module = Path(m313_temporal.__file__).resolve()
    if (commit != cfg['generator_commit'] or revision != cfg['generator_revision'] or
            not hasattr(m313_temporal.TemporalGenerator, 'failures') or
            module.parent.parent != Path('/workspace/Humanoid_Online_Motion_Generator')):
        raise RuntimeError(f'加载的生成器版本不符：{module}，{revision}，{commit}')
    physics = configuration()
    return dict(revision=revision, commit=commit, module=str(module),
                host_root=os.getenv('M61_GENERATOR_ROOT'), ik=physics['ik'], online=physics['online'])


def dynamic_cases(cfg, seeds, seconds=26):
    # 覆盖三类模式双向切换及原模式内的偏航反转，长段循环使用不同指令。
    sequences = ((0, 1, 1, 2, 2, 0, 2, 1, 0), (2, 2, 1, 1, 0, 1, 2, 0, 1),
                 (1, 0, 2, 1, 1, 2, 2, 0, 2))
    current = round(seconds/DT)
    tail = round(cfg['command_tail_s']/DT)
    dticks = round(4.25/DT)
    cases = []
    for seed, perturb in seeds:
        for i, sequence in enumerate(sequences):
            values = []
            for j, tick in enumerate(range(0, current-tail+1, dticks)):
                mode = sequence[j % len(sequence)]
                fraction = (.23+.31*j+.19*i) % 1
                cmd = course(mode, cfg, fraction, 1-fraction, fraction, (-1)**(i+j))
                values.append((tick, mode, cmd))
            switches = tuple((t, f'{MODES[prev]}_to_{MODES[mode]}', cmd)
                             for (_, prev, _), (t, mode, cmd) in zip(values[:-1], values[1:], strict=True))
            cases.append(ScriptedCase(f'dynamic_{i}_{seconds}s', values[0][2], current, seed, 0,
                                      perturb, switches=switches))
    return cases


def generator_check(out, cfg, cpu, data):
    fixed = [GeneratorCase(f'{MODES[mode]}_{sign}_120s', MODES[mode],
                           course(mode, cfg, .58, .71, 1., sign), 120)
             for mode in range(3) for sign in ((1,) if mode == 0 else (-1, 1))]
    fixed.append(GeneratorCase('fault_428', 'turning', FAULT, 12))
    mixed = [GeneratorCase(c.name, 'dynamic', c.command, duration,
                           switches=tuple((t, cmd) for t, _, cmd in c.switches))
             for duration in (60, 120) for c in dynamic_cases(cfg, [(6310, False)], duration)[:2]]
    for label, cases in (('fixed', fixed), ('dynamic', mixed)):
        if label in data:
            continue
        rows, timing, changes, _ = execute(cpu, cases, DEVICE, robust=True, revision='F', label=label)
        if any(not r['accepted'] for r in rows) or timing['version_errors'] or any(
                r['effective_tick'] < 0 for r in changes):
            raise RuntimeError(f'生成器 {label} 验收失败：{[r for r in rows if not r["accepted"]]}')
        if any(r['mode'] == 'spin' and abs(r['root_yaw_deg']) <= 360 for r in rows):
            raise RuntimeError('原地旋转未完成整圈')
        data[label] = dict(rows=rows, timing=timing, switches=len(changes))
        update_info(out/'preflight.json', 'generator', data)
        print(f'F {label} 验收 {len(rows)} 条，消费 {timing["consumed"]} 帧，改令 {len(changes)} 次', flush=True)
    for n in (256, 512):
        label = f'batch_{n}'
        if label in data:
            continue
        row, failures = pressure(cpu, DEVICE, n, 320, 63131, revision='F', stable_protocol=True,
                                 exclude_backward=True)
        if failures or not row['complete'] or row['consumed'] != n*320:
            raise RuntimeError(f'F B{n} 在线短测失败：{row}，{failures[:3]}')
        data[label] = row
        update_info(out/'preflight.json', 'generator', data)
        print(f'F B{n} 在线消费 {n*320} 帧通过', flush=True)
