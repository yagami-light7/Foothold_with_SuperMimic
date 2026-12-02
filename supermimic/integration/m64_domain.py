"""F 版指令入口扩展、GPU 可行性试验及正式抽样目录。"""

from ast import literal_eval
from collections import defaultdict
import csv
from itertools import product
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..motion import CONTROL_DT as DT
from .m52_online import write_results
from .m60_evaluation import Case
from .m60_task import ReferenceGenerationError, load_source
from .m60_training import DEVICE, update_info
from .m61_sampling import ANCHORS
from .m61_task import CountedGenerator
from .m622_dynamic import ScriptedCase
from .m63_reference import check_batch, course, finite_case
from .m631_task import AuditedGenerator


MODES = ('forward', 'turning', 'spin')
LENGTHS = (.05, .08, .11, .14, .17, .20, .23, .26, .30)
FREQUENCIES = (.60, .75, .90, 1., 1.10, 1.25, 1.40, 1.50)
YAWS = (.05, .10, .15, .20, .24, .30, .35, .40)
API_LABEL = 'm64_command_api_v1'
BASELINE_FAULT = (.1963463176, .9264712361, .1005307480)


def legal(l, f, w):
    return ((l == 0. or .05-1e-9 <= l <= .30+1e-9) and .60-1e-9 <= f <= 1.50+1e-9
            and (w == 0. or .05-1e-9 <= abs(w) <= .40+1e-9) and (l > 0. or w != 0.)
            and abs(w)*math.ceil(50/f)*DT <= .25+1e-8)


class ExpandedAPI:
    @staticmethod
    def check_commands(command):
        # 只扩展输入许可范围。规划、IK、约束、F 回退和安全检查均使用原实现。
        length, frequency, yaw = command.unbind(-1)
        stopped = (command == 0).all(-1)
        move = (((length == 0.) | ((length >= .05-1e-9) & (length <= .30+1e-9)))
                & (frequency >= .60-1e-9) & (frequency <= 1.50+1e-9)
                & ((yaw == 0.) | ((yaw.abs() >= .05-1e-9) & (yaw.abs() <= .40+1e-9)))
                & ((length > 0.) | (yaw != 0.))
                & (yaw.abs()*(50./frequency.clamp_min(.01)).ceil()*DT <= .25+1e-8))
        if not bool((torch.isfinite(command).all(-1) & (stopped | move)).all()):
            raise ValueError('指令不满足 M6.4 API 或单步偏航上限')


class ExpansionGenerator(ExpandedAPI, CountedGenerator):
    pass


class ExpansionTrainingGenerator(ExpandedAPI, AuditedGenerator):
    pass


def band_of(mode, command, cfg):
    length, frequency, yaw = command
    w = abs(yaw)
    old = cfg['command_range']
    box = cfg['expansion']

    def within(value, bounds):
        return bounds[0]-1e-9 <= value <= bounds[1]+1e-9

    old_freq = old[('frequency', 'turning_frequency', 'spin_frequency')[mode]]
    old_yaw = old['yaw_magnitude'][0], old['turning_yaw_max'] if mode == 1 else old['yaw_magnitude'][1]
    old_length = mode == 2 or within(length, old['forward_length'])
    if old_length and within(frequency, old_freq) and (mode == 0 or within(w, old_yaw)):
        return 0
    soft_length = mode == 2 or within(length, box['mild_length'])
    if soft_length and within(frequency, box['mild_frequency']) and (mode == 0 or within(w, box['mild_yaw'])):
        return 1
    edge_length = mode != 2 and (length < .08-1e-9 or length > .26+1e-9)
    if edge_length or frequency < .75-1e-9 or frequency > 1.40+1e-9 or w > box['stage2_yaw_max']+1e-9:
        return 3
    return 2


def exploration(cfg):
    generator = np.random.default_rng(cfg['expansion']['preflight_seed'])
    entries, rejected = [], defaultdict(int)
    for mode in range(3):
        lengths = (0.,) if mode == 2 else LENGTHS
        yaws = (0.,) if mode == 0 else YAWS
        grid = []
        for cmd in product(lengths, FREQUENCIES, yaws):
            if legal(*cmd):
                grid.append(cmd)
            else:
                rejected[MODES[mode]] += 1 if mode == 0 else 2
        seeds = list(ANCHORS) if mode == 0 else []
        seeds += [course(mode, cfg, a, b, c) for a,b,c in
                  ((0.,.18,.1), (.45,.4,.4), (.78,.83,.6), (1.,1.,1.), (.38,.73,1.))]
        rand = []
        while len(rand) < 30:
            length = 0. if mode == 2 else float(generator.uniform(.05,.30))
            frequency = float(generator.uniform(.60,1.50))
            cap = .25/(math.ceil(50/frequency)*DT)
            w = float(generator.uniform(.05,cap)) if mode else 0.
            cmd = (length, frequency, w)
            if legal(*cmd):
                rand.append(cmd)
        for origin, batch in (('grid', grid), ('legacy', seeds), ('random', rand)):
            for i, (length, frequency, yaw) in enumerate(dict.fromkeys(batch)):
                for sign in (1,-1) if mode else (1,):
                    cmd = (length,frequency,sign*yaw)
                    name = f'{MODES[mode]}_{origin}_{i:03d}_{sign:+d}'
                    entry = finite_case(name, cmd, 0)
                    entries.append((entry, MODES[mode], band_of(mode, cmd, cfg), origin, f'{origin}-{i}'))
    return entries, dict(rejected)


def spread(points, count):
    # 先覆盖参数极值，再用归一化距离补齐内部点。
    pool = list(dict.fromkeys(points))
    if len(pool) <= count:
        return pool
    x = np.asarray(pool)
    x = (x-x.min(0))/np.maximum(np.ptp(x, axis=0), 1e-9)
    indices = list(dict.fromkeys(i for col in range(3) for i in (int(x[:,col].argmin()), int(x[:,col].argmax()))))
    while len(indices) < count:
        distance = np.linalg.norm(x[:,None]-x[indices][None,:], axis=-1).min(1)
        distance[indices] = -1.
        indices.append(int(distance.argmax()))
    return [pool[i] for i in indices[:count]]


def mirrored(rows, mode):
    passed = {tuple(r['command']) for r in rows if not r['failed']}
    return sorted((l,f,w) for l,f,w in passed if w >= 0 and (mode==0 or (l,f,-w) in passed))


def read_probe(path):
    if not path.is_file():
        return []
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return [r | {k: literal_eval(r[k]) for k in ('command','failed')} | dict(band=int(r['band'])) for r in rows]


def evaluate_set(entries, motion, cpu, labels, group):
    try:
        rows, stats = check_batch(entries, motion, cpu, DEVICE, generator_type=ExpansionGenerator, detailed=True)
    except ReferenceGenerationError as exc:
        raise ReferenceGenerationError(f'{group} 参考验收失败：{exc}') from exc
    rows = [r | dict(probe=group, mode=m, band=b, origin=o, pair=p)
            for r,(m,b,o,p) in zip(rows, labels, strict=True)]
    print(f'{group} {sum(not r["failed"] for r in rows)}/{len(rows)} 通过，'
          f'{stats["consumed"]} 帧，{stats["switches"]} 次改令，{stats["seconds"]:.1f}s', flush=True)
    return rows, stats


def scripted_catalogue(catalogue, cfg, *, count, duration, pressure=False):
    rng = np.random.default_rng(cfg['expansion']['preflight_seed']+duration+count)
    def sample(mode, level):
        options = catalogue[MODES[mode]][level]
        l,f,w = options[int(rng.integers(len(options)))]
        return l,f,w

    cases = []
    for i in range(count):
        mode, band = i%3, (i//3)%4
        initial = sample(mode, band)
        if mode and i % 2:
            initial = (initial[0], initial[1], -initial[2])
        switches, prior, kind = [], initial, mode
        # 长段包含同型变化、换型与左右反向。压力批每组三种模式都有稳态和改令环境。
        span = np.arange(225, duration-round(1.80/DT), 225) if not pressure or i%3 != (i//3)%3 else []
        for index, tick in enumerate(span):
            new = kind if index%3==0 else (kind+(i+index)%2+1)%3
            level = (band+(index%4))%4
            cmd = sample(new, level)
            sign = -math.copysign(1., prior[2]) if new==kind and new else (-1)**(i+index)
            cmd = cmd[0],cmd[1],cmd[2]*sign
            if cmd == prior:
                # 重复请求原指令不会发布新版本，测试必须选出真正的改令。
                cmd = next((l,f,w*sign) for l,f,w in catalogue[MODES[new]][level] if (l,f,w*sign)!=prior)
            switches.append((int(tick), f'{MODES[kind]}_to_{MODES[new]}', cmd))
            kind, prior = new, cmd
        cases.append(ScriptedCase(f'mix_{duration}_{i:03d}', initial, duration, 0, 0, switches=tuple(switches)))
    return cases


def domain_check(out, root, cpu, cfg):
    path = out/'generator.csv'
    cache = read_probe(path)
    summary = {}
    _, _, motion, _ = load_source('online', cfg, DEVICE, root)
    def probe(name, pack, *, replace_old_pressure=False):
        existing = [r for r in cache if r['probe'] == name]
        if existing:
            if [r['case'] for r in existing] == [entry[0].name for entry in pack] and all(
                    tuple(r['command']) == e[0].command for r,e in zip(existing,pack,strict=True)):
                return existing
            if not replace_old_pressure:
                raise ValueError(f'{name} 的验收记录与当前输入不同')
            cache[:] = [r for r in cache if r['probe'] != name]
        entries, labels = zip(*[(e[0],e[1:]) for e in pack], strict=True)
        rows, stats = evaluate_set(entries, motion, cpu, labels, name)
        cache.extend(rows)
        write_results(path, cache)
        update_info(out/'preflight.json', name, stats)
        return rows

    entries, filtered = exploration(cfg)
    short = []
    for i in range(0, len(entries), 192):
        short += probe(f'short_{i//192}', entries[i:i+192])
    long, lookup = [], {}
    for mode, label in enumerate(MODES):
        for band in range(4):
            sub = [r for r in short if r['mode']==label and r['band']==band]
            points = mirrored(sub, mode)
            keep = spread(points, 10)
            if mode==0 and band==0:
                keep = list(dict.fromkeys([*ANCHORS, *keep]))
            for j, cmd in enumerate(keep):
                duration = 60 if j%3==0 else 30
                for sign in (1,-1) if mode else (1,):
                    signed = cmd[0],cmd[1],cmd[2]*sign
                    name = f'{label}_b{band}_{j}_{sign:+d}'
                    long.append((Case(name, signed, round(duration/DT), 0, 0), label, band, 'endurance', str(j)))
    for duration in (30,60):
        rows = probe(f'fixed_{duration}', [q for q in long if q[0].steps==round(duration/DT)])
        lookup[duration] = rows
    catalogue = {m: [mirrored([r for pack in lookup.values() for r in pack
                               if r['mode']==m and r['band']==b], i) for b in range(4)] for i,m in enumerate(MODES)}
    if any(len(v)<2 for pack in catalogue.values() for v in pack):
        raise RuntimeError(f'扩展各档需要能供训练和留出复评使用的配对指令：{catalogue}')
    for seconds,count in ((30,9),(60,12)):
        cases = scripted_catalogue(catalogue,cfg,count=count,duration=round(seconds/DT))
        rows = probe(f'dynamic_{seconds}', [(c, 'dynamic', -1, 'mixed', c.name) for c in cases])
        if any(r['failed'] for r in rows):
            raise RuntimeError(f'{seconds}s 动态扩展域出现质量失败')
    for n in (256,512):
        cases = scripted_catalogue(catalogue,cfg,count=n,duration=cfg['expansion']['pressure_steps'],pressure=True)
        # 压力长度要让 0.60 Hz 的固定旋转至少完成四次交替落脚。
        rows = probe(f'pressure_{n}', [(c, 'dynamic', -1, 'pressure', c.name) for c in cases],
                     replace_old_pressure=True)
        if any(r['failed'] for r in rows):
            raise RuntimeError(f'B{n} 扩展压力验收未通过')
    old = [Case('m631_fault_428',BASELINE_FAULT,600,0,0)]
    old += [Case(f'old_{m}_{s:+d}',course(i,cfg,.58,.71,1.,s),3000,0,0)
            for i,m in enumerate(MODES) for s in ((1,-1) if i else (1,))]
    regression = probe('legacy_regression', [(c, 'old',0,'legacy',c.name) for c in old])
    if any(r['failed'] for r in regression):
        raise RuntimeError('旧指令回归未通过')
    output = {m: [[list(c) for c in band] for band in pool] for m,pool in catalogue.items()}
    summary.update(api=API_LABEL, api_filtered=filtered, short_passed=sum(not r['failed'] for r in short),
                   short_total=len(short), fixed_passed=sum(not r['failed'] for p in lookup.values() for r in p),
                   fixed_total=len(long), catalogue=output)
    update_info(out/'preflight.json','domain',summary)
    return summary


def plot_domain(out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import BoundaryNorm,ListedColormap
    from matplotlib.patches import Patch

    rows = {tuple(r['command']): 1 if r['failed'] else 2 for r in read_probe(out/'generator.csv')
            if r['probe'].startswith('short_') and r['origin']=='grid'}
    colors = ('#d6dce3','#c85944','#3f896b')
    cmap = ListedColormap(colors)
    levels = BoundaryNorm((-.5,.5,1.5,2.5),cmap.N)
    legend = [Patch(facecolor=c,label=s) for c,s in zip(
        colors,('API / per-step yaw filter','Physics check failed','Short reference passed'),strict=True)]
    with TemporaryDirectory(dir=out) as tmp:
        destination = Path(tmp)/'feasible_domain.pdf'
        with PdfPages(destination) as book:
            def page(title, commands, x,xlab, y,ylab, shape):
                fig,axes = plt.subplots(*shape,figsize=(3.25*shape[1]+1,2.4*shape[0]+1),
                                         layout='constrained',squeeze=False)
                fig.suptitle(title)
                for ax,(caption,make) in zip(axes.flat,commands,strict=True):
                    field = [[rows.get(make(a,b),0) for a in x] for b in y]
                    ax.imshow(field,origin='lower',aspect='auto',cmap=cmap,norm=levels)
                    ax.set(xticks=range(len(x)),yticks=range(len(y)),xticklabels=[f'{v:g}' for v in x],
                           yticklabels=[f'{v:g}' for v in y],xlabel=xlab,ylabel=ylab,title=caption)
                    ax.tick_params(axis='both',labelsize=8)
                fig.legend(handles=legend,loc='outside lower center',ncol=3)
                book.savefig(fig)
                plt.close(fig)
            page('Forward · sampled length and frequency',[('Yaw 0',lambda l,f:(l,f,0.))],
                 LENGTHS,'Length (m)',FREQUENCIES,'Frequency (Hz)',(1,1))
            for sign in (1,-1):
                page(f'Turning · yaw sign {sign:+d}', [(f'Yaw {sign*w:+.2f}',lambda l,f,w=w:(l,f,sign*w))
                                                        for w in YAWS],
                     LENGTHS,'Length (m)',FREQUENCIES,'Frequency (Hz)',(2,4))
            page('Spin · sampled yaw and frequency',[(f'Yaw sign {s:+d}',lambda w,f,s=s:(0.,f,s*w))
                                                       for s in (1,-1)],
                 YAWS,'|yaw| (rad/s)',FREQUENCIES,'Frequency (Hz)',(1,2))
        destination.replace(out/'feasible_domain.pdf')


def check_evaluation_reference(out,root,cpu,cfg,protocol):
    from .m64_evaluation import unpack

    _,_,motion,_ = load_source('online',cfg,DEVICE,root)
    # 配对初态会扰动 Newton，参考仍由名义姿态生成；按参考脚本去重。
    chosen = {}
    for records in protocol.values():
        for suite,case in unpack(records):
            if suite=='D3':
                key = case.command,case.steps,case.switches
                chosen.setdefault(key,case)
    cases = list(chosen.values())
    rows,stats = evaluate_set(cases,motion,cpu,[('dynamic',-1,'evaluation',c.name) for c in cases],'evaluation_D3')
    if any(r['failed'] for r in rows):
        raise RuntimeError('冻结评估中的动态参考未通过 F 验收')
    cached = [r for r in read_probe(out/'generator.csv') if r['probe']!='evaluation_D3']
    write_results(out/'generator.csv',cached+rows)
    return stats | dict(cases=len(rows))
