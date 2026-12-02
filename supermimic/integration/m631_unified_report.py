"""从补评结果选择统一权重、生成图表和追加报告。"""

from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory


MODELS = ('J2500', 'J4500', 'J6000')
SUITES = ('forward', 'turning', 'spin', 'dynamic')
LABELS = dict(forward='前进', turning='转弯', spin='旋转', dynamic='动态')
METRICS = ('trials', 'footsteps', 'commands')
REASONS = ('swing_clearance', 'timing_window', 'position_xy', 'continuous_load',
           'unload_duration', 'event_order', 'early_fall', 'invalid_state_or_reference')
SECTION = '## 补充评估与最终权重选择\n'


def read_data(out):
    dest = out/'unified_evaluation'
    lock = json.loads((dest/'selection.json').read_text())
    if set(lock['batches']) != {'frozen_short', 'frozen_long', 'new_short', 'new_long'}:
        raise ValueError('需要完整补评后才能选模')
    data = {}
    for name in METRICS:
        with (dest/f'{name}.csv').open(newline='') as stream:
            measured = list(csv.DictReader(stream))
        count = Counter(r['batch'] for r in measured)
        expected = Counter({key: v[name] for key, v in lock['batches'].items() if v[name]})
        if count != expected:
            raise ValueError(f'补评 {name} 行数与批次记录不同')
        with (out/'final_evaluation'/f'{name}.csv').open(newline='') as stream:
            old = [r | dict(group='J2500' if r['group']=='M63' else 'A1750', cohort='frozen')
                   for r in csv.DictReader(stream) if r['group'] in ('M63', 'A1750')]
        data[name] = old+measured
    expected = dict(zip(SUITES, (45, 72, 72, 9), strict=True))
    for group in (*MODELS, 'A1750'):
        if Counter(r['suite'] for r in select(data['trials'], group=group, cohort='frozen')) != expected:
            raise ValueError(f'{group} 冻结评估数量不齐')
    fresh = {k: len(v) for k, v in lock['fresh'].items()}
    for group in MODELS:
        if Counter(r['suite'] for r in select(data['trials'], group=group, cohort='new')) != fresh:
            raise ValueError(f'{group} 新种子评估数量不齐')
    trials = data['trials']
    if len({(r['group'], *case_key(r)) for r in trials}) != len(trials):
        raise ValueError('发现同一权重的重复试次')
    if any(r['termination'] not in ('fall', 'reference_end', 'time_limit') for r in trials):
        raise ValueError('评估存在参考或物理异常，需先查明原因')
    by_case = defaultdict(list)
    for r in data['footsteps']:
        by_case[(r['group'], *case_key(r))].append(r)
    for r in trials:
        foot = by_case[(r['group'], *case_key(r))]
        if len(foot) != int(r['planned']) or yes(foot, 'matched') != int(r['matched']):
            raise ValueError(f'试次与逐步落脚计数不同：{case_key(r)}')
    return lock, data


def select(rows, **fields):
    return [r for r in rows if all(r.get(k) == v for k, v in fields.items())]


def case_key(row):
    return tuple(row[key] for key in ('cohort', 'suite', 'case', 'seed'))


def yes(rows, key):
    return sum(r.get(key) == 'True' for r in rows)


def values(rows, key, scale=1.):
    return [float(r[key])*scale for r in rows if r.get(key, '') != '']


def avg(rows, key, scale=1.):
    v = values(rows, key, scale)
    return mean(v) if v else None


def fmt(rows, key, scale=1., digits=2):
    v = avg(rows, key, scale)
    return '—' if v is None else f'{v:.{digits}f}'


def recovery_times(rows):
    delay = values(rows, 'settling_ms', .001)
    if not delay:
        return '—'
    p95 = quantiles(delay, n=20, method='inclusive')[-1] if len(delay)>1 else delay[0]
    return f'{median(delay):.2f} / {p95:.2f}'


def match(rows):
    return sum(int(r['matched']) for r in rows), sum(int(r['planned']) for r in rows)


def sign(row):
    yaw = literal_eval(row['command'])[2]
    return int(yaw > 0)-int(yaw < 0)


def reversal(row):
    return row['kind']=='spin_to_spin' and literal_eval(row['old'])[2]*literal_eval(row['request'])[2] < 0.


def stratum(row):
    mode = row['suite']
    seconds = int(float(row['duration_s']))
    duration = seconds if seconds >= 20 else 'short'
    direction = sign(row) if mode in ('turning', 'spin') else 0
    return row['cohort'], mode, duration, direction


def choose(data):
    # 先比较各组连续任务的最差存活和等权存活，再看完整转圈及真实改令恢复。
    trials = data['trials']
    common = Counter(case_key(r) for r in trials if r['group'] in MODELS and r['survived']=='True')
    ranks, details = {}, {}
    for group in MODELS:
        rows = select(trials, group=group)
        packs = defaultdict(list)
        for r in rows:
            packs[stratum(r)].append(r)
        long = {k: Fraction(yes(v, 'survived'), len(v)) for k, v in packs.items() if k[2]!='short'}
        turns = [v for k, v in packs.items() if k[1]=='spin' and k[2]!='short']
        rotation = [Fraction(sum(r['survived']=='True' and r['spin_360']=='True' for r in v), len(v)) for v in turns]
        commands = select(data['commands'], group=group)
        recovery = [Fraction(len(values(v, 'settling_ms')), len(v)) for side in ('frozen','new')
                    if (v := select(commands, cohort=side))]
        reverse = [r for r in commands if reversal(r)]
        short = [r for r in rows if r['suite']=='forward' and float(r['duration_s'])<20.]
        completeness = mean(Fraction(yes(v, 'complete'), len(v)) for v in packs.values())
        matching = mean(Fraction(*match(v)) for v in packs.values())
        paired = [r for r in rows if common[case_key(r)] == len(MODELS)]
        jerk = mean(values(paired, 'upper_jerk')+values(paired, 'lower_jerk'))
        action_rate = avg(paired, 'action_rate_rms')
        rank = (min(long.values()), mean(long.values()), min(rotation), min(recovery), mean(recovery),
                Fraction(len(values(reverse, 'settling_ms')), len(reverse)),
                Fraction(yes(short, 'survived'), len(short)), completeness, matching, -jerk, -action_rate)
        ranks[group] = rank
        limiting = [list(k) for k, v in long.items() if v == rank[0]]
        details[group] = dict(rank=list(map(float, rank)), limiting_survival=limiting, paired_smoothness_trials=len(paired))
    winner = max(MODELS, key=ranks.__getitem__)
    return winner, details


def line(*cells):
    return '| ' + ' | '.join(map(str, cells)) + ' |'


def table(headers, rows):
    return '\n'.join([line(*headers), line(*('---' for _ in headers)), *(line(*r) for r in rows)])


def task_cells(rows):
    n = len(rows)
    matched, planned = match(rows)
    return f'{yes(rows,"survived")}/{n}', f'{yes(rows,"complete")}/{n}', f'{matched}/{planned}'


def counts_by_reason(rows):
    return Counter(reason for r in rows if r['matched']=='False' for reason in literal_eval(r['reasons']))


def report_text(out, lock, data):
    chosen = lock['recommendation']
    winner = chosen['group']
    trials, footsteps, commands = (data[key] for key in METRICS)
    n_fresh = sum(map(len, lock['fresh'].values()))
    weights = [(name, select(trials, group=name)) for name in (*MODELS, 'A1750')]
    sections = [
        SECTION.rstrip(),
        f'本轮独立复用冻结协议中 J2500 与 A1750 的 396 项原始试次，补齐 J4500 和 J6000 各 198 项，'
        f'并对三个候选各运行 {n_fresh} 项新种子配对。旧报告中 J4500 的 36 项补测只保留了汇总，逐事件诊断来自本轮完整复评。'
        '三个候选在同一批 CUDA Newton 环境按各自 Actor 执行。配对初态与逐帧参考在批内逐项核对，补算的冻结试次还核对了旧数据的计划脚印和生效时钟。'
        '沿用 M3.14.1-F、M5.2-C、50 Hz 控制、8 个 Newton 子步和原组合扰动协议。全部指令的步长非负。',
        '新配对种子为 164111（名义）、164119 与 164131（组合扰动）。每个候选包含 6 项前进启停或低步频、'
        '6 项双向 120 s 转弯、6 项双向 120 s 旋转及 18 项动态混合，其中 60 s、120 s 各 9 项。'
        '动态脚本包含原地旋转反向，换向事件按改令前后偏航异号统计。',
        '### 综合结果',
        table(('协议', '权重', '存活', '完整', '落脚匹配', 'Foot RMSE mm', 'Root XY mm', 'Tilt °', 'Heading °',
               '上下肢 Jerk rad/s³', '动作变化率 s⁻¹'), [
            (label, g, *task_cells(part), *(fmt(part, k, scale) for k, scale in (
                ('foot_rmse_m', 1000), ('root_xy_rmse_m',1000), ('root_tilt_rmse_deg',1), ('root_heading_rmse_deg',1))),
             f'{fmt(part,"upper_jerk",digits=0)} / {fmt(part,"lower_jerk",digits=0)}', fmt(part,'action_rate_rms'))
            for cohort, label in (('frozen','冻结 198'), ('new','新种子'))
            for g, rows in weights if (part := select(rows, cohort=cohort))]),
        '跟踪、接触和运动学指标先按试次计算，再等权平均。跌倒试次仅使用有效轨迹前缀，落脚匹配分母仍包含所有计划步。'
        '因此存活较低的权重，其平均误差与平滑性也受有效时长影响。',
        table(('协议 / 模式', '权重', '存活', '完整', '落脚', 'Foot mm', 'Root XY mm / Tilt ° / Heading °',
               '净空 mm / 触地时差 ms', '承重 s / 滑动 mm', '上下肢加速度 rad/s²', '上下肢 Jerk rad/s³ / 动作变化率 s⁻¹'),
              [(f'{label} {LABELS[s]}', g, *task_cells(rr), fmt(rr,'foot_rmse_m',1000),
                f'{fmt(rr,"root_xy_rmse_m",1000)} / {fmt(rr,"root_tilt_rmse_deg")} / {fmt(rr,"root_heading_rmse_deg")}',
                f'{fmt(rr,"swing_clearance_mean_m",1000,1)} / {fmt(rr,"touchdown_timing_rms_s",1000,1)}',
                f'{fmt(rr,"continuous_load_s")} / {fmt(rr,"loaded_segment_slide_mean_mm")}',
                f'{fmt(rr,"upper_acc",digits=1)} / {fmt(rr,"lower_acc",digits=1)}',
                f'{fmt(rr,"upper_jerk",digits=0)} / {fmt(rr,"lower_jerk",digits=0)} / {fmt(rr,"action_rate_rms")}')
               for cohort, label in (('frozen','冻结'), ('new','新'))
               for s in SUITES for g, rows in weights if g in MODELS or s=='forward'
               if (rr := select(rows, cohort=cohort, suite=s))]),
    ]
    paired_keys = Counter(case_key(r) for r in trials if r['group'] in MODELS and r['survived']=='True')
    sections.append(table(('共同存活试次', '权重', '上肢 / 下肢加速度 RMS (rad/s²)',
                           '上肢 / 下肢 Jerk RMS (rad/s³)', '动作变化率 RMS (s⁻¹)'), [
        (len(part), g, f'{fmt(part,"upper_acc")} / {fmt(part,"lower_acc")}',
         f'{fmt(part,"upper_jerk",digits=0)} / {fmt(part,"lower_jerk",digits=0)}', fmt(part,'action_rate_rms'))
        for g in MODELS if (part := [r for r in select(trials, group=g) if paired_keys[case_key(r)]==len(MODELS)])]))
    sections.append('这组平滑性对比只使用三份权重都存活到计划终点的同一组指令与种子。')
    sections.append('### 双向长段与动态恢复')
    sections.append(table(('协议 / 时长', '模式 / 权重', '正偏航存活 / 完整 / 落脚', '负偏航存活 / 完整 / 落脚',
                           '正 / 负实际偏航 rad/s 或累计角 °', '正 / 负转弯半径 m 或漂移末端 (最大) mm',
                           '旋转达 360° 且存活 正 / 负'), [
        (f'{label} {d} s', f'{LABELS[mode]} {g}', ' · '.join(task_cells(pos)), ' · '.join(task_cells(neg)),
         ' / '.join(fmt(r, 'yaw_rate_rad_s' if mode=='turning' else 'cumulative_yaw_deg',
                        digits=3 if mode=='turning' else 1) for r in (pos,neg)),
         ' / '.join(fmt(r, 'turn_radius_m') if mode=='turning' else
                    f'{fmt(r, "center_drift_m", 1000, 0)} ({fmt(r, "max_center_drift_m", 1000, 0)})'
                    for r in (pos,neg)),
         ' / '.join(f'{sum(r["spin_360"]=="True" and r["survived"]=="True" for r in p)}/{len(p)}'
                    for p in (pos,neg)) if mode=='spin' else '—')
        for cohort, label, durations in (('frozen','冻结',(30,60,120)), ('new','新',(120,)))
        for d in durations for mode in ('turning','spin') for g in MODELS
        if (block := [r for r in select(trials, group=g, cohort=cohort, suite=mode) if float(r['duration_s'])==d])
        if (pos := [r for r in block if sign(r)>0]) and (neg := [r for r in block if sign(r)<0])]))
    scopes = {(r['cohort'], r['case'], r['seed']): int(float(r['duration_s']))
              for r in trials if r['suite']=='dynamic'}
    sections.append(table(('协议 / 动态时长', '权重', '存活 / 完整 / 落脚', '生效 / 请求', '存活至生效',
                           '恢复 / 请求', '恢复中位 / P95 (s)', '旋转反向恢复 / 请求 · 中位 / P95 (s)'), [
        (f'{label} {d} s', g, ' · '.join(task_cells(rr)), f'{len(values(cc,"effective_ms"))}/{len(cc)}',
         f'{yes(cc,"survived_to_effect")}/{len(cc)}', f'{len(values(cc,"settling_ms"))}/{len(cc)}', recovery_times(cc),
         f'{len(values(rev,"settling_ms"))}/{len(rev)} · {recovery_times(rev)}')
        for cohort, label, durations in (('frozen','冻结',(26,)), ('new','新',(60,120)))
        for d in durations for g in (*MODELS,'A1750')
        if (rr := [r for r in select(trials, group=g, cohort=cohort, suite='dynamic') if float(r['duration_s'])==d])
        if (cc := [r for r in select(commands, group=g, cohort=cohort)
                   if scopes[(cohort, r['case'], r['seed'])] == d])
        for rev in ([r for r in cc if reversal(r)],)]))
    sections.append('恢复从参考版本生效起计，以连续 20 个控制步内 Foot RMSE ≤15 mm 且 Root Tilt RMSE ≤2° 为准。'
                    '恢复曲线以全部请求为分母，跌倒或下一次改令前未恢复的请求仍保留在分母。中位数和 P95 统计已恢复事件。')
    sections.extend(['### J4500 正偏航旋转落脚诊断',
                     reason_text(footsteps),
                     '### 最终权重选择',
                     decision_text(chosen, data),
                     '同步视频取新种子 164111，按 1× 播放低步频四步、左右转弯、左右原地旋转和完整的 60 s 动态混合。'
                     '转弯与旋转展示各自 120 s 试次的前 30 s。',
                     artifact_links(out)])
    return '\n\n'.join(sections)+'\n'


def reason_text(footsteps):
    headers = ('J4500 试次', '未匹配 / 计划', '净空', '时序', '位置 XY', '连续承重', '卸载', '事件顺序', '提前跌倒')
    records = []
    positive = []
    for cohort, label, spans in (('frozen','冻结',('short',30,60,120)), ('new','新',(120,))):
        for span in spans:
            for direction in (1,-1):
                rr = [r for r in select(footsteps, cohort=cohort, group='J4500', suite='spin')
                      if sign(r)==direction and (float(r['duration_s'])<20 if span=='short'
                                                 else float(r['duration_s'])==span)]
                miss = [r for r in rr if r['matched']=='False']
                reasons = counts_by_reason(miss)
                period = '四步' if span=='short' else f'{span} s'
                records.append((f'{label} {period} {direction:+d}', f'{len(miss)}/{len(rr)}',
                                *(reasons[k] for k in REASONS[:-1])))
                if direction > 0:
                    positive.extend(miss)
    timing = [r for r in positive if 'timing_window' in literal_eval(r['reasons'])]
    known = values(timing, 'timing_error_s', 1000)
    boundary = sum(abs(abs(v)-200.) < 1e-6 for v in known)
    late = sum(v>200.000001 for v in known)
    early = sum(v< -200.000001 for v in known)
    load = sum('continuous_load' in literal_eval(r['reasons']) for r in positive)
    reasons = counts_by_reason(positive)
    short = [r for r in positive if float(r['duration_s'])<20]
    long = [r for r in positive if float(r['duration_s'])>=30]
    short_clearance = counts_by_reason(short)['swing_clearance']
    unload = [r for r in long if 'unload_duration' in literal_eval(r['reasons'])]
    unloading = Counter(round(float(r['unload_s'])*1000) for r in unload)
    durations = '、'.join(f'{ms} ms {n} 次' for ms, n in sorted(unloading.items())) or '无'
    top = [name for name, n in reasons.most_common(3) if n]
    terms = dict(zip(REASONS, ('净空不足','触地时序','落脚位置','承重不足','卸载不足','事件顺序','提前跌倒','物理或参考异常'),
                     strict=True))
    dominant = '、'.join(f'{terms[k]} {reasons[k]} 次' for k in top) or '无未匹配落脚'
    feet = Counter(r['foot'] for r in positive)
    description = (
        f'正偏航共有 {len(positive)} 个未匹配事件，左足 {feet["left"]}、右足 {feet["right"]}。'
        f'较常见的判据为{dominant}。四步段 {len(short)} 个未匹配中，{short_clearance} 个净空不足。'
        f'连续旋转的卸载不足共 {len(unload)} 次，离地时长分布为 {durations}。'
        f'落脚 XY 超过阈值共 {reasons["position_xy"]} 次。'
        f'时序标记中，可见触地晚于窗口 {late} 次，早于窗口 {early} 次，'
        f'正好处在 ±200 ms 边界 {boundary} 次，无可用触地时刻 {len(timing)-len(known)} 次。'
        f'承重不足共 {load} 次。一个未匹配事件可以同时触发多项判据。'
        '阈值沿用卸载至少 100 ms、净空 20 mm、触地时间窗 ±200 ms、落脚 XY 误差 100 mm、连续承重至少 60 ms。'
        '诊断对每步选取最接近成功条件的触地候选。等于 ±200 ms 的时序标记对浮点比较敏感，统计沿用原判定。')
    return table(headers, records)+'\n\n'+description


def decision_text(chosen, data):
    winner, details = chosen['group'], chosen['details']
    labels = ('最差长段存活', '等权长段存活', '最差方向旋转达圈且存活', '最差协议动态恢复', '等权动态恢复',
              '旋转反向恢复', '前进短段存活', '等权完整', '等权落脚')
    scores = table(('权重', *labels), [(g, *(f'{x:.2%}' for x in details[g]['rank'][:len(labels)])) for g in MODELS])
    rank = details[winner]['rank']
    verdict = ('适合作为 M6.4 初始化。' if rank[0] > 0
               else '适合作为 M6.4 的对照初始化，最弱组的连续运动能力仍需重点验收。')
    all_trials = select(data['trials'], group=winner)
    all_switches = select(data['commands'], group=winner)
    new_dynamic = select(all_trials, cohort='new', suite='dynamic')
    long_spin = [r for r in select(all_trials, suite='spin') if float(r['duration_s'])>=30 and sign(r)>0]
    matched, planned = match(long_spin)
    direct = (
        f'{winner} 全部 {len(all_trials)} 个试次中存活 {yes(all_trials, "survived")} 个，'
        f'所有 {len(all_switches)} 次改令中恢复 {len(values(all_switches, "settling_ms"))} 次。'
        f'连续正偏航旋转匹配 {matched}/{planned}（{matched/planned:.2%}）。'
        f'新种子的 {len(new_dynamic)} 个动态试次中，完整任务为 {yes(new_dynamic,"complete")} 个。')
    decision = (f'**推荐 {winner}，联合训练第 {chosen["iteration"]} 轮，原始检查点 `{chosen["source"]}`。** '
                f'该权重{verdict}')
    return (
        '历史冻结的 `best_multidirectional.pt` 仍对应 J2500。本轮按下表从左至右比较，'
        '长段按协议、模式、时长、偏航方向分组，组间等权。若下表全部相同，用三个候选均存活的同一批试次的关节 Jerk、动作变化率决胜。'
        '表中等权完整和落脚覆盖短段、长段和动态组。\n\n'+scores+'\n\n'+decision+direct+
        '前进与转弯的完整性优势仍见于 J2500。J6000 保持了动态恢复，冻结协议的高偏航旋转有多次早停。'
        'M6.4 初始化后的优先验收项是连续正偏航旋转落脚，以及长动态序列的任务完整率。')


def artifact_links(out):
    relative = '../../outputs/'+out.name
    dest = relative+'/unified_evaluation'
    return ' · '.join(f'[{label}]({path})' for label, path in (
        ('最终权重', relative+'/online_multidirectional/checkpoints/best_unified.pt'),
        ('图表', dest+'/unified_comparison.pdf'), ('同步视频', dest+'/unified_comparison.mp4'),
        ('补充试次', dest+'/trials.csv'), ('逐步落脚', dest+'/footsteps.csv'), ('改令记录', dest+'/commands.csv'),
        ('选模与新种子协议', dest+'/selection.json')))


def write_report(out, path):
    lock, data = read_data(out)
    dest = out/'unified_evaluation'
    for name in ('unified_comparison.pdf', 'unified_comparison.mp4'):
        if not (dest/name).is_file():
            raise ValueError(f'缺少已完成的交付物 {name}')
    original = path.read_text()
    prefix = original.partition(SECTION)[0]
    if prefix and not prefix.endswith('\n\n'):
        prefix += '\n' if prefix.endswith('\n') else '\n\n'
    with TemporaryDirectory(dir=path.parent) as scratch:
        edited = Path(scratch)/path.name
        edited.write_text(prefix+report_text(out,lock,data))
        edited.chmod(path.stat().st_mode & 0o777)
        edited.replace(path)


def draw_figures(path, data):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np

    def grid(trials, mode, group, direction, metric):
        result = np.empty((3, 3))
        for i in range(3):
            for j in range(3):
                case = f'{mode}_grid_{i}_{j}_{direction}'
                rows = select(trials, group=group, cohort='frozen', suite=mode, case=case)
                if len(rows) != 3:
                    raise ValueError(f'{group} {case} 的三个种子不齐')
                result[j, i] = avg(rows, 'foot_rmse_m', 1000) if metric=='Foot RMSE (mm)' else 100*yes(rows,'complete')/3
        return result

    colors = dict(zip(MODELS, ('#276e9f', '#c06124', '#357b5d'), strict=True))
    with TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp)/path.name
        with PdfPages(temporary) as book:
            for mode in SUITES[:-1]:
                directions = (1,) if mode=='forward' else (1,-1)
                labels = [(kind, direction) for kind in ('Foot RMSE (mm)', 'Task completion (%)')
                          for direction in directions]
                fig, axes = plt.subplots(len(labels), len(MODELS), figsize=(10, 2.4*len(labels)),
                                         layout='constrained', squeeze=False)
                fig.suptitle(f'{mode.title()} · frozen 3-by-3 command grid')
                values_by_row = [[grid(data['trials'], mode, g, direction, metric) for g in MODELS]
                                 for metric, direction in labels]
                foot_max = max(m.max() for row, (metric, _) in zip(values_by_row, labels, strict=True)
                               if metric.startswith('Foot') for m in row)
                for panels, matrices, (metric, direction) in zip(axes, values_by_row, labels, strict=True):
                    top = foot_max if metric.startswith('Foot') else 100
                    for ax, group, matrix in zip(panels, MODELS, matrices, strict=True):
                        im = ax.imshow(matrix, origin='lower', cmap='cividis', vmin=0, vmax=top)
                        for (j, i), value in np.ndenumerate(matrix):
                            ax.text(i, j, f'{value:.1f}', ha='center', va='center',
                                    color='#111111' if value > .62*top else '#ffffff')
                        ax.set(title=group+(f'  yaw {direction:+d}' if mode!='forward' else ''),
                               xlabel='Step length' if mode=='forward' else ('Length and yaw' if mode=='turning' else 'Yaw magnitude'),
                               ylabel='Frequency', xticks=[0,1,2], yticks=[0,1,2],
                               xticklabels=['low','mid','high'], yticklabels=['low','mid','high'])
                    fig.colorbar(im, ax=list(panels), label=metric, shrink=.85)
                book.savefig(fig)
                plt.close(fig)

            # 同一个事件可触发多条判据，按各组全部计划落脚作分母。
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained', sharex=True)
            fig.suptitle('Spin footstep failure reasons · percentage of planned steps')
            y = np.arange(len(REASONS)-1)
            for row, cohort in zip(axes, ('frozen','new'), strict=True):
                for ax, direction in zip(row, (1,-1), strict=True):
                    for i, group in enumerate(MODELS):
                        steps = [r for r in select(data['footsteps'], cohort=cohort, suite='spin', group=group)
                                 if sign(r)==direction]
                        count = counts_by_reason(steps)
                        ax.barh(y+(i-1)*.23, [100*count[k]/len(steps) for k in REASONS[:-1]], .21,
                                color=colors[group], label=group)
                    ax.set(title=f'{cohort.title()} · yaw {direction:+d}', xlabel='% of planned steps',
                           yticks=y, yticklabels=[r.replace('_',' ') for r in REASONS[:-1]])
                    ax.grid(axis='x', alpha=.25)
            axes[0,0].legend()
            book.savefig(fig)
            plt.close(fig)

            fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained', sharex=True, sharey=True)
            fig.suptitle('Dynamic recovery after command takes effect · all requests as denominator')
            scopes = {(r['cohort'], r['case'], r['seed']): int(float(r['duration_s']))
                      for r in data['trials'] if r['suite']=='dynamic'}
            groups = (('Frozen 26 s', lambda r: r['cohort']=='frozen'),
                      ('New 60 s', lambda r: scopes[(r['cohort'],r['case'],r['seed'])]==60),
                      ('New 120 s', lambda r: scopes[(r['cohort'],r['case'],r['seed'])]==120),
                      ('New spin reversals', lambda r: r['cohort']=='new' and reversal(r)))
            end = max(5., max(values(data['commands'], 'settling_ms', .001)))
            for ax, (title, keep) in zip(axes.flat, groups, strict=True):
                for name in MODELS:
                    rows = [r for r in data['commands'] if r['group']==name and keep(r)]
                    delay = sorted(values(rows,'settling_ms',.001))
                    rate = [100*i/len(rows) for i in range(1, 1+len(delay))]
                    ax.step([0.,*delay,end], [0.,*rate,rate[-1] if rate else 0.],
                            where='post', color=colors[name], label=name)
                ax.set(title=title, xlabel='Seconds since effective command', ylabel='Recovered requests (%)',
                       ylim=(0,101), xlim=(0,end))
                ax.grid(alpha=.25)
            axes[0,0].legend(loc='lower right')
            book.savefig(fig)
            plt.close(fig)
        temporary.replace(path)


def render_policy(out, root, data, winner):
    import numpy as np
    import torch

    from ..kinematics import RobotKinematics
    from ..rotations import mat_to_quat
    from .m410_visuals import render_video
    from .m48_evaluation import load_archive
    from .m50_reference import load_clip, read_manifest
    from .m53_metrics import ARMS

    dest = out/'unified_evaluation'
    media, tracks = load_archive(dest/'gait_preview.npz')
    seed = media['seed']
    rows = {r['case']: r for r in select(data['trials'], group=winner, cohort='new', seed=str(seed))}
    steps = defaultdict(list)
    for r in select(data['footsteps'], group=winner, cohort='new', seed=str(seed)):
        steps[r['case']].append(r)
    titles = dict(forward='Forward · low frequency', turning_left='Left turn', turning_right='Right turn',
                  spin_left='Left spin', spin_right='Right spin', dynamic='Dynamic · 60 seconds')

    def panels(names, *_):
        label = names[0]
        case = media['examples'][label]
        row = rows[case]
        events = steps[case]

        def trajectory(group):
            p, R, q, feet = (tracks[f'{group}_{label}_{k}'] for k in ('p','R','q','foot'))
            quat = mat_to_quat(torch.as_tensor(R)).numpy()
            return dict(state=np.concatenate((p, quat, np.zeros_like(p), np.zeros_like(p), q), -1), feet=feet)

        actual, reference = trajectory(winner), trajectory('ref')
        end = (len(reference['state'])-1)*.02
        visible = [r for r in events if float(r['planned_touch_s']) <= end+1e-9]
        overlay = dict(targets=np.asarray([literal_eval(r['planned_xyz_m']) for r in visible]),
                       touch=np.asarray([float(r['planned_touch_s']) for r in visible]),
                       sides=np.asarray([int(r['foot']=='right') for r in visible]))
        arm = 13+np.ravel(ARMS)
        delta = actual['state'][:, arm]-reference['state'][:len(actual['state']), arm]
        flags = dict(steps=int(row['steps']), termination=row['termination'],
                     foot_position_rmse_m=float(row['foot_rmse_m']), root_xy_rmse_m=float(row['root_xy_rmse_m']),
                     whole_body=dict(arm_rmse_rad=float(np.sqrt(np.square(delta).mean()))),
                     footsteps=[dict(actual_touchdown_s=float(r['actual_touch_s']) if r['matched']=='True' else None)
                                for r in visible])
        caption = (f'{float(row["duration_s"]):.1f} s 试次 · 足部 RMSE {float(row["foot_rmse_m"])*1000:.1f} mm'
                   f' · Root XY {float(row["root_xy_rmse_m"])*1000:.1f} mm')
        return [reference | overlay | dict(title='M3.14.1-F Reference', row=None),
                actual | overlay | dict(title=f'M6.3.1 {winner}', row=flags, caption=caption)]

    clip = load_clip(read_manifest()['train'][1], RobotKinematics('cpu'), 'cpu', root, 'train')
    sections = [(titles[label], seed, (label, 'policy'), 132) for label in titles]
    render_video({}, {}, clip, dest/'unified_comparison.mp4', sections=sections, panels_from=panels,
                 banner=f'Roban M6.3.1 {winner}', panel_clock=True, follow_reference=True)


def finish(out, root):
    import torch
    from .m60_training import write_json

    lock, data = read_data(out)
    winner, details = choose(data)
    dest = out/'unified_evaluation'
    checkpoint_dir = out/'online_multidirectional'/'checkpoints'
    name = lock['checkpoints'][winner]
    source = checkpoint_dir/name
    iteration = int(winner[1:])
    state = torch.load(source, weights_only=False, map_location='cpu', mmap=True)
    if state['progress']['joint'] != iteration:
        raise ValueError('最终检查点训练轮次与选模不一致')
    del state
    selection = dict(group=winner, source=name, iteration=iteration, details=details)
    if lock.get('recommendation', selection) != selection:
        raise ValueError('已记录的推荐与当前评估结果不同')
    print(f'统一权重选择 {winner}，原始检查点 {name}', flush=True)
    draw_figures(dest/'unified_comparison.pdf', data)
    render_policy(out, root, data, winner)
    with TemporaryDirectory(dir=checkpoint_dir) as tmp:
        copied = Path(tmp)/'best_unified.pt'
        shutil.copy2(source, copied)
        copied.replace(checkpoint_dir/'best_unified.pt')
    write_json(dest/'selection.json', lock | dict(recommendation=selection))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/m6_3_1'))
    parser.add_argument('--report', type=Path, default=Path('docs/report/m6.3.1_report.md'))
    args = parser.parse_args()
    write_report(args.out, args.report)
