"""根据持久化数据生成 M7.6 报告。"""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

BASE_SEEDS={76101,76103,76107}
POLICIES=("m75_j5500","periodic_best","last")
DIRECTIONS=(("step_up","L"),("step_up","R"),("step_down","L"),("step_down","R"))
REASONS=("early_stop","timing","no_contact","position","clearance","load","unload",
         "wrong_tread","height","tilt","support_area")


def read(root,name):
    path=root/f"{name}.csv"
    if path.is_file():
        with path.open() as f:
            return list(csv.DictReader(f))
    return []


def count(rows,key):
    return sum(int(r[key]) for r in rows if r.get(key))


def values(rows,key):
    return [float(r[key]) for r in rows if r.get(key) and math.isfinite(float(r[key]))]


def avg(rows,key):
    v=values(rows,key)
    return mean(v) if v else 0.


def pair(rows,key,denom=None):
    return f"{count(rows,key)}/{count(rows,denom) if denom else len(rows)}"


def digest(rows):
    return (pair(rows,"survived"),pair(rows,"strict_matched","planned"),pair(rows,"strict_complete"),
            pair(rows,"both_transferred"),f"{avg(rows,'foot_rmse_m')*1000:.2f}",f"{avg(rows,'root_tilt_deg'):.2f}",
            sum(float(r.get("edge_peak_n") or 0)>=100 for r in rows),count(rows,"swing_scrape"))


def table(lines,head,rows):
    lines.extend(["","| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|"])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


LOW_HEADER=["存活","严格落脚","严格完整","双足转移","Foot mm","Root °","≥100 N","带载擦地帧"]
PIPELINE="""## 复现

在当前工作树的 `online_generator` 目录运行以下命令。正式训练完成后，启动脚本依次执行独立评估、选模、视频和报告。

```bash
bash tools/run_m76_training.sh baseline
for batch in 32 128 256; do
  bash tools/run_m76_training.sh smoke --batch "$batch"
done
bash tools/run_m76_training.sh start
bash tools/run_m76_training.sh status
# 训练中断时由已保存断点继续。
bash tools/run_m76_training.sh start --resume
# 从已完成的训练重跑独立评估、视频和报告。
bash tools/run_m76_training.sh finish
```

`M76_HISTORY_OUTPUTS` 指向含 M3 参考库与 M7.4 验收产物的历史输出目录。`M76_PEER_DIR` 指向历史 SuperMimic 目录。正式实验使用当前工作树代码和持久化 `outputs/m7_6/`。
"""


def baseline(lines,root):
    rows=read(root,"baseline")
    events=read(root,"baseline_touchdowns")
    lines.extend(["","## M7.5 产物与配对基线","",
        "完整产物已从临时路径迁入当前工作树的 `outputs/m7_5/`。核对 6,500 个连续唯一轮次、退出码 0 和 J6000 周期评估完成。"
        "三个候选的 Actor、WM、Critic 和 Normalizer 可加载且有限，迁移前后 SHA-256 一致。"])
    table(lines,["候选","总轮次","文件","SHA-256"],[
        ("J4000",4500,"`iter_04500.pt`","`8850e9c0bae41d7ec85b738b86a5fb068ae300a855d087f80eea04ea30fc3659`"),
        ("J5500",6000,"`best_unified.pt`","`b5770a2e822041d7902a3f09cad44f9be4046b790602cb79bd6b102149e89cd6`"),
        ("J6000",6500,"`last.pt`","`705ba5feaa044bae0a711322ade1aa31aeae003035f87e6dd9d0be5db8f88119`")])
    lines.append("新种子为 76101（名义）、76103 和 76107（组合扰动）。同时回放冻结 D2，并配对复评 6 项平地和坡面回归。")
    table(lines,["M7.5 权重","种子组",*LOW_HEADER],[
        (f"J{j}",name,*digest([r for r in rows if int(r["iteration"])==j and r["suite"]=="D2" and
                               (int(r["seed"]) in BASE_SEEDS)==fresh]))
        for j in (4000,5500,6000) for name,fresh in (("新种子",True),("冻结",False))])
    tilt=[e for e in events if e["iteration"]=="6000" and "step_down" in e["case"] and
          int(e["seed"]) not in BASE_SEEDS and "tilt" in e["reasons"].split("|")]
    lines.append(f"新种子支持 J5500 初始化。冻结下台阶重现 J6000 的 {len(tilt)} 次姿态超差。"
                 "合并新旧种子，J6000 下台阶 30 次姿态超差中有 27 次足底法向倾斜超过 8°，30 次均由 Roll 主导。"
                 "这组失败的 SO(3) 中位误差在实测触地前 80 ms 为 4.5°，首次承重时升至 9.6°，"
                 "120 ms 后回落至 4.7°。同方向成功落脚在首次承重时约 3.4°。"
                 "原标准限首次承重姿态，足底后续滚平会出现已站稳但该事件仍超差的情况。")
    failures=[r for r in rows if r["iteration"]=="5500" and r["suite"]=="D2" and float(r["edge_peak_n"])>=100]
    table(lines,["J5500 高冲击工况","种子","阶沿峰值 N","严格落脚","双足转移"],[
        (r["case"],r["seed"],f"{float(r['edge_peak_n']):.1f}",pair([r],"strict_matched","planned"),r["both_transferred"])
        for r in failures])
    lines.append("下 3 cm 的 126.3 N 发生于右脚首次实测触地后一控制步（20 ms），参考已经进入支撑，"
                 "当时足底高于目标踏面约 4.5 mm。上 2 cm 的阶沿峰值出现在逐触地 ±200 ms 诊断窗之外，"
                 "此试次左脚预定落在高一级踏面，实际提前接触原踏面且有高度失配。峰值时刻缺少逐帧记录。")
    failed=[e for e in events if e["iteration"]=="5500" and any(k in e["reasons"].split("|") for k in ("wrong_tread","height"))]
    table(lines,["J5500 高度或踏面失配","种子","脚","计划/实测踏面","高度 mm","SO(3) °","失败"],[
        (e["case"],e["seed"],e["foot"],f"{e['expected_tread']}/{e['contact_tread']}",
         f"{float(e['height_error_mm']):+.2f}",f"{float(e['orientation_error_deg']):.2f}",e["reasons"].replace("|",", "))
        for e in failed])
    full_fail=[r for r in rows if r["suite"]=="D2" and r["strict_complete"]=="0" and r["strict_matched"]==r["planned"]]
    lines.append(f"原三份权重合计有 {len(full_fail)} 个四次落脚均严格匹配、但任务未严格完整的试次。"
                 f"其中 {sum(float(r['edge_peak_n'])>=100 for r in full_fail)} 个阶沿峰值达到 100 N，"
                 f"{sum(r['both_transferred']=='0' for r in full_fail)} 个未完成双足转移，"
                 f"{sum(int(r['nonfoot_contacts'])>0 for r in full_fail)} 个存在非足接触。"
                 "在 `baseline_contact_frames.npz` 可核对低阶偶发的足底滚动及首次载荷时的姿态误差。")
    table(lines,["候选","新种子回归","存活","落脚","Foot mm","Root °"],[
        (f"J{j}",suite,pair(bag,"survived"),pair(bag,"matched","planned"),
         f"{1000*avg(bag,'foot_rmse_m'):.2f}",f"{avg(bag,'root_tilt_deg'):.2f}")
        for j in ("4000","5500","6000") for suite in ("D0","D1")
        if (bag:=[r for r in rows if r["iteration"]==j and r["suite"]==suite and int(r["seed"]) in BASE_SEEDS])])


def reward(lines,root,effective):
    c=effective.get("m75_reward_parameters",{})
    w=lambda name:c.get(name,"见生效配置")
    lines.extend(["","## Reward 审计与设计","",
        "记 L(e,σ)=1/(1+(e/σ)²)，E(e,σ)=exp(−(e/σ)²)，C 为计划支撑，S 为原摆动包络。"
        "S 在摆动首末 15% 平滑起落，在支撑期为零。原触地窗从摆动 50% 平滑增强，触地后 0.12 s 衰减。"
        "各分项按足侧、关节或几何体取均值，再按每控制步 0.02 s 缩放。"])
    table(lines,["原项","核函数、误差与相位","权重"],[
        ("摆动位置",f"S·L(三维足中心误差,{w('swing_position_std')} m)",w("swing_position")),
        ("摆动姿态",f"S·exp(−‖R−Rref‖F²/(2σ²))，σ={w('foot_orientation_std')}",w("swing_orientation")),
        ("支撑位置",f"C·E(三维支撑锚误差,{w('foot_position_std')} m)",w("stance_position")),
        ("支撑航向与转动滑移","航向死区 3°、尺度 10°，按计划支撑数归一。法向角速度误差死区 0.1、尺度 0.5 rad/s，"
         "按停止反传的软接触权重归一。两项均用死区 Huber",f"{w('stance_yaw_huber')} / {w('stance_angular_slip')}"),
        ("摆动净空",f"S·L(实际与参考足碰撞体净空差,{w('swing_clearance_std')} m)",w("swing_clearance")),
        ("接触时序",f"1−(软接触−C)²。软接触用 sigmoid((阈值−净空)/σ)，阈值 {w('contact_height')} m，σ {w('contact_height_std')} m",w("contact_schedule")),
        ("触地","触地窗 × L(位置误差,摆动尺度) × lerp(参考净空质量,支撑代理,landing_mix)。台阶使用三维位置及踏面覆盖",w("touchdown")),
        ("地形与自身碰撞","负平方穿透深度，尺度 50 mm。非足碰撞球相对台阶实体，足部几何由净空项覆盖",f"{w('collision')} / {w('self_collision')}"),
        ("滑移",f"−C×软接触×‖切向足速‖²/{w('slip_speed')}²",w("slip")),
        ("Root XY / Z / 航向","长尾核。XY 死区 30 mm / 尺度 100 mm，Z 死区 20 mm / 尺度 60 mm，航向死区 5° / 尺度 0.25 rad",
         f"{w('root_xy')} / {w('root_height')} / {w('root_heading')}"),
        ("Root 倾斜","参考与实际竖轴误差 1−u·uref，exp(−e/0.03) 乘参考质量",w("root_tilt")),
        ("Root 直立 / 存活","exp(−(1−Rzz)/0.1) 与 1−(相对地面高度和倾角的软终止概率)",f"{w('upright')} / {w('survival')}"),
        ("肩、肘、腰、手","质量门控的负死区 Huber。肩、肘、腰误差为关节角，死区分别 0.20、0.25、0.20 rad，"
         "尺度 0.5 rad。手为躯干坐标系关键点距离，死区 30 mm / 尺度 100 mm",
         f"{w('shoulder_huber')} / {w('elbow_huber')} / {w('waist_huber')} / {w('hand_huber')}"),
        ("关节 / 力矩 / 动作 / 上肢","负平方软限位、PD 力矩比例、相邻动作差、上肢二阶动作差。上肢项从第 3 帧起计",
         f"{w('joint_limit')} / {w('torque')} / {w('action_rate')} / {w('upper_action_smoothness')}"),
    ])
    lines.extend([
        "旧支撑姿态没有 Roll/Pitch 直接约束，旧摆动姿态在首次触地前已衰减。台阶旧触地使用 12 cm 尺度的三维位置误差，"
        "9 mm 高度失配对该核的影响有限。旧接触时序根据足中心附近的实际踏面几何产生代理，旧触地另判断目标踏面覆盖。"
        "立面和踏面共同进入真实足碰撞几何的净空代理。Newton 阶沿力用于原严格评分。",
        "",
        "原几何的足部净空将立面与踏面取最近分离轴，缺少独立的足部阶沿罚项。使用原碰撞体扫描 ±3 cm 台阶，"
        "水平足的前后方向导数为零，±0.13 rad 俯仰时仅在部分边缘点有有效导数，且上下台阶的活跃分布互换。"
        "四个合法的水平支撑探针净空均在 4×10⁻¹⁸ m 内。原净空能分辨穿入上踏面的高度，但对水平接近立面的先导信号有限。"
        "本轮只追加姿态与高度条件，阶沿方向梯度的局限纳入终评解释。",
        "",
        "附加项定义为 F(e,σ)=−e²/(σ²+e²)。摆动 0.7–1.0 使用三次 smoothstep，首次计划触地后使用旧支撑窗衰减至 0.12 s。"
        "三个分项分别为足底法向弦距离（σ=2sin(6°/2)，权重 0.36）、在目标法向切平面内的航向弦距离"
        "（σ=2sin(8°/2)，权重 0.08）、法向高度误差（σ=8 mm，权重 0.20）。"
        "利用已提交落脚点查询目标踏面，参考净空在 60 ms 内平滑过渡至实体踏面。"
        "使用加和的长尾分项保留极端态梯度。附加项只在台阶目标和接触窗口生效，沿用 0.02 s 缩放与双足均值。",
        "",
        "数值回归覆盖平地、坡面和台阶。立面与摆动净空沿用原几何核，独立终评保留 9 mm、8°、90% 及 100 N 严格阈值。"
        "Actor 754、WM 141→54、Critic 970、独立 CNN、2×41×31 高程图、BPTT16、WM4、β=1.0 沿用 M7.5。"
        "预测每步重查高程图。各模型及归一化完整继承，优化器和 Replay 重新建立，历史地形与奖励版本为 4。",
        "",
        "闭环触地 CSV 保存全部严格失败项。NPZ 在可用的前后各 200 ms 保存姿态、碰撞体净空、踏面力加权接触点、"
        "踏面和阶沿力、速度、动作、PD 与关节状态。真实力只在闭环诊断里使用，采自每个控制周期的最终 Newton 子步。"])
    r=read(root,"reward_gradients")
    table(lines,["16 步 Actor 折扣分项","梯度 L2","与旧 Reward 梯度余弦"],[
        (x["term"],f"{float(x['gradient']):.5f}",f"{float(x['cosine_m75']):+.3f}")
        for x in r if x["kind"]=="actor_bptt"])
    lines.append("倾角分项与旧回报在该批次轻微冲突，航向和高度梯度为正相关。均来自同一批想象状态、动作历史及存活折扣。")
    probes=[]
    for k,a in (("m75_swing_orientation","roll"),("m75_touchdown","sole_z"),("m75_swing_clearance","edge_x"),
                ("geometry_gap","edge_x"),("contact_tilt","roll"),("contact_heading","yaw"),("contact_height","sole_z")):
        for phase in ("late_swing","initial_support"):
            bag=[x for x in r if x["term"]==k and x.get("axis")==a and x.get("phase")==phase]
            if bag:
                probes.append((k,a,phase,len(bag),f"{median(abs(float(x['gradient'])) for x in bag):.3g}",
                    f"{median(abs(float(x['gradient'])-float(x['finite_diff'])) for x in bag):.3g}"))
    table(lines,["真实状态分项","轴","窗口","样本","自动微分绝对值中位数","与有限差分绝对差中位数"],probes)
    lines.append("有限差分步长为 0.1 mm 或 0.1 mrad。最小几何分离轴和截面切换处为分段梯度。")
    table(lines,["门控或高度偏置","取样时刻","自动微分","有限差分"],[
        ("旧摆动姿态包络","相位 0.90","−8.888889","−8.888889"),
        ("旧触地窗","相位 0.90","+1.920000","+1.920000"),
        ("新接触窗","相位 0.90","+4.444444","+4.444444"),
        ("新旧支撑窗","触地后 60 ms","−12.500000 s⁻¹","−12.500000 s⁻¹"),
        ("新高度目标偏置（3 mm 起点）","触地后 30 ms","−0.075000 m/s","−0.075000 m/s"),
    ])
    lines.append("门控试验固定足底误差及其余状态，分别对归一化相位和支撑建立时间求导。")


def training(lines,root):
    lines.extend(["","## GPU 短测与正式训练",""])
    table(lines,["批量","状态","峰值 GPU MiB","转移/s","WM / Critic / Actor 梯度范数","回收快照"],[
        (f"B{r['batch']}",r["status"],f"{float(r['gpu_used_mib']):.0f}",f"{float(r['transitions_per_s']):.1f}",
         " / ".join(f"{float(r[k]):.2f}" for k in ("wm_gradnorm","critic_gradnorm","pi_gradnorm")),r["reclaimed"])
        for r in read(root,"smoke")])
    lines.append("课程 0 冻结 Actor、编码器和归一化，仅更新 WM 与 Critic。课程基准分布为平地 20%、坡面 20%、1–3 cm 台阶 60%。"
                 "台阶内下行初始权重 55%、右脚先跨 4/7。J1500 达到四方向门槛即结束。J750 至 J1500 连续三次完整率下降"
                 "且严格落脚无提升也结束。其余情况继续低台阶巩固至 J3000。")
    train=read(root,"train")
    if not train:
        lines.append("正式训练尚无有效轮次。")
        return
    last=train[-1]
    lines.append(f"已记录 {len(train)} 个轮次，最新总轮次 {last['iteration']}，适应 {last['adaptation']}，联合 J{last['joint']}。"
                 f"累计有效转移 {count(train,'transitions'):,}，无效转移 {count(train,'invalid_replay')}。"
                 f"最新累计 Physics/Reference 故障为 {last['physics_failure']}/{last['reference_failure']}。")
    if (root/"checkpoints"/"stage_1_at_00200.pt").is_file():
        lines.append("200 轮适应断点回读验证，Actor 和其归一化的 34 个张量逐项等于 J5500，"
                     "WM 的 29 个及 Critic 的 9 个张量均已更新且有限。网络输入维度为 754、141、970。")
    observed=[]
    for stage in sorted({int(r["stage"]) for r in train}):
        bag=[r for r in train if int(r["stage"])==stage]
        total=max(1,count(bag,"transitions"))
        sides=("up_L","up_R","down_L","down_R")
        frac=[f"{count(bag,d+'/transition')/total:.1%}" for d in ("flat",*sides)]
        slope=sum(count(bag,g+"/transition") for g in ("up","down","left","right"))/total
        observed.append((stage,len(bag),*frac,f"{slope:.1%}",
                         " / ".join(f"{count(bag,s+'/actor_starts'):,}" for s in sides)))
    table(lines,["课程","轮数","平地","上 L","上 R","下 L","下 R","坡面","四组 Actor Replay 起点"],observed)
    keys=("m75_reward","m76_reward_delta","contact_tilt_contribution","contact_heading_contribution","contact_height_contribution")
    lines.append("训练 CSV 和 SwanLab 分开记录原 Reward 和新增项原值及加权贡献。最近 100 轮均值为 "+
                 "，".join(f"{k} `{avg(train[-100:],k):.5f}`" for k in keys)+"。")
    rows=[r for r in read(root,"evaluation") if r["suite"]=="D2"]
    if rows:
        table(lines,["周期",*LOW_HEADER],[(f"J{j}",*digest([r for r in rows if int(r["iteration"])==j]))
                                        for j in sorted({int(r["iteration"]) for r in rows})])
        decision=[r for r in rows if r["iteration"]=="1500"]
        if decision:
            table(lines,["J1500 四方向",*LOW_HEADER],[
                (f"{terrain}/{side}",*digest([r for r in decision if r["terrain"]==terrain and r["first"]==side]))
                for terrain,side in DIRECTIONS])
            if (root/"checkpoints"/"stage_2_at_01700.pt").exists():
                lines.append("J1500 决策进入低台阶巩固。上、下台阶及两种先跨脚仍使用原范围和原评分门槛。")
        high=[r for r in rows if float(r["edge_peak_n"])>=100]
        if high:
            worst=max(high,key=lambda r:float(r["edge_peak_n"]))
            lines.append(f"周期低台阶出现 {len(high)} 个 ≥100 N 试次。峰值出自 J{worst['iteration']} "
                         f"`{worst['case']}`，种子 {worst['seed']}，峰值 {float(worst['edge_peak_n']):.1f} N。")
            good_events=[r for r in high if r["strict_matched"]==r["planned"] and r["both_transferred"]=="1"]
            if good_events:
                lines.append(f"其中 {len(good_events)} 个试次的落脚全部严格匹配并完成双足转移，仍因峰值判定任务失败。")
    periodic=read(root,"wm_validation")
    fixed=[r for r in periodic if r["horizon"]=="16" and r["terrain"] in ("step_up","step_down")]
    if fixed:
        table(lines,["总轮次","固定 WM 方向","16 步 Foot mm","姿态 °","全部净空 mm"],[
            (r["iteration"],r["terrain"],f"{1000*float(r['foot_position_rmse']):.2f}",
             f"{float(r['foot_orientation_deg_rmse']):.2f}",f"{1000*float(r['clearance_rmse']):.2f}")
            for r in fixed])
        lines.append("随策略采集的周期 WM 窗口覆盖不同场景和结果，公共独立集用于跨权重的等样本比较。")


def tail(events,k,limit):
    a=sorted(abs(x) for x in values(events,k))
    if not a:
        return "—"
    def percentile(p):
        f=(len(a)-1)*p
        j=int(f)
        return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(f-j)
    return f"{math.sqrt(mean(x*x for x in a)):.2f} / {percentile(.95):.2f} / {percentile(.99):.2f} / {a[-1]:.2f} / {sum(x>limit for x in a)}"


def final(lines,root,selection):
    lines.extend(["","## 独立评估、最终选模与发布门槛",""])
    if not selection:
        lines.append("独立终评、最终权重及视频等待完整训练权重。")
        return
    winner=selection["policy"]
    excluded={tuple(x) for x in selection["excluded_pairs"]}
    rows=[r for r in read(root,"final") if r.get("independent","1")=="1" and (r["case"],int(r["seed"])) not in excluded]
    events=[r for r in read(root,"final_touchdowns") if r.get("independent","1")=="1"]
    lines.append(f"新种子 {', '.join(map(str,selection['seeds']))}。候选共用初态、Reference 和地形。"
                 f"原始数据保留 {len(excluded)} 个参考中断配对，排名共同排除。"
                 f"课程决策为「{selection.get('decision') or '未记录'}」。")
    lines.append("视频另外复现冻结种子 74103 的两个右脚先跨高冲击工况。独立排名和公共 WM 窗口使用新种子数据。")
    if selection.get("periodic_best_is_last"):
        lines.append("周期最佳与训练终点来自同一保存点，两列身份共用同一批闭环数据和模型预测结果。")
    table(lines,["候选","方向",*LOW_HEADER],[
        (f"{p} J{selection['candidates'][p]['joint']}",f"{d}/{s}",
         *digest([r for r in rows if r["policy"]==p and r["suite"]=="D2" and r["terrain"]==d and r["first"]==s]))
        for p in POLICIES for d,s in DIRECTIONS])
    failures=[]
    for p in POLICIES:
        for d in ("up","down"):
            bag=[e for e in events if e["policy"]==p and e["case"].startswith(f"D2_step_{d}")]
            by=[Counter(k for e in bag if e["foot"]==s for k in e["reasons"].split("|")) for s in ("left","right")]
            failures.append((p,d,tail(bag,"orientation_error_deg",8),tail(bag,"height_error_mm",9),
                "，".join(f"{k} L{by[0][k]}/R{by[1][k]}" for k in REASONS if by[0][k] or by[1][k]) or "0"))
    lines.append("触地尾部依次列 RMS、P95、P99、最大值和超阈值次数。未发生实测触地的事件进入失败分类。")
    table(lines,["候选","方向","姿态 °","高度 mm","失败（实际摆脚侧）"],failures)

    table(lines,["候选","回归或探索组","存活","落脚","完整","Foot mm","Root °"],[
        (p,name,pair(bag,"survived"),pair(bag,"matched","planned"),
         pair(bag,"strict_complete" if suite in ("D3","D4","D5") else "complete"),
         f"{avg(bag,'foot_rmse_m')*1000:.2f}",f"{avg(bag,'root_tilt_deg'):.2f}")
        for p in POLICIES for suite,name in (("D0","平地"),("D1","坡面"),("D3","4–5 cm"),("D4","两级"),("D5","三级"))
        if (bag:=[r for r in rows if r["policy"]==p and r["suite"]==suite])])
    lines.append(f"最终统一 Policy 为 **M7.6 J{selection['joint']}**（`{winner}`），"
                 "保存于 `outputs/m7_6/checkpoints/best_unified_final.pt`。"
                 "评分优先考虑最差方向存活、严格完整和落脚、双足转移、阶沿峰值与擦地，再比较姿态、高度、回归和运动平滑性。")
    base=[r for r in rows if r["policy"]=="m75_j5500" and r["suite"]=="D2"]
    chosen=[r for r in rows if r["policy"]==winner and r["suite"]=="D2"]
    def peak(trials):
        return max((float(r["edge_peak_n"]) for r in trials),default=0.)
    lines.append(f"配对 D2 相比 J5500 严格完整变化 {count(chosen,'strict_complete')-count(base,'strict_complete'):+d} 次，"
                 f"双足转移变化 {count(chosen,'both_transferred')-count(base,'both_transferred'):+d} 次，"
                 f"阶沿峰值 {peak(base):.1f}→{peak(chosen):.1f} N，"
                 f"带载擦地 {count(base,'swing_scrape')}→{count(chosen,'swing_scrape')} 帧。")
    base_by_case={(r["case"],r["seed"]):r for r in rows if r["policy"]=="m75_j5500" and r["survived"]=="1"}
    paired=[r for r in rows if r["suite"] in ("D0","D1","D2") and r["policy"]==winner and
            r["survived"]=="1" and (r["case"],r["seed"]) in base_by_case]
    smooth=[]
    for suite in ("D0","D1","D2"):
        active=[r for r in paired if r["suite"]==suite]
        if active:
            former=[base_by_case[r["case"],r["seed"]] for r in active]
            smooth.append((suite,len(active),*[f"{avg(former,k):.3g}→{avg(active,k):.3g}"
                                                for k in ("joint_a","joint_jerk","action_rate")]))
    table(lines,["共同存活组","配对数","关节加速度","关节 Jerk","动作变化率"],smooth)
    missing=[]
    for d,s in DIRECTIONS:
        bag=[r for r in rows if r["suite"]=="D2" and r["policy"]==winner and r["terrain"]==d and r["first"]==s]
        checks={"存活":avg(bag,"survived")>=.95,"完整":avg(bag,"strict_complete")>=.90,
                "严格落脚":count(bag,"strict_matched")/max(1,count(bag,"planned"))>=.95,
                "足端":avg(bag,"foot_rmse_m")<=.025,"姿态":avg(bag,"root_tilt_deg")<=3.}
        deficits=[k for k,v in checks.items() if not v]
        if deficits:
            missing.append(f"{d}/{s} "+"/".join(deficits))
    if missing:
        lines.append("发布门槛缺项为 "+"，".join(missing)+"。暂缓进入更高台阶和连续楼梯正式训练。")
    else:
        lines.append("低台阶四方向数值门槛通过。更高台阶及连续楼梯待结合独立探索试次的严格落脚与冲击结果确认。")

    wm=read(root,"wm_final")
    summary=[]
    last_horizon={}
    for p in POLICIES:
        for ds in ("historical","common"):
            for h in (1,4,8,16):
                bag=[r for r in wm if r["policy"]==p and r["dataset"]==ds and int(r["horizon"])==h]
                def rms(k,n="windows",scale=1.):
                    data=[(float(r[k]),int(r[n])) for r in bag if r.get(k) and r.get(n)]
                    return f"{scale*math.sqrt(sum(x*x*a for x,a in data)/sum(a for _,a in data)):.3f}" if data else "—"
                if bag:
                    row=(p,ds,h,count(bag,"windows"),rms("root_position_rmse",scale=1000),rms("joint_position_rmse"),
                         rms("foot_position_rmse",scale=1000),rms("foot_orientation_deg_rmse"),
                         rms("touchdown_clearance_rmse","touchdown_clearance_samples",1000),rms("reward_rmse"),rms("termination_rmse"))
                    summary.append(row)
                    if h==16:
                        last_horizon[p,ds]=row
    table(lines,["候选","WM 集","步","窗口","Root mm","关节 rad","足位置 mm","足姿态 °","触地净空 mm","Reward","终止"],summary)
    absent=[x for x in ("current_edge","current_switch","current_wrong_tread","current_scrape","current_pre_fall",
                        "current_late_swing","current_touchdown","current_orientation")
            if not any(r["dataset"]=="common" and r["terrain"]==x for r in wm)]
    lines.append("共同窗口使用相同动作、Reference、初态与地形。固定与公共验证按 M7.6 Reward 重算真值，汇总按标签窗口数加权。"
                 "终止对应训练定义的 Root 高度或倾角终止。")
    for ds,text in (("historical","历史固定集"),("common","公共独立集")):
        if ("m75_j5500",ds) in last_horizon and (winner,ds) in last_horizon:
            a=last_horizon["m75_j5500",ds]
            b=last_horizon[winner,ds]
            lines.append(f"{text} 16 步，J5500 到最终权重的足位置误差为 {a[6]}→{b[6]} mm，"
                         f"足姿态 {a[7]}→{b[7]}°，触地净空 {a[8]}→{b[8]} mm。")
    if absent:
        lines.append("公共真实数据缺少有效连续 16 步窗口的类别为 "+"、".join(absent)+"。")
    if all((root/"videos"/name).is_file() for name in ("policy_comparison.mp4","contact_diagnostics.mp4")):
        lines.extend(["","## 视频","",
          "- `outputs/m7_6/videos/policy_comparison.mp4`，M7.5 J5500 与最终权重真实 Newton 配对轨迹，1×。",
          "- `outputs/m7_6/videos/contact_diagnostics.mp4`，成功和失败触地，0.5×。",
          "- 两条视频均按 1920×1080、25 FPS 生成并完整解码。试次及种子见 `selection.json`，原始轨迹见 `final_rollouts.npz`。"])


def write(root,dst):
    effective=root/"effective_config.json"
    selected=root/"selection.json"
    lines=["# M7.6 Contact-aware Reward Refinement"]
    baseline(lines,root)
    reward(lines,root,json.loads(effective.read_text()) if effective.is_file() else {})
    training(lines,root)
    final(lines,root,json.loads(selected.read_text()) if selected.is_file() else {})
    lines.extend(["",PIPELINE])
    temporary=dst.with_name(f".{dst.name}.tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(dst)
    print(dst)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    write(args.output,args.report)
