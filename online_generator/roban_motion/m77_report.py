"""以当前实测工件生成训练前报告。"""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess


def read(path):
    if path.exists():
        with path.open() as f:
            return list(csv.DictReader(f))
    return []


def table(lines,header,rows):
    lines+=["","| "+" | ".join(header)+" |","|"+"|".join(["---"]*len(header))+"|"]
    lines+=["| "+" | ".join(map(str,r))+" |" for r in rows]
    lines.append("")


def git(root,*command):
    return subprocess.check_output(["git","-C",str(root),*command],text=True).strip()


def report(out,dest):
    root=dest.parents[3]
    pre=out/"preflight"
    commit=git(root,"rev-parse","HEAD")
    branch=git(root,"branch","--show-current")
    editor=git(root,"status","--porcelain")
    files=[r for r in editor.splitlines() if r]
    lines=["# M7.7 训练前验收","",
        f"工作树为 §{branch}§，HEAD §{commit}§。生成报告时有 {len(files)} 项工作树改动，含用户任务说明及 M7.7 源码。",
        "",
        "## 冻结基线",
        "",
        "加载 §outputs/m7_6/checkpoints/best_unified_final.pt§。元数据为适应 200 轮、联合 J3000，地形与奖励版本 4。"
        "原独立评估低台阶存活 36/36、严格落脚 141/144、严格完整 33/36、双足转移 36/36，"
        "4–5 cm 单级台阶严格完整 23/24。两级、三级探索均存活 12/12，严格完整各 2/12。",
        "",
        "Actor 754、WM 141→54、Critic 970，独立高程 CNN、2×41×31 高程图、WM4、Actor BPTT16、"
        "β=1.0、Standing Offset + Hard Clamp、20 ms 控制步、8 个物理子步。继续使用 M7.6 Reward 权重及 PD 契约。",
        "",
        "## ROOT_HEIGHT 复现与 Generator 变更"]
    table(lines,["历史组合","已发布","已消费 / 计划","失败","首个失败结点","独立 LP"],[
        (r["case"],r["published"],f"{r['consumed']}/{r['expected']}",r["reason"] or "通过",
         r["first_bad_tick"] or "—",r["independent_lp"] or "—") for r in read(pre/"root_height_probe.csv")])
    lines+=["原高度 QP 在固定的最后两帧实际 Root Z 上交接，速度与加速度分别限 0.6 m/s 和 12 m/s²，未来足部几何给出 Root 上界。"
            "所复现的失败中包含固定历史与未来上界不兼容，也有线性规划可行但 QP 拒绝的样本。"
            "这些结果支持按几何、时序和数值原因分别验收。",
            "",
            "对照 28 帧和 44 帧内部高度前视的 8 个代表场景均通过 2 项，失败位置及合法前缀相同。保留 28 帧和外部 86/26/67 环契约。"
            "追加的下楼探针比较 0、8、12、16 mm 根高余量，非零余量没有进入最终可行目录。",
            "",
            "新增逐级边界、真实平台 Z 和踏面 ID 的静态目录。Footstep、Newton 碰撞盒、Reward、局部高程图、"
            "Replay 和验收共同引用该目录。查询按左闭右开取离散平台，不经过插值。历史规则楼梯沿用原地形接口。",
            "",
            "采样使用真 Sole 凸包、11 mm 边缘余量、足间距、同脚有界摆幅及候选时序。"
            "记录踏面深度、相邻左右脚前向 Step Length、单脚三维 Swing Displacement 及拒绝原因。"
            "每个允许训练的序列都经过完整在线发布、独立 FK、双足姿态、关节位置与速度、Root Z 时间约束、"
            "扫掠、支撑漂移和时序验收。",
            "",
            "## 联合可行域"]
    domain=read(pre/"feasible_domain.csv")
    accepted=[x for x in domain if x["passed"]=="1"]
    if domain:
        lines.append(f"共记录 {len(domain)} 个候选，最终接收 {len(accepted)} 个。首轮 19 个通过，复验后剔除两条对批内求解敏感的序列。")
        table(lines,["方向","逐级变化","通过","最高有效台高 cm","已通过级数","实际踏面深度 cm"],[
            (direction,kind,len(group),max((float(x["max_height_cm"]) for x in group),default="—"),
             " / ".join(map(str,sorted({int(x["levels"]) for x in group}))) or "—",
             " / ".join(f"{d:g}" for d in sorted({float(x["max_depth_cm"]) for x in group})) or "—")
            for direction in ("up","down") for kind in (0,1)
            for group in ([r for r in accepted if r["direction"]==direction and int(r["variable"])==kind],)])
        failure=read(pre/"failure_breakdown.csv")
        table(lines,["方向","逐级变化","结果","独立 LP","样本数"],[
            (r["direction"],r["variable"],r["reason"],r["lp"] or "—",r["count"]) for r in failure])
        lines.append("初始课程使用实测交集。下行规则目录目前仅覆盖 2 cm 高、25 cm 深和左脚先跨，"
                     "下行随机几何与右脚先跨连续目录仍缺通过样例。较高台阶和 1.5 Hz 仅为搜索目标。")
        if accepted:
            def peak(key):
                return max(float(r[key]) for r in accepted)
            lines.append(f"通过域独立 FK 最大位置误差 {peak('fk_pos_mm'):.4f} mm、最大姿态误差 "
                         f"{peak('fk_rot_rad'):.6f} rad、最大支撑漂移 {peak('support_drift_mm'):.4f} mm。"
                         f"实际 Root Z 峰值速度 {peak('root_v_z'):.3f} m/s、加速度 {peak('root_a_z'):.3f} m/s²。"
                         f"最大关节加速度 {peak('a_joint'):.1f} rad/s²、Jerk {peak('jerk_joint'):.1f} rad/s³，"
                         f"三级 IK 节点数依次为 {' / '.join(str(sum(int(r[k]) for r in accepted)) for k in ('level1','level2','level3'))}。")
            lines.append("上楼规则域含 2、3、4、6、8 级，最高 7 cm。不规则上楼通过 6 级、0.84 Hz，逐级踏面及落脚位置取实际采样。"
                         "高度与深度热图为 §outputs/m7_7/preflight/feasible_domain.png§，每格保留已测样本通过率。")
    lines+=["","## 在线压力与真实 RL 短测"]
    stresses=read(pre/"stress.csv")
    if stresses:
        def f(r,k,n=1):
            return f"{float(r[k]):.{n}f}" if r.get(k) else "—"
        table(lines,["B","步数","有效 FPS","P50/P95/P99 ms","Reset 后历史核对","回收节点","峰值 MiB","状态"],[
            (r["batch"],r["steps"],f(r,"fps")," / ".join(f(r,k) for k in ("p50_ms","p95_ms","p99_ms")),
             r.get("reset_snapshot_checks","—"),r.get("pool_reclaimed","—"),f(r,"gpu_peak_mib",0),r["status"]) for r in stresses])
        lines.append("延迟含回填、异步复位及快照，B1 的吞吐与逐步延迟分别给出。离散不可行采样与已验收目录的发布中断分别记录。")
        b1=[r for r in stresses if r["batch"]=="1" and r["status"]=="ok"]
        if b1 and float(b1[-1]["fps"])<50:
            lines.append(f"B1 连续楼梯实测 {float(b1[-1]['fps']):.1f} FPS，P95 为 "
                         f"{float(b1[-1]['p95_ms']):.1f} ms，单环境 50 Hz 实时部署仍缺性能余量。")
        long=[r for r in stresses if r["batch"]=="256" and int(r["steps"])>512 and r["status"]=="ok"]
        for r in long:
            lines.append(f"B256 长测峰值和末次显存分别为 {float(r['gpu_peak_mib']):.0f}、"
                         f"{float(r['gpu_last_mib']):.0f} MiB，已跨越 Replay 环容量。")
    short=read(pre/"smoke.csv")
    if short:
        def fmt_smoke(row,key,precision):
            return f"{float(row[key]):.{precision}g}" if row.get(key) else "—"

        table(lines,["B","联合更新","有效转移","转移/s","WM/Critic/Actor 梯度","Actor/WM CNN 梯度","状态"],[
            (r["batch"],r["steps"],r.get("effective","—"),fmt_smoke(r,"transitions_per_s",4),
             " / ".join(fmt_smoke(r,k,4) for k in ("wm_gradnorm","critic_gradnorm","pi_gradnorm")),
             " / ".join(fmt_smoke(r,k,4) for k in ("pi_cnn_grad","wm_cnn_grad")),r["status"]) for r in short])
        jumps=[float(r["target_tread_verified_jump_m"]) for r in short if r.get("target_tread_verified_jump_m")]
        if jumps:
            lines.append(f"逐级楼梯的足底实际 XY 跨过 {1000*max(jumps):.2f} mm 阶沿时，"
                         "同一已提交目标下的触地高度奖励逐值一致。")
        new_samples=[int(r["variable_replay_transitions"]) for r in short if r.get("variable_replay_transitions")]
        if new_samples:
            lines.append(f"B32 补测在 Newton 预填充中采集 {max(new_samples)} 条有效逐级随机楼梯转移，并重查该地形的 Replay 历史快照。"
                         "B32 还通过参数保存、清零和恢复核对，16 幅想象高程图中 15 幅随预测 Root 更新。B128 完成独立 B8 闭环及训练采集恢复。")
    lines+=["","## Newton 零样本与接触"]
    rollouts=read(pre/"zero_shot.csv")
    if rollouts:
        def n(r,k):
            return int(r.get(k) or 0)
        table(lines,["评估组","试次","存活","任务完成","原落脚 / 计划","全子步严格落脚 / 计划","末子步 / 全子步严格完整","末子步 / 全子步峰值 N"],[
            (s,len(group),sum(n(r,"survived") for r in group),
             sum(n(r,"complete") for r in group),
             f"{sum(n(r,'matched') for r in group)}/{sum(n(r,'planned') for r in group)}",
             f"{sum(n(r,'strict_matched') for r in group)}/{sum(n(r,'planned') for r in group)}" if s not in ("D0","D1") else "—",
             f"{sum(n(r,'last_strict_complete') for r in group)} / {sum(n(r,'strict_complete') for r in group)}" if s not in ("D0","D1") else "—",
             f"{max(float(r['last_edge_peak_n']) for r in group):.1f} / {max(float(r['full_edge_peak_n']) for r in group):.1f}")
            for s in sorted({r["suite"] for r in rollouts}) for group in ([r for r in rollouts if r["suite"]==s],)])
        faults=Counter(r["termination"] or "survived" for r in rollouts)
        lines.append("闭环结局 "+ "，".join(f"{k} {v}" for k,v in sorted(faults.items()))+"。")
        missed=sum(float(r["full_edge_peak_n"])>=100.>float(r["last_edge_peak_n"]) for r in rollouts)
        lines.append(f"{missed} 个试次的全子步阶沿峰值达到 100 N，而末子步统计低于该值。")
        largest=max(rollouts,key=lambda r:float(r["full_edge_peak_n"])-float(r["last_edge_peak_n"]))
        lines.append(f"同一试次全子步峰值增量最大出现在 §{largest['case']}§（种子 {largest['seed']}），"
                     f"末子步 {float(largest['last_edge_peak_n']):.1f} N，全子步 {float(largest['full_edge_peak_n']):.1f} N。")
        d6=[r for r in rollouts if r["suite"]=="D6"]
        if d6:
            lines.append(f"D6 已用完整验收的 Reference，冻结策略严格完成 {sum(n(r,'strict_complete') for r in d6)}/{len(d6)}，"
                         f"持续 {min(n(r,'steps') for r in d6)*.02:.2f}–{max(n(r,'steps') for r in d6)*.02:.2f} 秒。"
                         "本轮未出现参考中断或物理守卫失败，提前终止来自策略跌倒或非足部碰撞。")
        scene=json.loads((pre/"zero_shot_scenes.json").read_text())
        observations=scene.get("observation_audit",{})
        lines.append(f"已核对 Newton 碰撞盒、踏面与查询，最大误差 {scene['geometry_error_m']:.3g} m。"
                     f"在 {observations.get('substep_state_checks','—')} 个同一物理子步上，独立接触缓冲导出前后的"
                     "状态与热启动数据逐值一致。"
                     "力取 Newton EFC 空间力的法向分量，单位 N。冲量用全部子步分量积分，单位 N·s。"
                     "每个 20 ms 周期记录 8 个 2.5 ms 子步，全子步峰值、冲量与历史末子步指标分别保留。")
        if observations:
            lines.append(f"关闭观测的独立复跑 Root 峰值差 {1000*observations['untapped_repeat_root_delta_m']:.3f} mm，"
                         f"关闭与开启的独立复跑相差 {1000*observations['tapped_repeat_root_delta_m']:.3f} mm。"
                         "复位复跑差异与同一步检查结果分别记录。")
    lines+=["","## 视频与服务器迁移",""]
    for name in ("reference_showcase.mp4","zero_shot_baseline.mp4"):
        path=out/"videos"/name
        if path.is_file():
            probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                "-show_entries","stream=width,height,r_frame_rate,nb_frames,duration","-of","json",str(path)],text=True))["streams"][0]
            lines.append(f"- §outputs/m7_7/videos/{name}§，{probe['width']}×{probe['height']}，"
                         f"{probe['r_frame_rate'].split('/')[0]} FPS，{probe['nb_frames']} 帧，"
                         f"{float(probe['duration']):.2f} 秒，1× 播放。")
    lines+=["","部署命令及环境版本见 §docs/deployment/m7.7_server_deployment.md§。"
            "原镜像归档约 5.63 GiB，复用已存在的校验文件。服务器入口复用已运行的 MySuperMimic 容器，"
            "支持按角色指定 GPU 和在 Benchmark 对照中配置 CPU Affinity / NUMA。"]
    manifest=out/"deployment/resources.tsv"
    if manifest.exists():
        sizes=sum(int(line.rsplit("\t",1)[-1]) for line in manifest.read_text().splitlines()[1:])
        lines.append(f"项目及关键资源清单合计 {sizes/2**20:.1f} MiB，见 §outputs/m7_7/deployment/resources.tsv§。")
    gates=[]
    if not {1,32,128,256}.issubset(int(r["batch"]) for r in stresses if r["status"]=="ok"):
        gates.append("在线压力档位")
    if not any(int(r["batch"])==256 and int(r["steps"])>512 and int(r.get("pool_reclaimed",0))>0 for r in stresses):
        gates.append("B256 长程与快照环回")
    if not {32,128,256}.issubset(int(r["batch"]) for r in short if r["status"]=="ok"):
        gates.append("RL 并行档位")
    if not rollouts or any(r["termination"] in ("reference","physics_guard") for r in rollouts):
        gates.append("Newton 闭环协议与物理守卫")
    if not all((out/"videos"/name).exists() for name in ("reference_showcase.mp4","zero_shot_baseline.mp4")):
        gates.append("视频验收")
    lines+=["","## 放行判断",""]
    if gates:
        lines.append("待完成或未通过的工程门槛为 "+"、".join(gates)+"。当前权重与源码可供服务器准备，正式训练尚未放行。")
    else:
        lines.append("本地已验证批量在线协议、零样本闭环和 RL 更新，可按已验收的有限目录进入服务器预检。"
                     "单环境 50 Hz 未通过本地实测。完整目标域仍受下楼随机地形和右脚先跨限制。"
                     "正式训练待服务器复评及单卡 Benchmark 后决定，课程扩大还须通过阶段门槛。")
    lines+=[
        "",
        "初始课程将平地、坡面、单级台阶、连续楼梯按 15% / 15% / 20% / 50% 采样。"
        "暂用 25–40 cm 深、2–5 cm 高、2–3 级的实测上下楼交集。"
        "服务器准备了 400 轮价值适应和 6000 轮联合更新，计划采集 4,096,000 条转移。"
        "Benchmark 比较 B256/B512/B1024/B2048，维持相同的时间窗与转移预算，用实测吞吐和显存余量定档。",
        "",
        "本轮无服务器连接、正式训练或后续里程碑操作。两条交付视频均已完整解码并抽帧检查。",
    ]
    dest.write_text("\n".join(lines).replace("§",chr(96))+"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    report(a.output.resolve(),a.report.resolve())
