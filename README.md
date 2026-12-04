# Roban Online Motion Generator · M0–M3.2

本项目使用 cuRobo v0.9.0 生成 Roban 的离线平地连续运动参考，复用已验证的 21/27 DoF 模型。M2 包含统一四参数步态、SE(2) 足迹、连续摆脚、TCRS 支撑加权根重建、逐帧 warm start、CoM 和原 MJCF 碰撞诊断。

结果见 [M2 报告](docs/report/M2_REPORT.md)、[修订计划](docs/plan/M2_REVISION_PLAN.md) 和 [M0–M1 报告](docs/report/M0_M1_REPORT.md)。M2 本身是运动学参考生成器。独立的 [Newton 验证报告](docs/report/m2_task_report.md) 区分状态播放、Root 规定下 PD 与自由浮根 PD，不把前两种结果当作自主步行证明。

M3.1 在既有 M2 参考上新增独立的支撑感知期望 CoM 规划，包含额外准备双支撑、安全足底多边形和五次连续转移。实现与实测结果见 [m3.1_plan](docs/plan/m3.1_plan.md) 和 [m3.1_report](docs/report/m3.1_report.md)。该阶段输出期望 CoM，不生成 CoM-aware 全身关节参考，也不运行 Newton。

M3.2 使用既有 cuRobo 原生 IK 解初始化，以足任务的数值零空间构造 Sequential QP，联合优化浮动 Root 与驱动关节，评估 M3.1 CoM 和 TCRS Root 目标能否兼顾。范围仅为 E0/E1/E2 的运动学优化；见 [m3.2_plan](docs/plan/m3.2_plan.md) 和 [m3.2_report](docs/report/m3.2_report.md)。

## Isaac Lab Newton 独立验证

`roban_newton_validation` 只读使用原 M2 NPZ 和原 Roban 资产，不依赖 cuRobo 运行时。使用既有 Isaac Lab 环境，明确选择 Newton / MJWarp GPU；不自动安装环境或回退到其他后端。路径、时序、暂定 PD 与跌倒阈值见 [统一配置](configs/newton_validation.yaml)，实现约定见 [验证计划](docs/plan/m2_task_plan.md)。

```bash
export PYTHONPATH=""
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/roban-newton-cache
export CUDA_CACHE_PATH=/tmp/roban-newton-cache/cuda
export WARP_CACHE_PATH=/tmp/roban-newton-cache/warp
export MPLCONFIGDIR=/tmp/roban-newton-cache/mpl
ISAAC_PY=/mnt/sage_data/workspace/Toolbox/IsaacLab_3_0/.venv/bin/python
mkdir -p outputs/newton_validation

# 短时烟雾检查：非零实际力矩、状态重置、Root 写入与地面接触。
$ISAAC_PY -m roban_newton_validation --smoke --scenarios S0 >> outputs/newton_validation/run.log 2>&1
# 正式实验：A 跑九场景，B1/B2 默认跑 S0、S1、S2、S7；视频来自 Newton GL。
$ISAAC_PY -m roban_newton_validation --video --output outputs/newton_run >> outputs/newton_validation/run.log 2>&1
# 无渲染运行，供复现性能；显式选场景可扩展 B1/B2。
$ISAAC_PY -m roban_newton_validation --modes B1 B2 --scenarios S0 S1 S2 S7 --output outputs/newton_headless >> outputs/newton_validation/run.log 2>&1
# 有桌面显示时，UI 可选择场景、暂停/继续、重播、单帧和播放速度。
$ISAAC_PY -m roban_newton_validation --interactive --speed 1
```

已存在的案例 NPZ/PNG/MP4 会被保留；重复实验请指定新的输出目录。每案例一个 NPZ（含轨迹、配置与 `summary__` 指标）、一张综合 PNG，启用视频时直接编码一个 MP4；`comparison.csv` 汇总已完成案例，不产生逐帧图片或 JSON。失败不会阻断后续场景，日志应使用 `>> outputs/newton_validation/run.log 2>&1` 追加保存。A 不积分物理，只验证导入；默认控制与物理均为 800 Hz，参考仍为 50 Hz（16 个控制步/参考帧）。B1 每 1.25 ms 规定 Root，测量在下一次修正前进行；B2 初始化后不再写 Root 或关节状态。真实接触与力矩来自最后一个物理子步，不能解释为周期峰值。GPU 初次编译耗时和热缓存吞吐分别记录。

本次 A 的九场景全部通过导入检查。B 的主结果在 `outputs/newton_validation/pd_800hz`：S0、S1 未触发窗口内跌倒判据，S2、S7 自由浮根均跌倒；S1 未跌倒也没有执行出有效摆脚。原 `outputs/newton_validation` 保留 200 Hz 控制对照，其中行走踝关节出现高频振荡，不能将其误差直接归因于 M2。复现该对照可显式传入 `--control-dt 0.005 --physics-substeps 4`，物理步长仍为 1.25 ms。

## 当前机器直接运行

已创建项目专用 `.venv`，通过其中的 `.pth` 只读使用 Isaac Lab 3.0 环境里的 PyTorch/Warp 等包，以及指定的 cuRobo 源码。缺失包安装在本项目环境内。没有修改原环境、TCRS 或 cuRobo。

```bash
source .venv/bin/activate
export PYTHONPATH=""
export PYTHONDONTWRITEBYTECODE=1
export CUDA_PATH=/mnt/sage_data/workspace/Toolbox/IsaacLab_3_0/.venv/lib/python3.12/site-packages/nvidia/cu13
export XDG_CACHE_HOME=/tmp/roban-motion-cache
export CUDA_CACHE_PATH=/tmp/roban-motion-cache/cuda
export TORCHINDUCTOR_CACHE_DIR=/tmp/roban-motion-cache/torch
export TORCHINDUCTOR_COMPILE_THREADS=1
export MPLCONFIGDIR=/tmp/roban-motion-cache/matplotlib

# M2：默认生成 S0–S7 和右脚单步，每场一个 NPZ/PNG/GIF。
python -m roban_motion.m2
python -m roban_motion.m2 --scenarios S1 S1_right --output outputs/check
python -m roban_motion.m2 --validate-root-only
python -m roban_motion.m2 --verify outputs/m2/S2.npz
python -m roban_motion.visualization outputs/m2/S2.npz

# M0–M1：保留原有模型与 GPU 接口验证。
python -m roban_motion.cli inspect
python -m roban_motion.cli fk
python -m roban_motion.cli ik
python -m roban_motion.cli com
python -m roban_motion.cli benchmark --repeats 10
python -m roban_motion.cli all --floating
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

GPU 命令需要能访问 NVIDIA 设备。IDE 沙箱可能需要在沙箱外执行；`inspect` 与模型单元测试无需 GPU。`PYTEST_DISABLE_PLUGIN_AUTOLOAD` 避免本机 ROS 的 pytest 插件干扰独立测试。

`--floating` 使用六个标量虚拟关节表示世界中的胸根，合计 27 个优化自由度。默认模式固定胸根，位姿在胸根坐标系表达；转换到落地世界坐标时加 `[0,0,0.76965] m`。两种模式的目标、初值和 FK 均使用各自同一坐标系。四元数统一为 wxyz。

## M3.1 独立期望 CoM 规划

沿用上节项目环境与 `CUDA_PATH` 设置运行。入口读取原 `outputs/m2` 参考，仅用现有 GPU FK 核对各参考的初始 CoM 和名义站姿偏移；支撑目标计算与曲线插值独立于全身 IK。

```bash
# E0–E6：站立、左右首摆准备、前进、后退、原地转弯、行走转弯。
python -m roban_motion.m3_1 --output outputs/m3_1_reproduce
# 仅复现站立及左右准备；配置也可显式传入。
python -m roban_motion.m3_1 --config configs/m3_1.yaml --experiments E0 E1 E2 --output outputs/m3_1_prepare
```

[规划配置](configs/m3_1.yaml) 指定原参考目录、独立输出目录、10 mm 安全边距、0.15 m/s 速度上限、0.5 m/s² 加速度上限及可选准备时长上限。准备段额外加在原时间轴之前，按 50 Hz 网格向上取整；原步频、摆动比例和周期双支撑时长保留。目标 XY 使用未来支撑脚安全多边形的面积形心，CoM 高度使用已有 TCRS Root 和模型计算的名义偏移，符号约定及初态衔接见报告。

本次实测 E0–E2 通过独立规划检查。E3–E6 的原周期双支撑不足以在配置限值内完成转移，因此保留完整候选及不可行标记；这些曲线不能作为有效目标执行。几何和曲线检查通过也不代表全身可达或动态稳定。

默认结果位于 `outputs/m3_1`，每例仅一份 NPZ 和一张综合 PNG，另有一份 `comparison.csv`。NPZ 保存期望位置/速度/加速度、接触与支撑几何、全部请求目标与计划端点、不可行原因，以及等时基线的 `baseline_source_time/index` 映射；不使用全身 `MotionReference` 契约。PNG 区分原 M2 FK CoM、M3.1 期望 CoM 和 Root，并显示准备段、接触事件和限值。已有结果会被保留，复现时使用新的 `--output` 目录。原 M2 NPZ、生成器和 Newton PD 配置均保持不变。

## M3.2 零空间约束全身优化

沿用前述项目环境和 CUDA 配置。入口读取原 M2 具名 IK 状态与实际 M3.1 NPZ，保持原 CoM 目标、足轨迹、接触时序和速度/加速度限值。配置见 [m3_2.yaml](configs/m3_2.yaml)。

```bash
python -m roban_motion.m3_2 --config configs/m3_2.yaml --output outputs/m3_2_reproduce
```

实验包括左右准备终点的单帧可达性及 Root–CoM 权重对照、完整准备段和 E0/E1/E2 全序列。GPU 计算原模型 FK、可微 CoM 与 Jacobian，QP 使用独立的 CPU 后端；初始化、数据传输和优化耗时分别记录。Root XY 可随 CoM 转移调整，Root Z/姿态、关节位置及单步更新保持显式边界，Root 与 CoM 误差独立评价。

实测 E1/E2 全序列 CoM 最大误差为 0.421/0.455 mm，Root 最大水平偏差约 139/140 mm；全部 617 帧通过所检查的跟踪、足约束、限位、速度和碰撞项目。但多数帧未通过严格优化收敛判据，三个参考均保留失败掩码，只能作为诊断候选读取。没有把跟踪达标改写为求解器全面收敛。完整数值、182 项回归及局限见 [m3.2_report](docs/report/m3.2_report.md)。

输出写入独立 `outputs/m3_2`，每例仅一份兼容 `MotionReference` 的 NPZ、一张综合 PNG 和一段全身运动学 GIF，并集中汇总数值实验。NPZ 保留期望/实际 CoM、Root 和足误差，分别记录优化收敛、足约束、跟踪和原模型复核结果。失败帧保留有限的最佳候选，诊断读取需显式设置 `allow_failures=True`；动画中的失败候选也有明确标记。

独立碰撞检查采用原 MJCF 的跨腿、脚脚、腿躯干和脚底穿地诊断。碰撞在优化后复核，未作为本版 QP 硬约束；运动学误差合格不表示动态平衡或物理行走成功。本阶段不执行 Newton 验证，也不新增 M3.4 Root 平滑规划。E3–E6 的 M3.1 规划不可行结果继续保留，不作为成功优化输入。

## M3.3 数值复验与逆动力学

先用现有 CUDA 环境重放 SQP 和生成新候选，再用 CPU 检查固定参考加速度下的接触力与驱动力矩。独立输出位置为 `outputs/m3_3/sqp` 和 `outputs/m3_3/dynamics`。

```bash
python -m roban_motion.optimization.sqp_diagnostics --benchmark-baseline
python -m roban_motion.m3_2 --config configs/m3_3.yaml --stage full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m roban_motion.dynamics --allow-diagnostic-reference
```

新版严格成功帧为 181/617。E1/E2 的 CoM 候选各有 183/183 帧通过固定参考逆动力学，等时 M2 各有 150/183 帧。三条候选均未通过完整 SQP 验收，正式 Newton PD 对照仍待准入。复现边界与逐帧指标见 [m3.3_plan](docs/plan/m3.3_plan.md) 和 [m3.3_report](docs/report/m3.3_report.md)。

## M3.4 Root–CoM 兼容性消融

沿用 M3.3 的 CUDA 环境、E0/E1/E2 和原参考输入。默认运行 A、B 及 C 的五档 CoM 硬约束、逆动力学与代表帧双精度复算。复现可指定独立目录。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m roban_motion.m3_4 --output outputs/m3_4/reproduce
```

默认结果位于 `outputs/m3_4/ablation`。可用 `--stage solve` 续跑缺失轨迹，`--stage summarize` 在 CPU 上重绘和汇总，`--stage precision` 复算代表帧。21 条全段轨迹均仅供诊断。约束、时间序列、力分配和正式准入见 [m3.4_plan](docs/plan/m3.4_plan.md) 和 [m3.4_report](docs/report/m3.4_report.md)。

## M3.5 足与 CoM 驱动的全身参考

回归、规划和全身生成使用 CPU 的原 MJCF 与 DAQP 环境。Root XY 由足、CoM 和时序约束下的全身求解得到。单独生成新参考时依次执行 `--stage com` 和 `--stage full`，输入来自机器人初态和参数化步态。`--stage sqp` 和 `--stage summarize` 使用历史数据做回归和对照。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m roban_motion.m3_5 --output outputs/m3_5/reproduce
```

八条新参考通过正式准入。Newton B2 中站立在 5 s 窗内未跌倒，其他七例均在首个计划单支撑内跌倒。设计、实验和 CUDA 复现见 [m3.5_plan](docs/plan/m3.5_plan.md) 和 [m3.5_report](docs/report/m3.5_report.md)。

## M3.6 Roban 动作先验与足锚点重建

只读加载已有平地动作库，先复核同源和全局刚体变换，再比较三种 SE(2) 过渡并生成六类场景。双足为最高优先级，上身支持精确保留和有界软优化。CoM 由原模型复算，移动场景的独立力学结果随参考保存。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m roban_motion.m3_6
MUJOCO_GL=egl LP_NUM_THREADS=2 python -m roban_motion.m36_video
```

实验结果位于 `outputs/m3_6`，含 Source、M3.5 与 M3.6 三方对照视频。详细的输入、诊断和复现见 [m3.6_plan](docs/plan/m3.6_plan.md) 和 [m3.6_report](docs/report/m3.6_report.md)。

## M2 参数、输出与复核

输入严格为 `GaitParameters(step_length, step_frequency, swing_ratio, wz)`：带符号步长 L、交替触地事件频率 f、单脚全周期摆动比例 r、偏航速度 wz。单脚周期 `2/f`，摆动 `2*r/f`，名义前进速度 `L*f`；`0<r<=0.5`，零频只允许站立。左右共享同一组参数。案例配置集中在 `roban_motion/m2.py`，可先从小步幅开始修改；不接受 vx/vy 控制模式。

世界坐标为米制 Z 向上，四元数 wxyz；root 是胸部 `base_link`，CoM 独立存储。M2 足位置采用原足 link 原点向实际脚底的投影，局部偏移 `[0,0,-0.04] m`，不把高于地面的足 link 原点当接触面。导出的 21 个关节按 `metadata["joint_names"]` 排序，参考频率 50 Hz。

```python
from pathlib import Path
from roban_motion.reference import MotionReference
reference = MotionReference.load(Path("outputs/m2/S2.npz"))
print(reference.joint_position.shape, reference.metadata["joint_names"])
```

NPZ 无需 pickle；目标、失败掩码、重求解次数、支撑权重、根重建中间数值及逐帧诊断存于同一文件。默认读入会拒绝包含失败的参考；诊断失败文件须显式传 `allow_failures=True`。`--verify` 会逐帧重新执行原 MuJoCo FK、CoM 和几何检查，失败返回非零退出码。`--no-visuals` 供开发阶段省去绘图；`--profile-kernels` 单独统计 CUDA 活动，不导出 trace。输出统一在被 Git 忽略的 `outputs/` 中。

## 在新环境安装

`pyproject.toml` 固定了实测的核心版本，使用 Python 3.12、CUDA 13。先在本项目建立新环境，再安装依赖；不要在现有 Isaac Lab 环境执行安装命令。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e '.[gpu,test]'
```

cuRobo 通过源路径加载，以免构建过程向外部 worktree 写入文件。将以下源码目录写入新环境的 `.pth`：

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import site
Path(site.getsitepackages()[0], 'curobo_source.pth').write_text(
    '/mnt/sage_data/workspace/Toolbox/curobo_humanoid\n')
PY
```

然后将 `CUDA_PATH` 指向新环境的 `lib/python3.12/site-packages/nvidia/cu13`，使用前述运行命令。完整新环境安装路径未在本次重复执行；本次实际验证采用上面说明的只读依赖复用方式。应保持 cuRobo v0.9.0、提交 `42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83`，源码引用与结果均基于此版本。

## 文件与实验边界

- `configs/roban.yaml`：原资产引用、关键 link、相机座名称映射及误差阈值。资产根可用 `--asset-root /path/to/roban_s22_0901` 覆盖。
- `roban_motion/robot.py`：只读模型校验、原 MuJoCo 参考、临时运动学 URDF 转换。
- `roban_motion/backend.py`：公开 cuRobo FK/IK 适配；所有原始分支保留，非目标 link 残差关闭。
- `roban_motion/experiments.py`：A/B/C、负例、独立误差判据、CoM 梯度及基准。
- `tests/test_model.py`：关节契约、坐标转换、质量加权与异常模型回归测试。

M0–M1 默认只输出终端结果；转换 URDF 自动删除。全项目不做额外哈希校验；Newton 验证按任务要求保留必要运行日志，不生成 JSON。需要重画唯一诊断图时运行 `python -m roban_motion.cli fk --figure docs/roban_fk.png`。

![Roban 站姿 FK](docs/roban_fk.png)

cuRobo 内部碰撞优化仍关闭，M2 用原 MJCF 独立检查跨腿、脚脚、腿躯干及脚底穿地；未声称完整碰撞安全。M2 已检查所列场景的时间连续性与 URDF 速度限位，尚未验证接触力、动态平衡或硬件可执行性。可微 CoM 演示使用自定义 PyTorch 目标，未把 CoM 注入 cuRobo 内置 IK。批处理吞吐不能据此解释为在线步行控制频率。
