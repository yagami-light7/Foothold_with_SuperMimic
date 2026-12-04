# Roban M0–M1 实测报告

日期：2026-11-17（Asia/Shanghai）。本次已满足任务文件的 M0、M1 可行性完成标准：Roban GPU FK、真实多末端 IK、四种批量规模和 CoM 计算/梯度均已实际运行。固定胸根为 21 DoF，虚拟浮动根为 27 DoF。该结论限定于下面的几何实验，不包含动态稳定、碰撞安全或连续步行参考。

为减少重复文件，API 审计和模型详情合并在本报告；仅另保留实施计划、使用说明和一张 FK 图。

## 1. 环境和外部资源

| 项目 | 实际使用值 |
|---|---|
| cuRobo 源码 | `/mnt/sage_data/workspace/Toolbox/curobo_humanoid` |
| 版本及提交 | `0.9.0` / `42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83` |
| GPU / 驱动 | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB；580.178.04 |
| Python / PyTorch | 3.12.15 / 2.11.0+cu130 |
| Warp / MuJoCo | 1.17.0 / 3.12.0 |
| CUDA runtime / NVRTC | 13.0.96 / 13.0.88 |
| cuda-core / cuda-bindings / cuda-pathfinder | 1.0.0 / 13.3.1 / 1.6.0 |
| NumPy / SciPy / PyYAML | 2.5.1 / 1.17.0 / 6.0.3 |
| yourdfpy / pytest | 0.0.60 / 9.2.0 |
| TCRS | `/mnt/sage_data/workspace/Foothold/PMT/TCRS`，所属 Git 仓库为 PMT |
| Roban 资产 | `../PMT/library/model/roban_s22_0901`（相对于项目根目录） |

项目 `.venv` 中新增缺失依赖；通过 `.pth` 只读复用 Isaac Lab 3.0 环境的大型依赖，并直接引用指定 cuRobo worktree。没有升级、覆盖原环境，也没有修改 TCRS 或 cuRobo 源码。原 TCRS 工作树已有修改，本项目未触碰这些修改。只记录 Git 提交标识，未做资产哈希校验。

cuRobo 的实际 `pyproject.toml` 要求 Python ≥3.10；CUDA 12 的 PyTorch extra 要求 torch ≥2.5，CUDA 13 extra 要求 torch ≥2.9。本项目固定已实测的 Python 3.12 和主要依赖版本。GPU 执行验证了本机上述组合能共同工作，未推断其他组合也兼容。

沙箱内 NVIDIA 驱动不可访问，GPU 测试通过沙箱外的授权执行完成。复用依赖时，cuda-pathfinder 未自动找到另一环境的头文件；设置 `CUDA_PATH` 指向该环境的 `site-packages/nvidia/cu13` 后成功编译。编译缓存位于 `/tmp/roban-motion-cache`，未将缓存或日志存入仓库。

## 2. Roban 模型契约与兼容转换

采用资产目录中的 `urdf/biped_s17_verified_handball_fixedhead.urdf` 和 `xml/biped_s17_verified_handball_fixedhead.xml`。当前资产目录未发现 USD。TCRS 的 `roban/adapter.py`、`roban/prior.py` 和已有模型契约用于理解语义；实际校验直接读取模型，不导入其带哈希检查的适配器。

- URDF：28 个物理 link、27 个 joint，其中 21 个主动转动关节，头部固定。
- MJCF：21 个驱动器，`nq=28`、`nv=27`；另含一个 free joint 和若干额外相机 frame。
- 浮动根为胸部 `base_link`，骨盆为 `waist_yaw_link`，双脚为 `leg_l6_link`、`leg_r6_link`。骨盆与胸部不是同一刚体；零位时它们的 link 原点重合。
- URDF 总质量为 **40.69992436 kg**，MJCF 编译总质量为 **40.69991336 kg**。源资产存在约 `1.1e-5 kg` 的差异；没有将其误归因为转换误差。
- 所有原 URDF link 的质量为正，惯性矩阵半正定；关节轴近似单位向量，树连通、无环且单父。原网格路径均存在。
- 米、弧度、Z 向上；原 MJCF/root 使用 wxyz。TCRS 的 CSV root 四元数为 xyzw，当前代码没有直接载入 CSV，也未把它当成 wxyz。

关节按名称从模型映射，不按执行器位置硬编码。尤其 MJCF 的执行器先列双腿，而 URDF/MJCF 的 qpos 关节顺序先列腰部。

| 序号 | 关节 | 下限 rad | 上限 rad | 速度上限 rad/s |
|---|---|---:|---:|---:|
| 0 | waist_yaw_joint | -2.617994 | 2.617994 | 12 |
| 1 | leg_l1_joint | -3.228 | 2.44346 | 14.6 |
| 2 | leg_l2_joint | -0.837758 | 2.40855 | 14.6 |
| 3 | leg_l3_joint | -1.7453 | 1.7453 | 12 |
| 4 | leg_l4_joint | -0.08726646 | 2.530727 | 14.6 |
| 5 | leg_l5_joint | -0.872664626 | 0.523598776 | 17 |
| 6 | leg_l6_joint | -0.261799388 | 0.261799388 | 17 |
| 7 | leg_r1_joint | -2.44346 | 3.228 | 14.6 |
| 8 | leg_r2_joint | -2.40855 | 0.837758 | 14.6 |
| 9 | leg_r3_joint | -1.7453 | 1.7453 | 12 |
| 10 | leg_r4_joint | -0.08726646 | 2.530727 | 14.6 |
| 11 | leg_r5_joint | -0.872664626 | 0.523598776 | 17 |
| 12 | leg_r6_joint | -0.261799388 | 0.261799388 | 17 |
| 13 | zarm_l1_joint | -3.141592654 | 2.094395102 | 10.5 |
| 14 | zarm_l2_joint | -0.52 | 3.316 | 15 |
| 15 | zarm_l3_joint | -1.570796327 | 1.570796327 | 15 |
| 16 | zarm_l4_joint | -2.268928028 | 0.08726 | 15 |
| 17 | zarm_r1_joint | -3.141592654 | 2.094395102 | 10.5 |
| 18 | zarm_r2_joint | -3.3161 | 0.52 | 15 |
| 19 | zarm_r3_joint | -1.570796327 | 1.570796327 | 15 |
| 20 | zarm_r4_joint | -2.268928028 | 0.08726 | 15 |

名义站姿取原 `scene.xml` 的 `home` 关节角：21 个关节均为零。源 home 的根高度 `0.98 m` 使模型悬空，因此按原脚底碰撞几何重新计算落地胸根高度 **0.76965 m**。双脚 link 原点均位于地面上方 **0.04 m**，横向坐标为 `±0.12441 m`；link 原点不是脚底。该姿态用于运动学基准，未经过动态站立控制验证。

原模型有三处实际兼容问题，均在临时转换层处理：

1. `leg_l1_joint`、`leg_r1_joint` 分别使用 `(0,0.70711,-0.70711)`、`(0,-0.70711,-0.70711)` 斜轴。当前解析器只接受坐标轴关节。对归一化轴选择旋转 `A`，使 `A ez=a`；以 `T_origin A Rz(q) A⁻¹` 等价替代 `T_origin Ra(q)`。原关节名、限位、原 link 坐标、网格及惯性保留。
2. 原 URDF 有非标准 `capsule` 碰撞几何，yourdfpy 在解析阶段即拒绝。临时模型移除 collision 元素，仅用于运动学；未以不完整碰撞表示冒充可用碰撞模型。
3. URDF 的 `camera_base` 对应 MJCF 的 `head_camera_base`；配置中显式映射，逐 link FK 已验证它们的变换一致。

辅助 link 使用 `1e-12 kg` 的正质量及正定小惯量，避免解析器把零质量替换成默认 `0.01 kg`。两条斜轴添加两个辅助 link；浮动模式另加世界根和五个中间 link，总辅助质量分别为 `2e-12 / 8e-12 kg`，远低于 float32 分辨率及源模型质量差。临时 URDF 随实例释放，未复制网格或保存派生模型文件。

## 3. cuRobo API 审计

类别：**公开**表示公开入口直接可用；**内部**表示存在源码组件但没有标准公开求解链；**扩展**表示需要模型或目标层扩展；**未支持**表示当前无对应原生能力。

| 能力 | 类别与实际发现 | 本项目状态 |
|---|---|---|
| URDF 加载、GPU FK | 公开：`KinematicsCfg.from_robot_yaml_file`、`Kinematics.compute_kinematics` | 21/27 DoF 均实测；输入显式带 joint_names |
| 多末端同时约束 | 公开：`GoalToolPose.from_poses`、`InverseKinematics.solve_pose` | 双脚完整位姿 + 胸部朝向同时成功 |
| 仅约束朝向/关闭其他 link 残差 | 公开：`ToolPoseCriteria.track_orientation`、`disabled`、`update_tool_pose_criteria` | 实测；28 个原 link 保留在树中，避免遗漏上肢自由度及质量 |
| 浮动根优化 | 公开的标量虚拟关节机制；`extra_links/child_link_name` 有人形示例。原生 URDF free/floating joint 未支持 | Roban 用临时世界根 + 六个标量 joint 扩展，27 DoF 实测成功 |
| 关节位置限位 | 公开：URDF/`JointLimits`、transition action bounds、IK 可行性检查 | 模型限位逐名对照；所有成功实验越限为零 |
| 关节正则 | 公开：cspace 的 `null_space_weight`、`cspace_distance_weight`、默认姿态；IK 工厂的速度/加速度正则和 cspace 排序权重 | 已配置默认姿态及关节权重；未宣称时序平滑性已成立 |
| Batch IK | 公开：`max_batch_size`、具名批量目标与种子 | 两种根模式均测量 1/32/128/512 |
| CoM 计算和反传 | 公开：`Kinematics(..., compute_com=True)` → `KinematicsState.robot_com` | 数值、质量、有限差分和自定义目标下降实测 |
| 内置 IK 的 CoM 目标 | 标准工厂/目标接口未提供；可通过自定义 cost/transition 扩展 | 未注入标准 IK，未虚构相关 API |
| 支撑多边形代价 | 内部：`CostSupportPolygon` 存在，未注册在默认 `RobotCostManager` 中 | 仅源码审计，未当作已集成平衡控制 |
| 自碰撞/环境碰撞 | 公开：球模型、Scene、IK collision 配置 | Roban 碰撞球未标定；实验显式关闭，未验证 |
| 轨迹优化/规划 | 公开：`TrajectoryOptimizer.solve_pose`、`MotionPlanner.plan_pose/plan_cspace/plan_pose_waypoints` | 仅审计，M0–M1 不执行完整运动生成 |
| 接触力、动态平衡、欠驱动可执行性 | 当前标准 IK 没有提供本项目所需完整能力 | 未实现，不能由 IK 成功推导 |

关键源码引用（均为本机实际版本）：

- [模型工厂 KinematicsCfg.from_robot_yaml_file](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/kinematics/kinematics_cfg.py:121)、[公开 FK 与 compute_com 传递](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/kinematics/kinematics.py:138)、[输出 robot_com 的布局](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/kinematics/kinematics_state.py:15)。
- [URDF 解析器坐标轴限制](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/parser/parser_urdf.py:271)、[默认质量处理](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/parser/parser_urdf.py:144)、[extra_links 重接父子关系](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/parser/parser_base.py:41)。
- [IKSolverCfg.create 的批量、容差和正则配置](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/solver/solver_ik_cfg.py:143)、[IKSolver.solve_pose](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/solver/solver_ik.py:850)、[目标权重更新](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/solver/solver_ik.py:388)。
- [GoalToolPose.from_poses](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/types/tool_pose.py:243)、[ToolPoseCriteria.track_orientation](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/cost/tool_pose_criteria.py:491)、[关节正则参数 CSpaceParams](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/robot/types/cspace_params.py:21)、[位置动作边界](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/transition/robot_state_transition.py:552)。
- [人形 retargeting 的虚拟根示例](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/examples/getting_started/humanoid_retargeting.py:99)。该示例使用 G1 解释机制；本项目只使用 Roban 资产。
- [CoM 的 CUDA/autograd 调用及 backward](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/curobolib/cuda_ops/kinematics.py:282)、[内部支撑多边形代价](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/cost/cost_support_polygon.py:35)、[默认 cost 注册](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/rollout/cost_manager/cost_manager_robot.py:132)。
- [TrajectoryOptimizer.solve_pose](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/solver/solver_trajopt.py:1248)、[MotionPlanner.plan_pose](/mnt/sage_data/workspace/Toolbox/curobo_humanoid/curobo/_src/motion/motion_planner.py:911)。

浮动模式使用 `Tx Ty Tz Rz(yaw) Ry(pitch) Rx(roll)`；位置边界为 ±2 m，yaw 为 ±3.14 rad，pitch/roll 为 ±0.6 rad。这是局部有界运动学参数化，不能把 Euler 导数直接当 free joint 的空间速度，也不是原生 SE(3) 接触动力学。

## 4. FK、IK 与 CoM 实测

### FK 交叉验证

每种模式使用 4 组姿态（零位及非对称关节扰动；浮动模式另含根平移/旋转），逐一对照 28 个原 link。位置对照 MuJoCo `xpos`，朝向使用最短相对旋转角；CoM 同时对照 MuJoCo `subtree_com` 和独立 URDF 质量加权公式。

| 模式 | link 位置 max m | 朝向 max rad | CoM 对 MuJoCo max m | CoM 对 Σmᵢpᵢ/Σmᵢ max m |
|---|---:|---:|---:|---:|
| 固定胸根，21 DoF | 9.46e-8 | 2.95e-8 | 1.91e-7 | 8.91e-9 |
| 虚拟浮动根，27 DoF | 8.36e-8 | 4.04e-8 | 1.82e-7 | 3.61e-8 |

GPU 输出总质量为 `40.69992447 kg`，与 URDF 总质量相符。输入、位姿和 CoM 均为实际 CUDA float32 张量，执行路径实际编译并调用了 CUDA 内核。[站姿诊断图](../roban_fk.png) 采用落地世界坐标。

### IK A/B/C 与负例

使用 8 个扰动种子，随机发生器种子为 2026，cuRobo 的 random_seed 为 123。种子不是目标关节角的直接副本。成功必须同时满足原生 success、有限解、双脚位置误差 ≤1 mm、双脚角误差 ≤0.01 rad、有效胸部任务误差 ≤0.01 rad 和所有关节限位。返回解重新执行独立 FK 检查。

| 实验 | 固定胸根结果 | 浮动根结果 |
|---|---|---|
| A：双脚站姿、胸部朝向 | 成功；初始脚误差 13.78 mm，最终 max 1.47e-12 m | 成功；初始 22.60 mm，最终 max 8.33e-9 m，胸部 1.68e-8 rad |
| B：右脚不动，左脚前移 20 mm，保留双脚朝向 | 成功；脚 max 1.44e-11 m | 成功；脚 max 8.33e-9 m；胸部未约束，变化约 0.00820 rad |
| C：B 的双脚任务 + 胸部朝向 | 成功；固定根使胸部朝向自然固定 | 成功；胸部 yaw 目标 0.02 rad，误差 1.20e-7 rad，脚 max 8.33e-9 m |
| 负例：左脚前移 10 m | 正确拒绝 | 正确拒绝 |

所有成功解的转动关节与虚拟平移关节越限均为零。浮动 C 的根解约为 `(x,y,z)=(0.007888,0.005353,0.767848) m`、`yaw=0.0200000 rad`，证明根确实参与优化。A 重构的是站姿末端约束，冗余系统不保证恢复唯一的一组关节角。

上述极小误差是同一 float32 FK 模型的目标回代误差，不能解释为真实机械精度；跨实现可信度来自前述独立 MuJoCo 对照。未加入碰撞、接触力、平衡或时间连续性约束。

URDF 速度上限已读取，但本次静态 IK 未验证速度、加速度或 jerk 的动态可执行性。配置中的 `max_acceleration=15`、`max_jerk=500` 是运动学实验的加载器数值，并非辨识得到的 Roban 极限；`optimization_dt` 保持未设置。

### CoM 接口与自定义目标

公开调用为 `Kinematics(config, compute_com=True)`；输出 `robot_com[B,H,4]`，前三项是全局 CoM，第四项是总质量。独立实现使用每个 link 的惯性原点，先通过 link 位姿变换到世界坐标，再计算 `Σmᵢpᵢ / Σmᵢ`；没有把 link 原点当成质心。原 MJCF 的零位落地 CoM 约为 `(-0.0007005,-0.0001543,0.6360344) m`。

对左臂第一关节计算 CoM-x 的导数，中心差分步长为 `0.001 rad`：固定胸根 autograd 为 `-0.0096883541 m/rad`，差分为 `-0.009688287`；浮动根 autograd 为 `-0.0096883476`，差分相同。

自定义 PyTorch/Adam 实验仅优化 8 个手臂关节，把 CoM 向前移动 1 mm，保留限位，120 步后误差分别为 **1.54004e-6 m / 1.53870e-6 m**。浮动模式还显式重检双脚保持原位。此项展示 FK 的可微 CoM 可用于目标优化，没有宣称标准 `InverseKinematics.solve_pose` 已接受 CoM 目标。

要把 CoM 加入标准求解链，需要扩展 cost manager/配置、在 transition 的 FK 中启用 CoM 并将其传入代价及梯度、补上验收指标和固定图布局。当前 transition 默认构造 `Kinematics` 时未开启 `compute_com`。已有内部支撑多边形代价只是静态投影组件，不构成完整动态平衡规划。

## 5. GPU Batch IK 基准

配置：8 seeds、1 个目标集、双脚完整位姿 + 胸部朝向；左脚前移量均匀覆盖 0–20 mm（batch=1 为 20 mm），右脚及胸部朝向保持名义值，固定扰动初值。保留 28 个原 link，关闭非目标残差。CUDA graph 开启，默认 LM seed 与成功提前退出策略开启；因此测量的是当前 `solve_pose` 完整调用策略，不能声称每次均执行了所有后续优化阶段。

每个尺寸独立预分配求解器，先调用 3 次预热，再测 10 次。每次计时前后执行 `torch.cuda.synchronize()`；目标/种子创建及结果 FK 验证在计时区间外，失败查询不从耗时或误差统计中删除。吞吐为 batch 除以批次中位延迟。两种模式依次运行，未并行抢占 GPU 做计时。

| 模式 | Batch | 中位延迟 ms | P95 ms | targets/s | 成功率 | 双脚 max mm | 双脚 max rad | 越限 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 固定 | 1 | 6.497 | 6.903 | 153.9 | 100% | 1.44e-8 | 8.68e-9 | 0 |
| 固定 | 32 | 63.830 | 66.468 | 501.3 | 100% | 3.72e-6 | 7.67e-9 | 0 |
| 固定 | 128 | 251.893 | 252.883 | 508.2 | 100% | 7.73e-6 | 1.61e-8 | 0 |
| 固定 | 512 | 1015.061 | 1016.195 | 504.4 | 100% | 7.96e-6 | 1.18e-8 | 0 |
| 浮动 | 1 | 6.730 | 7.412 | 148.6 | 100% | 1.54e-5 | 1.40e-8 | 0 |
| 浮动 | 32 | 79.124 | 80.366 | 404.4 | 100% | 3.73e-5 | 4.14e-8 | 0 |
| 浮动 | 128 | 309.235 | 309.926 | 413.9 | 100% | 4.72e-5 | 7.91e-8 | 0 |
| 浮动 | 512 | 1242.748 | 1243.882 | 412.0 | 100% | 3.91e-5 | 6.09e-8 | 0 |

越限为转动关节 rad、虚拟平移关节 m 各自检查后的零值。脚误差和成功率覆盖全部重复、全部查询。目标集中于站姿附近，不能代表大步幅、大转角或复杂环境成功率。

| 模式 | Batch | 构造 s | 3 次预热 s | PyTorch allocated 峰值 MiB | reserved MiB | 全设备占用 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 固定 | 1 | 0.309 | 3.095 | 17.9 | 60.0 | 305.1 |
| 固定 | 32 | 0.317 | 10.525 | 231.5 | 444.0 | 693.1 |
| 固定 | 128 | 0.316 | 4.565 | 871.1 | 1476.0 | 1725.1 |
| 固定 | 512 | 0.314 | 9.134 | 3457.2 | 5686.0 | 5935.1 |
| 浮动 | 1 | 0.295 | 3.004 | 20.4 | 158.0 | 403.1 |
| 浮动 | 32 | 0.329 | 10.206 | 297.1 | 532.0 | 779.1 |
| 浮动 | 128 | 0.287 | 4.750 | 1134.6 | 1862.0 | 2109.1 |
| 浮动 | 512 | 0.310 | 10.183 | 4504.8 | 7236.0 | 7483.1 |

allocated 峰值含构造、预热及测量阶段的 PyTorch 分配；reserved 和全设备占用在该尺寸测量后读取。全设备占用为 `total-free`，包含驱动、非 PyTorch 分配及可能的其他进程，不是精确的进程专属峰值。浮动 512 的设备占用约 **7.31 GiB**，8188 MiB 设备仅余约 705 MiB，加入碰撞/额外目标后需重新评估容量。

基准在同一模式的 A/B/C 与 CoM 实验之后运行，已共享部分编译缓存。表中的预热时间包含该批量布局的首次调用和图捕获，不是干净进程的完整首次启动时间。首次 IK 编译明显较慢，未混入稳态延迟。10 次样本的 P95 仅为探索性统计，没有测在线重规划、数据传输、传感器或跟踪策略的端到端实时表现。

## 6. 验收、限制和下一步

实际执行：模型 pytest **5 passed**；固定模式与浮动模式的 `all` 全部成功退出；最后的浮动模式 IK 回归成功；Ruff 格式化和基础语法/未定义名称检查通过。pytest 覆盖关节契约、执行器顺序差异、两种转换的非零 FK 对照、独立质量加权 CoM、重复模型树拒绝。GPU CLI 内的断言负责 GPU FK、IK、CoM 及基准的实际验收，没有把跳过测试记作成功。

M0 的加载、站姿 FK、双脚/骨盆/胸部查询、关节顺序和限位、GPU 执行均完成。M1 的站姿/摆脚/多目标、浮动根、1/32/128/512 批量和 CoM 调查及演示均完成。完整自碰撞模型、CoM 与末端联合优化、动力学、时序连续性和在线步态仍未实现。

建议后续顺序：

1. **M2**：从原始碰撞几何标定 Roban 碰撞球及自碰撞忽略对；采用足底固定 frame，加入接触相位与 CoM/根轨迹，验证有界根参数化及姿态正则。用连续初值验证解分支和关节速度，先补齐几何模型验收。
2. **M3**：实现带双脚接触、CoM 目标、碰撞及关节时序约束的联合优化；测小批量滚动重规划的端到端延迟和失效恢复。步长、频率、转向和摆脚轨迹属于这一阶段，不能由本次静态 IK 自动得到。
3. **M4**：接入 Isaac Lab 3.0 + Newton 与跟踪策略，评估接触力、打滑、跟踪误差和动态可执行性，再拓展复杂地形。保持原 TCRS 管线作为对照。

复现命令及环境变量见 [README](../../README.md)。默认仅输出终端，不产生额外日志、JSON、派生 URDF 或重复结果文档。
