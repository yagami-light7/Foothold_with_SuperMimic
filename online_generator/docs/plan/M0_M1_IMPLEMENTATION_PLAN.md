# M0–M1 实施计划

范围限定为模型、FK、IK、批处理基准及 CoM 接口验证，不实现步态或动态平衡控制。项目直接使用当前仓库作为独立的 Roban_Online_Motion_Generator，不另建嵌套仓库。

## 已检查的输入与接口

- cuRobo：`/mnt/sage_data/workspace/Toolbox/curobo_humanoid`，v0.9.0，提交 `42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83`。
- TCRS：`../PMT/TCRS`；资产：`../PMT/library/model/roban_s22_0901`。使用模型本身读取关节、限位、惯性，不调用原适配器中的哈希流程。
- cuRobo 公开接口：`KinematicsCfg.from_robot_yaml_file`、`Kinematics.compute_kinematics`、`InverseKinematicsCfg.create`、`InverseKinematics.solve_pose`、`ToolPoseCriteria`。
- 已确认风险：Roban 两个髋关节为斜轴，cuRobo URDF 解析器仅支持坐标轴关节；原 URDF 的非标准 capsule 需要在临时运动学模型中移除；相机座在 URDF/MJCF 中名称不同；树裁剪可能遗漏上肢；原生 floating joint 不受支持；模型碰撞球尚未标定。

## 架构与最小转换

`robot.py` 只读解析原始资产、校验树和惯性、通过原 MJCF 提供独立 FK/CoM 参考。`backend.py` 使用 cuRobo 公开 API；斜轴转换在临时目录生成 URDF，通过轴对齐旋转和逆向固定变换保持原物理 link 坐标不变。所有原始 link 保留在 FK/IK 树中，非目标 link 的 IK 残差显式关闭。

先验证固定胸根模型；浮动根能力另以六个有界标量关节的局部参数化实验评估。源码的公开 extra_links 也有虚拟关节示例；Roban 原 URDF 直接以胸部为根，本项目在临时 URDF 中加世界根。该转换不等于原生 SE(3) 动力学。临时辅助 link 使用可忽略的正质量，以避免解析器对零质量自动注入 0.01 kg；检查总质量差。

## 依赖与环境

独立 `.venv`；现有 Isaac Lab 环境只读，不升级或覆盖。大型 PyTorch/Warp 可通过 `.pth` 只读复用，缺失依赖安装到本项目环境。运行时关闭 Python 字节码写入；编译缓存放到临时目录。实际版本、GPU 和驱动记录在最终报告。使用 float32 CUDA 张量、米、弧度、秒及 wxyz 四元数。

## 验证顺序与成功条件

1. M0：检查 21 关节名称、限位、坐标及质量；站立和非零姿态下 cuRobo FK 与原 MuJoCo 对照；查询双脚、骨盆、胸部；GPU 张量和计算实际运行。
2. M1 A：从扰动种子重构双脚站姿；B：支撑脚不动，摆动脚前移 2 cm；C：双脚位姿与胸部朝向同时约束。用解的 FK 重新计算逐末端误差，并检查限位；附不可达目标负例。
3. 批量 1/32/128/512：每个尺寸分别构造固定布局、预热，CUDA 同步后测稳态延迟、吞吐、成功率、脚误差、限位及显存。首次编译/构造/预热单列，不把吞吐等同于在线实时能力。
4. CoM：使用公开 `compute_com=True` 输出与独立质量加权参考、原 MuJoCo 对照；有限差分核对梯度，并展示一个自定义可微 CoM 目标下降实验；明确它与公开 IK 内置目标的区别。
5. 检查浮动根局部参数化的 FK 与 IK；记录公开、内部、自定义、未支持四类能力及源码引用。碰撞模型未完成标定前仅报告几何 IK 可行性。

只保留源码、配置、必要测试、此计划、最终报告及 README。默认结果写到终端；可选导出一张 FK 诊断图，不保存重复日志、JSON 或临时 URDF。
