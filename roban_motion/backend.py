"""使用公开 cuRobo 接口运行 GPU FK 和具名多末端 IK。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.types import GoalToolPose, JointState, Pose, ToolPoseCriteria

from .robot import RobanModel, converted_urdf


class CuroboBackend:
    """固定模型布局并复用求解器；转换文件仅在实例生命周期内存在。"""

    def __init__(self, model: RobanModel, floating: bool = False):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，无法声称 GPU FK/IK 已验证")
        self.model = model
        self.floating = floating
        self._temporary = tempfile.TemporaryDirectory(prefix="roban-model-")
        path = Path(self._temporary.name) / "roban.urdf"
        self.virtual_names = converted_urdf(model, path, floating)
        names = self.virtual_names + model.joint_names
        default = dict(zip(model.joint_names, model.nominal))
        default.update(
            {
                name: model.standing_height if name == "root_z" else 0.0
                for name in self.virtual_names
            }
        )
        self.robot_config = {
            "robot_cfg": {
                "kinematics": {
                    "urdf_path": str(path),
                    "base_link": "world" if floating else model.base,
                    # 保留所有分支的自由度、物理质量及固定头部。
                    "tool_frames": list(model.links),
                    "collision_link_names": [],
                    "collision_spheres": {},
                    "cspace": {
                        "joint_names": names,
                        "default_joint_position": [float(default[n]) for n in names],
                        "null_space_weight": [1.0] * len(names),
                        "cspace_distance_weight": [1.0] * len(names),
                        # 运动学实验的加载器数值，不代表实测的 Roban 动态极限。
                        "max_acceleration": 15.0,
                        "max_jerk": 500.0,
                    },
                }
            }
        }
        self.kinematics = Kinematics(
            KinematicsCfg.from_robot_yaml_file(self.robot_config),
            compute_com=True,
            compute_spheres=False,
        )
        self.joint_names = self.kinematics.joint_names
        if set(self.joint_names) != set(names):
            raise ValueError("cuRobo 树裁剪或关节映射造成自由度丢失")
        self.nominal = torch.tensor(
            [default[n] for n in self.joint_names], device="cuda", dtype=torch.float32
        )
        self.lower = self.kinematics.get_joint_limits().position[0]
        self.upper = self.kinematics.get_joint_limits().position[1]
        actual_limits = np.array(
            [
                [
                    self.lower[self.joint_names.index(n)].item(),
                    self.upper[self.joint_names.index(n)].item(),
                ]
                for n in model.joint_names
            ]
        )
        if not np.allclose(actual_limits, model.limits, atol=1e-6):
            raise ValueError("cuRobo 关节限位或排序不符")

    def close(self) -> None:
        """释放临时模型文件。"""
        self._temporary.cleanup()

    def joint_state(self, q: torch.Tensor) -> JointState:
        """显式传递模型排序，防止以位置索引隐式混用顺序。"""
        return JointState.from_position(q, joint_names=self.joint_names)

    def fk(self, q: torch.Tensor):
        """计算 GPU 位姿与质心；返回 cuRobo 原生状态。"""
        return self.kinematics.compute_kinematics(self.joint_state(q))

    def physical_q(self, q: torch.Tensor) -> np.ndarray:
        """转换为原 URDF 的 21 关节具名顺序。"""
        return (
            q[..., [self.joint_names.index(n) for n in self.model.joint_names]]
            .detach()
            .cpu()
            .numpy()
        )

    def make_ik(
        self, batch: int = 1, seeds: int = 8, **solver_options
    ) -> InverseKinematics:
        """构造并复用仅用于几何可行性实验的多末端 IK。"""
        options = {
            "robot": self.robot_config,
            "self_collision_check": False,
            "load_collision_spheres": False,
            "num_seeds": seeds,
            "seed_solver_num_seeds": seeds,
            "max_batch_size": batch,
            "position_tolerance": self.model.settings["position_tolerance_m"],
            "orientation_tolerance": self.model.settings["orientation_tolerance_rad"],
            "use_cuda_graph": True,
            "random_seed": 123,
        }
        options.update(solver_options)
        cfg = InverseKinematicsCfg.create(**options)
        ik = InverseKinematics(cfg)
        if ik.joint_names != self.joint_names:
            raise ValueError("IK/FK 关节顺序不符")
        self.set_tasks(ik)
        return ik

    def set_tasks(self, ik: InverseKinematics, torso: bool = True) -> None:
        """双脚跟踪完整位姿，胸部仅跟踪朝向，其他 link 不增加残差。"""
        criteria = {name: ToolPoseCriteria.disabled() for name in self.model.links}
        for foot in self.model.feet:
            criteria[foot] = ToolPoseCriteria.track_pose()
        if torso:
            criteria[self.model.base] = ToolPoseCriteria.track_orientation(
                rpy=(1.0, 1.0, 1.0)
            )
        ik.update_tool_pose_criteria(criteria)

    def goal(
        self,
        q: torch.Tensor,
        swing_x: float | torch.Tensor = 0.0,
        torso_yaw: float = 0.0,
    ) -> GoalToolPose:
        """从 FK 生成完整具名布局，再改变指定末端目标。"""
        poses = self.fk(q).tool_poses.to_dict()
        # get_link_pose 已将单步 horizon 展平为 batch；工厂负责增加目标维。
        poses = {
            n: Pose(position=p.position.clone(), quaternion=p.quaternion.clone())
            for n, p in poses.items()
        }
        poses[self.model.feet[0]].position[..., 0] += swing_x
        if torso_yaw:
            quat = poses[self.model.base].quaternion
            quat[..., :] = torch.tensor(
                [np.cos(torso_yaw / 2), 0, 0, np.sin(torso_yaw / 2)],
                device="cuda",
                dtype=torch.float32,
            )
        return GoalToolPose.from_poses(
            poses, ordered_tool_frames=self.kinematics.tool_frames, num_goalset=1
        )

    def seeds(self, batch: int, count: int = 8) -> torch.Tensor:
        """使用固定随机种子生成扰动初值，避免把目标关节角原样作为解返回。"""
        generator = torch.Generator(device="cuda").manual_seed(2026)
        q = self.nominal.expand(batch, count, -1).clone()
        q += 0.03 * torch.randn(q.shape, device="cuda", generator=generator)
        if self.floating:
            q[..., [self.joint_names.index(n) for n in self.virtual_names]] = (
                self.nominal[[self.joint_names.index(n) for n in self.virtual_names]]
            )
        return torch.maximum(
            torch.minimum(q, self.upper - 1e-5), self.lower + 1e-5
        ).contiguous()

    def errors(
        self, solution: torch.Tensor, goal: GoalToolPose
    ) -> dict[str, torch.Tensor]:
        """对所有返回解独立重算 FK，使用四元数最短旋转角评价朝向。"""
        q = solution[:, 0] if solution.ndim == 3 else solution
        state = self.fk(q)
        positions, angles = [], []
        for foot in self.model.feet:
            actual = state.tool_poses.get_link_pose(foot)
            desired = goal.get_link_pose(foot)
            p = desired.position.reshape(q.shape[0], -1, 3)[:, 0]
            quat = desired.quaternion.reshape(q.shape[0], -1, 4)[:, 0]
            positions.append(torch.linalg.vector_norm(actual.position - p, dim=-1))
            a = torch.nn.functional.normalize(actual.quaternion, dim=-1)
            b = torch.nn.functional.normalize(quat, dim=-1)
            # 相对四元数的向量部分比 acos(dot) 在近零处数值更稳定。
            diff = torch.minimum(
                torch.linalg.vector_norm(a - b, dim=-1),
                torch.linalg.vector_norm(a + b, dim=-1),
            )
            angles.append(4 * torch.asin((diff / 2).clamp(0, 1)))
        torso = state.tool_poses.get_link_pose(self.model.base).quaternion
        desired_torso = goal.get_link_pose(self.model.base).quaternion.reshape(
            q.shape[0], -1, 4
        )[:, 0]
        torso_diff = torch.minimum(
            torch.linalg.vector_norm(torso - desired_torso, dim=-1),
            torch.linalg.vector_norm(torso + desired_torso, dim=-1),
        )
        violation = torch.maximum(self.lower - q, q - self.upper).clamp_min(0)
        linear_indices = [
            self.joint_names.index(n)
            for n in self.virtual_names
            if n in ("root_x", "root_y", "root_z")
        ]
        angular_indices = [
            i for i in range(len(self.joint_names)) if i not in linear_indices
        ]
        return {
            "feet_m": torch.stack(positions, -1),
            "feet_rad": torch.stack(angles, -1),
            "torso_rad": 4 * torch.asin((torso_diff / 2).clamp(0, 1)),
            "limit_rad": violation[:, angular_indices].max(dim=-1).values,
            "translation_limit_m": (
                violation[:, linear_indices].max(dim=-1).values
                if linear_indices
                else torch.zeros_like(violation[:, 0])
            ),
            "finite": torch.isfinite(q).all(dim=-1),
        }

    def verified(self, result, goal: GoalToolPose, torso: bool = True):
        """联合 solver.success 与独立 FK/限位判据，保留每一查询的失败状态。"""
        errors = self.errors(result.solution, goal)
        success = result.success.reshape(result.solution.shape[0], -1).any(dim=-1)
        success &= errors["finite"] & (
            errors["feet_m"].max(dim=-1).values
            <= self.model.settings["position_tolerance_m"]
        )
        success &= (
            errors["feet_rad"].max(dim=-1).values
            <= self.model.settings["orientation_tolerance_rad"]
        )
        success &= errors["limit_rad"] <= 1e-6
        success &= errors["translation_limit_m"] <= 1e-6
        if torso:
            success &= (
                errors["torso_rad"] <= self.model.settings["orientation_tolerance_rad"]
            )
        return success, errors
