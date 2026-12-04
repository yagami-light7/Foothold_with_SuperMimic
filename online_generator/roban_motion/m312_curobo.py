"""隔离使用 cuRobo V2 双末端 IK，统一采用原 Roban 的验收。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .m311_kinematics import qrot
from .m311_solver import DT
from .m312_ik import HybridIK
from .robot import converted_urdf


class CuRoboIK(HybridIK):
    def __init__(self, fk, cpu, batch, *, settings, seeds=4, variant="optimizer"):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import DeviceCfg

        super().__init__(fk, cpu, settings=settings, fallback=False)
        model = fk.robot
        self.tools = model.feet
        self.variant = variant
        # 本版本在原生 1024 批捕获进入非法显存访问，使用已通过的 256 原生批并保持设备驻留。
        self.native_batch = min(256, batch)
        self.temporary = TemporaryDirectory(prefix="roban_m312_curobo_")
        path = Path(self.temporary.name)/"roban.urdf"
        converted_urdf(model, path)
        # 腰关节的逐帧先验由世界到腰部变换体现。双末端链裁剪只保留十二个腿轴。
        base = model.tree.find("./joint[@name='waist_yaw_joint']/child").get("link")
        config = InverseKinematicsCfg.create(
            robot={"kinematics": dict(urdf_path=str(path), base_link=base, tool_frames=self.tools)},
            optimizer_configs=["ik/lbfgs_ik.yml"], device_cfg=DeviceCfg(device=fk.device),
            use_cuda_graph=True, optimization_dt=DT, max_batch_size=self.native_batch, random_seed=311,
            num_seeds=seeds, seed_solver_num_seeds=max(8, seeds),
            self_collision_check=False, load_collision_spheres=False,
            position_tolerance=settings.position_m, orientation_tolerance=settings.orientation_rad,
        )
        self.ik = InverseKinematics(config)
        columns = self.chains.columns.flatten().tolist()
        canonical = [fk.solver_names[i] for i in columns]
        order = list(self.ik.joint_names)
        if len(order) != 12 or set(order) != set(canonical):
            raise ValueError(f"cuRobo 裁剪后应只含具名的十二个腿轴，实际为 {order}")
        self.columns = fk.index([fk.solver_names.index(n) for n in order])
        self.to_original = fk.index([order.index(n) for n in canonical])
        limits = self.ik.kinematics.get_joint_limits()
        ids = [model.joint_names.index(n) for n in order]
        np.testing.assert_allclose(limits.position.cpu().numpy().T, model.limits[ids], atol=1e-6, rtol=0.)

    def close(self):
        self.temporary.cleanup()

    def _values(self, target):
        from curobo.types import GoalToolPose

        goal_p, goal_r = self.chains.local_targets(target, torch.float32)
        link = goal_p-qrot(goal_r, self.chains.sole[None].float())
        return GoalToolPose(list(self.tools), link[:, None, :, None].contiguous(), goal_r[:, None, :, None].contiguous())

    def _state(self, q):
        from curobo.types import JointState

        return JointState.from_position(q[:, self.columns].float().contiguous(), joint_names=self.ik.joint_names)

    def fixed(self, target, previous, older, low, high):
        solutions, status = [], []
        for start in range(0, len(previous), self.native_batch):
            rows = slice(start, start+self.native_batch)
            current = self._state(previous[rows])
            hint = self._state(previous[rows]+previous[rows]-older[rows])
            goal = self._values(self._target(target, rows))
            # V2 内部使用 autograd 求 LM 梯度，退出外部适配边界前分离。
            with torch.enable_grad():
                result = self.ik.solve_pose(goal, current_state=current, seed_config=hint.position[:, None],
                                            run_optimizer=self.variant == "optimizer")
            solutions.append(result.solution.detach()[:, 0, self.to_original].reshape(-1, 2, 6))
            status.append(result.success.reshape(len(current.position), -1).any(-1).clone())
        joints = torch.cat(solutions)
        # 原设备精度下再次裁剪、FK 和逐帧碰撞验收，cuRobo 内部标志单独保留。
        self.internal_success = torch.cat(status)
        count = torch.full_like(self.internal_success, -1, dtype=torch.long)
        return self.compose(target, joints, low, high), count

    def compare_fk(self, q):
        pos, rot = [], []
        for rows in q.split(self.native_batch):
            tools = self.ik.compute_kinematics(self._state(rows)).tool_poses.reorder_links(self.tools)
            pos.append(tools.position.reshape(-1, 2, 3).clone())
            rot.append(tools.quaternion.reshape(-1, 2, 4).clone())
        p, r, _ = self.chains.forward(q[:, self.chains.columns])
        return torch.cat(pos), torch.cat(rot), p-qrot(r, self.chains.sole[None]), r
