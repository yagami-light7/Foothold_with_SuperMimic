"""现有 Isaac Lab Newton/MJWarp 的薄适配层，所有公共姿态均显式换序。"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation


def make_configuration(config, contract, *, render=False, interactive=False):
    """只选择 MJWarp GPU，原生驱动增益置零以便只执行一层显式 PD。"""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=500, nconmax=128, cone="pyramidal",
                                   integrator="implicitfast", use_mujoco_contacts=True,
                                   use_mujoco_cpu=False, update_data_interval=1),
        num_substeps=int(config["physics_substeps"]),
        load_visual_shapes=render,
    )
    sim_cfg = sim_utils.SimulationCfg(
        dt=float(config["control_dt"]), device="cuda:0", physics=physics,
        gravity=tuple(config["gravity"]), save_logs_to_file=False,
    )
    if render:
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
        sim_cfg.visualizer_cfgs = [NewtonGLVisualizerCfg(
            headless=not interactive, window_width=960, window_height=720,
            enable_picking=False, streaming_view=False,
        )]
    actuators = {}
    for name, p in contract.parameters.items():
        actuators[name] = ImplicitActuatorCfg(
            joint_names_expr=[name], stiffness=0.0, damping=0.0,
            joint_effort_limit=p["effort"], actuator_effort_limit=p["effort"],
            joint_velocity_limit=p["velocity"], armature=p["armature"],
        )
    robot_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(contract.usd), variants={"Physics": "mujoco"},
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                                                        linear_damping=0., angular_damping=0.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., .77)),
        soft_joint_pos_limit_factor=1.0, actuators=actuators,
    )
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0., replicate_physics=True)
    scene_cfg.robot = robot_cfg
    scene_cfg.ground = AssetBaseCfg(
        prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(usd_path=str(contract.ground), color=None),
    )
    return sim_cfg, scene_cfg


class RobanSimulation:
    """B2 初始化以后不会调用状态写入；Root 和关节写入分别计数以供审计。"""

    def __init__(self, sim_cfg, scene_cfg, contract, joint_names):
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        self.sim = SimulationContext(sim_cfg)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()
        self.scene.update(0.)
        self.robot = self.scene["robot"]
        self.manager = self.sim.physics_manager
        self.solver = self.manager._solver
        if self.solver.use_mujoco_cpu or "MuJoCo" not in type(self.solver).__name__:
            raise RuntimeError("验证要求 Newton SolverMuJoCo GPU，禁止 CPU 或 PhysX 回退")
        self.contract = contract
        self.joint_names = list(joint_names)
        if set(self.robot.joint_names) != set(joint_names) or len(joint_names) != 21:
            raise ValueError(f"21 关节映射失败：{self.robot.joint_names}")
        self.c2s = [self.robot.joint_names.index(n) for n in joint_names]
        self.s2c = np.argsort(self.c2s)
        self.foot_ids = [self.robot.body_names.index(n) for n in contract.foot_names]
        if self.robot.body_names[0] != "base_link":
            raise ValueError(f"胸部 Root 不匹配：{self.robot.body_names[0]}")
        self.torque_dofs = []
        m = self.solver.mj_model
        for name in joint_names:
            found = [j for j in range(m.njnt) if m.joint(j).name.split("/")[-1] == name
                     or m.joint(j).name.endswith("_" + name)]
            if len(found) != 1:
                raise ValueError(f"实际力矩地址无法唯一匹配：{name}")
            self.torque_dofs.append(int(m.jnt_dofadr[found[0]]))
        self.contacts = self.manager.get_contacts()
        if self.contacts is None:
            raise RuntimeError("MJWarp 没有提供真实接触缓存")
        if self.contacts.force is None:
            self.contacts.force = wp.zeros(
                self.contacts.rigid_contact_max + self.contacts.soft_contact_max,
                dtype=wp.spatial_vector, device="cuda:0")
        model = self.manager.get_model()
        self.shape_body = wp.to_torch(model.shape_body).cpu().numpy()
        self.body_labels = list(model.body_label)
        self.root_writes = self.joint_writes = 0
        self.last_command = np.zeros(21)
        self.last_raw_command = np.zeros(21)
        self.sim.set_camera_view([1.65, -2.2, 1.3], [0., 0., .55])

    @staticmethod
    def tensor(value):
        return torch.as_tensor(np.array(value, copy=True), dtype=torch.float32, device="cuda:0")

    def write_root(self, sample):
        quat = np.asarray(sample["root_quaternion"])[[1, 2, 3, 0]]
        pose = np.r_[sample["root_position"], quat][None]
        velocity = np.r_[sample["root_linear_velocity"], sample["root_angular_velocity"]][None]
        self.robot.write_root_link_pose_to_sim_index(root_pose=self.tensor(pose))
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=self.tensor(velocity))
        self.root_writes += 1

    def write_joints(self, sample):
        self.robot.write_joint_state_to_sim_index(
            position=self.tensor(sample["joint_position"][self.s2c][None]),
            velocity=self.tensor(sample["joint_velocity"][self.s2c][None]))
        self.joint_writes += 1

    def initialize(self, sample):
        self.scene.reset()
        self.root_writes = self.joint_writes = 0
        self.write_root(sample)
        self.write_joints(sample)
        self.command(np.zeros(21))
        self.forward()

    def forward(self):
        self.sim.forward()
        self.scene.update(0.)

    def command(self, torque, raw=None):
        self.last_command = np.array(torque, copy=True)
        self.last_raw_command = np.array(torque if raw is None else raw, copy=True)
        self.robot.actuators.target_command.set_effort_index(value=self.tensor(torque[self.s2c][None]))
        self.scene.write_data_to_sim()

    def step(self):
        self.sim.step(render=False)
        self.scene.update(self.sim.get_physics_dt())

    @staticmethod
    def array(value):
        return value.torch[0].clone().cpu().numpy().astype(float)

    def contact_forces(self):
        c = self.contacts
        self.solver.update_contacts(c, self.manager.get_state_0())
        count = int(wp.to_torch(c.rigid_contact_count).sum())
        s0 = wp.to_torch(c.rigid_contact_shape0)[:count].cpu().numpy()
        s1 = wp.to_torch(c.rigid_contact_shape1)[:count].cpu().numpy()
        forces = wp.to_torch(c.force)[:count, :3].cpu().numpy()
        foot = np.zeros((2, 3))
        unexpected = 0.
        for a, b, force in zip(s0, s1, forces):
            if a < 0 or b < 0:
                continue
            b0, b1 = self.shape_body[a], self.shape_body[b]
            if (b0 < 0) == (b1 < 0):
                continue
            name = self.body_labels[max(b0, b1)].split("/")[-1]
            f = force * (1 if b0 >= 0 else -1)
            if name in self.contract.foot_names:
                foot[self.contract.foot_names.index(name)] += f
            else:
                unexpected += np.linalg.norm(f)
        return foot, unexpected

    def sample(self, *, physical=True):
        d = self.robot.data
        root = self.array(d.root_link_pose_w)
        root_vel = self.array(d.root_link_vel_w)
        body = self.array(d.body_link_pose_w)
        foot_link = body[self.foot_ids]
        rot = Rotation.from_quat(foot_link[:, 3:])
        offset = rot.apply(np.array([[0., 0., -.04], [0., 0., -.04]]))
        foot_pos = foot_link[:, :3] + offset
        foot_vel = self.array(d.body_link_vel_w)[self.foot_ids]
        foot_vel = foot_vel[:, :3] + np.cross(foot_vel[:, 3:], offset)
        mass = self.array(d.body_mass)
        com_body = self.array(d.body_com_pose_w)[:, :3]
        com_vel = self.array(d.body_com_vel_w)[:, :3]
        com = (com_body * mass[:, None]).sum(0) / mass.sum()
        com_v = (com_vel * mass[:, None]).sum(0) / mass.sum()
        # 零原生增益下 Newton 将 joint_f 写入 qfrc_applied；nu=0 时 qfrc_actuator 必然为零。
        # 读取 solver 的两类广义力并相加，不把自算 PD 直接冒充实际施加力矩。
        applied = wp.to_torch(self.solver.mjw_data.qfrc_applied)[0, self.torque_dofs]
        actuator = wp.to_torch(self.solver.mjw_data.qfrc_actuator)[0, self.torque_dofs]
        torque = (applied + actuator).clone().cpu().numpy()
        contact, other = self.contact_forces() if physical else (np.full((2, 3), np.nan), np.nan)
        return dict(
            joint_position=self.array(d.joint_pos)[self.c2s],
            joint_velocity=self.array(d.joint_vel)[self.c2s],
            root_position=root[:3], root_quaternion=root[[6, 3, 4, 5]], root_velocity=root_vel,
            foot_position=foot_pos, foot_quaternion=foot_link[:, [6, 3, 4, 5]], foot_velocity=foot_vel,
            com_position=com, com_velocity=com_v,
            torque=torque, torque_command=self.last_raw_command.copy(), torque_clipped=self.last_command.copy(),
            contact_force=contact, unexpected_contact_force=other,
            foot_min_z=self.contract.foot_min_z(foot_link),
            root_height=root[2], root_tilt=np.arccos(np.clip(Rotation.from_quat(root[3:]).as_matrix()[2, 2], -1, 1)),
        )

    def render(self):
        self.sim.render()
        return self.sim.visualizers[0].render_rgb_array()

    def smoke_check(self, sample):
        """用真实非零力矩验证驱动路径，并检查根写入没有修改关节状态。"""
        self.initialize(sample)
        initial = self.sample(physical=False)
        np.testing.assert_allclose(initial["joint_position"], sample["joint_position"], atol=2e-6)
        np.testing.assert_allclose(initial["joint_velocity"], sample["joint_velocity"], atol=2e-6)
        self.write_root(sample)
        after_root = self.sample(physical=False)
        np.testing.assert_array_equal(initial["joint_position"], after_root["joint_position"])
        np.testing.assert_array_equal(initial["joint_velocity"], after_root["joint_velocity"])
        pulse = np.zeros(21)
        pulse[0] = 1.0
        self.command(pulse)
        self.step()
        measured = self.sample()
        torque_error = float(np.max(np.abs(measured["torque"] - pulse)))
        np.testing.assert_allclose(measured["torque"], pulse, atol=2e-5)
        self.initialize(sample)
        reset = self.sample(physical=False)
        for name in ("joint_position", "joint_velocity", "root_position", "root_quaternion", "root_velocity"):
            np.testing.assert_allclose(reset[name], initial[name], atol=2e-6)
        return dict(root_write_preserves_joints=True, reset_state_reproducible=True,
                    known_torque_nm=1., actual_torque_error_nm=torque_error,
                    initial_foot_ground_force_z_n=measured["contact_force"][:, 2].tolist())
