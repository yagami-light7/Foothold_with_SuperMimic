"""只读保存 Roban 物理参数，审计 Newton 迁移，并计算精确脚底高度。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Collection, Mapping
from itertools import permutations
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = PROJECT_ROOT.parent / "PMT/library/model/roban_s22_0901"
PREPARED_ROOT = PROJECT_ROOT.parent / "MySupermimic"
DEFAULT_MJCF = ASSET_ROOT / "xml/biped_s17_verified_handball_fixedhead.xml"
DEFAULT_URDF = ASSET_ROOT / "urdf/biped_s17_verified_handball_fixedhead.urdf"
DEFAULT_USD = PREPARED_ROOT / (
    "assets/roban/usd/biped_s17_verified_handball_fixedhead/"
    "biped_s17_verified_handball_fixedhead.usda"
)
DEFAULT_GROUND = PREPARED_ROOT / "configs/roban/flat_ground.usda"


def _basename(name: str, source_names: Collection[str] = ()) -> str:
    """兼容 USD 路径和 MJWarp 扁平名称，优先采用最长的原资产名称后缀。"""
    leaf = name.rstrip("/").rsplit("/", 1)[-1]
    if leaf in source_names:
        return leaf
    # MJWarp 将场景路径中的斜杠变为下划线；边界检查避免误匹配局部单词。
    candidates = [value for value in source_names if leaf.endswith("_" + value)]
    return max(candidates, key=len) if candidates else leaf


def _named_ids(
    model: Any, kind: str, source_names: Collection[str] = ()
) -> dict[str, int]:
    """规范化后拒绝重复名称，避免两个场景实体被错误合并为一个连杆。"""
    count = {"body": model.nbody, "joint": model.njnt}[kind]
    result: dict[str, int] = {}
    for index in range(count):
        name = _basename(getattr(model, kind)(index).name or "", source_names)
        if not name:
            continue
        if name in result:
            raise ValueError(f"运行模型存在重复的 {kind} 名称：{name}")
        result[name] = index
    return result


def _numpy(value: Any) -> np.ndarray:
    """兼容 Isaac Lab 的 ProxyArray、Torch 和普通数组。"""
    if hasattr(value, "torch"):
        value = value.torch
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def foot_min_z(
    link_pose_xyzw: np.ndarray,
    foot_geometries: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> np.ndarray:
    """按原碰撞盒和有限圆柱计算脚最低世界 Z，不用包围球或仿真推进。

    输入为 ``[..., 2, 7]``，末维是 ``x,y,z,qx,qy,qz,qw``；输出为
    ``[..., 2]``。圆柱的径向投影和轴向投影均精确计入任意脚姿态。
    """
    pose = np.asarray(link_pose_xyzw, dtype=float)
    if pose.shape[-2:] != (2, 7) or not np.isfinite(pose).all():
        raise ValueError("脚位姿必须为有限的 [...,2,7] 数组，四元数顺序为 xyzw")
    quaternion = pose[..., 3:]
    if not np.allclose(np.linalg.norm(quaternion, axis=-1), 1.0, atol=2e-5):
        raise ValueError("脚位姿含未归一化的 xyzw 四元数")
    matrices = Rotation.from_quat(quaternion.reshape(-1, 4)).as_matrix()
    matrices = matrices.reshape(pose.shape[:-1] + (3, 3))
    result = np.full(pose.shape[:-1], np.inf)
    for side, geometries in enumerate(foot_geometries):
        if not geometries:
            raise ValueError(f"第 {side} 只脚没有有效碰撞几何")
        link_rotation = matrices[..., side, :, :]
        for geom in geometries:
            center = pose[..., side, :3] + np.einsum(
                "...ij,j->...i", link_rotation, geom["position"]
            )
            world_rotation = link_rotation @ geom["rotation"]
            if geom["kind"] == "box":
                half_extent = np.abs(world_rotation[..., 2, :]) @ geom["size"]
            elif geom["kind"] == "cylinder":
                vertical_axis = np.clip(world_rotation[..., 2, 2], -1.0, 1.0)
                radius, half_length = geom["size"][:2]
                half_extent = radius * np.sqrt(np.maximum(0.0, 1 - vertical_axis**2))
                half_extent += half_length * np.abs(vertical_axis)
            else:
                raise ValueError(f"脚碰撞几何类型未经支持：{geom['kind']}")
            result[..., side] = np.minimum(
                result[..., side], center[..., 2] - half_extent
            )
    return result


class RobanContract:
    """从原资产建立独立验证契约；不引用或修改 M2 生成器。"""

    def __init__(self, config: Path | str | Mapping[str, Any] | None = None):
        if isinstance(config, (str, Path)):
            settings = yaml.safe_load(Path(config).read_text()) or {}
        else:
            settings = dict(config or {})
        # 资产键可直接放顶层，也可放在统一实验配置的 assets 字段下。
        settings = {**settings, **settings.get("assets", {})}
        pd_settings = settings.get("pd", {})
        gains = {
            "leg_waist_kp": float(pd_settings.get("leg_waist_kp", 200.0)),
            "arm_kp": float(pd_settings.get("arm_kp", 80.0)),
            "damping_ratio": float(pd_settings.get("damping_ratio", 1.0)),
        }
        if any(not np.isfinite(value) or value <= 0 for value in gains.values()):
            raise ValueError("暂定 PD 的 Kp 和阻尼比必须为有限正数")
        asset_root = self._path(settings.get("asset_root", ASSET_ROOT))

        def asset_path(primary: str, short: str, default: Path) -> Path:
            if primary in settings:
                return self._path(settings[primary])
            if short in settings:
                value = Path(settings[short]).expanduser()
                return (
                    value.resolve()
                    if value.is_absolute()
                    else (asset_root / value).resolve()
                )
            return default.resolve()

        self.mjcf = asset_path("mjcf_path", "mjcf", DEFAULT_MJCF)
        self.urdf = asset_path("urdf_path", "urdf", DEFAULT_URDF)
        self.usd = asset_path("usd_path", "usd", DEFAULT_USD)
        self.ground = asset_path("ground_usd_path", "ground", DEFAULT_GROUND)
        for name, path in (
            ("MJCF", self.mjcf),
            ("URDF", self.urdf),
            ("USD", self.usd),
            ("地面", self.ground),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Roban {name} 文件不存在：{path}")
        self.root_body = settings.get("base_link", "base_link")
        self.foot_names = (
            settings.get("left_foot", "leg_l6_link"),
            settings.get("right_foot", "leg_r6_link"),
        )
        self.source_model = mujoco.MjModel.from_xml_path(str(self.mjcf))
        model = self.source_model
        self._source_bodies = _named_ids(model, "body")
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if (
            len(free) != 1
            or model.body(int(model.jnt_bodyid[free[0]])).name != self.root_body
        ):
            raise ValueError("原 Roban 必须且只能有一个位于 base_link 的自由根关节")
        hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self.joint_names = tuple(model.joint(int(j)).name for j in hinges)
        if len(hinges) != 21 or model.njnt != 22:
            raise ValueError(
                f"原 Roban 应有 21 个转动关节和 1 个自由根，实际为 {model.njnt} 个关节"
            )
        urdf_joints = {
            joint.get("name"): joint
            for joint in ET.parse(self.urdf).getroot().findall("joint")
            if joint.get("type") != "fixed"
        }
        if set(urdf_joints) != set(self.joint_names):
            raise ValueError("原 MJCF 与 URDF 的 21 个驱动关节名称不一致")
        self.parameters: dict[str, dict[str, Any]] = {}
        for joint_id, name in zip(hinges, self.joint_names):
            limit = urdf_joints[name].find("limit")
            if limit is None:
                raise ValueError(f"原 URDF 缺少关节限位：{name}")
            actuator_ids = np.flatnonzero(model.actuator_trnid[:, 0] == joint_id)
            if len(actuator_ids) != 1:
                raise ValueError(f"原关节 {name} 必须且只能对应一个 motor")
            actuator_id = int(actuator_ids[0])
            gear = float(model.actuator_gear[actuator_id, 0])
            if not np.isclose(gear, 1.0) or not model.actuator_ctrllimited[actuator_id]:
                raise ValueError(f"原关节 {name} 不是带明确力矩限位的单位齿比 motor")
            effort = float(np.min(np.abs(model.actuator_ctrlrange[actuator_id])))
            if model.actuator_forcelimited[actuator_id]:
                effort = min(
                    effort,
                    float(np.min(np.abs(model.actuator_forcerange[actuator_id]))),
                )
            if model.jnt_actfrclimited[joint_id]:
                effort = min(
                    effort, float(np.min(np.abs(model.jnt_actfrcrange[joint_id])))
                )
            velocity = float(limit.get("velocity"))
            lower, upper = map(float, model.jnt_range[joint_id])
            urdf_range = [float(limit.get("lower")), float(limit.get("upper"))]
            if not model.jnt_limited[joint_id] or not np.allclose(
                [lower, upper], urdf_range, atol=2e-5
            ):
                raise ValueError(f"MJCF/URDF 位置限位不一致：{name}")
            dof = int(model.jnt_dofadr[joint_id])
            armature = float(model.dof_armature[dof])
            kp = gains["leg_waist_kp"] if name.startswith(("waist_", "leg_")) else gains["arm_kp"]
            kd = float(2 * gains["damping_ratio"] * np.sqrt(kp * armature))
            if min(effort, velocity, armature) <= 0:
                raise ValueError(f"原关节参数缺失或非正：{name}")
            self.parameters[name] = {
                "effort": effort,
                "urdf_effort": float(limit.get("effort")),
                "velocity": velocity,
                "lower": lower,
                "upper": upper,
                "armature": armature,
                "passive_damping": float(model.dof_damping[dof]),
                "kp": kp,
                "kd": kd,
                "stiffness": kp,
                "damping": kd,
                "damping_ratio": gains["damping_ratio"],
                "axis": model.jnt_axis[joint_id].tolist(),
                "joint_id": int(joint_id),
                "qpos_address": int(model.jnt_qposadr[joint_id]),
                "dof_address": dof,
                "effort_source": "原 MJCF 单位齿比 motor 和关节力矩限位的较小值",
                "velocity_source": "原 URDF",
                "gain_status": "诊断仿真暂定参数，并非硬件 PD；Kd 仅按 armature 计算",
            }
        self.total_mass = float(model.body_mass.sum())
        self.body_parameters = {
            name: {
                "mass": float(model.body_mass[body]),
                "inertia_eigenvalues": np.sort(model.body_inertia[body]).tolist(),
                "inertial_position": model.body_ipos[body].tolist(),
                "inertial_quaternion_wxyz": model.body_iquat[body].tolist(),
            }
            for name, body in self._source_bodies.items()
            if body > 0
        }
        self.foot_geometries = tuple(
            self._foot_geometry(name) for name in self.foot_names
        )

    @staticmethod
    def _path(value: str | Path) -> Path:
        """相对路径统一相对验证项目根目录，和现有 roban.yaml 保持一致。"""
        path = Path(value).expanduser()
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    @property
    def joint_parameters(self) -> dict[str, dict[str, Any]]:
        """提供与实验配置一致的具名执行器参数。"""
        return self.parameters

    @property
    def effort_limits(self) -> np.ndarray:
        return np.array([self.parameters[name]["effort"] for name in self.joint_names])

    @property
    def velocity_limits(self) -> np.ndarray:
        return np.array(
            [self.parameters[name]["velocity"] for name in self.joint_names]
        )

    @property
    def position_limits(self) -> np.ndarray:
        return np.array(
            [
                [self.parameters[name]["lower"], self.parameters[name]["upper"]]
                for name in self.joint_names
            ]
        )

    def _foot_geometry(self, name: str) -> list[dict[str, Any]]:
        """只读取原脚连杆上的有效碰撞几何，视觉网格不参与最低点计算。"""
        model = self.source_model
        body = model.body(name).id
        result = []
        for geom in np.flatnonzero(model.geom_bodyid == body):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            kind = {
                int(mujoco.mjtGeom.mjGEOM_BOX): "box",
                int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            }.get(int(model.geom_type[geom]))
            if kind is None:
                raise ValueError(f"原脚 {name} 存在未经支持的碰撞几何 {geom}")
            result.append(
                {
                    "kind": kind,
                    "position": model.geom_pos[geom].copy(),
                    "rotation": Rotation.from_quat(
                        model.geom_quat[geom, [1, 2, 3, 0]]
                    ).as_matrix(),
                    "size": model.geom_size[geom].copy(),
                    "geom_id": int(geom),
                    "contype": int(model.geom_contype[geom]),
                    "conaffinity": int(model.geom_conaffinity[geom]),
                }
            )
        if not result:
            raise ValueError(f"原脚 {name} 没有有效碰撞几何")
        return result

    def foot_min_z(self, link_pose_xyzw: np.ndarray) -> np.ndarray:
        """计算两脚原碰撞体的最低世界 Z，输入形状为 [...,2,7]。"""
        return foot_min_z(link_pose_xyzw, self.foot_geometries)

    def audit_runtime(
        self, runtime_model: Any, robot: Any, strict: bool = True
    ) -> dict[str, Any]:
        """审计 CPU 端 MJWarp 模型及 Isaac articulation，不推进 GPU 仿真。

        ``runtime_model`` 使用 ``sim.physics_manager._solver.mj_model``，
        ``robot`` 使用 ``scene['robot']``。固定相机连杆合并时按原树聚合质量、
        质心和惯量；不存在“必须保留 37 个 body”的假设。
        """
        model = runtime_model
        source = self.source_model
        errors: list[str] = []
        warnings: list[str] = []
        runtime_bodies = _named_ids(model, "body", self._source_bodies)
        runtime_joints = _named_ids(model, "joint", self.joint_names)
        sim_names = [_basename(name, self.joint_names) for name in robot.joint_names]
        isaac_bodies = [_basename(name, self._source_bodies) for name in robot.body_names]
        if len(set(isaac_bodies)) != len(isaac_bodies):
            errors.append("Isaac body 名称规范化后重复，无法唯一映射到原资产")
        if (
            len(sim_names) != 21
            or len(set(sim_names)) != 21
            or set(sim_names) != set(self.joint_names)
        ):
            errors.append(f"Isaac 驱动关节必须恰好匹配原 21 个关节，实际：{sim_names}")
        hinge_names = {
            name
            for name, joint in runtime_joints.items()
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
        }
        if hinge_names != set(self.joint_names):
            errors.append(
                f"MJWarp 转动关节名称不一致：{sorted(hinge_names ^ set(self.joint_names))}"
            )
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        root = runtime_bodies.get(self.root_body)
        if root is None or len(free) != 1 or int(model.jnt_bodyid[free[0]]) != root:
            errors.append("MJWarp 必须且只能有一个属于 base_link 的自由根关节")
        if self.root_body not in isaac_bodies:
            errors.append("Isaac articulation 未包含原 base_link 根连杆")
        for name in self.foot_names:
            if name not in runtime_bodies or name not in isaac_bodies:
                errors.append(f"迁移模型缺少原脚连杆：{name}")

        # 两边均在零关节姿态求 FK，将关节轴转入各自根坐标系再比较。
        source_data = mujoco.MjData(source)
        runtime_data = mujoco.MjData(model)
        for data, current, joints in (
            (source_data, source, _named_ids(source, "joint")),
            (runtime_data, model, runtime_joints),
        ):
            for name in self.joint_names:
                if name in joints:
                    data.qpos[current.jnt_qposadr[joints[name]]] = 0.0
            mujoco.mj_forward(current, data)
        source_root = self._source_bodies[self.root_body]
        source_root_rotation = source_data.xmat[source_root].reshape(3, 3)
        runtime_root_rotation = (
            runtime_data.xmat[root].reshape(3, 3) if root is not None else np.eye(3)
        )
        joint_rows = []
        for name in self.joint_names:
            if name not in runtime_joints:
                continue
            joint = runtime_joints[name]
            source_joint = self.parameters[name]["joint_id"]
            source_body = int(source.jnt_bodyid[source_joint])
            runtime_body = int(model.jnt_bodyid[joint])
            source_axis = (
                source_root_rotation.T
                @ source_data.xmat[source_body].reshape(3, 3)
                @ source.jnt_axis[source_joint]
            )
            runtime_axis = (
                runtime_root_rotation.T
                @ runtime_data.xmat[runtime_body].reshape(3, 3)
                @ model.jnt_axis[joint]
            )
            axis_error = float(np.linalg.norm(source_axis - runtime_axis))
            limit_error = float(
                np.max(np.abs(model.jnt_range[joint] - source.jnt_range[source_joint]))
            )
            motor_ids = np.flatnonzero(model.actuator_trnid[:, 0] == joint)
            if axis_error > 2e-5:
                errors.append(
                    f"关节轴方向或正负号迁移错误：{name}，误差 {axis_error:.3g}"
                )
            if not model.jnt_limited[joint] or limit_error > 3e-5:
                errors.append(f"运行关节位置限位与原模型不一致：{name}")
            if len(motor_ids) != 0:
                errors.append(
                    f"外部 PD 经 joint_f 施力时不应附加 motor/servo：{name} 有 {len(motor_ids)} 个"
                )
            dof = int(model.jnt_dofadr[joint])
            armature_error = abs(
                float(model.dof_armature[dof]) - self.parameters[name]["armature"]
            )
            passive_damping = float(model.dof_damping[dof])
            source_damping = self.parameters[name]["passive_damping"]
            damping_error = abs(passive_damping - source_damping)
            if armature_error > 2e-7:
                errors.append(f"运行关节 armature 与原模型不一致：{name}")
            if damping_error > 2e-7:
                errors.append(f"运行关节被动阻尼与原模型不一致：{name}")
            joint_rows.append(
                {
                    "name": name,
                    "runtime_joint_id": int(joint),
                    "runtime_dof_address": dof,
                    "axis_error": axis_error,
                    "position_limit_error_rad": limit_error,
                    "armature_error": armature_error,
                    "source_passive_damping_Nm_s_rad": source_damping,
                    "runtime_passive_damping_Nm_s_rad": passive_damping,
                    "passive_damping_error": damping_error,
                    "motor_count": len(motor_ids),
                    "runtime_motor_names": [
                        model.actuator(int(index)).name for index in motor_ids
                    ],
                    "source_effort_limit_Nm": self.parameters[name]["effort"],
                    "runtime_joint_effort_limited": bool(
                        model.jnt_actfrclimited[joint]
                    ),
                    "runtime_joint_effort_range_Nm": model.jnt_actfrcrange[
                        joint
                    ].tolist(),
                }
            )
        # 当前配置通过 Newton 的 joint_f 写 qfrc_applied，并非通过 MuJoCo ctrl。
        # 因而 nu=0 是预期值；21 是具名受控关节数，不能误当成 MJCF actuator 数。
        if model.nu != 0:
            errors.append(f"外部 PD 广义力路径不应附加 MJWarp actuator，实际 nu={model.nu}")

        # 未保留的源 body 只能沿固定连接合并到最近的保留祖先。
        clusters: dict[str, list[int]] = {
            name: []
            for name in runtime_bodies
            if name in self._source_bodies and name != "world"
        }
        merged = []
        for name, body in self._source_bodies.items():
            if body == 0:
                continue
            ancestor = body
            while ancestor and source.body(ancestor).name not in clusters:
                if source.body_jntnum[ancestor]:
                    errors.append(
                        f"带可动关节的源 body 被移除，不能解释为固定相机合并：{name}"
                    )
                    break
                ancestor = int(source.body_parentid[ancestor])
            anchor = source.body(ancestor).name if ancestor else None
            if anchor not in clusters:
                errors.append(f"无法解释源 body 的迁移归属：{name}")
                continue
            clusters[anchor].append(body)
            if anchor != name:
                merged.append(
                    {
                        "body": name,
                        "merged_into": anchor,
                        "mass_kg": float(source.body_mass[body]),
                    }
                )
        body_rows = []
        for name, members in clusters.items():
            body = runtime_bodies[name]
            anchor = self._source_bodies[name]
            expected_mass, expected_inertia = self._aggregate_inertia(
                members, anchor, source_data
            )
            mass_error = float(model.body_mass[body] - expected_mass)
            expected_eigenvalues = np.sort(np.linalg.eigvalsh(expected_inertia))
            actual_eigenvalues = np.sort(model.body_inertia[body])
            inertia_error = float(
                np.max(np.abs(actual_eigenvalues - expected_eigenvalues))
            )
            if not np.isclose(
                model.body_mass[body], expected_mass, atol=3e-5, rtol=2e-5
            ):
                errors.append(
                    f"body 质量迁移错误：{name}，运行 {model.body_mass[body]:.9g}，原聚合 {expected_mass:.9g} kg"
                )
            if not np.allclose(
                actual_eigenvalues, expected_eigenvalues, atol=3e-6, rtol=5e-4
            ):
                errors.append(
                    f"body 惯量特征值迁移错误：{name}，最大差 {inertia_error:.3g} kg·m²"
                )
            body_rows.append(
                {
                    "name": name,
                    "source_members": [source.body(member).name for member in members],
                    "source_direct_mass_kg": float(source.body_mass[anchor]),
                    "source_aggregated_mass_kg": expected_mass,
                    "runtime_mass_kg": float(model.body_mass[body]),
                    "mass_error_kg": mass_error,
                    "source_aggregated_inertia_eigenvalues": expected_eigenvalues.tolist(),
                    "runtime_inertia_eigenvalues": actual_eigenvalues.tolist(),
                    "inertia_max_error_kg_m2": inertia_error,
                }
            )
        robot_body_ids = []
        if root is not None:
            for body in range(1, model.nbody):
                ancestor = body
                while ancestor and ancestor != root:
                    ancestor = int(model.body_parentid[ancestor])
                if ancestor == root:
                    robot_body_ids.append(body)
        runtime_mass = float(model.body_mass[robot_body_ids].sum())
        if not np.isclose(runtime_mass, self.total_mass, atol=1e-4, rtol=2e-5):
            errors.append(
                f"机器人总质量不一致：运行 {runtime_mass:.9g}，原 {self.total_mass:.9g} kg"
            )
        extra_mass_bodies = [
            model.body(body).name
            for body in robot_body_ids
            if _basename(model.body(body).name, self._source_bodies) not in clusters
            and model.body_mass[body] > 3e-5
        ]
        if extra_mass_bodies:
            errors.append(
                f"运行机器人出现未经解释的新增有质量 body：{extra_mass_bodies}"
            )
        if merged:
            warnings.append(
                "固定源 body 按最近保留祖先聚合；逐项质量与惯量已按平行轴定理比较"
            )
        collision_audit = self._audit_collision_geometry(
            model, source_data, runtime_bodies, clusters, errors, warnings
        )
        source_gravity = np.asarray(source.opt.gravity)
        runtime_gravity = np.asarray(model.opt.gravity)
        if not np.allclose(runtime_gravity, [0.0, 0.0, -9.81], atol=1e-6, rtol=0):
            errors.append(f"MJWarp 重力应为世界 Z 向下 9.81 m/s²，实际 {runtime_gravity}")
        isaac_checks = {}
        if (
            hasattr(robot, "data")
            and len(sim_names) == 21
            and set(sim_names) == set(self.joint_names)
        ):
            order = [sim_names.index(name) for name in self.joint_names]
            for attribute, expected, tolerance in (
                ("joint_pos_limits", self.position_limits, 3e-5),
                ("joint_vel_limits", self.velocity_limits, 2e-5),
                ("joint_effort_limits", self.effort_limits, 2e-4),
            ):
                actual = _numpy(getattr(robot.data, attribute))[:, order]
                error = float(np.max(np.abs(actual - expected)))
                isaac_checks[attribute + "_max_error"] = error
                if not np.isfinite(actual).all() or error > tolerance:
                    errors.append(
                        f"Isaac {attribute} 未正确写入原模型限制，最大差 {error:.6g}"
                    )
            for attribute in ("joint_stiffness", "joint_damping"):
                actual = _numpy(getattr(robot.data, attribute))[:, order]
                error = float(np.max(np.abs(actual)))
                isaac_checks[attribute + "_max_abs"] = error
                if not np.isfinite(actual).all() or error > 1e-7:
                    errors.append(f"外部 PD 需要关闭原生 {attribute}，实际最大值 {error:.6g}")
            actual_mass = _numpy(robot.data.body_mass)
            actual_inertia = _numpy(robot.data.body_inertia)
            mass_error = 0.0
            inertia_error = 0.0
            for name in set(isaac_bodies) & set(runtime_bodies):
                isaac_body = isaac_bodies.index(name)
                runtime_body = runtime_bodies[name]
                mass_error = max(
                    mass_error,
                    float(
                        np.max(
                            np.abs(
                                actual_mass[:, isaac_body]
                                - model.body_mass[runtime_body]
                            )
                        )
                    ),
                )
                eigenvalues = np.linalg.eigvalsh(
                    actual_inertia[:, isaac_body].reshape(-1, 3, 3)
                )
                inertia_error = max(
                    inertia_error,
                    float(
                        np.max(
                            np.abs(
                                eigenvalues - np.sort(model.body_inertia[runtime_body])
                            )
                        )
                    ),
                )
            isaac_checks.update(
                body_mass_max_error_kg=mass_error,
                body_inertia_max_error_kg_m2=inertia_error,
            )
            if mass_error > 3e-5 or inertia_error > 3e-6:
                errors.append("Isaac 公开 body 质量/惯量与实际 MJWarp 模型不一致")
            if self.root_body in isaac_bodies:
                base_pose = _numpy(robot.data.body_link_pose_w)[
                    :, isaac_bodies.index(self.root_body)
                ]
                root_pose = _numpy(robot.data.root_link_pose_w)
                position_error = float(
                    np.max(np.linalg.norm(base_pose[:, :3] - root_pose[:, :3], axis=-1))
                )
                quaternion_dot = np.clip(
                    np.abs(np.sum(base_pose[:, 3:] * root_pose[:, 3:], axis=-1)),
                    0.0,
                    1.0,
                )
                orientation_error = float(np.max(2 * np.arccos(quaternion_dot)))
                isaac_checks.update(
                    root_to_base_position_error_m=position_error,
                    root_to_base_orientation_error_rad=orientation_error,
                )
                # float32 四元数内积在零角附近会被 acos 放大，因此角误差阈值留出浮点精度。
                if position_error > 2e-5 or orientation_error > 1e-3:
                    errors.append(
                        "Isaac articulation root_link_pose_w 不对应原 base_link 坐标系"
                    )
        else:
            warnings.append("未提供完整 Isaac data，尚未执行其公开状态与限值的交叉审计")
        actuator_rows = []
        driven_names: list[str] = []
        for group_name, actuator in getattr(robot, "actuators", {}).items():
            names = [_basename(name, self.joint_names) for name in actuator.joint_names]
            driven_names.extend(names)
            implicit = bool(getattr(actuator, "is_implicit_model", False))
            actuator_rows.append({"group": group_name, "joint_names": names,
                                  "implicit": implicit, "type": type(actuator).__name__})
            if not implicit:
                errors.append(f"外部 PD 不应叠加另一套显式执行器模型：{group_name}")
        if len(driven_names) != 21 or set(driven_names) != set(self.joint_names):
            errors.append("运行执行器组必须唯一覆盖原 21 个驱动关节")
        result = {
            "passed": not errors,
            "errors": errors,
            "notes": warnings,
            "source_mjcf": str(self.mjcf),
            "source_urdf": str(self.urdf),
            "prepared_usd": str(self.usd),
            "source_body_count": int(source.nbody - 1),
            "runtime_robot_body_count": len(robot_body_ids),
            "source_mass_kg": self.total_mass,
            "runtime_mass_kg": runtime_mass,
            "root_body": self.root_body,
            "free_joint_count": len(free),
            "runtime_motor_count": int(model.nu),
            "controlled_joint_count": len(driven_names),
            "effort_application": "外部 PD 裁剪后由 Newton joint_f 写入 MJWarp qfrc_applied",
            "effort_limit_note": "qfrc_applied 不依赖 MuJoCo motor 限力，控制器必须显式按原限制裁剪",
            "actuator_groups": actuator_rows,
            "joint_mapping_reference_to_isaac": [
                sim_names.index(name) if name in sim_names else -1
                for name in self.joint_names
            ],
            "joints": joint_rows,
            "bodies": body_rows,
            "fixed_body_merges": merged,
            "collision_geometry": collision_audit,
            "source_gravity_m_s2": source_gravity.tolist(),
            "runtime_gravity_m_s2": runtime_gravity.tolist(),
            "gravity_difference_m_s2": (runtime_gravity - source_gravity).tolist(),
            "isaac_state_checks": isaac_checks,
            "gain_status": "统一诊断暂定 PD；不代表 Roban 硬件执行器参数",
        }
        if strict and errors:
            raise ValueError("Roban 迁移审计失败：\n" + "\n".join(errors))
        return result

    def _audit_collision_geometry(
        self, model: Any, source_data: Any, runtime_bodies: dict[str, int],
        clusters: dict[str, list[int]], errors: list[str], notes: list[str],
    ) -> dict[str, Any]:
        """按保留连杆比较有效碰撞体，允许几何本身的旋转对称和等价掩码编码。"""
        source = self.source_model
        matches: list[tuple[int, int]] = []
        rows: list[dict[str, Any]] = []
        mask_changes = friction_changes = 0

        def active(current):
            return (current.geom_contype != 0) | (current.geom_conaffinity != 0)

        source_active, runtime_active = active(source), active(model)
        permutations_3 = [np.eye(3)[:, p] for p in permutations(range(3))]

        def rotation(quaternion):
            return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).as_matrix()

        def difference(s, r, position, orientation):
            kind = int(source.geom_type[s])
            actual_rotation = rotation(model.geom_quat[r])
            relative = orientation.T @ actual_rotation
            full_angle = float(Rotation.from_matrix(relative).magnitude())
            source_size, actual_size = source.geom_size[s], model.geom_size[r]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                size_error = abs(float(source_size[0] - actual_size[0]))
                orientation_error = 0.0
                symmetry = "球面姿态不影响碰撞表面；仍记录原始四元数差"
            elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                size_error = float(np.max(np.abs(source_size[:2] - actual_size[:2])))
                # 轴翻转和绕自身轴旋转都不改变有限圆柱或胶囊的表面。
                orientation_error = float(np.linalg.norm(np.cross(orientation[:, 2], actual_rotation[:, 2])))
                symmetry = "比较无向主轴；绕轴旋转不改变碰撞表面"
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                alternatives = [
                    (float(np.max(np.abs(source_size - p @ actual_size))),
                     float(np.max(np.abs(np.abs(relative) - p))))
                    for p in permutations_3
                ]
                size_error, orientation_error = min(alternatives, key=lambda v: v[0] + v[1])
                symmetry = "允许盒体等价的轴重排与轴翻转，同时比较对应半边长"
            else:
                size_error = float(np.max(np.abs(source_size - actual_size)))
                orientation_error = full_angle
                symmetry = "逐项比较尺寸和完整旋转"
            position_error = float(np.linalg.norm(position - model.geom_pos[r]))
            return position_error, size_error, orientation_error, full_angle, symmetry

        for name, members in clusters.items():
            body = runtime_bodies[name]
            source_geoms = np.flatnonzero(source_active & np.isin(source.geom_bodyid, members))
            runtime_geoms = np.flatnonzero(runtime_active & (model.geom_bodyid == body))
            if len(source_geoms) != len(runtime_geoms):
                errors.append(f"有效碰撞几何数量不一致：{name} 原 {len(source_geoms)}，运行 {len(runtime_geoms)}")
            if not len(source_geoms) or not len(runtime_geoms):
                continue
            anchor = self._source_bodies[name]
            anchor_rotation = source_data.xmat[anchor].reshape(3, 3)
            positions = {int(g): anchor_rotation.T @ (source_data.geom_xpos[g] - source_data.xpos[anchor])
                         for g in source_geoms}
            orientations = {int(g): anchor_rotation.T @ source_data.geom_xmat[g].reshape(3, 3)
                            for g in source_geoms}
            costs = np.full((len(source_geoms), len(runtime_geoms)), 1e6)
            for i, s in enumerate(source_geoms):
                for j, r in enumerate(runtime_geoms):
                    if source.geom_type[s] == model.geom_type[r]:
                        delta = difference(s, r, positions[s], orientations[s])
                        costs[i, j] = sum(delta[:3])
            source_indices, runtime_indices = linear_sum_assignment(costs)
            for i, j in zip(source_indices, runtime_indices):
                s, r = int(source_geoms[i]), int(runtime_geoms[j])
                if costs[i, j] >= 1e6:
                    errors.append(f"碰撞几何类型迁移错误：{name} 的源几何 {s} 与运行几何 {r}")
                    continue
                matches.append((s, r))
                pos_error, size_error, angle_error, full_angle, symmetry = difference(s, r, positions[s], orientations[s])
                if pos_error > 2e-5 or size_error > 2e-6 or angle_error > 2e-5:
                    errors.append(f"碰撞几何形状或局部位姿迁移错误：{name} 几何 {s}，位置/尺寸/旋转等价误差 {pos_error:.3g}/{size_error:.3g}/{angle_error:.3g}")
                source_mask = [int(source.geom_contype[s]), int(source.geom_conaffinity[s])]
                runtime_mask = [int(model.geom_contype[r]), int(model.geom_conaffinity[r])]
                mask_changes += source_mask != runtime_mask
                friction_error = float(np.max(np.abs(source.geom_friction[s] - model.geom_friction[r])))
                friction_changes += friction_error > 2e-6
                if friction_error > 2e-6:
                    errors.append(f"碰撞几何摩擦迁移错误：{name} 几何 {s}，源 {source.geom_friction[s]}，运行 {model.geom_friction[r]}")
                rows.append({
                    "body": name, "source_geom_id": s, "runtime_geom_id": r,
                    "type": mujoco.mjtGeom(int(source.geom_type[s])).name,
                    "source_size_m": source.geom_size[s].tolist(), "runtime_size_m": model.geom_size[r].tolist(),
                    "source_local_position_m": positions[s].tolist(), "runtime_local_position_m": model.geom_pos[r].tolist(),
                    "source_local_quaternion_wxyz": Rotation.from_matrix(orientations[s]).as_quat()[[3, 0, 1, 2]].tolist(),
                    "runtime_local_quaternion_wxyz": model.geom_quat[r].tolist(),
                    "position_error_m": pos_error, "size_error_m": size_error,
                    "rotation_equivalence_error": angle_error, "raw_rotation_difference_rad": full_angle,
                    "symmetry_handling": symmetry,
                    "size_handling": "球比较半径，圆柱/胶囊比较半径与半长；其余 size 槽位仅为引擎占位",
                    "source_collision_masks": source_mask, "runtime_collision_masks": runtime_mask,
                    "source_friction": source.geom_friction[s].tolist(), "runtime_friction": model.geom_friction[r].tolist(),
                    "friction_max_error": friction_error,
                })

        def permitted(current, a, b):
            # 显式 pair 优先于自动碰撞过滤；既不能漏报，也不能误判为丢失。
            if any({int(x), int(y)} == {a, b}
                   for x, y in zip(current.pair_geom1, current.pair_geom2)):
                return True
            ba, bb = int(current.geom_bodyid[a]), int(current.geom_bodyid[b])
            wa, wb = int(current.body_weldid[ba]), int(current.body_weldid[bb])
            if wa == wb:
                return False
            if not (current.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)):
                pa = int(current.body_weldid[current.body_parentid[wa]])
                pb = int(current.body_weldid[current.body_parentid[wb]])
                if (pa == wb and wb != 0) or (pb == wa and wa != 0):
                    return False
            signature = (min(ba, bb) << 16) + max(ba, bb)
            if signature in current.exclude_signature:
                return False
            return bool((int(current.geom_contype[a]) & int(current.geom_conaffinity[b]))
                        | (int(current.geom_contype[b]) & int(current.geom_conaffinity[a])))

        pair_changes = []
        for i, (sa, ra) in enumerate(matches):
            for sb, rb in matches[i + 1:]:
                expected, actual = permitted(source, sa, sb), permitted(model, ra, rb)
                if expected != actual:
                    pair_changes.append({"source_geoms": [sa, sb], "runtime_geoms": [ra, rb],
                                         "source_allowed": expected, "runtime_allowed": actual})
        if pair_changes:
            errors.append(f"机器人有效碰撞对发生变化：{len(pair_changes)} 对")
        if mask_changes:
            notes.append(f"{mask_changes} 个碰撞体的掩码编码改变；按 weld、父子及 exclude 过滤比较后，有效机器人碰撞对变化 {len(pair_changes)} 对")
        mapped = {r for _, r in matches}
        robot_ids = set()
        root = runtime_bodies.get(self.root_body)
        for body in range(1, model.nbody):
            ancestor = body
            while ancestor and ancestor != root:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor == root:
                robot_ids.add(body)
        unmapped = [int(g) for g in np.flatnonzero(runtime_active)
                    if int(model.geom_bodyid[g]) in robot_ids and int(g) not in mapped]
        if unmapped:
            errors.append(f"运行机器人存在未经匹配的有效碰撞几何：{unmapped}")
        ground_geoms = [int(g) for g in np.flatnonzero(runtime_active)
                        if int(model.geom_bodyid[g]) not in robot_ids]
        ground_rows = []
        for geom in ground_geoms:
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_PLANE:
                errors.append(f"原机器人之外的有效碰撞体不是指定平地：运行几何 {geom}")
            ground_rows.append({"runtime_geom_id": geom, "name": model.geom(geom).name,
                                "type": mujoco.mjtGeom(int(model.geom_type[geom])).name,
                                "collision_masks": [int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])],
                                "friction": model.geom_friction[geom].tolist(),
                                "position_m": model.geom_pos[geom].tolist(),
                                "quaternion_wxyz": model.geom_quat[geom].tolist()})
            blocked = [r for _, r in matches if not permitted(model, r, geom)]
            if blocked:
                errors.append(f"运行平地未与所有原机器人碰撞体启用接触：地面 {geom}，被屏蔽几何 {blocked}")
        return {"source_active_count": int(source_active.sum()), "matched_count": len(matches),
                "runtime_robot_active_count": len(mapped) + len(unmapped),
                "runtime_ground_extra_geom_ids": ground_geoms, "ground_geometries": ground_rows,
                "source_explicit_pair_count": int(source.npair), "runtime_explicit_pair_count": int(model.npair),
                "mask_encoding_change_count": mask_changes,
                "friction_change_count": friction_changes, "effective_pair_change_count": len(pair_changes),
                "position_max_error_m": max((r["position_error_m"] for r in rows), default=0.0),
                "size_max_error_m": max((r["size_error_m"] for r in rows), default=0.0),
                "rotation_equivalence_max_error": max((r["rotation_equivalence_error"] for r in rows), default=0.0),
                "friction_max_error": max((r["friction_max_error"] for r in rows), default=0.0),
                "effective_pair_changes": pair_changes, "geometries": rows,
                "note": "contype=conaffinity=0 的视觉几何不参与；地面不属于原机器人资产"}

    def _aggregate_inertia(
        self, members: list[int], anchor: int, data: Any
    ) -> tuple[float, np.ndarray]:
        """将固定连杆质量和惯量聚合到共同质心，并转到保留连杆坐标系。"""
        model = self.source_model
        mass = model.body_mass[members]
        total = float(mass.sum())
        if total == 0:
            return 0.0, np.zeros((3, 3))
        center = np.sum(mass[:, None] * data.xipos[members], axis=0) / total
        inertia = np.zeros((3, 3))
        for body, body_mass in zip(members, mass):
            orientation = data.ximat[body].reshape(3, 3)
            offset = data.xipos[body] - center
            inertia += orientation @ np.diag(model.body_inertia[body]) @ orientation.T
            inertia += body_mass * (
                np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)
            )
        anchor_rotation = data.xmat[anchor].reshape(3, 3)
        return total, anchor_rotation.T @ inertia @ anchor_rotation
