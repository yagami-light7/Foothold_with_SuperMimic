"""M0–M1 可复现实验；结果默认仅输出到终端。"""

from __future__ import annotations

import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .backend import CuroboBackend


def validate_fk(backend: CuroboBackend, figure: Path | None = None) -> dict:
    """在零位、非对称姿态和浮动根姿态下与原始 MuJoCo 逐 link 对照。"""
    model = backend.model
    q = backend.nominal.repeat(4, 1)
    generator = torch.Generator(device="cuda").manual_seed(7)
    q[1:] += 0.04 * torch.randn(q[1:].shape, device="cuda", generator=generator)
    q[:] = torch.maximum(torch.minimum(q, backend.upper - 1e-5), backend.lower + 1e-5)
    state = backend.fk(q).clone()
    assert state.tool_poses.position.is_cuda and state.robot_com.is_cuda
    max_position, max_angle, max_com, max_weighted = 0.0, 0.0, 0.0, 0.0
    for index in range(len(q)):
        translation, quaternion = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        if backend.floating:
            values = {
                n: q[index, backend.joint_names.index(n)].item()
                for n in backend.virtual_names
            }
            translation = np.array([values[f"root_{a}"] for a in "xyz"])
            quaternion = Rotation.from_euler(
                "xyz", [values[f"root_{a}"] for a in ("roll", "pitch", "yaw")]
            ).as_quat()[[3, 0, 1, 2]]
        reference = model.reference(
            backend.physical_q(q[index]), translation, quaternion
        )
        poses = {}
        for name in model.links:
            pose = state.tool_poses.get_link_pose(name)
            pos = pose.position[index].cpu().numpy()
            quat = pose.quaternion[index].cpu().numpy()
            poses[name] = (pos, quat)
            bid = model.mj.body(model.body_names[name]).id
            max_position = max(
                max_position, float(np.linalg.norm(pos - reference.xpos[bid]))
            )
            relative = Rotation.from_quat(
                quat[[1, 2, 3, 0]]
            ).inv() * Rotation.from_quat(reference.xquat[bid][[1, 2, 3, 0]])
            max_angle = max(max_angle, float(relative.magnitude()))
        com = state.robot_com[index, 0, :3].cpu().numpy()
        max_com = max(
            max_com,
            float(
                np.linalg.norm(
                    com - reference.subtree_com[model.mj.body(model.base).id]
                )
            ),
        )
        max_weighted = max(
            max_weighted, float(np.linalg.norm(com - model.weighted_com(poses)))
        )
    mass = float(state.robot_com[0, 0, 3])
    assert max_position < 2e-5, f"FK 位置误差 {max_position}"
    assert max_angle < 2e-4, f"FK 朝向误差 {max_angle}"
    assert max_com < 2e-5 and max_weighted < 2e-5, f"CoM 误差 {max_com}, {max_weighted}"
    assert abs(mass - model.mass) < 2e-4, f"质量不符 {mass}, {model.mass}"
    print(
        f"FK {'浮动根' if backend.floating else '固定胸根'}: dof={len(backend.joint_names)}, 4姿态×{len(model.links)}links, "
        f"位置max={max_position:.3g}m, 朝向max={max_angle:.3g}rad, CoM对MuJoCo={max_com:.3g}m, "
        f"CoM对质量加权={max_weighted:.3g}m, mass={mass:.8f}kg"
    )
    for name in model.feet + [model.pelvis, model.base]:
        pose = state.tool_poses.get_link_pose(name)
        print(
            f"  {name}: xyz={pose.position[0].tolist()}, wxyz={pose.quaternion[0].tolist()}"
        )
    if figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(projection="3d")
        for joint in model.tree.getroot().findall("joint"):
            names = [joint.find(tag).get("link") for tag in ("parent", "child")]
            xyz = np.array(
                [
                    state.tool_poses.get_link_pose(n).position[0].cpu().numpy()
                    for n in names
                ]
            )
            if not backend.floating:
                xyz[:, 2] += model.standing_height
            ax.plot(*xyz.T, "o-", markersize=3)
        ax.set(
            xlabel="X (m)",
            ylabel="Y (m)",
            zlabel="Z (m)",
            title="Roban nominal FK (Z up)",
        )
        ax.set(xlim=(-0.3, 0.3), ylim=(-0.3, 0.3), zlim=(0, 1.2))
        ax.set_box_aspect((1, 1, 2))
        fig.savefig(figure, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return {"position_m": max_position, "angle_rad": max_angle, "com_m": max_com}


def validate_ik(backend: CuroboBackend) -> None:
    """依次执行站姿、摆脚、多目标及不可达负例。"""
    ik = backend.make_ik()
    seeds = backend.seeds(1)
    current = backend.joint_state(seeds[:, 0])
    nominal = backend.nominal.unsqueeze(0)
    for label, swing, torso, yaw in [
        ("A 站姿", 0.0, True, 0.0),
        ("B 左脚前移2cm", 0.02, False, 0.0),
        ("C 双脚+胸部朝向", 0.02, True, 0.02 if backend.floating else 0.0),
    ]:
        backend.set_tasks(ik, torso)
        goal = backend.goal(nominal, swing, yaw)
        before = backend.errors(seeds[:, 0], goal)["feet_m"].max().item()
        result = ik.solve_pose(goal, current_state=current, seed_config=seeds.clone())
        torch.cuda.synchronize()
        success, errors = backend.verified(result, goal, torso)
        print(
            f"IK {label} ({'浮动根' if backend.floating else '固定胸根'}): "
            f"success={success.tolist()}, 初始脚误差={before:.6g}m, "
            f"双脚m={errors['feet_m'][0].tolist()}, 双脚rad={errors['feet_rad'][0].tolist()}, "
            f"胸部rad={errors['torso_rad'].item():.6g}, 越限={errors['limit_rad'].max().item():.3g}, "
            f"最大关节改变量={(result.solution[:, 0] - seeds[:, 0]).abs().max().item():.6g}"
        )
        if backend.floating:
            print(
                "  虚拟根="
                + str(
                    {
                        name: result.solution[
                            0, 0, backend.joint_names.index(name)
                        ].item()
                        for name in backend.virtual_names
                    }
                )
            )
        assert success.all(), f"{label} 未达到独立 FK/限位判据"
    unreachable = backend.goal(nominal, 10.0)
    result = ik.solve_pose(
        unreachable, current_state=current, seed_config=seeds.clone()
    )
    success, _ = backend.verified(result, unreachable)
    print(f"IK 不可达负例（左脚前移10m）: success={success.tolist()}")
    assert not success.any(), "不可达目标误判为成功"
    del ik
    gc.collect()


def validate_com(backend: CuroboBackend) -> None:
    """检查 CoM 反传与有限差分，并仅移动手臂演示自定义质心目标。"""
    q = backend.nominal.unsqueeze(0).clone().requires_grad_(True)
    arm = backend.joint_names.index("zarm_l1_joint")
    com = backend.fk(q).robot_com[..., :3]
    gradient = torch.autograd.grad(com[..., 0].sum(), q)[0][0, arm].item()
    eps = 0.001
    with torch.no_grad():
        plus, minus = q.detach().clone(), q.detach().clone()
        plus[0, arm] += eps
        minus[0, arm] -= eps
        upper = backend.fk(plus).robot_com[..., 0].clone()
        lower = backend.fk(minus).robot_com[..., 0].clone()
        finite_difference = ((upper - lower) / (2 * eps)).item()
    assert abs(gradient - finite_difference) < 2e-4 and abs(gradient) > 1e-5
    target = (
        backend.fk(backend.nominal.unsqueeze(0)).robot_com[..., :3].detach().clone()
    )
    target[..., 0] += 0.001
    arms = [
        backend.joint_names.index(n)
        for n in backend.model.joint_names
        if n.startswith("zarm_")
    ]
    variable = backend.nominal[arms].clone().requires_grad_(True)
    optimizer = torch.optim.Adam([variable], lr=0.015)
    initial = None
    for _ in range(120):
        optimizer.zero_grad()
        positions = backend.nominal.clone()
        positions[arms] = variable
        actual = backend.fk(positions.unsqueeze(0)).robot_com[..., :3]
        loss = ((actual - target) ** 2).sum()
        if initial is None:
            initial = loss.sqrt().item()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            variable.clamp_(backend.lower[arms], backend.upper[arms])
    positions = backend.nominal.clone()
    positions[arms] = variable.detach()
    final = (
        (backend.fk(positions.unsqueeze(0)).robot_com[..., :3] - target).norm().item()
    )
    assert final < initial * 0.3, f"CoM 自定义目标未下降：{initial}->{final}"
    errors = backend.errors(
        positions.unsqueeze(0), backend.goal(backend.nominal.unsqueeze(0))
    )
    assert errors["feet_m"].max() < 1e-7 and errors["limit_rad"].max() <= 1e-6
    assert errors["translation_limit_m"].max() <= 1e-6
    print(
        f"CoM 梯度: autograd={gradient:.8g}, 中心差分={finite_difference:.8g}; "
        f"自定义手臂优化120步: {initial:.6g}m -> {final:.6g}m（非内置 IK 目标）"
    )


def benchmark(backend: CuroboBackend, sizes: list[int], repeats: int = 10) -> None:
    """分别预分配各批次，报告同步稳态延迟与重新验证的全部查询统计。"""
    if repeats < 3 or any(b < 1 for b in sizes):
        raise ValueError("基准至少测量3次，batch必须为正数")
    print(
        "batch | 构造s | 预热s | median_ms | p95_ms | targets/s | success | 脚max_mm | 脚max_rad | 转动越限rad | 平移越限m | torch峰值MiB | reservedMiB | 设备占用MiB"
    )
    for batch in sizes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        ik = backend.make_ik(batch)
        torch.cuda.synchronize()
        construct = perf_counter() - start
        # 不同前移目标含站姿到小幅摆脚；所有查询保留支撑脚及胸部朝向。
        offsets = (
            torch.linspace(0.0, 0.02, batch, device="cuda")
            if batch > 1
            else torch.tensor([0.02], device="cuda")
        )
        goal = backend.goal(backend.nominal.repeat(batch, 1), offsets)
        seeds = backend.seeds(batch)
        current = backend.joint_state(seeds[:, 0].contiguous())
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(3):
            result = ik.solve_pose(goal, current_state=current, seed_config=seeds)
        torch.cuda.synchronize()
        warmup = perf_counter() - start
        times, masks, foot_errors, angle_errors, violations = [], [], [], [], []
        linear_violations = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            start = perf_counter()
            result = ik.solve_pose(goal, current_state=current, seed_config=seeds)
            torch.cuda.synchronize()
            times.append(1000 * (perf_counter() - start))
            # 验证位于计时范围外；统计覆盖所有重复和所有失败查询。
            success, errors = backend.verified(result, goal)
            masks.append(success.clone())
            foot_errors.append(errors["feet_m"].clone())
            angle_errors.append(errors["feet_rad"].clone())
            violations.append(errors["limit_rad"].clone())
            linear_violations.append(errors["translation_limit_m"].clone())
        peak = torch.cuda.max_memory_allocated() / 2**20
        reserved = torch.cuda.memory_reserved() / 2**20
        free, total = torch.cuda.mem_get_info()
        device_used = (total - free) / 2**20
        rate = torch.cat(masks).float().mean().item()
        max_foot = torch.cat(foot_errors).max().item() * 1000
        max_angle = torch.cat(angle_errors).max().item()
        max_violation = torch.cat(violations).max().item()
        max_linear_violation = torch.cat(linear_violations).max().item()
        median = float(np.median(times))
        print(
            f"{batch} | {construct:.3f} | {warmup:.3f} | {median:.3f} | {np.percentile(times, 95):.3f} | "
            f"{batch * 1000 / median:.1f} | {100 * rate:.1f}% | {max_foot:.6g} | {max_angle:.6g} | "
            f"{max_violation:.3g} | {max_linear_violation:.3g} | {peak:.1f} | {reserved:.1f} | {device_used:.1f}",
            flush=True,
        )
        assert rate > 0, "所有目标均失败，不能将此批次报告为有效 IK 吞吐"
        del (
            ik,
            result,
            goal,
            seeds,
            current,
            masks,
            foot_errors,
            angle_errors,
            violations,
            linear_violations,
        )
        gc.collect()
