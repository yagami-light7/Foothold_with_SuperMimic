"""独立 A/B1/B2 实验入口；所有失败保留在单个可读运行日志中。"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
from pathlib import Path
import time
import traceback

import numpy as np
import yaml

from .reference import BaselineReference, M35_SCENARIOS, SCENARIOS


def validate_initial_conditions(baseline, reference):
    """未来变体必须保持基线的具名关节、胸根及初始速度，保证公平比较。"""
    expected, actual = baseline.sample(0.), reference.sample(0.)
    order = [reference.joint_names.index(name) for name in baseline.joint_names]
    quaternion = actual["root_quaternion"]
    if np.dot(quaternion, expected["root_quaternion"]) < 0:
        quaternion = -quaternion
    if not np.allclose(quaternion, expected["root_quaternion"], atol=1e-8, rtol=0):
        raise ValueError(f"参考变体初始条件与 baseline_m2 不一致：{reference.scenario}/root_quaternion")
    for field in ("joint_position", "joint_velocity", "root_position",
                  "root_linear_velocity", "root_angular_velocity"):
        value = actual[field][order] if field.startswith("joint_") else actual[field]
        if not np.allclose(value, expected[field], atol=1e-8, rtol=0):
            raise ValueError(f"参考变体初始条件与 baseline_m2 不一致：{reference.scenario}/{field}")


def load_references(config, scenarios):
    """只加载显式注册的真实目录；未来变体沿用同一仿真和指标实现。"""
    variants = config.get("reference_variants", {})
    variant = config["variant"]
    if variant not in variants:
        raise ValueError(f"参考变体未注册：{variant}；请在 reference_variants 中提供真实目录")
    if "baseline_m2" not in variants:
        raise ValueError("reference_variants 必须保留 baseline_m2 目录供初态比较")
    directory = Path(variants[variant]).expanduser()
    references = {
        scenario: BaselineReference.load(directory / f"{scenario}.npz")
        for scenario in scenarios
    }
    if variant != "baseline_m2":
        baseline_directory = Path(variants["baseline_m2"]).expanduser()
        for scenario, reference in references.items():
            baseline = BaselineReference.load(baseline_directory / f"{scenario}.npz")
            validate_initial_conditions(baseline, reference)
    return references


def load_generated_references(directory, scenarios=None):
    """逐例核对正式准入，失败候选不进入仿真。"""
    references = {}
    rejected = {}
    for scenario in scenarios or M35_SCENARIOS:
        path = directory / f"{scenario}.npz"
        try:
            reference = BaselineReference.load_generated(path)
            if references and reference.joint_names != next(iter(references.values())).joint_names:
                raise ValueError("同一批 Newton 实验的具名关节顺序必须一致")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected[scenario] = str(exc)
        else:
            references[scenario] = reference
    return references, rejected


def reference_record(sample):
    """统一未来参考变体也必须满足的评估字段，不创建虚构变体。"""
    return dict(
        reference_joint_position=sample["joint_position"],
        reference_joint_velocity=sample["joint_velocity"],
        reference_root_position=sample["root_position"],
        reference_root_quaternion=sample["root_quaternion"],
        reference_root_velocity=np.r_[sample["root_linear_velocity"], sample["root_angular_velocity"]],
        reference_foot_position=np.stack([sample[f"{s}_foot_position"] for s in ("left", "right")]),
        reference_foot_quaternion=np.stack([sample[f"{s}_foot_quaternion"] for s in ("left", "right")]),
        reference_com_position=sample["com_position"],
        planned_contact=np.array([sample["left_contact"], sample["right_contact"]]),
        support_weight=np.array([sample["left_support_weight"], sample["right_support_weight"]]),
        gait_phase=sample["gait_phase"],
    )


def run_case(simulation, reference, mode, config, output, *, video=False, smoke=False, plot=True):
    from .metrics import evaluate_trajectory
    import torch

    dt = float(config["control_dt"])
    duration = min(.1, reference.duration) if smoke else reference.duration
    # A 每参考帧写一次，B 每控制步积分；所有参考节点均落在采样网格上。
    step_dt = 1 / reference.sample_rate_hz if mode == "A" else dt
    times = np.arange(round(duration / step_dt) + 1) * step_dt
    params = simulation.contract.parameters
    limit = np.array([params[n]["effort"] for n in reference.joint_names])
    kp = np.array([params[n]["kp"] for n in reference.joint_names])
    kd = np.array([params[n]["kd"] for n in reference.joint_names])
    perf = dict(interpolation_s=0., pd_s=0., physics_s=0., measurement_s=0., render_s=0.)
    records = []
    writer = None
    started = time.perf_counter()
    first = reference.sample(0.)
    simulation.initialize(first)
    torch.cuda.synchronize()
    initialization = time.perf_counter() - started
    loop_started = time.perf_counter()
    error = ""
    try:
        for index, t in enumerate(times):
            mark = time.perf_counter()
            sample = reference.sample(t)
            perf["interpolation_s"] += time.perf_counter() - mark
            if mode == "A":
                if index:
                    simulation.write_root(sample)
                    simulation.write_joints(sample)
                    simulation.forward()
            elif index:
                # B1 在区间起点施加根约束，保存区间末修正之前的实际状态。
                mark = time.perf_counter()
                command_sample = reference.sample(t - dt)
                if mode == "B1":
                    simulation.write_root(command_sample)
                q = simulation.array(simulation.robot.data.joint_pos)[simulation.c2s]
                qd = simulation.array(simulation.robot.data.joint_vel)[simulation.c2s]
                raw = kp * (command_sample["joint_position"] - q) + kd * (command_sample["joint_velocity"] - qd)
                simulation.command(np.clip(raw, -limit, limit), raw=raw)
                torch.cuda.synchronize()
                perf["pd_s"] += time.perf_counter() - mark
                mark = time.perf_counter()
                simulation.step()
                torch.cuda.synchronize()
                perf["physics_s"] += time.perf_counter() - mark
            mark = time.perf_counter()
            measured = simulation.sample(physical=mode != "A" and index > 0)
            record = {"time": float(t), **reference_record(sample), **measured}
            records.append(record)
            if not all(np.isfinite(record[k]).all() for k in ("joint_position", "joint_velocity", "root_position", "root_quaternion")):
                raise FloatingPointError(f"{mode}/{reference.scenario} t={t:.4f} 物理状态出现非有限值")
            perf["measurement_s"] += time.perf_counter() - mark
            if video and (index % max(1, round(.04 / step_dt)) == 0):
                from .media import VideoWriter
                mark = time.perf_counter()
                rgb = simulation.render()
                if writer is None:
                    writer = VideoWriter(output.with_suffix(".mp4"), rgb.shape[1], rgb.shape[0], fps=25)
                writer.write(rgb, label=f"{config['variant']} | {mode} | {reference.scenario} | {t:.2f} s")
                perf["render_s"] += time.perf_counter() - mark
    except Exception as exc:
        error = repr(exc)
        traceback.print_exc()
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                error = error or repr(exc)
                traceback.print_exc()
    elapsed = time.perf_counter() - loop_started
    if not records:
        raise RuntimeError(f"没有可保存帧：{error}")
    trajectory = {name: np.stack([r[name] for r in records]) for name in records[0]}
    trajectory.update(
        variant=np.array(config["variant"]), mode=np.array(mode), scenario=np.array(reference.scenario),
        schema_version=np.array(1), reference_path=np.array(str(reference.path)),
        joint_names=np.array(reference.joint_names), torque_limit=limit, kp=kp, kd=kd,
        joint_velocity_limit=np.array([params[n]["velocity"] for n in reference.joint_names]),
        joint_position_limit=np.array([[params[n]["lower"], params[n]["upper"]] for n in reference.joint_names]),
        gravity=np.array(config["gravity"]), control_dt=np.array(dt),
        physics_dt=np.array(dt / config["physics_substeps"]), reference_dt=np.array(.02),
        root_write_count=np.array(simulation.root_writes), joint_write_count=np.array(simulation.joint_writes),
        contact_source=np.array("not_physical_playback" if mode == "A" else "MJWarp_last_physics_substep"),
        torque_source=np.array("mjw_data.qfrc_applied+qfrc_actuator:last_physics_substep"),
        asset_mjcf=np.array(str(simulation.contract.mjcf)), asset_usd=np.array(str(simulation.contract.usd)),
        asset_urdf=np.array(str(simulation.contract.urdf)),
        ground_usd=np.array(str(simulation.contract.ground)),
        root_frame=np.array("base_link:link_origin"), quaternion_order=np.array("wxyz"),
        sole_offset_local=np.array([[0., 0., -.04], [0., 0., -.04]]),
        error=np.array(error), initialization_s=np.array(initialization), wall_loop_s=np.array(elapsed),
        **{f"timing__{k}": np.array(v) for k, v in perf.items()},
    )
    # 审计、评估和绘图都可能失败；最后统一写一次 NPZ，保留已采集证据。
    summary = dict(mode=mode, scenario=reference.scenario, frames=len(records),
                   duration_s=float(trajectory["time"][-1] - trajectory["time"][0]),
                   outcome="runtime_error")
    try:
        if mode == "B2" and (simulation.root_writes != 1 or simulation.joint_writes != 1):
            raise AssertionError("B2 初始化以后发生状态重写")
        if mode == "B1" and simulation.joint_writes != 1:
            raise AssertionError("B1 初始化以后发生关节重写")
        fall = config.get("fall", {})
        summary, diagnostics = evaluate_trajectory(
            trajectory, mode, scenario=reference.scenario, contact_threshold=config["contact_threshold_n"],
            minimum_root_height=fall.get("minimum_root_height_m", .45),
            maximum_root_tilt=np.deg2rad(fall.get("maximum_root_tilt_deg", 60.)),
            fall_sustain_seconds=fall.get("sustain_seconds", .1))
        if error:
            summary["outcome"] = "runtime_error"
        elif mode == "A":
            passed = (summary["joint_position_max_error_rad"] < 1e-5
                      and summary["root_position_max_error_m"] < 1e-5
                      and summary["root_orientation_max_error_rad"] < 1e-5
                      and summary["foot_position_max_error_m"] < .001
                      and summary["foot_orientation_max_error_rad"] < .01)
            summary["outcome"] = "import_pass" if passed else "import_error"
        else:
            summary["outcome"] = "fall_observed" if summary["fall_observed"] else "completed_without_fall_in_window"
        if plot:
            from .plotting import plot_diagnostics

            plot_diagnostics(trajectory, summary, diagnostics, output.with_suffix(".png"))
    except Exception as exc:
        error = "; ".join(filter(None, (error, repr(exc))))
        summary["outcome"] = "runtime_error"
        traceback.print_exc()
    finally:
        trajectory["error"] = np.array(error)
        trajectory.update({"summary__" + key: np.asarray(value) for key, value in summary.items()})
        np.savez_compressed(output, **trajectory)
    fields = ("outcome", "joint_position_rmse_rad", "joint_velocity_rmse_rad_s", "root_position_rmse_m",
              "foot_position_max_error_m", "torque_peak_nm", "fall_time_s", "ground_penetration_max_m")
    print(f"RESULT {mode}/{reference.scenario}: " + ", ".join(f"{key}={summary.get(key, np.nan)}" for key in fields), flush=True)
    print(f"PERFORMANCE {mode}/{reference.scenario}: init={initialization:.3f}s loop={elapsed:.3f}s sim={times[len(records)-1]:.3f}s {perf}", flush=True)
    return not error and summary["outcome"] != "import_error"


def write_comparison(output):
    """单张可读对照表；完整分相位指标保留在各案例 NPZ 内，不另存 JSON。"""
    metadata_fields = ("variant", "control_dt", "physics_dt", "reference_dt")
    fields = ["mode", "scenario", "outcome", "duration_s", "joint_position_rmse_rad",
              "joint_velocity_rmse_rad_s", "root_position_rmse_m", "root_orientation_rmse_rad",
              "foot_position_rmse_m", "actual_stance_displacement_max_m", "ground_penetration_max_m",
              "support_margin_actual_min_m", "torque_peak_nm", "torque_saturation_ratio",
              "contact_mismatch_ratio", "fall_time_s", "root_height_min_m", "root_tilt_max_rad"]
    rows = []
    for path in sorted(output.glob("[AB]*_[SE]*.npz")):
        with np.load(path, allow_pickle=False) as data:
            rows.append({**{key: data[key].item() if key in data else float("nan")
                            for key in metadata_fields},
                         **{key: data["summary__" + key].item()
                            if "summary__" + key in data else float("nan") for key in fields}})
    if rows:
        with (output / "comparison.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*metadata_fields, *fields])
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/newton_validation.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/newton_validation"))
    parser.add_argument("--modes", nargs="+", choices=("A", "B1", "B2"), default=["A", "B1", "B2"])
    parser.add_argument("--scenarios", nargs="+", choices=(*SCENARIOS, *M35_SCENARIOS))
    parser.add_argument("--reference-directory", type=Path, help="M3.5 正式参考目录，逐例检查 MotionReference 准入")
    parser.add_argument("--smoke", action="store_true", help="每案例只跑0.1s，单独文件前缀，不覆盖正式结果")
    parser.add_argument("--inspect", action="store_true", help="只启动并审计实际 Newton 模型，不产生案例文件")
    parser.add_argument("--video", action="store_true", help="实际 Newton GL 画面直接编码 MP4")
    parser.add_argument("--no-plots", action="store_true", help="仅保存逐案例 NPZ 和汇总，不画单案例图")
    parser.add_argument("--interactive", action="store_true", help="播放 UI：场景、暂停、重置、速度")
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--control-dt", type=float, help="显式时序对照；覆盖控制周期并记录在案例内")
    parser.add_argument("--physics-substeps", type=int, help="显式时序对照；覆盖每控制步物理子步数")
    args = parser.parse_args()
    if args.video and not args.interactive:
        # 必须在 Isaac/Newton 导入窗口模块之前选择 EGL，无窗口配置在晚设置时会混用 Xlib Canvas。
        import pyglet
        pyglet.options["headless"] = True
    config = yaml.safe_load(args.config.read_text())
    if args.control_dt is not None:
        config["control_dt"] = args.control_dt
    if args.physics_substeps is not None:
        config["physics_substeps"] = args.physics_substeps
    dt = float(config["control_dt"])
    substeps = int(config["physics_substeps"])
    if not np.isfinite(dt) or dt <= 0 or substeps <= 0 or not np.isclose(.02 / dt, round(.02 / dt)):
        parser.error("控制周期必须为20ms的正整数分频，物理子步数必须为正整数")
    if not np.allclose(config["gravity"], [0., 0., -9.81], atol=1e-8):
        parser.error("本任务的所有 PD 实验固定使用地球重力9.81m/s²")
    if args.reference_directory is not None:
        if args.scenarios and not set(args.scenarios).issubset(M35_SCENARIOS):
            parser.error("--reference-directory 使用 M3.5 场景名 E0–E6 或 E5R")
        references, rejected = load_generated_references(args.reference_directory, args.scenarios)
        for scenario, reason in rejected.items():
            print(f"ADMISSION_REJECTED {scenario}: {reason}", flush=True)
        if not references:
            parser.error("所选 M3.5 参考均未通过正式准入，Newton 未启动")
        config["variant"] = "m3_5"
    else:
        if args.scenarios and not set(args.scenarios).issubset(SCENARIOS):
            parser.error("M3.5 场景须指定 --reference-directory")
        try:
            references = load_references(config, args.scenarios or SCENARIOS)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    from .contract import RobanContract
    from .simulation import RobanSimulation, make_configuration
    from isaaclab.app import launch_simulation
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU 不可用，禁止改用 CPU/PhysX；请在可访问 NVIDIA 的环境执行")
    print("ENVIRONMENT", {n: importlib.metadata.version(n) for n in ("isaaclab", "newton", "mujoco-warp", "warp-lang", "torch")}, flush=True)
    print("TIMING_CONFIGURATION", dict(reference_dt=.02, control_dt=dt, physics_substeps=substeps,
                                       physics_dt=dt/substeps), flush=True)
    contract = RobanContract(config)
    sim_cfg, scene_cfg = make_configuration(config, contract, render=args.video or args.interactive, interactive=args.interactive)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    all_ok = True
    with launch_simulation(sim_cfg):
        simulation = RobanSimulation(sim_cfg, scene_cfg, contract, next(iter(references.values())).joint_names)
        print("INITIALIZATION_SECONDS", time.perf_counter() - started, flush=True)
        audit = contract.audit_runtime(simulation.solver.mj_model, simulation.robot)
        print("ASSET_AUDIT", {key: audit[key] for key in (
            "passed", "source_mass_kg", "runtime_mass_kg", "runtime_robot_body_count", "root_body",
            "free_joint_count", "runtime_motor_count", "controlled_joint_count", "isaac_state_checks")}, flush=True)
        print("JOINT_MAPPING", dict(zip(next(iter(references.values())).joint_names,
                                         audit["joint_mapping_reference_to_isaac"])), flush=True)
        collision = audit["collision_geometry"]
        print("COLLISION_AUDIT", {key: collision[key] for key in (
            "source_active_count", "matched_count", "runtime_robot_active_count",
            "mask_encoding_change_count", "friction_change_count", "effective_pair_change_count",
            "ground_geometries")}, flush=True)
        for note in audit["notes"]:
            print("ASSET_NOTE", note, flush=True)
        actual_gravity = np.asarray(simulation.solver.mj_model.opt.gravity)
        np.testing.assert_allclose(actual_gravity, config["gravity"], atol=1e-6)
        print("GRAVITY", actual_gravity.tolist(), flush=True)
        print("BACKEND", type(simulation.manager).__name__, type(simulation.solver).__name__, simulation.solver.use_mujoco_cpu, flush=True)
        if args.inspect:
            simulation.sim.stop()
            return
        if args.smoke:
            print("SMOKE_CHECK", simulation.smoke_check(next(iter(references.values())).sample(0.)), flush=True)
            model = simulation.solver.mj_model
            for foot in contract.foot_names:
                ids = [g for g in range(model.ngeom)
                       if model.body(int(model.geom_bodyid[g])).name.endswith("_" + foot)
                       and (model.geom_contype[g] or model.geom_conaffinity[g])]
                print("FOOT_COLLIDERS", foot, [dict(type=int(model.geom_type[g]), size=model.geom_size[g].tolist(),
                    pos=model.geom_pos[g].tolist(), quat=model.geom_quat[g].tolist(),
                    mask=[int(model.geom_contype[g]), int(model.geom_conaffinity[g])],
                    friction=model.geom_friction[g].tolist()) for g in ids], flush=True)
        if args.interactive:
            from .media import interactive_playback
            interactive_playback(simulation, references, args.speed)
            return
        for mode in args.modes:
            for scenario, reference in references.items():
                if (args.reference_directory is None and args.scenarios is None
                        and mode != "A" and scenario not in ("S0", "S1", "S2", "S7")):
                    continue
                prefix = "smoke_" if args.smoke else ""
                path = args.output / f"{prefix}{mode}_{scenario}.npz"
                existing = [path.with_suffix(suffix) for suffix in (".npz", ".png", ".mp4")
                            if path.with_suffix(suffix).exists()]
                if existing:
                    raise FileExistsError(f"保留已有实验，请选新 --output：{existing}")
                try:
                    all_ok &= run_case(simulation, reference, mode, config, path,
                                       video=args.video, smoke=args.smoke, plot=not args.no_plots)
                except Exception:
                    traceback.print_exc()
                    all_ok = False
        simulation.sim.stop()
    if not args.smoke:
        write_comparison(args.output)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
