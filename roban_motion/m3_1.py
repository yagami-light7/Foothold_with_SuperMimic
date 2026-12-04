"""M3.1 的 E0–E6 独立期望 CoM 实验，不生成全身关节参考或启动物理。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from .collision import CollisionDiagnostics
from .com_planner import CoMPlanningLimits, plan_com, preparation_duration
from .contact_schedule import extend_contact_schedule
from .gait import GaitConfig, GaitParameters, build_schedule
from .reference import MotionReference
from .root import NominalReference
from .support_geometry import GeometryError, SupportGeometry

EXPERIMENTS = dict(E0="S0", E1="S1", E2="S1_right", E3="S2", E4="S4", E5="S5", E6="S7")


def schedule_from_reference(reference):
    """从 NPZ 实际元数据重建原时序，并逐项核对，避免复制易漂移的场景配置。"""
    meta = reference.metadata
    command = GaitParameters(**{name: meta["command_"+name] for name in GaitParameters.__dataclass_fields__})
    config = GaitConfig(**{name: meta["config_"+name] for name in GaitConfig.__dataclass_fields__})
    schedule = build_schedule(command, config)
    for name in ("time", "left_contact", "right_contact", "left_support_weight", "right_support_weight"):
        np.testing.assert_allclose(getattr(schedule, name), getattr(reference, name), atol=1e-12, rtol=0)
    for name in ("lift_off_time", "touchdown_time"):
        np.testing.assert_allclose([getattr(step, name) for step in schedule.steps],
                                   reference.diagnostics["step_"+name], atol=1e-12, rtol=0)
    return schedule


def aligned_inputs(reference, schedule):
    """只平移既有 TCRS/足目标，不用 IK 实现残差代替规划目标。"""
    diag = reference.diagnostics
    root = schedule.align_baseline(diag["root_prior_position"])
    feet = np.stack([schedule.align_baseline(diag[side+"_target_position"]) for side in ("left", "right")], axis=1)
    quaternions = np.stack([schedule.align_baseline(diag[side+"_target_quaternion"]) for side in ("left", "right")], axis=1)
    nominal_com = schedule.align_baseline(reference.com_position)
    return root, feet, quaternions, nominal_com


def _packed_polygons(polygons):
    """变长多边形填充为非对象数组，NPZ 读回不需要 pickle。"""
    counts = np.array([[len(p) for p in row] for row in polygons], dtype=int)
    vertices = np.full((*counts.shape, int(counts.max()), 2), np.nan)
    for frame in range(len(polygons)):
        for foot in range(2):
            vertices[frame, foot, :counts[frame, foot]] = polygons[frame, foot]
    return vertices, counts


def experiment_summary(name, scenario, trajectory, schedule):
    """可读汇总保留不可行性质，不把有限输出当作实验通过。"""
    bad = sum(not transfer.feasible for transfer in trajectory.transfers)
    zero_jumps = trajectory.metadata["discontinuity_count"]
    passed = bool(trajectory.feasible.all() and not bad and not zero_jumps)
    return dict(experiment=name, scenario=scenario, outcome="planning_valid" if passed else "planning_infeasible",
                duration_s=float(trajectory.time[-1]), sample_rate_hz=50., pre_shift_s=schedule.pre_shift_duration,
                contact_events=2*len(schedule.steps), transfers=len(trajectory.transfers), infeasible_transfers=bad,
                displacement_max_m=float(np.max(np.linalg.norm(trajectory.position-trajectory.position[0], axis=1))),
                velocity_max_m_s=float(np.max(np.linalg.norm(trajectory.velocity, axis=1))),
                acceleration_max_m_s2=float(np.max(np.linalg.norm(trajectory.acceleration, axis=1))),
                analytical_velocity_bound_m_s=max((t.velocity_bound_m_s for t in trajectory.transfers), default=0.),
                analytical_acceleration_bound_m_s2=max((t.acceleration_bound_m_s2 for t in trajectory.transfers), default=0.),
                safe_support_margin_min_m=float(np.min(trajectory.diagnostics["safe_support_margin_m"])),
                **trajectory.timings)


def export_experiment(path, trajectory, schedule, root, feet, quaternions, nominal_com, reference, summary, fk):
    """一个案例保存一份完整诊断；不使用 MotionReference schema 冒充全身优化结果。"""
    arrays = {name: getattr(trajectory, name) for name in (
        "time", "position", "velocity", "acceleration", "target_position", "support_mode", "feasible", "support_foot")}
    arrays.update(schema_version=np.array("roban_com_plan_m3_1"), reference_path=np.array(str(reference)),
                  frame=np.array("world_Z_up_m"), quaternion_order=np.array("wxyz"),
                  root_position=root, foot_position=feet, foot_quaternion=quaternions,
                  nominal_m2_com=nominal_com, baseline_source_time=schedule.source_time,
                  baseline_source_index=schedule.source_index, contacts=schedule.contacts,
                  support_weight=np.column_stack((schedule.left_support_weight,schedule.right_support_weight)),
                  lift_off_time=np.array([s.lift_off_time for s in schedule.steps]),
                  touchdown_time=np.array([s.touchdown_time for s in schedule.steps]),
                  swing_foot=np.array([s.foot_id for s in schedule.steps]),
                  nominal_standing_com=fk.nominal_com, nominal_standing_root=fk.nominal_root,
                  initial_com_fk_cpu_error_m=np.array(fk.measurements[-1]["cpu_error_m"]),
                  initial_com_fk_s=np.array(fk.measurements[-1]["gpu_fk_s"]),
                  fk_initialization_s=np.array(fk.timings["initialization_s"]), fk_warmup_s=np.array(fk.timings["warmup_s"]))
    for prefix, values in (("meta__", trajectory.metadata), ("summary__", summary)):
        arrays.update({prefix+key: np.asarray(value) for key, value in values.items()})
    for key, values in trajectory.diagnostics.items():
        if key in ("foot_polygons", "safe_foot_polygons"):
            vertices, counts = _packed_polygons(values)
            arrays[key], arrays[key+"_counts"] = vertices, counts
        else:
            arrays[key] = np.asarray(values)
    if trajectory.transfers:
        for key in asdict(trajectory.transfers[0]):
            arrays["transfer__"+key] = np.asarray([getattr(t, key) for t in trajectory.transfers])
    np.savez_compressed(path, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m3_1.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    limits = CoMPlanningLimits(config["maximum_velocity_m_s"], config["maximum_acceleration_m_s2"],
                               config["safety_margin_m"], config.get("maximum_preparation_duration_s"))
    output = args.output or Path(config["output_directory"])
    if output.resolve() == Path(config["reference_directory"]).resolve():
        parser.error("独立 CoM 诊断不能写入原 M2 输出目录")
    output.mkdir(parents=True, exist_ok=True)
    for name in args.experiments:
        if any((output/f"{name}.{suffix}").exists() for suffix in ("npz","png")):
            parser.error(f"保留已有实验 {name}，请指定新 --output")
    from .com_fk import InitialCoMFK
    from .com_visualization import plot_com_diagnostics
    with InitialCoMFK() as fk:
        print("GPU_FK", fk.timings, "signed_nominal_offset_m", fk.vertical_offset, flush=True)
        geometry = SupportGeometry.from_collision(CollisionDiagnostics(fk.model), NominalReference.from_model(fk.model).sole_offset)
        for name in args.experiments:
            scenario = EXPERIMENTS[name]
            source = Path(config["reference_directory"]) / (scenario+".npz")
            initial, requested_target = None, None
            stage = "reference"
            try:
                reference = MotionReference.load(source)
                stage = "initial_com"
                initial = fk.initial_com(reference)
                stage = "contact_schedule"
                started = perf_counter()
                base = schedule_from_reference(reference)
                schedule_s = perf_counter()-started
                prep = 0.
                if not base.steps:
                    requested_target = initial.copy()
                if base.steps and config["pre_shift_enabled"]:
                    stage = "preparation"
                    first_support = int(base.steps[0].foot_id == "left")
                    side = "right" if first_support else "left"
                    xy = geometry.target(reference.diagnostics[side+"_target_position"][0],
                                         reference.diagnostics[side+"_target_quaternion"][0], first_support, limits.safety_margin)
                    signed = 1 if config["vertical_convention"] == "root_plus_signed_offset" else -1
                    height = reference.diagnostics["root_prior_position"][0,2] + signed*fk.vertical_offset
                    requested_target = np.r_[xy,height]
                    prep = preparation_duration(initial, xy, height, .02, limits)
                stage = "com_planning"
                mark = perf_counter()
                schedule = extend_contact_schedule(base, prep)
                schedule_s += perf_counter()-mark
                root, feet, quaternions, nominal_com = aligned_inputs(reference, schedule)
                trajectory = plan_com(schedule,root,feet,quaternions,initial,fk.vertical_offset,geometry,limits,
                                      vertical_convention=config["vertical_convention"])
            except ValueError as error:
                # 几何与输入不可行按案例留一份诊断；CUDA 等 RuntimeError 仍直接暴露。
                outcome = "geometry_infeasible" if isinstance(error, GeometryError) else (
                    "preparation_infeasible" if stage == "preparation" else "planning_invalid")
                summary = dict(experiment=name, scenario=scenario, outcome=outcome,
                               failure_stage=stage, error=str(error))
                failure = dict(error=np.array(str(error)), outcome=np.array(outcome),
                               reference_path=np.array(str(source)))
                if initial is not None:
                    failure["initial_com"] = np.asarray(initial)
                if requested_target is not None:
                    failure["requested_target"] = np.asarray(requested_target)
                failure.update({"summary__"+key: np.asarray(value) for key, value in summary.items()})
                np.savez_compressed(output/f"{name}.npz", **failure)
                print("RESULT", summary, flush=True)
                continue
            trajectory.timings["contact_schedule_s"] = schedule_s
            summary = experiment_summary(name,scenario,trajectory,schedule)
            export_experiment(output/f"{name}.npz",trajectory,schedule,root,feet,quaternions,nominal_com,source,summary,fk)
            plot_com_diagnostics(trajectory,schedule,root,nominal_com,feet,quaternions,output/f"{name}.png")
            print("RESULT", summary, flush=True)
            for transfer in trajectory.transfers:
                print("TRANSFER", name,transfer.kind,f"{transfer.start_time:.3f}–{transfer.end_time:.3f}s",
                      "target",transfer.requested_target,"endpoint",transfer.planned_endpoint,
                      "required_s",transfer.required_duration_s,"feasible",transfer.feasible,transfer.reason,flush=True)
    # 统一汇总仅保留一份；部分追加运行时从既有 NPZ 恢复正式结果。
    summaries = []
    for path in sorted(output.glob("E*.npz")):
        with np.load(path,allow_pickle=False) as data:
            row = {k[9:]:data[k].item() for k in data.files if k.startswith("summary__")}
            if not row:
                row = dict(experiment=path.stem,outcome=str(data["outcome"].item()))
                if "error" in data:
                    row["error"] = str(data["error"].item())
            summaries.append(row)
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    with (output/"comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
