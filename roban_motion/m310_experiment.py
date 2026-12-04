"""在线实验端逐条发送命令，归档已执行节点并独立复验。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter, process_time, sleep
import resource

import numpy as np

from .m3_4 import _atomic_npz
from .m3_7 import _write_json, _write_table
from .m36_analysis import _support_drift
from .m310_online import BufferConfig, OnlineMotionGenerator, ReferenceUnavailable, _command_values
from .m310_planning import DT
from .optimization.diagnostics import independent_diagnostics
from .reference import MotionReference, continuous_quaternions, derivative, joint_derivatives


TIMING = ("sqp_s", "mjcf_fk_s", "mjcf_jacobian_s", "nullspace_s", "qp_construction_s",
          "qp_solve_s", "nonlinear_validation_s", "terminal_check_s", "terminal_geometry_s",
          "processing_s", "independent_fk_s", "fk_calls", "fk_cache_hits", "attempts", "iterations",
          "projected_gradient")


def scripted_commands(entries):
    """时间表仅由实验端访问，每个整数节点只返回该时刻的新命令。"""
    table = {round(row[0]/DT): tuple(row[1:]) for row in entries}
    return table.get


def random_commands(entry):
    """从本轮已限定的组合中在线抽样，保存种子和实际发送的结果。"""
    rng = np.random.default_rng(entry["seed"])
    period = round(entry["change_period_s"]/DT)
    choices = tuple(tuple(row) for row in entry["choices"])
    previous = None

    def emit(tick):
        nonlocal previous
        if tick % period:
            return None
        remaining = [option for option in choices if option != previous]
        previous = remaining[int(rng.integers(len(remaining)))]
        return previous

    return emit


class Capture:
    """有限测试的外部采集器，按帧复制到预分配数组，不保留生成器快照。"""

    def __init__(self, count):
        def vector(*shape):
            return np.empty((count, *shape), dtype=float)

        self.count = 0
        shapes = {"q": (27,), "joint": (21,), "root": (3,), "quat": (4,), "com": (3,),
                  "sole": (2, 3), "sole_quat": (2, 4), "planned_sole": (2, 3), "planned_quat": (2, 4),
                  "foot_velocity": (2, 3), "foot_acceleration": (2, 3), "weights": (2,), "progress": (2,),
                  "guide": (3,), "guide_quat": (4,), "upper_prior": (21,), "prior_velocity": (21,),
                  "nominal_center": (3,), "contact": (2,), "active": (3,), "requested": (3,), "phase": (2,),
                  "clock_phase": (), "style_phase": (), "style_weight": (), "wall_s": (), "lag_s": (),
                  "available": (), "request_seq": (), "guide_margin": (), "timings": (len(TIMING),)}
        self.data = {key: vector(*shape) for key, shape in shapes.items()}
        self.gait_state = np.empty(count, dtype="U10")
        self.status = np.empty(count, dtype="U36")
        self.projection = np.empty(count, dtype="U24")
        self.masks = np.empty((count, 4), dtype=bool)
        self.steps = []

    def record(self, frame, request, available, elapsed, lag):
        i, foot, root, pose = self.count, frame.foot, frame.root, frame.evaluated
        if frame.tick != i:
            raise ValueError("采集器遇到非连续执行节点")
        snapshots = (
            frame.q, frame.joint_position, pose.root_position, pose.root_quaternion, pose.com,
            frame.foot_position, pose.foot_quaternion, foot.position, foot.quaternion, foot.velocity,
            foot.acceleration, foot.weight, foot.progress, root.position, root.quaternion, root.joint_prior,
            root.prior_velocity, foot.center, foot.state.contacts, _command_values(foot.state.active_command),
            _command_values(request.gait), foot.state.foot_phase, foot.state.phase_unwrapped_rad, foot.phase,
            foot.style_weight, elapsed, lag, available, frame.request_sequence, root.margin_m,
            [frame.timing.get(key, 0.) for key in TIMING],
        )
        for values, value in zip(self.data.values(), snapshots, strict=True):
            values[i] = value
        self.masks[i] = frame.quality, frame.kinematic, frame.converged, root.feasible
        self.gait_state[i], self.status[i], self.projection[i] = foot.state.mode, frame.status, root.projection
        if foot.step is not None and frame.tick == foot.step.timing.start:
            step = foot.step.timing
            self.steps.append(dict(step=len(self.steps)+1, foot=("left", "right")[step.side], kind=step.kind,
                                   start_s=DT*step.start, lift_off_s=DT*step.lift, planned_touchdown_s=DT*step.touchdown,
                                   target_x_m=foot.step.position[-1, 0], target_y_m=foot.step.position[-1, 1],
                                   target_z_m=foot.step.position[-1, 2], target_yaw_rad=foot.step.centers[-1, 2],
                                   step_length_m=step.command.step_length, requested_hz=step.command.step_frequency,
                                   effective_hz=1/(DT*(step.touchdown-step.start)), yaw_rate_rad_s=step.command.wz))
        self.count += 1

    def fields(self):
        return {key: value[:self.count] for key, value in self.data.items()}

    def reference(self, solver, case, source_id):
        a = self.fields()
        n = self.count
        t = np.arange(n)*DT
        joint_velocity, _ = joint_derivatives(a["joint"], t)
        past = [step for step in self.steps if step["planned_touchdown_s"] <= t[-1]+1e-9]
        diag = dict(
            solver_joint_position=a["q"], com_target=a["com"], root_prior_position=a["guide"],
            root_height_prior=a["guide"][:, 2], root_prior_quaternion=a["guide_quat"], posture_prior=a["upper_prior"],
            initial_root_position=a["root"][0], initial_root_quaternion=a["quat"][0], initial_joint_position=a["joint"][0],
            initial_alignment_ok=np.ones(n, dtype=bool), step_lift_off_time=np.array([s["lift_off_s"] for s in past]),
            step_touchdown_time=np.array([s["planned_touchdown_s"] for s in past]),
            step_foot_id=np.array([s["foot"] for s in past], dtype="U5"),
            left_target_position=a["planned_sole"][:, 0], right_target_position=a["planned_sole"][:, 1],
            left_target_quaternion=a["planned_quat"][:, 0], right_target_quaternion=a["planned_quat"][:, 1],
            target_foot_velocity=a["foot_velocity"], target_foot_acceleration=a["foot_acceleration"],
            swing_progress=a["progress"], phase=a["phase"], phase_unwrapped_rad=a["clock_phase"],
            prior_phase=a["style_phase"], prior_weight=a["style_weight"], prior_joint_velocity=a["prior_velocity"],
            center_pose=a["nominal_center"], gait_state=self.gait_state[:n], status=self.status[:n],
            requested_command=np.insert(a["requested"], 2, .4, axis=1),
            active_command=np.insert(a["active"], 2, .4, axis=1), guide_feasible=self.masks[:n, 3],
            guide_reach_margin_m=a["guide_margin"], guide_projection_status=self.projection[:n],
            online_quality=self.masks[:n, 0], optimization_converged=self.masks[:n, 2],
            optimization_success=self.masks[:n, 0], ik_success=self.masks[:n, 0].copy(),
            converged=self.masks[:n, 2], sqp_frame_total_s=a["timings"][:, 0],
            wall_time_s=a["wall_s"], buffer_available=a["available"].astype(int),
        )
        model = solver.tasks.robot
        ref = MotionReference(
            t, a["root"], continuous_quaternions(a["quat"]), a["joint"], joint_velocity,
            a["sole"][:, 0], continuous_quaternions(a["sole_quat"][:, 0]),
            a["sole"][:, 1], continuous_quaternions(a["sole_quat"][:, 1]), a["com"],
            a["contact"][:, 0].astype(bool), a["contact"][:, 1].astype(bool), a["weights"][:, 0], a["weights"][:, 1],
            a["phase"][:, 0], dict(
                scenario=case, case_id=case, source_clip_id=source_id, robot_model="roban_s22_0901",
                sample_rate_hz=50., duration_s=float(t[-1]), frame="world_Z_up_m", quaternion_order="wxyz",
                schema_version="roban_motion_v2", extended_schema_version="roban_online_m3_10",
                foot_frame="sole_projection_of_link_origin", sole_offset_local=solver.raw.sole_offset,
                joint_names=model.joint_names, solver_joint_names=solver.names, upper_joint_names=solver.upper_names,
                supermimic_npz_v1=True, pre_shift_duration_s=0.,
            ), diag,
        )
        independent_diagnostics(ref, model, motion_prior=True)
        diag.update(kinematic_valid=diag["full_validation_success"],
                    com_acceleration=derivative(diag["com_velocity"], t))
        return ref


def _wall_tick(epoch, tick):
    deadline = epoch+DT*tick
    remaining = deadline-perf_counter()
    if remaining > 0.:
        sleep(remaining)
    now = perf_counter()
    return now-epoch, now-deadline


def _current_rss_mib():
    with Path("/proc/self/status").open() as stream:
        return next(float(line.split()[1])/1024 for line in stream if line.startswith("VmRSS:"))


def repeated_refill_frames(timings):
    """用实际追加区间检查常规补帧，重规划覆盖另外计数。"""
    tail = repeated = 0
    for row in timings:
        if row["kind"] not in ("prime", "refill"):
            continue
        first, count = int(row["first_tick"]), int(row["frames"])
        if first > tail+1:
            raise ValueError(f"常规补帧在第 {tail+1} 帧留下空缺")
        repeated += min(count, max(0, tail-first+1))
        tail = max(tail, first+count-1)
    return repeated


def run_stream(solver, prior, config, duration, emitter, *, realtime, monitor_provider=True):
    """测试端独立按墙钟消耗。诊断帧、超时与耗尽全部留在统计中。"""
    captures = Capture(round(duration/DT)+1)
    refills, requests, resource_samples = [], [], []
    generator = OnlineMotionGenerator(solver, prior, BufferConfig(**config["buffer"]), steps=config["steps"],
                                      on_refill=refills.append)
    generator.initialize()
    first = emitter(0)
    if first is not None:
        requests.append(generator.set_command(*first))
    prime_start = perf_counter()
    generator.prime()
    prime_s = perf_counter()-prime_start
    epoch, cpu_start = perf_counter(), process_time()
    resource_samples.append(dict(kind="process", wall_s=0., tick=0, rss_mib=_current_rss_mib(), cpu_s=0.))
    if realtime:
        generator.start_worker()
    underruns = deadline_misses = unavailable_queries = 0
    interrupted = ""
    try:
        for tick in range(round(duration/DT)+1):
            elapsed, lag = _wall_tick(epoch, tick) if realtime else (perf_counter()-epoch, 0.)
            if tick:
                try:
                    frame = generator.consume()
                except ReferenceUnavailable as exc:
                    underruns += 1
                    interrupted = str(exc)
                    break
                except RuntimeError as exc:
                    interrupted = repr(exc.__cause__ or exc)
                    break
                command = emitter(tick) if tick < round(duration/DT) else None
                if command is not None:
                    requests.append(generator.set_command(*command))
            else:
                frame = generator.buffer.current()
            if not realtime and tick:
                generator.work_once()
            available = generator.buffer.available
            if monitor_provider and available < 50:
                unavailable_queries += 1
            if monitor_provider and tick % 50 == 0 and available >= 50:
                query = generator.provider.get_future()
                np.testing.assert_allclose(query.time, (tick+5*np.arange(1, 11))*DT, atol=1e-9, rtol=0)
            captures.record(frame, generator.request, available, elapsed, lag)
            deadline_misses += int(tick > 0 and lag > DT)
            if tick and tick % 50 == 0:
                resource_samples.append(dict(kind="process", wall_s=elapsed, tick=tick,
                                             rss_mib=_current_rss_mib(), cpu_s=process_time()-cpu_start))
    finally:
        wall, cpu = perf_counter()-epoch, process_time()-cpu_start
        generator.close()
    regular = [r for r in refills if r["kind"] == "refill"]
    replans = [r for r in refills if r["kind"] == "replan"]
    a = captures.fields()
    stats = dict(
        wall_s=wall, cpu_s=cpu, cpu_percent=100*cpu/wall, warm_prefill_s=prime_s,
        process_rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        memory_sample_min_mib=min(row["rss_mib"] for row in resource_samples),
        memory_sample_max_mib=max(row["rss_mib"] for row in resource_samples),
        memory_sample_first_mib=resource_samples[0]["rss_mib"], memory_sample_last_mib=resource_samples[-1]["rss_mib"],
        frame_count=captures.count, motion_s=DT*max(0, captures.count-1),
        generated_fps=(captures.count-1)/wall, output_fps=(captures.count-1)/max(a["wall_s"][-1], 1e-12),
        consumer_deadline_miss=deadline_misses, normal_refill_deadline_miss=sum(r["wall_s"] > .20 for r in regular),
        replan_commit_miss=generator.late_replans, underrun_count=underruns,
        minimum_future_frames=int(np.min(a["available"])), peak_future_frames=generator.buffer.peak_future,
        unavailable_goal_ticks=unavailable_queries, solver_failures_including_speculative=generator.failed_solves,
        generated_total_frames=generator.solved, replanned_frames=generator.replanned,
        normal_repeated_frames=repeated_refill_frames(refills), peak_staging_frames=generator.max_staged,
        bounded_history_frames=generator.root.history, finish_error=interrupted,
        last_timeline_tick=generator.buffer.current().tick,
        refill_count=len(regular), replan_count=len(replans),
    )
    return captures, requests, refills, resource_samples, stats, epoch


def command_rows(capture, requests, refills, epoch):
    a = capture.fields()
    times = np.arange(capture.count)*DT
    rows = []
    for i, request in enumerate(requests):
        start = request.receive_tick
        end = requests[i+1].receive_tick if i+1 < len(requests) else capture.count
        cmd = _command_values(request.gait)
        indices = np.arange(start, end)
        matches = indices[np.all(a["active"][indices] == cmd, axis=1)]
        applied = int(matches[0]) if len(matches) else None
        closing = None
        if request.gait.step_frequency == 0. and (applied is None or applied > start):
            closing = next((round(row["start_s"]/DT) for row in capture.steps
                            if row["kind"] == "close" and start <= round(row["start_s"]/DT) < end), None)
        begin = closing if closing is not None else applied
        log = [r for r in refills if r["kind"] == "replan" and r["request"] == request.sequence
               and r["status"] == "published"]
        rows.append(dict(
            sequence=request.sequence, receive_s=start*DT, receive_wall_s=max(0., request.wall_s-epoch),
            step_length_m=cmd[0], frequency_hz=cmd[1], yaw_rate_rad_s=cmd[2],
            earliest_event_s=request.earliest_tick*DT,
            plan_publication_delay_ms=None if not log else 1e3*log[0]["request_to_publication_s"],
            plan_wall_s=None if not log else request.wall_s-epoch+log[0]["request_to_publication_s"],
            plan_compute_ms=None if not log else 1e3*log[0]["wall_s"],
            effective_s=None if begin is None else float(times[begin]),
            effective_wall_s=None if begin is None else float(a["wall_s"][begin]),
            event_wait_s=0. if begin == start else (request.earliest_tick-start)*DT,
            buffer_extra_s=None if begin is None else max(0., (begin-request.earliest_tick)*DT),
            total_effect_delay_s=None if begin is None else (begin-start)*DT,
            settled_s=None if request.gait.step_frequency or applied is None else float(times[applied]),
            replan_frames=sum(r["frames"] for r in log),
        ))
    return rows


def _compare_events(reference, steps):
    """核对已执行离地与触地，末段未触地的步只保留原规划时间。"""
    contacts = np.column_stack((reference.left_contact, reference.right_contact))
    lift = set(map(tuple, np.argwhere(contacts[:-1] & ~contacts[1:])))
    touch = set(map(tuple, np.argwhere(~contacts[:-1] & contacts[1:])+[1, 0]))
    last = len(reference.time)-1
    expected_lift, expected_touch = set(), set()
    for step in steps:
        side = int(step["foot"] == "right")
        a, b = round(step["lift_off_s"]/DT), round(step["planned_touchdown_s"]/DT)
        if a < last:
            expected_lift.add((a, side))
        if b <= last:
            expected_touch.add((b, side))
        step["touchdown_s"] = b*DT if b <= last else None
    return len(lift ^ expected_lift)+len(touch ^ expected_touch)


def continuity_metrics(ref, timings):
    """核对存档实际足位移与解析足速，并定位 Root 和双足的窗口边界。"""
    d = ref.diagnostics
    n = len(ref.time)
    foot = np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)
    contact = np.column_stack((ref.left_contact, ref.right_contact))
    target_vel, target_acc = d["target_foot_velocity"], d["target_foot_acceleration"]
    foot_vel = np.diff(foot, axis=0)/DT
    # 区间平均速度以端点速度与加速度积分，减少直接比较差分和瞬时速度的截断误差。
    integrated = (target_vel[:-1]+target_vel[1:])*.5 + (target_acc[:-1]-target_acc[1:])*DT/12
    foot_change = np.r_[np.zeros((1, 2)), np.linalg.norm(np.diff(foot_vel, axis=0), axis=-1), np.zeros((1, 2))]
    lift, land = contact[:-1] & ~contact[1:], ~contact[:-1] & contact[1:]
    event_speed = np.vstack((target_vel[:-1][lift], target_vel[1:][land]))
    summary = dict(foot_speed_peak_m_s=float(np.linalg.norm(foot_vel, axis=-1).max()),
                   foot_speed_change_peak_m_s=float(foot_change.max()),
                   foot_velocity_integral_error_m_s=float(np.linalg.norm(foot_vel-integrated, axis=-1).max()),
                   event_target_foot_speed_peak_m_s=float(np.linalg.norm(event_speed, axis=-1).max(initial=0.)))

    windows = dict(
        refill=[int(row["first_tick"]) for row in timings if row["kind"] == "refill"],
        switch=np.flatnonzero(np.any(np.diff(d["active_command"], axis=0) != 0., axis=1))+1,
        replan=[int(row["first_tick"]) for row in timings if row["kind"] == "replan"
                and row["status"] == "published" and int(row["frames"])],
    )
    root_accel = np.linalg.norm(d["root_acceleration"], axis=1)
    for name, indices in windows.items():
        near = sorted({j for i in indices if i < n for j in range(max(0, i-2), min(n, i+3))})
        summary[f"{name}_root_accel_peak_m_s2"] = float(root_accel[near].max()) if near else None
        summary[f"{name}_foot_speed_change_peak_m_s"] = float(foot_change[near].max()) if near else None
    return summary


def metrics(ref, capture, timings):
    a, d = capture.fields(), ref.diagnostics
    n = len(ref.time)
    foot = np.stack((ref.left_foot_position, ref.right_foot_position), axis=1)
    contact = a["contact"].astype(bool)
    upper = np.isin(ref.metadata["joint_names"], ref.metadata["upper_joint_names"])
    actual_velocity = np.linalg.norm(d["root_velocity"], axis=1)
    root_accel = np.linalg.norm(d["root_acceleration"], axis=1)
    bounds = np.abs(np.diff(a["guide"][:, 2], n=2))/DT**2
    disagreement = _compare_events(ref, capture.steps)
    touchdown = sum(row["touchdown_s"] is not None for row in capture.steps)
    return dict(
        strict_frames=int(d["reference_success"].sum()), kinetic_frames=int(d["kinematic_valid"].sum()),
        strict_sqp_frames=int(d["converged"].sum()), guide_frames=int(d["guide_feasible"].sum()),
        upper_exact_frames=int(np.all(a["joint"][:, upper] == a["upper_prior"][:, upper], axis=1).sum()),
        position_limit_frames=int(d["joint_limit_success"].sum()), velocity_limit_frames=int(d["joint_velocity_success"].sum()),
        footsteps_started=len(capture.steps), touchdowns=touchdown, contact_disagreement=disagreement,
        phase_decrease_count=int((np.diff(a["clock_phase"]) < -1e-9).sum()),
        foot_peak_mm=1000*float(d["foot_position_error"].max()), foot_orientation_peak_rad=float(d["foot_orientation_error"].max()),
        support_drift_mm=1000*_support_drift(foot, contact), min_sole_mm=1000*float(d["foot_ground_min_z"].min()),
        self_collision_peak_mm=1000*float(d["collision_depth"].max()),
        joint_speed_peak_rad_s=float(np.max(abs(ref.joint_velocity))),
        upper_speed_peak_rad_s=float(np.max(abs(ref.joint_velocity[:, upper]))),
        upper_accel_peak_rad_s2=float(np.max(abs(d["joint_acceleration"][:, upper]))),
        root_speed_peak_m_s=float(actual_velocity.max()), root_accel_peak_m_s2=float(root_accel.max()),
        root_position_net_m=float(np.linalg.norm(ref.root_position[-1, :2]-ref.root_position[0, :2])),
        root_guide_accel_z_peak_m_s2=float(bounds.max()), **continuity_metrics(ref, timings),
        first_failure_s=None if d["reference_success"].all() else float(ref.time[~d["reference_success"]][0]),
        failure_status=dict(Counter(d["status"][~d["reference_success"]].tolist())),
        terminal_status_counts=dict(Counter(d["status"].tolist())),
    )


def export_stream(folder, solver, prior, case, outcome, *, seed=None):
    capture, requests, refills, resources, info, epoch = outcome
    folder.mkdir(parents=True, exist_ok=True)
    commands = command_rows(capture, requests, refills, epoch)
    a = capture.fields()
    if capture.count < 3:
        _write_json(folder/"diagnostics.json", info)
        raise RuntimeError(info["finish_error"] or "墙钟实验未能采集三个节点")
    ref = capture.reference(solver, case, prior.source_clip)
    stats = info | metrics(ref, capture, refills) | dict(case=case, seed=seed)
    _atomic_npz(folder/"reference.npz", lambda staged: ref.save(staged, allow_failures=True))
    _write_table(folder/"commands.csv", commands)
    if capture.steps:
        _write_table(folder/"footsteps.csv", capture.steps)
    _write_table(folder/"contact_schedule.csv", [
        dict(time_s=time, left_contact=int(c[0]), right_contact=int(c[1]), phase_left=p[0], phase_right=p[1],
             accumulated_rad=phase, gait_state=state, step_length_m=cmd[0], frequency_hz=cmd[1], yaw_rate_rad_s=cmd[2],
             requested_length_m=req[0], requested_hz=req[1], requested_yaw_rad_s=req[2])
        for time, c, p, phase, state, cmd, req in zip(
            ref.time, a["contact"], a["phase"], a["clock_phase"], capture.gait_state[:capture.count],
            a["active"], a["requested"], strict=True)
    ])
    samples = [dict(kind="consume", tick=i, wall_s=a["wall_s"][i], available=int(a["available"][i]),
                    lag_s=a["lag_s"][i]) for i in range(capture.count)]
    _write_table(folder/"buffer_stats.csv", [*samples, *refills, *resources])
    _write_table(folder/"solver_timing.csv", [
        dict(time_s=time, quality=int(quality), status=status, **dict(zip(TIMING, values, strict=True)))
        for time, quality, status, values in zip(ref.time, ref.diagnostics["reference_success"],
                                                ref.diagnostics["status"], a["timings"], strict=True)
    ])
    _write_json(folder/"diagnostics.json", stats)
    return ref, stats
