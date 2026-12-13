"""显式启用并逐帧验收的地形全身参考发布。"""

from typing import NamedTuple

import torch

from .foothold import Footstep
from .m70_online import TerrainTemporalGenerator
from .m71_foot import Anchors, TerrainFailure, foot_course, planning_window
from .m71_geometry import TerrainGeometry
from .m311_kinematics import choose, euler
from .m311_online import _History, _Slots
from .m311_planning import FootNode
from .m311_solver import DT, TerrainTarget
from .m313_reference import FUTURE
from .m313_temporal import TemporalGenerator


class TerrainMotionFailure(NamedTuple):
    environment: int
    episode: int
    tick: int
    version: int
    reason: TerrainFailure
    detail: int


class _SupportHistory(NamedTuple):
    since: torch.Tensor
    goal: torch.Tensor


class TerrainMotionGenerator(TerrainTemporalGenerator):
    """M7.0 默认仍为预览；发布由通过地形验收的 M7.1 路径负责。"""

    def __init__(self, *args, publish_terrain=False, **kwargs):
        super().__init__(*args, **kwargs)
        if publish_terrain and not self.preview_only:
            raise ValueError("地形发布使用预览足步队列，平地可直接选择原模式")
        self.publish_terrain = publish_terrain
        if publish_terrain:
            if self.refill != 10 or self.root.height_look != 28:
                raise ValueError("地形参考沿用 10 帧补块和 28 帧高度前瞻")
            self.terrain_geometry = TerrainGeometry(self.fk, self.foothold.terrain)
            self.sweep_fractions = self.neutral.new_tensor([.25, .5, .75])[None, :, None]
            self.solver.geometry = self.solver.original.geometry = self.terrain_geometry
            # 地形标识随批量目标传入固定求解；旧平地 Graph 保持原接口。
            self.solver.fast_stage = self.solver._fixed_stage
            self.block_graph = None
            self.graph = None
            self.motion_version = self.ring.revision.clone()
            self.initialized = torch.zeros_like(self.envs, dtype=torch.bool)
            self.failure_detail = self.envs.new_zeros(self.batch)
            self.failure_version = self.envs.new_full((self.batch,), -1)
            self.motion_failure = self.envs.new_zeros(self.batch)
            foot = self.feet_history.read(self.envs, self.ring.head)
            self.anchors = _Slots(Anchors(foot.sole, foot.sole_q), self.ring.capacity)
            self.support_history = _Slots(_SupportHistory(torch.zeros_like(foot.contacts, dtype=torch.long),
                                                          foot.sole), self.ring.capacity)
            self.debug = None
            self.height_failures = {}

    @torch.no_grad()
    def reset(self, env_ids, initial_states=None, gait_commands=None, *, terrain_ids=None):
        if not self.publish_terrain:
            return super().reset(env_ids, initial_states, gait_commands, terrain_ids=terrain_ids)
        if not len(env_ids):
            return
        super().reset(env_ids, initial_states, gait_commands, terrain_ids=terrain_ids)
        q = self.neutral.expand(len(env_ids), -1) if initial_states is None else initial_states
        tids = self.terrain_ids[env_ids]
        fk, ring = self.fk, self.ring
        pose = fk.configuration(q)
        p, rot = pose.foot_position, pose.foot_orientation
        sides = self.gait.side.expand(len(env_ids), -1)
        zero = ring.head[env_ids]
        stand = Footstep(sides, p, rot, zero[:, None].expand_as(sides), zero[:, None].expand_as(sides))
        foothold = self.foothold.adapt(stand, tids[:, None]) if initial_states is None else self.foothold.check(stand, tids[:, None])
        root_p, root_q = pose.link_position[:, fk.base].clone(), pose.link_orientation[:, fk.base]
        p, rot = foothold.step.position, foothold.step.orientation
        root_p[:, 2] += (p[..., 2]-pose.foot_position[..., 2]).mean(-1)
        joint = q[:, fk.motor]
        target_body = fk.pack(root_p, euler(root_q), joint)
        target = TerrainTarget(p, rot, root_p, root_q, target_body, torch.zeros_like(q), torch.zeros_like(q),
                               torch.ones_like(sides, dtype=torch.bool), foothold.valid.all(-1), tids)
        if initial_states is None:
            q, target = self._spawn_pose(q, target, zero)
            root_p, target_body = target.root, target.posture
        result = self.solver.solve_batch(q, target, q, q, zero, torch.ones_like(zero, dtype=torch.bool))
        state, foot, standing, toes = self.gait.initial(result.pose, q)
        # 规划锚使用要求的 3 mm sole，发布帧保留真实 FK。
        state = state._replace(stance=p, stance_q=rot, goal=p[:, 0], goal_q=rot[:, 0])
        foot = foot._replace(sole=p, sole_q=rot)
        standing[:, 23] = root_p[:, 2]-p[..., 2].mean(-1)
        self.standing[env_ids], self.toes[env_ids] = standing, toes
        self.gait_history.write(env_ids, zero, state)
        self.feet_history.write(env_ids, zero, foot)
        self.anchors.write(env_ids, zero, Anchors(p, rot))
        self.support_history.write(env_ids, zero, _SupportHistory(state.stance_since, p))
        self.trajectory.write(env_ids, zero, _History(self._initial_history(q, result), root_p, root_q, target_body))
        ring.slot_tick[env_ids] = ring.slot_version[env_ids] = -1
        ring.tail[env_ids] = 0
        self.motion_version[env_ids] = ring.revision[env_ids]
        self.stitch_tick[env_ids], self.stitch[env_ids] = -100, 0.
        frame = self._frame(result, foot, state.command, q)
        good = result.success
        ring.write(env_ids[good], zero[good], type(frame)(*(x[good] for x in frame)))
        self.initialized[env_ids] = True
        self.motion_failure[env_ids] = (~good).long()*TerrainFailure.INITIAL_SUPPORT
        self.failure_tick[env_ids] = torch.where(good, -1, zero)
        self.failure_version[env_ids] = torch.where(good, -1, ring.revision[env_ids])
        self.failure_detail[env_ids] = torch.bitwise_or(foothold.issue[:, 0], foothold.issue[:, 1])
        self.failure_detail[env_ids] = torch.where(foothold.valid.all(-1), result.failure,
                                                  self.failure_detail[env_ids])

    def _initial_history(self, seed, result):
        return seed

    def _spawn_pose(self, seed, target, age):
        solver = self.solver
        low, high = solver.original._bounds(seed, age, target)
        q, _ = solver.fixed(target, seed, seed, low, high)
        state = solver._validate(q, target, low, high, age, target.reachable, None, None)
        rows = (target.reachable & ~state[1]).nonzero().flatten()
        if not len(rows):
            return q, target
        # 仅在默认生成站姿时，用原 DLS 检查小幅降根候选，优先保留最接近先验的高度。
        shifts = q.new_tensor([.004, .008, .012, .016, .024])
        ids = rows.repeat_interleave(len(shifts))
        batch = solver._target(target, ids)
        batch.root[:, 2] -= shifts.repeat(len(rows))
        batch.posture[:, self.fk.translate] = batch.root
        cand, _ = solver.fixed(batch, seed[ids], seed[ids], low[ids], high[ids])
        good = solver._validate(cand, batch, low[ids], high[ids], age[ids], batch.reachable, None, None)[1]
        good = good.reshape(len(rows), -1)
        idx = torch.arange(len(rows), device=q.device)*len(shifts)+good.long().argmax(-1)
        use = good.any(-1)
        hit, source = rows[use], idx[use]
        q[hit] = cand[source]
        target.root[hit], target.posture[hit] = batch.root[source], batch.posture[source]
        return q, target

    def failures(self, env_ids=None):
        if not self.publish_terrain:
            return super().failures(env_ids)
        chosen = self.envs if env_ids is None else env_ids
        ids = chosen[self.motion_failure[chosen] != 0]
        values = (ids, self.ring.episode[ids], self.failure_tick[ids], self.failure_version[ids],
                  self.motion_failure[ids], self.failure_detail[ids])
        return tuple(TerrainMotionFailure(*row[:4], TerrainFailure(row[4]), row[5])
                     for row in zip(*(x.tolist() for x in values), strict=True))

    def advance_footsteps(self, mask):
        if self.publish_terrain:
            raise RuntimeError("地形全身发布使用 advance 或 step_training 推进同一时钟")
        return super().advance_footsteps(mask)

    def step_training(self, active, *, refill=True):
        if not self.publish_terrain:
            return super().step_training(active, refill=refill)
        return TemporalGenerator.step_training(self, active, refill=refill)

    def snapshot_foot_data(self, ids, ticks):
        """快照使用已验收的三维支撑锚和足步目标。"""
        if not self.publish_terrain:
            return None
        support = self.support_history.read(ids, ticks)
        return self.anchors.read(ids, ticks).position, support.since, support.goal

    def _guide_history(self, history):
        return history.guide

    def _motion_target(self, foot, p, r, posture, previous, older, old_target, older_target, tick, reach, terrain_ids,
                       root_cap=None):
        del root_cap
        return TerrainTarget(foot.sole, foot.sole_q, p, r, posture, (posture-old_target)/DT,
                             (posture-2*old_target+older_target)/DT**2, foot.contacts, reach, terrain_ids)

    @torch.no_grad()
    def ensure_future(self, minimum=FUTURE, *, reset_solver=None):
        if not self.publish_terrain:
            return super().ensure_future(minimum)
        if not 0 <= minimum <= self.future:
            raise ValueError("请求超出 86 节点发布容量")
        ring = self.ring
        service = (self.initialized & (self.motion_failure == 0))
        changed = ((self.request != self.planned).any(-1) | (self.motion_version != ring.revision)) & service
        # 有余量时整块补充，减少窗口预测和高度 QP 重复工作。
        wanted = torch.minimum(ring.head+self.future, ring.head+minimum+self.refill-1)
        need = service & ((ring.tail < ring.head+minimum) | changed)
        if bool(need.any()):
            with torch.profiler.record_function("terrain.footstep_preview"):
                self.ensure_footsteps()
            ids = self.envs[need]
            head = ring.head[ids]
            old_tail = ring.tail[ids]
            cut = torch.minimum(head+self.protect, old_tail)
            ring.tail[ids] = torch.where(changed[ids], cut, old_tail)
            self.motion_version[ids] = ring.revision[ids]
            # 除本次复位外如有其他待补窗行，整批沿用原来的规划。
            if reset_solver is not None and not reset_solver.matches(ids, head, old_tail):
                reset_solver = None
            with torch.profiler.record_function("terrain.foot_course"):
                window, legacy, command = (planning_window(self, ids) if reset_solver is None
                                           else reset_solver.window(ids))
                current_foot = self.feet_history.read(ids, head)
                since = self.support_history.read(ids, head).since
                course = foot_course(self, ids, window, legacy, self.anchors.read(ids, head), current_foot, since, command)
            max_blocks = (self.future+self.refill-1)//self.refill
            renew = changed[ids] & (cut < old_tail) & (cut >= 2)
            for _ in range(max_blocks):
                active = (ring.tail[ids] < wanted[ids]) & (self.motion_failure[ids] == 0)
                if not bool(active.any()):
                    break
                if reset_solver is None:
                    self._publish_block(ids, course, wanted[ids], renew, active)
                else:
                    self._publish_block(ids, course, wanted[ids], renew, active, reset_solver=reset_solver)
                renew = torch.zeros_like(renew)
        return self.initialized & (self.motion_failure == 0) & (ring.tail-ring.head >= minimum)

    def _publish_block(self, ids, course, goal, renew, active, *, reset_solver=None):
        ring, root, fk = self.ring, self.root, self.fk
        if reset_solver is not None:
            root = reset_solver.root
        tail = ring.tail[ids]
        missing = torch.where(active, goal-tail, 0)
        count = min(self.refill, int(missing.max()))
        ticks = tail[:, None]+torch.arange(1, count+root.height_look+root.look+1, device=ids.device)
        # 不参与本块的行可用末端占位，所有发布和失败标注均由 active 掩蔽。
        offsets = (ticks-ring.head[ids, None]).clamp_max(course.issue.shape[1]-1)
        rows = torch.arange(len(ids), device=ids.device)[:, None]
        post = FootNode(*(x[rows, offsets] for x in course.foot))
        past = (tail[:, None]+self.history_offsets).clamp_min(0)
        feet = self.feet_history.read(ids, past)
        history = self.trajectory.read(ids, past)
        support = torch.cat((self.anchors.read(ids, past).position[..., 2],
                             course.anchors.position[rows, offsets, :, 2]), 1)
        trace = {}
        margins=getattr(self.foothold.terrain,"root_margins",None)
        with torch.profiler.record_function("terrain.root_height"):
            plan = root.plan(feet, post, self._guide_history(history), history.guide_quaternion, self.standing[ids], count,
                             self.stitch_tick[ids], self.stitch[ids], renew, tail, active,
                             support_z=support, height_trace=trace,
                             height_margin=None if margins is None else margins[self.terrain_ids[ids]])
        self.stitch_tick[ids], self.stitch[ids] = plan.stitch_tick, plan.stitch
        if self.debug is not None or getattr(self, "diagnose_height", False):
            bad_height = active & ~trace["qp_ok"]
            for row in bad_height.nonzero().flatten().tolist():
                env = int(ids[row])
                if env not in self.height_failures:
                    self.height_failures[env] = {k: (v if k == "matrix" else v[row]).detach().cpu()
                                                 for k, v in trace.items()}
        older = history.solution[:, -2]
        previous = history.solution[:, -1]
        old_target, older_target = history.posture[:, -1], history.posture[:, -2]
        previous_frame = ring.frames.read(ids, tail)
        # 试算通过整块验收才写入。任意帧需要修正时，仍从原暖启状态逐帧处理。
        if reset_solver is not None and reset_solver.publish(
                ids, ticks[:, :count], missing, offsets[:, :count], course, post,
                plan, trace["cap"][:, :count], history, previous_frame):
            return
        alive = active
        terrain_ids = self.terrain_ids[ids]
        for j in range(count):
            tick, offset = ticks[:, j], offsets[:, j]
            f = FootNode(*(x[:, j] for x in post))
            p, r = plan.position[:, j], plan.orientation[:, j]
            angle = euler(r)
            angle[:, 0] += 2*torch.pi*((old_target[:, self.yaw_column]-angle[:, 0])/(2*torch.pi)).round()
            posture = fk.pack(p, angle, plan.posture[:, j])
            foot_issue = course.issue[rows[:, 0], offset]
            requested = alive & (missing > j)
            reach = plan.reachable[:, j]
            valid_input = requested & (foot_issue == 0) & reach
            target = self._motion_target(f, p, r, posture, previous, older, old_target, older_target,
                                         tick, reach, terrain_ids, root_cap=trace["cap"][:, j])
            result = self.solver.solve_batch(previous, target, previous, older, tick, valid_input,
                                             previous_sole=previous_frame.foot_position,
                                             previous_contacts=previous_frame.contacts)
            with torch.profiler.record_function("terrain.swept"):
                swept = self._swept(previous, result.q, terrain_ids)
            good = valid_input & result.success & swept
            failure = torch.where(reach, TerrainFailure.IK,
                                  torch.where(trace["horizontal"][:, j] & ~trace["qp_ok"],
                                              TerrainFailure.ROOT_HEIGHT, TerrainFailure.ROOT_GEOMETRY))
            failure = torch.where(foot_issue != 0, foot_issue, failure)
            failure = torch.where(result.success & ~swept, TerrainFailure.SWEPT_COLLISION, failure)
            bad = requested & ~good
            self.motion_failure[ids] = torch.where(bad, failure, self.motion_failure[ids])
            self.failure_tick[ids] = torch.where(bad, tick, self.failure_tick[ids])
            self.failure_version[ids] = torch.where(bad, ring.revision[ids], self.failure_version[ids])
            self.failure_detail[ids] = torch.where(bad, result.failure, self.failure_detail[ids])
            alive = alive & ~bad
            frame = self._frame(result, f, course.command[rows[:, 0], offset], previous)
            anchor = Anchors(*(x[rows[:, 0], offset] for x in course.anchors))
            support = _SupportHistory(course.stance_since[rows[:, 0], offset], course.landing_goal[rows[:, 0], offset])
            sinks = ((ring, frame), (self.feet_history, f), (self.anchors, anchor),
                     (self.support_history, support),
                     (self.trajectory, _History(result.q, p, r, posture)))
            # 只写通过逐帧检查的连续前缀，失败环境保留此前版本。
            valid_rows = good.nonzero(as_tuple=True)[0]
            env, t = ids[valid_rows], tick[valid_rows]
            for sink, value in sinks:
                sink.write(env, t, type(value)(*(x[valid_rows] for x in value)))
            ring.tail[ids] += good
            if self.debug is not None:
                self.debug(ids, tick, good, frame, f, plan.position[:, j], trace["nominal"][:, j],
                           trace["flat_nominal"][:, j],
                           result.solver_level, result.ground_z)
            older, previous = choose(good, previous, older), choose(good, result.q, previous)
            older_target, old_target = choose(good, old_target, older_target), choose(good, posture, old_target)
            previous_frame = type(frame)(*(choose(good, a, b) for a, b in zip(frame, previous_frame, strict=True)))

    def _swept(self, previous, current, terrain_ids):
        # 全身构型在相邻 50 Hz 节点间检查四分之一、半步及四分之三个位置。
        samples = previous[:, None]+self.sweep_fractions*(current-previous)[:, None]
        pose = self.fk.configuration(samples.flatten(0, 1))
        ground, depth = self.terrain_geometry.clearance(pose, terrain_ids.repeat_interleave(3))
        return ((ground.amin(-1) >= -.001) & (depth <= self.terrain_geometry.depth_tolerance)).reshape(-1, 3).all(-1)
