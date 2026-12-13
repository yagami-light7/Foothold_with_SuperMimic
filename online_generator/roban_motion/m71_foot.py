"""三维摆脚、全脚碰撞体净空及接触时间轴。"""

from enum import IntEnum
from typing import NamedTuple

import torch

from .m311_kinematics import choose, qexp, qinv, qlog, qmul, yaw
from .m311_planning import FootNode, smooth
from .m311_solver import DT


class TerrainFailure(IntEnum):
    OK = 0
    INITIAL_SUPPORT = 1
    FOOTHOLD = 2
    SWING_CLEARANCE = 3
    ROOT_GEOMETRY = 4
    ROOT_HEIGHT = 5
    IK = 6
    SWEPT_COLLISION = 7


class Anchors(NamedTuple):
    position: torch.Tensor
    orientation: torch.Tensor


class FootCourse(NamedTuple):
    foot: FootNode
    anchors: Anchors
    issue: torch.Tensor
    command: torch.Tensor
    stance_since: torch.Tensor
    landing_goal: torch.Tensor


def _bump(u):
    return 64*u.pow(3)*(1-u).pow(3)


def _envelope(u, mode):
    # 先沿用原抬升形状；跨度大时在摆动两端用五次项升降，中间保持抬升。
    plateau = smooth(u/.23)*smooth((1-u)/.23)
    return torch.where(mode, plateau, _bump(u))


def swing_pose(origin, goal, u, height, extra, plateau):
    s = smooth(u)
    position = origin.position+(goal.position-origin.position)*s[..., None]
    position[..., 2] += height*_bump(u)+extra*_envelope(u, plateau)
    # 与原 BatchedGait 相同的世界切向 SO(3) 插值。
    q_start, q_end = torch.broadcast_tensors(origin.orientation, goal.orientation)
    angle = qlog(qmul(q_end, qinv(q_start)))
    rotation = qexp(angle*s[..., None])
    quat = qmul(rotation, q_start.expand_as(rotation))
    position = torch.where((u == 0)[..., None], origin.position,
                           torch.where((u == 1)[..., None], goal.position, position))
    same = (goal.orientation*origin.orientation).sum(-1, keepdim=True) >= 0.
    final_q = torch.where(same, goal.orientation, -goal.orientation)
    quat = torch.where((u == 0)[..., None], origin.orientation,
                       torch.where((u == 1)[..., None], final_q, quat))
    return Anchors(position, quat)


def swing_clearance(geometry, origin, goal, sides, terrain_ids, height, *, max_extra=.10):
    """用实际足碰撞体反推出两种 C² 基函数的最小全程抬升。"""
    if not len(sides):
        return sides.to(origin.position.dtype), sides.bool(), sides.bool()
    fractions = torch.linspace(0., 1., 161, device=sides.device, dtype=origin.position.dtype)
    u = fractions[None, :].expand(len(sides), -1)
    start = Anchors(origin.position[:, None], origin.orientation[:, None])
    end = Anchors(goal.position[:, None], goal.orientation[:, None])
    base = swing_pose(start, end, u, height, 0., torch.zeros_like(u, dtype=torch.bool))
    # 起终点保留原几何间隙，摆动中央要求至少 12 mm。
    margin = .0025+.0095*smooth(torch.minimum(fractions, 1-fractions)/.20)
    p, q = base.position.flatten(0, 1), base.orientation.flatten(0, 1)
    side = sides[:, None].expand_as(u).reshape(-1)
    ids = terrain_ids[:, None].expand_as(u).reshape(-1)
    gaps = torch.cat([geometry.feet_clearance(*values) for values in zip(
        *(x.split(4096) for x in (p, q, side, ids)), strict=True)]).reshape_as(u)
    need = (margin-gaps).clamp_min(0.)
    need[:, [0, -1]] = 0.
    ordinary = (need/_bump(u).clamp_min(1e-12)).amax(-1)
    wide = (need/_envelope(u, torch.ones_like(u, dtype=torch.bool)).clamp_min(1e-12)).amax(-1)
    plateau = ordinary > max_extra
    extra = torch.where(plateau, wide, ordinary)
    valid = extra.isfinite() & (extra <= max_extra) & (gaps[:, [0, -1]] >= -.001).all(-1)
    return torch.where(valid, extra, 0.), plateau, valid


def forecast_tail(gait, cursor, command, toes, count, *, state_only=False):
    extra = []
    for _ in range(count):
        cursor = (gait.advance_state(cursor, command, toes)[0] if state_only
                  else gait.advance(cursor, command, toes)[0])
        extra.append(cursor)
    return type(cursor)(*(torch.stack(x, dim=1) for x in zip(*extra, strict=True)))


def planning_gait(generator, ids):
    """读足步环并生成根部规划的前瞻段，暂不查询地形和外部足步。"""
    g, ring = generator, generator.ring
    offsets = torch.arange(g.future+1, device=ids.device)
    ticks = ring.head[ids, None]+offsets
    state = g.gait_history.read(ids, ticks)
    version = g.preview_versions[ids[:, None], ticks.remainder(ring.capacity)]
    cursor = type(state)(*(x[:, -1] for x in state))
    count = g.root.height_look+g.root.look
    cached = getattr(g, "forecast_graph", None)
    extra = (forecast_tail(g.gait, cursor, g.planned[ids], g.toes[ids], count) if cached is None
             else cached(cursor, g.planned[ids], g.toes[ids]))
    state = type(state)(*(torch.cat((x, y), 1) for x, y in zip(state, extra, strict=True)))
    ticks = state.tick
    version = torch.cat((version, ring.revision[ids, None].expand(-1, count)), 1)
    recent = torch.cat((state.completed[:, :1], state.completed[:, :-1]), 1)
    flat = type(state)(*(x.flatten(0, 1) for x in state))
    landed = state.completed != recent
    legacy = g.gait.observe(flat, landed.reshape(-1), (state.completed-1).remainder(2).reshape(-1))
    legacy = FootNode(*(x.reshape(*ticks.shape, *x.shape[1:]) for x in legacy))
    return state, version, legacy


def planning_window(generator, ids):
    """从 M7.0 足步环读 86 帧，再预测不可发布的 Root 前瞻工作段。"""
    state, version, legacy = planning_gait(generator, ids)
    with torch.profiler.record_function("terrain.foothold"):
        window = generator._preview_window(ids, state.tick, state, version, torch.ones_like(state.tick, dtype=torch.bool))
    return window, legacy, state.command


def foot_course(g, ids, window, legacy, current_anchors, current_foot, current_since, legacy_command):
    ticks = window.tick
    step = window.foothold.step
    present = window.present
    different = ((step.liftoff[:, 1:] != step.liftoff[:, :-1]) | ~present[:, :-1])
    event = present & torch.cat((torch.ones_like(present[:, :1]), different), 1)
    b, n = ticks.shape
    slots = torch.arange(1, n+1, device=ticks.device)
    # 以每脚最近触地的目标重建支撑锚，允许外部序列重复同侧摆动。
    update = event[:, None, :] & (step.touchdown[:, None, :] <= ticks[..., None])
    foot = torch.arange(2, device=ticks.device)
    old = (update[..., None] & (step.foot[:, None, :, None] == foot)).long()
    last = (old*slots[None, None, :, None]).amax(-2)
    rows = torch.arange(b, device=ticks.device)[:, None, None]
    at = (last-1).clamp_min(0)
    pos = choose(last > 0, step.position[rows, at], current_anchors.position[:, None].expand(-1, n, -1, -1))
    quat = choose(last > 0, step.orientation[rows, at], current_anchors.orientation[:, None].expand(-1, n, -1, -1))
    anchors = Anchors(pos, quat)
    erow, col = event.nonzero(as_tuple=True)
    side = step.foot[erow, col]
    ep, eq = step.position[erow, col], step.orientation[erow, col]
    # 当前窗内首次出现的活动事件仍用原起脚锚，冻结前缀中的摆脚轨迹可逐值重建。
    start = Anchors(pos[erow, col, side], quat[erow, col, side])
    goal = Anchors(ep, eq)
    env = ids[erow]
    with torch.profiler.record_function("terrain.swing_clearance"):
        memo = getattr(g, "swing_cache", None)
        if memo is None:
            extra, plateau, clearance_ok = swing_clearance(g.terrain_geometry, start, goal, side, g.terrain_ids[env],
                                                            g.gait.height)
        else:
            extra, plateau, clearance_ok = memo(g, env, side, step.liftoff[erow, col], step.touchdown[erow, col],
                                               window.version[erow, col], start, goal)
    amplitude = pos.new_zeros((b, n+1))
    profile = torch.zeros_like(amplitude, dtype=torch.bool)
    failure = ticks.new_zeros((b, n+1))
    amplitude[erow, col+1], profile[erow, col+1] = extra, plateau
    failure[erow, col+1] = torch.where(~window.valid[erow, col], TerrainFailure.FOOTHOLD,
                                      torch.where(clearance_ok, TerrainFailure.OK, TerrainFailure.SWING_CLEARANCE))
    index = (event*slots).cummax(-1).values
    r = rows.squeeze(-1)
    local = (ticks-step.liftoff)/(step.touchdown-step.liftoff).clamp_min(1).to(pos.dtype)
    u = torch.where(present, local.clamp(0., 1.), 0.)
    side_mask = step.foot[..., None] == foot
    swing = present[..., None] & side_mask & (ticks > step.liftoff)[..., None]
    moving = swing_pose(anchors, Anchors(step.position[..., None, :], step.orientation[..., None, :]),
                        u[..., None], g.gait.height, amplitude[r, index, None], profile[r, index, None])
    sole = choose(swing, moving.position, pos)
    sole_q = choose(swing, moving.orientation, quat)
    boundary = g.external_after[ids, None]
    external = (boundary >= 0) & (ticks >= boundary)
    # 外部中心从双足中点连续驶向下一对支撑足的中点。偏航跟踪足目标，移除名义趾向。
    follow_pos = choose(present[..., None] & side_mask, step.position[..., None, :].expand_as(pos), pos)
    follow_q = choose(present[..., None] & side_mask, step.orientation[..., None, :].expand_as(quat), quat)
    center_xy = (pos[..., :2]+smooth(u)[..., None, None]*(follow_pos[..., :2]-pos[..., :2])).mean(-2)
    heading = yaw(quat)-g.toes[ids, None]
    delta = yaw(follow_q)-g.toes[ids, None]-heading
    angles = heading+smooth(u)[..., None]*torch.atan2(delta.sin(), delta.cos())
    center_yaw = torch.atan2(angles.sin().mean(-1), angles.cos().mean(-1))
    end = (boundary-ticks[:, :1]).clamp(0, n-1)
    join = legacy.center.gather(1, end[..., None].expand(-1, -1, 3))
    heading0 = torch.where(boundary <= ticks[:, :1], current_foot.center[:, 2:3], join[..., 2])
    turns = torch.diff(center_yaw, dim=1, prepend=heading0)
    center_yaw = heading0+torch.atan2(turns.sin(), turns.cos()).cumsum(-1)
    fade = (1-smooth((ticks-boundary)/15.))*(boundary >= ticks[:, :1])
    xy_correction = join[..., :2]-center_xy.gather(1, end[..., None].expand(-1, -1, 2))
    angle_correction = join[..., 2]-center_yaw.gather(1, end)
    center_xy += fade[..., None]*xy_correction
    center_yaw += fade*torch.atan2(angle_correction.sin(), angle_correction.cos())
    center = choose(external, torch.cat((center_xy, center_yaw[..., None]), -1), legacy.center)
    start_clock = legacy.clock.gather(1, end)
    start_clock = torch.where(boundary <= ticks[:, :1], current_foot.clock[:, None], start_clock)
    exterior_events = event & (step.liftoff >= boundary) & (boundary >= 0)
    elapsed = (ticks[..., None]-step.liftoff[:, None, :])/(step.touchdown-step.liftoff).clamp_min(1).to(pos.dtype)[:, None, :]
    total = (smooth(elapsed)*exterior_events[:, None, :]).sum(-1)
    clock_ext = start_clock+torch.pi*(total-total[:, :1])
    clock = torch.where(external, clock_ext, legacy.clock)
    prior_phase = torch.where(external, clock+g.gait.prior.events[2], legacy.prior_phase)
    contact = ~swing
    # 每次触地和下一次离地各使用六帧权重淡入淡出。
    prev_land = step.touchdown[rows, at]
    ramp = torch.where(last > 0, smooth((ticks[..., None]-prev_land)/6.), 1.)
    ramp = torch.where(present[..., None] & side_mask,
                       torch.minimum(ramp, smooth((step.liftoff[..., None]-ticks[..., None])/6.)), ramp)
    weight = torch.where(external[..., None], ramp*contact, legacy.weight*contact)
    progress = torch.where(swing, u[..., None], 0.)
    landed = (event[:, None, :] & (ticks[..., None] == step.touchdown[:, None, :])).any(-1) | (
        legacy.landed & ~external)
    phase = torch.where(external[..., None], (clock[..., None]/(2*torch.pi)+.5*foot).remainder(1.), legacy.phase)
    rate = (clock-clock.roll(1, dims=1))/DT
    rate[:, 0] = 0.
    style = torch.where(external, .45*_bump(u), legacy.style)
    style_rate = (style-style.roll(1, dims=1))/DT
    style_rate[:, 0] = 0.
    course = FootNode(sole, sole_q, contact, progress, weight, center, landed, phase, clock, prior_phase,
                      torch.where(external, rate, legacy.phase_rate), style, style_rate, legacy.reverse & ~external)
    issue = torch.where(present, failure[r, index], 0)
    since = torch.where(last > 0, prev_land, current_since[:, None])
    return FootCourse(course, anchors, issue, torch.where(external[..., None], 0., legacy_command),
                      since, follow_pos)
