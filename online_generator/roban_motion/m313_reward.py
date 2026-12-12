"""共享同次状态 FK，复用 SuperMimic 已冻结的奖励和目标公式。"""

from __future__ import annotations

from copy import copy

import torch

from .m313_reference import ACTOR_FIELDS, CRITIC_FIELDS, REWARD_FIELDS


class LayeredKinematics:
    """根据原 MJCF 的深度同时计算多个刚体，保持矩阵 FK 及其 Autograd。"""

    def __init__(self, kin):
        if kin.parent[0] != -1 or kin.joint_idx[0] != -2 or any(p < 0 for p in kin.parent[1:]):
            raise ValueError("分层 FK 要求原 Roban 的单一浮动根")
        self.kin = kin
        depths = [0]
        for parent in kin.parent[1:]:
            depths.append(depths[parent]+1)
        order = [0]
        self.levels = []
        index = lambda values: torch.tensor(values, device=kin.axes.device, dtype=torch.long)
        for depth in range(1, max(depths)+1):
            children = [i for i, d in enumerate(depths) if d == depth]
            c = index(children)
            previous = index([order.index(kin.parent[i]) for i in children])
            motor = index([kin.joint_idx[i] if kin.joint_idx[i] >= 0 else 21 for i in children])
            self.levels.append((previous, motor, kin.off_p[c], kin.off_R[c], kin.axes[c],
                                kin.anchors[c], kin.q_ref[c]))
            order.extend(children)
        self.body_order = index([order.index(i) for i in range(len(order))])
        self.tracked_order = index([order.index(i) for i in kin.tracked_idx])

    def __getattr__(self, key):
        return getattr(self.kin, key)

    def forward(self, p, R, v, w, q, qd, all_bodies=False):
        from supermimic.rotations import axis_angle_to_mat

        if q.shape[-1] != 21 or q.shape != qd.shape:
            raise ValueError("状态必须按 Roban 21 关节规范顺序")
        P, rotations, V, W = p.unsqueeze(-2), R.unsqueeze(-3), v.unsqueeze(-2), w.unsqueeze(-2)
        angles = torch.cat((q, torch.zeros_like(q[..., :1])), -1)
        speed = torch.cat((qd, torch.zeros_like(qd[..., :1])), -1)
        for parent, joints, offset, rest, axis, anchor, reference in self.levels:
            Rp, pp, vp, wp = (rotations.index_select(-3, parent), P.index_select(-2, parent),
                              V.index_select(-2, parent), W.index_select(-2, parent))
            base = Rp @ rest
            position = pp + (Rp @ offset[..., None]).squeeze(-1)
            turn = axis_angle_to_mat(axis, angles[..., joints]-reference)
            rotation = base @ turn
            shift = anchor-(turn @ anchor[..., None]).squeeze(-1)
            position = position+(base @ shift[..., None]).squeeze(-1)
            omega = (base @ axis[..., None]).squeeze(-1)*speed[..., joints, None]
            angular = wp+omega
            linear = (vp+torch.cross(wp, position-pp, dim=-1)
                      -torch.cross(omega, (rotation @ anchor[..., None]).squeeze(-1), dim=-1))
            P, rotations = torch.cat((P, position), -2), torch.cat((rotations, rotation), -3)
            V, W = torch.cat((V, linear), -2), torch.cat((W, angular), -2)
        order = self.body_order if all_bodies else self.tracked_order
        return (P.index_select(-2, order), rotations.index_select(-3, order),
                V.index_select(-2, order), W.index_select(-2, order))


class ActualFK:
    """缓存在单次奖励调用有效，保留实际状态或 WM 状态上的计算图。"""

    def __init__(self, kin, shared=True):
        self.kin, self.shared = kin, shared
        self.state, self.results = None, None

    def __getattr__(self, key):
        return getattr(self.kin, key)

    def forward(self, *state, all_bodies=False):
        if (not all_bodies and self.shared and self.state is not None
                and all(a is b for a, b in zip(self.state, state, strict=True))):
            return self.results
        with torch.profiler.record_function("m313.actual_fk"):
            positions = self.kin.forward(*state, all_bodies=all_bodies)
        if self.shared and not all_bodies:
            self.state, self.results = state, positions
        return positions


class GoalQuery:
    def __init__(self, ticket, fields):
        self.ticket, self.fields = ticket, fields

    def indices(self, f, frames, dt):
        return self.ticket.indices(f, frames, dt)

    def sample(self, ticks, ticket):
        return ticket.sample(ticks, self.fields)


class MotionBridge:
    def __init__(self, original, kin):
        self.original, self.kin = original, kin
        # 同一批可能包含连续在线 Episode，实际末帧由每行票据给出。
        self.num_frames = 2**31-1

    def __getattr__(self, key):
        return getattr(self.original, key)

    def feet(self, state):
        from supermimic.motion_reference import MotionReferenceProvider

        return MotionReferenceProvider.feet(self, state)

    def body_goal(self, state, f, ticket, frames, dt):
        from supermimic.motion_reference import MotionReferenceProvider

        return MotionReferenceProvider.body_goal(GoalQuery(ticket, CRITIC_FIELDS), state, f, ticket, frames, dt)


class _Rows:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, _):
        return self.value


def make_task(original, *, shared=True, layered=True, terrain=None):
    """保持现有 Task 类型的奖励权重、相位门控、动作和 Critic 契约。"""
    from supermimic.roban_task import RobanFootMDP

    class Goals(type(original.goals)):
        def goal(self, state, f, ep_step=None, command=None):
            local = copy(self)
            local.motion = GoalQuery(command, ACTOR_FIELDS)
            return super(Goals, local).goal(state, f, ep_step, command)

    class CachedTask(type(original)):
        def _reference(self, f, command):
            return self.reference_sample

        def critic_features(self, S, f, xi, *, command=None, ep_step=None):
            if terrain is None:
                return super().critic_features(S, f, xi, command=command, ep_step=ep_step)
            # Critic 继续使用三维全身参考及 J6000 的输入维数，额外地形特征仅送入 WM。
            local = copy(self)
            local.terrain = None
            return super(CachedTask, local).critic_features(S, f, xi, command=command, ep_step=ep_step)

        def _sole_clearance(self, foot, rotation):
            if terrain is None:
                return super()._sole_clearance(foot, rotation)
            clearance = terrain.clearance(foot, rotation)
            if hasattr(terrain, "flat_rows"):
                return torch.where(terrain.flat_rows(foot.shape[:2],foot.device),
                                   super()._sole_clearance(foot, rotation), clearance)
            return clearance

        def _foot_reward_terms(self, fp, fR, fv, ref, f, command):
            with torch.profiler.record_function("m313.foot_reward"):
                if terrain is None:
                    return RobanFootMDP._foot_reward_terms(self, fp, fR, fv, ref, f, None)
                # 实际与参考足使用同一几何净空。保留原项、权重和触地判据。
                local = copy(self)
                local.terrain = None
                raw, err, valid, contact = RobanFootMDP._foot_reward_terms(local, fp, fR, fv, ref, f, None)
                if hasattr(terrain,"foot_terms"):
                    raw,contact=terrain.foot_terms(raw,contact,fp,fR,ref,self)
                normal = terrain.sample(fp[..., :2]).normal.to(fv)
                tangent = fv-(fv*normal).sum(-1, keepdim=True)*normal
                raw["slip"] = -(ref["contact"][:, 0]*contact*tangent.square().sum(-1)/self.cfg.slip_speed**2).mean(-1)
                return raw, err, valid, contact

        def foot_signals(self, rotation, angular, reference, frames, anchor, soft_contact):
            from supermimic.integration.m51_foot import stance_signals

            ref_w = reference["foot_w"][:, 0]
            signals = stance_signals(rotation, angular, reference, ref_w, self.foot_axis, soft_contact)
            if terrain is None:
                return signals
            from dataclasses import replace

            normal = terrain.sample(reference["stance_p"][:, 0, :, :2]).normal.to(angular)
            return replace(signals, omega_error=((angular-ref_w)*normal).sum(-1))

        def reward(self, S, f, a, a_prev, terms=False, *, command=None, ep_step=None, a_prev2=None, pd_target=None, fk_results=None):
            local = copy(self)
            local.kin = ActualFK(self.kin, shared=shared)
            # 仅在本次调用中复用同一组状态的带梯度刚体结果，不跨批次持有计算图。
            if fk_results is not None:
                local.kin.state, local.kin.results = S, fk_results
            local.motion = MotionBridge(self.motion.original, local.kin)
            ref = command.sample(f[:, None], REWARD_FIELDS)
            local.reference_sample = ref
            local.swing_envelope = _Rows(ref["swing_envelope"][:, 0])
            local.landing_window = _Rows(ref["landing_window"][:, 0])
            local.landing_contact_blend = _Rows(ref["landing_mix"][:, 0])
            local.landing_foot_target = _Rows(ref["landing_goal"][:, 0])
            if self.hand_reference is not None:
                local.hand_reference = _Rows(ref["hand"][:, 0])
            result=super(CachedTask, local).reward(S, f, a, a_prev, terms, command=command,
                                                  ep_step=ep_step, a_prev2=a_prev2, pd_target=pd_target)
            if not hasattr(terrain,"collision_delta"):
                return result
            bp,bR,*_=local.kin.forward(*S)
            centers=bp[:,self.collision_ids]+(bR[:,self.collision_ids]@self.collision_offsets[...,None]).squeeze(-1)
            delta=terrain.collision_delta(centers,self.collision_radii)
            contribution=delta*(self.cfg.collision*.02)
            if hasattr(terrain, "contact_reward"):
                foot, rotation, _ = local.motion.feet(S)
                raw, weighted = terrain.contact_reward(foot, rotation, ref)
                correction = sum(weighted.values())
                if terms:
                    reward, details = result
                    details.update(raw)
                    details.update({key + "_contribution": value for key, value in weighted.items()})
                    details["m75_reward"] = reward + contribution
                    details["m76_reward_delta"] = correction
                contribution = contribution + correction
            if terms:
                reward,details=result
                details["collision"]=details["collision"]+delta
                details["collision_contribution"]=details["collision_contribution"]+delta*(self.cfg.collision*.02)
                return reward+contribution,details
            return result+contribution

    if not original.cfg.swing_aware:
        raise ValueError("该适配器保留原 M4.11/M5 摆动与触地奖励接口")
    task = CachedTask.__new__(CachedTask)
    task.__dict__.update(original.__dict__)
    if terrain is not None:
        task.terrain = terrain
    task.kin = LayeredKinematics(original.kin) if layered else original.kin
    task.motion = MotionBridge(original.motion, task.kin)
    goal = Goals.__new__(Goals)
    goal.__dict__.update(original.goals.__dict__)
    task.goals = goal
    return task
