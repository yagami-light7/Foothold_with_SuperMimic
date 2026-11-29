"""M5.3 双肘关节中心跟踪及 C1000 权重继承。"""

from dataclasses import dataclass

import torch

from ..motion_reference import EpisodeAnchor
from ..roban import assert_checkpoint
from ..rotations import axis_angle_to_mat
from .m411_hand import HAND_SIDES, hand_position_huber, torso_local_points
from .m52_orientation import ELBOWS, SHOULDERS
from .m52_task import OUTPUT as M52_OUTPUT, REPO, RootTiltMDP, RootTiltRewardConfig, TiltTrainingStats
from .m52_task import TRANSFER as M52_TRANSFER


OUTPUT = REPO/'outputs/m5_3'
SOURCE = M52_OUTPUT/'c_replace_upright/checkpoints/iter_1000.pt'
GROUPS = {'a': 'a_baseline', 'b': 'b_elbow_position'}
CONFIGS = {group: REPO/f'configs/roban/m5/m5_3_{group}.json' for group in GROUPS}
TERM = 'elbow_position'
REWARD_KEYS = (TERM, TERM+'_tolerance', TERM+'_sigma')
COMPARISON_TERMS = ('hand_huber', 'shoulder_huber', 'elbow_huber', 'root_tilt', 'root_xy',
                    'foot_position', 'stance_yaw_huber', 'stance_angular_slip', 'upper_action_smoothness', 'bootstrap')
GRAD_PAIRS = tuple((TERM, name) for name in COMPARISON_TERMS)
TRANSFER = 'm53_m52_c1000_all_models'


class ArmKeypoints:
    def __init__(self, kin):
        def setup(names):
            tracked = torch.tensor([kin.tracked_names.index(name) for name in names], device=kin.axes.device)
            offsets = kin.anchors[[kin.body_names.index(name) for name in names]]
            # 当前模型的锚点与 Link 原点重合。若模型含非零锚点，按本体完整旋转应用偏置。
            return tracked, offsets if bool(offsets.ne(0.).any()) else None

        self._elbows = setup(ELBOWS)
        self._shoulders = setup(SHOULDERS)
        end = [kin.body_names.index(name) for name in ELBOWS]
        self.end = kin.off_p[end] + (kin.off_R[end] @ kin.anchors[end, :, None]).squeeze(-1)
        branches = []
        upstream = [kin.parent[i] for i in end]
        while kin.parent[upstream[0]] != -1:
            joints = [kin.joint_idx[i] for i in upstream]
            if min(joints) < 0:
                raise ValueError('Roban 肩链关节与编译模型不符')
            branches.append((joints, kin.off_p[upstream], kin.off_R[upstream], kin.axes[upstream],
                             kin.anchors[upstream], kin.q_ref[upstream]))
            upstream = [kin.parent[i] for i in upstream]
        self.branches = tuple(reversed(branches))

    @staticmethod
    def _world(positions, rotations, point):
        indices, offsets = point
        centers = positions.index_select(-2, indices)
        if offsets is not None:
            centers = centers + (rotations.index_select(-3, indices) @ offsets[..., None]).squeeze(-1)
        return centers

    def elbows(self, positions, rotations):
        return self._world(positions, rotations, self._elbows)

    def shoulders(self, positions, rotations):
        return self._world(positions, rotations, self._shoulders)

    def from_joints(self, q):
        # 旧版在线记录仅包含参考 q。只展开双肩链，肘锚点不依赖肘关节自身旋转。
        origin = q.new_zeros((*q.shape[:-1], 2, 3))
        rotation = torch.eye(3, device=q.device, dtype=q.dtype)
        for joints, offset, rest, axis, anchor, reference in self.branches:
            origin = origin + (rotation @ offset[..., None]).squeeze(-1)
            before = rotation @ rest
            turn = axis_angle_to_mat(axis, q[..., joints]-reference)
            displacement = anchor - (turn @ anchor[..., None]).squeeze(-1)
            origin = origin + (before @ displacement[..., None]).squeeze(-1)
            rotation = before @ turn
        return origin + (rotation @ self.end[..., None]).squeeze(-1)


@dataclass(frozen=True)
class ElbowRewardConfig(RootTiltRewardConfig):
    elbow_position: float = 0.
    elbow_position_tolerance: float = .020
    elbow_position_sigma: float = .050


class ElbowTrackingMDP(RootTiltMDP):
    reward_config_type = ElbowRewardConfig
    elbow_position_terms = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm_keypoints = ArmKeypoints(self.kin)
        with torch.no_grad():
            self.elbow_reference = torso_local_points(
                self.motion.root_p, self.motion.root_R, self.arm_keypoints.elbows(self.motion.body_p, self.motion.body_R))

    def contract(self):
        return super().contract() | {'mode': 'roban_m53_multiclip'}

    def elbow_position_reward(self, position, rotation, body_p, body_R, reference, frames, command):
        actual = torso_local_points(position, rotation, self.arm_keypoints.elbows(body_p, body_R))
        if 'elbow_local' in reference:
            target = reference['elbow_local'][:, 0]
        elif command is None or isinstance(command, EpisodeAnchor):
            target = self.elbow_reference[frames.clamp(max=self.motion.num_frames - 1)]
        else:
            target = self.arm_keypoints.from_joints(reference['q'][:, 0])
        value, distance, _ = hand_position_huber(actual-target, reference['quality'][:, 0],
                                                 self.cfg.elbow_position_tolerance, self.cfg.elbow_position_sigma)
        return value, distance


def expected_config(parent, group):
    reward = dict(parent['roban_reward_config'], elbow_position=.10 if group == 'b' else 0.,
                  elbow_position_tolerance=.020, elbow_position_sigma=.050)
    return dict(parent, m53_group=group, roban_reward_config=reward)


def initialize_m52(models, mdp, goals, physics, policy, imagination):
    ck = torch.load(SOURCE, map_location='cpu', weights_only=False, mmap=True)
    assert_checkpoint(ck)
    mdp.assert_wm_statistics(ck)
    task = RootTiltMDP.contract(mdp)
    task['config'] = {key: value for key, value in task['config'].items() if key not in REWARD_KEYS}
    fields = dict(task_contract=task, physical_contract=physics, policy_contract=policy,
                  imagination_contract=imagination, goal_contract=goals.spec.contract(), data_contract=mdp.motion.validation)
    if (ck['iteration'] != 1000 or ck['args']['m52_group'] != 'c'
            or ck['transfer_report']['strategy'] != M52_TRANSFER or any(ck.get(key) != value for key, value in fields.items())):
        raise ValueError('M5.3 需要任务、物理、参考及网络契约匹配的 M5.2-C1000')
    for name, model in models.items():
        model.load_state_dict(ck[name], strict=True)
    return dict(strategy=TRANSFER, source_path=str(SOURCE.relative_to(REPO)), source_iteration=ck['iteration'],
                source_sim_steps=ck['sim_steps'], source_total_wall_seconds=ck['wall_time'])


class ElbowTrainingStats(TiltTrainingStats):
    def __init__(self, motion):
        super().__init__(motion)
        self.elbow_columns = tuple(f'{clip}/{name}' for clip in motion.names for name in
                                   ('elbow_position_contribution', 'elbow_left_rmse_m', 'elbow_right_rmse_m'))
        self.elbow_sums = motion.q.new_zeros((len(motion.names), 4), dtype=torch.float64)

    def record(self, out):
        super().record(out)
        terms = out['terms']
        values = torch.stack((torch.ones_like(out['r']), terms['elbow_position_contribution'],
                              *(terms[f'elbow_{side}_error_sq'] for side in HAND_SIDES)), -1)
        if 'valid' in out:
            values = values.masked_fill(~out['valid'][:, None], 0.)
        self.elbow_sums.index_add_(0, self.motion.clip_id[out['f']], values.double())

    def read(self, buffer, env):
        row = super().read(buffer, env)
        averages = self.elbow_sums[:, 1:] / self.elbow_sums[:, :1].clamp_min(1.)
        averages[:, 1:].sqrt_()
        row.update(zip(self.elbow_columns, averages.flatten().tolist(), strict=True))
        self.elbow_sums.zero_()
        return row
