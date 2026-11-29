"""独立试次与在线复评的上肢位置、方向、摆幅和平滑性指标。"""

import math

import torch

from ..motion import CONTROL_DT
from ..roban import JOINT_NAMES
from .m411_hand import torso_local_points
from .m48_evaluation import power_ratio
from .m51_foot import rotation_error
from .m52_audit import phases
from .m52_orientation import correlation, keypoints, posture_metrics, python, rms, trace_states
from .m53_task import ArmKeypoints


ARMS = [[JOINT_NAMES.index(f'zarm_{side}{index}_joint') for index in range(1, 5)] for side in 'lr']
UPPER = [JOINT_NAMES.index('waist_yaw_joint'), *ARMS[0], *ARMS[1]]


def local_points(pose, point):
    return torso_local_points(pose['torso_p'], pose['torso_R'], pose[point])


def point_metrics(actual, reference):
    error = actual-reference
    distance = error.norm(dim=-1)
    af, rf = actual[..., 0], reference[..., 0]
    amplitude = lambda x: torch.quantile(x, .95, dim=0)-torch.quantile(x, .05, dim=0)
    # 左右向外的方向相反，外展用统一的“离开身体中线”为正。
    outside = actual.new_tensor([1., -1.])
    return dict(local_rmse_m=python(rms(distance)), local_xyz_rmse_m=python(rms(error)),
                local_xyz_bias_m=python(error.mean(0)), distance_p95_m=python(torch.quantile(distance, .95, dim=0)),
                distance_max_m=python(distance.amax(0)), actual_range90_m=python(amplitude(actual)),
                reference_range90_m=python(amplitude(reference)), swing_phase=correlation(af, rf),
                lateral_outward_mean_m=python(actual[..., 1].mean(0)*outside),
                lateral_outward_reference_m=python(reference[..., 1].mean(0)*outside))


@torch.no_grad()
def arm_metrics(state, ref, points):
    actual, target = points
    values = {}
    after_startup = round(.20/CONTROL_DT)
    for key in ('elbow', 'hand'):
        local = local_points(actual, key)
        goal = local_points(target, key)
        values[key] = point_metrics(local, goal)
        if len(local) >= after_startup+4:
            values[key]['hf_rms_m'] = [math.sqrt(3.*power_ratio(x.cpu().numpy())[0])
                                       for x in local[after_startup:].unbind(1)]
    values['hand']['local_orientation_rmse_deg'] = python(rms(rotation_error(
        actual['torso_R'].mT[:, None]@actual['hand_R'], target['torso_R'].mT[:, None]@target['hand_R']).rad2deg()))
    q_error = (state[4]-ref[4])[:, ARMS]
    values['joint_rmse_rad'] = python(rms(q_error))
    values['joint_signed_bias_rad'] = python(q_error.mean(0))
    return values


def keypoint_metrics(state, ref, kin, arm, *, segments=None):
    poses = tuple(keypoints(x, kin, arm) for x in (state, ref))
    return dict(posture=posture_metrics(state, ref, kin, points=poses, segments=segments),
                keypoints=arm_metrics(state, ref, poses))


def measure_keypoints(trace, row, mdp, *, diagnose=True):
    state, ref = trace_states(trace, mdp.motion)
    arm = getattr(mdp, 'arm_keypoints', None)
    if arm is None:
        arm = ArmKeypoints(mdp.kin)
    return keypoint_metrics(state, ref, mdp.kin, arm, segments=phases(mdp.motion, len(state[0]), state[0].device))
