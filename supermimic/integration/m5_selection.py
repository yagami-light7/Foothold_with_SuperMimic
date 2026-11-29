"""按任务结果、工程门槛和无量纲惩罚给冻结策略排序。"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from statistics import mean


def _number(value):
    return isinstance(value, Real) and isfinite(value)


@dataclass(frozen=True)
class Metric:
    name: str
    path: str
    scale: float
    worst_side: bool = False

    def measure(self, nominal):
        samples = []
        for row in nominal.values():
            value = row['observed'] if 'observed' in row else {}
            for key in self.path.split('.'):
                value = value.get(key) if isinstance(value, dict) else None
            sides = value if isinstance(value, (list, tuple)) else (value,)
            if not sides or not all(_number(side) for side in sides):
                return None
            samples.append(sides)
        if len({len(sides) for sides in samples}) != 1:
            return None
        # 左右先各自对片段等权平均，再取双侧均值或较差侧。
        by_side = [mean(sides) for sides in zip(*samples, strict=True)]
        return float(max(by_side) if self.worst_side else mean(by_side))


# 每项除以同单位的工程目标，各类别内部等权。
CONTACT = (
    Metric('omega', 'stance.support.omega.rms', .20),
    Metric('segment_slide', 'stance.support.segment_mean.distance_mm', 15.),
    Metric('loaded_speed', 'stance.support.speed.rms', .030),
    Metric('stance_yaw', 'stance.planned_stance.yaw_rms_deg', 5.),
    Metric('foot_so3', 'stance.all.so3_rms_deg', 6.),
    Metric('foot_rmse', 'foot_position_rmse_m', .010),
    Metric('root_tilt', 'posture.all.tilt_rms_deg', 2.),
    Metric('root_xy', 'root_xy_rmse_m', .050),
)
SMOOTH_SAFETY = (
    Metric('arm_hf', 'arm_hf_power', .10),
    Metric('upper_acc', 'upper_smoothness.after_startup.acceleration_rms_rad_s2', 30.),
    Metric('upper_jerk', 'upper_smoothness.after_startup.jerk_rms_rad_s3', 2000.),
    Metric('over_limit', 'control.angle_over_limit_frame_ratio', .10),
    Metric('clamp', 'control.clamp_ratio', .01),
)
M53_POSE = (
    Metric('elbow_mean', 'keypoints.elbow.local_rmse_m', .030),
    Metric('elbow_max', 'keypoints.elbow.local_rmse_m', .030, worst_side=True),
    Metric('hand_mean', 'keypoints.hand.local_rmse_m', .045),
    Metric('upper_arm', 'posture.all.upper_arm_world_deg_rms', 10.),
    Metric('forearm', 'posture.all.forearm_world_deg_rms', 15.),
)
LOAD = Metric('load', 'stance.plan_load_fraction', .97)
HANDS = M53_POSE[2]
ROOT_Z = Metric('root_z', 'body.root_z_rmse_m', .020)
ROOT_HEADING = Metric('root_heading', 'body.root_heading_rmse_deg', 5.)
CONTACT_LIMITS = ('omega', 'stance_yaw', 'foot_so3', 'foot_rmse')
BODY_LIMITS = ('root_tilt', 'root_z', 'root_heading', 'upper_acc', 'upper_jerk')

# 顺序为接触、平滑与安全、阶段姿态。
CONTACT_STABILITY = (.70, .25, .05)
POSE_BALANCED = (.40, .25, .35)
SELECT_WEIGHTS = (.55, .25, .20)


def _rates(cases, field):
    rates = []
    for row in cases.values():
        attempts, count = row.get('attempts'), row.get(field)
        if not (_number(attempts) and _number(count) and attempts > 0 and 0 <= count <= attempts):
            return None, None
        rates.append(count / attempts)
    return (mean(rates), min(rates)) if rates else (None, None)


@dataclass(frozen=True)
class SelectionScore:
    outcomes: tuple
    accepted_contact: bool
    accepted_body: bool
    kept_hands: bool
    metrics: dict
    scores: dict
    weights: tuple
    total: float | None

    @property
    def order(self):
        outcomes = tuple(value if value is not None else -float('inf') for value in self.outcomes)
        quality = -self.total if self.total is not None else -float('inf')
        return (*outcomes, self.accepted_contact, self.accepted_body, self.kept_hands, quality)


def score(nominal, perturb=None, *, weights=SELECT_WEIGHTS, pose_terms=M53_POSE, hand_baseline=None,
          contact_terms=CONTACT):
    """返回正常片段的质量评分和可用于 max 的排序键，偏差试次参与完整率与存活排序。"""
    if len(weights) != 3 or any(not _number(w) or w < 0 for w in weights):
        raise ValueError('需要三个有限的非负类别权重')
    if not pose_terms:
        weights = (*weights[:2], 0.)
    weight_sum = sum(weights)
    if not weight_sum:
        raise ValueError('至少一个启用类别的权重须大于零')
    weights = tuple(w / weight_sum for w in weights)
    axes = dict(contact=contact_terms, smooth_safety=SMOOTH_SAFETY, pose=pose_terms)
    metrics = {}

    def measure(term):
        if term not in metrics:
            if not _number(term.scale) or term.scale <= 0:
                raise ValueError(f'{term.name} 的目标尺度须为有限正数')
            value = term.measure(nominal)
            metrics[term] = dict(value=value, scale=term.scale, penalty=value / term.scale if value is not None else None)
        return metrics[term]['penalty']

    scores = {}
    for (name, terms), weight in zip(axes.items(), weights, strict=True):
        penalties = [measure(term) for term in terms] if weight else []
        scores[name] = mean(penalties) if penalties and None not in penalties else None

    # 承重比例只参与硬门槛。为零权重类别仍检查相关的工程门槛。
    limits = {term.name: measure(term) for term in (*contact_terms, *SMOOTH_SAFETY, ROOT_Z, ROOT_HEADING)}
    load = measure(LOAD)
    accepted_contact = load is not None and load >= 1. and all(
        limits[name] is not None and limits[name] <= 1. for name in CONTACT_LIMITS)
    accepted_body = all(limits[name] is not None and limits[name] <= 1. for name in BODY_LIMITS)
    kept_hands = True
    if weights[2] and hand_baseline is not None:
        measure(HANDS)
        hand = metrics[HANDS]['value']
        kept_hands = hand is not None and hand <= hand_baseline

    active = [(weight, value) for weight, value in zip(weights, scores.values(), strict=True) if weight]
    total = sum(weight * value for weight, value in active) if all(value is not None for _, value in active) else None
    cohorts = (nominal,) if perturb is None else (nominal, perturb)
    outcomes = tuple(value for field in ('complete', 'survives') for cases in cohorts for value in _rates(cases, field))
    return SelectionScore(outcomes, accepted_contact, accepted_body, kept_hands,
                          {term.name: values for term, values in metrics.items()}, scores, weights, total)


def eligible_iterations(milestones, last, *, expected_attempts, complete_rate=1.):
    """纳入正常片段齐备且均达门槛的每个里程碑，并保留末轮。"""
    if not expected_attempts or not 0 < complete_rate <= 1.:
        raise ValueError('需要完整的正常试次配置和有效的完整率门槛')
    eligible = {last}
    for iteration, record in milestones.items():
        nominal = record.get('nominal', {})
        if nominal.keys() != expected_attempts.keys():
            continue
        if any(nominal[name].get('attempts') != count for name, count in expected_attempts.items()):
            continue
        _, worst = _rates(nominal, 'complete')
        if worst is not None and worst >= complete_rate:
            eligible.add(int(iteration))
    return sorted(eligible)
