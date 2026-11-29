"""用 C1000 已归档轨迹完成 M5.3 的运动学、奖励与短程训练验收。"""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from contextlib import chdir
from dataclasses import fields
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

os.environ['SUPERMIMIC_ROBOT'] = 'roban'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import torch

from supermimic.integration.m411_hand import HAND_BODIES, hand_position_huber, torso_local_points
from supermimic.integration.m410_evaluation import mean_metrics
from supermimic.integration.m50_evaluation import TRACE_FIELDS
from supermimic.integration.m50_reference import MANIFEST, REFERENCE_ROOT, load_clip, read_manifest
from supermimic.integration.m50_task import build_m50_task
from supermimic.integration.m51_audit import bptt_audit, cost_distribution, pre_states, score, wm_predictions
from supermimic.integration.m52_audit import frozen_task, update_audit
from supermimic.integration.m52_orientation import ELBOWS, SHOULDERS, keypoints, posture_metrics, python, rms, trace_states
from supermimic.integration.m52_task import OUTPUT as M52_OUTPUT, RootTiltMDP
from supermimic.integration.m53_metrics import ARMS, UPPER, local_points, measure_keypoints
from supermimic.integration.m53_task import (CONFIGS, OUTPUT, REWARD_KEYS, SOURCE, TERM, ArmKeypoints, ElbowRewardConfig,
                                            ElbowTrackingMDP, expected_config)
from supermimic.kinematics import RobotKinematics
from supermimic.mdp import flatten_state, unflatten_state
from supermimic.motion import CONTROL_DT
from supermimic.networks import Critic, Policy, WorldModel
from supermimic.roban import JOINT_NAMES, ROOT_BODY, XI_DIM, model_contract
from supermimic.rotations import mat_to_quat, so3_exp
from test_m50 import run_smoke
from test_m52 import extra_prediction


ARCHIVE = M52_OUTPUT/'cuda_evaluation.npz'
ELBOW_JOINTS = [JOINT_NAMES[group[-1]] for group in ARMS]
PHASES = {'mixed', 'startup', 'single', 'double', 'touchdown', 'walking'}


def settings(saved, root, group=None):
    cfg = dict(saved['args'], m50_library=str(MANIFEST), m50_reference_root=str(root))
    if group is not None:
        group_config = json.loads(CONFIGS[group].read_text())
        assert group_config == expected_config({key: cfg[key] for key in group_config if key != 'm53_group'}, group)
        cfg.update(group_config)
    return Namespace(**cfg)


def mathematics(device):
    cfg = ElbowRewardConfig(elbow_position=.10)
    distances = torch.tensor([0., .019, .020, .045, .070, .100], device=device, dtype=torch.float64)
    delta = torch.stack((distances, torch.zeros_like(distances), torch.zeros_like(distances)), -1)
    # 单侧有误差，另一侧为零。非单位质量门检查门控与左右均值。
    pair = torch.stack((delta, torch.zeros_like(delta)), dim=1).requires_grad_()
    quality = distances.new_full(distances.shape, .4)
    raw, norm, _ = hand_position_huber(pair, quality, cfg.elbow_position_tolerance, cfg.elbow_position_sigma)
    wanted = distances.new_tensor([0., 0., 0., .125, .5, 1.1]) * (-.4/2)
    torch.testing.assert_close(raw, wanted, rtol=0., atol=1e-14)
    torch.testing.assert_close(norm[:, 0], distances, rtol=0., atol=0.)
    gradient = torch.autograd.grad(raw.sum(), pair)[0]
    assert gradient.isfinite().all() and not gradient[:3].abs().any()
    assert (gradient[3:, 0, 0] < 0.).all() and not gradient[:, 1].abs().any()
    two = torch.tensor([.0699999, .0700001], device=device, dtype=distances.dtype).requires_grad_()
    excess = torch.stack((two, torch.zeros_like(two), torch.zeros_like(two)), -1)
    boundary = hand_position_huber(excess[:, None].expand(-1, 2, -1), torch.ones_like(two), .02, .05)[0]
    seam = torch.autograd.grad(boundary.sum(), two)[0]
    assert (boundary[0]-boundary[1]).abs() < 5e-6 and (seam[0]-seam[1]).abs() < 5e-5
    zeros = hand_position_huber(pair, quality*0., .02, .05)[0]
    assert torch.equal(zeros, torch.zeros_like(zeros))
    return dict(passed=True, quality=.4, reward_examples=python(raw*(cfg.elbow_position*CONTROL_DT)))


def fk_samples():
    with np.load(ARCHIVE, allow_pickle=False) as pack:
        return np.concatenate([pack[f'c1000_{name}_s{seed}_state'][::19]
                               for name in ('F1', 'F2', 'F3') for seed in (1001, 1101, 1201)])


@torch.no_grad()
def independent_positions(samples):
    model, mapping = model_contract()
    data = mujoco.MjData(model)
    joints = [row['qposadr'] for row in mapping]
    anchors = [model.joint(name).id for name in ELBOW_JOINTS]
    shoulders = [model.joint(JOINT_NAMES[side[0]]).id for side in ARMS]
    hands = [model.body(name).id for name in HAND_BODIES]
    assert all(model.joint(i).type[0] == mujoco.mjtJoint.mjJNT_HINGE for i in anchors)
    assert all(model.body(int(model.jnt_bodyid[i])).name == name for i, name in zip(anchors, ELBOWS, strict=True))
    assert [model.body(int(model.jnt_bodyid[i])).name for i in shoulders] == list(SHOULDERS)
    values = defaultdict(list)
    for s in samples:
        data.qpos[:7], data.qpos[joints] = s[:7], s[13:13+len(joints)]
        mujoco.mj_forward(model, data)
        values['elbow'].append(data.xanchor[anchors].copy())
        values['shoulder'].append(data.xanchor[shoulders].copy())
        values['hand'].append(data.xpos[hands].copy())
        root = model.body(ROOT_BODY).id
        values['elbow_local'].append((data.xanchor[anchors]-data.xpos[root])@data.xmat[root].reshape(3, 3))
    geometry = dict(names=list(ELBOWS), joints=ELBOW_JOINTS, elbow_offsets_m=model.jnt_pos[anchors].tolist(),
                    shoulder_origins_m=model.body_pos[[model.jnt_bodyid[i] for i in shoulders]].tolist(),
                    shoulder_axes=model.jnt_axis[[model.joint(JOINT_NAMES[i]).id for side in ARMS for i in side[:3]]].tolist(),
                    elbow_offsets_from_upper_arm_m=model.body_pos[[model.jnt_bodyid[i] for i in anchors]].tolist(),
                    elbow_axes=model.jnt_axis[anchors].tolist(), hand_offsets_m=model.body_pos[hands].tolist())
    return {k: np.stack(v) for k, v in values.items()}, geometry


@torch.no_grad()
def fk_parity(device, samples, expected):
    kin = RobotKinematics(device)
    arm = ArmKeypoints(kin)
    state = unflatten_state(torch.as_tensor(samples, device=device))
    limit = 5e-4 if device.startswith('cuda') and torch.backends.cuda.matmul.allow_tf32 else 3e-6
    pose = keypoints(state, kin, arm)
    values = {name: pose[name] for name in ('elbow', 'shoulder', 'hand')}
    values['elbow_local'] = local_points(pose, 'elbow')
    values['legacy_q_only'] = arm.from_joints(state[4])
    p, R, v, w, q, qd = state
    turn = so3_exp(R.new_tensor([.31, -.26, .55]))
    shifted = ((turn @ p[..., None]).squeeze(-1)+p.new_tensor([1., -.8, .5]), turn @ R, v, w, q, qd)
    invariant = (local_points(keypoints(shifted, kin, arm), 'elbow')-values['elbow_local']).abs().max()
    errors = {key: float((value-value.new_tensor(expected[key if key in expected else 'elbow_local'])).abs().max())
              for key, value in values.items()}
    errors['rigid_transform'] = float(invariant)
    assert max(errors.values()) <= limit, errors
    flexion = q.clone()
    flexion[:, [indices[-1] for indices in ARMS]] += .30
    flexed = keypoints((p, R, v, w, flexion, qd), kin, arm)
    torch.testing.assert_close(flexed['elbow'], pose['elbow'], rtol=0., atol=0.)
    assert (flexed['hand']-pose['hand']).norm(dim=-1).amin() > .020
    lift = q.clone()
    lift[:, [indices[1] for indices in ARMS]] += q.new_tensor([.15, -.15])
    elbow_change = local_points(keypoints((p, R, v, w, lift, qd), kin, arm), 'elbow')-values['elbow_local']
    assert (elbow_change.norm(dim=-1) > .025).all()
    assert (elbow_change[:, 0, 1] > 0.).all() and (elbow_change[:, 1, 1] < 0.).all()
    return dict(samples=len(samples), max_error_m=errors, tolerance_m=limit)


def jacobians(samples):
    kin = RobotKinematics('cpu', dtype=torch.float64)
    points = ArmKeypoints(kin)
    q = torch.as_tensor(samples[::3, 13:13+len(JOINT_NAMES)], dtype=torch.float64)
    origin = q.new_zeros((1, 3))
    R = torch.eye(3, dtype=q.dtype)[None]

    def arm_positions(angles):
        pose = keypoints((origin, R, origin, origin, angles[None], angles.new_zeros((1, len(JOINT_NAMES)))), kin, points)
        return torch.stack((pose['elbow'][0], pose['hand'][0]))

    jac = torch.vmap(torch.func.jacrev(arm_positions))(q)
    report = {}
    for side, ids in enumerate(ARMS):
        a = jac[:, 0, side][..., ids]
        b = jac[:, 1, side][..., ids]
        together = torch.cat((a, b), dim=1)
        outside = sorted(set(range(len(JOINT_NAMES)))-set(ids))
        assert not jac[:, :, side, :, outside].abs().any()
        assert a[..., 2:].abs().amax() <= 1e-12
        assert (torch.linalg.matrix_rank(a, tol=1e-6) == 2).all()
        rank = torch.linalg.matrix_rank(together, tol=1e-6)
        assert (rank == 4).all()
        report['left' if side == 0 else 'right'] = dict(
            elbow_column_rms_m_per_rad=python(rms(a.norm(dim=1))), hand_column_rms_m_per_rad=python(rms(b.norm(dim=1))),
            combined_sigma_min_m_per_rad=float(torch.linalg.svdvals(together)[:, -1].min()), combined_rank=python(rank.unique()),
            hand_rank=python(torch.linalg.matrix_rank(b, tol=1e-6).unique()))
    return dict(samples=len(q), sides=report)


@torch.no_grad()
def replay_parity(original, a, b, traces):
    old_config = original.cfg.contract()
    for task in (a, b):
        assert {key: v for key, v in task.cfg.contract().items() if key not in REWARD_KEYS} == old_config
        assert task.max_step_reward == original.max_step_reward and abs(task.max_step_reward-.101) < 1e-12
    error, costs, outside = 0., [], []
    for trace in traces:
        x = pre_states(trace, original.default_q.device)
        f = x['frame'][1:]
        command = original.motion.anchor(torch.zeros_like(f))
        state = unflatten_state(x['states'][1:])
        i = torch.arange(len(f), device=f.device)
        baseline, base = score(original, x, i, state, command)
        ra, terms_a = score(a, x, i, state, command)
        rb, terms_b = score(b, x, i, state, command)
        for key, value in base.items():
            assert torch.equal(terms_a[key], value) and torch.equal(terms_b[key], value), key
        assert torch.equal(ra, baseline)
        measured = terms_b[TERM+'_contribution']
        assert torch.equal(rb, baseline+measured) and (measured <= 0.).all()
        expected = b.arm_keypoints.from_joints(b.motion.q[f])
        torch.testing.assert_close(b.elbow_reference[f], expected, rtol=0., atol=3e-6)
        actual = local_points(keypoints(state, b.kin, b.arm_keypoints), 'elbow')
        d = (actual-expected).norm(dim=-1)
        u = (d-.02).clamp_min(0.)/.05
        manual = -(.10*CONTROL_DT)*b.motion.quality[f]*torch.where(u <= 1., .5*u.square(), u-.5).mean(1)
        torch.testing.assert_close(measured, manual, rtol=0., atol=2e-8)
        error = max(error, float((baseline-torch.as_tensor(trace['reward'], device=f.device)).abs().max()))
        costs.append(measured.cpu().numpy())
        outside.append((d > .02).cpu().numpy())
        assert torch.equal(b.termination(state), original.termination(state))
    assert error <= 2e-6, error
    return dict(trials=len(traces), zero_weight_exact=True, archived_reward_max_error=error,
                penalty=cost_distribution(np.concatenate(costs)), outside_dead_zone=python(torch.as_tensor(
                    np.concatenate(outside).mean(0))))


def wm_extension(kin, arm):
    def metrics(prediction, state, rp, rt):
        row = extra_prediction(prediction, state, rp, rt)
        poses = tuple(keypoints(x, kin, arm) for x in (prediction, state))
        result = posture_metrics(prediction, state, kin, points=poses)['all']
        for term in ('elbow_torso_local_m', 'hand_torso_local_m', 'upper_arm_local_deg', 'upper_arm_world_deg',
                     'forearm_local_deg', 'forearm_world_deg'):
            row[term+'_rms'] = result[term+'_rms']
        dq = (prediction[4]-state[4])[:, ARMS]
        row.update(shoulder_rmse_rad=python(dq[..., :3].square().mean((0, 2)).sqrt()),
                   elbow_rmse_rad=python(rms(dq[..., 3])),
                   elbow_reward_mae=float((rp[TERM+'_contribution']-rt[TERM+'_contribution']).abs().mean()))
        return row
    return metrics


@torch.no_grad()
def joint_corrections(trace, task):
    state, ref = trace_states(trace, task.motion)
    target = task.arm_keypoints.from_joints(ref[4])
    hand_target = local_points(keypoints(ref, task.kin, task.arm_keypoints), 'hand')
    results = {}
    # 每次只替换一个左右对称关节组，估计相位与运动链耦合下的误差来源。
    for channel, joint in enumerate(('pitch', 'abduction', 'axial', 'flexion')):
        q = state[4].clone()
        ids = [side[channel] for side in ARMS]
        q[:, ids] = ref[4][:, ids]
        pose = keypoints((*state[:4], q, state[5]), task.kin, task.arm_keypoints)
        elbow, hand = task.arm_keypoints.from_joints(q), local_points(pose, 'hand')
        results[joint] = dict(elbow_rmse_m=python(rms((elbow-target).norm(dim=-1))),
                              hand_rmse_m=python(rms((hand-hand_target).norm(dim=-1))))
    return results


def history(root, saved):
    kin = RobotKinematics('cpu')
    policy = Policy(69, 320, hist=saved['args']['hist']).eval()
    wm, critic = WorldModel().eval().requires_grad_(False), Critic(970).eval().requires_grad_(False)
    for name, model in (('pi', policy), ('wm', wm), ('critic', critic)):
        model.load_state_dict(saved[name])
    channels = dict(shoulder=[i for side in ARMS for i in side[:3]], elbow=[side[-1] for side in ARMS],
                    waist=UPPER[:1], legs=[i for i, name in enumerate(JOINT_NAMES) if name.startswith('leg_')])
    extras = (TERM, 'root_tilt', 'root_xy', 'shoulder_huber', 'elbow_huber', 'upper_action_smoothness')
    report = {}
    with np.load(ARCHIVE, allow_pickle=False) as pack:
        meta = json.loads(pack['metadata'].item())
        assert meta['complete'] and meta['winners']['c'] == 'c1000'
        cases = meta['cases']['c1000']['seen']
        for entry in read_manifest()['train']:
            clip = entry['clip_id']
            motion = load_clip(entry, kin, 'cpu', root, 'train')
            base = frozen_task(kin, motion, saved, RootTiltMDP, settings(saved, root))
            a, b = [frozen_task(kin, motion, saved, ElbowTrackingMDP, settings(saved, root, group)) for group in 'ab']
            tracks = {int(seed): {key: pack[row['prefix']+key] for key in (*TRACE_FIELDS, 'foot_angular_velocity')}
                      for seed, row in cases[clip].items()}
            nominal = [tracks[s] for s in (1001, 1002, 1003)]
            diag = mean_metrics([measure_keypoints(trace, {}, b) for trace in nominal])
            diag['joint_correction'] = mean_metrics([joint_corrections(trace, b) for trace in nominal])
            replay = replay_parity(base, a, b, list(tracks.values()))
            wm_report = wm_predictions(b, wm, list(tracks.values()), extend=wm_extension(kin, b.arm_keypoints))
            grad = bptt_audit(b, policy, wm, critic, saved['args'], [tracks[s] for s in (1001, 1101, 1201)],
                              extra_terms=extras, pair_terms=(TERM,), extra_channels=channels, include_mixed=True)
            assert set(grad) == PHASES and all(row['objectives'][TERM]['actor_norm'] > 0. for row in grad.values())
            report[clip] = dict(posture=diag, replay=replay, wm=wm_report, bptt=grad)
            print(f'{clip} {replay["trials"]} 条历史 Replay，肘局部 RMSE '
                  f'{[round(1000*x, 2) for x in diag["keypoints"]["elbow"]["local_rmse_m"]]} mm，'
                  f'混合 Actor 梯度 {grad["mixed"]["objectives"][TERM]["actor_norm"]:.4g}', flush=True)
    return report


def online_compatibility(root, device, saved, *, benchmark=False):
    from roban_motion.m313_learning import Learner
    from roban_motion.m313_reference import ACTOR_FIELDS, CRITIC_FIELDS, REWARD_FIELDS, WIDTH, Ticket
    from roban_motion.m313_reward import make_task
    from roban_motion.m313_support import engine
    from roban_motion.m313_training import pack_initial
    from roban_motion.m313_validation import _reward_parity
    from roban_motion.m3_11 import PROJECT, setup

    from supermimic.integration.m53_reference import ElbowReference, ElbowSnapshotPool

    params = settings(saved, root, 'b')
    kin = RobotKinematics(device)
    motion, _, mdp, _ = build_m50_task(params, kin, device)
    task = make_task(mdp)
    ids = torch.arange(3, device=device)
    start = motion.clip_start
    frame = ids.new_tensor([35, 53, 62])
    packed = start+frame
    state = motion.ref_state(packed)
    static = ElbowReference.from_task(mdp, None, len(ids))
    static.reset(ids, ids, ids < 0)
    static_rows = _reward_parity(mdp, task, motion.anchor(start), static.issue(frame), state, packed, frame,
                                 params, saved, 'M5.3 静态派生缓存')
    with chdir(PROJECT):
        _, _, solver = setup()
    entries = read_manifest()['train']
    gen = engine(solver, len(ids), device, temporal=True)
    commands = gen.fk.tensor([(e['step_length'], e['step_frequency'], e['yaw_rate']) for e in entries])
    gen.reset(ids, pack_initial(gen, motion.ref_state(start), ids, mat_to_quat), commands)
    assert gen.ensure_future().all()
    for _ in range(40):
        assert gen.advance().valid.all()
    provider = ElbowReference.from_task(mdp, gen, len(ids))
    provider.reset(ids, ids, ids != 1)
    f = torch.where(provider.online, gen.ring.head, frame)
    ticket = provider.issue(f)
    pool = ElbowSnapshotPool(provider, 3)
    slot = pool.ptr
    pool.add(ticket)
    computed = int(provider.cache.computed)
    provider.issue(f)
    assert int(provider.cache.computed) == computed

    offsets = torch.arange(17, device=device)
    keys = (*CRITIC_FIELDS, 'elbow_local')
    nodes = ticket.sample(f[:, None]+offsets, keys)
    raw_elbow = mdp.arm_keypoints.from_joints(nodes['q'])
    delta = float((raw_elbow-nodes['elbow_local']).abs().max())
    torch.testing.assert_close(raw_elbow, nodes['elbow_local'], rtol=0., atol=3e-6)
    live_data = {key: value.clone() for key, value in nodes.items()}
    updated = gen.fk.tensor((.18, 1.05, 0.))
    gen.set_commands(ids[:1], updated.expand(1, -1))
    assert gen.ensure_future().all()
    replanned = provider.issue(f)
    changed = int((replanned.versions != ticket.versions).sum())
    assert changed > 0, '在线版本检查必须覆盖实际重新发布'
    pool.add(replanned)
    # 同一环境跨 Episode 切换，历史快照仍须返回原节点和原派生位置。
    gen.reset(ids[:1], pack_initial(gen, motion.ref_state(start), ids[:1], mat_to_quat), commands[:1])
    assert gen.ensure_future().all()
    provider.reset(ids[:1], ids[:1], ids[:1] < 0)
    reset_f = f.clone()
    reset_f[0] = 0
    pool.add(provider.issue(reset_f))
    snapshots = pool.load(ids.new_full(ids.shape, slot), ids)
    after_reset = snapshots.sample(f[:, None]+offsets, keys)
    for name, expected in live_data.items():
        assert torch.equal(after_reset[name], expected), name
    assert torch.equal(snapshots.versions, ticket.versions) and torch.equal(snapshots.episode, ticket.episode)
    if device == 'cpu':
        try:
            ticket.sample(f[:, None], ('elbow_local',))
        except RuntimeError as exc:
            assert 'Episode' in str(exc)
        else:
            raise AssertionError('已复位的实时票据仍可查询')

    # 旧快照格式从原 q 读取，比较即时步后奖励与 16 步 Actor BPTT。
    def legacy(view):
        return Ticket(**{field.name: getattr(view, field.name) for field in fields(Ticket)})

    def learning_inputs(view):
        qpy = view.sample(view.first[:, None], CRITIC_FIELDS)
        actual = [qpy[k][:, 0] for k in CRITIC_FIELDS]
        changed_q = actual[4].clone()
        changed_q[:, [ARMS[0][1], ARMS[1][1]]] += changed_q.new_tensor([-.25, .25])
        actual[4] = changed_q
        state = flatten_state(actual)
        action = torch.zeros_like(changed_q)
        xi = state.new_zeros((len(state), XI_DIM))
        xi[:, 0] = .75
        start = dict(s=state, f=view.first, ep_step=view.first, a_prev=action, a_prev2=action,
                     startup_q=changed_q, xi=xi)
        history = dict(s=state[:, None].expand(-1, params.hist, -1),
                       a_prev=action[:, None].expand(-1, params.hist, -1))
        return start, history

    def learner_grad(learner, view, start, history):
        loss, critic, reward, end = learner.imagination(start, history, view)
        params = tuple(learner.pi.parameters())
        grad = torch.autograd.grad(loss, params)
        return tuple(x.detach() for x in (loss, critic, reward, end, *grad))

    query = f[:, None]+1
    recorded = snapshots.sample(query, REWARD_FIELDS)
    previous = legacy(snapshots).sample(query, REWARD_FIELDS)
    assert all(torch.equal(recorded[key], previous[key]) for key in REWARD_FIELDS)
    assert set(snapshots.sample(query, ACTOR_FIELDS)) == set(ACTOR_FIELDS)
    start_data, before = learning_inputs(snapshots)
    learner = Learner(task, saved, params, device)
    learner.wm.requires_grad_(False)
    learner.critic.requires_grad_(False)
    aug = learner_grad(learner, snapshots, start_data, before)
    old = learner_grad(learner, legacy(snapshots), start_data, before)
    for a, b in zip(aug, old, strict=True):
        assert a.isfinite().all()
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
    pool.add(provider.issue(reset_f))
    assert pool.counts()['reclaimed_nodes'] > 0
    stats = dict(passed=True, cached_nodes=computed, republished_versions=changed, static_checks=len(static_rows),
                 static_max_difference=max(x['max_abs_difference'] for x in static_rows),
                 cached_elbow_difference_m=delta, online_actor_gradient_delta=max(float((x-y).abs().max())
                                                                                for x, y in zip(aug[4:], old[4:])),
                 bptt_samples=len(ids), bptt_horizon=params.horizon, extra_bytes_per_node=(provider.bank.records.shape[-1]-WIDTH)*4)
    if benchmark:
        variants = {}
        # 当前有效 Replay 行重复到正常批大小，只度量完整 16 步想象与 Actor 反传。
        batch = ids.repeat((params.pi_batch+len(ids)-1)//len(ids))[:params.pi_batch]
        view = pool.load(ids.new_full(batch.shape, 2), batch)
        data, past = learning_inputs(view)
        base = build_m50_task(settings(saved, root), kin, device)[2]
        variants['A'] = make_task(base), legacy(view)
        variants['B'] = task, view
        for name in variants:
            learner.task, ticket = variants[name]
            learner_grad(learner, ticket, data, past)
        measurements = {key: [] for key in variants}
        for order in ('AB', 'BA', 'AB', 'BA', 'AB'):
            for name in order:
                learner.task, ticket = variants[name]
                torch.cuda.synchronize()
                begin = perf_counter()
                learner_grad(learner, ticket, data, past)
                torch.cuda.synchronize()
                measurements[name].append((perf_counter()-begin)*1000)
        stats['benchmark'] = dict(batch=len(batch), horizon=params.horizon,
                                  bptt_ms={key: median(values) for key, values in measurements.items()})
    print(f'{device} 在线／混合快照、历史版本与 Actor BPTT 通过 {stats}', flush=True)
    return stats


def check_preflight(archive):
    data = json.loads(archive.read_text())
    assert data['unit']['passed'] and data['online_cpu']['passed'] and data['cuda']['online']['passed']
    assert data['cuda']['unit']['passed'] and set(data['cuda']['fk']) == {'fp32', 'tf32'}
    assert set(data['history']) == {'F1', 'F2', 'F3'} and data['jacobian']['samples'] > 0
    assert [(x['group'], x['envs']) for x in data['smokes']] == [('a', 8), ('b', 32), ('a', 256), ('b', 256)]
    assert all(x['epa'] == x['invalid_transitions'] == x['physics_exceptions'] == 0
               and x['warmup_actor_wm_frozen'] and x['max_reward_delta'] <= 1e-5 for x in data['smokes'])
    assert data['smokes'][-1]['resumed'] and data['smokes'][-1]['elbow_grad'] > 0.
    print('M5.3 训练前验收通过', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('audit', 'cuda', 'smoke', 'check'), required=True)
    parser.add_argument('--root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    archive = args.out/'preflight.json'
    if args.stage == 'check':
        check_preflight(archive)
        return
    saved = torch.load(SOURCE, map_location='cpu', weights_only=False, mmap=True)
    if args.stage in ('audit', 'cuda'):
        samples = fk_samples()
        expected, geometry = independent_positions(samples)
    if args.stage == 'audit':
        update_audit(archive, unit=mathematics('cpu'), fk=fk_parity('cpu', samples, expected),
                     geometry=geometry, jacobian=jacobians(samples))
        update_audit(archive, history=history(args.root, saved))
        update_audit(archive, online_cpu=online_compatibility(args.root, 'cpu', saved))
    elif args.stage == 'cuda':
        assert torch.cuda.is_available()
        fk = {}
        for key, tf32 in (('fp32', False), ('tf32', True)):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            fk[key] = fk_parity('cuda:0', samples, expected)
            print(key, fk[key], flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        cuda = dict(unit=mathematics('cuda:0'), fk=fk,
                    online=online_compatibility(args.root, 'cuda:0', saved, benchmark=True))
        update_audit(archive, cuda=cuda)
    if args.stage in ('cuda', 'smoke'):
        torch.cuda.empty_cache()
        smokes = []
        for group, n in (('a', 8), ('b', 32), ('a', 256), ('b', 256)):
            result = run_smoke(args.root, n, group=group, elbow_position=True, resume_test=(group, n) == ('b', 256))
            smokes.append(result)
            update_audit(archive, smokes=smokes)
            print(group, result, flush=True)


if __name__ == '__main__':
    main()
