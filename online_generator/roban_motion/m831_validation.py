"""固定 Newton 验证窗、终点误差与接触切换统计。"""

from collections import Counter

import numpy as np
import torch

from .m83_terrain_window import compute_contact_audit_metrics


def validation_windows(env, env_ids, horizons, capacity, seed=999183):
    """均衡取独立的起点，保留真实有效前缀和终止掩码。"""
    replay, snap = env.replay, env.terrain_snapshots
    longest = max(horizons)
    ages = torch.arange(replay.size, device=env.device)[:, None]
    lanes = env_ids[None, :]
    rows = replay._row(ages)
    done = replay.data["done"][rows, lanes]
    tick = replay.data["ep_step"][rows, lanes]
    valid = tick >= 0
    episode = replay.data["episode"][rows, lanes]
    sr = replay.data["snap_row"][rows, lanes]
    # 快照必须属于同一 Episode 的同一控制步，且与采集时地形版本相同。
    valid &= ((snap.episode[sr, lanes] == episode) & (snap.control_tick[sr, lanes] == tick)
              & (snap.terrain_version[sr, lanes] == replay.data["terrain_version"][rows, lanes]))
    consecutive = (~done[:-1]) & (episode[1:] == episode[:-1]) & (tick[1:] == tick[:-1]+1)
    lengths = valid.long()
    for k in range(len(lengths)-2, -1, -1):
        lengths[k] += valid[k] * consecutive[k] * lengths[k+1]
    rng = np.random.default_rng(seed)
    lengths_cpu = lengths.cpu().numpy()
    selected = {}
    for horizon in sorted(horizons, reverse=True):
        choices = np.argwhere(lengths_cpu >= horizon)
        for idx in rng.permutation(len(choices))[:capacity]:
            key = tuple(choices[idx])
            selected[key] = None
    starts = torch.as_tensor(list(selected), dtype=torch.long, device=env.device).reshape(-1, 2)
    age, lane = starts.unbind(1)
    ahead = age[:, None]+torch.arange(longest, device=env.device)
    idx = replay._row(ahead.clamp_max(replay.size-1))
    ids = env_ids[lane]
    actual = lengths[age, lane].clamp_max(longest)
    start_snap = sr[age, lane]
    # 用锁定柱几何审核起点快照。缺失历史后缀只截断该窗。
    for h in sorted(horizons, reverse=True):
        eligible = (actual >= h).nonzero(as_tuple=True)[0]
        if len(eligible) and h > 1:
            _, good, _ = snap.reconstruct_window(start_snap[eligible], ids[eligible], h)
            actual[eligible[~good]] = h-1
    keys = ("s", "s1", "a_exec", "xi", "contact_t", "contact_t1", "term", "timeout", "side_force", "floor_force")
    return {key: replay.data[key][idx, ids[:, None]] for key in keys} | {
        "env_id": ids, "snap_row": start_snap, "lengths": actual, "episode": episode[age, lane],
        "tick": tick[age,lane],
    }


def replay_coverage(env, lanes):
    """汇总有效转移、真实接触事件和不跨复位的连续窗口。"""
    replay = env.replay
    rows = replay._row(torch.arange(replay.size, device=env.device)[:, None])
    data = {k: replay.data[k][rows, lanes[None, :]] for k in (
        "episode", "ep_step", "done", "term", "timeout", "contact_t", "contact_t1", "side_force", "floor_force")}
    valid = data["ep_step"] >= 0
    same = ((data["episode"][1:] == data["episode"][:-1]) & ~data["done"][:-1]
            & (data["ep_step"][1:] == data["ep_step"][:-1] + 1))
    streak = valid.long()
    for i in range(len(streak) - 2, -1, -1):
        streak[i] += same[i] * valid[i] * streak[i + 1]
    lengths = streak[torch.cat((valid[:1], valid[1:] & (~same | ~valid[:-1])))]
    c0, c1 = data["contact_t"].bool(), data["contact_t1"].bool()
    return {
        "transitions": int(valid.sum()), "episode_segments": len(lengths),
        "episode_median_steps": float(lengths.float().median()) if len(lengths) else "",
        "max_episode_steps": int(lengths.max()) if len(lengths) else "",
        **{f"continuous_h{h}": int((streak >= h).sum()) for h in (4, 16, 32)},
        "liftoff_events": int((c0 & ~c1 & valid[..., None]).sum()),
        "touchdown_events": int((~c0 & c1 & valid[..., None]).sum()),
        "single_to_double_support": int(((c0.sum(-1) == 1) & c1.all(-1) & valid).sum()),
        "terminal_transitions": int((data["term"] & valid).sum()),
        "time_limits": int((data["timeout"] & valid).sum()),
        "side_contact_transitions": int(((data["side_force"] > 10).any(-1) & valid).sum()),
        "floor_contact_transitions": int(((data["floor_force"] > 10).any(-1) & valid).sum()),
    }


def event_metrics(pred, truth, mask, *, radius=5, dt=.02):
    """只用有效连续区间，按脚、窗口和事件类型做一对一时序匹配。"""
    pred = np.asarray(pred) >= .5
    truth = np.asarray(truth) >= .5
    counts = Counter()
    sums = Counter()
    for lane in range(pred.shape[1]):
        end = int(mask[:, lane].sum())+1
        for side in range(2):
            p = np.diff(pred[:end, lane, side].astype(int))
            t = np.diff(truth[:end, lane, side].astype(int))
            for name, sign in (("td", 1), ("lo", -1)):
                pp, tt = np.flatnonzero(p == sign), np.flatnonzero(t == sign)
                pairs = sorted((abs(int(a-b)), int(a), int(b)) for a in pp for b in tt if abs(a-b) <= radius)
                used_p, used_t = set(), set()
                counts[name+"_pred"] += len(pp)
                counts[name+"_true"] += len(tt)
                for error, a, b in pairs:
                    if a not in used_p and b not in used_t:
                        used_p.add(a)
                        used_t.add(b)
                        counts[name+"_matched"] += 1
                        sums[name] += error
    result = {}
    for name in ("td", "lo"):
        match, p, t = [counts[name+"_"+k] for k in ("matched", "pred", "true")]
        result.update({name+"_matched": match, name+"_pred": p, name+"_true": t,
                       name+"_precision": match/p if p else "",
                       name+"_recall": match/t if t else "",
                       name+"_f1": 2*match/(p+t) if p+t else "",
                       name+"_timing_err_ms": dt*1000*sums[name]/match if match else ""})
    return result


def summarize_horizon(h, lengths, errors, prob, truth, initial, abnormal, terminal, timeout):
    """H 步状态使用 H 的终点。接触事件使用这些同一窗口的合法前缀。"""
    eligible = lengths >= h
    n = int(eligible.sum())
    row = {"horizon": h, "actual_predicted_steps": h if n else "",
           "val_windows": n, "start_windows": len(lengths),
           "terminal_count": int(terminal[h-1, eligible].sum()),
           "timeout_count": int(timeout[h-1, eligible].sum())}
    row["terminal_rate"] = row["terminal_count"]/n if n else ""
    row["timeout_rate"] = row["timeout_count"]/n if n else ""

    def rmse(values, mask):
        return round(float(values[h-1, mask].mean().sqrt()), 6) if bool(mask.any()) else ""

    for key, values in errors.items():
        row[key] = rmse(values, eligible)
    for name, subset in (("normal", ~abnormal[h-1]), ("abnormal", abnormal[h-1])):
        mask = eligible & subset
        row[name+"_contact_windows"] = int(mask.sum())
        row[name+"_contact_foot_rmse_mm"] = rmse(errors["foot_pos_rmse_mm"], mask)
    pp, tt = prob[:h, eligible], truth[:h, eligible]
    if n:
        metrics = compute_contact_audit_metrics(pp[-1], tt[-1])
        row.update({"contact_"+k: metrics[k] for k in ("tp", "tn", "fp", "fn", "precision", "recall", "f1", "fpr", "fnr")})
    init = initial[eligible].unsqueeze(0)
    row.update(event_metrics(torch.cat((init, pp)).cpu().numpy(), torch.cat((init, tt)).cpu().numpy(),
                             np.ones((h,n), dtype=bool)))
    return row
