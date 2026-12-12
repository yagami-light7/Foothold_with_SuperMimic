"""TGI 接触事件回报及 Roban 连续动作的 Likelihood-ratio 辅助项。"""

import torch


def gaussian_action(mean, noise, sigma):
    action = mean + noise * sigma
    # Pathwise 使用原动作。概率密度把已采样的原始动作当作常量。
    log_probability = -0.5 * ((action.detach() - mean) / sigma).square().sum(-1)
    return action, log_probability


def lambda_returns(reward, terminal, values, gamma, lam):
    target = values[-1]
    rows = []
    for k in range(len(reward) - 1, -1, -1):
        target = reward[k] + gamma * (1 - terminal[k]) * ((1 - lam) * values[k + 1] + lam * target)
        rows.append(target)
    return torch.stack(rows[::-1])


def event_return(reward, terminal, values, events, gamma):
    """保留首次事件转移的奖励和事件后状态价值，终止因子优先。"""
    horizon = len(reward)
    if events is None:
        events = torch.zeros_like(reward, dtype=torch.bool)
    # 软终止仍保留梯度。离散真终止之后的事件仅从诊断中排除。
    alive = (1 - terminal).cumprod(0)
    prefix = torch.cat((torch.ones_like(alive[:1]), alive), dim=0)
    active_event = events.detach() & (prefix[1:].detach() > 0)
    has_event = active_event.any(0)
    boundary = torch.where(has_event, active_event.long().argmax(0) + 1, horizon)
    step = torch.arange(horizon, device=reward.device)[:, None]
    discounts = gamma ** torch.arange(horizon + 1, dtype=reward.dtype, device=reward.device)
    immediate = (discounts[:-1, None] * prefix[:-1] * reward * (step < boundary)).sum(0)
    continuation = (prefix * values).gather(0, boundary[None]).squeeze(0)
    bootstrap = discounts[boundary] * continuation
    return immediate, bootstrap, dict(
        effective_horizons=boundary, first_event_ratio=(has_event & (boundary == 1)).float().mean(),
        cut_trigger_rate=has_event.float().mean(), mean_effective_horizon=boundary.float().mean(),
        mean_bootstrap_value=bootstrap.detach().mean(),
    )


def score_loss(reward, terminal, values, log_probability, gamma, lam, standardize=None):
    with torch.no_grad():
        adv = lambda_returns(reward, terminal, values, gamma, lam) - values[:-1]
        adv = standardize(adv) if standardize else (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        alive = torch.cat((torch.ones_like(terminal[:1]), (1 - terminal[:-1]).cumprod(0)), dim=0)
    return -(alive * log_probability * adv).mean()
