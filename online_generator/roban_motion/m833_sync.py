"""同步训练只在梯度和全局统计处通信，绝不交换物理状态或 Replay。"""

import torch
import torch.distributed as dist

from .m82_sampler import GaitCommandSpec


def sample_command(rng, category, phase, num_steps, current_z):
    """沿用圆柱采样器的可行域，过高或过低时向中间回走。"""
    side = int(rng.integers(2))
    if category == 0:
        if rng.random() < .5:
            return None
        return GaitCommandSpec("flat_straight", .15, .70, radius_range=(.16, .18), num_steps=2,
                               first_foot=side, stop_at_end=True, source_category=0)
    early = phase <= 2
    height = .025 if early else .050
    length = rng.uniform(.15, .22 if early else .25)
    frequency = rng.uniform(.65, .90) if early else rng.uniform(.6, 1.)
    radius = (.142, .175) if early else (.135, .175)
    delta, yaw, foot_yaw = (0., 0.), 0., 0.
    if category == 1:
        mode = "flat_straight"
        radius = (.15, .18)
    elif category == 2:
        up = current_z < -.18 or (current_z <= .18 and rng.random() < .5)
        mode = "continuous_up" if up else "continuous_down"
        delta = (.010, height) if up else (-height, -.010)
    elif category == 3:
        mode = str(rng.choice(["random_height", "alternating_height"]))
        delta, foot_yaw = (-height, height), 4. if early else 8.
        if mode == "random_height":
            yaw = rng.uniform(-.08, .08) if early else rng.uniform(-.12, .12)
    elif category == 4:
        yaw = rng.uniform(.08, .15) * rng.choice([-1, 1])
        mode = "turn_left" if yaw > 0 else "turn_right"
        radius, foot_yaw = (.135, .15), 4.
    else:
        raise ValueError("课程类别越界")
    return GaitCommandSpec(mode, length, frequency, yaw, delta, foot_yaw, radius, num_steps, side, False, category)


def rollout_steps(iteration, batch):
    # 每卡 256 / 0.4，B1024 允许只学习的轮次，避免 UTD 随并行数变化。
    return round(iteration * 640 / batch) - round((iteration - 1) * 640 / batch)


class Reduction:
    def __init__(self):
        self.size = dist.get_world_size() if dist.is_initialized() else 1
        self.events = []
        self.profile = False

    def mean(self, tensor):
        if self.size == 1:
            return tensor
        if self.profile:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
        dist.all_reduce(tensor)
        tensor.div_(self.size)
        if self.profile:
            end.record()
            self.events.append((start, end))
        return tensor

    def moments(self, x):
        # 每卡样本数相等。先求本地中心矩，再合并组间方差，避免小方差相减。
        v, m = torch.var_mean(x, dim=0, unbiased=False)
        center = self.mean(m.clone())
        return center, self.mean(v + (m - center).square())

    @torch.no_grad()
    def update_norm(self, norm, features):
        if norm.count >= norm.max_count:
            return
        x = features.reshape(-1, features.shape[-1]).float()
        m, v = self.moments(x)
        n = len(x) * self.size
        total = norm.count + n
        delta = m - norm.mean
        norm.mean.add_(delta * n / total)
        norm.var.copy_((norm.var * norm.count + v * n + delta.square() * norm.count * n / total) / total)
        norm.count.copy_(total)

    def standardize(self, advantage):
        center, var = self.moments(advantage.flatten())
        return (advantage - center) / (var.sqrt() + 1e-6)

    def mask_scale(self, mask):
        local = mask.sum().float()
        return local.clamp_min(1) / self.mean(local.clone()).clamp_min(1 / self.size)

    @torch.no_grad()
    def gradients(self, module, *, audit=False):
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        if not grads or any(g is None for g in grads):
            raise RuntimeError("训练网络存在未参与反传的参数")
        if self.size == 1:
            return
        flat = torch.cat([g.flatten() for g in grads])
        if audit:
            parts = [torch.empty_like(flat) for _ in range(self.size)]
            dist.all_gather(parts, flat)
        self.mean(flat)
        if audit:
            torch.testing.assert_close(flat, torch.stack(parts).mean(0), rtol=1e-5, atol=1e-7)
        for g, chunk in zip(grads, flat.split([g.numel() for g in grads]), strict=True):
            g.copy_(chunk.view_as(g))
