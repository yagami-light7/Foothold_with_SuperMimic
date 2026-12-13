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
    def gradients(self, module, *, audit=False, label=None):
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
        # 两卡在同一个规约结果上决策，异常梯度不进入优化器。仅异常时重算双精度统计。
        if label is not None and not torch.isfinite(torch.linalg.vector_norm(flat)):
            def describe(v):
                return (f"非有限元素 {int((~v.isfinite()).sum())} "
                        f"绝对值最大 {float(v.abs().max()):.6g} FP64范数 {float(v.double().norm()):.6g}")
            local = torch.cat([g.flatten() for g in grads])
            raise FloatingPointError(f"rank {dist.get_rank()} {label} 规约前 {describe(local)} 规约后 {describe(flat)}")
        if audit:
            torch.testing.assert_close(flat, torch.stack(parts).mean(0), rtol=1e-5, atol=1e-7)
        for g, chunk in zip(grads, flat.split([g.numel() for g in grads]), strict=True):
            g.copy_(chunk.view_as(g))


def validate_j12791(saved, cfg, rank):
    """只导入已核实的 B512 槽 0。原断点的 last.pt 指向失稳后的另一轮。"""
    expected = dict(commit="bab4554d0b3ff4c90a28ef122bef70aca7af7f0d", world=2, rank=rank,
                    iter=12791, iteration=12791, slot=0, phase=1, curriculum_stage=2,
                    wall_s=7861.232908205129, total_steps=10942, physics_clock="8x2.5ms",
                    valid_transitions=(8236008, 8236006)[rank])
    if any(saved[k] != v for k, v in expected.items()):
        raise ValueError("J12791 分片与已核实的版本、时钟或有效转移数不符")
    if (cfg.get("dense_edge_surrogate") is not False or "dense_edge_surrogate" in saved["cfg"]
            or saved["cfg"] | {"dense_edge_surrogate": False} != cfg):
        raise ValueError("恢复时仅允许关闭 Dense 圆柱边缘代理梯度")
    for key in ("reference", "terrain", "replay"):
        if saved[key]["ptr"] != 190 or saved[key]["size"] != 256:
            raise ValueError(f"{key} 的回放时钟不一致")
    for key, count in (("opt_pi", 6697), ("opt_wm", 51164), ("opt_critic", 204656)):
        states = saved[key]["state"].values()
        if not states or any(int(x["step"]) != count or not torch.isfinite(x["exp_avg"]).all()
                             or not torch.isfinite(x["exp_avg_sq"]).all() for x in states):
            raise ValueError(f"{key} 的 Adam 状态异常")


def shrink_replay(saved, batch):
    """按环境列裁剪已填满的环，保留全部时间行和原槽号。只处理 CPU 上的载入对象。"""
    replay, terrain, ref = saved["replay"], saved["terrain"], saved["reference"]
    old = saved["episodes"].numel()
    length = ref["steps"]
    if (old != 2*batch or old != terrain["B"] or old != saved["cfg"]["training"]["num_envs"]
            or any(x["size"] != length or x["ptr"] != saved["total_steps"] % length
                   for x in (replay, terrain, ref))):
        raise ValueError("要求同一控制步的完整双倍批量回放与快照")
    # 各卡独立随机流。保留 0…B-1，历史票据中的 clip 即本地列号，无需重编码。
    data = {k: v[:, :batch] for k, v in replay["data"].items()}
    pool = {k: v[:, :batch] if torch.is_tensor(v) else v for k, v in terrain.items()}
    pool["B"] = batch
    nodes = dict(ref)
    for key in ("map", "tags", "owner", "free", "available", "low_water"):
        nodes[key] = ref[key][:batch]
    for key in ("links", "keys"):
        nodes[key] = ref[key][:, :batch]
    (envs, slots), payload = ref["payload"]
    keep = envs < batch
    nodes["payload"] = (envs[keep], slots[keep]), payload[keep]

    keys = nodes["keys"]
    if (not (keys[..., 2] == torch.arange(batch)).all() or not (keys[..., 3] == 1).all()
            or not torch.equal(keys[..., 0], data["f"]) or not torch.equal(pool["control_tick"], data["f"])
            or not torch.equal(pool["episode"], data["episode"])
            or not torch.equal(pool["terrain_version"], data["terrain_version"])
            or not (data["snap_row"] == torch.arange(length)[:, None]).all()):
        raise ValueError("裁剪后地形、回放、参考时钟或环境编号不一致")
    # 重新计数每个保留环境的节点引用，避免空槽错位或漏迁移压缩载荷。
    links = nodes["links"].transpose(0, 1).reshape(batch, -1).long()
    counts = torch.zeros_like(nodes["owner"])
    counts.scatter_add_(1, links, torch.ones_like(links, dtype=counts.dtype))
    indices, packed = nodes["payload"]
    live = (counts > 0).nonzero(as_tuple=True)
    if (not torch.equal(counts, nodes["owner"]) or len(packed) != len(live[0])
            or not all(torch.equal(a, b) for a, b in zip(indices, live, strict=True))
            or not torch.equal((counts == 0).sum(1), nodes["available"])):
        raise ValueError("参考节点载荷、空槽或引用计数不匹配")
    return saved | dict(episodes=saved["episodes"][:batch], terrain=pool, reference=nodes,
                        replay=replay | {"data": data},
                        cfg=saved["cfg"] | {"training": saved["cfg"]["training"] | {"num_envs": batch}})
