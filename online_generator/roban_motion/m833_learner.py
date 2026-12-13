"""从 M832 A 完整继承三网，适配新的摆臂参考。"""

import random

import numpy as np
import torch

from supermimic.networks import Critic
from .m3_11 import PROJECT
from .m83_env import CylinderTrainingEnv, UnifiedCylinderCurriculum
from .m83_networks import DenseContactWorldModel, M83Actor
from .m83_trainer import _load_task_source, load_json
from .m832_learner import TgiLearner, config, perf_flags
from .m833_sync import Reduction, sample_command

FLAGS = "reuse,ticket,async,wm,fk,contacts,dirty,graph"
SPEC = load_json(PROJECT / "configs/roban/m8_3_3_dense.json")
PHASES = ("adaptation", "basic", "mixed", "final")


def settings(batch, rank):
    cfg, terrain = config("A_dense")
    cfg.update(SPEC)
    for key in ("adaptation_transitions", "joint_transitions", "branch_transitions"):
        cfg.pop(key)
    cfg["training"]["num_envs"] = batch
    cfg["seed"] += rank
    cfg["curriculum_transitions"]["stage_2_height_m"] = .025
    assert cfg["perf"] == perf_flags(FLAGS) and not cfg["gradient_cut"]
    assert cfg["training"]["wm_window"] == 8 and cfg["training"]["horizon"] == 16
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    return cfg, terrain | {"prior": cfg["prior"]}


def models(path, device):
    source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if source["cfg"]["wm_type"] != "dense" or source["cfg"]["gradient_cut"]:
        raise ValueError("初始权重不属于 Dense Full BPTT")
    if path.parent.name == "A_dense" and (source["iter"], source["valid_transitions"]) != (3302, 2112507):
        raise ValueError("需要 M8.3.2 A 组正式 final")
    nets = M83Actor(), DenseContactWorldModel(), Critic(1038)
    for name, net in zip(("pi", "wm", "critic"), nets, strict=True):
        net.load_state_dict(source[name], strict=True)
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError(f"{name} 初值含非有限量")
        net.to(device)
    return nets


class Curriculum(UnifiedCylinderCurriculum):
    def update_stage(self, valid_transitions):
        # 由全局墙钟切换，单卡复位或局部有效数不改变阶段。
        return self.stage

    def sample_spec(self, rng, *, num_steps=10, current_z=0.):
        k = int(rng.choice(5, p=self.cfg["command_mix"][self.stage-1]))
        self.actual_counts[k] += 1
        return sample_command(rng, k, self.stage, num_steps, current_z)


class Learner(TgiLearner):
    def __init__(self, env, nets, cfg):
        super().__init__(env, *nets, cfg)
        self.reduce = Reduction()
        self.standardize = self.reduce.standardize
        self.audit = False
        self.gradients = {}
        self.iteration = 0
        self.sources = torch.zeros(5, device=self.device, dtype=torch.long)

    def update_critic_norm(self, features):
        self.reduce.update_norm(self.critic.norm, features)

    def world_loss(self, window, terrain_snapshots, *, probes=None):
        losses = super().world_loss(window, terrain_snapshots, probes=probes)
        mask = window["mask"]
        self.sources.scatter_add_(0, window["source_category"].flatten(), mask.long().flatten())
        # 梯度规约还要除以卡数，因此本地均值按有效数 / 平均有效数缩放。
        scale = self.reduce.mask_scale(mask)
        return tuple(x * scale for x in losses)

    def _clip(self, module):
        name = "WM" if module is self.wm else "Actor" if module is self.pi else "Critic"
        label = f"J{self.iteration} {name} 第 {len(self.gradients.get(module, ()))+1} 次更新"
        self.reduce.gradients(module, audit=self.audit and module not in self.gradients, label=label)
        norm = super()._clip(module)
        self.gradients.setdefault(module, []).append(norm.detach())
        return norm


def setup(output, batch, rank=0, *, physics=False, fast_reset=True):
    cfg, terrain = settings(batch, rank)
    device = "cuda:0"
    _, pars, motion, task = _load_task_source(device)
    nets = models(output.parent / cfg["source_checkpoint"], device)
    if physics:
        # 物理回归使用历史脚本注入的显式固定指令，不统计课程分布。
        cfg.pop("command_mix")
    env = CylinderTrainingEnv(batch, cfg, terrain, task, motion, pars, device=device, seed=cfg["seed"],
                              curriculum_type=UnifiedCylinderCurriculum if physics else Curriculum)
    if fast_reset and not physics:
        from .m833_reset import CylinderReset
        # 集中复位时每个足底角点还要与全部柱位广播，复用 Foothold 的分块检查限制临时显存。
        env.pmg.generator.foothold._tile_rows = 8192
        env.pmg.reset_solver = CylinderReset.from_initial_batch(env.pmg)
    return Learner(env, nets, cfg)
