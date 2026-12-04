"""高程图编码器和兼容历史权重的神经网络。"""

import torch
from torch import nn
from torch.nn.functional import pad

from supermimic.mdp import NUM_J
from supermimic.networks import Policy, WorldModel, run_mlp
from supermimic.rotations import so3_exp, yaw_mat


class TerrainEncoder(nn.Sequential):
    def __init__(self, shape, latent):
        def output(n):
            for _ in range(3):
                n = (n - 1) // 2
            return n

        super().__init__(
            nn.Conv2d(2, 16, 3, stride=2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.SiLU(),
            nn.Flatten(), nn.Linear(32 * output(shape[0]) * output(shape[1]), latent),
        )

    def forward(self, heightmap):
        with torch.profiler.record_function("m75.terrain_encoder"):
            return super().forward(heightmap.contiguous(memory_format=torch.channels_last))


def expanded(layer, latent):
    return nn.Linear(layer.in_features + latent, layer.out_features, device=layer.weight.device)


def load_legacy(network, state, key, latent):
    fields = {f"terrain_encoder.{name}": value for name, value in network.terrain_encoder.state_dict().items()}
    network.load_state_dict(state | fields | {key: pad(state[key], (0, latent))})


class HeightPolicy(Policy):
    def __init__(self, task, pars, heightmap):
        super().__init__(task.obs_dim, task.goals.spec.dim, hist=pars.hist, obs_adapter=pars.obs_adapter)
        self.terrain_encoder = TerrainEncoder(heightmap.shape, heightmap.spec["latent_dim"])
        self.dec[0] = expanded(self.dec[0], heightmap.spec["latent_dim"])

    def forward(self, history, goal, heightmap, *, action_noise=0.):
        obs = self.obs_norm(history)
        if self.obs_adapter == "mask_reference_orientation":
            obs = torch.cat((obs[..., :93], torch.zeros_like(obs[..., 93:99]), obs[..., 99:]), -1)
        latent = self.terrain_encoder(heightmap)
        action = run_mlp(self.dec, torch.cat((self.encode(goal), obs.flatten(-2), latent), -1))
        if action_noise:
            action = action + action_noise * torch.randn_like(action)
        return action


class HeightWorldModel(WorldModel):
    def __init__(self, terrain, heightmap):
        super().__init__(terrain_provider=terrain)
        latent = heightmap.spec["latent_dim"]
        self.heightmap = heightmap
        self.terrain_encoder = TerrainEncoder(heightmap.shape, latent)
        self.net[0] = expanded(self.net[0], latent)
        self.in_dim += latent

    def step(self, state, action, xi, heightmap=None):
        p, rotation, velocity, angular, joints, joint_velocity = state
        if heightmap is None:
            heightmap = self.heightmap(p, rotation, self.terrain_provider.active)
        # 109 维历史输入单独归一化，潜变量直接追加至主干。
        physical = self.in_norm(self.inputs(state, action, xi))
        latent = self.terrain_encoder(heightmap)
        increment = run_mlp(self.net, torch.cat((physical, latent), -1))
        increment = increment * self.out_norm.std() + self.out_norm.mean
        dp, dr, dv, dw, dq, dqd = increment.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        transform = lambda matrix, delta: (matrix @ delta[..., None]).squeeze(-1)
        return (p + transform(yaw_mat(rotation), dp), rotation @ so3_exp(dr),
                velocity + transform(rotation, dv), angular + transform(rotation, dw), joints + dq, joint_velocity + dqd)
