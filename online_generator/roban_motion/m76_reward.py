"""在已提交踏面上约束摆动末期和支撑建立时的足底姿态。"""

import math

import torch
from torch.nn.functional import normalize

from .m74_runtime import StairTerrain


def contact_components(sole, rotation, reference, normal, height, eligible, spec):
    def field(name):
        return reference[name][:, 0]

    phase = ((field("phase") - spec["swing_start"]) / (1. - spec["swing_start"])).clamp(0., 1.)
    swing = phase.square() * (3. - 2. * phase)
    gate = torch.where(field("contact"), field("landing_window"), swing)
    gate = gate * field("contact_valid") * eligible
    tilt_sq = (rotation[..., 2] - normal).square().sum(-1)

    def heading(matrix):
        x = matrix[..., 0]
        return normalize(x - (x * normal).sum(-1, keepdim=True) * normal, dim=-1, eps=1e-6)

    heading_sq = (heading(rotation) - heading(field("foot_R"))).square().sum(-1)
    # 已提交落脚点确定踏面。参考足底原有的净空在建立支撑时逐渐交给实体踏面。
    origin = torch.cat((field("landing_goal")[..., :2], height[..., None]), -1)
    actual_height = ((sole - origin) * normal).sum(-1)
    target_height = ((field("foot_p") - origin) * normal).sum(-1) * (1. - field("landing_mix"))
    errors = {"tilt": tilt_sq, "heading": heading_sq, "height": (actual_height - target_height).square()}
    scales = {name: 2. * math.sin(math.radians(spec[f"{name}_sigma_deg"]) / 2.) for name in ("tilt", "heading")}
    scales["height"] = spec["height_sigma_m"]
    return {f"contact_{k}": -(gate * err / (scales[k] ** 2 + err)).mean(-1) for k, err in errors.items()}


class ContactTerrain(StairTerrain):
    def contact_reward(self, sole, rotation, ref):
        ground = self.sample(ref["landing_goal"][:, 0, :, :2])
        eligible = self.stair_rows(len(sole), sole.device)[:, None] & ground.valid
        spec = self.contact_spec
        raw = contact_components(sole, rotation, ref, ground.normal.to(sole), ground.height.to(sole), eligible, spec)
        weighted = {k: v * (spec[f"{k.removeprefix('contact_')}_weight"] * .02) for k, v in raw.items()}
        return raw, weighted
