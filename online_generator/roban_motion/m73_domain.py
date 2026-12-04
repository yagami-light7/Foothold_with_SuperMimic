"""M7.3 冻结坡面目录、生成器验证及 Newton 场地定义。"""

from itertools import chain
from math import radians, tan

import numpy as np
import torch

from .m3141_validation import write_csv
from .m71_experiments import Case, generate, validate_reference
from .m72_bridge import surface_normal
from .m72_online import RefinedTerrainGenerator


TERRAIN_VERSION = 1
# 目录索引用于持久化 Replay。新地形只追加，历史索引保持原有含义。
TERRAINS = tuple(chain([("flat", 0, 0)],
                     ((side, deg, 0) for side, signs in (("up", 1), ("down", -1))
                      for d in range(1, 6) for deg in (signs*d,)),
                     ((side, 0, deg) for side, signs in (("left", 1), ("right", -1))
                      for d in range(1, 6) for deg in (signs*d,))))
GROUPS = ("flat", "up", "down", "left", "right")
TILE_HALF_LENGTH = 12.
TILE_HALF_WIDTH = 3.5


def surfaces():
    return [(0., 0., 0., tan(radians(dx)), tan(radians(dy)), 0., 0.) for _, dx, dy in TERRAINS]


def label(index):
    side, dx, dy = TERRAINS[index]
    return side if index == 0 else f"{side}_{abs(dx or dy)}"


def plan(case, tid, command, steps):
    return Case(case, surfaces()[tid], command, end=steps)


def candidates():
    for tid, (_, dx, dy) in enumerate(TERRAINS):
        size = abs(dx or dy)
        if not size:
            continue
        for length in (.15, .16):
            cmd = (length, 1., 0.)
            yield tid, plan(f"{label(tid)}_{length:.2f}_1.00", tid, cmd, 245)
        # 泛化指令独立验收。正式抽样仅使用已验收的联合点。
        for length, hz in ((.12, .85), (.20, 1.10)):
            cmd = (length, hz, 0.)
            yield tid, plan(f"{label(tid)}_{length:.2f}_{hz:.2f}", tid, cmd, 245)


def verify_generator(cpu, target, path, selected=None):
    panels = [(tid, c) for tid, c in candidates() if selected is None or label(tid) in selected]
    if not panels:
        raise ValueError("坡面目录为空")
    rows = []
    for start in range(0, len(panels), 20):
        subset = panels[start:start+20]
        generator, data, rejected = generate(cpu, [c for _, c in subset], target,
                                             generator_type=RefinedTerrainGenerator)
        failures = {x.environment:x for x in generator.failures()}
        for i, (tid, c) in enumerate(subset):
            head = int(generator.ring.head[i])
            error = failures.get(i)
            d = {k: (v if k in ("surface", "limits") else v[:c.end+1]) for k, v in data.get(c.name, {}).items()}
            checks = validate_reference(cpu.tasks.robot, d, c, actual_root=True) if len(d.get("time", ())) > 1 else {}
            ok = head == c.end and i not in rejected and not error and checks.get("kinematics") == 1
            rows.append(dict(case=c.name, terrain=tid, step_length=c.command[0], frequency=c.command[1],
                             yaw=0., consumed=head, expected=c.end, passed=int(ok),
                             reason=error.reason.name if error else rejected.get(i, ""),
                             tick=error.tick if error else "", **checks))
        write_csv(path, rows)
        print(f"已验收 {len(rows)}/{len(panels)} 个坡面指令，{sum(row['passed'] for row in rows)} 个通过", flush=True)


def origins(device):
    # 统一世界碰撞体，复位时只移动各环境的局部原点和机器人。
    o = [[26.*(i%3), 8.*(i//3), 0.] for i in range(len(TERRAINS))]
    return torch.tensor(o, device=device, dtype=torch.float32)


def scene_config(count, *, tile_origins=None, half_length=TILE_HALF_LENGTH, flat_half_width=TILE_HALF_WIDTH):
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg
    from scipy.spatial.transform import Rotation
    from supermimic.env import TrackingSceneCfg

    scene = TrackingSceneCfg(num_envs=count, env_spacing=0., replicate_physics=True)
    scene.ground = None
    points=origins("cpu").numpy() if tile_origins is None else tile_origins
    for tid, (origin, constants) in enumerate(zip(points, surfaces(), strict=True)):
        dx, dy = constants[3:5]
        normal = np.array([-dx,-dy,1.]); normal /= np.linalg.norm(normal)
        axis = np.cross([0., 0., 1.], normal)
        angle = np.arctan2(np.linalg.norm(axis), normal[2])
        rotation = Rotation.from_rotvec(axis*(angle/max(np.linalg.norm(axis), 1e-12))).as_quat()
        p = origin-.25*normal
        collision = sim.CollisionPropertiesCfg()
        cfg = AssetBaseCfg(prim_path=f"/World/m73_tile_{tid}",
                           spawn=sim.CuboidCfg(size=(2*half_length,2*(flat_half_width if tid==0 else TILE_HALF_WIDTH),.5),
                                               collision_props=collision),
                           init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(p), rot=tuple(rotation)))
        setattr(scene, f"tile_{tid}", cfg)
    return scene


def audit_geometry(sim):
    import warp as wp

    model = sim.physics.get_model()
    poses = wp.to_torch(model.shape_transform).cpu().numpy()
    sizes = wp.to_torch(model.shape_scale).cpu().numpy()
    labels = model.shape_label
    errors = []
    for i, (origin, s) in enumerate(zip(sim.tile_origins[:len(TERRAINS)].cpu().numpy(), surfaces(), strict=True)):
        prefix = f"/World/m73_tile_{i}/"
        indices = [j for j, name in enumerate(labels) if prefix in name]
        if len(indices) != 1:
            raise RuntimeError(f"Newton 场地 {i} 的碰撞体数量错误")
        j, = indices
        n = surface_normal(poses[j, [6,3,4,5]].astype(np.float64))
        height = poses[j, :3]+n*sizes[j, 2]
        want = np.array([-s[3],-s[4],1.]); want /= np.linalg.norm(want)
        errors.append(max(np.linalg.norm(height-origin), np.linalg.norm(n-want)))
    if max(errors) > 2e-5:
        raise RuntimeError(f"Newton 场地与 Generator 不一致，最大误差 {max(errors):.6g}")
    return max(errors)
