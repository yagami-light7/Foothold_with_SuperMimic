"""本地真实 Newton 复位对照。仅输出汇总，不写权重或逐步日志。"""

import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from .m3_11 import PROJECT
from .m833_learner import setup
from .m833_sync import sample_command


def state(env, ids):
    """记录未来推进需要的实际张量，包含设备上的物理复位结果。"""
    p = env.pmg
    g = p.generator
    values = {}
    for name, obj, keys in (
        ("env", env, "history episodes ep_step last_contact task_category source_category"),
        ("sim", env.sim, "xi a_prev a_prev2 startup_q"),
        ("provider", env.provider, "episode"),
        ("ring", g.ring, "slot_tick slot_version episode revision head tail"),
        ("generator", g, "motion_version motion_failure failure_tick failure_version failure_detail "
                         "initialized toes standing preview_versions preview_tail external_after "
                         "stitch_tick stitch planned request terrain_ids"),
    ):
        for key in keys.split():
            values[f"{name}.{key}"] = getattr(obj, key)[ids]
    for key, value in vars(p.pool).items():
        if torch.is_tensor(value):
            values[f"pool.{key}"] = value[ids]
    for slot in (g.ring.frames, g.feet_history, g.anchors, g.support_history, g.trajectory,
                 g.gait_history, g.schedule):
        for field, data in zip(slot.kind._fields, slot.data, strict=True):
            values[f"{slot.kind.__name__}.{field}"] = data[ids]
    for i, value in enumerate(env._sim_state()):
        values[f"physics.{i}"] = value[ids]
    return values


def compare(before, after):
    maximum = 0.
    for name, x in before.items():
        y = after[name]
        if not torch.equal(x, y):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-9 if x.is_floating_point() else 0,
                                       msg=lambda m: f"{name} {m}")
            maximum = max(maximum, float((x - y).abs().max()))
    return maximum


def timed(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    fn()
    torch.cuda.synchronize()
    return 1000 * (perf_counter() - start)


def summary(values):
    if not values:
        return "无样本"
    return "/".join(f"{x:.2f}" for x in (np.mean(values), *np.percentile(values, [50, 95])))


@torch.no_grad()
def paired(env, repeats, *, rank=None):
    p = env.pmg
    g, fast = p.generator, p.reset_solver
    assert fast is not None
    rng = np.random.default_rng(83371)
    # 交替先后次序。两次都清除派生缓存，避免回拨版本后命中上一次计算结果。
    counters = (env.episodes, env.provider.episode, g.ring.episode, g.ring.revision,
                p.pool.next_support_id, p.pool.terrain_version)
    results = {}
    for name, n in (("站立", 1), ("待提交", 1), ("即时提交", 1), ("课程", 1),
                    ("双行", 2), ("混合", 4), ("整批", env.num_envs)):
        rounds = repeats if n <= 2 else min(repeats, 5)
        times = [[], []]
        error = 0.
        submitted = 0
        for j in range(rounds + 1):
            ids = g.envs if n == env.num_envs else g.envs[1:2*n:2].flip(0)
            env.curriculum.stage = 2 + 2 * (j % 2)
            specs = None
            if name not in ("整批", "课程"):
                specs = [replace(sample_command(rng, 1 + (j+i) % 4, 4, 10, 0.),
                                 step_frequency=.70 if name == "待提交" else .90)
                         for i in range(n)]
                if name in ("站立", "混合"):
                    specs[-1] = None
            untouched = state(env, g.envs[:1]) if n < env.num_envs else {}
            initial = [x[ids] for x in counters]
            random = env.rng.bit_generator.state
            cuda = torch.cuda.get_rng_state()
            for index, mode in enumerate((j % 2, 1 - j % 2)):
                for x, v in zip(counters, initial, strict=True):
                    x[ids] = v
                env.rng.bit_generator.state = random
                torch.cuda.set_rng_state(cuda)
                env.provider.cache.tags[ids] = -1
                p.swing_cache.meta[ids] = -1
                p.reset_solver = fast if mode else None
                ms = timed(lambda: env.reset_envs(ids, specs=specs))
                if j:
                    times[mode].append(ms)
                result = state(env, ids)
                queues = [(p.env_specs[i], tuple(p.pending_steps[i]), tuple(p.submitted_steps[i]),
                           tuple(p.history_steps[i])) for i in ids.tolist()]
                if not index:
                    ref, plan = result, queues
                    rng_end, cuda_end = env.rng.bit_generator.state, torch.cuda.get_rng_state()
                else:
                    assert queues == plan and env.rng.bit_generator.state == rng_end
                    assert torch.equal(torch.cuda.get_rng_state(), cuda_end)
                    error = max(error, compare(ref, result))
                    if j:
                        submitted += sum(bool(row[2]) for row in queues)
                if untouched:
                    assert compare(untouched, state(env, g.envs[:1])) == 0
        print(name if rank is None else f"rank {rank} {name}", rounds, "已提交行数", submitted, "均值/P50/P95 ms",
              summary(times[0]), summary(times[1]), "最大误差", error, flush=True)
        results[name] = (times, error)
    p.reset_solver = fast
    return results


def rollout(learner, steps):
    """以相同频率在真实采集中插入复位，包含后续足步提交、补窗和快照写入。"""
    env = learner.env
    g = env.pmg.generator
    env.curriculum.stage = 4
    times, resets = [], []
    for i in range(steps + 20):
        before = env.episodes.clone()
        if i == 20:
            initial = env.valid_transitions

        def advance():
            if i % 4 == 1:
                row = (i // 4) % env.num_envs
                env.reset_envs(g.envs[row:row+1])
            info = env.step(learner.pi, action_noise=learner.tcfg["action_noise_explore"])
            if info["n_ref_fault"] or info["n_terrain_fault"]:
                raise RuntimeError(env.reason_counts)

        ms = timed(advance)
        assert torch.equal(g.ring.head, env.ep_step)
        assert torch.equal(env.provider.episode, env.episodes)
        if i >= 20:
            times.append(ms)
            resets.append(int((env.episodes != before).sum()))
    print("采集步", steps, "有效", env.valid_transitions - initial, "复位", sum(resets),
          "均值/P50/P95 ms", summary(times),
          "无复位", summary([v for v, n in zip(times, resets) if not n]),
          "含复位", summary([v for v, n in zip(times, resets) if n]), "故障统计", env.reason_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.batch < 8 or args.repeats < 1 or args.steps < 0 or (args.baseline and not args.steps):
        parser.error("环境数至少 8，重复次数为正，单独测原版请指定采集步数")
    torch.set_num_threads(1)
    learner = setup(PROJECT / "outputs/m8_3_3", args.batch, fast_reset=not args.baseline)
    try:
        print(torch.cuda.get_device_name(), args)
        if args.steps:
            rollout(learner, args.steps)
        else:
            paired(learner.env, args.repeats)
        print("Torch 分配/保留峰值 MiB", torch.cuda.max_memory_allocated() // 2**20,
              torch.cuda.max_memory_reserved() // 2**20)
    finally:
        learner.env.close()


if __name__ == "__main__":
    main()
