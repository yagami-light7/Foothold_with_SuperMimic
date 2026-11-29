"""验证异构连续 Episode 的发布时钟、未来窗和运动学质量。"""

from time import perf_counter

import torch

from roban_motion.m311_online import ReferenceFrame
from roban_motion.m312_bench import configuration
from roban_motion.m313_training import pack_initial

from ..motion import CONTROL_DT as DT
from ..rotations import mat_to_quat
from .m60_task import FUTURE, load_source, solver
from .m60_training import DEVICE, update_info
from .m61_generator import _geometry, _sample
from .m61_sampling import GRID, PREPARE, continuous
from .m61_task import CountedGenerator, solver_stats
from .m621_task import KIND_FIELD, MAX_TICK, MIN_TICK, config_for


@torch.no_grad()
def generator_check(out, root, cpu=None):
    seed = 62107
    commands = (*GRID, *map(tuple, continuous(15, seed).tolist()))
    _, _, motion, _ = load_source('online', config_for(), DEVICE, root)
    g = CountedGenerator(cpu or solver(), len(commands), DEVICE)
    ids = g.envs
    cmd = g.fk.tensor(commands)
    end = torch.linspace(MIN_TICK, MAX_TICK, len(ids), device=DEVICE).round().long()
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    end = end[torch.randperm(len(ids), device=DEVICE, generator=rng)]
    start = motion.ref_state(motion.clip_start[0].expand_as(ids))
    at = perf_counter()
    g.reset(ids, pack_initial(g, start, ids, mat_to_quat), cmd)
    ready = g.ensure_future()
    frames, kinds, lookahead = {}, [], []
    available = g.ring.frames.data[ReferenceFrame._fields.index('quality')]
    offsets = torch.arange(FUTURE+1, device=DEVICE)
    for tick in range(MAX_TICK+1):
        head = g.ring.head.clone()
        for key, value in _sample(g, ids, head).items():
            frames.setdefault(key, []).append(value)
        kinds.append(g.gait_history.data[KIND_FIELD][ids, head.remainder(g.ring.capacity)])
        wanted = head[:, None]+offsets
        slots = wanted.remainder(g.ring.capacity)
        # 核对真实发布标记与逻辑帧号，不能用物理槽号代替版本。
        window = (g.ring.slot_tick[ids[:, None], slots] == wanted) & available[ids[:, None], slots]
        lookahead.append(torch.where(tick == end, window.all(-1), True))
        if tick < MAX_TICK:
            g.step_training(ready & (head < end), refill=False)
            ready = g.ensure_future()
    data = {key: torch.stack(values) for key, values in frames.items()}
    data['lookahead'] = torch.stack(lookahead)
    data['kind'] = torch.stack(kinds)
    mask = torch.arange(MAX_TICK+1, device=DEVICE)[:, None] <= end
    _geometry(g, data, mask)
    arrays = {k: a.cpu() for k, a in data.items() if k != 'solution'}
    joint = g.solver.original
    lo, hi = joint.lower[g.fk.motor].cpu(), joint.upper[g.fk.motor].cpu()
    speed = g.fk.speed_limit.cpu()
    quality = configuration()
    rows = []
    for i, (requested, limit, head, failure) in enumerate(zip(commands, end.tolist(), g.ring.head.tolist(),
                                                              g.failure.tolist(), strict=True)):
        x = {k: a[:head+1, i] for k, a in arrays.items()}
        contact = x['contact']
        land, side = (~contact[:-1] & contact[1:]).nonzero(as_tuple=True)
        land = land+1
        step_count = torch.arange(len(land))
        timing = (land-PREPARE-(step_count.double()+1)*50/requested[1]).abs()
        stance = contact[:-1] & contact[1:]
        drift = x['foot'].diff(dim=0).norm(dim=-1)[stance]
        clearances = []
        lifts, lifted_feet = (contact[:-1] & ~contact[1:]).nonzero(as_tuple=True)
        for t, foot in zip(lifts.tolist(), lifted_feet.tolist(), strict=True):
            landing = land[(land > t) & (side == foot)]
            if len(landing):
                stop = int(landing[0])
                clearances.append(float(x['foot'][t:stop+1, foot, 2].max()-x['foot'][t, foot, 2]))
        phase_change = x['phase'].diff(dim=0)
        movement = x['effective'][x['effective'][:, 0] > 0.]
        command_error = float((movement-movement.new_tensor(requested)).abs().max()) if len(movement) else None
        metrics = dict(case=f'G{i:02d}' if i < len(GRID) else f'R{i-len(GRID):02d}', command=list(requested),
                       seconds=limit*DT, last_frame=head, steps=len(land), failure_code=failure,
                       command_error=command_error,
                       effective_frequency_hz=(len(land)-1)/(float(land[-1]-land[0])*DT) if len(land) > 1 else None,
                       timing_ticks=float(timing.max()) if len(timing) else None,
                       phase_increment_min=float(phase_change.min()) if head else None,
                       phase_increment_max=float(phase_change.max()) if head else None,
                       position_m=float(x['ep'].max()), orientation_rad=float(x['er'].max()),
                       stance_drift_m=float(drift.max()) if len(drift) else None,
                       swing_clearance_m=min(clearances) if clearances else None,
                       root_step_m=float(x['p'].diff(dim=0).norm(dim=-1).max()) if head else None,
                       root_velocity_jump_mps=float(x['root_v'].diff(dim=0).norm(dim=-1).max()) if head else None,
                       root_angular_rate_rad_s=float(x['root_w'].norm(dim=-1).max()),
                       ground_m=float(x['ground'].min()), collision_m=float(x['collision'].max()),
                       margin_rad=float(torch.minimum(x['q']-lo, hi-x['q']).min()),
                       speed_margin_rad_s=float((speed-x['qd'].abs()).min()))
        checks = dict(window=head == limit and bool(x['lookahead'].all()) and not failure,
                      path=bool(x['quality'].all()) and bool((x['kind'] != 3).all()) and
                      command_error is not None and command_error <= 1e-9,
                      clock=len(land) > 0 and float(timing.max()) <= .501 and
                      bool((side == step_count % 2).all()) and bool((x['actual_contact'] == contact).all()) and
                      metrics['phase_increment_min'] >= -1e-8,
                      foot=metrics['position_m'] <= quality['position_limit_m'] and
                      metrics['orientation_rad'] <= quality['orientation_limit_rad'] and
                      metrics['stance_drift_m'] is not None and metrics['stance_drift_m'] <= quality['stance_drift_limit_m'],
                      geometry=metrics['ground_m'] >= -.001 and
                      metrics['collision_m'] <= g.solver.geometry.depth_tolerance,
                      joint=metrics['margin_rad'] >= -1e-7 and metrics['speed_margin_rad_s'] >= -1e-5)
        rows.append(metrics | dict(failed_checks=[key for key, passed in checks.items() if not passed]))
    result = dict(seed=seed, cases=len(rows), grid=len(GRID), random=len(rows)-len(GRID),
                  seconds=perf_counter()-at, future_nodes=FUTURE+1,
                  failures=[r['case'] for r in rows if r['failed_checks']], rows=rows,
                  **solver_stats(g, int(mask.sum())))
    update_info(out/'preflight.json', 'generator', result)
    print(f'长段 Generator {len(rows)-len(result["failures"])}/{len(rows)}，'
          f'无效节点 {result["invalid_reference_nodes"]}，{result["seconds"]:.1f} s', flush=True)
    return result
