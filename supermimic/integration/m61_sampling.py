"""M6.1 的步态抽样和有限任务时钟。"""

import torch

from ..motion import CONTROL_DT


ANCHORS = ((.14, 5/6, 0.), (.17, 1., 0.), (.20, 10/9, 0.))
LOW = ANCHORS[0][:2]
HIGH = ANCHORS[2][:2]
N_BINS = 7
PREPARE = round(.40/CONTROL_DT)
TAIL = round(.80/CONTROL_DT)
MIN_END, MAX_END = PREPARE+4*45+TAIL, PREPARE+4*60+TAIL
N_DURATIONS = MAX_END-MIN_END+1
GRID = tuple((LOW[0]+(HIGH[0]-LOW[0])*i/6, LOW[1]+(HIGH[1]-LOW[1])*j/6, 0.)
             for j in range(7) for i in range(7))


def uniform(draw):
    low, high = draw.new_tensor(LOW), draw.new_tensor(HIGH)
    return torch.cat((low+(high-low)*draw, draw.new_zeros((len(draw), 1))), dim=-1)


def commands(n, rng, *, fixed=False, catalogue=None):
    values = torch.rand((n, 3), device=rng.device, generator=rng, dtype=torch.float64)
    anchors = values.new_tensor(ANCHORS)
    slot = (values[:, 0]*(3 if fixed else 15)).long()
    category = slot.clamp_max(3)
    if catalogue is None:
        random = uniform(values[:, 1:])
        ids = category
    else:
        ids = torch.where(category < 3, category, 3+(values[:, 1]*(len(catalogue)-3)).long())
        random = catalogue[ids]
    selected = torch.where((category < 3)[:, None], anchors[category.clamp_max(2)], random)
    return selected, category, ids


def continuous(n, seed, *, device='cpu'):
    rng = torch.Generator(device=device).manual_seed(seed)
    return uniform(torch.rand((n, 2), device=device, dtype=torch.float64, generator=rng))


def schedule(frequency):
    # 与 BatchedGait 相同，四次交替落脚都保留上一拍的取整余量。
    units = 50./frequency
    remainder = torch.zeros_like(units)
    periods = []
    for _ in range(4):
        ideal = units+remainder
        ticks = ideal.round()
        periods.append(ticks.long())
        remainder = ideal-ticks
    periods = torch.stack(periods, -1)
    touchdown = PREPARE+periods.cumsum(-1)
    swing = (periods*.8).round().long()
    return touchdown-swing, touchdown, touchdown[..., -1]+TAIL


def frequency_at_end(end):
    return (4./CONTROL_DT)/(end.to(torch.float64)-PREPARE-TAIL)


def bins(length, frequency):
    x = ((length-LOW[0])/(HIGH[0]-LOW[0])*N_BINS).long().clamp(0, N_BINS-1)
    y = ((frequency-LOW[1])/(HIGH[1]-LOW[1])*N_BINS).long().clamp(0, N_BINS-1)
    return y*N_BINS+x


def episode_ids(category, bin_id, end):
    # ID 仅编码不可变的终止帧和统计分箱，任意两轮都可安全复用快照索引。
    return torch.where(category < 3, category, 3+bin_id*N_DURATIONS+(end-MIN_END))


def episode_metadata(device):
    anchors = torch.tensor(ANCHORS, dtype=torch.float64, device=device)
    _, _, ends = schedule(anchors[:, 1])
    table = torch.arange(MIN_END, MAX_END+1, device=device)
    requested = torch.arange(N_BINS*N_BINS, device=device).repeat_interleave(N_DURATIONS)
    ends = torch.cat((ends, table.repeat(N_BINS*N_BINS)))
    requested = torch.cat((bins(*anchors[:, :2].T), requested))
    # 实际步频由四次落脚总帧数确定，步长由原 Planner 原样应用。
    applied_y = bins(torch.full_like(ends, LOW[0], dtype=torch.float64), frequency_at_end(ends))
    applied = applied_y+(requested % N_BINS)
    category = torch.full_like(ends, 3)
    category[:3] = torch.arange(3, device=device)
    return ends, requested, applied, category
