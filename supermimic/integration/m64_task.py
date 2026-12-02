"""在通过验收的指令目录上采样，并记录实际课程和回放分布。"""

from functools import partial

import torch

from .m61_sampling import ANCHORS
from .m63_task import SOURCES, DirectionClock, mode_of, setup_collector as setup_direction
from .m631_task import COLUMNS, IsolatedCollector, IsolatedReference
from .m64_domain import ExpansionTrainingGenerator, MODES


DOMAINS = ('old','mild','extended','edge')
COLUMNS = (*COLUMNS, *(f'domain_{tag}/{key}' for tag in DOMAINS for key in ('reset', *SOURCES)))


class Catalogue:
    def __init__(self, cfg, device):
        pool = cfg['train_catalogue']
        # 第二阶段允许步幅／步频边界，高偏航单列于第三阶段。
        full, interim, warm = [], [], []
        cap = cfg['expansion']['stage2_yaw_max']
        for mode in MODES:
            old,mild,extended,edge = pool[mode]
            bounded = [c for c in edge if c[2] <= cap]
            full.extend((old,mild,extended,edge))
            interim.extend((old,mild,extended+bounded,edge))
            warm.extend((old,mild,extended,bounded or extended))
        options = [*interim,*warm,*full]
        self.count = torch.tensor([len(x) for x in options], device=device).view(3,3,4)
        width = max(map(len,options))
        self.commands = torch.tensor([xs+[xs[0]]*(width-len(xs)) for xs in options], dtype=torch.float64,
                                     device=device).view(3,3,4,width,3)
        self.probabilities = self.commands.new_tensor(cfg['domain_probabilities']).cumsum(-1)
        self.probabilities[:,-1] = 1.

    def draw(self, mode, stage, rng, *, fraction, signs=None):
        random = torch.rand((len(mode),4), generator=rng, device=mode.device, dtype=torch.float64)
        band = (random[:, :1] >= self.probabilities[stage]).sum(-1)
        table = (stage==3).long()*(1+(random[:,3]<fraction).long())
        i = (random[:,1]*self.count[table,mode,band]).long()
        values = self.commands[table,mode,band,i]
        if signs is None:
            signs = torch.where(random[:,2]<.5, -1., 1.)
        return values*torch.stack((torch.ones_like(signs), torch.ones_like(signs), signs), dim=-1), band


class ExpansionClock(DirectionClock):
    def __init__(self, generator, cfg):
        super().__init__(generator,cfg)
        self.catalogue = Catalogue(cfg,generator.envs.device)
        self.stage = torch.zeros_like(generator.envs)
        self.fraction = 0.

    def request(self, ids):
        old = self.g.request[ids]
        source = mode_of(old)
        random = torch.rand((len(ids),3), generator=self.what, device=ids.device)
        same = random[:,0] < .40
        shift = 1+(random[:,1]>=.50).long()
        mode = torch.where(same,source,(source+shift).remainder(3))
        sign = torch.where(random[:,2]<.50,-1.,1.)
        # 同型改令保留同方向变速和反向两种机会。
        sign = torch.where(same & (source!=0), sign*old[:,2].sign(), sign)
        commands,_ = self.catalogue.draw(mode,self.stage[ids],self.what,fraction=self.fraction,signs=sign)
        unchanged = (commands==old).all(-1)
        if bool(unchanged.any()):
            fallback = (source[unchanged]+shift[unchanged]).remainder(3)
            commands[unchanged],_ = self.catalogue.draw(fallback,self.stage[ids][unchanged],self.what,
                                                         fraction=self.fraction,signs=sign[unchanged])
            mode[unchanged] = fallback
        self.enqueue(ids,commands,4*source+mode)


class ExpansionCollector(IsolatedCollector):
    isolate_physics = True

    def __init__(self, sim, runtime, original, learner, pars, timing, fault, *, diagnostic_expansion=False, **kwargs):
        ids = runtime.provider.envs
        self.episode_domain = torch.zeros_like(ids)
        self.replay_domain = ids.new_zeros((pars.buffer_steps, sim.N))
        self.domain_counts = {k: ids.new_zeros((4,4)) for k in ('reset', *SOURCES)}
        self.physics_failures = 0
        self.diagnostic_expansion = diagnostic_expansion
        super().__init__(sim,runtime,original,learner,pars,timing,fault,**kwargs)

    @property
    def fraction(self):
        if self.diagnostic_expansion and self.stage==3:
            return 1.
        return min(1., max(0., (self.joint-self.stage_start)/500)) if self.stage==3 else 0.

    def set_training_phase(self,joint,actor):
        super().set_training_phase(joint,actor)
        self.ref.clock.fraction = self.fraction

    def reset_commands(self, ids, kind, initial_kind, draw):
        clock = self.ref.clock
        clock.stage[ids] = self.stage
        commands, band = clock.catalogue.draw(initial_kind,clock.stage[ids],self.recorder,fraction=self.fraction)
        anchor = (commands[:, None] == commands.new_tensor(ANCHORS)).all(-1)
        initial = anchor.long().argmax(-1)
        self.episode_domain[ids] = band
        self.domain_counts['reset'][self.stage].scatter_add_(0,band,torch.ones_like(band))
        return commands, initial

    def record_domains(self,name,clips,domain,weights=None):
        stage = self.clip_stages[clips.clamp_min(0)]
        weight = torch.ones_like(domain) if weights is None else weights.long()
        self.domain_counts[name].flatten().scatter_add_(0,(4*stage+domain).flatten(),weight.flatten())

    def record_transition(self,ticket,f,end,fall,terms,*,timeout=None,valid=None):
        super().record_transition(ticket,f,end,fall,terms,timeout=timeout,valid=valid)
        self.replay_domain[(self.replay.ptr-1)%self.pars.buffer_steps].copy_(self.episode_domain)
        self.record_domains('transition',ticket.clip,self.episode_domain,valid)

    def record_isolated_physics(self,before,after,action,target,ticket,rows):
        self.physics_failures += len(rows)
        self.save_fault(before,after,action,target,ticket,'Newton 可恢复异常，已剔除该行并复位',
                        rows=rows,invalid=rows.tolist(),phase='physics_isolated',
                        commands=self.ref.generator.request[rows].tolist())

    def record_sample(self,name,clips,weights=None,*,index,actor=True):
        super().record_sample(name,clips,weights,index=index,actor=actor)
        domain = self.replay_domain[index]
        if name=='wm':
            self.record_domains('wm',clips,domain,weights)
            self.record_domains('wm_window',clips[:,0],domain[:,0])
        else:
            self.record_domains('critic',clips,domain)
            if actor:
                self.record_domains('actor',clips,domain)

    def sampling_state(self):
        return super().sampling_state() | dict(domain_counts=self.domain_counts,physics_failures=self.physics_failures)

    def restore_sampling(self,saved):
        super().restore_sampling(saved)
        for key,x in self.domain_counts.items():
            x.copy_(saved['domain_counts'][key])
        self.ref.clock.fraction = self.fraction
        self.physics_failures = saved['physics_failures']

    def metrics(self):
        result = super().metrics()
        counts = {k:x.tolist() for k,x in self.domain_counts.items()}
        result['gait_distribution']['reset_domain_counts'] = counts
        result['physics_failures'] = self.physics_failures
        result['gait_distribution']['failure_counters']['physics_failures'] = self.physics_failures
        result.update({f'domain_{tag}/{k}':sum(row[i] for row in vals)
                       for k,vals in counts.items() for i,tag in enumerate(DOMAINS)})
        return result


def setup_collector(sim, motion, original, ck, pars, cfg, cpu, timing, fault, solver_torque, *,
                    start_stage=0, diagnostics=False):
    reference = partial(IsolatedReference, sim=sim, fault_directory=None if diagnostics or not fault
                        else fault.parent/'reference_faults')
    collector = partial(ExpansionCollector,diagnostic_expansion=diagnostics)
    return setup_direction(sim,motion,original,ck,pars,cfg,cpu,timing,fault,solver_torque,
                           start_stage=start_stage,reference_type=reference,collector_type=collector,
                           generator_class=ExpansionTrainingGenerator,clock_type=ExpansionClock)
