"""动态采样、命令生效及停滞门槛的 CPU 回归。"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ['SUPERMIMIC_ROBOT'] = 'roban'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch

from supermimic.integration import m622_evaluation as evaluation
from supermimic.integration.m61_sampling import HIGH, LOW, bins, commands, schedule
from supermimic.integration.m622_task import (
    ACTIVE_FIELD, RUN, CommandClock, changed_parameters, config_for, episode_id, episode_table, sample_episode)

from test_m61 import example


class Contracts(unittest.TestCase):
    def test_episode_categories_and_ticks(self):
        cfg=config_for()
        rng=torch.Generator().manual_seed(62201)
        mode,seconds,duration=sample_episode(20000,rng,cfg)
        torch.testing.assert_close(torch.bincount(mode)/len(mode),torch.tensor([.5,.25,.25]),atol=.012,rtol=0)
        self.assertGreaterEqual(float(seconds.min()),20.)
        self.assertLessEqual(float(seconds.max()),30.)
        self.assertEqual((int(duration.min()),int(duration.max())),(1000,1500))
        cmd,category,_=commands(len(mode),torch.Generator().manual_seed(50003))
        request=bins(*cmd[:,:2].T)
        offset,stride,lookup,ends,mapping=episode_table('cpu',cfg)
        clip,end=episode_id(mode,duration,schedule(cmd[:,1])[-1],category,request,offset,stride,cfg)
        for got,want in ((lookup[clip],mode),(ends[clip],end),(mapping[0][clip],request),(mapping[2][clip],category)):
            torch.testing.assert_close(got,want,atol=0,rtol=0)

    def test_changes_have_deadzone_and_all_directions(self):
        cfg=config_for()
        prev,_,_=commands(20000,torch.Generator().manual_seed(50003))
        new,k=changed_parameters(prev,torch.Generator().manual_seed(62207),cfg['command_min_delta'])
        delta=new[:,:2]-prev[:,:2]
        mask=torch.stack((k!=1,k!=0),-1)
        torch.testing.assert_close(torch.bincount(k)/len(k),torch.full((3,),1/3),atol=.012,rtol=0)
        self.assertTrue(bool((delta[~mask] == 0).all()))
        self.assertTrue(bool((delta.abs()[mask] >= new.new_tensor(cfg['command_min_delta']).expand_as(delta)[mask]-1e-12).all()))
        self.assertTrue(bool(((new[:,:2]>=new.new_tensor(LOW)) & (new[:,:2]<=new.new_tensor(HIGH))).all()))
        self.assertTrue(bool((new[:,2] == 0).all()))
        self.assertEqual(len(torch.unique(delta.sign().long(),dim=0)),8)

    def test_requested_and_published_do_not_count_as_effective(self):
        ref=torch.zeros((1,101,3),dtype=torch.float64)
        ring=SimpleNamespace(head=torch.tensor([200]),revision=torch.tensor([3]),capacity=101,
                             slot_version=torch.full((1,101),3),frames=SimpleNamespace(
                                 data=[None]*ACTIVE_FIELD+[ref]))
        def assign(ids,cmd):
            generator.request[ids]=cmd
        generator=SimpleNamespace(envs=torch.arange(1),future=86,protect=26,refill=10,ring=ring,
                                   request=torch.tensor([[.2,5/6,0.]],dtype=torch.float64),set_commands=assign)
        clock=CommandClock(generator,config_for())
        clock.reset(generator.envs,torch.tensor([1100]),torch.tensor([2]))
        clock.request(generator.envs)
        ring.revision+=1
        clock.published(generator.envs)
        ref[0,200%101]=generator.request[0]
        clock.consume(torch.ones(1,dtype=torch.bool))
        self.assertEqual(sum(clock.report()['effective']),0)
        ring.head+=30
        ref[0,230%101]=generator.request[0]
        ring.slot_version[0,230%101]=4
        clock.consume(torch.ones(1,dtype=torch.bool))
        self.assertEqual(sum(clock.report()['effective']),1)
        self.assertEqual(clock.report()['mean_delay_ms'],600.)
        clock.request(generator.envs)
        clock.reset(generator.envs,torch.tensor([1100]),torch.tensor([0]))
        self.assertEqual(sum(clock.report()['canceled']),1)

    def test_frozen_random_and_holdout_are_disjoint(self):
        periodic,final=evaluation.selection_cases(),evaluation.final_cases()
        keys=lambda groups:{c.seed for cases in groups.values() for c in cases}
        self.assertFalse(keys(periodic)&{c.seed for name,cases in final.items() if name.startswith('dynamic_') for c in cases})
        for name,rows in periodic.items():
            for row in rows:
                seq=getattr(row,'switches',())
                if name=='dynamic':
                    self.assertGreater(len(seq),2)
                    self.assertTrue(all(200<=b-a<=300 for a,b in zip([0]+[t for t,*_ in seq[:-1]],
                                                                     [t for t,*_ in seq],strict=True)))
                    self.assertGreaterEqual(row.steps-seq[-1][0],180)

    def test_a1750_is_a_candidate_even_if_quality_gates_fail(self):
        fixture=example()
        short=fixture['short']
        long=fixture['long']
        base=dict(dynamic=long,short=short,fixed=long,historical_dynamic=long)
        base.update(evaluation.scores(base))
        self.assertFalse(base['gate_passed'])
        self.assertEqual(evaluation.cycle(dict(monitor=base['rank'],stagnant=2,severe=0),
                                         base['rank'],1500)['stop'],False)
        self.assertEqual(evaluation.cycle(dict(monitor=base['rank'],stagnant=2,severe=0),
                                         base['rank'],2000)['stop_reason'],'stagnation')
        self.assertEqual(evaluation.cycle(dict(monitor=base['rank'],stagnant=0,severe=1),
                                         base['rank'],1000,severe=True)['stop_reason'],'severe_degradation')
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            ck=root/RUN/'checkpoints'
            ck.mkdir(parents=True)
            (ck/'initial.pt').write_text('A1750')
            (ck/'iter_0500.pt').write_text('candidate')
            (root/'preflight.json').write_text(json.dumps(dict(baseline=base)))
            def assess(_candidate,suites,*_):
                return dict(switches=[],missed=[],seconds={},latency={})|{k:base[k] for k in suites}
            with patch.object(evaluation,'solver',return_value=None),patch.object(evaluation,'assess',side_effect=assess):
                state=evaluation.periodic(root,root,500)
            self.assertEqual(state['stagnant'],1)
            self.assertEqual(state['best'],dict.fromkeys(evaluation.ALIASES,0))
            self.assertTrue((ck/'best_dynamic.pt').samefile(ck/'initial.pt'))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
