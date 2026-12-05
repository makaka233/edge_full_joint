"""Zero-GS harness semantics. No environment construction or run_until call."""
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import random
import os
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts import exp122_diagnosis as d


def request(i, arrival, finish):
    return NS(id=i, arrival=NS(time=arrival, user=100+i, service=0, access=2), finish=finish, index=0)


def row(period, completed, penalized, *, action='KEEP', holding=.1, switch=0):
    mean=float(np.mean(penalized))
    return dict(period=period,start=(period-1)*24.,end=period*24.,
        completed_delays=completed,penalized_delays=penalized,requests=len(penalized),
        completed=len(completed),censored=len(penalized)-len(completed),drops=0,
        e2e_completed=float(np.mean(completed)),e2e_penalized=mean,
        reward_raw=-10*mean-holding-switch,score_deadline=period*24.+8.,
        holding_cost=holding,switch_cost=switch,action=action,active_matrix='01',
        old_matrix='00' if action=='BOOTSTRAP' else '01',
        cpu=[dict(work_pending=1.)],wired=[dict(work_pending=.5)],backlog_out=1)


class DiagnosisZeroTests(unittest.TestCase):
    def test_json_publication_retry_serializes_once_and_is_bounded(self):
        base=d.ROOT/'zero_gs_publication_tests';base.mkdir(parents=True,exist_ok=True)
        real_replace=d.m.io.os.replace
        class Once:
            count=0
            def __str__(self):
                self.count+=1
                return 'same already serialized bytes'
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=d.Path(folder);target=root/'progress.json'
            attempts=[];value=Once()
            def locked_twice(src,dst):
                attempts.append((str(src),str(dst)))
                if len(attempts)<3:raise PermissionError('simulated reader lock')
                return real_replace(src,dst)
            with patch.object(d,'ROOT',root),patch.object(d.m.io.os,'replace',side_effect=locked_twice), \
                 patch.object(d.m.io.time,'sleep'),patch.object(d,'step') as physical,patch.object(d,'charge') as charge:
                d.write(target,dict(value=value))
                physical.assert_not_called();charge.assert_not_called()
            self.assertEqual(value.count,1)
            self.assertEqual(len(attempts),3)
            self.assertEqual(len({a[0] for a in attempts}),1)
            self.assertEqual(json.loads(target.read_text())['value'],'same already serialized bytes')
            committed=target.read_bytes()
            with patch.object(d,'ROOT',root),patch.object(d.m.io.os,'replace',side_effect=PermissionError('persistent lock')) as replace, \
                 patch.object(d.m.io.time,'sleep') as sleep,patch.object(d,'step') as physical,patch.object(d,'charge') as charge:
                with self.assertRaises(PermissionError):d.write(target,dict(value='new uncommitted'))
                self.assertEqual(replace.call_count,len(d.m.io.DELAYS)+1)
                self.assertEqual(sleep.call_count,len(d.m.io.DELAYS))
                physical.assert_not_called();charge.assert_not_called()
            self.assertEqual(target.read_bytes(),committed)
            self.assertTrue(any(b'new uncommitted' in f.read_bytes() for f in root.glob('*.tmp')))
            records=[json.loads(line) for line in (root/'io_events.jsonl').read_text().splitlines()]
            self.assertEqual(records[-1]['kind'],'save_failed')

    def test_json_publication_non_lock_error_is_not_retried(self):
        base=d.ROOT/'zero_gs_publication_tests';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=d.Path(folder);target=root/'progress.json'
            with patch.object(d,'ROOT',root),patch.object(d.m.io.os,'replace',side_effect=OSError('disk failure')) as replace, \
                 patch.object(d.m.io.time,'sleep') as sleep:
                with self.assertRaisesRegex(OSError,'disk failure'):d.write(target,dict(value=1))
                self.assertEqual(replace.call_count,1)
                sleep.assert_not_called()

    def test_result_cohort_denominator_and_original_score(self):
        # Request 1 finished after its original deadline: real completion and
        # penalized score intentionally differ, exactly as the original metrics.
        r1=row(1,[1.],[1.,33.],action='BOOTSTRAP',switch=.2)
        r2=row(2,[1.],[1.])
        sim=NS(requests=[request(0,0.,1.),request(1,1.,40.),request(2,24.,25.)],now=72.)
        s=dict(sim=sim,rows=[r1,r2,dict(period=3,start=48.,end=72.)],next_period=4)
        z=d.result(s)
        self.assertEqual(z['scored_periods'],[1,2])
        self.assertEqual(z['metrics']['requests'],3)
        self.assertAlmostEqual(z['metrics']['task_e2e'],41/3)
        self.assertAlmostEqual(z['metrics']['task_penalized'],35/3)
        self.assertAlmostEqual(z['metrics']['reward'],(-170.3-10.1)/2)
        self.assertAlmostEqual(z['metrics']['total'],.4)
        self.assertEqual(z['metrics']['censored'],1)
        self.assertEqual(z['observed_until'],72.)
        self.assertFalse(z['true_terminal'])
        exact=[[0,100,0.,0,2],[1,101,1.,0,2],[2,102,24.,0,2]]
        expected=hashlib.sha256(json.dumps(exact,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.assertEqual(z['request_identity'],expected)
        # Filtering scored cohorts must not silently replace the external trace.
        one=d.result(s,start=2,horizon=1)
        self.assertEqual(one['metrics']['requests'],1)
        self.assertEqual(one['request_identity'],z['request_identity'])

    def test_snapshot_restores_complete_graph_rng_without_scheduler(self):
        e=NS(label='world',queue=np.array([1.,2.]))
        sim=NS(env=e,requests=[request(0,1.,None)],scheduler=lambda: 'old agent')
        s=dict(e=e,sim=sim,ctx={'changed':3},rows=[],next_period=5)
        def fp(env,physical,context):
            self.assertIs(physical.env,env)
            return (env.queue.tolist(),physical.requests[0].id,context['changed'])
        old=sim.scheduler
        with patch.object(d.checkpoint,'physical_fingerprint',side_effect=fp):
            payload=d.snapshot(s)
            self.assertIs(sim.scheduler,old)
            expected=(random.random(),np.random.random())
            s2=d.restore(payload)
            self.assertEqual((random.random(),np.random.random()),expected)
            self.assertIsNone(s2['sim'].scheduler)
            self.assertIs(s2['e'],s2['sim'].env)
            self.assertIsNot(s2['sim'],sim)
            self.assertEqual(s2['next_period'],5)

    def test_snapshot_error_restores_scheduler(self):
        old=lambda:None
        s=dict(e=NS(),sim=NS(scheduler=old),ctx={})
        with patch.object(d.checkpoint,'physical_fingerprint',side_effect=RuntimeError('expected')):
            with self.assertRaisesRegex(RuntimeError,'expected'): d.snapshot(s)
        self.assertIs(s['sim'].scheduler,old)

    def test_step_no_extra_tail_or_world_advance(self):
        @dataclass
        class Cfg:
            freeze_ds:bool=False
        for period in (7,168):
            with self.subTest(period=period):
                old=NS(events=10,requests=[],active_requests=0,deployment=np.ones((28,32),bool))
                world=NS(advances=0)
                env=NS(w=world,spec=np.ones((28,2)),capacity=np.full((32,2),100.))
                s=dict(e=env,sim=old,ctx={},case={},rows=[],next_period=period)
                learner=NS(cfg=Cfg(),d=None,s=None,gate=None)
                calls=[]
                def physical_step(e,sim,ctx,p,case,model,prepared,action,finalize):
                    calls.append((p,action,finalize,model[0].freeze_ds))
                    if not finalize:e.w.advances+=1
                    sim.events+=3
                    return sim,dict(period=p),[request(1,0,None)]
                with patch.object(d.physics,'observation',return_value=dict(candidate=np.ones((28,32),bool))), \
                     patch.object(d.physics,'step',side_effect=physical_step),patch.object(d,'charge') as charged, \
                     patch.object(d,'append') as journal:
                    r=d.step(s,learner,'zero-only',action=0)
                self.assertEqual(journal.call_count,1)
                self.assertEqual(calls,[(period,0,period==168,True)])
                self.assertEqual(world.advances,int(period!=168))
                self.assertEqual(r['arrived_count'],1)
                self.assertEqual(charged.call_args_list[0].args[3],8 if period==168 else 0)
                self.assertEqual(charged.call_args_list[1].args[3],8 if period==168 else 0)
                self.assertEqual(s['next_period'],period+1)

    def test_horizon_metrics_frozen_at_H_plus_one_ordinary_window(self):
        # Call the orchestration with a completely fake state/step. It proves
        # where metrics are sampled, without simulating even one event or GS.
        from scripts import exp122_s_controls as controls
        state=dict(sim=NS(deployment=np.ones((28,32),bool)),e=NS(),ctx={},case={},
                   next_period=7,rows=[],calls=0)
        learner=NS(s=NS(),counts=lambda:{},state=lambda:{})
        output=[]
        def fake_step(s,*args,**kwargs):
            s['calls']+=1;s['next_period']+=1
            s['rows'].append(dict(period=s['next_period']-1,holding_cost=.1,switch_cost=0))
            return s['rows'][-1]
        def fake_result(s,start=1,horizon=None):
            return dict(metrics=dict(observed_after_steps=s['calls'],scored_horizon=horizon))
        with patch.object(controls,'scheduling_control',create=True,return_value=nullcontext(MagicMock(forced_count=0))), \
             patch.object(d,'load',return_value=(learner,{},{})),patch.object(d,'restore',return_value=state), \
             patch.object(d.Path,'read_bytes',return_value=b'fake'),patch.object(d.Path,'exists',return_value=False), \
             patch.object(d.checkpoint,'physical_fingerprint',return_value='opening'), \
             patch.object(d,'step',side_effect=fake_step),patch.object(d,'result',side_effect=fake_result), \
             patch.object(d,'pause_boundary'),patch.object(d,'verify_frozen'),patch.object(d,'sha',return_value='sha'), \
             patch.object(d,'write',side_effect=lambda path,z:output.append(z)):
            d.run_fork(20261113,'timing',7,'keep')
        self.assertEqual(output[-1]['horizons']['1']['observed_after_steps'],2)
        self.assertEqual(output[-1]['horizons']['4']['observed_after_steps'],5)
        self.assertEqual(output[-1]['horizons']['12']['observed_after_steps'],13)
        self.assertEqual(state['calls'],13)

    def test_worker_write_guard_rejects_historical_mutation(self):
        hooks=[]
        with patch.object(d.sys,'addaudithook',side_effect=hooks.append):
            d.write_guard()
        hook=hooks[0]
        allowed=str(d.ROOT/'test-only-log.json')
        protected='runs/results/EXP115/multi/seed20261113/models/last.pt'
        hook('open',(allowed,'w',os.O_WRONLY|os.O_CREAT))
        hook('open',(protected,'r',os.O_RDONLY))
        with self.assertRaises(PermissionError):hook('open',(protected,'w',os.O_WRONLY))
        with self.assertRaises(PermissionError):hook('os.remove',(protected,-1))
        with self.assertRaises(PermissionError):hook('os.rename',(allowed,protected,-1,-1))

    def test_frozen_guard_allows_action_counter_only(self):
        agent=NS(actions=4)
        learner=NS(s=agent,weight=1.)
        learner.state=lambda:dict(actions=agent.actions,weight=learner.weight)
        before=d.m.digest(learner.state())
        with patch.object(d,'restore_random'):
            agent.actions=99
            d.verify_frozen(learner,before,{},dict(S_actions=4))
            self.assertEqual(agent.actions,4)
            learner.weight=2.
            with self.assertRaisesRegex(AssertionError,'Learning state changed'):
                d.verify_frozen(learner,before,{},dict(S_actions=4))


if __name__=='__main__':
    unittest.main()
