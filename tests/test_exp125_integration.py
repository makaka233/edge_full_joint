"""Zero-GS interface audit: original-event hooks and full physical recovery.

No test calls physical_step or advances an event queue. Hook tests use isolated
stand-ins for inherited physics methods; recovery uses an already saved queue.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import json
import cloudpickle
import numpy as np
import pytest
import torch

from scripts import exp125_train as driver
from edge_joint.system_scheduler import EventCreditLedger, central_state125


def test_event_hooks_preserve_original_execution_order(monkeypatch):
    calls=[]
    ledger=NS(register_arrival=lambda r,t:calls.append(('arrival_credit',r.id,t)),
              complete=lambda r,t:calls.append(('completion_credit',r.id,t)))
    agent=NS(ledger=ledger,advance_credit=lambda t,after_events:calls.append(('boundary_credit',t,after_events)))
    sim=object.__new__(driver.ContinuousSimulator)
    sim._system_agent=agent;sim.requests=[];sim.now=0.
    def arrive(self,arrival):
        calls.append(('original_arrival',arrival.time))
        self.requests.append(NS(id=7,arrival=arrival,finish=None,index=0))
    def finish(self,r):
        calls.append(('original_stage_completion',r.index))
        if r.index==1:r.finish=self.now
        else:r.index+=1
    def run(self,end):
        calls.append(('original_run',end));self.now=end;return 'original_return'
    monkeypatch.setattr(driver.r.AuditedSimulator,'arrive',arrive)
    monkeypatch.setattr(driver.r.AuditedSimulator,'finish_stage',finish)
    monkeypatch.setattr(driver.r.AuditedSimulator,'run_until',run)
    sim.arrive(NS(time=0.));r=sim.requests[-1]
    sim.now=1.;sim.finish_stage(r)
    assert not any(x[0]=='completion_credit' for x in calls)
    sim.now=2.;sim.finish_stage(r)
    assert sim.run_until(24.)=='original_return'
    assert calls==[
        ('original_arrival',0.),('arrival_credit',7,0.),
        ('original_stage_completion',0),('original_stage_completion',1),
        ('completion_credit',7,2.),('original_run',24.),('boundary_credit',24.,True)]


def test_complete_recovery_keeps_saved_queue_ledger_rng_and_pending(monkeypatch):
    source=Path('runs/results/EXP124/diagnostic_snapshots/eval.test.C.20320111.gs336.p9.pt')
    if not source.exists():pytest.skip('Protected physical snapshot missing')
    torch.set_num_threads(1)
    raw=torch.load(source,map_location='cpu',weights_only=False)
    world=cloudpickle.loads(raw['physical'])['state'];e,sim=world['e'],world['sim']
    original_events=sim.events;original_time=sim.now
    root=Path('runs/results/EXP125/zero_gs/integration_restore')
    root.mkdir(parents=True,exist_ok=True)
    monkeypatch.setattr(driver,'ROOT',root);monkeypatch.setattr(driver.r,'ROOT',root)
    monkeypatch.setattr(driver.r.io,'LOG',root/'io_events.jsonl')
    protocol=root/'protocol.json';protocol.write_text('{"identity":"zero_GS_recovery_fixture"}',encoding='utf8')
    seal=dict(protocol_sha256=driver.r.sha(protocol),files={'scripts/exp125_train.py':driver.r.sha('scripts/exp125_train.py')})
    (root/'execution_seal.json').write_text(json.dumps(seal),encoding='utf8')
    (root/'physical_budget.json').write_text(json.dumps(dict(jobs={'zero-gs':0},completed_jobs={'zero-gs':0})),encoding='utf8')
    learner=driver.Learners(20350101);learner.begin_world(world)
    learner.s.ledger=EventCreditLedger.from_observed_simulator(sim,e.failure_penalty)
    learner.s.ledger.callback=learner.s._receive_credit
    current=next(r for r in sim.requests if r.finish is None and r.index<len(e.c.services[r.arrival.service]))
    central=central_state125(e,sim,current,9,learner.s.ledger)
    learner.s.set_test_context(time=sim.now,central=central,request=current.id,stage=current.index,
                              global_gs=9,train=True)
    obs,mask=sim.observation(current)
    learner.s.act(obs,mask,np.random.default_rng(23))
    learner.pending=[dict(latent=torch.arange(12,dtype=torch.float32),candidate=np.eye(4,dtype=bool),
                          state=dict(array=np.arange(8).reshape(2,4)),D_version=0,T_version=0)]
    learner.s.request_update()
    # This tests serialization only: no synthetic action is installed physically.
    before=driver.tree_digest(learner.state())
    path=driver.save_recovery('zero-gs',world,learner)
    assert path.exists() and sim.events==original_events and sim.now==original_time
    restored_learner=driver.Learners(20350101)
    restored_world=driver.restore_recovery('zero-gs',restored_learner)
    assert driver.tree_digest(restored_learner.state())==before
    assert restored_world['sim'].events==original_events and restored_world['sim'].now==original_time
    assert restored_learner.s.pending.request==current.id
    assert restored_learner.s.update_due
    assert restored_learner.s.ledger.audit()==learner.s.ledger.audit()
    assert restored_world['sim'].scheduler is None and restored_world['sim']._system_agent is None
    assert len(restored_world['sim'].heap)==len(sim.heap)
    assert restored_learner.drng.random()==learner.drng.random()
    assert restored_learner.trng.random()==learner.trng.random()


def test_frozen_evaluation_keeps_weights_and_credit_is_not_reused_for_training():
    from edge_joint.system_scheduler import DenseSystemSchedulingAgent, CENTRAL_DIM125
    learner=DenseSystemSchedulingAgent(1250);learner.begin_world('training');learner.attach_ledger(10.)
    evaluation=learner.for_evaluation();evaluation.begin_world('evaluation');evaluation.attach_ledger(10.)
    request=NS(id=1,arrival=NS(time=0.),finish=None)
    evaluation.ledger.register_arrival(request)
    before=driver.tree_digest(dict(actor=evaluation.online.state_dict(),value=evaluation.critic.state_dict()))
    evaluation.advance_credit(1.)
    evaluation.set_test_context(time=1.,central=np.zeros(CENTRAL_DIM125,np.float32),request=1,stage=0,global_gs=337,train=False)
    obs=np.ones((32,24),np.float32);mask=np.ones(32,bool)
    evaluation.act(obs,mask,np.random.default_rng(2));evaluation.publish_cost(.1,0,24.)
    assert evaluation.pending is None and not evaluation.buffer and evaluation.updates==0
    assert evaluation.assert_credit_identity()['prefix_no_action']<0
    assert learner.ledger.serial==0 and learner.pending is None
    assert driver.tree_digest(dict(actor=evaluation.online.state_dict(),value=evaluation.critic.state_dict()))==before
    with pytest.raises(ValueError,match='already'):evaluation.publish_cost(.1,0,24.)
