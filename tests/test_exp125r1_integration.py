"""Zero-physical-GS driver wiring and saved-queue recovery.

Historical state/rho rows below are interface fixtures with newly sampled D
actions. They are NOT causal training evidence for those unexecuted actions.
Real historical prediction evidence uses original behavior records in the
separate preregistered replay. No test advances the simulator or calls
physical_step. Every generated artifact is beneath EXP125R1.
"""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import cloudpickle
import numpy as np
import pytest
import torch

from scripts import exp125_train as driver
from scripts.exp125r1_value_replay import tensor_state
from edge_joint.system_scheduler import EventCreditLedger, central_state125


SOURCE=Path('runs/results/EXP124/macro_experience/train.C.20320111.jsonl.gz')


def history(count=24):
    if not SOURCE.exists():
        pytest.skip('Protected factual history missing')
    result=[]
    with gzip.open(SOURCE,'rt',encoding='utf8') as stream:
        for line in stream:
            result.append(json.loads(line))
            if len(result)==count:break
    assert len(result)==count
    return result


def output_root(monkeypatch,name):
    root=Path('runs/results/EXP125R1/zero_gs')/name
    root.mkdir(parents=True,exist_ok=True)
    monkeypatch.setattr(driver,'ROOT',root)
    monkeypatch.setattr(driver.r,'ROOT',root)
    monkeypatch.setattr(driver.r.io,'LOG',root/'io_events.jsonl')
    (root/'physical_budget.json').write_text(json.dumps(dict(D=0,S=0,T=0,
        jobs={'zero-gs':0},completed_jobs={'zero-gs':0})),encoding='utf8')
    return root


def fixture_block(learner,original):
    """Use complete real graph states but synthetic unexecuted policy choices."""
    block=[]
    for row in original:
        state=tensor_state(row['before'])
        after=tensor_state(row['after'])
        with torch.no_grad():
            draw=learner.d.sample(state,learner.drng,deterministic=False)
            layout=learner.d.decode(draw,state,time_limit=30.)
            logp=float(learner.d.log_prob(state,draw['latent']))
        block.append(dict(state=state,after=after,candidate=layout.matrix,
            latent=draw['latent'],logp=logp,baseline=learner.value.value(state),
            action=1 if row['period']==1 else 0,rho=float(row['rho']),
            world=row['world'],period=row['period'],global_gs=row['global_gs'],
            terminal=row['terminal'],D_version=learner.d_updates,
            S_version=learner.s.version,T_version=learner.value.updates,
            fixture='synthetic actions on historical states; not physical reward evidence'))
    return block


def test_actual_driver_revises_history_uses_only_fresh_actor_and_preserves_keep(monkeypatch):
    torch.set_num_threads(1)
    root=output_root(monkeypatch,'driver_credit_interface')
    learner=driver.Learners(20350101)
    original=history()
    logs=[];first_target=None
    for start in (0,8,16):
        learner.pending=fixture_block(learner,original[start:start+8])
        learner.gs=start+8
        observed=learner.pending[0]['state']
        before=learner.value.value(observed)
        out=driver.update_macro({},learner,'zero-gs',terminal=False)
        assert out['unique_candidates']==8
        assert len(out['credits'])==8
        assert out['rejected_candidates']==(7 if start==0 else 8)
        assert out['value']['retained_samples']==start+8
        assert out['value']['newly_admitted']==8
        assert out['D_parameter_delta']>0 and out['value']['parameter_delta']>0
        assert learner.value.value(observed)!=before
        assert not learner.pending and learner.d_updates==start//8+1
        if start==0:
            first_target=learner.value.last_target_audit[0]['target']
        else:
            assert learner.value.last_target_audit[0]['target']!=first_target
            assert learner.value.last_target_audit[0]['prefix_steps']==start+8
            assert out['value']['revised_prior_samples']==start
        logs.append(out)
    assert learner.value.ledger.unique_samples==24
    assert learner.value.samples==8+16+24
    assert learner.value.moment_count==24
    assert len(learner.value.ledger.entries)==24
    evidence=dict(physical_GS=0,source=str(SOURCE),source_sha256=driver.r.sha(SOURCE),
        interpretation='Driver interface fixtures; unexecuted new candidates do not have causal physical labels',
        blocks=[dict(gs=x['gs'],actor_samples=x['unique_candidates'],rejected=x['rejected_candidates'],
            critic_presentations=x['value']['actual_samples'],revised=x['value']['revised_prior_samples'],
            target_revision_MAE=x['value']['target_revision_MAE']) for x in logs])
    (root/'summary.json').write_text(json.dumps(evidence,indent=2),encoding='utf8')


def test_stale_actor_or_timing_version_is_rejected_before_any_critic_mutation(monkeypatch):
    torch.set_num_threads(1)
    output_root(monkeypatch,'stale_behavior_interface')
    learner=driver.Learners(20350101)
    base=fixture_block(learner,history(8))
    for cause in ('D_version','T_version','logp'):
        learner.pending=deepcopy(base);learner.gs=8
        for row in learner.pending:
            row[cause]+=1
        before=driver.tree_digest(learner.value.state())
        with pytest.raises(AssertionError):
            driver.update_macro({},learner,'zero-gs',terminal=False)
        assert driver.tree_digest(learner.value.state())==before
        assert learner.d_updates==0 and learner.value.updates==0


def test_full_recovery_preserves_real_queue_and_live_return_credit(monkeypatch):
    source=Path('runs/results/EXP124/diagnostic_snapshots/eval.test.C.20320111.gs336.p9.pt')
    if not source.exists():pytest.skip('Protected physical snapshot missing')
    torch.set_num_threads(1)
    raw=torch.load(source,map_location='cpu',weights_only=False)
    world=cloudpickle.loads(raw['physical'])['state'];e,sim=world['e'],world['sim']
    original_events=sim.events;original_time=sim.now
    root=output_root(monkeypatch,'complete_restore_interface')
    protocol=root/'protocol.json'
    protocol.write_text('{"identity":"zero_GS_recovery_fixture"}',encoding='utf8')
    seal=dict(protocol_sha256=driver.r.sha(protocol),files={
        p:driver.r.sha(p) for p in ('scripts/exp125_train.py','edge_joint/core_value.py','edge_joint/long_credit.py')})
    (root/'execution_seal.json').write_text(json.dumps(seal),encoding='utf8')
    learner=driver.Learners(20350101);learner.begin_world(world)
    # Actual old behavior records, no actor update and no physical advancement.
    original=history(8)
    learner.value.ingest_block([dict(state=tensor_state(x['before']),after=tensor_state(x['after']),
        candidate=np.asarray(x['candidate'],bool),action=x['T_action'],rho=x['rho'],
        world=x['world'],period=x['period'],terminal=x['terminal'],global_gs=x['global_gs'],
        versions=[x['D_version'],x['S_version'],x['T_version']]) for x in original])
    learner.s.ledger=EventCreditLedger.from_observed_simulator(sim,e.failure_penalty)
    learner.s.ledger.callback=learner.s._receive_credit
    current=next(r for r in sim.requests if r.finish is None and r.index<len(e.c.services[r.arrival.service]))
    central=central_state125(e,sim,current,9,learner.s.ledger)
    learner.s.set_test_context(time=sim.now,central=central,request=current.id,stage=current.index,
                              global_gs=9,train=True)
    obs,mask=sim.observation(current)
    learner.s.act(obs,mask,np.random.default_rng(23))
    learner.s.request_update()
    before=driver.tree_digest(learner.state())
    path=driver.save_recovery('zero-gs',world,learner)
    assert path.exists() and sim.events==original_events and sim.now==original_time
    restored=driver.Learners(20350101)
    restored_world=driver.restore_recovery('zero-gs',restored)
    assert driver.tree_digest(restored.state())==before
    assert restored.value.ledger.unique_samples==8 and len(restored.value.ledger.entries)==8
    assert restored_world['sim'].events==original_events and restored_world['sim'].now==original_time
    assert restored.s.pending.request==current.id and restored.s.update_due
    assert restored.s.ledger.audit()==learner.s.ledger.audit()
    assert restored_world['sim'].scheduler is None and restored_world['sim']._system_agent is None
    assert len(restored_world['sim'].heap)==len(sim.heap)
    assert restored.drng.random()==learner.drng.random()
    assert restored.trng.random()==learner.trng.random()


def test_prepare_calls_new_actor_decoder_and_values_without_physical_advance(monkeypatch):
    source=Path('runs/results/EXP124/diagnostic_snapshots/eval.test.C.20320111.gs336.p9.pt')
    if not source.exists():pytest.skip('Protected physical snapshot missing')
    torch.set_num_threads(1)
    output_root(monkeypatch,'prepare_interface')
    raw=torch.load(source,map_location='cpu',weights_only=False)
    world=cloudpickle.loads(raw['physical'])['state']
    learner=driver.Learners(20350101)
    before=(world['sim'].events,world['sim'].now,len(world['sim'].heap))
    prepared=driver.prepare(world,learner,train=False)
    assert before==(world['sim'].events,world['sim'].now,len(world['sim'].heap))
    assert prepared['candidate'].shape==(28,32)
    assert prepared['inference']=='registered_stochastic'
    assert abs(float(learner.d.log_prob(prepared['state'],prepared['latent']).detach())-prepared['logp'])<1e-4
    np.testing.assert_array_equal(prepared['q'],learner.value.q_values(prepared['state'],prepared['candidate']))
    assert prepared['D_version']==0 and prepared['T_version']==0
    assert np.isfinite(prepared['cpu_audit']['rho_with_committed'])
    assert prepared['solve_seconds']>0
