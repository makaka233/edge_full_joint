"""EXP125R2 actual entry and complete restoration, zero physical GS.

The driver-update test pairs newly sampled unexecuted D actions with archived
state/rho only as an interface fixture. The restore test combines an unchanged
real saved queue with a separate archived training ledger to test serialization
components; it is not claimed to be one historical physical rollout. Neither
fixture is evidence that a new candidate produced a favorable physical reward.
"""
from copy import deepcopy
from pathlib import Path
import gzip
import inspect
import importlib.util
import json
import cloudpickle
import numpy as np
import pytest
import torch

from scripts import exp125_train as driver
from scripts.exp125r1_value_replay import tensor_state
from edge_joint.causal_value import CONTEXT_KEY
from edge_joint.core_value import R2Value
from edge_joint.system_scheduler import EventCreditLedger, central_state125
from edge_joint.value_weighting import prefix_loss_weights

SOURCE=Path('runs/results/EXP124/macro_experience/train.C.20320111.jsonl.gz')
SNAPSHOT=Path('runs/results/EXP124/diagnostic_snapshots/eval.test.C.20320111.gs336.p9.pt')


def history(count=24):
    if not SOURCE.exists():pytest.skip('Protected factual history missing')
    with gzip.open(SOURCE,'rt',encoding='utf8') as stream:
        result=[json.loads(next(stream)) for _ in range(count)]
    return result


def output_root(monkeypatch,name):
    # Preserve the earlier concurrent-source seal rejection as negative
    # engineering evidence; validated runs use a distinct fixture directory.
    root=Path('runs/results/EXP125R2/zero_gs/integration_verified')/name
    root.mkdir(parents=True,exist_ok=True)
    monkeypatch.setattr(driver,'ROOT',root);monkeypatch.setattr(driver.r,'ROOT',root)
    monkeypatch.setattr(driver.r.io,'LOG',root/'io_events.jsonl')
    (root/'physical_budget.json').write_text(json.dumps(dict(D=0,S=0,T=0,
        jobs={'zero-gs':0},completed_jobs={'zero-gs':0})),encoding='utf8')
    return root


def fixture_block(learner,original):
    """Predict before observing current rho, then freeze factual after context."""
    block=[]
    for row in original:
        state=learner.value.contextualize(tensor_state(row['before']))
        before_count=learner.value.history.count
        assert state[CONTEXT_KEY]['history_count']==before_count
        with torch.no_grad():
            draw=learner.d.sample(state,learner.drng,deterministic=False)
            layout=learner.d.decode(draw,state,time_limit=30.)
            logp=float(learner.d.log_prob(state,draw['latent']))
        baseline=learner.value.value(state)
        learner.value.observe_reward(row['rho'],row['world'],row['period'])
        assert learner.value.history.count==before_count+1
        after=None if row['terminal'] else learner.value.contextualize(tensor_state(row['after']))
        if after is not None:assert after[CONTEXT_KEY]['history_count']==before_count+1
        assert state[CONTEXT_KEY]['history_count']==before_count  # snapshot did not mutate
        block.append(dict(state=state,after=after,candidate=layout.matrix,
            latent=draw['latent'],logp=logp,baseline=baseline,
            action=1 if row['period']==1 else 0,rho=float(row['rho']),
            world=row['world'],period=row['period'],global_gs=row['global_gs'],
            terminal=row['terminal'],D_version=learner.d_updates,
            S_version=learner.s.version,T_version=learner.value.updates,
            fixture='synthetic unexecuted actions; not physical reward evidence'))
    return block


def test_driver_updates_fresh_actor_and_revised_critic_with_causal_history(monkeypatch):
    torch.set_num_threads(1);root=output_root(monkeypatch,'driver_causal_interface')
    learner=driver.Learners(20350101);records=history();evidence=[]
    for start in (0,8,16):
        learner.pending=fixture_block(learner,records[start:start+8]);learner.gs=start+8
        context_counts=[row['state'][CONTEXT_KEY]['history_count'] for row in learner.pending]
        assert context_counts==list(range(start,start+8))
        out=driver.update_macro({},learner,'zero-gs',terminal=False)
        assert out['unique_candidates']==8 and len(out['credits'])==8
        assert out['rejected_candidates']==(7 if start==0 else 8)
        assert out['value']['retained_samples']==start+8
        assert out['value']['revised_prior_samples']==start
        assert out['D_parameter_delta']>0 and out['value']['parameter_delta']>0
        assert learner.value.history.count==start+8
        assert learner.value.samples==sum(range(8,start+9,8))
        expected=prefix_loss_weights(start+8,balanced=True)
        np.testing.assert_allclose([r['loss_weight'] for r in learner.value.last_target_audit],expected,rtol=0,atol=1e-15)
        assert out['value']['nominal_loss_mass']==pytest.approx(sum(expected))
        assert not learner.pending and learner.d_updates==start//8+1
        evidence.append(dict(gs=start+8,history_count=learner.value.history.count,
            fresh_actor_samples=8,retained_critic_samples=start+8,revised_old=start,
            nominal_loss_mass=out['value']['nominal_loss_mass']))
    assert learner.value.ledger.unique_samples==24 and learner.value.samples==48
    (root/'summary.json').write_text(json.dumps(dict(new_physical_GS=0,
        source=str(SOURCE),source_sha256=driver.r.sha(SOURCE),blocks=evidence,
        limitation='Interface fixture, not causally executed new D candidates'),indent=2),encoding='utf8')


def test_stale_actor_is_rejected_before_critic_or_history_mutation(monkeypatch):
    torch.set_num_threads(1);output_root(monkeypatch,'stale_behavior_interface')
    learner=driver.Learners(20350101);base=fixture_block(learner,history(8))
    for cause in ('D_version','T_version','logp'):
        learner.pending=deepcopy(base);learner.gs=8
        for row in learner.pending:row[cause]+=1
        before=driver.tree_digest(learner.value.state())
        with pytest.raises(AssertionError):driver.update_macro({},learner,'zero-gs',terminal=False)
        assert driver.tree_digest(learner.value.state())==before
        assert learner.d_updates==0 and learner.value.updates==0


def test_restore_real_queue_ledger_history_fresh_pending_and_rng(monkeypatch):
    if not SNAPSHOT.exists():pytest.skip('Protected queue snapshot missing')
    torch.set_num_threads(1);root=output_root(monkeypatch,'complete_restore_interface')
    world=cloudpickle.loads(torch.load(SNAPSHOT,map_location='cpu',weights_only=False)['physical'])['state']
    env,sim=world['e'],world['sim'];unchanged=(sim.events,sim.now,len(sim.heap))
    protocol=root/'protocol.json';protocol.write_text('{"identity":"zero_GS_component_restore_fixture"}',encoding='utf8')
    seal=dict(protocol_sha256=driver.r.sha(protocol),files={p:driver.r.sha(p) for p in (
        'scripts/exp125_train.py','edge_joint/core_value.py','edge_joint/causal_value.py',
        'edge_joint/value_weighting.py','edge_joint/long_credit.py')})
    (root/'execution_seal.json').write_text(json.dumps(seal),encoding='utf8')
    learner=driver.Learners(20350101);learner.begin_world(world);records=history(16)
    learner.pending=fixture_block(learner,records[:8]);learner.gs=8
    driver.update_macro({},learner,'zero-gs',terminal=False)
    learner.pending=fixture_block(learner,records[8:10]);learner.gs=10
    assert learner.value.history.count==10 and len(learner.value.ledger.entries)==8
    learner.s.ledger=EventCreditLedger.from_observed_simulator(sim,env.failure_penalty)
    learner.s.ledger.callback=learner.s._receive_credit
    current=next(r for r in sim.requests if r.finish is None and r.index<len(env.c.services[r.arrival.service]))
    central=central_state125(env,sim,current,9,learner.s.ledger)
    learner.s.set_test_context(time=sim.now,central=central,request=current.id,
        stage=current.index,global_gs=9,train=True)
    obs,mask=sim.observation(current);learner.s.act(obs,mask,np.random.default_rng(23));learner.s.request_update()
    before=driver.tree_digest(learner.state());driver.save_recovery('zero-gs',world,learner)
    restored=driver.Learners(20350101);restored_world=driver.restore_recovery('zero-gs',restored)
    assert driver.tree_digest(restored.state())==before
    assert restored.value.history.count==10 and len(restored.value.ledger.entries)==8 and len(restored.pending)==2
    assert restored.s.pending.request==current.id and restored.s.update_due
    assert restored.s.ledger.audit()==learner.s.ledger.audit()
    assert unchanged==(sim.events,sim.now,len(sim.heap))
    assert unchanged==(restored_world['sim'].events,restored_world['sim'].now,len(restored_world['sim'].heap))
    assert restored_world['sim'].scheduler is None and restored_world['sim']._system_agent is None
    # Complete the same pending update after restore; still an interface fixture.
    for candidate in (learner,restored):
        candidate.pending.extend(fixture_block(candidate,records[10:16]));candidate.gs=16
        driver.update_macro({},candidate,'zero-gs',terminal=False)
    assert driver.tree_digest(learner.value.state())==driver.tree_digest(restored.value.state())
    assert driver.tree_digest(learner.d.state_dict())==driver.tree_digest(restored.d.state_dict())
    assert restored.drng.random()==learner.drng.random() and restored.trng.random()==learner.trng.random()
    (root/'summary.json').write_text(json.dumps(dict(new_physical_GS=0,snapshot=str(SNAPSHOT),
        snapshot_sha256=driver.r.sha(SNAPSHOT),restored_history_count=10,restored_pending_candidates=2,
        next_update_identical=True,queue_advanced=False,
        limitation='Component serialization fixture combines saved evaluation queue and separate training history; not one new physical rollout'),indent=2),encoding='utf8')


def test_prepare_uses_predecision_history_preserves_D_and_does_not_advance_physics(monkeypatch):
    if not SNAPSHOT.exists():pytest.skip('Protected queue snapshot missing')
    torch.set_num_threads(1);root=output_root(monkeypatch,'prepare_interface')
    world=cloudpickle.loads(torch.load(SNAPSHOT,map_location='cpu',weights_only=False)['physical'])['state']
    learner=driver.Learners(20350101)
    for row in world['rows']:learner.value.observe_reward(row['rho'],world['case']['id'],row['period'])
    untouched=(world['sim'].events,world['sim'].now,len(world['sim'].heap));rng=deepcopy(learner.drng.bit_generator.state)
    prepared=driver.prepare(world,learner,train=False)
    assert untouched==(world['sim'].events,world['sim'].now,len(world['sim'].heap))
    assert prepared['state'][CONTEXT_KEY]['history_count']==8 and learner.value.history.count==8
    assert prepared['inference']=='registered_stochastic'
    raw={k:v for k,v in prepared['state'].items() if k!=CONTEXT_KEY}
    same_rng=np.random.default_rng();same_rng.bit_generator.state=rng
    original_D_draw=learner.d.sample(raw,same_rng,deterministic=False)
    assert torch.equal(original_D_draw['latent'],prepared['latent'])
    np.testing.assert_array_equal(learner.d.decode(original_D_draw,raw).matrix,prepared['candidate'])
    np.testing.assert_array_equal(learner.value.q_values(prepared['state'],prepared['candidate']),prepared['q'])
    assert abs(float(learner.d.log_prob(prepared['state'],prepared['latent']).detach())-prepared['logp'])<1e-4
    assert learner.value.value(None)==0 and np.array_equal(learner.value.q_values(None,None),np.zeros(2))
    text=inspect.getsource(driver.physical_step)
    assert text.index('rho=r.causal_reward')<text.index('L.value.observe_reward')<text.index('after=None if terminal else L.value.contextualize')
    assert '.publish(rho' not in text and 'L.s.publish_cost(cost,p-1,sim.now)' in text


def test_S_known_settlement_alias_regression_redirects_evidence_to_R2(monkeypatch):
    spec=importlib.util.spec_from_file_location('exp125_S_regression_R2','tests/test_exp125_scheduler.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def routed(value):
        if value=='runs/results/EXP125/zero_gs/S_state_alias.json':
            value='runs/results/EXP125R2/zero_gs/S_state_alias.json'
        return Path(value)
    monkeypatch.setattr(module,'Path',routed)
    module.test_historical_known_credit_alias_is_fixed_without_future_information()
