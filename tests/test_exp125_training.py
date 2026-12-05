"""Zero physical-GS integration identities. Synthetic updates are labelled."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from scripts import exp125_train as driver
from edge_joint.system_scheduler import CENTRAL_DIM125

def historical_state():
    with gzip.open('runs/results/EXP124/macro_experience/train.C.20320112.jsonl.gz','rt',encoding='utf8') as f:
        row=json.loads(next(f))
    return {k:torch.tensor(v,dtype=torch.long if k.endswith('_index') else torch.float32) for k,v in row['before'].items()}

def test_full_learning_rng_state_roundtrip_and_same_stochastic_inference():
    driver.configure();a=driver.Learners(20350111)
    a.s.begin_world('zero-GS-fixture');a.s.attach_ledger(10.)
    state=historical_state();draw=a.d.sample(state,a.drng)
    # A synthetic score-function loss only tests the optimization interface.
    # This is not credited as a physical action, reward or independent update.
    loss=-a.d.log_prob(state,draw['latent']);a.dopt.zero_grad();loss.backward();a.dopt.step()
    a.d_updates+=1
    saved=a.state();digest=driver.tree_digest(saved)
    b=driver.Learners(20350111);b.restore(saved)
    assert driver.tree_digest(b.state())==digest
    left=a.d.sample(state,a.drng);right=b.d.sample(state,b.drng)
    assert torch.equal(left['latent'],right['latent'])
    assert torch.equal(left['score'],right['score'])
    assert np.array_equal(a.d.decode(left,state).matrix,b.d.decode(right,state).matrix)
    assert a.value.q_values(state,a.d.decode(left,state).matrix).tolist()==b.value.q_values(state,b.d.decode(right,state).matrix).tolist()

def test_optimizer_parameter_ownership_is_disjoint():
    driver.configure();a=driver.Learners(20350111)
    groups=[a.dopt,a.value.optimizer,a.s.optimizer,a.s.critic_optimizer]
    members=[{id(p) for g in opt.param_groups for p in g['params']} for opt in groups]
    for i,x in enumerate(members):
        assert x
        for y in members[i+1:]:assert not x&y
    assert a.s.critic.features[0].in_features==CENTRAL_DIM125

def test_digest_covers_array_interiors_not_truncated_repr():
    a={'large':np.zeros(10000)};b=deepcopy(a);b['large'][5000]=1
    assert repr(a)==repr(b)  # illustrates why repr was insufficient
    assert driver.tree_digest(a)!=driver.tree_digest(b)

def test_no_mean_policy_switch_or_duplicate_macro_credit_in_driver():
    # Structural safeguards supplement probabilistic/credit numerical tests.
    import inspect
    assert 'deterministic=False' in inspect.getsource(driver.prepare)
    step=inspect.getsource(driver.physical_step)
    assert '.publish(rho' not in step
    assert '.publish_cost(cost,p-1,sim.now)' in step

def test_failed_stage_a_blocks_before_any_physical_budget_or_event(monkeypatch,tmp_path):
    import pytest
    monkeypatch.setattr(driver,'ROOT',tmp_path);monkeypatch.setattr(driver.r,'ROOT',tmp_path)
    (tmp_path/'stage_a_gate.json').write_text(json.dumps({'passed':False}),encoding='utf8')
    def forbidden(*args,**kwargs):raise RuntimeError('A physical attempt was incorrectly reached')
    monkeypatch.setattr(driver.r,'charge',forbidden)
    with pytest.raises(AssertionError,match='Stage A has not passed'):
        driver.physical_step(None,None,None,'unregistered',True)
