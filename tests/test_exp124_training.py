"""Zero-GS EXP124 driver integration: actual learners, legal preparation, restore."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from edge_joint.core_deployment import PairPlacementPolicy
from edge_joint.lifecycle_learning import PlannedPlacementPolicy
from edge_joint.system_scheduler import SystemSchedulingAgent,CENTRAL_DIM
from scripts import exp124_train as driver


def real_state():
    # Read an already recorded state; no environment creation or physical step.
    with gzip.open('runs/results/EXP123/macro_experience/train.J0.20310111.jsonl.gz','rt',encoding='utf8') as source:
        raw=json.loads(next(source))['before']
    return {k:torch.tensor(v,dtype=torch.long if k.endswith('_index') else torch.float32) for k,v in raw.items()}


def test_real_initialization_factor_isolation_and_unique_optimizer_ownership():
    a,b,c=[driver.Learners(20320111,arm) for arm in ('A','B','C')]
    assert isinstance(a.d,PlannedPlacementPolicy) and isinstance(b.d,PairPlacementPolicy) and isinstance(c.d,PairPlacementPolicy)
    assert isinstance(c.s,SystemSchedulingAgent) and not isinstance(a.s,SystemSchedulingAgent)
    assert a.hashes()['S']==b.hashes()['S']
    assert b.hashes()['D']==c.hashes()['D']
    assert a.hashes()['value']==b.hashes()['value']==c.hashes()['value']
    for x in (a,b,c):
        assert x.counts()['D']==x.counts()['S']==x.counts()['T']==0
        assert not x.dopt.state and not x.s.optimizer.state and not x.value.optimizer.state
        optimizers=[x.dopt,x.s.optimizer,x.value.optimizer]
        if x.arm=='C':optimizers.append(x.s.critic_optimizer)
        groups=[{id(p) for g in opt.param_groups for p in g['params']} for opt in optimizers]
        assert sum(map(len,groups))==len(set.union(*groups))
    np.testing.assert_equal(b.drng.normal(size=896),c.drng.normal(size=896))


def test_prepare_really_calls_pair_policy_and_global_solver(monkeypatch):
    state=real_state();monkeypatch.setattr(driver,'extract_state',lambda *args:deepcopy(state))
    demand=state['relation'][...,5].numpy().T[:,:10]
    def make():
        env=NS(w=NS(t=0,node_demand=lambda:demand),spec=state['stage_spec'].numpy(),capacity=state['capacity'].numpy())
        return dict(e=env,sim=None,period=1,case=dict(id='zero-GS',decoder=123))
    b,c=[driver.Learners(20320111,arm) for arm in ('B','C')]
    first=driver.prepare(make(),b,True);second=driver.prepare(make(),c,True)
    assert first['latent'].shape==(28,32) and np.array_equal(first['candidate'],second['candidate'])
    assert first['candidate'].any(1).all() and np.all(first['candidate'].T@state['stage_spec'].numpy()<=state['capacity'].numpy()+1e-7)
    assert first['features'] is None and first['action']==1 and np.isfinite(first['logp'])
    assert first['D_version']==first['S_version']==first['T_version']==0
    assert first['logp']==float(b.d.log_prob(first['state'],first['latent']).detach())
    for L in (b,c):assert L.counts()['gs']==L.counts()['D_candidates']==L.counts()['T_decisions']==0


def test_control_arm_still_routes_92_scores_through_old_decoder(monkeypatch):
    state=real_state();a=driver.Learners(20320111,'A');features=torch.zeros(28,32,39)
    monkeypatch.setattr(driver,'extract_state',lambda *args:state)
    monkeypatch.setattr(a.d,'features',lambda env:features)
    matrix=np.eye(28,32,dtype=bool);seen=[]
    def decoder(cfg,e,latent,key):seen.append((latent.shape,key));return NS(matrix=matrix)
    monkeypatch.setattr(driver.at,'decode_placement',decoder)
    env=NS(w=NS(t=0,node_demand=lambda:np.zeros((32,10))),spec=state['stage_spec'].numpy(),capacity=state['capacity'].numpy())
    prepared=driver.prepare(dict(e=env,sim=None,period=1,case=dict(id='zero-GS',decoder=33)),a,True)
    assert seen==[((92,),33)] and prepared['latent'].numel()==92 and prepared['features'].shape==(28,32,39)
    assert np.array_equal(prepared['candidate'],matrix)


@pytest.mark.parametrize('arm',['B','C'])
def test_checkpoint_restores_actual_new_learner_optimizer_pending_and_rng(arm):
    state=real_state();a=driver.Learners(20320112,arm)
    sampled=a.d.sample(state,a.drng);loss=-sampled['log_prob']*1.7
    a.dopt.zero_grad();loss.backward();a.dopt.step();a.d_updates=1
    candidate=a.d.decode(sampled['score'],state).matrix
    a.value.update([dict(state=state,candidate=candidate,action=0,target=-3.)])
    a.pending=[dict(state=state,latent=sampled['score'],action=0,logp=float(sampled['log_prob'].detach()))]
    if arm=='C':
        a.s.begin_world('zero-GS-event-fixture')
        obs=np.zeros((32,24),dtype=np.float32);obs[:,0]=1;obs[:,8]=.1;obs[:2,7]=1
        mask=np.zeros(32,dtype=bool);mask[:2]=True
        a.s.set_test_context(time=1.,central=np.zeros(CENTRAL_DIM),request=1,stage=0,global_gs=1)
        a.s.act(obs,mask,np.random.default_rng(1));a.s.publish(-2.,0,24.,'known-release')
    saved=deepcopy(a.state());draw=a.drng.normal(size=13);torch_draw=torch.rand(3)
    b=driver.Learners(20320112,arm);b.restore(saved)
    assert b.hashes()==saved['hashes'] and len(b.dopt.state)>0 and len(b.value.optimizer.state)>0
    assert b.pending[0]['action']==0 and b.d_updates==1
    np.testing.assert_equal(b.drng.normal(size=13),draw)
    torch.testing.assert_close(torch.rand(3),torch_draw,rtol=0,atol=0)
    if arm=='C':
        assert b.s.pending.request==1 and b.s.pending.reward!=0 and b.s.publications==a.s.publications
        assert b.s.assert_credit_identity()['error']==0


def test_frozen_physical_modules_match_exp116_git_identity():
    # File identity is the regression oracle; this test does not rewrite/check out.
    baseline='d2f6cbbd4ab0b5c76926d367660ff846935b577a'
    names=['edge_d/placement.py','edge_d/_engine/edge_rl/physics.py','edge_d/_engine/edge_rl/agents.py',
        'edge_d/_engine/environment.py','edge_joint/adaptive_training.py']
    for name in names:
        original=subprocess.check_output(['git','show',f'{baseline}:{name}'])
        # Git source blobs use LF; the Windows checkout may use CRLF.
        assert hashlib.sha256(Path(name).read_bytes().replace(b'\r\n',b'\n')).digest()==hashlib.sha256(original.replace(b'\r\n',b'\n')).digest(),name


def test_immutable_new_gs_checkpoint_does_not_overwrite(tmp_path,monkeypatch):
    monkeypatch.setattr(driver,'ROOT',tmp_path)
    learner=driver.Learners(20320111,'C');path=driver.save_model(learner,'gs0');before=path.read_bytes()
    driver.save_model(learner,'gs0')
    assert path.read_bytes()==before
