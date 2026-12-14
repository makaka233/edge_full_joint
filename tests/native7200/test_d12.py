"""D12 mathematical and native continuity checks; no performance selection."""
import ctypes as C
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from agents.deployment.policy import JointPlacementPPO
from comparison.d09 import Physical,connect_continuous,full_state
from comparison.env_acceptance import arrivals
from simulation.demand import EVENTS
from simulation.demand_mix import MixDemand
from simulation.reward import legal
from training.deployment import CohortCredit,PlacementPPO


@pytest.fixture
def lib():
    path=os.environ.get('D12_LIBRARY')
    if not path:pytest.skip('Set D12_LIBRARY to the D12 comparison build')
    return connect_continuous(C.CDLL(str(Path(path).resolve())))


def test_incremental_credit_exact_with_long_tail():
    ledger=CohortCredit(2,.99)
    r=[ledger.record(0,[[2,2,0,3]],.4),
       ledger.record(1,[[2,1,5,10],[3,2,2,4]],.7),
       ledger.record(2,[[2,0,17,0],[3,0,14,0]],0.)]
    expected=(-10*17/2-.4)+.99*(-10*14/3-.7)
    assert sum(.99**i*x for i,x in enumerate(r))==pytest.approx(expected)
    assert ledger.settled


def test_gae_bootstraps_cut_but_not_terminal():
    a,_=PlacementPPO.advantages([-2,-3],[1,2],7,.9,1.)
    assert a.tolist()==pytest.approx([-2+.9*(-3+.9*7)-1,-3+.9*7-2])
    b,_=PlacementPPO.advantages([-2,-3],[1,2],0,.9,1.)
    assert not np.allclose(a,b)


def test_source_snapshot_has_no_future_events_and_correct_phase():
    d=MixDemand(127201)
    d.read(0,7.)
    users,global_state=d.decision_state()
    t,end,phase,who,svc,rate=d.observed_block
    ids=d.periodic[who]
    assert users[who[ids],7]==pytest.approx((phase[who[ids]]+rate[ids]*(7-t))%1)
    before=(users.copy(),global_state.copy())
    d.buffer=d.buffer[:0]  # Read-only interface cannot depend on future rows.
    for a,b in zip(before,d.decision_state()):np.testing.assert_array_equal(a,b)


def test_native_continuation_restore_and_policy_likelihood(lib,tmp_path):
    torch.set_num_threads(1)
    learner=PlacementPPO(20261215)
    d=MixDemand(127201);ledger=CohortCredit(8)
    s=Physical(lib,lib.review_create(0,8));lib.review_continuous(s.handle)
    restored=None
    try:
        obs=full_state(s,d,ledger,np.zeros((28,32),bool),0,8)
        with torch.no_grad():x,trace,lp,_,_=learner.actor.action(obs,learner.generator)
        assert legal(x)
        replay,_,lp2,_,_=learner.actor.action(obs,trace=trace)
        np.testing.assert_array_equal(x,replay)
        torch.testing.assert_close(lp,lp2)
        (-lp2).backward()
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in learner.actor.parameters())
        s.deploy(x.astype('uint8'))
        raw=np.array([(.01,i,4,3) for i in range(3000)],dtype=EVENTS)
        s.step(arrivals(raw,0),31.)
        assert not s.stopped and s.now==31.
        assert s.stat()[0][2]>=3000
        path=tmp_path/'continuous.chk'
        assert lib.review_save_training(s.handle,os.fsencode(path))==0
        h=lib.review_restore_training(os.fsencode(path));assert h
        restored=Physical(lib,h)
        for obj in (s,restored):obj.step(arrivals(np.empty(0,EVENTS),3000),120.)
        np.testing.assert_array_equal(s.ages(1),restored.ages(1))
        np.testing.assert_array_equal(s.stat()[0],restored.stat()[0])
        assert lib.review_hash(s.handle)==lib.review_hash(restored.handle)
    finally:
        s.close()
        if restored:restored.close()


def test_ppo_updates_factual_action_and_tail_preserves_policy(lib):
    torch.set_num_threads(1)
    learner=PlacementPPO(43)
    s=Physical(lib,lib.review_create(0,8));lib.review_continuous(s.handle)
    try:
        obs=full_state(s,MixDemand(127201),CohortCredit(8),np.zeros((28,32),bool),0,8)
        with torch.no_grad():x,trace,lp,_,value=learner.actor.action(obs,learner.generator)
        report=learner.update([dict(obs=obs,trace=trace,logp=float(lp),value=float(value),reward=-4.,period=0)],0.)
        assert report['epochs'][0]['ratios']==pytest.approx([1.],abs=1e-5)
        assert report['epochs'][0]['grad_norm']>0
        with torch.no_grad():before=learner.actor.action(obs,trace=trace)[2]
        learner.tail_update(obs,-5.,obs,False)
        with torch.no_grad():after=learner.actor.action(obs,trace=trace)[2]
        torch.testing.assert_close(before,after,rtol=0,atol=0)
    finally:s.close()


def test_large_real_checkpoint_restores_all_jobs(lib):
    import struct
    path=os.environ.get('D12_LARGE_CHECKPOINT')
    if not path:pytest.skip('Optional trusted large live checkpoint')
    with open(path+'.monitor','rb') as stream:
        version,mode,horizon,live,peak,submitted=struct.unpack('6i',stream.read(24))
    assert version==12 and live>100000
    handle=lib.review_restore_training(os.fsencode(path));assert handle
    s=Physical(lib,handle)
    try:
        assert lib.review_state(s.handle,None,None,None)==live
        ages=s.ages(int(s.now//7200)+1)
        assert ages[:,1].sum()==live and ages[:,0].sum()==submitted
        jobs=np.empty((live,16))
        assert lib.review_state(s.handle,jobs.ctypes.data,None,None)==live
        assert np.bincount(jobs[:,8].astype(int)).max()>100000
    finally:s.close()


def test_progress_write_survives_transient_windows_reader(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    from comparison.env_acceptance import write
    if os.name!='nt':pytest.skip('Windows replacement sharing semantics')
    path=tmp_path/'live.json';path.write_text('{"old":true}')
    original=Path.replace;attempts=[]
    def replace(source,target):
        attempts.append(source)
        if len(attempts)<3:raise PermissionError('simulated reader lock')
        return original(source,target)
    monkeypatch.setattr(Path,'replace',replace)
    write(path,{'time_s':15000,'pending':54327})
    assert json.loads(path.read_text())=={'time_s':15000,'pending':54327}
    assert len(attempts)==3 and not path.with_suffix('.tmp').exists()
