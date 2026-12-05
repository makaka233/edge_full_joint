"""Pure zero-GS contracts for registered EXP124 physical diagnostic drivers."""
from types import SimpleNamespace
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import exp124_diagnostics as d


def test_focal_score_cannot_be_rewritten_by_late_completion():
    env=SimpleNamespace(tail=8.,failure_penalty=10.)
    request=SimpleNamespace(id=3,arrival=SimpleNamespace(time=195.),finish=None)
    unfinished=d._request_score(request,env,240.)
    request.finish=230.
    late=d._request_score(request,env,240.)
    assert unfinished['penalized_E2E']==late['penalized_E2E']==39.
    assert not late['ontime'] and late['deadline']==224.
    request.finish=220.
    assert d._request_score(request,env,240.)['penalized_E2E']==25.
    with pytest.raises(AssertionError):d._request_score(request,env,220.)


def test_scored_selection_keeps_real_deadlines_and_excludes_settlement_period(monkeypatch):
    s={'rows':[{'period':p,'score_deadline':p*24+8} for p in range(1,13)]+[{'period':13}]}
    def result(view):return dict(scored_periods=[x['period'] for x in view['rows'] if 'score_deadline' in x])
    monkeypatch.setattr(d.r,'result',result)
    assert d._selected_result(s,9,12)['scored_periods']==[9,10,11,12]
    with pytest.raises(AssertionError):d._selected_result(s,9,13)


def test_pairs_reject_different_exogenous_requests_and_separate_focal_peers(tmp_path,monkeypatch):
    monkeypatch.setattr(d.r,'ROOT',tmp_path)
    choice=dict(request=4,stage=1)
    a=dict(job='diag.S.learned',kind='S',variant='learned',choice=choice,
        starting_physical_fingerprint='same',request_identity='same',
        rows=[dict(reward_raw=-2.,penalized_delays=[1.,3.],holding_cost=.2,switch_cost=0.)],
        focal={'penalized_E2E':1.},peer_penalized_delay_sum=3.)
    b=deepcopy(a);b.update(job='diag.S.alternative',variant='alternative',focal={'penalized_E2E':.5},peer_penalized_delay_sum=5.)
    b['rows']=[dict(reward_raw=-3.,penalized_delays=[.5,5.],holding_cost=.2,switch_cost=0.)]
    protocol=dict(jobs={z['job']:dict(mode='diagnostic',kind='S',snapshot='fixed') for z in (a,b)})
    for z in (a,b):
        path=tmp_path/'jobs'/z['job']/'summary.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(z))
    pair=d.pair_summaries(protocol)[0]
    assert pair['delta_focal_penalized_E2E']==-.5 and pair['delta_peer_penalized_delay_sum']==2.
    assert pair['delta_penalized_delay_sum']==1.5 and pair['focal_system_opposite_direction']
    b['request_identity']='different';(tmp_path/'jobs'/b['job']/'summary.json').write_text(json.dumps(b))
    with pytest.raises(AssertionError,match='request identities'):d.pair_summaries(protocol)


def test_t_pair_does_not_claim_finite_hold_difference_is_same_q_target(tmp_path,monkeypatch):
    monkeypatch.setattr(d.r,'ROOT',tmp_path)
    base=dict(kind='T',starting_physical_fingerprint='same',request_identity='same',candidate='same',predicted_q=[-1.,-2.],
        predicted_delta_q=-1.,rows=[dict(reward_raw=-2.,penalized_delays=[1.],holding_cost=.2,switch_cost=0.)])
    a=dict(base,job='keep',action=0,discounted_finite_reward=-3.)
    b=dict(base,job='redeploy',action=1,discounted_finite_reward=-2.)
    protocol=dict(jobs={z['job']:dict(mode='diagnostic',kind='T',snapshot='fixed') for z in (a,b)})
    for z in (a,b):
        path=tmp_path/'jobs'/z['job']/'summary.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(z))
    pair=d.pair_summaries(protocol)[0]
    assert pair['finite_hold_reward_delta']==1. and not pair['direction_agrees']
    assert 'different quantities' in pair['limitation']


def test_prescribed_hold_does_not_generate_another_d_candidate(monkeypatch):
    old=np.eye(2,dtype=bool);candidate=np.flip(old,axis=1).copy()
    sim=SimpleNamespace(deployment=old,refresh_pressure=lambda:None)
    env=SimpleNamespace(w=SimpleNamespace(t=0,node_demand=lambda:np.ones((2,2))),old=None)
    state={'known':'current'}
    monkeypatch.setattr(d.r,'extract_state',lambda *args:state)
    value=SimpleNamespace(q_values=lambda s,x:np.array([1.,2.]),value=lambda s:3.)
    learner=SimpleNamespace(value=value)
    out=d._hold_preparation(dict(e=env,sim=sim,period=10,case={'id':'frozen'}),learner,
        dict(candidate=candidate,latent=np.zeros((2,2)),action=1))
    assert out['action']==0 and out['period']==10 and out['state'] is state
    assert np.array_equal(out['candidate'],candidate) and np.array_equal(env.old,old)
    assert out['solve_seconds']==0. and env.w.t==216
