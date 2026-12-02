"""Small deterministic checks plus budgeted real prefixes, never a second training run."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from scripts import exp112_engine as e
from edge_d.user_lifecycle import UserPlan,LifecycleDemandWorld
from edge_joint.versioned_timing import zero_checks
from edge_joint.adaptive_storage import random_state,restore_random
c=e.c;ROOT=e.ROOT

def checks(p):
    from scripts.exp112_run import case,SEEDS
    cs=case(p,SEEDS[0],'smokeDS');env=e.world(cs,p['candidate']);w=env.w;plan=w.user_plan
    assert w.c.user_rate==20/3500 and (env.N,env.K)==(32,28)
    assert len(w.directed)==104
    loaded=UserPlan.load(ROOT/f"plans/v2/{plan.seed}.json");assert loaded.identity==plan.identity
    assert max(plan.uid)<2**63 and min(plan.uid)>=0
    assert np.array_equal(loaded.summary(w.plan_period),plan.summary(w.plan_period))
    summary=plan.summary(w.plan_period).copy();w.residuals['global']+=.1;w._reveal_long()
    assert np.array_equal(summary,plan.summary(w.plan_period)),'Future random demand leaked into plans'
    # Actual generator, neutral exogenous factors: rate is proportional to active users.
    cfg=p['lifecycle'];rate_checks={};poisson=[]
    for n in (2500,3500,4500):
        records=[dict(uid=i,region=int(w.regions[0]),access=0,group=i%5,intervals=[[1,183]]) for i in range(3500)]
        for r in records[n:]:r['intervals']=[[1,2]]
        records.extend(dict(uid=i,region=int(w.regions[0]),access=0,group=i%5,intervals=[[2,183]]) for i in range(3500,n))
        pp=UserPlan(records,cfg,0,'manual',w.regions);ww=LifecycleDemandWorld(deepcopy(w),pp,1)
        ww.scale=1.;ww.region_scale[:]=1.;ww.amplitude=0.
        theory=n*20/3500;assert np.isclose(ww.rates(0).sum(),theory)
        arrivals=ww.arrivals(0,24,np.random.default_rng(42))
        assert all(a.access==0 and a.user<n for a in arrivals),'Inactive or empty access sampled'
        assert arrivals==ww.arrivals(0,24,np.random.default_rng(42))
        counts=np.array([len(ww.arrivals(0,24,np.random.default_rng(1000+i))) for i in range(80)])
        z=(counts.sum()-80*24*theory)/np.sqrt(80*24*theory)
        assert abs(z)<6,'Arrival sampling inconsistent with fixed Poisson rate'
        rate_checks[n]=theory;poisson.append(dict(users=n,expected=80*24*theory,actual=int(counts.sum()),z=float(z)))
    # Random long process, known integrated intensity; no physical event execution.
    samples=[];expectation=0
    ww=e.world(cs,p['candidate']).w
    for i in range(16):
        expectation+=ww.expected_counts(0,24).sum()
        samples.extend(ww.arrivals(0,24,np.random.default_rng(2000+i)));ww.advance()
    z=(len(samples)-expectation)/np.sqrt(expectation);assert abs(z)<6
    legacy={k:v for k,v in cs.items() if k!='lifecycle'}
    a=e.original_world(legacy,p['candidate']);b=e.world(legacy,p['candidate'])
    assert np.array_equal(a.w.node_demand(),b.w.node_demand())
    assert a.w.arrivals(0,24,np.random.default_rng(9))==b.w.arrivals(0,24,np.random.default_rng(9))
    L=e.random_learners(SEEDS[0]);second=e.random_learners(SEEDS[0]);assert L.hashes()==second.hashes()
    assert L.d.features(env).shape==(28,32,39) and L.d(env).shape==(92,)
    assert L.t.online(torch.zeros(1,74)).shape==(1,2)
    state=L.state();second.restore(state);assert c.digest(state)==c.digest(second.state())
    assert L.hashes()['S_online']==e.original_random(SEEDS[0]).hashes()['S_online']
    return dict(passed=True,physical_gs=0,gradients=0,rate_by_population=rate_checks,poisson=poisson,
        random_demand_poisson=dict(expected=float(expectation),actual=len(samples),z=float(z)),
        stable_identity_and_reentry=any(len(r['intervals'])>1 for r in plan.records),
        no_future_random_features=True,empty_access_rate_zero=True,plan_roundtrip=True,
        original_generator_regression_exact=True,D_T_expanded_S_unchanged=True,full_learning_state_roundtrip=True,
        version_replay=zero_checks())

def physical_checks(p):
    from scripts.exp112_run import case,SEEDS
    receipt=ROOT/'physical_checks.json'
    if receipt.exists():return c.read(receipt)
    root=ROOT/'physical_checks';eng=e.Engine(root,p);cs=case(p,SEEDS[0],'smokeDS')
    # Prefixes of a continuous episode: no tail, no artificial terminal, no gradients.
    source=e.random_learners(SEEDS[0]);zs=[]
    for name,policy in [('sameflow.2h','2h'),('sameflow.keep','keep')]:
        zs.append(eng.long_episode(source,cs,name,False,policy,stop_after=8,engineering=True))
    assert zs[0]['user_trace_hash']==zs[1]['user_trace_hash']
    legacy={k:v for k,v in cs.items() if k!='lifecycle'}
    # Genuine old-interface regression remains 54 dimensional under the new opt-in hooks.
    old=e.original_random(SEEDS[0]);z=eng.long_episode(old,legacy,'legacy.prefix',False,'2h',stop_after=8,engineering=True)
    assert len(z['rows'][1]['timing_observation'])==53
    smoke=c.read(ROOT/'smoke/episodes/T.partial.json');allrows=smoke['rows']+[smoke['unsettled_last_row']]
    boundaries=[r['lifecycle_boundary'] for r in allrows if 'lifecycle_boundary' in r]
    ids={i for b in boundaries for i in b['exited_user_pending_ids']}
    finished={r['id'] for r in smoke['ledger'] if r['finish'] is not None}
    assert boundaries and all(b['physical_state_preserved'] for b in boundaries)
    assert ids and ids&finished,'Need actual exited users with tasks continuing to completion'
    result=dict(passed=True,additional_gs=24,same_user_request_stream=True,legacy_interface_53=True,
        no_artificial_tail=True,boundaries=len(boundaries),exited_users_pending_requests=len(ids),
        those_finished_later=len(ids&finished),all_queues_and_deployment_preserved=True,
        conservation_error=max(r['conservation_error'] for r in allrows),
        capacity_error=max(r['capacity_error'] for r in allrows))
    c.write(receipt,result);return result
