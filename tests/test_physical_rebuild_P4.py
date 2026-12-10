"""P4 isolated, deterministic tests on the original 32/52/28 event engine."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import gzip
import json
import numpy as np
import pytest

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout, pick
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from edge_joint.physical_rebuild.p4_accounting import CertifiedHistogram
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner,verify_archive
from edge_joint.physical_rebuild.p4_streaming import RequestIndex,StreamingFastPeriodSimulator


def maker(cls, archive=None, seed=20261210, timeout=1.5):
    env=make_world(seed,0,'holdout')
    sim=cls(env,make_legal_layout(env),pick,1,0,False,
            request_timeout_seconds=timeout)
    if archive is None:
        return FullPhysicalMacroRunner(sim,scheduler_identity='fixed',environment_identity='edge')
    return BoundedMacroRunner(sim,archive_root=archive,scheduler_identity='fixed',
                              environment_identity='edge',chunk_seconds=12.)


def arrivals(period,seed=24,n=250):
    rng=np.random.default_rng(seed+period)
    a=[Arrival(period*7200+float(t),i+period*n,
               int(rng.integers(0,32)),int(rng.integers(10)))
       for i,t in enumerate(sorted(rng.uniform(0,7190,n-1)))]
    a.append(Arrival(period*7200+7199.93,period*n+n,0,2))
    return a


def score_dict(rows):
    return {r['period']:r for r in rows}


def test_p4_histogram_deterministic_quantile_bounds():
    x=np.random.default_rng(9).uniform(0,11.5,size=20000)
    h=CertifiedHistogram(11.5,8192)
    for z in x:h.append(z)
    v=h.p99_bounds()
    exact=np.quantile(x,.99)
    assert v['lower']<=exact<=v['upper']
    assert abs(v['estimate']-exact)<=v['deterministic_abs_error_max']+1e-12
    assert h.total==20000 and len(h.counts)==8192
    again=CertifiedHistogram.restore(h.compact())
    assert again.p99_bounds()==v


def test_p4_historical_request_ids_not_reused():
    r=RequestIndex()
    for i in range(3):
        from types import SimpleNamespace
        req=SimpleNamespace(id=i,lifecycle_status='COMPLETED',deadline=0.,_p4_archived=True)
        r.append(req)
    for i in (0,1):assert r.retire(i,1.)
    assert len(r)==3 and r.retained_count==1
    with pytest.raises(IndexError):_ =r[0]
    with pytest.raises(IndexError):_ =r[0:2]
    r.append(SimpleNamespace(id=3,lifecycle_status='ACTIVE'))
    assert r[3].id==3 and len(r)==4
    r.validate()


def test_p4_exact_matches_p1_through_delayed_macro_scores(tmp_path):
    slow=maker(CancellablePeriodSimulator)
    fast=maker(StreamingFastPeriodSimulator,tmp_path)
    a0=arrivals(0,n=101)
    a1=arrivals(1,n=103)
    for a in (a0,a1):
        left=slow.step_macro(a,tape_complete=True)
        right=fast.step_macro(a,tape_complete=True)
        x=score_dict(left['released_rewards'])
        y=score_dict(right['released_rewards'])
        assert x.keys()==y.keys()
        for p in x:
            for key in ('requests','completed','timed_out','holding_cost','switch_cost',
                        'penalized_total_seconds','penalized_e2e_seconds','reward_raw'):
                assert y[p][key]==pytest.approx(x[p][key],abs=1e-11)
            if x[p]['p99_penalized_seconds'] is not None:
                assert y[p]['p99_lower_seconds']-1e-12<=x[p]['p99_penalized_seconds']
                assert x[p]['p99_penalized_seconds']<=y[p]['p99_upper_seconds']+1e-12
        assert right['meta']['retained_request_objects']<=3
        assert fast.sim.verify()[0] < 1e-6
    assert len(fast.sim.requests)==204
    assert fast.sim.requests.retained_count<=3
    assert all(verify_archive(tmp_path,p) for p in fast.archive_manifest)
    assert sum(x['records'] for x in fast.archive_manifest)==203
    assert len(fast.scores.pending)==1  # last request crosses macro boundary
    slow.step_macro([],tape_complete=True)
    fast.step_macro([],tape_complete=True)
    assert sum(x['records'] for x in fast.archive_manifest)==204
    assert fast.max_retained_requests < 40


def test_p4_snapshot_continuation_and_archive_integrity(tmp_path):
    root=tmp_path/'audit';r=maker(StreamingFastPeriodSimulator,root)
    first=r.step_macro([Arrival(7199.96,9,0,0)],tape_complete=True)
    assert first['reward_pending_periods']==[0]
    checkpoint=r.checkpoint(external_fingerprint='frozen-tape')
    restored_env=make_world(20261210,0,'holdout');restored_env.w.t=7200.
    recovered=BoundedMacroRunner.from_checkpoint(checkpoint,restored_env,pick,
        archive_root=root,external_fingerprint='frozen-tape',
        scheduler_identity='fixed',environment_identity='edge')
    assert recovered.sim.requests[0].id==0
    second=recovered.step_macro([],tape_complete=True)
    assert [z['period'] for z in second['released_rewards']]==[0,1]
    assert len(recovered.sim.requests)==1 and recovered.sim.requests.retained_count==0
    wrong=dict(checkpoint,payload=dict(checkpoint['payload']))
    wrong['payload']['period']=999
    with pytest.raises(ValueError,match='SHA256'):
        BoundedMacroRunner.from_checkpoint(wrong,restored_env,pick,
            archive_root=root,external_fingerprint='frozen-tape',
            scheduler_identity='fixed',environment_identity='edge')


def test_p4_archival_rejects_corruption(tmp_path):
    runner=maker(StreamingFastPeriodSimulator,tmp_path)
    runner.step_macro([Arrival(1.,1,0,0)],tape_complete=True)
    record=runner.archive_manifest[0]
    target=tmp_path/record['path']
    with target.open('ab') as f:f.write(b'some-extra-data')
    # gzip trailing bytes are allowed by gzip.open, so mutate actual compressed
    # payload rather than append data when auditing checksum semantics.
    raw=target.read_bytes();target.write_bytes(raw[:max(1,len(raw)//2)])
    with pytest.raises((OSError, EOFError, ValueError)):
        verify_archive(tmp_path,record)


def test_p4_background_not_deleted_by_request_archiving(tmp_path):
    runner=maker(StreamingFastPeriodSimulator,tmp_path)
    runner.sim.add_background('bg','cpu',0,0.5)
    runner.step_macro([Arrival(0.1,1,0,1)],tape_complete=True)
    assert runner.sim.background['bg']['status']=='COMPLETED'
    assert runner.sim.verify()[0]<1e-6


def test_p4_streaming_rollout_multiple_periods_has_bounded_retention(tmp_path):
    runner=maker(StreamingFastPeriodSimulator,tmp_path)
    for period in range(4):
        a=arrivals(period,seed=44,n=500)
        output=runner.step_macro(a,tape_complete=True)
        assert runner.sim.requests.retained_count<=3
        assert runner.max_retained_requests < 100
        assert len(runner.sim.requests)==500*(period+1)
        assert output['meta']['request_archive']['period']==period
    assert sum(z['records'] for z in runner.archive_manifest)==1999
    assert len(runner.scores.pending)==1
    runner.step_macro([],tape_complete=True)
    assert sum(z['records'] for z in runner.archive_manifest)==2000
    assert runner.sim.requests.archived_count==len(runner.sim.requests)-runner.sim.requests.retained_count

from edge_joint.physical_rebuild.p4_certified import (
    NotCertified, guarded_last_clear_gap, certified_queue_suffix,assert_same_work_state)
from edge_joint.physical_rebuild.p4_error_gate import (
    ErrorBudget, certified_outcome_interval)


def test_p4_regeneration_certifies_real_active_work_state(tmp_path):
    env=make_world(20261210,0,'holdout')
    layout=make_legal_layout(env)
    # One early request, a GUARANTEED idle gap > 1.5s, and a late request.
    a=[Arrival(2.0,1,0,0),Arrival(7199.98,2,0,1)]
    real=StreamingFastPeriodSimulator(env,layout,pick,1,0,False,
                                     request_timeout_seconds=1.5)
    real.add_arrivals(a)
    real.run_until(7200.)
    assert real.active_requests==1
    copy=make_world(20261210,0,'holdout')
    approx,cert=certified_queue_suffix(copy,layout,pick,a,start=0.,end=7200.,
                   global_id_at_start=0,request_timeout_seconds=1.5,
                   background_absent_all_period=True,deployment_static_all_period=True,
                   scheduler_stateless=True,model_has_no_other_persistent_work=True)
    assert cert.reward_available is False
    assert cert.skipped_arrivals==1
    assert cert.replayed_arrivals==1
    assert_same_work_state(real,approx,atol=1e-8)
    assert approx.events < real.events


def test_p4_regeneration_rejects_high_rate_overlap():
    tape=[Arrival(float(t),int(t),0,0) for t in np.arange(.1,7200.,.1)]
    with pytest.raises(NotCertified):
        guarded_last_clear_gap(tape,start=0.,end=7200.,max_timeout=1.5)


def test_p4_regeneration_background_or_stateful_policy_denied():
    env=make_world(20261210,0,'holdout')
    with pytest.raises(NotCertified):
        certified_queue_suffix(env,make_legal_layout(env),pick,[],
            start=0.,end=7200.,global_id_at_start=0,
            request_timeout_seconds=1.5,
            background_absent_all_period=False,
            deployment_static_all_period=True,scheduler_stateless=True,
            model_has_no_other_persistent_work=True)


def test_p4_worst_case_error_interval_fail_closed():
    svc={i:i%10 for i in range(1000)}
    observed={i:(0.2,False) for i in range(80)}
    kw=dict(deadline_by_service=[1.5]*10,failure_penalty_seconds=10.,
            delay_weight=10.,holding_cost=.1,switch_cost=0.,
            physical_start_state_certified=True,complete_external_tape=True,
            known_outcomes_verified=True)
    estimate=certified_outcome_interval(svc,observed,**kw)
    assert estimate['status']=='FULL_REQUIRED'
    assert estimate['unknown_count']==920
    assert estimate['reward_training_authorized'] is False
    assert estimate['successor_state_authorized'] is False
    full={i:(0.2,False) for i in range(1000)}
    exact=certified_outcome_interval(svc,full,**kw)
    assert exact['status']=='STATISTICS_BOUNDED_STATE_UNKNOWN'
    assert exact['reward_interval'][0]==pytest.approx(-2.1)
    assert exact['reward_interval'][1]==pytest.approx(-2.1)
    assert exact['successor_state_authorized'] is False


def test_p4_observed_outcomes_require_actual_physical_state():
    guess=certified_outcome_interval({1:0},{1:(0.1,False)},
        deadline_by_service=[1.5],failure_penalty_seconds=10.,
        delay_weight=10.,holding_cost=0.,switch_cost=0.,
        physical_start_state_certified=False,complete_external_tape=True,
        known_outcomes_verified=True)
    assert guess['status']=='FULL_REQUIRED'


def test_p4_new_deployment_and_new_scheduler_still_agree_with_original(tmp_path):
    from edge_joint.adaptive_physics import capacity_ok

    def strongest_cpu(obs,mask):
        candidates=np.flatnonzero(mask)
        return int(candidates[np.argmax(obs[candidates,0])])

    def make(cls,root=None):
        env=make_world(20261212,0,'holdout')
        x=make_legal_layout(env)
        sim=cls(env,x,strongest_cpu,1,0,False,request_timeout_seconds=1.5)
        if root is None:
            return FullPhysicalMacroRunner(sim,scheduler_identity='strongest-cpu',environment_identity='test')
        return BoundedMacroRunner(sim,archive_root=root,scheduler_identity='strongest-cpu',environment_identity='test')

    base=make(CancellablePeriodSimulator)
    stream=make(StreamingFastPeriodSimulator,tmp_path)
    proposal=base.sim.deployment.copy()
    changed=False
    for stage in range(len(proposal)):
        for node in range(proposal.shape[1]):
            if not proposal[stage,node]:
                candidate=proposal.copy()
                candidate[stage,node]=True
                if capacity_ok(candidate,base.sim.env.spec,base.sim.env.capacity):
                    proposal=candidate
                    changed=True
                    break
        if changed:break
    assert changed
    for cycle in range(2):
        original=arrivals(cycle,seed=91,n=91)
        k=dict(tape_complete=True,action='KEEP') if cycle==0 else dict(
            tape_complete=True,action='REDEPLOY',candidate=proposal)
        p=base.step_macro(original,**k)
        q=stream.step_macro(original,**k)
        assert base.sim.deployment.tolist()==stream.sim.deployment.tolist()
        assert [x['period'] for x in p['released_rewards']]==[x['period'] for x in q['released_rewards']]
        for a,b in zip(p['released_rewards'],q['released_rewards']):
            assert a['requests']==b['requests']
            assert a['timed_out']==b['timed_out']
            assert a['reward_raw']==pytest.approx(b['reward_raw'],abs=1e-11)
            assert a['switch_cost']==pytest.approx(b['switch_cost'],abs=1e-11)

from edge_joint.physical_rebuild.p4_equivalence import ShadowFastSimulator,ShadowActionAgreement


def test_p4_new_D_and_new_S_action_equivalence_reuses_exact_physics():
    from edge_joint.adaptive_physics import capacity_ok,footprint,switch_cost

    def alternative_scheduler(obs,mask):
        # A separate callable/model identity, but choices agree with baseline.
        return int(np.flatnonzero(mask).min())

    def make(cls,scheduler):
        env=make_world(20261210,0,'holdout')
        original=make_legal_layout(env)
        sim=cls(env,original,scheduler,1,0,False,request_timeout_seconds=1.5)
        return FullPhysicalMacroRunner(sim,scheduler_identity='policy',environment_identity='network'),original

    base,x=make(ShadowFastSimulator,pick)
    alt=x.copy()
    for stage in range(len(alt)):
        for node in reversed(range(alt.shape[1])):
            test=alt.copy()
            if not test[stage,node]:
                test[stage,node]=True
                if capacity_ok(test,base.sim.env.spec,base.sim.env.capacity):
                    alt=test
                    break
        if not np.array_equal(alt,x):break
    assert not np.array_equal(alt,x)
    shadow=ShadowActionAgreement(base.sim,pick,alt,alternative_scheduler,
        baseline_scheduler_stateless=True,alternate_scheduler_stateless=True,
        no_new_migration_physics=True)
    base.sim.scheduler=shadow
    other,_=make(StreamingFastPeriodSimulator,alternative_scheduler)
    tape=[Arrival(float(t),i,i%32,i%10) for i,t in enumerate(range(1,150))]
    tape.append(Arrival(7199.97,200,0,0))  # real cross-macro carry-over
    a=base.step_macro(tape,tape_complete=True)
    b=other.step_macro(tape,tape_complete=True,action='REDEPLOY',candidate=alt)
    cert=shadow.certificate()
    assert cert.same_physical_jobs and cert.decisions_checked>0
    assert not a['released_rewards'] and not b['released_rewards']
    from edge_joint.physical_rebuild.p4_certified import assert_same_work_state
    assert base.sim.active_requests == other.sim.active_requests == 1
    alternative_state=shadow.alternate_successor(external_fingerprint='verified-paired-run')
    assert_same_work_state(alternative_state,other.sim,atol=1e-12)
    base.sim.change_deployment(alt)  # switch only after the certified fork
    # The physical request remains active across the true two-hour boundary.
    base.sim.scheduler=pick
    a2=base.step_macro([],tape_complete=True)
    b2=other.step_macro([],tape_complete=True)
    first=next(z for z in a2['released_rewards'] if z['period']==0)
    second=next(z for z in b2['released_rewards'] if z['period']==0)
    assert first['penalized_e2e_seconds']==pytest.approx(second['penalized_e2e_seconds'],abs=1e-12)
    assert first['requests']==second['requests']
    c=shadow.alternate_reward(baseline_penalized_mean_seconds=first['penalized_e2e_seconds'],
           holding_tariff_per_macro=other.sim.holding_cost(),initial_layout=x,
           delay_weight=other.sim.env.cost['delay_weight'],
           switch_weight=other.sim.env.cost['switch_weight'],
           removal_ratio=other.sim.env.cost['removal_ratio'],
           resource_normalizer=other.sim.env.cost['resource_normalizer'],
           env=other.sim.env)
    assert c['reward_raw']==pytest.approx(second['reward_raw'],abs=1e-12)


def test_p4_new_S_policy_diverges_and_blocks_reuse():
    def last_legal(obs,mask):
        return int(np.flatnonzero(mask).max())
    env=make_world(20261210,0,'holdout')
    x=make_legal_layout(env)
    # Add a later replica of stage0; last-legal differs from first-legal.
    from edge_joint.adaptive_physics import capacity_ok
    alt=x.copy()
    for node in reversed(range(alt.shape[1])):
        if not alt[0,node]:
            test=alt.copy();test[0,node]=True
            if capacity_ok(test,env.spec,env.capacity):
                alt=test;break
    sim=ShadowFastSimulator(env,x,pick,1,0,False,request_timeout_seconds=1.5)
    shadow=ShadowActionAgreement(sim,pick,alt,last_legal,
        baseline_scheduler_stateless=True,alternate_scheduler_stateless=True,
        no_new_migration_physics=True)
    sim.scheduler=shadow
    sim.add_arrivals([Arrival(1.0,1,0,0)])
    sim.run_until(3.)
    assert not shadow.certificate().same_physical_jobs
    with pytest.raises(RuntimeError,match='full physical simulation REQUIRED'):
        shadow.alternate_reward(baseline_penalized_mean_seconds=.3,
            holding_tariff_per_macro=.1,initial_layout=x,delay_weight=10.,
            switch_weight=.04,removal_ratio=.25,resource_normalizer=2.,env=env)
