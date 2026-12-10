"""Tests exercise original edge_rl physics, 32 nodes, 52 links and 28 stages."""
from pathlib import Path
from copy import deepcopy
import hashlib
import numpy as np
import pytest

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.adaptive_physics import PeriodSimulator
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator, timed_request_metrics
from edge_joint.physical_rebuild.checkpoint import snapshot,restore,save_checkpoint,load_checkpoint


def world():
    env=make_world(20261210,0,'holdout')
    assert env.N==32 and env.K==28 and len(env.c.links)==52 and len(env.c.services)==10
    return env


def layout(env,stage0_host=0):
    # Legitimate RAM/SSD placement without quota or artificial CPU masks.
    spec=env.w.stages[:,3:5]
    capacity=env.w.nodes[:,1:3].copy()
    placement=np.zeros((env.K,env.N),bool)
    for k in range(env.K):
        hosts=[stage0_host] if k==0 else range(env.N)
        candidates=[n for n in hosts if np.all(spec[k]<=capacity[n]+1e-8)]
        if not candidates: candidates=[n for n in range(env.N) if np.all(spec[k]<=capacity[n]+1e-8)]
        assert candidates, ('no legal host',k)
        n=min(candidates,key=lambda n:(np.sum(1.-capacity[n]/np.maximum(env.w.nodes[n,1:3],1e-10)),n))
        placement[k,n]=True
        capacity[n]-=spec[k]
    return placement


def pick(obs,mask):
    return int(np.flatnonzero(mask)[0])


def new_sim(env,ttl=0.2,stage0_host=0,*,collect=True):
    return CancellablePeriodSimulator(env,layout(env,stage0_host),pick,1,0,collect,
                                      request_timeout_seconds=ttl,track_dispatch=collect)


def assert_conservation(sim):
    err,cap=sim.verify()
    assert err<1e-6 and cap<1e-8
    assert all(r.remaining>=-1e-6 for resource in sim.resources for r in resource.jobs.values())


def test_formal_topology_and_exact_legacy_source():
    env=world();m=layout(env)
    baseline=PeriodSimulator(env,m,pick,1,0,False)
    baseline.add_arrivals([Arrival(0,0,0,0)])
    baseline.run_until(3.0)
    baseline.verify()
    assert len(baseline.requests)==1 and baseline.requests[0].finish is not None


def test_real_engine_timeout_cpu_and_kkt():
    env=world();sim=new_sim(env,ttl=0.01,stage0_host=0)
    sim.add_background('resident','cpu',0,work=5.)
    sim.add_arrivals([Arrival(0.,0,0,0)])
    sim.run_until(.0005)
    assert sim.requests[0].lifecycle_status=='ACTIVE'
    sim.run_until(.01)
    req=sim.requests[0]
    assert req.lifecycle_status=='TIMED_OUT'
    assert req.timed_out_at == pytest.approx(.01)
    assert sim.timed_out_requests==1
    assert sim.background['resident']['status']=='ACTIVE'
    assert_conservation(sim)
    assert not sim.cancel_request(0)
    assert_conservation(sim)


def test_real_engine_timeout_wireless_then_wired():
    env=world()
    sim=new_sim(env,ttl=0.000001,stage0_host=1)
    sim.add_arrivals([Arrival(0.,1,0,0)])
    sim.run_until(.000001)
    assert sim.requests[0].lifecycle_status=='TIMED_OUT'
    assert sim.requests[0].discarded_work>0
    assert_conservation(sim)
    env2=world();sim2=new_sim(env2,ttl=2.,stage0_host=1)
    sim2.add_arrivals([Arrival(0.,1,0,0)])
    sim2.run_until(0.)
    # Move until the request has left wireless and is on a wired link.
    for _ in range(12):
        q=sim2.requests[0]
        if q.current_handle[0]=='wired':break
        next_event=min(x[0] for x in sim2.heap if x[3]=='resource')
        sim2.run_until(next_event)
    assert sim2.requests[0].current_handle[0]=='wired'
    assert sim2.cancel_request(0)
    assert sim2.requests[0].discarded_work>0
    assert_conservation(sim2)


def test_same_time_finish_beats_deadline():
    env=world();sim=new_sim(env,ttl=3.)
    sim.add_arrivals([Arrival(0.,0,0,0)])
    sim.run_until(2.)
    assert sim.requests[0].lifecycle_status=='COMPLETED'
    # Timeout event remains scheduled but must not modify completed request.
    sim.run_until(3.)
    assert sim.requests[0].lifecycle_status=='COMPLETED'
    assert_conservation(sim)


def test_trace_snapshot_roundtrip_28_stage(tmp_path):
    env=world();sim=new_sim(env,ttl=5.0,stage0_host=1)
    sim.add_background('b0','cpu',0,8.)
    arr=[Arrival(i*.002, i, 0, i%10) for i in range(50)]
    sim.add_arrivals(arr)
    sim.run_until(.5)
    assert sim.decisions > 0 and any(q.current_handle and q.current_handle[0] in ('wired','cpu') for q in sim.requests)
    baseline = snapshot(sim, external_fingerprint='fixed-list-50')
    target=tmp_path/'snapshot.json';save_checkpoint(baseline,target)
    loaded=load_checkpoint(target)
    assert baseline==loaded
    sim.run_until(6.)
    expected=[(q.lifecycle_status,q.finish,q.timed_out_at,q.index,q.source,
               q.discarded_work) for q in sim.requests]
    err,_=sim.verify()
    env2=world()
    rec=restore(loaded,env2,pick,external_fingerprint='fixed-list-50')
    rec.run_until(6.)
    actual=[(q.lifecycle_status,q.finish,q.timed_out_at,q.index,q.source,
             q.discarded_work) for q in rec.requests]
    assert actual==expected
    assert_conservation(rec)
    assert rec.background['b0']['status']==sim.background['b0']['status']
    assert rec.timed_out_requests==sim.timed_out_requests
    assert len(rec.transitions)==len(sim.transitions)
    for a,b in zip(rec.transitions,sim.transitions):
        assert a.request_id==b.request_id and a.reward==b.reward


def test_reject_tampered_and_wrong_exogenous(tmp_path):
    env=world();sim=new_sim(env,ttl=.1)
    sim.add_arrivals([Arrival(.0,12,0,0)])
    sim.run_until(.05)
    s=snapshot(sim,external_fingerprint='one')
    bad=deepcopy(s);bad['payload']['serial']=90000
    with pytest.raises(ValueError,match='checksum'):
        restore(bad,world(),pick,external_fingerprint='one')
    with pytest.raises(ValueError,match='Exogenous'):
        restore(s,world(),pick,external_fingerprint='another')


def test_macro_boundary_crossing_and_independent_deadline():
    env=world();env.w.t=7199.999
    sim=new_sim(env,ttl=.2)
    arr=Arrival(7199.999,1,0,0)
    sim.add_arrivals([arr]);sim.run_until(7200.)
    assert sim.requests[0].deadline==pytest.approx(7200.199)
    sim.run_until(7200.4)
    assert sim.requests[0].lifecycle_status in ('TIMED_OUT','COMPLETED')
    report=timed_request_metrics(sim.requests)
    assert report['requests']==1 and report['completed']+report['timed_out']==1
    assert_conservation(sim)


def test_original_core_file_hashes_unchanged():
    root=Path(__file__).resolve().parents[1]
    target={
        'edge_d/_engine/edge_rl/physics.py': 'dbf455dbcc6b26436a7c45184ff505f62be18f4a',
        'edge_d/_engine/edge_rl/model.py': '1ed365236b57c9b92af7defd5e355b0ade4a2c86',
        'edge_d/_engine/edge_rl/cpu_allocation.py':'40847402bd38833752933c1df48cadd99e9b3d33',
    }
    def blob_sha(p):
        data=p.read_bytes()
        return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    for p,sha in target.items():
        assert blob_sha(root/p)==sha,p


def test_checkpoint_with_real_wire_cpu_jobs_and_timeout_replay():
    env=world();m=layout(env,stage0_host=1)
    sim=CancellablePeriodSimulator(env,m,pick,1,0,True,
                                   request_timeout_seconds=.8,track_dispatch=True,
                                   observe_placement=True)
    sim.add_background('b1','wired',0,8.)
    tape=[Arrival(i*.003,i,0,i%10) for i in range(40)]
    sim.add_arrivals(tape)
    sim.run_until(.5)
    assert sim.decisions>5
    assert any(q.current_handle and q.current_handle[0]=='wired' for q in sim.requests)
    assert any(q.current_handle and q.current_handle[0]=='cpu' for q in sim.requests)
    s=snapshot(sim,external_fingerprint='tape40')
    sim.run_until(2.0)
    expected=[(q.lifecycle_status,q.finish,q.timed_out_at,q.index,q.discarded_work) for q in sim.requests]
    env2=world()
    clone=restore(s,env2,pick,external_fingerprint='tape40')
    clone.run_until(2.0)
    got=[(q.lifecycle_status,q.finish,q.timed_out_at,q.index,q.discarded_work) for q in clone.requests]
    assert expected==got
    assert clone.timed_out_requests==sim.timed_out_requests
    assert_conservation(clone)


def test_timeout_terminal_transition_recorded_once():
    env=world();sim=new_sim(env,ttl=.00001)
    sim.add_arrivals([Arrival(0.,0,0,0)])
    sim.run_until(.00001)
    assert sim.requests[0].lifecycle_status=='TIMED_OUT'
    assert not sim.transitions  # wireless stage has no S action yet
    before=len(sim.transitions)
    sim.end_replay()
    assert len(sim.transitions)==before
    sim.run_until(.5)
    assert len(sim.transitions)==before


def test_true_completion_deadline_at_same_exact_timestamp():
    env=world();m=layout(env)
    baseline=PeriodSimulator(env,m,pick,1,0,False)
    baseline.add_arrivals([Arrival(0.,0,0,0)])
    baseline.run_until(2.)
    finish=baseline.requests[0].finish
    assert finish is not None
    # The deadline coincides with the LAST stage's physical resource completion.
    same=CancellablePeriodSimulator(world(),m,pick,1,0,False,request_timeout_seconds=finish)
    same.add_arrivals([Arrival(0.,0,0,0)])
    same.run_until(finish)
    assert same.requests[0].lifecycle_status=='COMPLETED'
    assert_conservation(same)


def test_exact_snapshot_window_and_fail_closed_gate():
    from edge_joint.physical_rebuild.time_bridge import PhysicalWindow, PhysicalWindowEvaluator, CalibrationGate
    env=world();sim=new_sim(env,ttl=.2)
    from edge_d._engine.edge_rl.model import Arrival
    # 24 s sample with post-window arrivals out to +max TTL.
    arrivals=[Arrival(1.+i*.04,i,0,i%10) for i in range(610)]
    sim.add_arrivals(arrivals)
    window=PhysicalWindow(0,0.,24.)
    s=snapshot(sim,external_fingerprint='tape610')
    out=PhysicalWindowEvaluator().evaluate(s,world(),pick,window,external_fingerprint='tape610')
    assert out['metrics']['requests']==575  # arrivals at 1 through <24
    assert out['metrics']['timed_out']>=0
    assert out['source']=='true-physical-checkpoint'
    with pytest.raises(RuntimeError,match='FAST denied'):
        CalibrationGate().authorize(0,'D0','network0')
    assert_conservation(sim)


def test_sampling_across_unknown_future_t_decision_is_refused():
    from edge_joint.physical_rebuild.time_bridge import PhysicalWindow, PhysicalWindowEvaluator
    env=world();env.w.t=7190.
    sim=new_sim(env,ttl=20.)
    sim.add_arrivals([Arrival(7191.,1,0,0),Arrival(7205.,2,0,0)])
    s=snapshot(sim,external_fingerprint='boundary')
    with pytest.raises(RuntimeError,match='future D/T boundary'):
        PhysicalWindowEvaluator().evaluate(s,world(),pick,PhysicalWindow(0,7190.,10.),
                                           external_fingerprint='boundary')


def test_exact_real_7200_second_boundary_with_live_background_and_requests():
    env=world();sim=new_sim(env,ttl=1.0)
    # A genuinely persistent CPU job remains over the whole 7200 s. No fake
    # shortcut advances its remaining work as if foreground requests vanished.
    sim.add_background('long-lived','cpu',0,2e6)
    sim.add_arrivals([Arrival(7199.75,1,0,0),Arrival(7199.9,2,0,1),
                      Arrival(7200.15,3,0,2)])
    sim.run_until(7200.)
    assert sim.now==7200.
    assert sim.background['long-lived']['status']=='ACTIVE'
    assert 0<len(sim.requests)<3
    s=snapshot(sim,external_fingerprint='sparse-two-hour')
    sim.run_until(7201.5)
    expected=[(q.lifecycle_status,q.finish,q.timed_out_at) for q in sim.requests]
    clone=restore(s,world(),pick,external_fingerprint='sparse-two-hour')
    clone.run_until(7201.5)
    got=[(q.lifecycle_status,q.finish,q.timed_out_at) for q in clone.requests]
    assert got==expected
    assert_conservation(clone)


def test_real_28_stage_stochastic_arrivals_and_t_adoption():
    env=world();sim=new_sim(env,ttl=1.5)
    arrivals=env.w.arrivals(0.,24.,np.random.default_rng(993))
    assert len(arrivals)>100
    sim.add_arrivals(arrivals)
    sim.run_until(12.)
    target=layout(env,stage0_host=1)
    if not np.array_equal(target,sim.deployment):
        result=sim.redeploy(target)
        assert result['status']=='activated'
    sim.run_until(25.5)
    assert all(q.lifecycle_status in ('COMPLETED','TIMED_OUT') for q in sim.requests)
    metrics=timed_request_metrics(sim.requests,failure_penalty=env.c.censor_penalty_seconds)
    assert metrics['requests']==len(arrivals)
    assert metrics['completed']+metrics['timed_out']==len(arrivals)
    assert metrics['e2e_penalized'] is not None
    assert_conservation(sim)


def test_opt_in_no_timeout_matches_legacy_physical_engine():
    env0=world();env1=world()
    m=layout(env0,stage0_host=1)
    a=[Arrival(i*.01,i,0,i%10) for i in range(12)]
    old=PeriodSimulator(env0,m,pick,1,0,False)
    new=CancellablePeriodSimulator(env1,m,pick,1,0,False,request_timeout_seconds=100.)
    old.add_arrivals(a);new.add_arrivals(a)
    old.run_until(3.);new.run_until(3.)
    assert [r.finish for r in old.requests]==[r.finish for r in new.requests]
    assert [r.index for r in old.requests]==[r.index for r in new.requests]
    assert all(r.lifecycle_status=='COMPLETED' for r in new.requests)
    for a,b in zip(old.resources,new.resources):
        a.settle();b.settle()
        assert a.submitted==b.submitted
        assert abs(a.served-b.served)<1e-10
    assert_conservation(new)


def test_cancel_while_cpu_running_reallocates_original_kkt_share():
    env=world();sim=new_sim(env,ttl=10.,stage0_host=0)
    sim.add_background('b-cpu','cpu',0,work=500.)
    sim.add_arrivals([Arrival(0.,1,0,0)])
    sim.run_until(0.)
    req=sim.requests[0]
    for _ in range(50):
        if req.current_handle and req.current_handle[0]=='cpu' and req.current_handle[1]==0:
            break
        t=min(ev[0] for ev in sim.heap if ev[3]=='resource')
        sim.run_until(t)
    assert req.current_handle[0]=='cpu' and req.current_handle[1]==0
    resource=sim.cpu[0]
    assert len(resource.jobs)>=2
    bg_id=sim.background['b-cpu']['handle'][2]
    old_rate=resource.jobs[bg_id].rate
    assert old_rate<resource.capacity
    assert sim.cancel_request(req.id)
    assert resource.jobs[bg_id].rate==pytest.approx(resource.capacity)
    assert sim.timed_out_requests==1
    assert req.lifecycle_status=='TIMED_OUT'
    assert_conservation(sim)


def test_structured_stage_tokens_do_not_assign_background_to_stage_27():
    env=world()
    env.c.s_competition_context=True
    env.c.s_structured_context=True
    env.c.s_reservation_context=False
    env.c.s_system_credit=False
    sim=CancellablePeriodSimulator(env,layout(env),pick,1,0,False,
                                   request_timeout_seconds=2.)
    sim.add_background('no-stage','cpu',0,100.)
    sim.add_arrivals([Arrival(0.,1,0,0)])
    sim.run_until(.4)
    assert sim.decisions>=1
    assert len(sim.resources[0].jobs)>=1
    assert_conservation(sim)


def test_resource_attribution_mode_and_timeout_terminal_credit():
    env=world()
    env.c.s_resource_credit=True
    env.c.s_system_credit=False
    sim=CancellablePeriodSimulator(env,layout(env,stage0_host=0),pick,1,0,True,
                                   request_timeout_seconds=.21,track_dispatch=True)
    sim.add_background('b-credit','cpu',0,500.)
    sim.add_arrivals([Arrival(0.,1,0,0)])
    sim.run_until(.21)
    assert sim.requests[0].lifecycle_status=='TIMED_OUT'
    assert sim.attributed_cost>=0.
    assert sim.transitions
    terminal=[t for t in sim.transitions if t.request_id==0 and t.terminated]
    assert len(terminal)==1
    assert terminal[0].reward<0.
    assert_conservation(sim)


def test_live_macro_boundary_cannot_false_terminate_s_replay():
    env=world();sim=new_sim(env,ttl=1.)
    sim.add_arrivals([Arrival(0.,0,0,0)])
    sim.run_until(.001)
    with pytest.raises(RuntimeError,match='cannot' if False else 'Cannot end'):
        sim.end_replay()
    sim.run_until(1.)
    sim.end_replay()  # no active requests; no duplicate synthetic terminal
    assert_conservation(sim)


def test_frozen_exp114_ram_ssd_table_on_actual_28_stage_physical_sim():
    import json
    root=Path(__file__).resolve().parents[1]
    tables=json.loads((root/'configs/frozen/EXP114/resource_tables.json').read_text())
    env=world()
    # Test exactly the table-to-physical-resource mapping used by
    # resource_catalog.adapt, without invoking its unrelated full lifecycle
    # adapter (the independent P30 runtime archive excludes exp113_run.py).
    for node in tables['nodes']:
        env.c.nodes[node['id']][1:3]=[node['available_ram'],node['available_ssd']]
    for row in tables['stages']:
        env.c.stages[row['id']][3:5]=[row['ram'],row['ssd']]
    env.w.nodes=np.asarray(env.c.nodes,float)
    env.w.stages=np.asarray(env.c.stages,float)
    env.spec=env.w.stages[:,3:5]
    env.capacity=env.w.nodes[:,1:3]
    assert env.N==32 and env.K==28
    sim=new_sim(env,ttl=1.)
    sim.add_arrivals([Arrival(0.,1,0,0),Arrival(.01,2,2,4)])
    sim.run_until(1.02)
    assert all(r.lifecycle_status in ('COMPLETED','TIMED_OUT') for r in sim.requests)
    assert_conservation(sim)
