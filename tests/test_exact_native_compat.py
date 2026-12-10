"""Runs only with the original historical event engine present in the checkout."""
from types import SimpleNamespace
import numpy as np
import pytest
from edge_joint.multiscale.exact_stream import streaming_simulator_type
from edge_joint.multiscale.exact_macro import ExactMacroRunner


def world_pair():
    model=pytest.importorskip('edge_d._engine.edge_rl.model')
    period=pytest.importorskip('edge_joint.adaptive_physics')
    c=SimpleNamespace(
        n=2,k=2,users=4,physical_node_ids=[],
        nodes=[[2.,12.,64.,300.,0],[2.,12.,64.,300.,0]],
        links=[[0,1,200.,1.]],services=[[0,1]],
        stages=[[1.,.5,1.,1.,1.],[1.,.5,1.,1.,1.]],
        region_phases=[0.],preferences=[[1.]],user_rate=.1,
        daily_amplitude=0.,day_seconds=86400.,period_seconds=7200.,
        latency_ref_seconds=1.,censor_penalty_seconds=10.)
    w=model.World(c)
    w.t=0.
    env=SimpleNamespace(w=w,N=2,K=2,spec=w.stages[:,3:5],
        capacity=w.nodes[:,1:3],
        cost={'holding_weight':.01,'resource_normalizer':1.,
        'switch_weight':.01,'removal_ratio':.25})
    return model,period,env


def test_stream_physics_matches_uncut_original_callbacks_and_delays():
    model,period,env=world_pair()
    initial=np.array([[1,1],[1,1]],dtype=bool)
    scheduler=lambda obs,mask: int(np.flatnonzero(mask)[0])
    normal=period.PeriodSimulator(env,initial,scheduler,1,0,False)
    cls=streaming_simulator_type(period.PeriodSimulator)
    exact=cls(env,initial,scheduler,1,0,False,max_active=1000,
              max_heap=5000,max_events_per_window=100_000)
    completed=[]
    exact.completed_observer=lambda r:completed.append((r.id,r.finish-r.arrival.time))
    sequence=[model.Arrival(t,i%4,i%2,0) for i,t in enumerate(
        [.1,.2,.3,.45,.7,.9,1.1,1.5,1.8,2.4,3.9,4.01,4.1,5.0])]
    for boundary in [1.,2.,4.,6.,10.,20.]:
        arrivals=[a for a in sequence if (0. if boundary==1 else previous)<=a.time<boundary]
        normal.add_arrivals(arrivals)
        exact.add_arrivals(arrivals)
        normal.run_until(boundary)
        exact.run_until(boundary)
        exact.compact()
        assert normal.active_requests==exact.active_requests
        assert np.allclose([r.outstanding() for r in normal.resources],
                           [r.outstanding() for r in exact.resources],atol=1e-8)
        assert exact.stream_stats().total_arrivals==len([a for a in sequence if a.time<boundary])
        previous=boundary
    expected=[(r.id,r.finish-r.arrival.time) for r in normal.requests]
    assert all(r.finish is not None for r in normal.requests)
    assert [x[0] for x in sorted(completed)] == [x[0] for x in sorted(expected)]
    assert np.allclose([x[1] for x in sorted(completed)],
                       [x[1] for x in sorted(expected)],atol=1e-9)
    assert exact.total_native_completions==len(sequence)
    assert exact.stream_checkpoint().active_requests==0
    assert len(exact.requests)==0


def test_streaming_macro_deadline_is_true_original_native_cohort():
    model,period,env=world_pair()
    layout=np.array([[1,0],[1,0]],bool)
    cls=streaming_simulator_type(period.PeriodSimulator)
    sim=cls(env,layout,lambda obs,mask:0,1,0,False)
    native=period.PeriodSimulator(env,layout,lambda obs,mask:0,1,0,False)
    ex0=[model.Arrival(t,i%4,0,0) for i,t in enumerate([.1,.2,3.9])]
    ex1=[model.Arrival(t,i%4,0,0) for i,t in enumerate([4.02,4.1])]
    runner=ExactMacroRunner(sim,period_seconds=4.,tail_seconds=1.,
                            delay_weight=10.,failure_penalty_seconds=10.)
    runner.advance(ex0)
    observed=runner.advance(ex1).scored_from_previous[0]
    native.add_arrivals(ex0+ex1)
    native.run_until(5.)
    penalty=[]
    for r in native.requests:
        if 0.<=r.arrival.time<4.:
            penalty.append(r.finish-r.arrival.time if r.finish is not None and r.finish<=5.
                 else 5.-r.arrival.time+10.)
    assert observed.arrivals==len(penalty)
    assert observed.mean_penalized_e2e_seconds==pytest.approx(np.mean(penalty),abs=1e-10)
    assert observed.p99_penalized_e2e_seconds==pytest.approx(np.quantile(penalty,.99),abs=1e-10)
    assert runner.sim.stream_stats().active>=0


def test_original_S_real_transitions_stream_without_eight_GS_terminal():
    model,period,env=world_pair()
    layout=np.array([[1,0],[1,0]],bool)
    cls=streaming_simulator_type(period.PeriodSimulator)
    sim=cls(env,layout,lambda obs,mask:0,1,0,True,
            stream_training=True,max_active=1000,max_buffered_transitions=1000)
    accepted=[]
    runner=ExactMacroRunner(sim,period_seconds=4.,tail_seconds=1.,
                            delay_weight=10.,failure_penalty_seconds=10.,
                            micro_seconds=.5,
                            s_transition_sink=lambda transitions,gs:
                                  accepted.extend((gs,t) for t in transitions))
    first=runner.advance([model.Arrival(.1,0,0,0),model.Arrival(.2,1,0,0)])
    second=runner.advance([])
    assert len(accepted)>=2
    assert first.collected_s_transitions+second.collected_s_transitions==len(accepted)
    assert not sim.transitions
    assert not sim.local_transitions
    assert all(item.collection_step>=0 for _,item in accepted)
    assert all(item.request_id in (0,1) for _,item in accepted)
