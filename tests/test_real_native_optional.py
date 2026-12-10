"""Runs on a checkout of the historical repository (not on standalone ZIP).

Unlike mocked adapter checks, this exercises the original event-queue,
per-request CPU KKT and multi-stage callback path. For offline standalone
packages without edge_d, it is explicitly skipped, not reported as passed.
"""
from types import SimpleNamespace
import numpy as np
import pytest
from edge_joint.multiscale.native_continuous import advance_native_reference
from edge_joint.multiscale.native_pair import PairedNativeFluidReference
from edge_joint.multiscale.native_sparse import NativeSparseFluid


def test_original_period_simulator_nonterminal_windows():
    # Import only on a real repository checkout. The standalone prototype ZIP
    # does NOT contain the historical engine and must not claim integration.
    model=pytest.importorskip('edge_d._engine.edge_rl.model')
    physics=pytest.importorskip('edge_joint.adaptive_physics')
    c=SimpleNamespace(
        n=2,k=2,users=4,physical_node_ids=[],
        nodes=[[2.,12.,64.,300.,0],[2.,12.,64.,300.,0]],
        links=[[0,1,200.,1.]],
        services=[[0,1]],
        stages=[[1.,.5,1.,1.,1.],[1.,.5,1.,1.,1.]],
        region_phases=[0.],preferences=[[1.]],user_rate=.1,
        daily_amplitude=0.,day_seconds=86400.,period_seconds=7200.,
        latency_ref_seconds=1.,censor_penalty_seconds=10.)
    w=model.World(c)
    w.t=0.
    env=SimpleNamespace(w=w,N=2,K=2,spec=w.stages[:,3:5],
        capacity=w.nodes[:,1:3],cost={'holding_weight':.01,
        'resource_normalizer':1.,'switch_weight':.01,'removal_ratio':.25})
    layout=np.array([[1,0],[1,0]],dtype=bool)
    sim=physics.PeriodSimulator(env,layout,lambda obs,mask: 0,
                                1,0,True)
    sim.trace_enabled=True
    arrivals=[model.Arrival(.1,0,0,0),model.Arrival(.2,1,0,0)]
    first=advance_native_reference(sim,arrivals,end=.3,capture_dispatch=True)
    assert first.checkpoint.active_requests==2
    assert first.unfinished_from_cohort==2
    assert not first.measurement.queued_at_start
    assert not first.aggregate_state_matched
    # A second call must use the SAME simulator: open CPU jobs and their event
    # callbacks continue to completion without an artificial terminal drain.
    second=advance_native_reference(sim,[],end=6.,capture_dispatch=True)
    assert second.checkpoint.active_requests==0
    assert second.new_s_transitions>=2
    assert second.measurement.queued_at_start
    assert second.checkpoint.completed_requests==2
    assert second.checkpoint.resource_capacities.shape==(2+2+2,)


def test_original_native_engine_paired_cold_start_reference():
    model=pytest.importorskip('edge_d._engine.edge_rl.model')
    physics=pytest.importorskip('edge_joint.adaptive_physics')
    c=SimpleNamespace(n=2,k=2,users=4,physical_node_ids=[],
        nodes=[[2.,12.,64.,300.,0],[2.,12.,64.,300.,0]],
        links=[[0,1,200.,1.]],services=[[0,1]],
        stages=[[1.,.5,1.,1.,1.],[1.,.5,1.,1.,1.]],
        region_phases=[0.],preferences=[[1.]],user_rate=.1,
        daily_amplitude=0.,day_seconds=86400.,period_seconds=7200.,
        latency_ref_seconds=1.,censor_penalty_seconds=10.)
    w=model.World(c);w.t=0.
    env=SimpleNamespace(w=w,N=2,K=2,spec=w.stages[:,3:5],
        capacity=w.nodes[:,1:3],cost={'holding_weight':.01,
        'resource_normalizer':1.,'switch_weight':.01,'removal_ratio':.25})
    layout=np.array([[1,0],[1,0]],bool)
    exact=physics.PeriodSimulator(env,layout,lambda obs,mask: 0,1,0,True)
    approx=NativeSparseFluid(w)
    p=np.zeros((2,2,2));p[:,:,0]=1.
    approx.set_dispatch(layout,p)
    pair=PairedNativeFluidReference(exact,approx,study_id='original-smoke',
                                    trajectory_id='cold0',policy_version=0)
    arrivals=[model.Arrival(.1,0,0,0),model.Arrival(.2,1,0,0)]
    first=pair.advance(arrivals,end=.3,dt=.01)
    second=pair.advance([],end=6.,dt=.1)
    assert first.exact.checkpoint.active_requests==2
    assert second.exact.checkpoint.active_requests==0
    assert second.exact.checkpoint.completed_requests==2
    assert first.error.matched_genesis and first.error.exogenous_trace_matched
    assert second.error.method=='paired_projection_comparison_not_e2e'
    assert second.exact.aggregate_state_matched is False
