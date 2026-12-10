"""Topology and stage-flow checks against the original native data semantics."""
from types import SimpleNamespace
import numpy as np
import pytest
from edge_joint.multiscale.native_sparse import NativeSparseFluid


def toy(n=3, chain=(0,1)):
    # Native node columns: CPU, RAM, SSD, wireless and region.
    nodes=np.array([[40.,500.,500.,80.,0]]*n)
    stages=np.array([[2.,3.,1.,2.,2.],[5.,4.,1.,2.,2.]])
    directed=[(u,v,100.) for u in range(n) for v in range(n) if u!=v]
    eid={(u,v):i for i,(u,v,_) in enumerate(directed)}
    routes=[[() if u==v else (eid[u,v],) for v in range(n)] for u in range(n)]
    world=SimpleNamespace(c=SimpleNamespace(n=n,k=2,services=[list(chain)]),nodes=nodes,
                          stages=stages,routes=routes,directed=directed)
    return world


def dispatch(fluid,layout=None):
    if layout is None:layout=np.ones((fluid.stages,fluid.nodes),dtype=bool)
    p=np.zeros((fluid.stages,fluid.nodes,fluid.nodes))
    p[...,0]=1.
    fluid.set_dispatch(layout,p)
    return p


def test_flow_matches_native_stage_order_and_wired_transfers():
    fluid=NativeSparseFluid(toy())
    dispatch(fluid)
    assert fluid.operation_count > 2*3
    r=fluid.advance(10.,np.array([[1.],[0.],[0.]]),dt=.1)
    assert abs(r['admitted']-10.)<1e-9
    assert abs(r['completed']+r['pending']-10.)<1e-7
    # Wireless upload is mandatory, then stage-0 CPU, then stage-1 CPU.
    assert fluid.resource_served[0]>0
    assert fluid.resource_served[fluid.nodes+len(fluid.directed)]>0
    assert fluid.snapshot().conservation_error<1e-7


def test_existing_link_jobs_keep_old_destination_after_redeployment():
    fluid=NativeSparseFluid(toy())
    layout=np.ones((2,3),bool)
    dispatch(fluid,layout)
    op=fluid.link_ops[0,1,0,0]
    # A stage already travelling to CPU-0 must finish at CPU-0 even after
    # new deployment makes CPU-0 ineligible for future stage 0 dispatches.
    fluid.queue[op]=3.
    fluid.admitted=3.
    new_layout=layout.copy();new_layout[0,0]=False
    p=np.zeros((2,3,3));p[0,:,1]=1.;p[1,:,0]=1.
    fluid.set_dispatch(new_layout,p)
    fluid.advance(0.1,np.zeros((3,1)),dt=.1)
    assert fluid.queue[fluid.cpu[0,0]]>0
    assert fluid._check()<1e-7


def test_conditional_s_distribution_and_replay_legality():
    fluid=NativeSparseFluid(toy())
    layout=np.ones((2,3),bool);layout[0,0]=False
    wrong=np.zeros((2,3,3));wrong[:,:,0]=1.
    with pytest.raises(ValueError):fluid.set_dispatch(layout,wrong)
    right=np.zeros((2,3,3));right[0,:,1]=1.;right[1,:,0]=1.
    fluid.set_dispatch(layout,right)
    assert fluid._kernel.shape==(fluid.operation_count,)*2
    assert fluid._kernel.nnz<fluid.operation_count*fluid.nodes


def test_32_nodes_28_stages_sparse_not_quadratic():
    n=32
    nodes=np.array([[100.,5000.,5000.,100.,0]]*n)
    stages=np.array([[2.,3.,1.,2.,2.]]*28)
    # A two-hop ring path: check scale and deterministic path indices.
    directed=[(u,(u+1)%n,100.) for u in range(n)]+[((u+1)%n,u,100.) for u in range(n)]
    routes=[[tuple(range((v-u)%n)) if False else (() if u==v else (u,)) for v in range(n)] for u in range(n)]
    world=SimpleNamespace(c=SimpleNamespace(n=n,k=28,services=[list(range(28))]),
                          nodes=nodes,stages=stages,directed=directed,routes=routes)
    f=NativeSparseFluid(world)
    assert f.operation_count<100_000
    assert f._kernel.nnz< f.operation_count*32
    # Deploy all positions: 28*32*2 footprint per node is within RAM/SSD.
    dispatch(f)
    r=f.advance(1.,np.zeros((n,1)),dt=.5)
    assert r['pending']==0


def test_dag_integrator_avoids_fake_per_hop_macro_delay():
    # No resource is saturated. Long 900s segments must not manufacture
    # 15-minute waiting per service/link operation.
    fast=NativeSparseFluid(toy())
    lagged=NativeSparseFluid(toy())
    dispatch(fast);dispatch(lagged)
    demand=np.array([[0.2],[0.],[0.]])
    a=fast.advance(7200.,demand,dt=900.,integration='dag')
    b=lagged.advance(7200.,demand,dt=900.,integration='lagged')
    assert a['pending']<1e-7
    assert b['pending']>100
    assert a['exact_e2e'] is False


def test_dag_overload_keeps_backlog_and_respects_work_capacity():
    w=toy()
    w.nodes[:,0]=2.
    f=NativeSparseFluid(w)
    dispatch(f)
    r=f.advance(7200.,np.array([[5.],[0.],[0.]]),dt=900.)
    assert r['pending']>0
    assert abs(r['mass_residual'])<1e-7
    assert np.all(f.resource_served <= f.capacities*7200.+1e-6)
    previous=r['pending']
    second=f.advance(7200.,np.array([[5.],[0.],[0.]]),dt=900.)
    assert second['pending']>previous
