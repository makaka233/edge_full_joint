"""EXP123 zero-physical-GS value representation and gradient contracts."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from edge_joint.joint_value import GraphValue, JointValue, extract_state


def state_fixture():
    rng=np.random.default_rng(123)
    tensor=lambda x:torch.tensor(x,dtype=torch.float32)
    n,k=5,3
    return dict(node=tensor(rng.normal(size=(n,28))),stage=tensor(rng.normal(size=(k,20))),
        relation=tensor(rng.normal(size=(k,n,8))),link=tensor(rng.normal(size=(6,3))),
        link_index=torch.tensor([[0,1,1,2,3,4],[1,0,2,1,4,3]]),
        serial_index=torch.tensor([[0,1],[1,2]]),global_features=tensor(rng.normal(size=30)),
        stage_spec=tensor([[1.,2.],[2.,1.],[1.,1.]]),capacity=tensor(np.full((n,2),20.)))


def test_candidate_is_absent_from_d_baseline_but_changes_q():
    state=state_fixture()
    a=torch.zeros((3,5));a[:,0]=1
    b=torch.zeros_like(a);b[:,3]=1
    for arm in ('J0','J1'):
        net=GraphValue(arm,seed=3)
        va,qa=net(state,a);vb,qb=net(state,b)
        assert torch.equal(va,vb)
        assert not torch.allclose(qa,qb,rtol=0.,atol=1e-8)


def test_matched_initial_outputs_and_unique_optimizer_ownership():
    state=state_fixture();candidate=torch.eye(3,5)
    j0=JointValue(123,'J0');j1=JointValue(123,'J1')
    for a,b in zip(j0.online(state,candidate),j1.online(state,candidate)):assert torch.equal(a,b)
    for model in (j0,j1):
        ids=[id(p) for g in model.optimizer.param_groups for p in g['params']]
        assert len(ids)==len(set(ids))
    j0.online.value(state).backward();j1.online.value(state).backward()
    assert all(p.grad is None for p in j0.online.q_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in j1.online.q_encoder.parameters())


def test_graph_equivariance_under_consistent_stage_node_relabeling():
    state=state_fixture();candidate=torch.eye(3,5)
    pn=torch.tensor([3,1,4,0,2]);pk=torch.tensor([2,0,1])
    invn=torch.argsort(pn);invk=torch.argsort(pk)
    perm=deepcopy(state)
    perm['node']=state['node'][pn];perm['capacity']=state['capacity'][pn]
    perm['stage']=state['stage'][pk];perm['stage_spec']=state['stage_spec'][pk]
    perm['relation']=state['relation'][pk][:,pn]
    perm['link_index']=invn[state['link_index']];perm['serial_index']=invk[state['serial_index']]
    for arm in ('J0','J1'):
        net=GraphValue(arm,seed=4)
        original=net(state,candidate);relabelled=net(perm,candidate[pk][:,pn])
        for a,b in zip(original,relabelled):torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-7)


def test_physical_and_serial_edges_affect_value():
    state=state_fixture();net=GraphValue('J1',seed=4)
    original=net.value(state)
    changed=deepcopy(state);changed['link_index']=state['link_index'].flip(1).roll(1,0)
    assert abs(float((net.value(changed)-original).detach()))>1e-8
    changed=deepcopy(state);changed['serial_index']=state['serial_index'].flip(0)
    assert abs(float((net.value(changed)-original).detach()))>1e-8


def test_fresh_gradient_target_and_full_optimizer_restore():
    state=state_fixture();candidate=torch.eye(3,5)
    for arm in ('J0','J1'):
        value=JointValue(123,arm)
        batch=[dict(state=state,candidate=candidate,action=i%2,target=-4.-i) for i in range(4)]
        z=value.update(batch)
        assert z['actual_samples']==4 and z['gradnorm']>0 and z['parameter_delta']>0
        assert value.samples==4 and value.updates==1
        restored=JointValue(99,arm);restored.restore(value.state())
        assert restored.samples==4 and restored.updates==1
        np.testing.assert_array_equal(value.q_values(state,candidate),restored.q_values(state,candidate))
        a=value.update(batch);b=restored.update(batch)
        assert a==b
        np.testing.assert_array_equal(value.q_values(state,candidate),restored.q_values(state,candidate))
        with pytest.raises(ValueError,match='Repeated'):value.update([batch[0],batch[0]])


def test_extract_bootstrap_uses_only_revealed_inputs_and_no_simulation():
    n,k=5,3
    w=NS(nodes=np.tile([20.,24.,160.,100.],(n,1)),stages=np.ones((k,5)),
        regions=np.arange(n)%4,stage_service=np.array([0,0,1]),
        directed=[(0,1,100.),(1,0,100.)],macro_time=0.,plan_period=0,
        node_demand=lambda:np.ones((n,10)),user_plan=NS(summary=lambda p:np.arange(20)/20.))
    e=NS(w=w,N=n,K=k,old=np.zeros((k,n)),spec=np.ones((k,2)),capacity=np.full((n,2),10.),c=NS(services=[[0,1],[2]]))
    before=e.old.copy();state=extract_state(e,None,1)
    assert state['node'].shape==(n,28) and state['relation'].shape==(k,n,8)
    assert state['global_features'].shape==(30,)
    assert float(state['global_features'][20])==1.
    assert float(state['global_features'][24])==0. # prior cohort count
    assert np.array_equal(before,e.old)


def test_pending_cohort_denominator_elapsed_and_known_completion():
    n,k=5,3
    resource=lambda: NS(jobs={},last=24.,capacity=100.,outstanding=lambda:0.)
    w=NS(nodes=np.tile([20.,24.,160.,100.],(n,1)),stages=np.ones((k,5)),
        regions=np.arange(n)%4,stage_service=np.array([0,0,1]),directed=[(0,1,100.),(1,0,100.)],
        macro_time=7200.,plan_period=1,node_demand=lambda:np.ones((n,10)),user_plan=NS(summary=lambda p:np.zeros(20)))
    e=NS(w=w,N=n,K=k,old=np.zeros((k,n)),spec=np.ones((k,2)),capacity=np.full((n,2),10.),c=NS(services=[[0,1],[2]]))
    requests=[NS(id=0,arrival=NS(time=1.),finish=3.,pending=None),NS(id=1,arrival=NS(time=20.),finish=None,pending=None)]
    sim=NS(deployment=np.zeros((k,n)),cpu_requests=set(),cpu=[resource() for _ in range(n)],
        wired=[resource(),resource()],wireless=[resource() for _ in range(n)],now=24.,requests=requests)
    state=extract_state(e,sim,2);g=state['global_features']
    np.testing.assert_allclose(g[24:29],np.r_[np.log1p(2),np.log1p(1),np.log1p(6),np.log1p(2),8/24],rtol=1e-6)
    assert sim.now==24. and requests[1].finish is None
