"""Zero-GS structural, return-target and optimizer contracts for EXP124."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from edge_joint.core_value import CoreGraphValue, CoreValue


def state_fixture():
    rng=np.random.default_rng(123);tensor=lambda x:torch.tensor(x,dtype=torch.float32)
    n,k=5,3
    return dict(node=tensor(rng.normal(size=(n,28))),stage=tensor(rng.normal(size=(k,20))),
        relation=tensor(rng.normal(size=(k,n,8))),link=tensor(rng.normal(size=(6,3))),
        link_index=torch.tensor([[0,1,1,2,3,4],[1,0,2,1,4,3]]),
        serial_index=torch.tensor([[0,1],[1,2]]),global_features=tensor(rng.normal(size=30)),
        stage_spec=tensor([[1.,2.],[2.,1.],[1.,1.]]),capacity=tensor(np.full((n,2),20.)))


def test_keep_and_baseline_exactly_candidate_independent():
    state=state_fixture();net=CoreGraphValue(seed=3)
    a=torch.zeros((3,5));a[:,0]=1
    b=torch.zeros_like(a);b[:,3]=1
    va,qa=net(state,a);vb,qb=net(state,b)
    assert torch.equal(va,vb)
    assert torch.equal(qa[0],qb[0])
    assert abs(float((qa[1]-qb[1]).detach()))>1e-8
    # Exact invariance holds for arbitrary input candidates, not only this pair.
    for candidate in (torch.ones_like(a),torch.eye(3,5),b*2.-1.):
        v,q=net(state,candidate)
        assert torch.equal(v,va) and torch.equal(q[0],qa[0])


def test_keep_has_no_candidate_derivative_but_red_has_one():
    state=state_fixture();candidate=torch.eye(3,5).requires_grad_();net=CoreGraphValue(seed=3)
    _,q=net(state,candidate)
    keep=torch.autograd.grad(q[0],candidate,retain_graph=True,allow_unused=True)[0]
    # Concatenation may create a zero derivative rather than an absent tensor.
    assert keep is None or torch.count_nonzero(keep)==0
    red=torch.autograd.grad(q[1],candidate)[0]
    assert torch.isfinite(red).all() and torch.count_nonzero(red)>0


def test_keep_reads_the_real_old_layout_and_queues():
    state=state_fixture();net=CoreGraphValue(seed=4);candidate=torch.eye(3,5)
    old=net.q_values(state,candidate)[0]
    changed=deepcopy(state);changed['relation'][:,:,0]+=1.
    assert abs(float((net.q_values(changed,candidate)[0]-old).detach()))>1e-8
    changed=deepcopy(state);changed['node'][:,0]+=1.
    assert abs(float((net.q_values(changed,candidate)[0]-old).detach()))>1e-8


def test_only_actual_action_has_a_value_target_and_single_optimizer_ownership():
    state=state_fixture();candidate=torch.eye(3,5);critic=CoreValue(seed=3)
    ids=[id(p) for group in critic.optimizer.param_groups for p in group['params']]
    assert len(ids)==len(set(ids))==len(list(critic.online.parameters()))
    # Build Adam momentum on REDEPLOY first; a later KEEP-only batch must not
    # accidentally advance its head through a zero-gradient momentum update.
    critic.update([dict(state=state,candidate=candidate,action=1,target=-2.)])
    before=deepcopy(critic.online.redeploy_head.state_dict())
    info=critic.update([dict(state=state,candidate=candidate,action=0,target=-3.)])
    assert info['actual_KEEP_samples']==1 and info['actual_REDEPLOY_samples']==0
    assert info['actual_samples']==1 and info['gradnorm']>0 and info['parameter_delta']>0
    for name,value in critic.online.redeploy_head.state_dict().items():assert torch.equal(value,before[name])
    assert all(p.grad is None for p in critic.online.redeploy_head.parameters())
    assert all(p.grad is None for p in critic.target.parameters())
    assert -1.00001<=info['shared_V_Q_gradient_cosine']<=1.00001


def test_full_optimizer_target_and_rng_independent_restore():
    state=state_fixture();candidate=torch.eye(3,5);critic=CoreValue(seed=7)
    batch=[dict(state=state,candidate=candidate,action=i%2,target=-4.-i) for i in range(4)]
    critic.update(batch);restored=CoreValue(seed=99);restored.restore(critic.state())
    np.testing.assert_array_equal(critic.q_values(state,candidate),restored.q_values(state,candidate))
    a=critic.update(batch);b=restored.update(batch)
    assert a==b
    np.testing.assert_array_equal(critic.q_values(state,candidate),restored.q_values(state,candidate))
    np.testing.assert_array_equal(critic.q_values(state,candidate,True),restored.q_values(state,candidate,True))
    with pytest.raises(ValueError,match='Repeated'):critic.update([batch[0],batch[0]])
    with pytest.raises(ValueError,match='Nonfinite'):critic.update([dict(batch[0],target=float('nan'))])
    with pytest.raises(ValueError,match='T action'):critic.update([dict(batch[0],action=2)])


def test_shared_critic_node_and_stage_relabelling_invariance():
    state=state_fixture();candidate=torch.eye(3,5)
    pn=torch.tensor([3,1,4,0,2]);pk=torch.tensor([2,0,1]);invn=torch.argsort(pn);invk=torch.argsort(pk)
    perm=deepcopy(state)
    perm['node']=state['node'][pn];perm['capacity']=state['capacity'][pn]
    perm['stage']=state['stage'][pk];perm['stage_spec']=state['stage_spec'][pk]
    perm['relation']=state['relation'][pk][:,pn]
    perm['link_index']=invn[state['link_index']];perm['serial_index']=invk[state['serial_index']]
    net=CoreGraphValue(seed=4)
    for a,b in zip(net(state,candidate),net(perm,candidate[pk][:,pn])):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-7)
