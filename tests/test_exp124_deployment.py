"""Zero physical-GS contracts for the real EXP124 deployment Actor."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from edge_joint.core_deployment import PairPlacementPolicy, exact_layout_scores, matrix_hamming
from edge_joint.joint_action_design import decode_scores
from tests.test_exp123_value import state_fixture


def legal(layout,spec,capacity):return layout.any(1).all() and np.all(layout.T@spec<=capacity+1e-7)


def actual_resources():
    table=json.loads(Path('runs/results/EXP114/resource_tables.json').read_text(encoding='utf8'))
    return np.array([[x['ram'],x['ssd']] for x in table['stages']]),np.array([[x['available_ram'],x['available_ssd']] for x in table['nodes']])


def test_exhaustive_unique_legal_target_and_global_optimality():
    spec=np.ones((2,2));capacity=np.array([[1.,1.],[2.,2.],[1.,1.]])
    feasible=[np.array(bits,dtype=bool).reshape(2,3) for bits in product([0,1],repeat=6)]
    feasible=[x for x in feasible if legal(x,spec,capacity)]
    for target in feasible:
        scores=exact_layout_scores(target);selected=decode_scores(scores,spec,capacity).matrix
        assert np.array_equal(selected,target)
        for other in feasible:
            assert np.sum(scores*target)-np.sum(scores*other)==matrix_hamming(target,other)
    scores=np.array([[4.,3.,-2.],[100.,0.,-1.]])
    solved=decode_scores(scores,spec,capacity)
    assert solved.objective==max(np.sum(scores*x) for x in feasible)


def test_real_legal_layouts_are_exactly_representable():
    spec,capacity=actual_resources();rng=np.random.default_rng(312)
    base=decode_scores(rng.normal(size=(28,32)),spec,capacity).matrix
    recovered=decode_scores(exact_layout_scores(base),spec,capacity).matrix
    assert np.array_equal(base,recovered)
    sparse=np.zeros((28,32),bool);sparse[np.arange(28),np.arange(28)]=1
    assert legal(sparse,spec,capacity)
    assert np.array_equal(decode_scores(exact_layout_scores(sparse),spec,capacity).matrix,sparse)


def test_gaussian_density_and_gradient_boundary():
    state=state_fixture();net=PairPlacementPolicy(seed=7)
    a=net.sample(state,np.random.default_rng(9))
    assert a['score'].shape==(3,5) and not a['score'].requires_grad and a['mean'].requires_grad
    expected=(-.5*((a['score']-a['mean'])/.5)**2-np.log(.5)-.5*np.log(2*np.pi)).sum()
    torch.testing.assert_close(a['log_prob'],expected)
    torch.testing.assert_close(net.log_prob(state,a['score']),a['log_prob'],rtol=0,atol=0)
    layout=net.decode(a['score'],state);assert isinstance(layout.matrix,np.ndarray)
    (-a['log_prob']*2.).backward()
    assert sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)>0
    with pytest.raises(ValueError):net.log_prob(state,np.ones((3,4)))


def test_pair_outputs_equivariant_not_global_896_projection():
    state=state_fixture();net=PairPlacementPolicy(seed=7)
    pn=torch.tensor([3,1,4,0,2]);pk=torch.tensor([2,0,1]);invn=torch.argsort(pn);invk=torch.argsort(pk)
    relabelled=deepcopy(state)
    for key in ('node','capacity'):relabelled[key]=state[key][pn]
    for key in ('stage','stage_spec'):relabelled[key]=state[key][pk]
    relabelled['relation']=state['relation'][pk][:,pn]
    relabelled['link_index']=invn[state['link_index']];relabelled['serial_index']=invk[state['serial_index']]
    torch.testing.assert_close(net(relabelled),net(state)[pk][:,pn],atol=1e-7,rtol=1e-5)
    assert net.score_head[-1].out_features==1


def test_true_state_and_resource_changes_affect_local_scores():
    state=state_fixture();net=PairPlacementPolicy(seed=7);base=net(state)
    variants=[]
    demand=deepcopy(state);demand['relation'][1,2,5]+=8.;variants.append(demand)
    cpu=deepcopy(state);cpu['relation'][1,2,1]+=4.;variants.append(cpu)
    link=deepcopy(state);link['link'][0,1]+=6.;variants.append(link)
    resource=deepcopy(state);resource['capacity'][2]*=.1;variants.append(resource)
    for changed in variants:assert torch.max(torch.abs(net(changed)-base)).item()>1e-7
    # The same shared neural head produces distinct pair values, not 896 copies.
    assert base.std().item()>1e-7


def test_score_controls_coverage_location_and_redundancy():
    spec=np.ones((2,2));capacity=np.full((3,2),4.)
    a=decode_scores([[-1,-2,-3],[-3,-1,-2]],spec,capacity).matrix
    b=decode_scores([[-2,-1,-3],[-3,-2,-1]],spec,capacity).matrix
    c=decode_scores(np.ones((2,3)),spec,capacity).matrix
    assert a.sum()==b.sum()==2 and matrix_hamming(a,b)==4 and c.sum()==6


def test_gradient_changes_later_scores_and_mean_layout():
    state=state_fixture();state['relation'][...,0]=0
    net=PairPlacementPolicy(seed=7);rng=np.random.default_rng(9)
    previous=net(state).detach().clone();before=net.decode(previous,state).matrix
    opt=torch.optim.Adam(net.parameters(),lr=.01)
    a=net.sample(state,rng);opt.zero_grad();(-a['log_prob']).backward();opt.step()
    after=net(state).detach()
    assert not torch.equal(previous,after)
    # Tests the ability to move the actual integer action, not physical benefit.
    assert matrix_hamming(before,net.decode(after,state).matrix)>0


def test_sampler_rng_and_unbounded_mean_output():
    state=state_fixture();a=PairPlacementPolicy(seed=7);b=PairPlacementPolicy(seed=7)
    x=a.sample(state,np.random.default_rng(123));y=b.sample(state,np.random.default_rng(123))
    torch.testing.assert_close(x['score'],y['score'],rtol=0,atol=0)
    with torch.no_grad():a.score_head[-1].bias.fill_(12.)
    assert float(a(state).detach().min())>10.
    assert a.sample(state,np.random.default_rng(4),True)['log_prob'] is None
