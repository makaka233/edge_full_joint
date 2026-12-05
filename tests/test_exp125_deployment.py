"""EXP125 zero physical-GS deployment contracts (not a learning-benefit claim)."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from edge_joint.core_deployment import FoundationPlacementPolicy, foundation_cpu_inputs
from edge_joint.joint_action_design import decode_foundation_scores, cpu_load_certificate
from tests.test_exp123_value import state_fixture


def fixture():
    s=state_fixture();s['cpu_capacity']=torch.tensor([2.,3.,4.,2.,1.])
    s['stage_work_rate']=torch.tensor([2.,3.,4.]);s['cpu_committed']=torch.zeros(5)
    return s


def solve(scores,marginal,curve,work=(2.,3.),cpu=(1.,4.,3.),weight=1.):
    return decode_foundation_scores(scores,marginal,curve,np.ones((2,2)),np.full((3,2),3.),work,cpu,cpu_weight=weight)


def fixed_layout_objective(x,a,m,c,work,cpu,beta):
    # For this small oracle min total overload is independently solved by LP.
    from scipy.optimize import linprog
    ij=np.argwhere(x);count=len(ij);eq=np.zeros((2,count+3));ub=np.zeros((3,count+3))
    for j,(k,n) in enumerate(ij):eq[k,j]=1;ub[n,j]=1/cpu[n]
    ub[:,-3:]=-np.eye(3)
    fit=linprog(np.r_[np.zeros(count),np.full(3,beta)],A_eq=eq,b_eq=work,A_ub=ub,b_ub=np.ones(3),bounds=(0,None),method='highs')
    copies=x.sum(1)
    return float(np.sum((a-a.mean(1,keepdims=True))*x)+np.sum(m*copies-c*copies*(copies-1)/2)-fit.fun)


def test_small_exhaustive_milp_matches_joint_flow_objective():
    a=np.array([[.7,-.2,-.5],[-.1,.4,-.3]]);m=np.array([.3,.4]);c=np.array([.2,.3])
    layouts=[np.array(v,dtype=bool).reshape(2,3) for v in product([0,1],repeat=6)]
    layouts=[x for x in layouts if x.any(1).all()]
    for beta in (0.,1.,4.):
        fitted=solve(a,m,c,weight=beta)
        oracle=max(fixed_layout_objective(x,a,m,c,np.array([2.,3.]),np.array([1.,4.,3.]),beta) for x in layouts)
        assert fitted.objective==pytest.approx(oracle,abs=1e-7)


def test_any_original_legal_layout_remains_representable_with_soft_cpu():
    layouts=[np.array(v,dtype=bool).reshape(2,3) for v in product([0,1],repeat=6)]
    layouts=[x for x in layouts if x.any(1).all()]
    curve=np.array([.2,.3]);amplitude=20.
    for target in layouts:
        linear=amplitude*np.where(target,1.,-1.)
        marginal=linear.mean(1)+curve*(target.sum(1)-.5)
        got=solve(linear,marginal,curve)
        assert np.array_equal(got.matrix,target)
    # Extremely overloaded matrices are still possible, not CPU-hard-masked.
    overloaded=np.array([[1,0,0],[1,0,0]],dtype=bool)
    assert cpu_load_certificate(overloaded,[2,3],[1,4,3])['rho']==pytest.approx(5.)


def test_binding_original_ram_and_ssd_constraints_are_jointly_enforced():
    spec=np.array([[2.,1.],[1.,2.]])
    capacity=np.array([[2.,2.],[3.,2.],[1.,3.]])
    a=np.array([[2.,1.,-3.],[2.,-3.,1.]])
    result=decode_foundation_scores(a,[10,10],[.2,.3],spec,capacity,[2,3],[1,4,3])
    feasible=[]
    for bits in product([0,1],repeat=6):
        x=np.array(bits,dtype=bool).reshape(2,3)
        if x.any(1).all() and np.all(x.T@spec<=capacity):feasible.append(x)
    oracle=max(fixed_layout_objective(x,a,np.array([10,10]),np.array([.2,.3]),np.array([2,3]),np.array([1,4,3]),1.) for x in feasible)
    assert result.objective==pytest.approx(oracle,abs=1e-7)
    assert np.all(result.resource_used<=capacity+1e-7)


def test_uniform_pair_bias_is_exactly_removed_and_stage_count_is_separate():
    a=np.array([[.7,-.2,-.5],[-.1,.4,-.3]]);m=np.array([.3,.4]);c=np.array([.2,.3])
    base=solve(a,m,c)
    for shift in (-.1,-.001,.001,.1):assert np.array_equal(solve(a+shift,m,c).matrix,base.matrix)
    low=solve(a,[-4,-4],c);high=solve(a,[4,4],c)
    assert low.matrix.sum()==2 and high.matrix.sum()==6
    moved=solve(a[:,::-1],[-4,-4],c,weight=0)
    assert not np.array_equal(moved.matrix,solve(a,[-4,-4],c,weight=0).matrix)


def test_soft_cpu_penalty_changes_actual_layout_not_only_a_log_field():
    a=np.array([[.3,-.1,-.2],[.3,-.1,-.2]])
    plain=solve(a,[-1,-1],[.2,.2],weight=0)
    aware=solve(a,[-1,-1],[.2,.2],weight=4)
    assert plain.cpu_rho>1 and aware.cpu_rho<=1
    assert not np.array_equal(plain.matrix,aware.matrix)


def test_committed_cpu_work_is_not_relocatable_by_new_layout():
    x=np.ones((2,3),dtype=bool)
    certificate=cpu_load_certificate(x,[2,3],[1,4,3],committed_work=[240,0,0],window=24)
    assert certificate['rho']>=10
    assert certificate['committed_rate'][0]==10


def test_structured_gaussian_density_gradient_and_decoder_boundary():
    state=fixture();net=FoundationPlacementPolicy(7,stages=3,nodes=5)
    sample=net.sample(state,np.random.default_rng(9));scale=net.scale_tril(state)
    error=torch.linalg.solve_triangular(scale,(sample['latent']-sample['mean']).T,upper=False).T
    expected=(-.5*(error**2).sum(1)-torch.log(torch.diag(scale)).sum()-.5*6*np.log(2*np.pi)).sum()
    torch.testing.assert_close(sample['log_prob'],expected)
    torch.testing.assert_close(net.log_prob(state,sample['latent']),sample['log_prob'],rtol=0,atol=0)
    assert not sample['latent'].requires_grad and not sample['score'].requires_grad
    result=net.decode(sample,state);assert isinstance(result.matrix,np.ndarray)
    (-sample['log_prob']).backward()
    assert net.marginal_bias.grad.abs().sum()>0
    assert net.curvature_bias.grad.abs().sum()>0
    assert net.score_head[-1].weight.grad.abs().sum()>0
    assert net.score_head[-1].bias is None


def test_registered_inference_is_the_same_random_policy_and_is_reproducible():
    state=fixture();net=FoundationPlacementPolicy(7,stages=3,nodes=5)
    training=net.sample(state,np.random.default_rng(125));deployment=net.sample(state,np.random.default_rng(125))
    torch.testing.assert_close(training['latent'],deployment['latent'],rtol=0,atol=0)
    assert np.array_equal(net.decode(training,state).matrix,net.decode(deployment,state).matrix)
    diagnostic=net.sample(state,np.random.default_rng(125),deterministic=True)
    assert diagnostic['inference']=='mean_diagnostic' and diagnostic['log_prob'] is None


def test_known_state_changes_change_location_and_copy_policy():
    state=fixture();net=FoundationPlacementPolicy(7,stages=3,nodes=5)
    baseline=net(state).detach();changed=deepcopy(state)
    changed['relation'][1,2,5]+=8.;changed['node'][2,6]+=3.
    after=net(changed).detach()
    assert torch.max(torch.abs(after-baseline))>1e-5
    assert torch.max(torch.abs(after[:,:-2]-baseline[:,:-2]))>1e-7
    assert torch.max(torch.abs(after[:,-2:]-baseline[:,-2:]))>1e-5


def test_actor_update_can_change_executed_location_and_load_certificate():
    state=fixture();net=FoundationPlacementPolicy(7,stages=3,nodes=5)
    # Integer decisions need not change after every nonzero parameter update.
    # Compare a fixed eight-draw panel, retaining unchanged members too.
    before=[net.decode(net.sample(state,np.random.default_rng(i)),state) for i in range(8)]
    # Algebraic likelihood update, not a fabricated physical learning result.
    action=net.sample(state,np.random.default_rng(9));opt=torch.optim.SGD(net.parameters(),lr=.003)
    opt.zero_grad();(-action['log_prob']).backward();opt.step()
    after=[net.decode(net.sample(state,np.random.default_rng(i)),state) for i in range(8)]
    assert any(not np.array_equal(a.matrix,b.matrix) for a,b in zip(before,after))
    assert any(a.cpu_rho!=b.cpu_rho or not np.array_equal(a.expected_flow,b.expected_flow) for a,b in zip(before,after))


def test_exp124_failed_real_layout_is_detected_by_known_demand_lp():
    root=Path('runs/results/EXP124/raw_steps/eval.test.B.20320112.gs336.jsonl')
    resources=Path('runs/results/EXP114/resource_tables.json')
    if not root.exists() or not resources.exists():pytest.skip('Local protected historical evidence unavailable')
    row=json.loads(root.read_text(encoding='utf8').splitlines()[0])['row']
    x=np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']),dtype=np.uint8)).reshape(28,32).astype(bool)
    table=json.loads(resources.read_text(encoding='utf8'))
    rate=np.array([row['demand_by_service'][k['service']]*k['original_cpu'] for k in table['stages']])
    cpu=np.array([n['original_cpu'] for n in table['nodes']])
    certificate=cpu_load_certificate(x,rate,cpu)
    assert x.sum()==28 and certificate['rho']>1.5


def test_historical_state_inverse_units_use_no_future_requests():
    state=fixture();state['node'][:,0]=state['cpu_capacity']/20
    state['stage'][:,0]=1.;state['stage'][:,16]=state['stage_work_rate']/16
    state['relation'][...,1]=0;state['relation'][...,3]=0
    explicit=foundation_cpu_inputs(state)
    for key in ('stage_work_rate','cpu_capacity','cpu_committed'):del state[key]
    recovered=foundation_cpu_inputs(state)
    for a,b in zip(explicit,recovered):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
