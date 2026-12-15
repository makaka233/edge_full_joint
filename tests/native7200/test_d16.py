"""D16 independent finite enumeration, probability, gradient and value checks."""
import itertools
import numpy as np
import pytest
import torch

from agents.deployment.policy import CompletionOracle,PopArtReadout


def small_problem():
    size=np.array([[2.,1.],[1.,2.]])
    capacity=np.array([[3.,3.],[4.,3.],[3.,4.]])
    matrices=[]
    for bits in itertools.product((False,True),repeat=6):
        x=np.array(bits).reshape(2,3)
        if x.any(1).all() and (x.T@size<=capacity).all():matrices.append(x)
    return CompletionOracle(size,capacity),matrices


def test_all_legal_matrices_have_unique_trace_and_exact_prefix_support():
    oracle,matrices=small_problem();traces=set();checked=0
    for target in matrices:
        x=np.zeros((2,3),bool);trace=[]
        for k in range(2):
            compatible=[m for m in matrices if np.array_equal(m[:k],x[:k])]
            expected={int(m[k].sum()) for m in compatible}
            assert set(1+np.flatnonzero(oracle.count_mask(x,k)))==expected
            n=int(target[k].sum());trace.append(n-1);last=-1
            for remaining,j in zip(range(n,0,-1),np.flatnonzero(target[k])):
                compatible=[m for m in compatible if m[k].sum()==n and np.array_equal(m[k,:last+1],x[k,:last+1])]
                expected={int(np.flatnonzero(m[k]&(np.arange(3)>last))[0]) for m in compatible}
                assert set(np.flatnonzero(oracle.node_mask(x,k,remaining,last)))==expected
                checked+=1;x[k,j]=True;trace.append(int(j));last=int(j)
        assert np.array_equal(x,target)
        assert tuple(trace) not in traces;traces.add(tuple(trace))
    assert len(traces)==len(matrices)>10 and checked>20


def test_canonical_probability_and_prefix_baseline_gradient_identity():
    oracle,matrices=small_problem()
    logits=torch.tensor([[.1,.3,-.2],[.4,-.1,.2],[.2,.7,-.3],[.1,-.4,.6]],dtype=torch.float64,requires_grad=True)
    probs=[];rewards=[];estimates=[]
    for target in matrices:
        x=np.zeros((2,3),bool);terms=[];baselines=[]
        for k in range(2):
            mask=oracle.count_mask(x,k);n=int(target[k].sum())
            terms.append(torch.log_softmax(logits[k].masked_fill(~torch.tensor(mask),-torch.inf),0)[n-1])
            baselines.append(.7*x.sum()-.3*k)
            last=-1
            for remaining,j in zip(range(n,0,-1),np.flatnonzero(target[k])):
                mask=oracle.node_mask(x,k,remaining,last)
                terms.append(torch.log_softmax(logits[k+2].masked_fill(~torch.tensor(mask),-torch.inf),0)[j])
                baselines.append(.7*x.sum()-.3*k+1.1*remaining)
                x[k,j]=True;last=int(j)
        p=torch.stack(terms).sum().exp();reward=-float(((target*np.arange(1,7).reshape(2,3)).sum()-6)**2)
        probs.append(p);rewards.append(reward)
        estimates.append(p.detach()*sum(t*(reward-b) for t,b in zip(terms,baselines)))
    torch.testing.assert_close(sum(probs),torch.tensor(1.,dtype=torch.float64),rtol=0,atol=1e-12)
    exact=torch.autograd.grad(sum(p*r for p,r in zip(probs,rewards)),logits,retain_graph=True)[0]
    estimated=torch.autograd.grad(sum(estimates),logits)[0]
    torch.testing.assert_close(exact,estimated,rtol=1e-11,atol=1e-11)


def test_equal_conditional_logits_do_not_mean_uniform_subsets():
    # Characterize an unresolved prior, not a desired unbiased initialization.
    oracle=CompletionOracle(np.ones((1,2)),np.ones((3,2)))
    probabilities={}
    for nodes in itertools.combinations(range(3),2):
        x=np.zeros((1,3),bool);last=-1;probability=1.
        for remaining,j in zip((2,1),nodes):
            mask=oracle.node_mask(x,0,remaining,last)
            assert mask[j]
            probability/=mask.sum();x[0,j]=True;last=j
        probabilities[nodes]=probability
    assert probabilities=={(0,1):.25,(0,2):.25,(1,2):.5}


def test_popart_rescaling_preserves_original_units_and_does_not_clip_targets():
    torch.manual_seed(21);head=PopArtReadout(7);x=torch.randn(9,7)
    before=head(x).detach()
    head.rescale([-13050.,-7850.])
    torch.testing.assert_close(before,head(x),rtol=0,atol=.002)
    assert float(head.mu)==-10450. and float(head.sigma)==2600.
    assert head.updates==1
    with pytest.raises(ValueError):head.rescale([float('nan')])


def test_oracle_unknown_is_not_infeasible(monkeypatch):
    import scipy.optimize
    from types import SimpleNamespace
    # Three 2x2 items cannot share two 3x3 bins, despite enough total resource
    # and each item fitting either bin. This necessarily reaches exact MILP.
    oracle=CompletionOracle(np.full((3,2),2.),np.full((2,2),3.))
    def fail(*args,**kwargs):return SimpleNamespace(status=1,success=False,message='deliberate test limit')
    monkeypatch.setattr(scipy.optimize,'milp',fail)
    with pytest.raises(RuntimeError,match='deliberate test limit'):
        oracle.feasible(np.zeros((3,2),bool),0,1)


@pytest.fixture
def observation():
    import ctypes as C
    import os
    from pathlib import Path
    from comparison.d09 import Physical,connect_continuous,full_state
    from simulation.demand_mix import MixDemand
    from training.deployment import CohortCredit
    path=os.environ.get('D12_LIBRARY')
    if not path:pytest.skip('Set D12_LIBRARY for native state mechanism checks')
    torch.set_num_threads(1)
    lib=connect_continuous(C.CDLL(str(Path(path).resolve())))
    sim=Physical(lib,lib.review_create(0,4));lib.review_continuous(sim.handle)
    try:
        yield full_state(sim,MixDemand(127601),CohortCredit(4),np.zeros((28,32),bool),0,4,relations=True)
    finally:sim.close()


def assert_tree_equal(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_tree_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_tree_equal(x,y)
    else:assert a==b


def test_independent_updates_frozen_baselines_and_nonempty_optimizer_restore(observation):
    from copy import deepcopy
    from training.deployment import CanonicalActorCritic
    model=CanonicalActorCritic(20261231)
    sample=model.sample(observation)
    actor_before=deepcopy(model.policy.state_dict());baseline=sample['baselines'].clone()
    # Disposable optimizer calls with a diagnostic scalar, not physical training.
    model.value_step([sample],[-1234.],epochs=2)
    assert_tree_equal(actor_before,model.policy.state_dict())
    assert_tree_equal(baseline,sample['baselines'])
    with torch.no_grad():replay=model.policy.action(observation,trace=sample['trace'])
    assert_tree_equal(sample['logps'],replay['logps'])
    critic_before=deepcopy(model.critic.state_dict())
    model.policy_step([sample],[-1234.],target_kind='bootstrapped')
    assert_tree_equal(critic_before,model.critic.state_dict())
    assert any(not torch.equal(actor_before[k],v) for k,v in model.policy.state_dict().items())
    assert model.policy_optimizer.state and model.value_optimizer.state
    with pytest.raises(ValueError,match='Off-policy'):
        model.policy_step([sample],[-1234.],target_kind='bootstrapped')
    clone=CanonicalActorCritic(1);clone.load_state_dict(deepcopy(model.state_dict()))
    assert_tree_equal(model.state_dict(),clone.state_dict())
    a=model.sample(observation);b=clone.sample(observation)
    assert a['trace']==b['trace']
    np.testing.assert_array_equal(a['matrix'],b['matrix'])
    assert_tree_equal(a['logps'],b['logps']);assert_tree_equal(a['baselines'],b['baselines'])
    # Exact next updates test the restored Adam moments, not just model weights.
    for learner,s in ((model,a),(clone,b)):
        learner.policy_step([s],[-900.],target_kind='bootstrapped')
        learner.value_step([s],[-900.],epochs=1)
    assert_tree_equal(model.state_dict(),clone.state_dict())
