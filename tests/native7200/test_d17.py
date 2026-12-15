"""D17 global support, optimality, relabeling and latent-gradient contracts."""
import itertools
import numpy as np
import pytest
import torch
from agents.deployment.policy import GlobalAllocation


def problem():
    size=np.array([[2.,1.],[1.,2.]])
    # Both stages fit individually, but cannot share any node: RAM/SSD bind.
    cap=np.array([[2.,2.],[3.,2.],[2.,3.]])
    legal=[np.array(b).reshape(2,3) for b in itertools.product((False,True),repeat=6)
           if np.array(b).reshape(2,3).any(1).all() and (np.array(b).reshape(2,3).T@size<=cap).all()]
    return size,cap,legal


def test_every_legal_matrix_has_an_open_utility_region():
    size,cap,legal=problem();solver=GlobalAllocation(size,cap)
    for target in legal:
        score=np.where(target,1.,-1.)
        x,_=solver.solve(score)
        np.testing.assert_array_equal(x,target)
        objective=np.array([(m*score).sum() for m in legal])
        assert np.sum(objective==objective.max())==1


def test_joint_optimum_and_coupled_relabeling_without_stage_priority():
    size,cap,legal=problem();solver=GlobalAllocation(size,cap)
    rng=np.random.default_rng(1701);rp=np.array([1,0]);cp=np.array([2,0,1])
    permuted=GlobalAllocation(size[rp],cap[cp])
    for _ in range(24):
        score=rng.normal(size=(2,3));x,report=solver.solve(score)
        assert report['objective']==pytest.approx(max((m*score).sum() for m in legal),abs=1e-9)
        y,_=permuted.solve(score[rp][:,cp])
        np.testing.assert_array_equal(x[rp][:,cp],y)


def test_latent_score_gradient_matches_exact_executed_action_gradient():
    # X=1 iff U>0, U~N(mu,1): a many-to-one action map with exact analytic value.
    from scipy.integrate import quad
    from scipy.stats import norm
    mu=.37
    estimate=quad(lambda u:(3. if u>0 else -2.)*(u-mu)*norm.pdf(u,loc=mu),-12,0)[0]
    estimate+=quad(lambda u:(3. if u>0 else -2.)*(u-mu)*norm.pdf(u,loc=mu),0,12)[0]
    parameter=torch.tensor(mu,dtype=torch.float64,requires_grad=True)
    value=5*torch.distributions.Normal(0.,1.).cdf(parameter)-2
    exact=torch.autograd.grad(value,parameter)[0].item()
    assert estimate==pytest.approx(exact,rel=1e-10,abs=1e-10)


def test_uncertified_solver_is_not_an_executed_action(monkeypatch):
    import scipy.optimize
    from types import SimpleNamespace
    size,cap,_=problem();solver=GlobalAllocation(size,cap)
    monkeypatch.setattr(scipy.optimize,'milp',lambda *a,**k:SimpleNamespace(status=1,success=False,message='test unknown'))
    with pytest.raises(RuntimeError,match='Uncertified'):solver.solve(np.zeros((2,3)))


@pytest.fixture
def observation():
    import ctypes as C
    import os
    from pathlib import Path
    from comparison.d09 import Physical,connect_continuous,full_state
    from simulation.demand_mix import MixDemand
    from training.deployment import CohortCredit
    path=os.environ.get('D12_LIBRARY')
    if not path:pytest.skip('Set D12_LIBRARY')
    torch.set_num_threads(1)
    lib=connect_continuous(C.CDLL(str(Path(path).resolve())))
    sim=Physical(lib,lib.review_create(0,3));lib.review_continuous(sim.handle)
    try:yield full_state(sim,MixDemand(127701),CohortCredit(3),np.zeros((28,32),bool),0,3,relations=True)
    finally:sim.close()


def test_native_global_replay_and_on_policy_score_update(observation):
    from training.deployment import GlobalScoreLearner
    from simulation.reward import legal
    learner=GlobalScoreLearner(1703);sample=learner.sample(observation,baseline=-2.)
    assert legal(sample['matrix']) and not sample['latent'].requires_grad
    with torch.no_grad():replay=learner.policy.action(observation,latent=sample['latent'])
    np.testing.assert_array_equal(sample['matrix'],replay['matrix'])
    torch.testing.assert_close(sample['logp'],replay['logp'],rtol=0,atol=0)
    before=learner.policy.utility[-1].weight.detach().clone()
    learner.update([sample],[-3.])  # Disposable mechanism scalar, not a physical return.
    assert not torch.equal(before,learner.policy.utility[-1].weight)
    with pytest.raises(ValueError,match='Off-policy'):learner.update([sample],[-3.])


def test_value_features_depend_on_candidate_and_real_job_work(observation):
    from copy import deepcopy
    from agents.deployment.policy import DeploymentValue,GlobalPlacementPolicy
    model=GlobalPlacementPolicy();generator=torch.Generator().manual_seed(1705)
    with torch.no_grad():a=model.action(observation,generator)['matrix'];b=model.action(observation,generator)['matrix']
    empty=DeploymentValue.features(observation,a)
    assert not np.array_equal(empty,DeploymentValue.features(observation,b))
    obs=deepcopy(observation)
    # A diagnostic current CPU job. Keep its actual nonnegative work and age.
    obs['meta'][0]=20.
    obs['jobs']=np.array([[1,1,10,0,0,0,0,0,0,0,1,1,0,100.,1.,0]])
    obs['resources'][0,2]=20.
    busy=DeploymentValue.features(obs,a)
    assert busy.shape==empty.shape and np.isfinite(busy).all() and not np.array_equal(busy,empty)


def test_contrast_anchor_and_common_value_cancellation():
    from agents.deployment.policy import ContrastValue
    torch.manual_seed(1706);model=ContrastValue(5)
    f=torch.randn(3,5);ref=torch.randn(1,5).expand(3,-1)
    model.base.calibrate_inputs(f);model.effect.calibrate_inputs(f)
    _,zero=model(ref,ref)
    torch.testing.assert_close(zero,torch.zeros_like(zero),rtol=0,atol=0)
    before=model.value(f,ref,torch.zeros(3)).detach()
    # A common backlog-value change cannot alter within-state action contrasts.
    with torch.no_grad():model.base.net[-1].bias.add_(3.)
    after=model.value(f,ref,torch.zeros(3)).detach()
    torch.testing.assert_close(before-before[0],after-after[0],rtol=0,atol=1e-5)


def test_contrast_features_have_fixed_shape_and_observe_current_source(observation):
    from agents.deployment.policy import ContrastValue,GlobalPlacementPolicy
    from copy import deepcopy
    model=GlobalPlacementPolicy()
    with torch.no_grad():x=model.action(observation,torch.Generator().manual_seed(1707))['matrix']
    a=ContrastValue.features(observation,x)
    changed=deepcopy(observation);changed['users'][:,7]=.5
    b=ContrastValue.features(changed,x)
    assert a.shape==b.shape and np.isfinite(a).all() and not np.array_equal(a,b)


def test_work_bound_matches_weighted_completion_optimum():
    from agents.deployment.policy import WorkloadValue
    jobs=np.zeros((3,16));jobs[:,2]=np.arange(3)*7200;jobs[:,13]=[2.,5.,1.]
    resource=np.array([[0.,3.,21600.,0.,0.,0.]])
    obs=dict(jobs=jobs,resources=resource,meta=np.array([21600.]),clock=np.array([3.,4.,0.,.9]),
             ledger=np.array([[0,2,0,0,0],[1,5,0,0,0],[2,3,0,0,0]]))
    weight=10*.9**(np.arange(3)-3)/obs['ledger'][:,1]
    exact=min((np.cumsum(jobs[list(p),13])/3*weight[list(p)]).sum() for p in itertools.permutations(range(3)))
    assert WorkloadValue.work_bound(obs)==pytest.approx(exact,rel=1e-12)


def test_value_cannot_violate_current_work_bound():
    from agents.deployment.policy import WorkloadValue
    for seed in range(5):
        torch.manual_seed(seed);model=WorkloadValue().double()
        features=torch.rand(20,6,dtype=torch.float64);features[:,0]*=10000
        assert torch.all(model(features)>=features[:,0])


def test_workload_critic_rejects_an_uncalibrated_horizon(observation):
    from agents.deployment.policy import WorkloadValue
    with pytest.raises(ValueError,match='boundary 1 / horizon 3'):
        WorkloadValue.features(observation,np.zeros((28,32),bool))


def test_independent_return_pair_increases_better_latent_density(observation):
    from training.deployment import GlobalScoreLearner
    learner=GlobalScoreLearner(1719);samples=[learner.sample(observation),learner.sample(observation)]
    with pytest.raises(ValueError,match='Distinct independently'):
        learner.update_pair([samples[0],samples[0]],[-2.,-5.])
    before=float(samples[0]['logp']-samples[1]['logp'])
    learner.update_pair(samples,[-2.,-5.])
    with torch.no_grad():
        d=learner.policy.distribution(observation)
        after=float(d.log_prob(samples[0]['latent']).sum()-d.log_prob(samples[1]['latent']).sum())
    assert after>before
