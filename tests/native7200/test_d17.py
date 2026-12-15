"""D17 global support, optimality, relabeling and latent-gradient contracts."""
import itertools
import numpy as np
import pytest
import torch
from agents.deployment.policy import GlobalAllocation


def problem():
    size=np.array([[2.,1.],[1.,2.]])
    cap=np.array([[3.,3.],[4.,3.],[3.,4.]])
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
