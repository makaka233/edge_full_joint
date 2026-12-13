"""Analytic control identities, real head, failure behavior. No physical GS."""
import math

import numpy as np
import pytest
import torch

from edge_d.credit import affine_loss
from edge_d.density_head import DensityHead
from edge_joint.native7200.validation.urban_credit_math import check, moments, pdf, SIGMA
from edge_joint.native7200.validation.urban_credit import run


def test_known_zero_threshold_and_perverse_proxy():
    d = 896
    a = pdf(0.)
    zero = moments(0.,1.,0.,d,1.,0.)
    good = moments(0.,1.,0.,d,1.,a*d/(d+1))
    bad = moments(0.,1.,0.,d,1.,-a)
    assert zero['variance_a'] == pytest.approx((d/4-a*a)/SIGMA**2)
    assert zero['variance_a']==zero['variance_c']
    assert good['variance_c']==pytest.approx(good['optimal_variance'])
    assert good['variance_c']<zero['variance_a']<bad['variance_c']
    assert bad['proxy_only_bias_sq']==pytest.approx((2*a/SIGMA)**2)


def test_control_can_add_variance_at_zero_physical_gain():
    out = moments(1.,0.,0.,4.,.3,2.)
    assert out['variance_a']==out['true_norm_sq']==0
    assert out['variance_c']>0 and out['oracle_c']==0
    with pytest.raises(ValueError):
        moments(0.,2.,0.,.2,.3,1.)


def test_finite_difference_of_mean_utility_not_finite_difference_of_action():
    w = np.array([.6,.8])
    jac = np.array([[.2, -.3, .6],[.1,.8,.5]])
    t = -.32
    u = w@jac
    exact = moments(t,-2.,.25,float((jac**2).sum()),float(u@u),.6)
    def utility(x):
        return 3.-(1+math.erf((t+u@x/SIGMA)/math.sqrt(2)))
    grad = np.array([(utility(h)-utility(-h))/2e-6 for h in np.eye(3)*1e-6])
    assert float(grad@grad)==pytest.approx(exact['true_norm_sq'], rel=1e-7)


def test_real_head_gradient_and_detach():
    head = DensityHead(np.ones((3,2)),np.ones((3,2)))
    mu = torch.zeros((3,3),dtype=torch.float64,requires_grad=True)
    a = head(mu,generator=torch.Generator().manual_seed(17))
    slope = torch.eye(3,dtype=mu.dtype)
    delta = a.latent-mu.detach()
    for reward in [-2., 1.]:
        cost = affine_loss(a,reward,.1,slope)
        grad = torch.autograd.grad(cost,mu,retain_graph=True)[0]
        torch.testing.assert_close(-grad,(reward-.1-(slope*delta).sum())*delta/.25+slope)
    with pytest.raises(ValueError):
        affine_loss(head(mu),0.,0.,slope)
    for bad in [slope[:2],mu,mu.detach()*float('nan')]:
        with pytest.raises(ValueError):
            affine_loss(a,0.,0.,bad)


def test_checked_first_and_second_moments():
    r = check()
    assert r['cases']['aligned']['variance_c'] < r['cases']['opposite']['variance_c']


def test_nonround_output_path_rejected(tmp_path):
    with pytest.raises(ValueError, match='fresh V1'):
        run(tmp_path/'outside')
