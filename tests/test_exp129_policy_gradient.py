import numpy as np
import pytest
import torch

from edge_joint import joint_timing as jt
from scripts.exp129_run import enumerable_cases


def test_exact_joint_derivative_and_selection_bias():
    cases={r['case']:r for r in enumerable_cases()}
    for name, row in cases.items():
        if name!='candidate_dependent_baseline':
            assert row['joint_gradient']==pytest.approx(row['direct_derivative'],abs=1e-9)
    variable=cases['candidate_dependent']
    assert variable['joint_gradient']<0<variable['ipw_gradient']
    assert variable['ipw_gradient']==pytest.approx(variable['forced_install_no_baseline_gradient'])
    uniform=cases['uniform_half']
    assert uniform['joint_gradient']==pytest.approx(.5*uniform['ipw_gradient'])
    accepted=cases['all_deploy']
    assert accepted['joint_gradient']==pytest.approx(accepted['ipw_gradient'])
    assert accepted['joint_variance']==pytest.approx(accepted['ipw_variance'])
    keep=cases['all_keep']
    assert keep['joint_gradient']==0. and keep['joint_variance']>0.
    assert keep['ipw_gradient'] is None
    rare=cases['rare_accept']
    assert rare['ipw_variance']>100*rare['joint_variance']
    invalid=cases['candidate_dependent_baseline']
    assert abs(invalid['joint_gradient']-invalid['direct_derivative'])>.1


def test_dispatch_keeps_original_a_exactly_and_never_scales_b():
    mean=torch.linspace(-1.,1.,92,requires_grad=True)
    draw=mean.detach()+torch.arange(92)/100
    logp=torch.distributions.Normal(mean,.5).log_prob(draw).sum()
    for p in (.0001,.1,.9,1.):
        assert jt.proposal_score(logp,False,p,'accepted-ipw') is None
        assert torch.equal(jt.proposal_score(logp,True,p,'accepted-ipw'),jt.adopted_score(logp,True,p))
        for installed in (False,True):
            assert jt.proposal_score(logp,installed,p,'joint-proposals') is logp
    np.testing.assert_allclose(torch.autograd.grad(logp,mean)[0].numpy(),(draw-mean.detach()).numpy()/.25)
    with pytest.raises(ValueError):
        jt.proposal_score(logp,True,.1,'unknown')
