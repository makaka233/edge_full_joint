import dataclasses
import pytest
import torch
from edge_joint.multiscale.exact_macro import ExactMacroReturn
from edge_joint.multiscale.exact_learning import ExecutedDeploymentCredit,calibrated_t_scales
from edge_joint.multiscale.protocol import ValidationError

def receipt(gs,layout='L',r=-3.):
    return ExactMacroReturn(gs,7200.*gs,7200.*(gs+1),7200.*(gs+1)+8,
        7200.*(gs+1)+8,12,12,0,.25,.4,.1,0.,2.9,r,'BOOTSTRAP' if gs==0 else 'KEEP',layout,0)

def test_rejected_proposal_cannot_receive_d_gradient():
    net=torch.nn.Linear(1,1)
    z=ExecutedDeploymentCredit()
    with pytest.raises(ValidationError):z.register(1,executed=False,executed_digest='old',candidate_digest='new',log_probability=net(torch.ones(1)).sum())
    assert not z.register(1,executed=False,executed_digest='old',candidate_digest='new',log_probability=None)
    assert z.dropped_unexecuted==1

def test_real_receipt_algebra_rejects_invalid_reward():
    z=ExecutedDeploymentCredit()
    with pytest.raises(ValidationError):z.accept(receipt(0,r=-3.3))
    good=dataclasses.replace(receipt(0),reward_raw=-3.,delay_cost=2.9,holding_cost=.1)
    z.accept(good)
    with pytest.raises(ValidationError):z.accept(good)

def test_exact_factual_return_updates_D_with_registered_baseline():
    net=torch.nn.Linear(1,1,bias=False)
    opt=torch.optim.SGD(net.parameters(),lr=.1)
    logp=net(torch.ones((1,1))).sum()
    z=ExecutedDeploymentCredit()
    z.register(0,executed=True,executed_digest='L',candidate_digest='L',log_probability=logp)
    r=dataclasses.replace(receipt(0),reward_raw=-3.,delay_cost=2.9,holding_cost=.1)
    z.accept(r)
    w=float(net.weight.item())
    assert not z.update(net,opt,cutoff=1)['updated']
    result=z.update(net,opt,cutoff=1,baseline_reward=-4.)
    assert result['updated'] and float(net.weight.item())!=w
    assert not z.update(net,opt,cutoff=1,baseline_reward=-4.)['updated']

def test_incomplete_holding_segment_cannot_get_partial_label():
    net=torch.nn.Linear(1,1)
    logp=net(torch.ones((1,1))).sum()
    z=ExecutedDeploymentCredit();z.register(0,executed=True,executed_digest='L',candidate_digest='L',log_probability=logp)
    z.accept(dataclasses.replace(receipt(0),reward_raw=-3.,delay_cost=2.9,holding_cost=.1))
    assert not z.eligible(2)  # gs1 remains unscored

def test_scales_require_true_cohort_receipts():
    with pytest.raises(ValidationError):calibrated_t_scales([])
    r=dataclasses.replace(receipt(0),reward_raw=-3.,delay_cost=2.9,holding_cost=.1)
    s=calibrated_t_scales([r]);assert s['C0']>.0 and s['P0']>.0
