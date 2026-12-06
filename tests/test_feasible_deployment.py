import pytest
import torch

from edge_joint.adaptive_training import Gate
from edge_joint.deployment_constraint import CostDelayScale,MultiplierGate
from edge_joint.feasible_deployment import ComponentGate,FeasibleDeployment


def test_algebraic_split_and_two_active_heads():
    original=MultiplierGate(Gate(),10.)
    with torch.no_grad():
        original.value.weight.normal_()
        original.value.bias.fill_(.3)
    split=ComponentGate(original)
    x=torch.randn(8,12)
    for multiplier in (0.,10.,3.,300.):
        split.multiplier=original.multiplier=multiplier
        torch.testing.assert_close(original(x)[1],split(x)[1],atol=2e-5,rtol=1e-5)
    assert split.components(x).shape==(8,2)


def test_mode_is_chosen_before_the_current_batch_and_uses_request_weights():
    scale=CostDelayScale(.1,10,.4)
    gate=ComponentGate(MultiplierGate(Gate(),10.))
    history=[dict(penalty_seconds=3.,requests=10)]*32
    control=FeasibleDeployment(scale,gate,.99,1.,history)
    assert control.decision["mode"]=="cost"
    old=dict(period=1,penalized_delays=[.9]*800,requests=800,score_deadline=32)
    actor=torch.nn.Linear(12,1)
    samples=[]
    for i in range(8):
        x=torch.rand(12)
        mu=actor(x).squeeze()
        distribution=torch.distributions.Normal(mu,.5)
        logp=distribution.log_prob(mu.detach()+.5)
        samples.append((None,logp,control.components(x)))
        row=dict(period=i+2,holding_cost=.1,switch_cost=0.)
        assert control.observe(row,old|{"period":i+1},False,48+24*i)==-1.
        assert row["constraint"]["mode_evidence"]["mean"]==pytest.approx(.3)
    _,target,loss,audit=control.prepare_update(actor,samples,torch.zeros(2))
    assert target[0]<0 and loss.isfinite() and all(x>0 for x in audit["gradient_norms"])
    outcome=control.advance()
    assert outcome["mode_used"]["mode"]=="cost" and outcome["mode_next"]["mode"]=="constraint"
    assert outcome["changed"] and not outcome["lambda_used_for_actor"]
