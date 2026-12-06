import math

import pytest
import torch

from edge_joint.adaptive_training import Gate
from edge_joint.deployment_constraint import CostDelayScale,DeploymentConstraint,MultiplierGate


def test_paired_batch_and_exact_discounted_shift():
    scale=CostDelayScale(.1,2,.4)
    gate=MultiplierGate(Gate(),2.)
    objective=DeploymentConstraint(scale,gate,.99,.1)
    cohort=[dict(period=i,holding_cost=.1,switch_cost=0.,penalized_delays=[i/10,.4],requests=2,
                 score_deadline=24*i+8) for i in range(1,9)]
    offsets=[]
    for i,row in enumerate(cohort):
        offsets.append(objective.observe(row,cohort[i-1] if i else None,i==7,24*(i+1)+(8 if i==7 else 0)))
    expected=sum(.99**i*(-1.-2*scale.residual(*scale.totals(row))) for i,row in enumerate(cohort))
    assert math.isclose(sum(.99**i*r for i,r in enumerate(offsets)),expected,abs_tol=1e-12)
    result=objective.advance()
    assert result["cohorts"]==list(range(1,9)) and result["requests"]==16
    assert result["lambda_after"]==pytest.approx(2.+.1*result["estimated_g"])


def test_latency_signal_and_baseline():
    origin=Gate()
    adapted=MultiplierGate(origin,10.)
    x=torch.rand(12)
    torch.testing.assert_close(origin(x)[1],adapted(x)[1])
    s=CostDelayScale(1.,1.,.4)
    bad=dict(period=1,requests=1,penalized_delays=[.2],score_deadline=32)
    with pytest.raises(ValueError,match="before scoring"):
        DeploymentConstraint(s,adapted,.99,1.).observe(dict(holding_cost=0.,switch_cost=0.),bad,False,24)
    with pytest.raises(ValueError,match="cohort"):
        s.totals(bad|{"requests":2})
    adapted.multiplier=.01
    objective=DeploymentConstraint(s,adapted,.99,1.)
    for i in range(8):
        objective.observe(dict(holding_cost=.1,switch_cost=0.),bad,False,48)
    assert objective.advance()["lambda_after"]==0.
