import numpy as np
import pytest
import torch

from edge_joint.deployment_constraint import CostDelayScale
from edge_joint.scheduling_credit import Charge,Decision,GlobalCredit,scoring_charge
from edge_s.system_agent import SystemSchedulingAgent,choose


def event(t,action=0):
    x=np.zeros((32,28),np.float32)
    x[:2,7]=1.
    x[:,0]=1.
    return Decision(t,x,x[:,7].astype(bool),action,12,0,1,0,0)


def test_one_time_cross_window_accounting():
    ledger=GlobalCredit(.99,24.)
    first=ledger.advance([event(1.),event(23.)],[Charge(0.,0.,1.,0.,("cost",1),True)],24.)
    assert len(first)==1 and first[0].cost==0.
    charge=Charge(32.,0.,0.,-3.,("score",1),False)
    terminal=Charge(56.,24.,0.,2.,("score",2),False)
    next=ledger.advance([event(24.),event(32.),event(39.)],
        [Charge(24.,24.,2.,0.,("cost",2),True),charge,terminal],56.,True)
    assert len(next)==4 and next[0].cost>0 and next[2].residual<0 and next[-1].terminated
    assert next[-1].residual>0 and next[-1].discount==0.
    np.testing.assert_allclose(ledger.audit()["actual"],[1.+2*.99,-3.+2*.99])
    with pytest.raises(ValueError,match="Duplicate"):ledger.advance([], [charge],100.)


def test_deadline_and_common_legal_greedy_target():
    scale=CostDelayScale(1.,1.,.4)
    row=dict(period=1,score_deadline=32.,start=0.,requests=1,penalized_delays=[.5])
    with pytest.raises(ValueError,match="deadline"):scoring_charge(row,scale,31.)
    assert scoring_charge(row,scale,32.).residual==pytest.approx(.25)
    q=torch.tensor([[[0.,9.],[1.,0.],[0.,-5.]]])
    mask=torch.tensor([[True,True,False]])
    prior=torch.tensor([[2.,3.,100.]])
    assert choose(q,mask,prior,1.).item()==1
    assert choose(q,mask,prior,0.).item()==0
    assert choose(torch.zeros_like(q),mask,prior,0.).item()==1


def test_component_update_uses_same_factual_interval():
    agent=SystemSchedulingAgent(20261113,134.)
    ledger=GlobalCredit(.99,24.)
    sample=ledger.advance([event(1.),event(40.,1)],[Charge(32.,0.,0.,2.,("score",1),False)],48.,True)
    before=agent.online.value[1][-1].bias.detach().clone()
    out=agent.update(sample)
    assert agent.updates==1 and not torch.equal(before,agent.online.value[1][-1].bias)
    assert out["s_nonzero_charge"]==.5
