"""D08 pressure input. Initial equivalence, causal features and learning path."""
from dataclasses import replace

import pytest
import torch

from agents.deployment.d06 import Actor, Features
from comparison.d06 import keys
from simulation.demand import H
from simulation.demand_mix import BASE
from simulation.topology import PlacementState, CPU, WORK, STAGE_SERVICE
from training.d06 import Learner, Outcome, Sample


def observation(periods=0):
    return PlacementState(torch.ones(periods,32,10)*H,torch.zeros(28,32),
                          torch.zeros(28,32),torch.zeros(28,32),torch.zeros(104),torch.zeros(2))


def actor(seed,pressure):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Actor(pressure=pressure)


@pytest.mark.parametrize('seed',[13,14,6013,6014])
def test_same_initial_policy_and_existing_parameters(seed):
    old,new=actor(seed,False),actor(seed,True)
    original=old.state_dict()
    augmented=new.state_dict()
    assert set(augmented)-set(original)=={'blocks.2.pressure_weight'}
    assert sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters())==128
    assert not new.blocks[2].pressure_weight.any()
    for k,v in original.items():
        torch.testing.assert_close(v,augmented[k],atol=0,rtol=0)
    for periods in (0,1,2):
        state=observation(periods)
        torch.testing.assert_close(old(state),new(state),atol=0,rtol=0)
        assert torch.equal(old.propose(state),new.propose(state))
        a,_,_=old.propose(state,keys(seed,126601,periods,0))
        b,_,_=new.propose(state,keys(seed,126601,periods,0))
        assert torch.equal(a,b)


def test_observed_zero_and_latest_counts_override_nominal():
    feature=Features(pressure=True)
    work=torch.tensor(WORK,dtype=torch.float32)
    cpu=torch.tensor(CPU,dtype=torch.float32)
    nominal=torch.tensor(BASE,dtype=torch.float32)[torch.tensor(STAGE_SERVICE)]
    first=feature(observation())[3][...,9]
    torch.testing.assert_close(first,(work[:,None]*nominal[:,None]/cpu).log1p())
    state=observation(2)
    zeros=replace(state,counts=state.counts*0)
    assert not feature(zeros)[3][...,9].any()
    expected=(32*work[:,None]/cpu).log1p()
    torch.testing.assert_close(feature(state)[3][...,9],expected)
    changed=replace(state,counts=torch.cat((state.counts*11,state.counts)),phase=torch.ones(2))
    for a,b in zip(feature(state),feature(changed)):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    baseline=Features()
    torch.testing.assert_close(feature(state)[3][...,:9],baseline(state)[3],atol=0,rtol=0)


def test_existing_policy_gradient_updates_new_column():
    net=actor(14,True)
    state=observation()
    _,base,other=net.propose(state,keys(14,126601,0,0))
    good,bad=Outcome(7201,-3.),Outcome(55,None)
    sample=Sample(state,base,other,(good,good,good,bad))
    learner=Learner(net)
    before=[p.detach().clone() for p in net.blocks[2].parameters()]
    result=learner.update([sample],1)
    assert result['blocks']['global']['scale']==0
    assert result['blocks']['allocation']['scale']==0
    assert 0<result['blocks']['location']['kl']<=.02
    assert net.blocks[2].pressure_weight.abs().max()>0
    after=[p.detach().clone() for p in net.blocks[2].parameters()]
    assert any(not torch.equal(a,b) for a,b in zip(before,after))
    learner.update([replace(sample,outcomes=(good,)*4)],1)
    for a,b in zip(after,net.blocks[2].parameters()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
