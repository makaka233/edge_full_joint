"""D14 structure, causality, initial pairing and trainability checks."""
import ctypes as C
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from comparison.d09 import Physical,connect_continuous,full_state
from simulation.demand_mix import MixDemand,targets
from simulation.reward import legal,RAM_STAGE,SSD_STAGE,RAM_NODE,SSD_NODE
from training.deployment import PlacementPPO,CohortCredit


@pytest.fixture
def observation():
    path=os.environ.get('D12_LIBRARY')
    if not path:pytest.skip('Set D12_LIBRARY')
    torch.set_num_threads(1)
    lib=connect_continuous(C.CDLL(str(Path(path).resolve())))
    sim=Physical(lib,lib.review_create(0,32));lib.review_continuous(sim.handle)
    source=MixDemand(127401)
    before=pickle.dumps(source)
    try:
        obs=full_state(sim,source,CohortCredit(32),np.zeros((28,32),bool),0,32,relations=True)
        assert pickle.dumps(source)==before
        yield obs
    finally:sim.close()


def test_derived_rates_are_causal_and_do_not_consume_randomness():
    for traffic in (127401,127402):
        source=MixDemand(traffic,rate_scale=.01)
        before=pickle.dumps(source)
        rates=source.current_node_rates()
        np.testing.assert_allclose(rates.sum(0),.01*targets(source.first),rtol=1e-12)
        assert pickle.dumps(source)==before
        source.read(0,7.)
        before=pickle.dumps(source)
        rates=source.current_node_rates()
        assert pickle.dumps(source)==before
        source.buffer=source.buffer[:0]
        np.testing.assert_array_equal(rates,source.current_node_rates())


@pytest.mark.parametrize('variant',['relational','no-chain','no-prefix'])
def test_identical_initial_policy_and_exact_trace_likelihood(observation,variant):
    old=PlacementPPO(20261217)
    new=PlacementPPO(20261217,variant=variant)
    with torch.no_grad():
        a,t,lp,_,_=old.actor.action(observation,old.generator)
        b,u,lq,_,_=new.actor.action(observation,new.generator)
        c,_,lr,_,_=new.actor.action(observation,trace=t)
    assert legal(b) and t==u
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,c)
    torch.testing.assert_close(lp,lq,rtol=0,atol=0)
    torch.testing.assert_close(lp,lr,rtol=0,atol=0)


def test_relation_readouts_learn_from_real_action_trace(observation):
    model=PlacementPPO(20261217,variant='relational')
    with torch.no_grad():x,trace,lp,_,value=model.actor.action(observation,model.generator)
    report=model.update([dict(obs=observation,trace=trace,logp=float(lp),value=float(value),reward=-100.,period=0)],0.)
    assert report['epochs'][0]['ratios']==pytest.approx([1.],abs=1e-5)
    assert model.actor.relation_cell[-1].weight.norm()>0
    assert model.actor.relation_stop[-1].weight.norm()>0
    # Tail value fitting must not change any conditional policy probability.
    with torch.no_grad():before=model.actor.action(observation,trace=trace)[2]
    model.tail_update(observation,-20.,observation,False)
    with torch.no_grad():after=model.actor.action(observation,trace=trace)[2]
    torch.testing.assert_close(before,after,rtol=0,atol=0)


def test_chain_and_prefix_information_reaches_residual_head(observation):
    model=PlacementPPO(20261217,variant='relational').actor
    # Activate readout only for a structural unit check, not an experiment.
    with torch.no_grad():model.relation_cell[-1].weight.fill_(.1)
    stage,node,value=model.encode(observation)
    cap=np.column_stack((RAM_NODE,SSD_NODE));size=np.column_stack((RAM_STAGE,SSD_STAGE))
    active=np.ones(28,bool)
    def residual(prefix):
        free=cap-prefix.T@size
        context=model.construction_context(observation,stage,node,value)
        a=model.construction_logits(observation,stage,node,value,prefix,free,cap,1,True,active,context)[0]
        from agents.deployment.policy import JointPlacementPPO
        b=JointPlacementPPO.construction_logits(model,observation,stage,node,value,prefix,free,cap,1,True,active,None)[0]
        return a-b
    x=np.zeros((28,32),bool);x[0,0]=True
    y=np.zeros_like(x);y[0,1]=True
    assert not torch.allclose(residual(x),residual(y),rtol=0,atol=1e-7)
    before=residual(x)
    model.chain_enabled=False
    assert not torch.allclose(before,residual(x),rtol=0,atol=1e-7)
