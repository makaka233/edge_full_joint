"""D never receives reward for an unexecuted proposed matrix."""
import numpy as np
import pytest
from edge_joint.multiscale.factual_credit import FactualCreditCollector
from edge_joint.multiscale.protocol import ValidationError
from .test_exact_stream_macro import build_runner,arrival
from edge_joint.multiscale.native_checkpoint import layout_digest


def obs(x):return np.full(74,float(x))


def test_retains_actual_factual_74T_and_only_executed_D_reward():
    r=build_runner(duration=.15)
    c=FactualCreditCollector()
    m0=layout_digest(r.sim.deployment)
    proposal=layout_digest(np.array([[1,0]],bool))
    c.choose(gs=0,observation=obs(1),action=1,old_layout=m0,
             proposed_layout=m0,executed_layout=m0,version='v0')
    r.advance([arrival(.2)])
    c.choose(gs=1,observation=obs(2),action=0,old_layout=m0,
             proposed_layout=proposal,executed_layout=m0,version='v0')
    settled=r.advance([arrival(4.2)]).scored_from_previous[0]
    t=c.accept_settled(settled)
    assert t.action==1 and t.reward_raw==settled.reward_raw
    assert len(t.observation)==len(t.next_observation)==74
    assert c.counts()['D_executed']==1
    assert c.counts()['rejected_D_proposals_credited']==0
    c.choose(gs=2,observation=obs(3),action=1,old_layout=m0,
             proposed_layout=proposal,executed_layout=proposal,version='v0')
    next_receipt=r.advance([],layout=np.array([[1,0]],bool)).scored_from_previous[0]
    c.accept_settled(next_receipt)
    assert c.counts()['D_executed']==1  # prior KEEP did not reward D
    assert c.counts()['T_factual']==2
    assert all(x.source=='executed_matrix_evidence_only_not_D_policy_gradient' for x in c.d_samples)


def test_strict_rejections():
    c=FactualCreditCollector()
    with pytest.raises(ValidationError):
        c.choose(gs=0,observation=[0.]*53,action=1,old_layout='a',
                 proposed_layout='b',executed_layout='b',version='v')
    with pytest.raises(ValidationError):
        c.choose(gs=0,observation=obs(0),action=0,old_layout='a',
                 proposed_layout='b',executed_layout='b',version='v')
