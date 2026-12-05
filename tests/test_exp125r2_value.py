"""Zero-GS causal horizon structure, paired control and recovery tests."""
from copy import deepcopy
import math
import numpy as np
import pytest
import torch

from edge_joint.causal_value import CausalRewardHistory,context_values,discounted_periods
from edge_joint.core_value import R2Value,ContinuingValue,known_settlement_liability


def state(period=1,length=16):
    s=dict(node=torch.zeros(3,28),stage=torch.zeros(2,20),relation=torch.zeros(2,3,8),
        link=torch.zeros(4,3),link_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),
        serial_index=torch.tensor([[0],[1]]),global_features=torch.zeros(30),
        stage_spec=torch.ones(2,2),capacity=torch.full((3,2),4.))
    s['node'][:,0]=torch.tensor([.05,.1,.2]);s['stage'][:,0]=1.;s['stage'][:,16]=.125
    s['relation'][0,0,0]=1;s['relation'][1,2,0]=1
    s['global_features'][20]=(length-period+1)/length
    s['global_features'][24]=math.log1p(3);s['global_features'][26]=math.log1p(6)
    return s


def block(learner,start,stop,world='one'):
    rows=[];length=learner.ledger.world_length
    for period in range(start,stop+1):
        s=learner.contextualize(state(period,length));candidate=s['relation'][...,0].clone()
        if period%2:candidate[0,1]=1
        rho=-float(period)/3
        learner.observe_reward(rho,world,period)
        after=None if period==length else learner.contextualize(state(period+1,length))
        rows.append(dict(state=s,candidate=candidate,action=period%2,rho=rho,after=after,
            world=world,period=period,terminal=period==length,versions=[(period-1)//8]*3,
            global_gs=(0 if world=='one' else length)+period))
    return rows


def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def test_same_parameter_budget_and_exact_paired_initial_parameters():
    reference=ContinuingValue(19)
    for horizon,balanced in ((False,False),(True,False),(False,True),(True,True)):
        learner=R2Value(19,horizon_base=horizon,balanced=balanced)
        assert learner.online.parameter_count()==reference.online.parameter_count()==24848
        assert equal(learner.online.state_dict(),reference.online.state_dict())


def test_causal_mean_matches_r1_empty_cross_segment_and_checkpoint():
    h=CausalRewardHistory(world_length=8);first=h.contextualize(state(1,8))
    assert context_values(first,world_length=8)[0]==0
    for period in range(1,9):
        ctx=h.contextualize(state(period,8));expected=np.mean(range(-1,-period,-1)) if period>1 else 0.
        assert ctx['value_context']['history_mean']==expected
        h.observe_reward(-period,'first',period)
    next_state=h.contextualize(state(1,8))
    assert next_state['value_context']['history_count']==8
    assert next_state['value_context']['history_mean']==-4.5
    restored=CausalRewardHistory(world_length=8);restored.restore(h.state())
    restored.observe_reward(-9,'second',1);h.observe_reward(-9,'second',1)
    assert equal(h.state(),restored.state())
    with pytest.raises(ValueError,match='already'):h.observe_reward(-9,'second',1)


def test_old_baseline_is_frozen_and_current_reward_not_visible():
    learner=R2Value(2,world_length=16)
    s=learner.contextualize(state(1));before=deepcopy(s['value_context'])
    learner.observe_reward(-20,'one',1)
    assert learner.contextualize(s)['value_context']==before
    assert context_values(s,world_length=16)[0]==0
    after=learner.contextualize(state(2))
    assert context_values(after,world_length=16)[0]==pytest.approx(-20*discounted_periods(15))


def test_complete_baseline_never_adds_known_liability_twice():
    learner=R2Value(2,world_length=16)
    learner.observe_reward(-4,'one',1);s=learner.contextualize(state(2));candidate=s['relation'][...,0]
    assert float(known_settlement_liability(s))<0
    with torch.no_grad():
        for head in (learner.online.v_head,learner.online.keep_head,learner.online.delta_head):
            head.weight.zero_()
            if head.bias is not None:head.bias.zero_()
    base,_,_=context_values(s,world_length=16)
    v,q=learner.online(s,candidate)
    assert float(v.detach())==pytest.approx(base,abs=1e-5)
    assert q.tolist()==pytest.approx([base,base],abs=1e-5)
    assert float(v.detach())!=pytest.approx(base+float(known_settlement_liability(s)),abs=1e-5)


def test_terminal_zero_independent_of_head_statistics_or_owed_cost():
    learner=R2Value(7,world_length=16)
    with torch.no_grad():
        learner.online.v_head.bias.fill_(1000);learner.online.keep_head.bias.fill_(-1000)
        learner.online.return_mean.fill_(-10000);learner.online.return_scale.fill_(100)
    terminal=learner.contextualize(state(17));v,q=learner.online(terminal,terminal['relation'][...,0])
    assert float(v)==0 and q.tolist()==[0,0]
    assert learner.value(None)==0 and learner.q_values(None,None).tolist()==[0,0]


def test_keep_noop_invariance_and_different_candidate_sensitivity():
    learner=R2Value(17,world_length=16);s=learner.contextualize(state(3));old=s['relation'][...,0]
    other=old.clone();other[0,1]=1
    qold=learner.q_values(s,old);qnew=learner.q_values(s,other)
    assert qold[0]==qold[1]==qnew[0]
    assert qnew[1]!=qold[1]


def test_popart_preserves_original_units_for_all_remaining_factors():
    learner=R2Value(17,world_length=16)
    states=[learner.contextualize(state(p)) for p in (1,8,16)]
    candidates=[s['relation'][...,0] for s in states]
    before=[(learner.value(s),learner.q_values(s,c)) for s,c in zip(states,candidates)]
    learner._rescale(-1000.,300.)
    for (v,q),s,c in zip(before,states,candidates):
        assert learner.value(s)==pytest.approx(v,abs=2e-4)
        assert learner.q_values(s,c)==pytest.approx(q,abs=2e-4)


def test_A_exactly_matches_R1_targets_parameters_and_optimizer():
    torch.set_num_threads(1)
    reference=ContinuingValue(21,world_length=16)
    learner=R2Value(21,world_length=16,horizon_base=False,balanced=False)
    for start in (1,9):
        rows=block(learner,start,start+7)
        original=[dict(row,state={k:v for k,v in row['state'].items() if k!='value_context'},
            after=None if row['after'] is None else {k:v for k,v in row['after'].items() if k!='value_context'}) for row in rows]
        expected=reference.ingest_block(original);actual=learner.ingest_block(rows)
        assert actual['fresh_targets']==expected['fresh_targets']
        for key in ('online','target','optimizer'):
            assert equal(learner.state()[key],reference.state()[key])
        assert actual['metrics']['loss']==expected['metrics']['loss']


def test_weighted_full_segment_each_sample_has_equal_nominal_weight_and_no_duplicates():
    learner=R2Value(21,world_length=16)
    last=None
    for start in (1,9):last=learner.ingest_block(block(learner,start,start+7))
    assert learner.samples==8+16 and learner.ledger.unique_samples==16
    assert set(learner.cumulative_loss_weights.values())=={1/8}
    assert last['metrics']['nominal_loss_mass']==pytest.approx(1.5)
    assert not learner.ledger.entries
    assert last['retained_targets'][-1]==pytest.approx(-16/3)


def test_current_reward_context_leak_is_rejected_before_network_changes():
    learner=R2Value(21,world_length=16);rows=block(learner,1,8)
    rows[0]['state']=learner.contextualize(state(1))
    before=deepcopy(learner.state())
    with pytest.raises(ValueError,match='Publish each actual'):learner.ingest_block(rows)
    assert equal(learner.state(),before)


def test_restore_retained_targets_history_and_next_update_bitwise():
    a=R2Value(21,world_length=16)
    a.ingest_block(block(a,1,8));saved=a.state()
    b=R2Value(21,world_length=16);b.restore(saved)
    assert equal(a.state(),b.state())
    first=a.ingest_block(block(a,9,16));second=b.ingest_block(block(b,9,16))
    assert equal(first,second) and equal(a.state(),b.state())
    b.reset_prediction_history()
    assert b.history.count==0 and b.ledger.unique_samples==16
    rows=block(b,1,8,'external')
    with pytest.raises(ValueError,match='Frozen prediction'):b.ingest_block(rows)


def test_repeated_context_and_missing_after_context_cannot_silently_use_new_mean():
    a=R2Value(21,world_length=16);rows=block(a,1,8)
    rows[0]['after']={k:v for k,v in rows[0]['after'].items() if k!='value_context'}
    with pytest.raises(ValueError,match='Successor lacks'):a.ingest_block(rows)
    assert a.updates==0 and not a.ledger.entries


def test_reference_horizon_residual_has_explicit_discount_scaling():
    a=R2Value(21,world_length=16)
    with torch.no_grad():
        a.online.v_head.weight.zero_();a.online.v_head.bias.fill_(2.)
    full=a.contextualize(state(1));one=a.contextualize(state(16))
    assert a.value(full)==pytest.approx(2.)
    assert a.value(one)==pytest.approx(2/discounted_periods(16))


def test_same_physical_state_different_known_mean_is_visible_to_residual():
    a=R2Value(21,world_length=16);b=R2Value(21,world_length=16)
    a.observe_reward(-1,'one',1);b.observe_reward(-10,'one',1)
    left=a.contextualize(state(2));right=b.contextualize(state(2))
    for key in left:
        if key!='value_context':assert torch.equal(left[key],right[key])
    lf=a.online.direct_state_features(left);rf=b.online.direct_state_features(right)
    assert lf[15]==pytest.approx(-.1) and rf[15]==pytest.approx(-1.)
    assert torch.equal(lf[:15],rf[:15]) and torch.equal(lf[16:],rf[16:])
    assert lf.shape==rf.shape==(22,)
    # The original active-request field is not removed from the encoder input.
    assert torch.equal(left['global_features'],right['global_features'])

