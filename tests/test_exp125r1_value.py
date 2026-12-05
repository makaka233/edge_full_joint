"""EXP125R1 zero-GS cross-boundary return/behavior/restore regressions."""
from copy import deepcopy
import math
import numpy as np
import pytest
import torch

from edge_joint.long_credit import WorldReturnLedger
from edge_joint.core_value import ContinuingValue


def graph_state():
    s = dict(node=torch.zeros(3,28), stage=torch.zeros(2,20), relation=torch.zeros(2,3,8),
        link=torch.zeros(4,3), link_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),
        serial_index=torch.tensor([[0],[1]]), global_features=torch.zeros(30),
        stage_spec=torch.ones(2,2), capacity=torch.full((3,2),4.))
    s['node'][:,0] = torch.tensor([.05,.1,.2])
    s['stage'][:,0] = 1.
    s['stage'][:,16] = .125
    s['relation'][0,0,0] = 1
    s['relation'][1,2,0] = 1
    return s


def rows(start, stop, *, world=1, length=168, graph=False, rewards=None):
    result = []
    for p in range(start, stop+1):
        s = graph_state() if graph else float(p)
        after = None if p == length else (graph_state() if graph else float(p+1))
        if graph:
            s['global_features'][0] = p/168.
            if after is not None:
                after['global_features'][0] = (p+1)/168.
        candidate = s['relation'][...,0].clone() if graph else [[1]]
        result.append(dict(state=s, candidate=candidate, action=p%2,
            rho=-float(p) if rewards is None else rewards[p-start], after=after,
            world=world, period=p, terminal=p==length,
            versions=((p-1)//8,(p-1)//8+1,(p-1)//8), global_gs=(world-1)*length+p))
    return result


def explicit_return(rs, gamma, bootstrap=0.):
    return sum(gamma**i*r for i,r in enumerate(rs))+gamma**len(rs)*bootstrap


def test_old_step_receives_gs9_and_gs17_real_reward_revisions():
    ledger = WorldReturnLedger()
    ledger.append(rows(1,8))
    first, _ = ledger.targets(lambda _: 3.)
    ledger.record_targets(first)
    ledger.append(rows(9,16))
    second, _ = ledger.targets(lambda _: 3.)
    audit = ledger.record_targets(second)
    assert second[0] == pytest.approx(explicit_return(range(-1,-17,-1),.99,3.))
    assert audit[0]['previous_target'] == first[0]
    assert audit[0]['revision'] != 0
    assert audit[0]['continuation_versions'] == [[0,1,0],[1,2,1]]
    ledger.append(rows(17,24))
    third, _ = ledger.targets(lambda _: 3.)
    assert third[0] != second[0]
    assert ledger.unique_samples == 24 and ledger.revision_count == 8


def test_eight_step_boundary_is_not_terminal_and_no_future_labels():
    ledger = WorldReturnLedger()
    bad = rows(1,8)
    bad[-1]['terminal'] = True
    bad[-1]['after'] = None
    with pytest.raises(ValueError, match='real physical world'):
        ledger.append(bad)
    assert ledger.unique_samples == 0 and not ledger.entries
    bad = rows(1,1)
    bad[0]['target'] = -100000.
    with pytest.raises(ValueError, match='factual rho'):
        ledger.append(bad)


def test_terminal_target_matches_all_168_real_rho_and_never_bootstraps():
    ledger = WorldReturnLedger()
    for start in range(1,169,8):
        ledger.append(rows(start,start+7))
        targets, _ = ledger.targets(lambda _: 123.)
        ledger.record_targets(targets)
    called = []
    targets, bootstrap = ledger.targets(lambda s: called.append(s))
    assert not called and bootstrap == 0
    for i in (0,7,8,80,167):
        assert targets[i] == pytest.approx(explicit_return(range(-i-1,-169,-1),.99))
    ledger.close_terminal()
    ledger.append(rows(1,8,world=2))
    new, _ = ledger.targets(lambda _: 5.)
    assert len(new) == 8
    assert new[0] == pytest.approx(explicit_return(range(-1,-9,-1),.99,5.))
    with pytest.raises(ValueError, match='world boundary'):
        ledger.append(rows(9,9,world=1))


def test_ordinary_prefix_keeps_frontier_bootstrap_not_truncated_mc():
    ledger = WorldReturnLedger(gamma=.9)
    ledger.append(rows(1,8))
    queries=[]
    targets, bootstrap=ledger.targets(lambda s: queries.append(s) or -20.)
    assert queries == [9.]
    assert bootstrap == -20.
    assert targets[0] == pytest.approx(explicit_return(range(-1,-9,-1),.9,-20.))
    assert targets[0] != pytest.approx(explicit_return(range(-1,-9,-1),.9))


def test_general_lambda_matches_finite_mixture_and_uses_observed_successors():
    ledger=WorldReturnLedger(gamma=.9,trace_lambda=.6)
    ledger.append(rows(1,3))
    actual,_=ledger.targets(lambda s: 2*s)
    nstep=[explicit_return([-1.,-2.,-3.][:n],.9,2*(n+1)) for n in range(1,4)]
    expected=.4*nstep[0]+.4*.6*nstep[1]+.6**2*nstep[2]
    assert actual[0] == pytest.approx(expected)


def test_ledger_restore_is_deep_and_rejects_cross_world_or_gap():
    original=WorldReturnLedger()
    original.append(rows(1,8))
    targets,_=original.targets(lambda _:0.)
    original.record_targets(targets)
    saved=original.state()
    restored=WorldReturnLedger();restored.restore(saved)
    saved['entries'][0]['rho']=999.
    assert restored.entries[0]['rho']==-1
    with pytest.raises(ValueError,match='contiguous'):
        restored.append(rows(10,12))
    assert restored.unique_samples==8
    with pytest.raises(ValueError,match='world boundary'):
        restored.append(rows(9,10,world=2))
    restored.append(rows(9,16));original.append(rows(9,16))
    assert restored.targets(lambda _:2.)==original.targets(lambda _:2.)


def test_continuing_value_preserves_noop_and_updates_before_true_endpoint():
    model=ContinuingValue(17,world_length=4)
    data=rows(1,2,length=4,graph=True)
    # A rejected candidate remains a factual D/T critic experience.
    data[0]['action']=0
    result=model.ingest_block(data)
    assert model.updates==1 and not result['metrics']['real_terminal']
    assert result['metrics']['parameter_delta']>0
    assert len(model.ledger.entries)==2 and len(result['fresh_targets'])==2
    assert result['metrics']['actual_KEEP_samples']>=1
    s=graph_state();same=s['relation'][...,0]
    changed=same.clone();changed[0,1]=1
    assert model.q_values(s,same)[0]==model.q_values(s,same)[1]
    assert model.q_values(s,same)[0]==model.q_values(s,changed)[0]
    result=model.ingest_block(rows(3,4,length=4,graph=True))
    assert model.updates==2 and result['metrics']['real_terminal']
    assert result['metrics']['unique_samples']==4
    assert result['metrics']['sample_presentations']==6
    assert result['metrics']['revised_prior_samples']==2
    assert model.moment_count==4 and not model.ledger.entries
    np.testing.assert_allclose(result['retained_targets'],[
        explicit_return(range(-p,-5,-1),.99) for p in range(1,5)])


def test_full_restore_carries_live_credit_optimizer_and_registered_target_revisions():
    model=ContinuingValue(13,world_length=4)
    model.ingest_block(rows(1,2,length=4,graph=True))
    restored=ContinuingValue(999,world_length=4)
    restored.restore(model.state())
    data=rows(3,4,length=4,graph=True)
    a=model.ingest_block(data);b=restored.ingest_block(data)
    assert a['fresh_targets']==b['fresh_targets']
    assert a['target_revision']==b['target_revision']
    assert model.target_registry==restored.target_registry
    for name,value in model.online.state_dict().items():
        torch.testing.assert_close(value,restored.online.state_dict()[name],rtol=0,atol=0)
    assert model.moment_count==4
    ids=[id(p) for group in model.optimizer.param_groups for p in group['params']]
    assert len(ids)==len(set(ids))
    with pytest.raises(ValueError,match='configuration mismatch'):
        ContinuingValue(3).restore(model.state())
