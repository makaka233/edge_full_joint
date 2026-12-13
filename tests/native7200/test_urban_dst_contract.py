"""Zero-window checks for the proposed decision process. No new trainer."""
from itertools import product
from importlib.util import find_spec

import numpy as np
import pytest
import torch

from edge_d.graph_action import FeasibleHead, DELTA
from edge_d.urban_graph import observe, UrbanGraphPolicy
from edge_joint.native7200.validation.environment_b_design import fees
from edge_joint.native7200.validation.urban_graph_history import load_prefix
from scripts.native_7200s import command_for


@pytest.mark.parametrize('action,flag', [
    ('env-d', '--urban-d-learning'), ('env-d', '--urban-d-holdout'),
    ('env-d', '--urban-d-v3'), ('env-d', '--urban-d-v3-locked'),
    ('env-d', '--urban-d-v4'), ('env-d', '--urban-d-v5'),
    ('env-d', '--urban-d-v6'), ('env-d', '--forecast=none'),
    ('audit-d-score', '--density'), ('audit-d-score', '--complete-from=none'),
    ('env-urban', '--position'), ('env-urban', '--from-plan=none'),
    ('audit-parameters', '--credit')])
def test_no_retired_command_even_in_preview(action, flag):
    with pytest.raises(ValueError, match='Unsupported'):
        command_for(action, [flag, '--output', 'runs/results/no-run'])


def test_no_retired_implementations():
    for name in ('density_head', 'bounded_density', 'score_calibration', 'row_policy',
                 'paired_readout', 'relative_critic'):
        assert find_spec('edge_d.'+name) is None
    for name in ('urban_credit', 'urban_density_audit', 'urban_value', 'urban_value_step',
                 'urban_v3', 'urban_v4', 'urban_v5', 'urban_v6', 'urban_critic_report'):
        assert find_spec('edge_joint.native7200.validation.'+name) is None


@pytest.mark.parametrize('scores', [[5,-4,-1], [5,4,-1], [5,4,1], [-5,-4,-1]])
def test_no_count_term_in_first_binary_action(scores):
    # All feasible counts compete under the supplied scores alone.
    head = FeasibleHead([[1,1]], [[1,1]]*3)
    x = np.array([scores], dtype=float)
    out = head.solve(x)
    values = {bits:np.dot(scores,bits) for bits in product((0,1), repeat=3) if any(bits)}
    assert tuple(out.matrix[0]) == max(values,key=values.get)
    assert out.objective == np.rint(x/DELTA).astype(np.int64)[out.matrix].sum()


@pytest.mark.parametrize('day', [23,26])
def test_what_existing_history_preserves_and_loses(day):
    hw, history, meta = load_prefix(day,4)
    counts = history['counts']
    assert meta['requests']==counts.sum() and not np.array_equal(counts[0],counts[1])
    state = observe(hw,**history)
    swapped = observe(hw,**dict(history,counts=counts[[1,0,2,3]]))
    last = observe(hw,**dict(history,counts=counts[[0,1,3,2]]))
    np.testing.assert_array_equal(state.pairs[:,:,-1],history['old'])
    assert type(state.constraints) is FeasibleHead
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(13)
        policy = UrbanGraphPolicy().eval()
        original = policy.scores(state)
        # Measure history aliasing without requiring future temporal models to preserve it.
        older_visible = not torch.equal(original,policy.scores(swapped))
        assert not torch.equal(original,policy.scores(last))
    print('prefix',day,'counts',counts.sum((1,2)).tolist(),
          'older order visible',older_visible,'latest visible',True)


def test_fee_for_replacement_is_a_single_charge():
    hw,history,_=load_prefix(23,4)
    old=history['old']
    stage,node=next(zip(*np.where(old & (old.sum(1)[:,None]>1))))
    new=old.copy()
    new[stage,node]=False
    h,down=fees(new,old,hw)
    start,up=fees(old,new,hw)
    assert 0 < down == pytest.approx(.25*up)
    assert fees(new,new,hw)==(h,0.)
    assert start>h


def test_arrival_and_settlement_ledgers_match_with_stragglers():
    # (origin, terminal interval, penalized seconds). Interval 2 is the scoring tail.
    cohort=[(0,0,.2),(0,1,11.5),(1,1,.1),(1,1,.5),(1,2,.3)]
    n=[2,3]
    charges=np.array([.3,.5])
    raw=-charges.copy()
    paid=-charges.copy()
    for origin,terminal,delay in cohort:
        item=-10*delay/n[origin]
        raw[origin]+=item
        paid[min(1,terminal)]+=item
    assert raw.sum()==pytest.approx(paid.sum())
    assert paid[1]-raw[1]==pytest.approx(-10*11.5/2)
    assert not np.allclose(raw,paid)


@pytest.mark.parametrize('accept', [(0.,0.), (.2,.8), (1.,1.), (.9,.15)])
def test_joint_credit_and_sampled_layout_quality_are_distinct(accept):
    # Exact enumeration. Q_K is independent of the refused proposal here.
    d=.4
    masses=np.array([1-d,d])
    score=np.array([-d,1-d])  # logit derivative
    p=np.array(accept)
    keep=-5.
    take=np.array([-8.,-4.])
    held=np.array([-6.,-3.5])
    draw=np.array([.01,.03])
    mixture=p*take+(1-p)*keep
    joint=(masses*score)@mixture
    expected=(masses*score)@(p*(take-keep))
    assert joint==pytest.approx(expected)
    sampled=(masses*score*draw)@((held-keep)/draw)
    assert sampled==pytest.approx((masses*score)@held)
    if not p.any():
        assert joint==pytest.approx(0.) and sampled>0


def test_keep_cannot_be_dropped_if_rejection_changes_history():
    p=np.array([.25,.75])
    score_mass=np.array([-.25,.25])
    keep=np.array([-3.,-7.])
    take=np.array([-4.,-4.])
    full=score_mass@(p*take+(1-p)*keep)
    reduced=score_mass@(p*(take-keep))
    assert full-reduced==pytest.approx(score_mass@keep)
    assert full!=pytest.approx(reduced)
