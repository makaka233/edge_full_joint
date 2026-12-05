"""Pure zero-GS schedule and weighted-gradient identities for EXP125R2."""
import math
import pytest
import torch
from edge_joint.value_weighting import prefix_loss_weights, nominal_weight_audit


def test_original_early_to_last_weight_ratio_reproduces_confirmed_skew():
    audit=nominal_weight_audit()
    weights=[r['cumulative_weight'] for r in audit['period_weights']]
    harmonic=sum(1/b for b in range(1,22))
    assert weights[0] == pytest.approx(harmonic/8)
    assert weights[-1] == pytest.approx(1/168)
    assert weights[0]/weights[-1] == pytest.approx(21*harmonic)
    assert 76.5 < audit['cumulative_weight_ratio'] < 76.7


def test_balanced_total_mass_and_compute_budget_match_original_exactly():
    old=nominal_weight_audit();new=nominal_weight_audit(balanced=True)
    assert all(r['cumulative_weight']==pytest.approx(1/8) for r in new['period_weights'])
    assert new['cumulative_weight_ratio']==pytest.approx(1)
    for name,value in [('independent_period_records',168),('sample_presentations',1848),
                       ('optimizer_boundaries',21),('cumulative_loss_mass',21)]:
        assert old[name] == pytest.approx(value)
        assert new[name] == pytest.approx(value)
    assert [r['presentations'] for r in old['period_weights']]==[r['presentations'] for r in new['period_weights']]
    assert new['effective_period_count']==pytest.approx(168)
    assert old['effective_period_count'] < 168


def test_per_update_mass_change_is_explicit_and_not_normalized_away():
    audit=nominal_weight_audit(balanced=True)
    assert audit['updates'][0]['loss_mass']==pytest.approx(1/21)
    assert audit['updates'][-1]['loss_mass']==pytest.approx(sum(1/b for b in range(1,22)))
    assert any(r['loss_mass']>1 for r in audit['updates'])
    assert any(r['loss_mass']<1 for r in audit['updates'])
    # Each period's fixed coefficient is unchanged on later presentations.
    assert prefix_loss_weights(8,balanced=True)==prefix_loss_weights(16,balanced=True)[:8]


def test_incomplete_observed_prefix_is_not_claimed_fully_equalized():
    audit=nominal_weight_audit(balanced=True,observed_through=16)
    assert not audit['true_endpoint_reached']
    assert audit['independent_period_records']==16
    assert audit['sample_presentations']==24
    assert audit['period_weights'][0]['cumulative_weight'] != pytest.approx(audit['period_weights'][-1]['cumulative_weight'])
    assert audit['cumulative_weight_ratio'] != pytest.approx(1)


def test_weighted_loss_gradient_is_sum_not_reaveraged_batch():
    prediction=torch.tensor([1.,2.,3.,4.],requires_grad=True)
    weights=torch.tensor(prefix_loss_weights(4,balanced=True,world_length=4,block_size=2))
    targets=torch.tensor([-2.,-1.,2.,1.])
    loss=(weights*(prediction-targets).square()).sum()
    loss.backward()
    assert torch.allclose(prediction.grad,2*weights*(prediction.detach()-targets))
    assert not math.isclose(float(weights.sum()),1.)
    # No non-observed reward or target enters construction of the schedule.
    assert prefix_loss_weights(4,balanced=True,world_length=4,block_size=2)==[.25,.25,.5,.5]


@pytest.mark.parametrize('h,n,k',[(0,168,8),(7,168,8),(169,168,8),(16,167,8),(8,168,0),(8,168.5,8),(8.5,168,8)])
def test_invalid_update_or_unknown_terminal_schedule_is_rejected(h,n,k):
    with pytest.raises(ValueError):prefix_loss_weights(h,balanced=True,world_length=n,block_size=k)
