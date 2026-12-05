import numpy as np

from edge_joint.decision_credit import (
    BANDS, GAMMA, CostPredictor, band_weights, discounted_prefix,
    policy_gradient_samples, score_weighted_offset,
)


def test_bands_reconstruct_factual_discounted_return_at_every_horizon():
    credit = np.random.default_rng(13).normal(size=168)
    for h in range(169):
        actual = sum(GAMMA ** lo * discounted_prefix(credit[lo:min(hi,h)], hi-lo)
                     for lo, hi in BANDS)
        np.testing.assert_allclose(actual, discounted_prefix(credit, h), atol=1e-12)
        np.testing.assert_allclose(band_weights(h).sum(), sum(GAMMA**j for j in range(h)), atol=1e-12)


def test_band_model_recovers_constant_credit_and_zero_terminal():
    weights = np.array([band_weights(h) for h in (168, 80, 32, 8, 1)])
    model = CostPredictor().fit(np.ones((5, 2)), -2 * weights, np.ones(5), weights)
    assert model.predict([1,1], 1, 0) == 0
    np.testing.assert_allclose(model.predict([1,1], 1, 80), -2 * band_weights(80).sum())


def test_score_control_variate_minimizes_gradient_second_moment():
    scores = np.array([[6.,0.],[1.,1.],[2.,0.]])
    discounts = np.array([1.,.9,.25])
    rewards = np.array([2.,35.,-58.])
    base = np.array([1.,3.,-7.])
    center = score_weighted_offset(scores, rewards-base, discounts)
    def objective(offset):
        return np.square(policy_gradient_samples(scores, rewards, base+offset, discounts)).sum()
    assert objective(center) < min(objective(center-1), objective(center+1))
    assert np.isclose((rewards-base-center).var(), (rewards-base).var())


def test_action_independent_baseline_cancels_in_expected_policy_gradient():
    p = .75
    probabilities = np.array([1-p,p])
    scores = np.array([[-p],[1-p]])
    values = np.array([4.,-9.])
    g = policy_gradient_samples(scores,values,np.zeros(2),np.ones(2))
    with_baseline = policy_gradient_samples(scores,values,np.ones(2)*30,np.ones(2))
    np.testing.assert_allclose(probabilities @ g, probabilities @ with_baseline)
