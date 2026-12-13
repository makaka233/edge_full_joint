"""No training: closed-form and Monte Carlo checks of the synthetic T example."""
import json
from statistics import NormalDist

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_credit_blocks as blocks


def test_gradient_bias_and_normalization():
    data = blocks.check()
    json.dumps(data, allow_nan=False)
    assert data['physical_gs'] == 0 and not data['quantized']
    assert sum(data['selected_counts']) == data['samples']
    for r in data['changes']:
        assert 0 < r['both_active_rows_changed'] < r['both_proposal_rows_changed']
    assert data['threshold'] == pytest.approx(.15)

    def expected(mu):
        p = NormalDist().cdf((mu.trace() - np.fliplr(mu).trace()) / (2*data['sigma']))
        return p*(.75 + .25*.4) + (1-p)*(-.25 + .75*.4)

    mu = np.array(data['mean'])
    truth = np.empty((2, 2))
    for ij in np.ndindex(mu.shape):
        h = np.zeros_like(mu)
        h[ij] = 1e-6
        truth[ij] = (expected(mu+h) - expected(mu-h)) / 2e-6
    np.testing.assert_allclose(truth, data['gradient'], atol=1e-9, rtol=0)
    estimators = data['estimators']
    for key, factor, paths in [('A', 1, 1), ('B_all', 1, 3), ('B_one', 1, 2),
                               ('B_missing_inverse_probability', .5, 2),
                               ('A_changed_from_old_only', .75/.8, 1)]:
        item = estimators[key]
        np.testing.assert_allclose(item['bias_vs_objective'], (factor-1)*truth, atol=1e-9)
        assert item['paths_per_draw'] == paths
        assert item['variance_trace'] > 0
        error = np.abs(np.array(item['estimate']) - truth*factor)
        assert (error <= data['se_limit'] * np.array(item['mc_se'])).all()
    assert data['paired_equal_layout_zero_contrast']


def test_unchanged_layout_alone_does_not_imply_equal_payoff():
    # With independent T coins the same J proposal can be reinstalled or kept.
    proposal, active, reward = blocks._outcome(-blocks.DIFF, np.array([.1, .3]))
    assert not proposal and not active.any()
    np.testing.assert_array_equal(reward, [-1., .4])
