import json
from statistics import NormalDist

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_graph_math as audit


def test_unrounded_derivatives_and_quantized_mc():
    report = audit.gradient_check()
    json.dumps(report, allow_nan=False)
    two = report["two_stage"]
    assert two["keep"] + two["redeploy"] == report["samples_per_case"]
    assert two["keep_I"] > 0 and two["keep_J"] > 0
    assert two["keep_I"] + two["keep_J"] == two["keep"]
    cdf = NormalDist().cdf
    sigma = report["sigma"]

    def p11(x):
        return cdf(x[0, 0] / sigma) * cdf(x[0, 1] / sigma)

    def p_i(x):
        return cdf((x[0, 0] + x[1, 1] - x[1, 0] - x[0, 1]) / (2 * sigma))

    for case, probability, contrast in [(report["one_stage"], p11, 1.), (two, p_i, 0.8)]:
        x = np.array(case["mean"])
        lo, hi = case["probability_bounds"]
        assert lo < probability(x) < hi
        assert case["solver_checks"] >= 16
        for ij in np.ndindex(x.shape):
            step = np.zeros_like(x)
            step[ij] = 1e-6
            finite_diff = contrast * (probability(x + step) - probability(x - step)) / 2e-6
            assert np.array(case["gradient_unrounded"])[ij] == pytest.approx(finite_diff, abs=1e-9)
        error = np.abs(np.array(case["gradient_mc"]) - case["gradient_unrounded"])
        tol = report["se_limit"] * np.array(case["gradient_mc_se"]) + case["quantization_gradient_bound"]
        assert np.all(error <= tol)


def test_ties_use_real_head_and_no_arbitrary_first_choice():
    z = np.zeros((20, 1, 2))
    z[:2] = [[[1., 1.]], [[1., -1.]]]
    actions = np.array([[[1, 1]], [[1, 0]], [[0, 1]]])
    event, counts = audit._event(z, actions)
    assert counts == dict(solver_checks=20, ties=18)
    assert event[0] and not event[1]
    actual = audit.FeasibleHead(np.ones((1, 2)), np.ones((2, 2))).solve(z[-1]).matrix
    assert np.all(event[2:] == actual.all())


def test_gradient_control_rejects_reparameterization_cancellation(monkeypatch):
    def wrong_density(mu, latent, sigma):
        return -0.5 * ((latent - mu) / sigma).square().sum(dim=(-2, -1))

    monkeypatch.setattr(audit, "_N", 8192)
    monkeypatch.setattr(audit, "gaussian_log_density", wrong_density)
    with pytest.raises(AssertionError, match="Gradient outside"):
        audit.gradient_check()
