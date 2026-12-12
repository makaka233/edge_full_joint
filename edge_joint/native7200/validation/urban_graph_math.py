"""Zero-GS score-function controls with analytically tractable action sets."""
from math import erf, exp, pi, sqrt

import numpy as np
import torch

from edge_d.graph_action import DELTA, FeasibleHead, gaussian_log_density


_N = 262144
_SEED = 20261213
_SIGMA = 0.5
_BASELINE = 0.1
_SE_LIMIT = 6


def _cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def _pdf(x):
    return exp(-0.5 * x * x) / sqrt(2 * pi)


def _event(z, actions):
    """Vectorized exact objective enumeration. The actual head resolves all ties."""
    head = FeasibleHead(np.ones((z.shape[1], 2)), np.ones((2, 2)))
    scores = np.rint(z / DELTA).astype(np.int64).reshape(len(z), -1)
    values = scores @ actions.reshape(len(actions), -1).T
    chosen = values.argmax(axis=1)
    ties = (values == values.max(axis=1, keepdims=True)).sum(axis=1) > 1
    # Also cross-check unique optima, independent of the event under test.
    checks = np.union1d(np.arange(min(16, len(z))), np.flatnonzero(ties))
    for i in checks:
        matrix = head.solve(z[i]).matrix
        matches = (actions == matrix).all(axis=(1, 2)) & (values[i] == values[i].max())
        if matches.sum() != 1:
            raise AssertionError("MILP disagrees with enumerated quantized optimum")
        chosen[i] = matches.argmax()
    return chosen == 0, dict(solver_checks=len(checks), ties=int(ties.sum()))


def _case(rng, mean, actions):
    # Each draw has its own leaf. Retain the sampling graph so accidental
    # differentiation through Z in the production log density fails this test.
    mu = torch.from_numpy(mean).repeat(_N, 1, 1).requires_grad_()
    latent = mu + _SIGMA * torch.from_numpy(rng.standard_normal(mu.shape))
    z = latent.detach().numpy()
    event, out = _event(z, actions)
    if len(mean) == 1:
        # Event 11. Both rounded scores strictly positive suffice, both
        # nonnegative are necessary, including all zero-score tie outcomes.
        a, b = mean[0] / _SIGMA
        h = DELTA / (2 * _SIGMA)
        lo, hi = _cdf(a - h) * _cdf(b - h), _cdf(a + h) * _cdf(b + h)
        prob = _cdf(a) * _cdf(b)
        dp = np.array([[_pdf(a) * _cdf(b), _cdf(a) * _pdf(b)]]) / _SIGMA
        strict = (z > DELTA / 2).all(axis=(1, 2))
        possible = (z >= -DELTA / 2).all(axis=(1, 2))
        reward = event.astype(float)
        contrast = 1.0
        out["event"] = "11"
    else:
        # Event I. The unrounded I minus J score has standard deviation 2 sigma.
        direction = actions[0] - actions[1]
        t = (direction * mean).sum() / (2 * _SIGMA)
        lo, hi = _cdf(t - DELTA / _SIGMA), _cdf(t + DELTA / _SIGMA)
        prob = _cdf(t)
        dp = _pdf(t) * direction / (2 * _SIGMA)
        gap = (direction * z).sum(axis=(1, 2))
        strict, possible = gap > 2 * DELTA, gap >= -2 * DELTA
        # Synthetic T accepts I with probability 3/4 and J with probability 1/4.
        # Returns are +1 for I, -1 for J, and 0.4 for every KEEP.
        accept = rng.random(_N) < np.where(event, 0.75, 0.25)
        reward = np.where(accept, np.where(event, 1., -1.), 0.4)
        contrast = (0.75 + 0.25 * 0.4) - (-0.25 + 0.75 * 0.4)
        out.update(event="I", keep=int((~accept).sum()), redeploy=int(accept.sum()),
                   keep_I=int((~accept & event).sum()), keep_J=int((~accept & ~event).sum()))
    if np.any(strict & ~event) or np.any(event & ~possible):
        raise AssertionError("Action changed outside the rounding band")
    logp = gaussian_log_density(mu, latent, _SIGMA)
    if logp.shape != (_N,):
        raise AssertionError("Expected one latent log density per sample")
    score = (torch.from_numpy(reward - _BASELINE) * logp).sum()
    samples = torch.autograd.grad(score, mu)[0].numpy()
    estimate = samples.mean(axis=0)
    truth = contrast * dp
    se = samples.std(axis=0, ddof=1) / sqrt(_N)
    # E[G|X] changes by at most |contrast| on a band of mass hi-lo.
    # E[(d log p / d mu_ij)^2] = 1/sigma^2, so Cauchy-Schwarz applies per cell.
    bound = abs(contrast) * sqrt(hi - lo) / _SIGMA
    err = np.abs(estimate - truth)
    freq, freq_se = float(event.mean()), float(event.std(ddof=1) / sqrt(_N))
    if not lo - _SE_LIMIT * freq_se <= freq <= hi + _SE_LIMIT * freq_se:
        raise AssertionError(f"Event frequency outside MC tolerance: {freq}, {lo}, {hi}")
    if not np.all(err <= _SE_LIMIT * se + bound):
        raise AssertionError(f"Gradient outside MC and rounding tolerance: {err}, {se}, {bound}")
    out.update(mean=mean.tolist(), probability_mc=freq, probability_mc_se=freq_se,
               probability_unrounded=prob, probability_bounds=[lo, hi],
               gradient_mc=estimate.tolist(), gradient_mc_se=se.tolist(),
               gradient_unrounded=truth.tolist(), gradient_abs_error=err.tolist(),
               quantization_gradient_bound=bound)
    return out


@torch.enable_grad()
def gradient_check() -> dict:
    """Return JSON-native results. Sampling tolerances are diagnostics, not proofs."""
    if DELTA != 2.0 ** -20:
        raise AssertionError("Quantization step differs from the registered protocol")
    rng = np.random.default_rng(_SEED)
    one = _case(rng, np.array([[0.2, -0.1]]), np.array([[[1, 1]], [[1, 0]], [[0, 1]]]))
    two = _case(rng, np.array([[0.2, -0.1], [0.25, 0.1]]),
                np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]]))
    return dict(seed=_SEED, samples_per_case=_N, sigma=_SIGMA, delta=DELTA,
                prior_baseline=_BASELINE, se_limit=_SE_LIMIT, one_stage=one, two_stage=two)
