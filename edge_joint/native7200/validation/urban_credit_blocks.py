"""Two-stage analytic control for blockwise resampling, with no physical calls."""
from math import exp, pi, sqrt

import numpy as np


SEED = 2026121303
N = 262144
SIGMA = .5
SE_LIMIT = 6
MEAN = np.array([[.2, -.1], [.25, .1]])
DIFF = np.array([[1., -1.], [-1., 1.]])  # I minus J, the only legal placements


def _outcome(z, u):
    """Unrounded joint argmax. T may accept a redeployment to the incumbent J."""
    proposal_i = (z * DIFF).sum(axis=(-2, -1)) > 0
    accepted = u < np.where(proposal_i, .75, .25)
    active_i = proposal_i & accepted
    reward = np.where(accepted, np.where(proposal_i, 1., -1.), .4)
    return proposal_i, active_i, reward


def _summary(values, exact, truth, paths):
    mean = values.mean(axis=0)
    variance = values.var(axis=0, ddof=1)
    se = np.sqrt(variance / len(values))
    if not np.all(abs(mean - exact) <= SE_LIMIT * se):
        raise AssertionError("Block estimate outside analytic sampling tolerance")
    return dict(estimate=mean.tolist(), exact=exact.tolist(), mc_se=se.tolist(),
                bias_vs_objective=(exact - truth).tolist(),
                variance_trace=float(variance.sum()), paths_per_draw=paths,
                equal_path_variance_factor=float(variance.sum()) * paths)


def check():
    """Compare estimators under shared draws. Path counts assume separate rollouts."""
    rng = np.random.default_rng(SEED)
    eps = rng.standard_normal((N, 2, 2))
    fresh = rng.standard_normal(eps.shape)
    u = rng.random(N)
    chosen = rng.integers(2, size=N)
    z = MEAN + SIGMA * eps
    score = eps / SIGMA
    proposal, active, reward = _outcome(z, u)
    # E[G | I] = .85, E[G | J] = .05. The analytic contrast includes KEEP.
    t = float((DIFF * MEAN).sum() / (2 * SIGMA))
    dp = exp(-.5*t*t) / sqrt(2*pi) * DIFF / (2*SIGMA)
    truth = .8 * dp
    full = np.empty_like(z)
    changes = []
    for i in range(2):
        branch = z.copy()
        branch[:, i] = MEAN[i] + SIGMA * fresh[:, i]
        other, installed, payoff = _outcome(branch, u)
        # Conditional on the other row and T's coin, the new payoff is
        # independent of eps_i. A changed proposal switches BOTH rows.
        full[:, i] = (reward - payoff)[:, None] * score[:, i]
        # Here the same coin and binary layout rule imply equal rewards
        # whenever the final layouts coincide. This is not a general property.
        if np.any((active == installed) & (reward != payoff)):
            raise AssertionError("Paired equal-layout premise violated")
        changes.append(dict(resampled_row=i, both_proposal_rows_changed=int((proposal != other).sum()),
                            both_active_rows_changed=int((active != installed).sum())))
    sparse = full * (chosen[:, None, None] == np.arange(2)[None, :, None])
    whole = reward[:, None, None] * score
    results = {
        "A": _summary(whole, truth, truth, 1),
        "B_all": _summary(full, truth, truth, 3),
        "B_one": _summary(2*sparse, truth, truth, 2),
        "B_missing_inverse_probability": _summary(sparse, truth/2, truth, 2),
        # No renormalization. A factually changed matrix means I was accepted.
        "A_changed_from_old_only": _summary(whole * active[:, None, None], .75*dp, truth, 1),
    }
    return dict(seed=SEED, samples=N, sigma=SIGMA, mean=MEAN.tolist(), threshold=t,
                quantized=False, physical_gs=0, se_limit=SE_LIMIT, gradient=truth.tolist(),
                active_i=int(active.sum()), selected_counts=np.bincount(chosen, minlength=2).tolist(),
                changes=changes, paired_equal_layout_zero_contrast=True, estimators=results)
