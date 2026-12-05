"""Finite-horizon factual cost prediction and score-function control variates."""
import numpy as np

GAMMA = .99
BANDS = ((0, 1), (1, 8), (8, 32), (32, 168))


def band_weights(remaining):
    return np.asarray([sum(GAMMA ** j for j in range(lo, min(hi, remaining)))
                       for lo, hi in BANDS])


def discounted_prefix(credit, limit):
    values = np.asarray(credit[:limit], dtype=float)
    return float(values @ GAMMA ** np.arange(len(values)))


class CostPredictor:
    """One ridge per horizon band. Features are information at decision time."""

    def fit(self, features, credit_bands, histories, weights):
        x = np.asarray(features, dtype=float)
        histories = np.asarray(histories)
        self.center = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-8)
        design = self.design(x)
        self.coefficients = []
        for j in range(len(BANDS)):
            active = weights[:, j] > 0
            z = design[active]
            y = credit_bands[active, j] / weights[active, j] - histories[active]
            penalty = np.eye(z.shape[1]) * (.01 * len(z))
            penalty[0, 0] = 0
            self.coefficients.append(np.linalg.solve(z.T @ z + penalty, z.T @ y))
        self.coefficients = np.asarray(self.coefficients)
        return self

    def design(self, features):
        scaled = (np.atleast_2d(features) - self.center) / self.scale
        return np.column_stack((np.ones(len(scaled)), scaled))

    def predict(self, features, history, remaining):
        return float(band_weights(remaining) @ (history + self.coefficients @ self.design(features)[0]))


def score_weighted_offset(scores, target_minus_baseline, discounts):
    """Constant correction minimizing the sampled gradient second moment."""
    weights = np.square(discounts) * np.square(scores).sum(axis=1)
    if weights.sum() <= 0:
        raise ValueError("Control variate requires nonzero behavior scores")
    return float(np.average(target_minus_baseline, weights=weights))


def policy_gradient_samples(scores, targets, baseline, discounts):
    """Negative objective gradient with the behavior samples held fixed."""
    return -scores * ((targets - baseline) * discounts)[:, None]
