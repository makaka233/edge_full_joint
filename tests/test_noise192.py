"""Endpoint, distribution and log-probability checks for REBUILD192's Gumbel race."""

import math

import numpy as np
import pytest

from training.noise192 import race


class Words:
    """A prescribed stream of possible 53-bit words, independent of any PRNG seed."""

    def __init__(self, *values):
        self.values = iter(values)

    def random(self, size=None):
        if size is not None:
            return np.array([self.random() for _ in range(size)])
        x = next(self.values)
        assert 0 <= x < 1 and (x * 2**53).is_integer()
        return x


@pytest.mark.parametrize("zeros", [0, 1, 21, 40])
def test_refinement_at_both_ends(zeros):
    # The first nonzero extra word and the next word together contribute
    # (1 + 1/2) * 2**-53. Compute log distance without a floating-point product.
    unit = 2.0**-53
    tail = [0.] * zeros + [unit, .5]
    source = Words(0., .25, 1.-unit, .75, *tail, *tail)
    got = race(source, 4)
    neg_log_distance = (2 + zeros) * 53 * math.log(2.) - math.log(1.5)
    expected = [
        neg_log_distance, -math.log(-math.log(.75)),
        -math.log(neg_log_distance), -math.log(-math.log(.25)),
    ]
    np.testing.assert_allclose(got, expected, rtol=2e-15, atol=1e-15)
    assert list(source.values) == []


def test_rare_choice_survives_linear_underflow():
    # The same stream contains an even larger perturbation for an illegal item.
    source = Words(.5, 0., 0., *([0.] * 21), .5, .5, *([0.] * 24), .5, .5)
    logits = np.array([0., -801., -np.inf])
    perturbations = race(source, 3)
    assert np.isfinite(perturbations).all()
    assert np.exp(logits[1]) == 0.
    assert perturbations[2] > perturbations[1] > 801.
    assert np.argmax(logits + perturbations) == 1
    assert logits[1] - np.logaddexp.reduce(logits) == -801.


def test_two_stage_rare_path_replays_in_log_space():
    import torch
    from training.agent192 import Trace

    # Two mandatory stages, one site. After stage 1 the only options are
    # stage 0 followed by forced STOP. All logits themselves remain finite.
    scores = np.array([0., -801., .25])
    masks = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=bool)
    rng = Words(.5, 0., .5, *([0.] * 21), .5, .5, *([.5] * 6))
    ids, logp = [], []
    for mask in masks:
        logits = np.where(mask, scores, -np.inf)
        pick = np.argmax(logits + race(rng, 3))
        ids.append(pick)
        logp.append(logits[pick] - np.logaddexp.reduce(logits))
    assert ids == [1, 0, 2]
    assert logp == [-801., 0., 0.]
    path = Trace(torch.from_numpy(scores), masks, np.zeros((3, 3, 1)),
                 np.array(ids), np.array(logp), np.ones((2, 1)), np.empty(0))
    replayed, full = path.replay(lambda z: (z, z.new_zeros(1)))
    np.testing.assert_array_equal(torch.isfinite(full).numpy(), masks)
    np.testing.assert_allclose(replayed.numpy(), logp, rtol=0., atol=1e-12)


def test_gumbel_cdf_categorical_frequencies_and_seed_replay():
    seed, size = 192059, 100_000
    draws = race(np.random.default_rng(seed), 4 * size)
    assert np.isfinite(draws).all()
    np.testing.assert_array_equal(draws, race(np.random.default_rng(seed), len(draws)))
    for x in (-2., -1., 0., 1., 2., 4.):
        p = math.exp(-math.exp(-x))
        assert abs(np.mean(draws <= x) - p) < 6 * math.sqrt(p * (1-p) / len(draws))
    # A masked cell is impossible. The last category stands for an available STOP.
    logits = np.array([0., math.log(3.), -np.inf, math.log(6.)])
    picks = np.argmax(logits + draws.reshape(-1, 4), axis=1)
    p = np.array([.1, .3, 0., .6])
    observed = np.bincount(picks, minlength=4) / size
    assert np.all(np.abs(observed - p) <= 6 * np.sqrt(p * (1-p) / size))


def test_extended_sampler_accepts_rare_legal_cell_and_replays_entire_path():
    from simulation.catalog192 import AP, B, M, draw, provision
    from simulation.world192 import STEP, World
    from training.agent192 import Response, sample

    estate = provision(draw("audit", 192059))
    cells = M * estate.n
    model = Response()
    model.extend = True
    rates = np.ones((AP, B)) / 32.

    def policy(z):
        b = z.new_zeros(cells + 1)
        b[0] = -801.
        return b, z.new_zeros(5)

    class RareFirst:
        def __init__(self):
            self.first = Words(0., *([.5] * cells), *([0.] * 21), .5, .5)
            self.rest = np.random.default_rng(192060)
            self.calls = 0

        def random(self, size=None):
            if size is not None:
                self.calls += 1
            if self.calls > 1:
                return self.rest.random(size)
            return self.first.random(size)

    with World(estate, STEP) as w:
        path = sample(w, policy, model, rates, RareFirst())
        assert path.mask[0, 0] and path.ids[0] == 0 and path.x[0, 0]
        assert path.underflow >= 1 and path.logp[0] < -801.
        assert path.ids[-1] == cells
        again = sample(w, policy, model, rates, None, fixed=path.ids)
        np.testing.assert_array_equal(again.logp, path.logp)
        np.testing.assert_array_equal(again.x, path.x)
        selected, full = path.replay(policy)
        np.testing.assert_array_equal(np.isfinite(full.numpy()), path.mask)
        np.testing.assert_allclose(selected.numpy(), path.logp, rtol=0., atol=1e-12)
