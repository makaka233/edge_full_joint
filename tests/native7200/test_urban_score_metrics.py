"""Analytic and direct enumeration checks for the zero-GS diagnostics."""
from itertools import combinations
import json

import numpy as np
import pytest

from edge_joint.native7200.validation.urban_score_metrics import compare, decompose


def test_variance_shares_and_all_distinct_contrasts():
    row = np.array([[-1], [1]])
    col = np.array([-2, 0, 2])
    x = 8 + row + col + np.array([[1, -2, 1], [-1, 2, -1]])
    d = decompose(x)
    assert d['global_mean'] == 8
    assert d['total_variance'] == pytest.approx(17 / 3)
    for name, v in [('row', 1), ('column', 8 / 3), ('interaction', 2)]:
        assert d[name + '_variance'] == pytest.approx(v)
        assert d[name + '_share'] == pytest.approx(v / (17 / 3))
    diffs, swaps = [], []
    for j, k in combinations(range(3), 2):
        diff = x[:, j] - x[:, k]
        diffs.extend(diff**2)
        swaps.append((diff[0] - diff[1])**2)
    assert d['same_stage_rms']**2 == pytest.approx(np.mean(diffs))
    assert d['swap_rms']**2 == pytest.approx(np.mean(swaps))
    assert decompose(x - 7) == dict(d, global_mean=1.)
    assert decompose(row + col)['swap_rms'] == 0
    json.dumps(d, allow_nan=False)


def test_constant_matrix_and_bad_scores():
    d = decompose(np.full((28, 32), .1))
    assert all(value == 0 for key, value in d.items() if key != 'global_mean')
    for bad in ([], [[1]], [[1, 2]], [[1, 2], [np.inf, 0]], np.eye(2, dtype=bool)):
        with pytest.raises(ValueError):
            decompose(bad)


def test_distances_separate_net_transfer_and_relocation():
    x = np.array([[1, 0, 0], [1, 1, 0]], bool)
    y = np.array([x, [[1, 1, 0], [1, 1, 0]], [[1, 1, 0], [1, 0, 0]],
                  [[0, 0, 1], [1, 1, 0]]], bool)
    d = compare(x, list(y))
    assert d == pytest.approx(dict(
        mean_hamming=5 / 4, pair_hamming=13 / 6, marginal_error=1 / 6,
        mean_jaccard=1.25 / 4, pair_jaccard=2.9 / 6,
        net_count_bits=.25, stage_transfer_bits=.5, within_stage_bits=.5))
    assert compare(x, y[::-1]) == pytest.approx(d)
    json.dumps(d, allow_nan=False)


def test_identical_and_invalid_actions():
    x = np.eye(2, dtype=bool)
    assert not any(compare(x, [x] * 4).values())
    for bad in ([x] * 3, [x] * 5, [x.astype(int)] * 4, [x[0]] * 4):
        with pytest.raises(ValueError):
            compare(x, bad)
    with pytest.raises(ValueError):
        compare(x.astype(float), [x] * 4)
