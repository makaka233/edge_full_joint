"""Check offline moves against a full layout enumeration, independent of the search."""
from itertools import product

import numpy as np
import pytest

from edge_joint.native7200.validation.urban_position_moves import neighbors


def _witness(x, y, size, cap):
    # Explore directed explanations of the completed layout without constructing moves.
    changed = np.flatnonzero((x != y).any(0))
    if len(changed) != 2:
        return False
    for a, b in (changed, changed[::-1]):
        out = np.flatnonzero(x[:, a] & ~y[:, a])
        if len(out) != 1:
            continue
        back = np.flatnonzero(x[:, b] & ~y[:, b])
        if all(((y[:, b] @ size + size[j]) > cap[b]).any() for j in back):
            return True
    return False


def _check(x, sizes, caps):
    before = x.copy()
    actual = neighbors(x, sizes, caps)
    np.testing.assert_array_equal(x, before)
    assert actual.dtype == bool and actual.shape[1:] == x.shape
    np.testing.assert_array_equal(actual[0], x)
    legal = []
    for bits in product((False, True), repeat=x.size):
        y = np.reshape(bits, x.shape)
        if (np.array_equal(y.sum(1), x.sum(1)) and (y.T @ sizes <= caps).all()
                and _witness(x, y, sizes, caps)):
            legal.append(np.packbits(y).tobytes())
    assert [np.packbits(y).tobytes() for y in actual[1:]] == sorted(legal)
    assert not np.shares_memory(x, actual)


def test_all_covered_states_three_stages_two_hosts():
    sizes = np.array([[.5, 3], [1.5, 2], [2., 1.]])
    for bits in product((False, True), repeat=6):
        x = np.reshape(bits, (3, 2))
        if not x.any(1).all():
            continue
        for free in (np.zeros((2, 2)), [[1., 0], [0, 2]], [[2., 3], [2., 3]]):
            _check(x, sizes, x.T @ sizes + free)


def test_inclusion_minimal_is_not_minimum_cardinality():
    x = np.array([[1,0],[0,1],[0,1],[0,1]], bool)
    # One large return or the two small returns. The large return by itself
    # covers both resource deficits, so adding another would not be minimal.
    sizes = np.array([[3,3],[3,3],[2,1],[1,2]])
    caps = x.T @ sizes + [[2,2],[0,0]]
    _check(x, sizes, caps)
    actual = neighbors(x, sizes, caps)
    assert {tuple(np.flatnonzero(y[:,0])) for y in actual[1:] if y[0,1]} == {(1,), (2,3)}


def test_byte_boundaries_duplicate_swaps_and_shared_rows():
    x = np.array([[1,0,0],[0,1,0],[1,1,0],[0,1,1]], bool)
    sizes = np.array([[1,2],[1,2],[2,1],[3,4]])
    _check(x, sizes, x.T @ sizes + [[0,0],[0,0],[3,3]])
    _check(x, sizes[:, ::-1], x.T @ sizes[:, ::-1] + [[1,0],[0,1],[0,0]])
    _check(np.ones_like(x), sizes, np.ones_like(x).T @ sizes)


def test_rejects_illegal_start():
    x = np.eye(2, dtype=bool)
    with pytest.raises(ValueError, match="capacity"):
        neighbors(x, np.ones((2,2)), np.zeros((2,2)))
    with pytest.raises(ValueError, match="covered"):
        neighbors(x & False, np.ones((2,2)), np.ones((2,2)))
