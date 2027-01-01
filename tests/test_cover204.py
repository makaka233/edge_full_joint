"""Exhaustive support checks independent of the search in training.cover204."""
import numpy as np
import pytest

from training.cover204 import Cover


def legal_matrices(obs):
    """Every binary matrix in a deliberately small system."""
    i, n = len(obs["r"]), len(obs["ram"])
    values = np.arange(1 << (i*n))[:, None]
    all_x = ((values >> np.arange(i*n)) & 1).reshape(-1, i, n)
    occupied = np.logical_or(all_x, obs.get("pinned", False))
    yes = all_x.any(2).all(1)
    for need, cap in (("r", "ram"), ("s", "ssd")):
        used = np.einsum("i,aij->aj", obs[need], occupied)
        yes &= (used <= np.array(obs[cap]) + 1.e-9).all(1)
    return all_x[yes]


def compare_tree(obs, groups):
    """Follow every attainable prefix. Every legal matrix must occur once."""
    solutions = legal_matrices(obs)
    count = 0

    def visit(history, remaining):
        nonlocal count
        cover = Cover(obs)
        # Replay without a preceding mask() must be identical.
        for old, value in zip(groups, history):
            cover.commit(old, value)
        assert cover.x.dtype == np.int8
        occupied = np.logical_or(cover.x == 1, obs.get("pinned", False))
        expected = np.array([obs["ram"], obs["ssd"]]) - np.array([obs["r"], obs["s"]]) @ occupied
        np.testing.assert_allclose(cover.room, expected, atol=1.e-12, rtol=0.)
        if len(history) == len(groups):
            assert len(remaining) == 1
            np.testing.assert_array_equal(cover.x, remaining[0])
            count += 1
            return
        group = groups[len(history)]
        bits = remaining.reshape(len(remaining), cover.x.size)[:, group]
        codes = bits @ (1 << np.arange(len(group)))
        expected = np.bincount(codes, minlength=16) > 0
        before = cover.x.copy()
        mask = cover.mask(group)
        assert mask.shape == (16,) and mask.dtype == np.bool_
        np.testing.assert_array_equal(mask, expected)
        mask[:] = False
        np.testing.assert_array_equal(cover.mask(group), expected)
        np.testing.assert_array_equal(cover.x, before)
        for code in np.flatnonzero(expected):
            visit(history + [code], remaining[codes == code])

    visit([], solutions)
    assert count == len(solutions)


def test_all_prefixes_with_group_reordering_and_pins():
    rng = np.random.default_rng(2040301)
    for trial in range(20):
        i, n = [(2, 3), (3, 2), (3, 3)][trial % 3]
        obs = dict(r=rng.integers(1, 5, i), s=rng.integers(1, 5, i),
                   ram=rng.integers(3, 8, n), ssd=rng.integers(3, 8, n))
        if trial % 2:
            obs["pinned"] = rng.random((i, n)) < .24
        order = rng.permutation(i*n).tolist()
        groups = []
        while order:
            size = rng.integers(1, 5)
            groups.append(order[:size])
            order = order[size:]
        compare_tree(obs, groups)


def test_exact_rejection_and_greedy_dead_end():
    # The first stage fits both hosts, the second needs the first host.
    # First-fit on decreasing footprint gets stuck. The zero arc is valid.
    obs = dict(r=[5., 6.], s=[9., 2.], ram=[10., 5.], ssd=[10., 10.])
    cover = Cover(obs)
    assert np.flatnonzero(cover.mask([3])).tolist() == [0]
    compare_tree(obs, [[3], [0, 1, 2]])
    # Every remaining row fits somewhere, but their only host is shared.
    obs = dict(r=[6., 6.], s=[1., 1.], ram=[10., 5.], ssd=[9., 9.])
    assert not Cover(obs).mask([3]).any()


def test_pinned_cost_and_target_coverage_are_distinct():
    obs = dict(r=[3., 2.], s=[1., 5.], ram=[3., 4.], ssd=[5., 7.],
               pinned=np.array([[True, False], [False, False]]))
    c = Cover(obs)
    assert np.flatnonzero(c.mask([3, 1, 2, 0])).tolist() == [9]
    c.commit([0], 1)
    np.testing.assert_array_equal(c.room, [[0, 4], [4, 7]])
    assert np.count_nonzero(c.x == -1) == 3
    assert np.flatnonzero(c.mask([1, 2, 3])).tolist() == [4]
    compare_tree(obs, [[1, 0], [2, 3]])


def test_invalid_group_and_pattern_cannot_modify_prefix():
    c = Cover(dict(r=[1.], s=[2.], ram=[1., 1.], ssd=[2., 2.]))
    for group in ([], [0, 0], [-1], [2], [0] * 5):
        with pytest.raises(ValueError):
            c.mask(group)
    for code in (-1, 0, 4, 16):
        with pytest.raises(ValueError):
            c.commit([1, 0], code)
    np.testing.assert_array_equal(c.x, [[-1, -1]])
    c.commit([1], 0)
    with pytest.raises(ValueError):
        c.mask([1])
    assert np.flatnonzero(c.mask([0])).tolist() == [1]


def test_random_full_system_with_warm_switch_and_replay():
    from simulation.control203 import verify
    from training.physical203 import make, observation

    rng = np.random.default_rng(2040302)
    for seed in (2040353, 2040354):
        obs = observation(make(seed, 1, "association"))
        for warm in (False, True):
            order = rng.permutation(obs["work"].size).tolist()
            c = Cover(obs)
            record = []
            for start in range(0, len(order), 4):
                group = order[start:start+4]
                valid = c.mask(group)
                code = rng.choice(np.flatnonzero(valid))
                record.append((group, valid, code))
                c.commit(group, code)
            verify(obs, c.x)
            occupied = np.logical_or(c.x, obs.get("pinned", False))
            for need, cap in (("r", "ram"), ("s", "ssd")):
                assert (obs[need] @ occupied <= obs[cap] + 1.e-9).all()
            replay = Cover(obs)
            for group, valid, code in record:
                np.testing.assert_array_equal(replay.mask(group), valid)
                replay.commit(group, code)
            np.testing.assert_array_equal(c.x, replay.x)
            np.testing.assert_array_equal(c.room, replay.room)
            if not warm:
                obs["pinned"] = (c.x == 1) & (rng.random(c.x.shape) < .5)
