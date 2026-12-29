"""Independent matrix oracle and end-to-end support checks for REBUILD192."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from simulation.catalog192 import AP, B, M, draw
from simulation.world192 import Prefix, World


def embedded(needs, limits, pins):
    """Embed an m x n instance without changing any of its feasible choices.

    The remaining stages exceed every original host's capacity. Their pins
    exactly fill the extra host. Each must still be selected before STOP.
    """
    m, n = pins.shape
    pad = int(np.max(limits)) + 1
    resources = np.vstack((needs, np.full((M-m, 2), pad), limits, [pad*(M-m)] * 2))
    ram, disk = resources.T.copy().astype(np.int32)
    estate = SimpleNamespace(n=n+1, ram=ram, disk=disk)
    locked = np.zeros((M, n+1), np.uint8)
    locked[:m, :n] = pins
    locked[m:, n] = 1
    return estate, locked


def test_all_small_prefixes_against_complete_matrices():
    rng = np.random.default_rng(192041)
    counts = dict(matrices=0, prefixes=0, blocked=0, impossible=0, optional=0, forced=0)
    for trial in range(64):
        m, n = [(2, 3), (3, 3), (4, 2), (3, 4)][trial % 4]
        needs = rng.integers(1, 7, (m, 2))
        limits = rng.integers(2, 12, (n, 2))
        pins = np.zeros((m, n), np.uint8)
        if trial % 3:
            for i in rng.permutation(m*n)[:rng.integers(1, m*n+1)]:
                pins.flat[i] = 1
                if (pins.T @ needs > limits).any():
                    pins.flat[i] = 0
        s, locked = embedded(needs, limits, pins)

        # Evaluate every bit matrix directly. For each prefix p the exact
        # next cells are the union of all complete supersets minus p.
        bits = 1 << np.arange(m*n)
        ids = np.arange(1 << (m*n))
        x = (ids[:, None] & bits != 0).reshape(-1, m, n)
        used = np.maximum(x, pins).transpose(0, 2, 1) @ needs
        fits = (used <= limits).all(axis=(1, 2))
        final = fits & x.any(axis=2).all(axis=1)
        valid = ids[final]
        counts["matrices"] += len(valid)
        if not len(valid):
            counts["impossible"] += 1
            with Prefix(s, locked) as f, pytest.raises(ArithmeticError):
                f.choices()
            continue
        for p in ids[fits]:
            supersets = valid[(valid & p) == p]
            if not len(supersets):
                continue
            expected = np.zeros_like(locked)
            remaining = np.bitwise_or.reduce(supersets) & ~p
            expected[:m, :n] = (remaining & bits != 0).reshape(m, n)
            counts["prefixes"] += 1
            locally_only = fits[p | bits] & (((p | remaining) & bits) == 0)
            counts["blocked"] += int(np.count_nonzero(locally_only))
            if final[p]:
                counts["optional" if remaining else "forced"] += 1
            chosen = np.zeros_like(locked)
            chosen[:m, :n] = x[p]
            chosen[m:, n] = 1
            order = rng.permutation(np.flatnonzero(chosen))
            with Prefix(s, locked) as f:
                mask = f.choices()
                for i in order:
                    assert mask[i], (trial, p, i)
                    mask = f.choices(i)
                assert np.array_equal(mask[:-1].reshape(locked.shape), expected), (trial, p)
                assert mask[-1] == final[p], (trial, p)
                assert np.array_equal(f.choices(), mask)
    print("small oracle", counts)
    assert all(counts.values())


@pytest.mark.parametrize("pinned", [False, True])
def test_all_704_cells_reachable_even_before_coverage(pinned):
    # Exact fit when all replicas are selected. Exercise both paths through
    # STOP: the final uncovered stage comes very late in row-major order,
    # while column-major order reaches full coverage at the first host.
    n = 32
    ram = np.r_[np.arange(1, M+1), np.full(n, M*(M+1)//2)].astype(np.int32)
    disk = np.r_[ram[:M][::-1], ram[M:]]
    s = SimpleNamespace(n=n, ram=ram, disk=disk)
    pins = np.full((M, n), pinned, dtype=np.uint8)
    cells = np.arange(M*n).reshape(M, n)
    for order in (cells.flatten(), cells.T.flatten()):
        with Prefix(s, pins) as f:
            available = np.ones_like(pins)
            mask = f.choices()
            for i in order:
                assert np.array_equal(mask[:-1], available.ravel())
                assert mask[-1] == (available == 0).any(axis=1).all()
                available.flat[i] = 0
                mask = f.choices(i)
            assert mask[-1] and not mask[:-1].any()


def replay(s, pins, target, order):
    """Every unselected element of this independently built target must be legal."""
    x = np.zeros_like(pins)
    with Prefix(s, pins) as f:
        mask = f.choices()
        for i in order:
            assert mask[-1] == x.any(axis=1).all()
            legal = mask[:-1].reshape(x.shape)
            assert not (legal & x).any()
            assert np.all((legal | x) >= target)
            assert legal.flat[i]
            x.flat[i] = 1
            mask = f.choices(i)
        assert mask[-1] == 1
        assert np.array_equal(x, target)
        return x, mask[:-1].reshape(x.shape)


def test_random_targets_independent_of_mask_and_native_execution():
    rng = np.random.default_rng(192042)
    requests = decisions = cells = 0
    for trial in range(12):
        s = draw("audit", 192400 + trial)
        needs = np.stack([s.ram[:M], s.disk[:M]], axis=1)
        free = np.stack([s.ram[M:], s.disk[M:]], axis=1)
        target = np.zeros((M, s.n), np.uint8)
        for stage in rng.permutation(M):
            j = rng.choice(np.flatnonzero((free >= needs[stage]).all(axis=1)))
            free[j] -= needs[stage]
            target[stage, j] = 1
        candidates = rng.permutation(np.flatnonzero(target == 0))
        if trial % 3 != 2:
            candidates = candidates[:(trial % 3)*s.n]
        for i in candidates:
            stage, j = divmod(i, s.n)
            if (free[j] >= needs[stage]).all():
                free[j] -= needs[stage]
                target.flat[i] = 1
        cells += int(target.sum())
        # Once all stages are covered each remaining choice depends only on
        # its incremental storage and RAM. Check every cell including ties.
        expected = (target == 0) & (needs[:, None, :] <= free).all(axis=2)
        assert expected.any() == (trial % 3 != 2)
        for _ in range(4):
            order = rng.permutation(np.flatnonzero(target))
            x, mask = replay(s, np.zeros_like(target), target, order)
            np.testing.assert_array_equal(mask, expected)

        # An empty cache records the actual native installation. Independent
        # equal arrivals for all eight services exercise every dispatch host.
        cdf = np.cumsum(np.full((1, AP*B), 4./(AP*B)), axis=1)
        with World(s, 1, tape=(cdf, s.rates[None, :]),
                   management=(np.ones(M), np.ones(s.n))) as w:
            w.advance(x, 1)
            stats = w.summary()
            np.testing.assert_array_equal(w.previous, target)
            np.testing.assert_array_equal(w.cached, target)
            np.testing.assert_array_equal(w.pairs_sum[:, :, 0] > 0, target)
            assert stats["pulls"] == int(target.sum())
            requests += stats["requests"]
            decisions += stats["decisions"]
    print("native execution", dict(cells=cells, requests=requests, decisions=decisions))


def test_live_pin_can_be_reused_or_left_to_drain():
    s = draw("audit", 192421)
    # Host zero can hold exactly one stage. The old invocation crosses the
    # boundary, so its one slot stays charged even if new jobs go elsewhere.
    one = np.r_[np.ones(M), 1, M, np.zeros(s.n-2)].astype(np.int32)
    work = s.work.copy()
    work[0, 0] = 3000*s.rates[0]
    s = replace(s, ram=one, disk=one.copy(), work=work)
    tape = (np.full((2, AP*B), .02), np.tile(s.rates, (2, 1)))
    old = np.zeros((M, s.n), np.uint8)
    old[0, 0] = old[1:, 1] = 1
    moved = old.copy()
    moved[0, :2] = [0, 1]
    with World(s, 2, tape=tape) as w:
        w.advance(old, 1)
        assert w.pins[0, 0] and w.pins.sum() == 1
        # Pinned alone does not grant coverage. Re-selecting costs no extra
        # slot. Other stages cannot displace the outstanding invocation.
        for target in old, moved:
            order = np.r_[np.flatnonzero(target[1:])+s.n, np.flatnonzero(target[0])]
            _, mask = replay(s, w.pins, target, order)
            assert not mask[1:, 0].any()
        invalid = moved.copy()
        invalid[1, 0] = 1
        with pytest.raises(ValueError, match="capacity"):
            w.advance(invalid, 1)
        assert w.t == 1 and w.pins[0, 0]
        _, pairs, _ = w.advance(moved, 1)
        assert pairs[0, 0, 0] == 0 and pairs[0, 1, 0] > 0
        assert pairs[0, 0, 1] > 0 and not w.pins.any()
        assert w.summary()["requests"] == w.hist.sum()


def test_illegal_prefix_choice_rejected_without_mutation():
    # Stage 0 fits host 0 alone but consumes the only site for stage 1.
    s, pins = embedded([[1, 2], [2, 1]], [[2, 2], [1, 2]], np.zeros((2, 2), np.uint8))
    with Prefix(s, pins) as f:
        with pytest.raises(ValueError):
            f.choices(1)
        a = f.choices()
        assert not a[0] and a[1] and a[s.n]
        original = a.copy()
        a[0] = 1
        for bad in (0, -2, 1., True, M*s.n, M*s.n+1, 2**64+1):
            with pytest.raises(ValueError):
                f.choices(bad)
            np.testing.assert_array_equal(f.choices(), original)
        b = f.choices(1)
        with pytest.raises(ValueError):
            f.choices(1)
        np.testing.assert_array_equal(f.choices(), b)
    with pytest.raises(ValueError):
        f.choices()
    for index, value in [((0, -1), 1), ((0, 1), 2)]:
        bad_pins = pins.copy()
        bad_pins[index] = value
        with pytest.raises(ValueError):
            with Prefix(s, bad_pins):
                pytest.fail("invalid pins accepted")


def test_invalid_execution_has_no_repair_or_side_effect():
    s = draw("audit", 192424)
    ram = np.r_[np.ones(M), 1, M, np.zeros(s.n-2)].astype(np.int32)
    disk = ram.copy()
    ram[1], disk[2] = 2, 2
    ram[M+1] = disk[M+1] = M+1
    s = replace(s, ram=ram, disk=disk)
    x = np.zeros((M, s.n), np.uint8)
    x[:, 1] = 1
    with World(s, 1) as w:
        for i, j, v in [(0, 1, 0), (0, 0, 2), (0, 0, .5), (1, 0, 1), (2, 0, 1)]:
            bad = x.astype(float)
            bad[i, j] = v
            before = bad.copy()
            with pytest.raises(ValueError):
                w.advance(bad, 1)
            np.testing.assert_array_equal(bad, before)
            assert w.t == 0 and not w.previous.any() and not w.history.any()
        w.advance(x, 1)
        np.testing.assert_array_equal(w.previous, x)
        assert w.summary()["requests"] > 0
