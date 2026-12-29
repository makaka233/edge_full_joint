"""Pure numerical checks for the conditional CPU readout. No world or scheduler."""
import numpy as np
import pytest

from training.mixture192 import Mixture


BUSINESS = np.repeat(np.arange(8), [2, 3, 3, 3, 3, 3, 3, 2])


def example(k=6, n=7):
    rng = np.random.default_rng(192817)
    work = rng.lognormal(5.5, 1.3, (22, n))
    cap = rng.lognormal(7.0, .85, n)
    rates = rng.lognormal(-.1, 1.5, (k, 8))
    rates[0, 4] = 0.
    grid = np.arange(513)/512.
    # A nonlinear, signed, non-monotone empirical table with F(0) != 0.
    table = 2.8*np.cos(9.*grid)-1.6*grid
    return work, cap, table, rates


def full(x, work, cap, rates):
    share = x/np.maximum(1, x.sum(1, keepdims=True))
    return np.einsum('ki,ij->kj', rates[:, BUSINESS], share*work)/cap


def brute(x, work, cap, table, rates):
    def cost(matrix):
        load = full(matrix, work, cap, rates)
        return np.interp(load/(1.+load), np.arange(513)/512., table).sum(1)

    base = cost(x)
    out = np.zeros_like(work, dtype=float)
    for i, j in zip(*np.where(~x)):
        alt = x.copy()
        alt[i, j] = True
        out[i, j] = (cost(alt)-base).mean()
    return out


@pytest.mark.parametrize('k,n', [(1, 1), (1, 6), (5, 7), (16, 4)])
def test_all_candidates_across_prefixes(k, n):
    args = example(k, n)
    obj = Mixture(*args)
    selected = np.zeros((22, n), dtype=bool)
    order = np.random.default_rng(192818).permutation(selected.size)
    for step in range(selected.size+1):
        if step:
            i, j = divmod(order[step-1], n)
            obj.add(i, j)
            selected[i, j] = True
        if step > 11 and step % 13 and step != selected.size:
            continue
        np.testing.assert_allclose(obj.load, full(selected, args[0], args[1], args[3]),
                                   rtol=2.e-14, atol=2.e-14)
        actual = obj.delta()
        assert actual.shape == selected.shape and obj.load.shape == (k, n)
        np.testing.assert_allclose(actual, brute(selected, *args), rtol=2.e-13, atol=2.e-13)
        np.testing.assert_array_equal(actual[selected], 0.)
        np.testing.assert_array_equal(actual, obj.delta())


def scalar_one(x, work, cap, table, rate):
    """K=1 translation of the arithmetic in flow.hpp and decision.cpp."""
    def estimate(y):
        u = 512.*max(0., y)/(1.+max(0., y))
        index = min(511, int(u))
        return table[index]+(u-index)*(table[index+1]-table[index])

    cpu = rate[BUSINESS, None]*work
    count = x.sum(1)
    load = np.zeros(len(cap))
    for i, j in zip(*np.where(x)):
        load[j] += cpu[i, j]*((1./count[i])*(1./cap[j]))
    diff = np.zeros_like(work)
    for i, j in zip(*np.where(~x)):
        for h in range(len(cap)):
            if not x[i, h] and h != j:
                continue
            value = cpu[i, h] if j == h else -cpu[i, h]*(1./count[i])
            added = value*(1./(count[i]+1))*(1./cap[h])
            diff[i, j] += estimate(load[h]+added)-estimate(load[h])
    return load, diff


def test_single_scenario_does_not_approximate_the_native_grid():
    work, cap, table, rates = example(1, 11)
    # Interior knots, fractional grid positions and u rounded to 512.
    work[0, :4] = [0., 1., 1.5, 1.e20]
    cap[:4] = 1.
    rates[0, 0] = 1.
    table[512] = 13.
    obj = Mixture(work, cap, table, rates)
    x = np.zeros_like(work, dtype=bool)
    for cell in (None, (0, 1), (0, 2), (0, 3), (5, 3), (6, 4), (0, 8), (0, 0)):
        if cell is not None:
            obj.add(*cell)
            x[cell] = True
        load, expected = scalar_one(x, work, cap, table, rates[0])
        np.testing.assert_allclose(obj.load[0], load, atol=1.e-14, rtol=1.e-14)
        np.testing.assert_allclose(obj.delta(), expected, atol=1.e-13, rtol=1.e-13)


def test_average_after_table_and_redistribute_occupied_hosts():
    work = np.ones((22, 2))
    cap = np.ones(2)
    rates = np.zeros((2, 8))
    rates[1, 0] = 2.
    table = np.arange(513)/512.
    obj = Mixture(work, cap, table, rates)
    # Mean of F(0), F(2) differs from F(mean(0, 2)).
    assert obj.delta()[0, 0] == pytest.approx(1./3.)
    assert obj.delta()[0, 0] != pytest.approx(.5)
    obj.add(0, 0)
    assert obj.delta()[0, 1] == pytest.approx(1./6.)
    obj.add(0, 1)
    np.testing.assert_array_equal(obj.load, [[0., 0.], [1., 1.]])
    np.testing.assert_array_equal(obj.delta()[0], 0.)
    np.testing.assert_array_equal(obj.delta()[2:], 0.)


def test_permutation_repetition_and_order_independence():
    work, cap, tab, rates = example()
    perm = np.array([3, 5, 2, 0, 6, 1, 4])
    steps = [(3, 1), (8, 2), (3, 4), (6, 1), (4, 5), (8, 4), (3, 5)]
    a = Mixture(work, cap, tab, rates)
    b = Mixture(work[:, perm], cap[perm], tab, rates[::-1])
    c = Mixture(work, cap, tab, np.repeat(rates, 3, axis=0))
    for i, j in steps:
        a.add(i, j)
        c.add(i, j)
    for i, j in reversed(steps):
        b.add(i, int(np.flatnonzero(perm == j)[0]))
    np.testing.assert_array_equal(b.load, a.load[::-1, perm])
    np.testing.assert_array_equal(c.load, np.repeat(a.load, 3, axis=0))
    np.testing.assert_allclose(b.delta(), a.delta()[:, perm], atol=2.e-14)
    np.testing.assert_allclose(c.delta(), a.delta(), atol=2.e-14)


def test_snapshot_and_invalid_add_do_not_perturb_prefix():
    args = example()
    obj = Mixture(*args)
    ref = Mixture(*(a.copy() for a in args))
    for a in args:
        a.fill(0)
    obj.add(5, 3)
    ref.add(5, 3)
    for cell in [(5, 3), (-1, 0), (0, -1), (22, 1), (0, 7), (1, 2.5)]:
        with pytest.raises((TypeError, ValueError)):
            obj.add(*cell)
    copy = obj.delta()
    copy.fill(0)
    np.testing.assert_array_equal(obj.load, ref.load)
    np.testing.assert_array_equal(obj.delta(), ref.delta())


@pytest.mark.parametrize('index,bad', [(0, np.zeros((21, 7))), (1, np.zeros(7)),
                                       (1, np.ones((7, 1))), (2, np.ones(512)),
                                       (2, np.full(513, np.nan)), (3, np.ones((0, 8))),
                                       (3, np.ones((8,))), (3, np.full((3, 8), -1.))])
def test_reject_invalid_dimensions_and_inputs(index, bad):
    args = list(example())
    args[index] = bad
    with pytest.raises(ValueError):
        Mixture(*args)
