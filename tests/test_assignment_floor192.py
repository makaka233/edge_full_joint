"""Scalar random stream and exhaustive small-capacity counterchecks."""
from itertools import product

import numpy as np
import pytest

from research.REBUILD192 import assignment_floor as audit
from simulation.catalog192 import BUS, FIRST, M, key


MASK = 2**64-1


def mix(v):
    v = ((v ^ (v >> 30))*0xbf58476d1ce4e5b9) & MASK
    v = ((v ^ (v >> 27))*0x94d049bb133111eb) & MASK
    return v ^ (v >> 31)


def uniform(v):
    return ((mix(v & MASK) >> 12) + .5)*2.**-52


def test_absolute_frames_global_ids_and_size():
    seed, index = 0x9e3779b97f4a7c15, 1929200
    source = key("fit", index, "arrival")
    h = np.zeros((16, 32, 8), dtype=np.int32)
    h[0, 0, 0] = 731949
    cdf = np.cumsum(np.random.default_rng(17).random((16, 256)), axis=1)
    expected = []
    for f in range(8, 16):
        stream = source ^ mix(f+31)
        for k in range(f-8):
            u = uniform(stream + 2*(k+1)*seed)
            mark = sum(x <= u*cdf[f, -1] for x in cdf[f])
            h[f].flat[mark] += 1
            idx = 731949 + len(expected)
            expected.append((idx, mark % 8, .5 + uniform(source ^ mix(idx+877)), f-8))
    arrivals = audit.recover("fit", index, h, cdf, 1)
    for actual, ref in zip(arrivals, zip(*expected)):
        np.testing.assert_array_equal(actual, ref)
    # The dispatch key is the original global ID even on the second matrix.
    x = np.ones((M, 3), dtype=np.uint8)
    policy = key("fit", index, ("S", 0))
    mass, _ = audit.fixed_load(x, np.ones_like(x), policy, arrivals)
    expected_mass = np.zeros_like(mass)
    for idx, b, size, frame in expected:
        for i in range(FIRST[b], FIRST[b+1]):
            j = int(3*uniform(policy ^ mix(idx*M+int(i))))
            expected_mass[frame, i, j] += size
    np.testing.assert_array_equal(mass, expected_mass)
    h[-1] = np.roll(h[-1], 1, axis=1)
    with pytest.raises(AssertionError):
        audit.recover("fit", index, h, cdf, 1)


def arrivals(business, size):
    n = len(business)
    return (np.arange(10001, 10001+n, dtype=np.uint64), np.array(business),
            np.array(size, dtype=float), np.zeros(n, dtype=np.int8))


def test_disjoint_businesses_overlapping_stages_and_exact_fit():
    x = np.zeros((M, 2), dtype=np.uint8)
    x[:, 0] = 1
    work = np.ones_like(x, float)
    data = arrivals([0, 0, 7], [1., 1., 1.])
    # All six invocations hit the same CPU. One job takes two MI. One MI
    # cannot finish any job, although individual stages would allow one.
    cap = np.ones((8, 2))
    b = audit.bounds(x, work, cap, 13, data)
    assert b["any_stage"][0] == 1 and b["any_price"][0] == 3
    assert b["fixed_s"][0] == b["any_s"][0] == 3
    assert b["fixed_s"][5] == b["any_s"][5] == 0
    # Split stages of the same requests across both overloaded nodes.
    x[1] = [0, 1]
    cap[0, :] = .1
    q = audit.bounds(x, work, cap, 13, data)
    assert q["fixed_s"][0] == q["any_s"][0] == 3
    assert not q["fixed_s"][audit.L > 0].any()
    assert audit.count_short(np.array([.7, 1., .5]), 1.2) == 1


def test_fixed_key_can_prove_more_than_all_dispatch_bound():
    x = np.ones((M, 2), dtype=np.uint8)
    work = np.ones_like(x, float)
    data = arrivals([0], [1.])
    cap = np.full((8, 2), 2.)
    # Fixed mapping assigns at least one stage to a node with little CPU.
    stream = 123
    tiny = int(2*uniform(stream ^ mix(10001*M)))
    cap[0, tiny] = .1
    q = audit.bounds(x, work, cap, stream, data)
    assert q["any_s"][0] == 0 and q["fixed_s"][0] == 1


def best_under_relaxation(data, x, work, cap, policy=None):
    # Exhaustively enumerate each job's complete placements or no completion.
    jobs = []
    for idx, b, size in zip(*data[:3]):
        stages = np.flatnonzero(BUS == b)
        choices = [np.flatnonzero(x[i]) for i in stages]
        if policy is not None:
            choices = [[p[int(uniform(policy ^ mix(int(idx)*M+int(i)))*len(p))]]
                       for p, i in zip(choices, stages)]
        options = [(0, np.zeros(len(cap)))]
        for sites in product(*choices):
            cost = np.zeros(len(cap))
            for i, node in zip(stages, sites):
                cost[node] += size*work[i, node]
            options.append((1, cost))
        jobs.append(options)
    return max(sum(k for k, _ in trial) for trial in product(*jobs)
               if np.all(sum(v for _, v in trial) <= cap))


def test_heterogeneous_certificates_never_exceed_even_relaxed_backlog():
    rng = np.random.default_rng(192405)
    data = arrivals([0, 1, 0], [.6, 1., 1.35])
    for policy in range(15):
        x = rng.integers(0, 2, (M, 2), dtype=np.uint8)
        x[~x.any(1), 0] = 1
        work = rng.uniform(.5, 3., size=x.shape)
        cap = rng.uniform(.5, 6., size=(8, 2))
        b = audit.bounds(x, work, cap, policy, data)
        assert b["any_s"][0] <= 3-best_under_relaxation(data, x, work, cap[0])
        assert b["fixed_s"][0] <= 3-best_under_relaxation(data, x, work, cap[0], policy)
        assert np.all(b["fixed_s"] >= b["any_s"])
