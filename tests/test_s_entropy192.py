"""Isolated numeric tests. Never loads the physical engine or any model."""
import math
import pytest

from research.REBUILD192 import s_entropy as audit


@pytest.fixture(scope="module")
def p():
    out = audit.BASE/"s_entropy_a"
    if not out.exists():
        audit.build(out)
    with audit.single_core():
        yield audit.Probe(out)


def test_counter_and_known_answers(p):
    p.known()
    assert audit.separation(p) == 4224
    addr = (2**63, 1, 21, 39)
    assert p.block(*addr)[1] != p.block(*addr, key=audit.SEED+1)[1]
    for bad in ((3, 2, 0, 0), (3, -1, 0, 0), (3, 0, 22, 0), (3, 0, 0, 65536)):
        assert p.noise(*bad)["status"] == 1


def test_old_relative_bias():
    assert audit.old_grid(36)["ratio"] < .99
    assert audit.old_grid(40)["ratio"] < 1e-7
    assert audit.old_grid(41)["wins"] == 0
    assert audit.old_grid(41)["ideal"] > 0


def test_synthetic_tail_and_exhaustion(p):
    cases = audit.tails(p)
    assert len(cases) == 28 and max(q["value"] for q in cases) > 2800
    assert min(q["value"] for q in cases) < -7
    for word in (0, audit.MASK):
        assert p.noise(words=[word], limit=1)["status"] == 2
    assert p.noise(words=[0, 1, 0], limit=2)["reads"] == 3
    assert p.noise(words=[1], limit=1)["status"] == 4  # missing significand continuation
    assert p.noise(words=[], limit=0)["status"] == 1


def test_permutation_replay_and_stream_packing(p):
    nodes = [0, 12, 38]
    for r in range(120):
        y = []
        for j in nodes:
            addr = (r, 1, 12, j)
            a, b, c, d = p.block(*addr)[1]
            w = [(a<<32)+b, (c<<32)+d]
            assert p.noise(*addr) == p.noise(words=w)
            y.append(p.noise(*addr)["value"])
        status, chosen, _ = p.pick(nodes, [1e300]*3, r, 1)
        assert status == 0 and chosen == nodes[y.index(max(y))]
        assert p.pick(nodes[::-1], [0.]*3, r, 1)[1] == chosen
    assert sum(p.frequency()["counts_row_major"]) == 200000


def test_whole_decision_failure_and_ties(p):
    assert p.pick([7], [0.]) == (0, 7, 0)
    for nodes, x in (([1, 1], [0., 0.]), ([1, 2], [math.nan, 0.]), ([], [])):
        assert p.pick(nodes, x)[:2] == (1, -1)
    assert p.pick([2, 3], [45., 0.], limit=1)[:2] == (3, -1)
    assert p.pick([2, 3], [45., 0.], limit=2)[0] == 0
    ties = 0
    for r in range(64):
        x = [-p.noise(r, 0, 12, j)["value"] for j in (2, 3)]
        a = p.pick([2, 3], x, r)
        b = p.pick([3, 2], x[::-1], r)
        assert a == b
        if a[2]:
            ties += 1
            expected = max((2, 3), key=lambda j: p.block(r, 0, 12, j, 1)[1])
            assert a[1] == expected
    assert ties > 0
