"""Static certificates only. No request generation or simulator execution."""
from fractions import Fraction
from itertools import product

import pytest

from simulation import city_bound


def test_relaxation_keeps_every_feasible_small_packing():
    # The fastest servers differ in both RAM and SSD. Check real placements
    # independently of the pooled-capacity and large-item inequalities.
    q = Fraction
    caps = [(q('3.5'), q('7.5')), (q('3.4'), q('7.6'))]
    items = [(i, (q(r), q(s)), q(cu)) for i, (r, s, cu) in enumerate([
        ('2', '6', 10), ('2', '5', 8), ('2', '5', 6),
        ('0.5', '1', 3), ('1', '2', 5), ('1', '8', 100)])]
    upper, detail = city_bound._pack(items, caps)
    best = 0
    for hosts in product((-1, 0, 1), repeat=len(items)):
        if all(sum(item[1][axis] for item, h in zip(items, hosts) if h == i) <= cap[axis]
               for i, cap in enumerate(caps) for axis in (0, 1)):
            best = max(best, sum(item[2] for item, h in zip(items, hosts) if h != -1))
    assert upper >= best > 0
    assert 5 not in detail['selected']
    assert len(set(detail['selected']) & {0, 1, 2}) <= 2


def test_split_whole_and_timeout_bound(monkeypatch):
    # One fast host fits only the heavy stage. One slow host fits the chain.
    monkeypatch.setattr(city_bound, 'CITY', {'node_types': ['C', 'B']})
    monkeypatch.setattr(city_bound, 'ENVIRONMENT',
                        dict(cpu=[10, 2], ram_node=[1, 3], ssd_node=[2, 5], ap_mbps=10))
    monkeypatch.setattr(city_bound, 'SERVICES',
                        dict(services=[[0, 1]]+[[2]]*9, work=[1, 4, 1], input=[1, 1, 1],
                             ram_stage=[1, 1, 1], ssd_stage=[2, 2, 2]))
    counts = [1000] + [0]*9
    exact = city_bound.static_bound(counts, 0)
    assert exact['whole_ms'] == 2600
    assert exact['split_ms'] == 1000
    relaxed = city_bound.static_bound(counts, .001)
    assert relaxed['timeout_allowance'] == 1
    assert relaxed['split_ms'] == pytest.approx((1000000-2600)/999)
