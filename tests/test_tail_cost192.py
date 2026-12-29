"""Small in-memory ledgers, without importing any model or physical engine."""
import io
import math

import numpy as np
import pytest

from research.REBUILD192 import tail_cost as tc


def histogram(samples):
    h = np.zeros(tc.BINS, dtype=np.uint64)
    for x in samples:
        h[max(0, math.floor((math.log2(max(x, 1.e-12))+24)*512))] += 1
    return h


def test_strict_tail_intervals_and_zero():
    samples = [1.e-12, 1., 7199.999, 7200., 7200.001, 8200., 86400., 86400.001, 172800.]
    h = histogram(samples)
    result = tc.tail_bounds(h, len(samples), sum(samples), max(samples))
    for q in tc.THRESHOLDS:
        tail = [x for x in samples if x > q]
        bounds = result[str(q)]
        for k, value in [('requests', len(tail)), ('area_s', sum(tail))]:
            lo, hi = bounds[k]
            assert 0 < lo <= value <= hi
    assert tc.tail_bounds(histogram([7200.]), 1, 7200., 7200.)['7200']['requests'] == [0, 0]
    with pytest.raises(ValueError):
        tc.tail_bounds(h, len(samples)-1, sum(samples), max(samples))
    with pytest.raises(ValueError):
        tc.tail_bounds(h, len(samples), 1., max(samples))
    h[-1] += 1
    with pytest.raises(ValueError):
        tc.tail_bounds(h, len(samples)+1, sum(samples), max(samples))


def test_settlement_interval_preserves_last_arrival_frame():
    assert tc.drain_bounds(15000., 3600., 2) == [0., 7200.]
    lo, hi = tc.drain_bounds(15000., 3600., 2, 6000., 3)
    assert 3299.99 <= lo <= 3300. and 6000. <= hi < 6000.01
    assert tc.drain_bounds(300., 0., 0, 100., 1) == [0., 0.]
    with pytest.raises(ValueError):
        tc.drain_bounds(16000., 3600., 1, 9000., 1)


class InMemory:
    def __init__(self, content):
        self.content = content

    def __truediv__(self, name):
        self.name = name
        return self

    def read_bytes(self):
        return self.content

    def is_file(self):
        return self.content is not None


def episode(total=9000., n=2):
    return dict(update=1, index=5, total=total, requests=n, delay=total/n, maximum=total-1,
                raw_return=-total/n, reward=-total/(n+total), arm=0, steps=12,
                hash=42, drain=1, peak=2, backlog=1, elapsed_physical=90400.)


def test_scan_ledger_and_groups():
    f = np.zeros((96, 24))
    f[:, 18] = np.arange(1, 97)*900
    f[-1, [0, 1, 3, 4, 5, 17, 19, 20, 21]] = [0, 1, 4200., 1, 1, 8999., 90400., 9000., 9000.]
    f[80, [0, 1, 3, 4, 5, 17]] = [2, 1, 4800., 1, 2, 1.]
    f[81:-1, 4:6] = 1
    buffer = io.BytesIO()
    np.savez_compressed(buffer, frames=f, hist=histogram([8999., 1.]))
    run, e = InMemory(buffer.getvalue()), episode()
    row = tc.scan_episode(run, e, False)
    assert row['sha256'] == tc.digest(run.read_bytes())
    assert row['tails']['7200']['requests'] == [1, 1]
    assert row['drain_area_s'][0] <= 4000 <= row['drain_area_s'][1]
    assert row == tc.scan_episode(run, e, True)
    summary = tc.episode_summary([row, dict(row, peak_boundary=10001)])
    assert summary['tails']['7200']['request_share'] == [.5, .5]
    assert summary['groups']['severe']['raw_share'] == .5
    assert summary['groups']['other']['display_share'] == .5
    assert summary['groups']['long_drain']['area_share'] == 1.
    assert summary['severe_open_share'][0] < .5 < summary['severe_open_share'][1]
    with pytest.raises(ValueError):
        tc.scan_episode(InMemory(None), e, False)
    with pytest.raises(ValueError):
        tc.scan_episode(run, dict(e, reward=1.), False)
    with pytest.raises(ValueError):
        tc.scan_episode(run, dict(e, elapsed_physical=90500.), False)


def test_pair_strata_and_contrast_reversal():
    rows = []
    for j, (a, b, severe) in enumerate([(1000., 40000., 2), (1., 1.1, 0), (12., 20., 1)]):
        n = 100000
        x = dict(episode(a*n, n), backlog=21000 if severe else 1)
        y = dict(episode(b*n, n), backlog=11000 if severe == 2 else 1, arm=1)
        p = dict(norm=a, severe=[bool(severe)]+[False]*11, source_area_gap=[(a-b)*n]+[0.]*11)
        g = dict(severe=bool(severe), norm=a, total=(a+b)*n, requests=n*2,
                 index=5, source_pair=j, delta2_projection=1.)
        rows.append(tc.pair_record(x, y, p, g))
        with pytest.raises(ValueError):
            tc.pair_record(x, dict(y, hash=2), p, g)
        with pytest.raises(ValueError):
            tc.pair_record(x, y, dict(p, source_area_gap=[0.]*12), g)
    groups = tc.pair_summary(rows)['by_severe_arms']
    assert [v['count'] for v in groups.values()] == [1, 1, 1]
    assert groups['2']['shares']['norm2'] > .99
    assert groups['2']['shares']['abs_display_gap'] < .1
    assert groups['2']['shares']['delta2_projection'] == pytest.approx(1/3)
    assert tc.strength_reversals(rows[:2])['indices'] == [1]
    with pytest.raises(ValueError):
        tc.strength_reversals(rows)
    assert tc.ratio(0, 0) is None


def test_matched_rankings_even_equal_requests_can_flip():
    rows = [dict(system=i, hash=i, update=u, requests=5, area_s=5*d, reward=-d/(1+d),
                 peak_boundary=0) for u, costs in [(1, [1., 1.]), (2, [.01, 5.])]
            for i, d in enumerate(costs)]
    result = tc.ranking(rows)
    delta = result['comparisons'][0]
    assert delta['delta']['delay_s'] > 0
    assert delta['reversed'] == dict(mean_display=True, weighted_display=True,
                                     display_after_pooling=False)
    with pytest.raises(ValueError):
        tc.ranking(rows[:-1])
    with pytest.raises(ValueError):
        tc.ranking(rows+[rows[0]])
    with pytest.raises(ValueError):
        tc.ranking(rows[:-1]+[dict(rows[-1], requests=4)])
