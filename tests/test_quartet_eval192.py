"""Synthetic H10 development evidence. No training, live archives or filesystem fixtures."""
import io
import json

import pytest

from research.REBUILD192 import quartet_eval as qe
import numpy as np


def rows(k, delay, peak=0, drain=0):
    size, steps, _ = qe.GRIDS[k]
    def field(x, i):
        return x[i] if isinstance(x, list) else x
    result = []
    for j in range(size):
        n, d, p, t = (10000 if j == 0 else 10), field(delay, j), field(peak, j), field(drain, j)
        result.append(dict(index=k+j, requests=n, steps=steps, nodes=25, hash=32+j, seed=41,
            history_sha='hx', opening_sha='ox', paths_sha='px', lp_sha='lx',
            delay=d, total=d*n, backlog=p, drain_s=t, maximum=d, severe=int(p > 10000),
            stable=p <= 10000 and t <= 900))
    return result


def test_unique_panel_and_point_counts():
    for u, count in [(48, 3), (512, 14), (1000, 25), (1536, 36)]:
        for src in (qe.EXT, qe.H10):
            jobs = qe.registration(src, u)
            assert len(jobs) == count
            assert len({(j['first'], i) for j in jobs for i in j['at']}) == sum(len(j['at']) for j in jobs)
    with pytest.raises(ValueError):
        qe.registration(qe.H10, 384)


def test_system_bootstrap_separate_from_request_weighting():
    k = qe.LONG
    base, trial = rows(k, 1.), rows(k, [.1, *[1.1]*7])
    a = qe.compare(k, 512, base, trial)['all']
    assert a['systems'] == 8 and a['wins'] == 1 and a['requests'] == 10070
    assert a['gain']['weighted'] > .88 and a['gain']['median'] < 0
    assert not a['criteria']['majority'] and not a['supported']
    assert a['paired_95']['weighted'][0] < 0
    take = np.random.default_rng(192941).integers(8, size=(4000, 8))
    cost = lambda r: np.array([x['total'] for x in r])[take].sum(1)
    np.testing.assert_allclose(a['paired_95']['weighted'],
        np.quantile(1-cost(trial)/cost(base), [.025, .975]))


def test_common_stability_needs_half_and_includes_boundaries():
    k = qe.LONG
    ref = rows(k, 1, peak=[10000]*4+[10001]*4)
    trial = rows(k, .90, drain=900)
    info = qe.compare(k, 1000, ref, trial)
    assert info['paired_gate'] and info['both_stable']['systems'] == 4
    changed = rows(k, .89, drain=[900, 901]+[0]*6)
    info = qe.compare(k, 1000, ref, changed)
    assert info['both_stable']['systems'] == 3 and info['both_stable']['supported'] is None
    assert info['new_long'] == [k+1] and not info['all']['criteria']['long_nonincrease']
    info = qe.compare(k, 1000, rows(k, 1, peak=10001), trial)
    assert info['both_stable']['systems'] == 0 and info['paired_gate'] is None


@pytest.mark.parametrize('key', ['seed', 'hash', 'requests', 'index', 'history_sha', 'opening_sha'])
def test_reject_misaligned_sources(key):
    base, trial = rows(qe.LONG, 1), rows(qe.LONG, .8)
    trial[-1][key] = 'different'
    with pytest.raises(ValueError):
        qe.compare(qe.LONG, 48, base, trial)


def test_failure_ledger_preserves_repeated_arms_and_full_cost():
    data = [dict(index=3, backlog=10000, elapsed_physical=87300, total=1., requests=100)
            for _ in range(4)]
    data[1].update(backlog=10002, total=100.)
    data[2].update(elapsed_physical=87300.1, total=1000.)
    agg = qe.fit_interval(data, 1, 1)
    assert (agg['systems'], agg['episodes'], agg['severe'], agg['long']) == (1, 4, 1, 1)
    assert agg['failed_systems'] == 1 and agg['failed_area_fraction'] == pytest.approx(1100/1102)
    assert agg['weighted_s'] == 1102/400 and agg['negative_area_s'] == -1102
    assert qe.fit_interval(data, 2, 3) is None


def test_shared_training_first_system_and_real_logged_clock(monkeypatch):
    def raw(records):
        return b''.join((json.dumps(r)+'\n').encode() for r in records)+b'{'
    data = {}
    class File:
        def __truediv__(self, name):
            self.name = name
            return self
        def is_file(self):
            return True
        def open(self, mode):
            return io.BytesIO(data[self.name])
    monkeypatch.setattr(qe, 'folder', lambda _: File())
    for src in (qe.H10, qe.EXT):
        four = src == qe.H10
        pairs = [dict(arms=p, max_error=0.) for p in qe.qp.PAIRS]
        data['updates.jsonl'] = raw([dict(delta=0. if four else .02,
            changed=0 if four else 1, direction_norm=0. if four else .5, update=1,
            pair=pairs if four else pairs[:2])])
        records = []
        for i in range(4):
            estate = 0 if four else i//2
            key = f"192-v1/fit/1931001/{('estate', 1, estate)}".encode()
            records.append(dict(index=int.from_bytes(bytes.fromhex(qe.digest(key))[:8], 'little'),
                split='fit', steps=12, hash=92+estate, update=1, observations=0, requests=5,
                source_count=1, nodes=25, integration_error=0., delay=.2, total=1., backlog=0,
                elapsed_physical=86400., seed=1931001, arm=i if four else i%2))
        data['episodes.jsonl'] = raw(records)
        fit, ids = qe.training(src, 48)
        assert fit['updates'] == 1 and fit['actual'] == [0, int(not four)]
        assert fit['unique_source_requests'] == (5 if four else 10)
        assert fit['cumulative']['requests_executed'] == 20 and ids[0][0] == 12199432449672116418


def test_probability_bounds_and_history_keys(monkeypatch):
    r = dict(rows(qe.LONG, 1)[0], steps=1, max_logit_spread=2., forced=1, exp_underflow=0,
             observations=1, copies=22., elapsed_physical=7200., integration_error=1.e-10,
             p95=1, p99=1, p999=1)
    f = np.zeros((8, 24))
    f[:, 19] = np.arange(1, 9)*900
    d = dict(logp=np.r_[np.full(22, -2.), 0.], paths=np.r_[np.arange(22), 550],
             hist=np.array([r['requests']]), count=np.array([23]), frames=f, rates=np.ones((1, 32, 8)),
             indices=np.array([0]), market=np.full((1, 8), 32.))
    def memory(*args, **kwargs):
        stream = io.BytesIO()
        np.savez(stream, **d)
        stream.seek(0)
        return load(stream, allow_pickle=False)
    load = np.load
    monkeypatch.setattr(np, 'load', memory)
    external = [r['hash'], r['requests'], 'h', 'o']
    assert qe.measure(r, None, external)[0]['min_logp'] == -2
    for val in (-100., .1, np.nan):
        d['logp'][0] = val
        with pytest.raises(ValueError):
            qe.measure(r, None, external)
    d['logp'][0] = -2
    d['indices'][0] = 1
    with pytest.raises(ValueError):
        qe.measure(r, None, external)


def test_receipt_tamper_and_absent_extension_receipt():
    original = dict(files={'archive': 'sha'}, seconds=10.)
    qe.verify_receipt(original, None, qe.EXT)
    with pytest.raises(ValueError):
        qe.verify_receipt(original, None, qe.H10)
    event = dict(original, event='finished')
    qe.verify_receipt(original, event, qe.H10)
    with pytest.raises(ValueError):
        qe.verify_receipt(original, dict(event, files={}), qe.H10)


def fixture(n):
    points = {src: {k: {} for k in qe.GRIDS} for src in (qe.EXT, qe.H10)}
    for src, panels in points.items():
        for k, (_, _, grid) in qe.GRIDS.items():
            for u in grid:
                if u <= n:
                    x = rows(k, 1. if src == qe.EXT or u < 512 else .8)
                    panels[k][u] = dict(rows=x, stats=qe.summarize(x))
    fits = {src: dict(actual=list(range(n+1)), updates=n, failures=[]) for src in points}
    receipts = {src: dict(plan_sha='a', pending=[], closed={'count': 36}) for src in points}
    return points, fits, receipts


def test_no_acceptance_when_pending_or_endpoint_not_terminal(monkeypatch):
    monkeypatch.setattr(qe, 'DRAWS', 25)
    points, fits, receipts = fixture(48)
    r = qe.decision(48, points, fits, receipts)
    assert r['status'] == 'interim_only' and r['criteria'] is None
    assert r['distinct_paired_systems'] == 32 and r['paired_system_checkpoints'] == 104
    del points[qe.EXT][qe.LONG][48]
    r = qe.decision(48, points, fits, receipts)
    assert r['status'] == 'incomplete' and r['endpoint_conditions'] is None
    assert r['missing'] == [(qe.LONG, 48)] and r['formal_acceptance'] is None
    json.dumps(r, allow_nan=False)


def test_retained_endpoint_gain_does_not_override_early_plateau_or_recent_failure(monkeypatch):
    monkeypatch.setattr(qe, 'DRAWS', 20)
    points, fits, receipts = fixture(1536)
    fits[qe.H10]['failures'] = [dict(update=1153)]
    r = qe.decision(1536, points, fits, receipts)
    assert r['trend']['anchor'] == 48 and r['trend']['retained']
    assert r['criteria']['endpoint'] and not r['criteria']['timing']
    assert not r['criteria']['last_384_batches_fit'] and r['status'] == 'not_established'
    assert r['distinct_paired_systems'] == 32 and r['paired_system_checkpoints'] == 512
    json.dumps(r, allow_nan=False)


def test_regression_episodes_separated_by_a_nonhit(monkeypatch):
    monkeypatch.setattr(qe, 'DRAWS', 25)
    points, fits, _ = fixture(1000)
    trial = points[qe.H10]
    k = qe.DAYS[0]
    for u, d in [(96, 1.2), (160, 1.4), (256, 1.2), (384, 1.4)]:
        x = rows(k, d)
        trial[k][u] = dict(rows=x, stats=qe.summarize(x))
    trend = qe.timeline(trial, fits[qe.H10]['actual'], False)
    assert trend['repeated'] == [k] and trend['retained'] is None
    assert trend['by_panel'][k]['regressions'] == [[[48, 96], [96, 160]], [[256, 384]]]
