"""Pure arithmetic for REBUILD192 CLOCKSCORE. No engine, fitting, sampling or I/O."""
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ClockArm:
    """Input layout of s_clock.execute plus its final SScore report and provenance."""
    arrays: Mapping
    visits: Sequence[Mapping]
    row: Mapping
    s_report: Mapping
    external_id: str
    policy_id: str
    s_key: int
    s_arm: int


@dataclass(frozen=True)
class PairScores:
    """Positive area gradients in [T,D,S] order. Intervals index cost, not actions."""
    requests: int                   # distinct external requests in either arm
    area: float                     # mean of the two complete areas
    raw: np.ndarray                 # average, no cross-arm baseline
    paired: np.ndarray              # opposite-arm opportunity baseline
    raw_intervals: np.ndarray
    paired_intervals: np.ndarray


def _require(ok, name):
    if not ok:
        raise ValueError(name)


def _field(mapping, name):
    _require(isinstance(mapping, Mapping) and name in mapping, 'missing '+name)
    return mapping[name]


def _key(value):
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
             and 0 <= int(value) < 2**64, 'unsigned integer identifier')
    return int(value)


def _numeric(mapping, name, shape, kinds='iuf'):
    a = np.asarray(_field(mapping, name))
    _require(a.dtype.kind in kinds and a.ndim == len(shape)
             and all(q is None or q == p for q, p in zip(shape, a.shape, strict=True))
             and np.isfinite(a).all(), 'shape, type or finiteness of '+name)
    return a


def _same(left, right, name):
    _require(np.array_equal(left, right), name)


def _cost(left, right):
    _require(np.allclose(left, right, rtol=2.e-8, atol=1.e-7), 'area conservation')


def _delta(a):
    return np.diff(a, axis=0, prepend=np.zeros_like(a[:1]))


def _deployment(arm, widths):
    """Scatter whole paths by opportunity, never zip the two paths or pad missing draws."""
    z = arm.arrays
    trigger = _numeric(z, 'trigger', (None,), 'i')
    k = len(trigger)
    _require(k and trigger[0] == -1 and np.isin(trigger[1:], (0, 1)).all(), 'trigger')
    x = _numeric(z, 'x', (k, None, None), 'biu')
    _require(x.size and np.isin(x, (0, 1)).all() and x.any(2).all(), 'deployment')
    dt, dd, _ = widths
    scores = np.zeros((k, dt+dd))
    seeds = set()
    expected = []
    for t, fire in enumerate(trigger):
        if t:
            expected.append(('T', t))
        if fire:
            expected.append(('D', t))
        else:
            _same(x[t], x[t-1], 'changed action on hold')
    _require(isinstance(arm.visits, Sequence) and len(arm.visits) == len(expected),
             'missing or extra path')
    for (kind, t), mark in zip(expected, arm.visits, strict=True):
        _require(_field(mark, 'kind') == kind and _key(_field(mark, 'step')) == t, 'path clock')
        seed = _key(_field(mark, 'seed'))
        _require(seed not in seeds, 'reused T/D stream')
        seeds.add(seed)
        is_t = kind == 'T'
        size = 2 if is_t else x[t].size + 1
        length = 1 if is_t else 1 + int(x[t].sum())
        ids = _numeric(mark, 'ids', (length,), 'iu')
        _require((ids >= 0).all() and (ids < size).all(), 'action bounds')
        lp = _numeric(mark, 'lp', (length,))
        masks = _numeric(mark, 'masks', (length, (size+7)//8), 'u')
        _require(masks.dtype == np.uint8, 'packed masks')
        bits = np.unpackbits(masks, axis=1)
        _require(not bits[:, size:].any() and bits[np.arange(length), ids].all(), 'masked choice')
        forced = bits.sum(1) == 1
        path = _numeric(mark, 'scores', (length, dt if is_t else dd))
        _require((lp <= 1.e-12).all() and not lp[forced].any()
                 and not path[forced].any(), 'forced score or probability')
        if is_t:
            _require(ids[0] == trigger[t] and bits[0, :2].all(), 'T action')
            scores[t, :dt] = path[0]
        else:
            _require(ids[-1] == size-1, 'missing STOP')
            _same(np.sort(ids[:-1]), np.flatnonzero(x[t]), 'D matrix and path')
            scores[t, dt:] = path.sum(0, dtype=np.float64)
    return scores.cumsum(0), seeds


def _stream(arm, k, ds):
    """Read non-mutating boundary snapshots. Last one must cover natural drain."""
    z, row, final = arm.arrays, arm.row, arm.s_report
    f = _numeric(z, 'frame', (k*8, 24)).astype(float, copy=False)
    history = _numeric(z, 'history', (k*8, None, None), 'iu')
    st = _numeric(z, 'state', (k, 4+2*ds)).astype(float, copy=False)
    counts = _numeric(z, 'counts', (k, None), 'iu')
    _require(counts.shape[1] >= 6 and (history >= 0).all(), 'S inventory')
    inventory = f[:, [0, 1, 4, 6, 7, 23]]
    _require((inventory >= 0).all() and (inventory < 2**53).all()
             and (inventory == np.floor(inventory)).all()
             and (f[:, 7] <= f[:, 6]).all(), 'frame inventory')
    _same(history.sum((1, 2)), f[:, 0], 'arrivals')
    _same((f[:, 0]-f[:, 1]).cumsum(), f[:, 23], 'open requests')
    _same(f[:-1, 4], f[:-1, 23], 'early drain')
    _same(f[:, 18], 900.*np.arange(1, len(f)+1), 'frame time')
    _same(f[:-1, 19], f[:-1, 18], 'early time extension')
    _require(f[-1, 23] == 0 and f[-1, 19] >= f[-1, 18]
             and f[-1, 19] == _field(row, 'elapsed_physical')
             and f[-1, 4] <= f[-1, 1], 'incomplete settlement')
    _require((f[:, 2:4] >= 0).all() and (np.diff(f[:, 21]) >= 0).all(), 'negative cost')
    _cost(f[:, 3].cumsum(), f[:, 21])
    _cost(f[:, 2].cumsum(), f[:, 20])
    _cost(f[-1, 20:23], _field(row, 'total'))
    end = f[7::8]
    _same(st[:, :3], end[:, [19, 21, 20]], 'S timestamps or cumulative area')
    totals = f[:, [0, 1, 6, 7]].cumsum(0)[7::8]
    _same(counts[:, 0], np.arange(8, 8*k+1, 8), 'S frame clock')
    _same(counts[:, [1, 2, 4, 5]], totals, 'S event inventory')
    _same(counts[:, 3], end[:, 23], 'S live requests')
    n, done, events, free = totals[-1]
    _require(n == done == _field(row, 'requests') and 0 < n <= events
             and events == _field(row, 'decisions') == _field(final, 'events')
             and free == _field(row, 'free') == _field(final, 'free'), 'terminal inventory')
    drain = _field(final, 'drain_events')
    choices = _field(final, 'drain_free')
    _require(0 <= choices <= drain <= f[-1, 6] and int(drain) == drain and int(choices) == choices
             and choices <= f[-1, 7] and drain-choices <= f[-1, 6]-f[-1, 7]
             and (not drain or f[-1, 4] > 0), 'S drain inventory')
    _require(st[-1, 1] == _field(final, 'final_area') and st[-1, 3] == _field(final, 'sum_logp')
             and (_delta(st[:, 3]) <= 1.e-12).all(), 'S report')
    prefix, integral = st[:, 4:4+ds], st[:, 4+ds:]
    _same(prefix[-1], _numeric(final, 'score', (ds,)), 'terminal S score')
    _same(integral[-1], _numeric(final, 'gradient', (ds,)), 'terminal S integral')
    inc = _delta(st[:, 1])
    forced = _delta(totals[:, 3]) == 0
    _require(not _delta(prefix)[forced].any() and not _delta(st[:, 3])[forced].any(),
             'S change without a free decision')
    # Without any new scores, old scores continue to earn the interval's area.
    drift = _delta(integral) - prefix*inc[:, None]
    scale = 1.+np.abs(integral)+np.abs(prefix*st[:, 1:2])
    _require((np.abs(drift[forced]) <= 1.e-9*scale[forced]).all(), 'S drift on forced step')
    return inc, prefix, _delta(integral), history, int(n)


def score_pair(left: ClockArm, right: ClockArm, widths=(3, 5, 64)) -> PairScores:
    """Return unnormalised cost-gradient samples for one pair of independent action streams.

    Independent randomness conditional on the shared external tape is a caller
    contract. Distinct stream addresses are necessary but cannot prove it.
    S uses its native event integral. The cross-arm baseline starts at the
    physical opportunity containing each event, including final settlement.
    """
    _require(len(widths) == 3 and all(_key(v) > 0 for v in widths), 'T/D/S widths')
    widths = tuple(map(int, widths))
    for tag in ('external_id', 'policy_id'):
        value = getattr(left, tag)
        _require(isinstance(value, str) and value.strip() and value == getattr(right, tag), tag)
    _same(_key(_field(left.row, 'hash')), _key(_field(right.row, 'hash')), 'arrival digest')
    streams = [(_key(a.s_key), _key(a.s_arm)) for a in (left, right)]
    _require(streams[0] != streams[1] and all(side in (0, 1) for _, side in streams),
             'shared or invalid S stream')
    ta, a_seeds = _deployment(left, widths)
    tb, b_seeds = _deployment(right, widths)
    _require(ta.shape == tb.shape and left.arrays['x'].shape == right.arrays['x'].shape,
             'opportunity horizon or estate')
    _require(not a_seeds.intersection(b_seeds) and
             not (a_seeds | b_seeds).intersection(key for key, _ in streams), 'shared T/D stream')
    a, sa, ia, ha, n = _stream(left, len(ta), widths[2])
    b, sb, ib, hb, m = _stream(right, len(tb), widths[2])
    _require(n == m, 'request count')
    _same(ha, hb, 'external history')
    a, b = a[:, None], b[:, None]
    # Each row is charged once. The opposite baseline is constant inside
    # an opportunity for all scores of the other arm, not an event replay.
    raw = .5*np.hstack((a*ta+b*tb, ia+ib))
    paired = .5*np.hstack(((a-b)*(ta-tb), ia+ib-b*sa-a*sb))
    g, p = raw.sum(0), paired.sum(0)
    _require(np.isfinite(g).all() and np.isfinite(p).all(), 'nonfinite gradient')
    return PairScores(n, float(.5*(a.sum()+b.sum())), g, p, raw, paired)
