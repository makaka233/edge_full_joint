"""Memory-only checks. No model loading, native library or physical execution."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from training import hold192_draft as h


IX = h.SYSTEMS[0]
SEED = h.key('audit', IX, 'eval')
N = h.STEP*h.STEPS
END = N*900 + 10


def action(t):
    j = int(0 < t < 24)
    return h.Action(np.eye(2, dtype=np.uint8)[[j]], np.array([j, 2]), np.array([-.5, 0.]),
                    np.array([[float(t)]]), np.zeros(2),
                    h.key('audit', IX, ('actor', SEED, 0, t)), 0.,
                    np.ones((1, 1)), np.zeros(1, dtype=np.int64))


class Ledger:
    """Read a hand-written pending-request ledger in chunks, with no queue engine."""
    def __init__(self):
        self.t = 0
        self.previous = np.zeros((1, 2), dtype=np.uint8)
        self.cached = self.previous.copy()
        self.pins = self.previous.copy()
        self.residual = np.zeros((2, 2))
        self.management = (np.array([10.]), np.ones(2))
        self.out = np.zeros((N, 24))
        self.history = np.zeros((N, 1, 1), dtype=np.int32)
        self.caps = np.arange(1., 2*N+1).reshape(N, 2)
        self.exposure, self.pulls = [], []
        self.digest = np.zeros(1, dtype=np.uint64)
        self.hist = np.array([1], dtype=np.uint64)
        self.resources_sum = np.zeros((2, 8))
        self.pairs_sum = np.zeros((1, 2, 4))
        self.out[0, 0] = 1
        self.out[:, 3] = 900
        self.out[-1, 3] += 10
        self.out[:, [4, 23]] = 1
        self.out[:, 18] = np.arange(1, N+1)*900
        self.out[:, 19] = self.out[:, 18]
        self.out[:, 21] = self.out[:, 3].cumsum()
        self.out[-1, [1, 2, 8, 19, 20, 22, 23]] = [1, END, END, END, END, END, 0]

    def advance(self, x):
        self.t += h.STEP
        self.history[0, 0, 0] = 1
        self.previous = x.copy()
        self.pins[0, 0] = self.t < N
        self.digest[0] = 111
        missing = int((x > self.cached).sum())
        self.cached |= x
        self.pulls.append([float(missing), missing*10.])
        self.exposure.append([7200. + 10*(self.t == N), 0., 0.])
        self.last = self.resources_sum, self.pairs_sum, self.out[self.t-h.STEP:self.t]

    def summary(self):
        return dict(requests=1, total=float(END), delay=float(END), hash=111,
                    elapsed_physical=float(END))


def controls():
    rows, data = {}, {}
    first = action(0)
    for name in h.PERIODS:
        calls = []

        def infer(w, t):
            assert w.t == t*h.STEP and w.history.sum() == 1
            calls.append(t)
            return action(t)

        rows[name], data[name] = h.simulate(Ledger(), first, name, infer)
        assert tuple(calls) == h.schedule(name)[1:]
    cols = 'history x frames hist pulls resources pairs exposure paths logp count rates load measured offered market indices'
    tape = {k: data['every'][k].copy() for k in cols.split()}
    tape['pulls'] = list(tape['pulls'])  # ensemble192.run leaves this field as a list.
    ref = SimpleNamespace(tape=tape, row=dict(index=IX, **Ledger().summary()))
    return rows, data, ref, SimpleNamespace(seed=SEED), Ledger().caps


def test_clock_and_no_hold_draws():
    assert h.schedule('every') == tuple(range(36))
    assert h.schedule('h24') == (0, 12, 24)
    assert h.schedule('h48') == (0, 24)
    assert h.schedule('keep') == (0,)
    rows, data, ref, opts, caps = controls()
    assert h.verify(rows, data, ref, opts, caps)['h6_arrays_sha256'] == h.digest(ref.tape)
    assert [r['calls'] for r in rows.values()] == [36, 3, 2, 1]
    assert rows['h24']['changes'] == 2
    assert rows['h48']['changes'] == 0  # a new call need not change placement
    assert data['h24']['pins'][13, 0, 0] and data['h24']['x'][12, 0, 1]


def test_inflight_and_terminal_drain():
    rows, data, *_ = controls()
    pts = rows['keep']['points']
    for t in ('2', '12', '24'):
        assert pts[t]['area_s'] == pts[t]['pending_area_s'] == int(t)*7200
        assert pts[t]['finished'] == 0 and pts[t]['boundary'] == pts[t]['after'] == 1
        assert not pts[t]['settled']
    assert pts['36']['area_s'] == pts['36']['finished_s'] == END
    assert pts['36']['boundary'] == 1 and pts['36']['after'] == 0 and pts['36']['settled']
    data['keep']['frames'][-1, 3] -= 10
    with pytest.raises(AssertionError):
        h.checkpoints(data['keep'], rows['keep'])


@pytest.mark.parametrize('field,arm', [('arrival_digest', 'keep'), ('actor_keys', 'h48'),
                                       ('frames', 'every'), ('residual', 'h24'),
                                       ('history', 'keep'), ('offered', 'every')])
def test_drift_caught(field, arm):
    args = controls()
    args[1][arm][field].flat[0] += 1
    with pytest.raises(ArithmeticError):
        h.verify(*args)


def test_held_path_and_cold_charge_rejected():
    z = controls()[1]['keep']
    z['pulls'][3, 0] = 1
    with pytest.raises(ArithmeticError):
        h.check_paths(z, 'keep')
    z['pulls'][3, 0] = 0
    z['paths'][0] = 1
    with pytest.raises(AssertionError):
        h.check_paths(z, 'keep')


def test_hash_round_trip_and_sensitivity_in_memory():
    data = controls()[1]['h24']
    buf = BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as z:
        assert h.digest(z) == h.digest(data)
    a = np.arange(4.)
    assert len({h.digest({'x': v}) for v in [a, a.reshape(2, 2), a[::-1], a.astype('f')]}) == 4


def test_weighted_pairs_keep_failures_and_require_all_cases():
    from copy import deepcopy
    rows = controls()[0]
    panel = [dict(index=i, arms=deepcopy(rows)) for i in h.SYSTEMS]
    for r in panel[0]['arms'].values():
        r['points']['36']['arrivals'] = 3
    panel[0]['arms']['keep']['points']['36'].update(area_s=END+20, max_boundary=12000)
    panel[0]['arms']['keep']['total'] += 20
    result = h.report(panel)['36']
    assert result['arms']['keep']['severe'] == 1
    paired = result['pairs']['keep_minus_every']
    assert paired['delta_per_arrival_s'] == 2 and paired['new_severe'] == 1
    assert paired['ties'] == 7 and paired['wins'] == 0
    with pytest.raises(ArithmeticError):
        h.report(panel[:-1])
