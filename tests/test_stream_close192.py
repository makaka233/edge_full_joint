"""No shared library, world construction, simulator or model execution."""
from types import SimpleNamespace

import numpy as np
import pytest

from research.REBUILD192 import stream_close as p


def test_native_close_and_report_provenance():
    meta = p.sc.proof.ref.METRICS
    wire = np.arange(len(meta)+128, dtype=float)
    names = {'noise_span': 'legacy_span', 'outside_noise_span': 'outside_legacy_span'}
    stats = {names.get(k, k): wire[i] for i, k in enumerate(meta)}
    stats.update(score=wire[-128:-64].copy(), gradient=wire[-64:].copy())
    decoded = p.decode(wire, stats)
    wire[-1] += 1
    assert decoded['gradient'][-1] == wire[-1]-1
    with pytest.raises(ArithmeticError):
        p.decode(wire, stats)
    with pytest.raises(ArithmeticError):
        p.decode(wire[:-1], stats)
    stats = dict(events=54, free=33, drain_events=8, drain_free=4)
    raw = np.array([999, 2**64-1, 1, 20, 20, 54, 33, 8, 4, 1, 1], np.uint64)
    assert p.check_native(raw, 999, 2**64-1, 1, 20, stats)['arm'] == 1
    for j in range(len(raw)):
        bad = raw.copy()
        bad[j] ^= np.uint64(1)
        with pytest.raises(ArithmeticError):
            p.check_native(bad, 999, 2**64-1, 1, 20, stats)


def test_address_spaces_and_repeated_draw():
    trace = np.array([[3, 21, 1., 0., 2, 0, 0], [3, 21, 1., 0., 2, 0, 65535],
                      [4, 1, 1., 0., 1, 1, 1]], float)
    a, b = [p.addresses(trace, j, 5) for j in range(2)]
    assert len(a) == len(b) == 2
    assert a[1].tolist() == [3, 0x5315ffff, 0x5415ffff]
    assert b[1].tolist() == [3, 0x5395ffff, 0x5495ffff]
    p.disjoint(a, b)
    with pytest.raises(ArithmeticError):
        p.disjoint(a, a)
    with pytest.raises(ArithmeticError):
        p.addresses(np.vstack((trace, trace[:1])), 0, 5)
    for j, value in ((1, 22), (6, 65536), (0, 5), (1, .25)):
        bad = trace.copy()
        bad[0, j] = value
        with pytest.raises(ArithmeticError):
            p.addresses(bad, 1, 5)


def test_admissions_reconcile_open_counts_marks_and_payload():
    history = np.zeros((64, 32, p.B), np.int32)
    history[0, 1, 0] = history[1, 18, 2] = 1
    a = dict(history=history, live=np.array([[12., 0], [900., 1], [905., 1], [912., 2], [950., 1]]))
    native = dict(arrived=2, source=999)
    table = np.array([[0, 12., 1, 0, 0], [1, 905., 18, 2, 0]])
    table[:, 4] = .5+p.sc.proof.ref.uniform(np.arange(2, dtype=np.uint64)+877, 999)
    actions = np.where(table[:, 3:4] == p.BUS, 12, -1)
    p.check_admissions(table, a, native, actions)
    for j in range(5):
        bad = table.copy()
        bad[0, j] += 1
        with pytest.raises((AssertionError, ArithmeticError)):
            p.check_admissions(bad, a, native, actions)


def test_unequal_opportunity_and_drain_counts():
    # One three-clock ledger in a two-opportunity fixture. Arm A does not
    # invoke D at k=1. Its second S event is a free choice in settlement.
    end_a, end_b = np.array([4., 14.]), np.array([3., 8.])
    k = np.array([0, 0, 1, 1])
    area = np.array([0., 1., 4., 11.])
    scores = np.eye(72)[[3, 8, 0, 9]]
    raw, paired = p.event_reference(end_a, end_b, k, area, scores)
    np.testing.assert_array_equal(raw[:, [0, 3, 8, 9]], [[0, 4, 3, 0], [10, 10, 10, 3]])
    np.testing.assert_array_equal(paired[:, [0, 3, 8, 9]], [[0, 1, 0, 0], [5, 5, 5, -2]])
    assert raw[1, 9] != end_a[-1]-end_a[0]
    with pytest.raises(ArithmeticError):
        p.event_reference(end_a, end_b, k, np.array([0., 1., 4., 15.]), scores)

    def arm(end, epoch, at, g):
        return SimpleNamespace(end=end, arrivals=np.zeros((2, 5)),
            events=dict(events=np.column_stack((np.zeros(len(epoch)), epoch)),
                        reconstructed_area=np.asarray(at), event_score=g, event_derivative=g.copy()))
    left = arm(end_a, k, area, scores)
    right = arm(end_b, [0, 1, 1], [0., 3., 3.], np.eye(72)[[3, 0, 4]])
    # Build an independent surrogate report from known streaming coefficients.
    r = np.zeros_like(raw)
    q = np.zeros_like(raw)
    r[:, [0, 3, 4]] = [[0, 3, 0], [5, 5, 5]]
    q[:, [0, 3, 4]] = [[0, -1, 0], [-5, -5, -5]]
    proof = SimpleNamespace(area=11., requests=2, raw_intervals=.5*(raw+r), paired_intervals=.5*(paired+q))
    errors, _ = p.compare(left, right, proof)
    assert errors['paired']['S']['worst_interval'] == 0.
    proof.paired_intervals[1, 9] = 0.
    with pytest.raises(ArithmeticError):
        p.compare(left, right, proof)


def test_source_identity_distinguishes_layout_and_name():
    a = np.arange(9)
    ident = p.fingerprint(dict(a=a, b=1))
    assert ident == p.fingerprint(dict(b=1, a=a.copy()))
    for changed in (dict(a=a.reshape(3, 3), b=1), dict(a=a.astype(float), b=1), dict(z=a, b=1)):
        assert ident != p.fingerprint(changed)
