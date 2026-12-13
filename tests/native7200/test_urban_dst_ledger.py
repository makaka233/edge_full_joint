"""Zero-GS city settlement tests using signed terminal callbacks."""
import json
import pickle

import numpy as np
import pytest

from edge_joint.native7200.validation.urban_dst_ledger import H, Ledger


def test_carry_cost_and_final_tail_have_one_owner():
    book = Ledger()
    a = np.array([0., H-.25])
    e = np.array([.2, 0.])
    first = book.pay(0, a, e, .3, 0., False)
    assert first["pending"] == first["settled"] == 1
    assert first["reward"] == pytest.approx(-.3 - 10*.2/2)
    first["arrived"] = 100  # Must not mutate the actual denominator.
    with pytest.raises(ValueError, match="still open"):
        book.cohorts()
    restored = pickle.loads(pickle.dumps(book))
    # Previous timeout, three current targets and two extra tail arrivals.
    # One late target is completed during the tail. The engine is not idle.
    a = np.r_[a, H, H+1., 2*H-.1, 2*H+.1, 2*H+1.]
    e = np.array([.2, -(H+1.25), H+.1, H+1.5, 2*H+.2, 2*H+.3, 0.])
    payment = book.pay(1, a, e, .4, .1, True)
    assert payment == restored.pay(1, a, e, .4, .1, True)
    assert [payment[k] for k in ("arrived", "settled", "carried", "pending",
                                 "tail_arrived", "tail_pending")] == [3, 4, 1, 0, 2, 1]
    assert payment["reward"] == pytest.approx(-.5 - 10*(.9/3 + 11.5/2))
    old, new = book.cohorts()
    assert book.cohorts() == restored.cohorts()
    json.dumps([old, new, payment], allow_nan=False)
    assert old["reward"] == pytest.approx(-.3 - 10*(11.5+.2)/2)
    assert old["timeouts"] == 1 and old["completed_ms"] == 200.
    assert new["reward"] == pytest.approx(-.5 - 10*.9/3)
    assert new["penalized_ms"] == pytest.approx(300.)
    assert new["p99_completed_ms"] == pytest.approx(496.)
    with pytest.raises(ValueError, match="clock"):
        book.pay(2, a, e, .5, 0., False)


def test_empty_after_stragglers_and_exact_clock_boundary():
    a = np.array([H-1.5, H-1., H-.75])
    e = np.array([-float(H), H, 0.])
    book = Ledger()
    p = book.pay(0, a, e, .2, 0., False)
    assert p["settled"] == 2 and p["pending"] == 1
    e[2] = H+.25
    p = book.pay(1, a, e, .35, .05, False)
    assert p["arrived"] == 0 and p["settled"] == 1
    assert p["reward"] == pytest.approx(-.4 - 10/3)
    p = book.pay(2, a, e, .1, 0., True)
    assert p["reward"] == -.1
    rows = book.cohorts()
    assert rows[1]["penalized_ms"] is rows[1]["p99_completed_ms"] is None
    assert rows[1]["reward"] == pytest.approx(-.4)


def test_multiple_consecutive_carries_and_all_timeouts():
    a = np.array([H-.25, 2*H-.5, 3*H-.1])
    e = np.zeros(3)
    book = Ledger()
    for t in range(3):
        if t:
            e[t-1] = -(a[t-1]+1.5)
        p = book.pay(t, a[:t+1], e[:t+1], 0., 0., False)
        assert p["reward"] == (-115. if t else 0.)
    e[-1] = -(a[-1]+1.5)
    book.pay(3, a, e, 0., 0., True)
    for row in book.cohorts()[:3]:
        assert row["penalized_ms"] == 11500.
        assert row["completed_ms"] is row["p99_completed_ms"] is None


@pytest.mark.parametrize("arrival,end,final", [
    (-.1, .2, False), (0., np.nan, False), (np.inf, 0., True),
    (H-.3, H+.2, False), (H, 0., False), (H+1.50001, 0., True),
    (H-1.5, 0., False), (H-.3, 0., True), (1., .9, False),
    (2., 3.50001, False), (2., -2.5, False),
])
def test_reject_invalid_callbacks_without_advancing(arrival, end, final):
    book = Ledger()
    with pytest.raises(ValueError):
        book.pay(0, np.array([float(arrival)]), np.array([end]), .1, 0., final)
    assert book.pay(0, [], [], .1, 0., True)["reward"] == -.1


def test_reject_prefix_mutation_backdating_and_double_payment():
    book = Ledger()
    a = np.array([1., H-.4])
    e = np.array([1.2, 0.])
    with pytest.raises(ValueError, match="fees"):
        book.pay(0, a, e, 0., .1, False)
    book.pay(0, a, e, .3, 0., False)
    with pytest.raises(ValueError, match="clock"):
        book.pay(0, a, e, .3, 0., False)
    with pytest.raises(ValueError, match="Backdated"):
        book.pay(1, a, [1.2, float(H)], 0., 0., True)
    e[-1] = H+.2
    for x, y in ((a+.1, e), (a, [1.3, H+.2]), (a, [0., H+.2])):
        with pytest.raises(ValueError, match="Rewritten"):
            book.pay(1, x, y, 0., 0., True)
    book.pay(1, a, e, 0., 0., True)
