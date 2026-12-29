"""Pure unit tests. No World, native prefix, training, or physical rollout."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from research.REBUILD192 import prefix_cross as cross
from simulation.catalog192 import TABLE


def fixture():
    # Stages 0+1 and 2+3 require equal totals. The target arrives fifth.
    need = np.array([[1, 4], [4, 1], [2, 3], [3, 2], [2, 2], [1, 1]], np.int64)
    cap = np.array([[7, 7], [7, 7], [2, 2]], np.int64)
    ids = np.array([0, 3, 7, 10, 12, 17, 18])
    x = cross.unpack(ids, (6, 3))
    pins = np.zeros_like(x)
    return x, ids, pins, need, cap


def test_catalog_equal_reservations():
    need = TABLE[:, 3:5]
    assert np.unique(need, axis=0).shape == (22, 2)
    assert set(cross.bundles(need)) == {
        ((0, 1), (2, 11)), ((1, 18), (13, 17)), ((2, 6), (11, 18)), ((2, 10), (5, 16))}


def test_common_suffix_and_union_resources():
    args = fixture()
    x, ids, pins, need, cap = args
    pins[5, 2] = 1
    moves, stats = cross.options(*args, cross.bundles(need))
    assert stats == dict(exchanges=1, later=1, room=1, unpinned=1)
    m, = moves
    assert (m.row, m.k, m.src, m.dst) == (4, 4, 0, 1)
    p = cross.paths(*args, m)
    for label in cross.LABELS:
        seq, y, prefix = p[label]
        np.testing.assert_array_equal(seq[m.k+1:], [17, 18])
        np.testing.assert_array_equal(np.maximum(prefix, pins).T @ need, [[5, 5], [5, 5], [1, 1]])
        np.testing.assert_array_equal(y.sum(1), x.sum(1))
        assert y[4, int(label[1])] == 1
    np.testing.assert_array_equal(p["10"][0], [1, 4, 6, 9, 12, 17, 18])
    np.testing.assert_array_equal(p["11"][0], [1, 4, 6, 9, 13, 17, 18])
    np.testing.assert_array_equal(ids, p["00"][0])
    with pytest.raises(ValueError, match="bad target"):
        cross.paths(*args, replace(m, dst=0))
    with pytest.raises((AssertionError, ValueError)):
        cross.paths(*args, replace(m, b=(2, 5)))


def test_pins_and_room_block_candidate_without_repair():
    args = fixture()
    x, ids, pins, need, cap = args
    pairs = cross.bundles(need)
    m = cross.options(*args, pairs)[0][0]
    pins[0, 0] = 1  # even if a pinned stage is already in the reference X
    moves, stats = cross.options(*args, pairs)
    assert not moves and stats["room"] == 1 and stats["unpinned"] == 0
    with pytest.raises(ValueError, match="bad target"):
        cross.paths(*args, m)
    pins.fill(0)
    cap[1, 1] = 6
    moves, stats = cross.options(*args, pairs)
    assert not moves and stats["later"] == 1 and stats["room"] == 0
    with pytest.raises(ValueError, match="infeasible"):
        cross.paths(*args, m)


def test_exchange_must_precede_real_choice_and_stop_is_mandatory():
    args = fixture()
    x, ids, pins, need, cap = args
    ids[[4, 3]] = ids[[3, 4]]
    moves, stats = cross.options(*args, cross.bundles(need))
    assert not moves and stats["exchanges"] == 1 and stats["later"] == 0
    for corrupt in (ids[:-1], np.r_[ids[:-1], 0, 18], np.r_[ids[:-2], 18],
                    np.r_[ids[:-1], -1, 18], np.r_[ids[:-1], 21, 18]):
        with pytest.raises(ValueError):
            cross.unpack(corrupt, x.shape)


def test_exact_odds_account_for_gate_and_changed_normalizers():
    rng = np.random.default_rng(192963)
    b, c = rng.normal(size=2), rng.normal(size=(2, 11))
    d = rng.normal(size=(2, 2, 11))
    d[1, :, :3] = d[0, :, :3]
    logits = b+(d*c).sum(2)
    pair_lp = logits - np.array([[2000.], [5000.]])
    r = cross.decompose(b, c, d, pair_lp)
    np.testing.assert_allclose(r["log_odds"], logits[:, 1]-logits[:, 0])
    assert r["shift"] == pytest.approx(r["cpu_shift"]+r["wire_shift"])
    assert np.isfinite(r["pair_log_mass"]).all()
    with pytest.raises(AssertionError):
        cross.decompose(b, c, d, pair_lp+np.array([.02, 0.]))
    d[1, 1, 0] += .01
    with pytest.raises(AssertionError):
        cross.decompose(b, c, d, pair_lp)


def test_rescore_four_synthetic_paths_keeps_same_prefix(monkeypatch):
    from training.agent192 import Trace
    args = fixture()
    m = cross.options(*args, cross.bundles(args[3]))[0][0]
    records = cross.paths(*args, m)
    world = SimpleNamespace(s=SimpleNamespace(n=3))
    b, c = torch.zeros(19, dtype=torch.double), torch.ones((19, 11), dtype=torch.double)
    actor = lambda z: (b, c)
    def fake_trace(*unused, fixed):
        mask = np.ones((len(fixed), 19), bool)
        d = np.zeros((*mask.shape, 11))
        d[m.k, 13, 3] = 2.*fixed[0]-1.
        tr = Trace(torch.zeros(1), mask, d, fixed, None,
                   cross.unpack(fixed, (6, 3)), np.zeros(3))
        tr.logp = tr.replay(actor)[0].numpy()
        return tr
    monkeypatch.setattr(cross, "sample", fake_trace)
    tr = fake_trace(fixed=records["00"][0])
    metrics, data = cross.replay(world, actor, None, None, tr, records, m)
    assert data["paths"].shape == (4, 7)
    assert metrics["max_replay_error"] == 0
    assert metrics["cpu_shift"] == pytest.approx(2.)
    assert metrics["wire_shift"] == 0.
    tr.logp[-1] += 1.e-5
    with pytest.raises(ValueError, match="action probability"):
        cross.replay(world, actor, None, None, tr, records, m)


def test_reverse_direction_and_matched_value_are_distinct():
    c = np.array([[20., 10.], [10., 30.]])
    good = cross.contrast(c, [2000., -2000.], 10)
    assert good["reversal"] and good["odds_reversal"] and good["both_correct"]
    assert good["interaction_s"] == -3. and good["matched_s"] == pytest.approx(.75)
    # The conditional probability moves correctly but still favours the wrong destination.
    partial = cross.contrast(c, [2., 1.], 10)
    assert partial["direction"] == 1 and partial["matched_s"] > 0
    assert not partial["both_correct"] and not partial["odds_reversal"]
    bad = cross.contrast(c, [-1., 1.], 10)
    assert bad["matched_s"] < 0 and bad["direction"] == -1
    tied = cross.contrast(c, [0., 0.], 10)
    assert tied["direction"] == 0 and tied["matched_s"] == 0.
    # Common already incurred waiting time must cancel.
    assert cross.contrast(c+1234, [2., 1.], 10)["matched_s"] == partial["matched_s"]
    with pytest.raises(ValueError):
        cross.contrast(c, [0., 1.], 0)


def test_panel_keeps_failures_and_clusters_by_system():
    def make(ix, odds, n, backlog):
        costs = np.array([[20., 10.], [10., 30.]])
        return dict(system=ix, requests=n, comparison=cross.contrast(costs, odds, n),
                    decision=dict(pair_log_mass=np.zeros(2), max_replay_error=0.),
                    max_backlog=backlog, entry_backlog=0, max_drain_s=0.,
                    branches={l:dict(area=x, backlog=backlog, drain_s=0.)
                              for l, x in zip(cross.LABELS, costs.ravel())})
    a, b = make(36, [2000., -2000.], 10, 0), make(37, [-2000., 2000.], 20, 10001)
    r = cross.panel([[a, a], [b], []])
    assert (r["systems"], r["cases"], r["reversals"]) == (2, 3, 3)
    assert r["matched_s"] == pytest.approx(7.5/40)
    assert r["common_stable"]["cases"] == r["common_le20"]["cases"] == 2
    assert r["arms"]["00"]["severe"] == 1
    np.testing.assert_allclose(r["matched_s_leave_one_site_out"], [-.375, .75, 7.5/40])
    assert cross.panel([[]])["cases"] == 0
