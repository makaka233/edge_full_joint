"""Synthetic singleton attribution checks. No simulator or real run files."""
from types import SimpleNamespace

import numpy as np
import pytest

from research.REBUILD192 import singleton_audit as audit


def test_segments_boundaries_recovery_and_natural_settlement():
    assert audit.segments([10000, 10001, 15000, 10000, 12000, 1, 15000]) == [(1, 2), (4, 4), (6, 6)]
    assert audit.segments([0, 10000]) == []
    assert audit.segments([15001, 15002]) == [(0, 1)]
    final = np.zeros(24)
    final[[3, 4, 5, 18, 19]] = [3600, 2, 3, 7200, 7800]
    lo, hi = audit.drain_bounds(final)
    assert lo <= 900 < 1200 <= hi
    np.testing.assert_allclose([lo, hi], [900, 1200], atol=.001)
    final[3] = 6000
    with pytest.raises(ArithmeticError):
        audit.drain_bounds(final)


def test_partial_step_resource_bounds_include_every_frame_and_last_drain():
    # Two steps with changing distributions. The archived step sums alone
    # should not turn into an exact resource fraction in a partial step.
    rng = np.random.default_rng(11)
    raw = rng.uniform(size=(16, 4))
    raw[-1, 0] += 11000
    f = np.zeros((16, 24))
    f[:, 3] = raw.sum(1)
    exposure = raw.reshape(2, 8, 4).sum(1)
    for i in range(16):
        for j in range(i, 16):
            for k in range(4):
                lo, hi = audit.resource_bounds(f, exposure, i, j, k)
                assert lo <= raw[i:j+1, k].sum() <= hi
    assert audit.resource_bounds(f, exposure, 2, 2, 1)[0] == 0


def estate():
    # Real row count, synthetic three-host storage. Stage 0 uses two units
    # of both resources. On host 0 one earlier choice exhausts RAM.
    # On host 2 another earlier choice exhausts disk alone.
    m = audit.M
    ram = np.r_[np.full(m, 2), 3, 4, 4]
    disk = np.r_[np.full(m, 2), 4, 4, 3]
    work = np.ones((m, 3))
    work[0] = [1, 2, 4]
    return SimpleNamespace(n=3, ram=ram, disk=disk, work=work)


def test_shortage_is_monotone_and_equal_supply_never_counts():
    assert audit.first_shortage(6., np.array([9., 7., 6.])) is None
    assert audit.first_shortage(6.+1.e-11, np.array([9., 6.])) is None
    hit = audit.first_shortage(6.1, np.array([9., 6., 5., 4.]))
    assert hit["prefix"] == 1 and hit["other_actions_left"] == 2 and hit["previous"] == 9.
    with pytest.raises(ArithmeticError):
        audit.first_shortage(6., np.array([7., 8.]))


def test_heterogeneous_prefix_upper_bounds_and_smallest_jobs_first():
    s = estate()
    # One unit on each host over the full step in stage-size units.
    cap = np.tile([1., 2., 4.], (8, 1))/7200.
    seq = [3, 8, 1]
    b = audit.prefix_bounds(s, seq, 0, cap, np.array([.5, 1., 1.5]), 2./7200., None)
    assert b["actual"]["prefix"] == 1 and b["actual"]["other_actions_left"] == 1
    assert b["predicted"]["prefix"] == 2 and b["predicted"]["other_actions_left"] == 0
    assert b["previous"] is None and b["last_options"] == 1
    assert b["last_best_supply"] == pytest.approx(1.)
    assert b["best_one_floor"] == b["all_remaining_floor"] == 2
    b = audit.prefix_bounds(s, [3, 1], 0, cap, np.array([.5, 1.]), 1./7200., 4./7200.)
    assert b["actual"] is None and b["predicted"] is None and b["previous"]["prefix"] == 0
    assert b["last_options"] == 2 and b["all_remaining_floor"] == 0 < b["best_one_floor"]
    assert audit.count_short(np.array([.5, 1., 1.5]), 1.5) == 1
    for bad in ([3, 0], [3, 1, 2], [3, 8, 8, 1]):
        with pytest.raises(ArithmeticError):
            audit.prefix_bounds(s, bad, 0, cap, np.ones(2), 0., None)


def test_strict_cold_and_hot_definitions_and_resource_order():
    assert audit.label("cpu", 0, True, 1., 0) == "cold_unseen_overload"
    assert audit.label("cpu", 0, True, .8, 1) == "cold_scenarios_only"
    assert audit.label("cpu", 0, False, 1.2, 2) == "cold_point_over"
    assert audit.label("cpu", 1, True, .2, None) == "hot_last"
    assert audit.label("cpu", 1, False, 4., None) == "hot_other"
    assert audit.label("wire", 1, True, 4., None) == "wire"
    assert [audit.category(i, 5, 4) for i in (4, 5, 8, 9, 40, 41)] == [
        "cpu", "wire", "wire", "radio", "radio", "activation"]
    with pytest.raises(ArithmeticError):
        audit.label("cpu", 0, True, .8, None)


def test_causal_pair_history_append_once_per_system():
    a = np.arange(16, dtype=np.int64).reshape(2, 8)
    pop = np.stack([a, a+12], -1)
    for login in (False, True):
        first = (a, pop if login else None)
        second = (np.vstack([a, a+10]), np.vstack([pop, pop+10]) if login else None)
        new = [(a[i]+10, pop[i]+10 if login else None) for i in range(2)]
        audit.check_append(first, second, new)
        with pytest.raises(AssertionError):
            audit.check_append(first, second, new[::-1])
        with pytest.raises(ArithmeticError):
            audit.check_append(first, second, new*2)


def test_one_episode_can_contain_distinct_causes_no_double_count():
    f = np.zeros((96, 24))
    f[:, 3] = 1.
    f[[6, 7, 8, 92, 93, 94, 95], 4] = 12000
    f[-1, 3] = 1001.
    f[-1, 5] = 12000
    f[-1, 18:20] = [86400., 87400.]
    s = SimpleNamespace(n=1, edges=1)
    exposure = np.zeros((12, 35))
    exposure[:6, 1] = 8
    exposure[6:, 2] = 8
    exposure[-1, 2] += 1000
    a = dict(frames=f, exposure=exposure, load=np.ones((12, 2)), measured=np.ones((12, 2)))
    steps = [dict(t=t, entry=0, last_stage=1, last_node=0, copies=30, severe=t in (0, 1, 11),
                  before_first=t == 0, entered_clear=t != 1, last_solo=True, last_point=1., max_point=1.)
             for t in range(12)]
    row = dict(id="p", update=8, system=1, steps=steps, settlement_s=1000, drain_bounds=audit.drain_bounds(f[-1]),
               segments=2, total=1096., delay=10.96, requests=100, first_group="wire", physical={"wire": 48})
    events = [dict(id="p", system=1, **audit.segment(s, None, a, steps, row, i, j, k))
              for k, (i, j) in enumerate(audit.segments(f[:, 4]))]
    stats = audit.summarize([row], events)
    assert stats["by_first_episode"]["wire"]["full_area"] == 1096
    assert stats["by_segment"]["wire"]["area"] == 3
    assert stats["by_segment"]["radio"]["area"] == stats["after_first"]["area"] == 1004
    assert stats["remaining_area"] == 89
    assert stats["controls"]["hot_entered_at_most_10000"]["all"]["steps"] == 10
    assert stats["controls"]["hot_through_first"]["all"]["steps"] == 0


def test_real_word_recovery_uses_global_ids_and_pre_settlement_cutoff():
    # Every mark is AP 0, business 0. The previous eight arrivals offset
    # request IDs even though the audited window starts at deployment 1.
    s = SimpleNamespace(split="fit", index=1234, work=np.ones((22, 1)))
    cdf = np.ones((96, 256))
    h = np.zeros((96, 32, 8), np.int32)
    h[:8, 0, 0] = 1
    h[8:16, 0, 0] = 4
    f = np.zeros((96, 24))
    f[8:16, 4] = 4*np.arange(1, 9)
    a = dict(history=h, caps=np.full((12, 8, 1), .25/900.), frames=f)
    sizes, witness = audit.recover_floor(s, a, cdf, 1, 0, 0, [0])
    assert witness["first_global_id"] == 8 and witness["arrivals"] == 32
    assert witness["onset_floor"] == 4 and witness["step_floor"] == audit.count_short(sizes, 2.)
    assert witness["step_floor"] >= 29
    f[15, 4] = 0
    with pytest.raises(ArithmeticError, match="floor"):
        audit.recover_floor(s, a, cdf, 1, 0, 0, [0])
    f[15, 4] = 32
    h[8, 0, 1] = 1
    with pytest.raises(AssertionError):
        audit.recover_floor(s, a, cdf, 1, 0, 0, [0])


@pytest.mark.parametrize("run", [audit.H6, audit.H7, audit.H8])
def test_cold_predictor_pair_keeps_both_arms_and_one_observation(monkeypatch, run):
    # Use a synthetic demand model and synthetic arrays. No physical events.
    s = SimpleNamespace(n=1, work=np.ones((22, 1)), edges=0,
                        exogenous=lambda n: (np.ones((n, 256)), np.full((n, 33), 10.)))
    monkeypatch.setattr(audit, "draw", lambda split, index: s)
    monkeypatch.setattr(audit, "provision", lambda estate: estate)
    q = np.ones((32, 8, 2), dtype=np.int64)
    monkeypatch.setattr(audit.login, "opening", lambda split, index: q)
    counts = np.arange(16, dtype=np.int64).reshape(2, 8)
    known = (counts, None if run == audit.H6 else np.stack([counts, counts], axis=-1))
    beta = None if run == audit.H6 else np.ones((8, 2))
    h = np.zeros((96, 32, 8), np.int32)
    h[:, 0, 0] = 1
    net = lambda x, t: audit.torch.zeros((1, 32, 8))
    rates = np.zeros((12, 32, 8))
    if run != audit.H6:
        rates[0] = 2./7200.
    market, ids, _ = audit.history.distribution("fit", 45, counts, rates[0].sum(0))
    frames = np.zeros((96, 24))
    frames[-1, 18:20] = 86400.
    tape = dict(x=np.ones((12, 22, 1), np.uint8), count=np.full(12, 23), paths=np.tile(np.arange(23), 12),
                logp=np.zeros(12*23), history=h, frames=frames, offered=np.full((12, 3, 33), 72000.),
                exposure=np.zeros((12, 34)), rates=rates, market=market, indices=ids,
                load=(rates.sum(1)[:, audit.BUS].sum(1)/10.)[:, None])
    if run != audit.H6:
        tape["opening"] = q
    monkeypatch.setattr(audit, "load_episode", lambda *args: (dict(tape), np.zeros(4), "test"))
    rows = [dict(arm=arm, steps=12, observations=2, integration_error=0., seed=192941,
                 split="fit", index=45, requests=96, hash=999, total=1., delay=1./96, nodes=1,
                 backlog=0, elapsed_physical=86400.) for arm in (0, 1)]
    result, segments, incoming = audit.pair(run, 2, 0, rows, known, net, beta, {})
    assert not segments and len(result) == 2
    assert result[0]["actor_keys"] != result[1]["actor_keys"]
    assert result[0]["arrival_key"] == result[1]["arrival_key"]
    np.testing.assert_array_equal(incoming[0], h[:8].sum((0, 1)))
    if run == audit.H6:
        assert incoming[1] is None
    else:
        np.testing.assert_array_equal(incoming[1], q.sum(0))
    tape["rates"][1, 0, 0] += 1.
    with pytest.raises(AssertionError):
        audit.pair(run, 2, 0, rows, known, net, beta, {})
