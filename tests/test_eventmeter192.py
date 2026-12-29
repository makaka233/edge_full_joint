"""Offline synthetic array checks only. No native load, compilation or simulation."""
import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("training.eventmeter192"):
    from training import eventmeter192 as e
else:
    from training import eventmeter192_draft as e


def example():
    x = np.zeros((e.M, 3), np.uint8)
    x[:, 0] = 1
    x[0, 1] = 1
    x[-1] = 1  # inactive three-site row
    h = np.zeros((e.STEP, 32, 8), np.int32)
    h[3, 0, 0] = 5
    return x, h


def test_workload_excludes_unvisited_and_single_site_candidates():
    x, h = example()
    inv = e.inventory(x, h)
    assert inv["requests"] == 5 and inv["events"] == 10
    assert inv["max_candidates"] == 2
    assert inv["free"] == inv["forced"] == 5
    assert inv["scored_candidates"] == 10
    assert inv["zero_logp"] == pytest.approx(-5*np.log(2.))
    x[-1] = 0
    with pytest.raises(ArithmeticError, match="missing stage"):
        e.inventory(x, h)


def test_static_grouped_likelihood_and_independent_derivative():
    x, h = example()
    work = np.random.default_rng(5).uniform(10, 800, x.shape)
    count = np.zeros_like(work)
    count[0] = [3, 2, 0]
    count[1] = [5, 0, 0]
    v = np.random.default_rng(10).normal(0, .2, (8, 8))
    v[:, [0, 2, 3, 4, 5]] = 0.

    def lp(w):
        score = np.tanh(w[:, 6]+work[0, :2, None]/500.*w[:, 1])@w[:, 7]
        prob = np.exp(score)/np.exp(score).sum()
        return count[0, :2]@np.log(prob)

    diff = np.zeros_like(v)
    for i in range(8):
        for j in (1, 6, 7):
            eps = np.zeros_like(v)
            eps[i, j] = 1.e-5
            diff[i, j] = (lp(v+eps)-lp(v-eps))/2.e-5
    report = dict(sum_logp=lp(v), score=diff.ravel())
    out = e.static_check(v, work, x, count, report)
    assert out["max_score_error"] < 1.e-8 and out["abs_logp_error"] < 1.e-10
    report["score"][7] += .1
    with pytest.raises(AssertionError):
        e.static_check(v, work, x, count, report)
    v[3, 3] = 1.
    with pytest.raises(ArithmeticError, match="non-static"):
        e.static_check(v, work, x, count, report)


def test_streaming_inventory_guards_memory_and_drain():
    x, h = example()
    inv = e.inventory(x, h)
    f = np.zeros((e.STEP, 24))
    f[-1, [2, 3, 21, 22]] = 10.
    pairs = np.zeros((*x.shape, 4))
    pairs[:2, 0, 0] = 5.
    a = dict(history=h, x=x[None], hist=np.array([5]), frames=f, exposure=np.array([10.]),
             pins=np.zeros_like(x[None]), residual=np.zeros((1, 3)), pairs=pairs)
    score = dict(events=10, free=5, scored_candidates=10, max_candidates=2, trace_rows=0,
                 drain_free=1, drain_events=1, fixed_bytes=1184, candidate_bytes=256,
                 max_probability_error=1.e-15, min_selected_logp=-2., sum_logp=-5., max_gap=5.,
                 score=np.zeros(64), gradient=np.zeros(64))
    result = dict(ledger=a, row=dict(requests=5, decisions=10, free=5, drain=1, total=10.),
                  score=score, trace=np.empty((0, 16)))
    e.validate(result, inv, h, x)
    for key_, bad in (("trace_rows", 1), ("drain_events", 4), ("candidate_bytes", 200000),
                      ("max_candidates", 3), ("max_probability_error", 1.e-5), ("max_gap", 1000.)):
        with pytest.raises(ArithmeticError):
            e.validate({**result, "score":{**score, key_:bad}}, inv, h, x)
    pairs[1, 0, 0] -= 1
    pairs[1, 1, 0] += 1
    with pytest.raises(ArithmeticError, match="outside"):
        e.validate(result, inv, h, x)


def test_full_archive_cutoff_excludes_only_terminal_settlement():
    prior = np.zeros((8, 24))
    completed = prior.copy()
    completed[-1, [1, 2, 3, 19, 20, 21]] = 1.
    e.initial_frames(completed, prior)
    completed[-1, 4] = 1.
    with pytest.raises(ArithmeticError, match="cutoff"):
        e.initial_frames(completed, prior)
    completed[3, 6] = 1.
    with pytest.raises(ArithmeticError, match="initial deployment"):
        e.initial_frames(completed, prior)


def test_arm_counter_and_exact_physical_replay_checks():
    seed = e.key("dev", 39, ("S", e.proof.STREAM))
    words = {e.proof.philox(seed, 11, i, 7, 3, tag=tag) for i in (0, 1) for tag in (0x53, 0x54)}
    assert len(words) == 4
    a = dict(row={"requests":1}, ledger=dict(frames=np.ones((8, 24))), ties=0)
    e.match(a, a)
    with pytest.raises(ArithmeticError, match="changed ties"):
        e.match(a, {**a, "ties":1})
    b = np.ones((8, 24))
    b[1, 2] = np.nextafter(1., 2.)
    with pytest.raises(ArithmeticError, match="physically|bitwise"):
        e.match(a, {**a, "ledger":{"frames":b}})


def test_timing_uses_cumulative_denominators_and_retains_negative_differences():
    entries = [dict(mode=mode, wall_ns=ns, cpu_ns=ns, requests=5*r, events=10*r, free=5*r,
                    scored_candidates=0 if mode == "uniform" else 10*r)
               for r in [1, 2] for mode, ns in zip(e.MODES, [10, 30, 25, 35, 40])]
    report = e.rates(entries)
    assert report["race0"]["wall_ns_per_request"] == 4.
    assert report["extra0"]["wall_ns_per_candidate"] == pytest.approx(-1/3)
    assert report["extra1"]["wall_ns_per_free"] == pytest.approx(2/3)
    with pytest.raises(ArithmeticError, match="incomplete"):
        e.rates(entries[:-1])
    entries[3]["free"] += 1
    with pytest.raises(ArithmeticError, match="workload mismatch"):
        e.rates(entries)
