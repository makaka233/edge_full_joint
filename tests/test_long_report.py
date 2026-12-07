import json

import pytest

from scripts.report_long_training import native_clock, pointwise, read_stage, segments, timing_clock


def test_native_and_timing_clocks_cover_each_budgeted_window_once():
    native = [native_clock(i, p) for i in range(317) for p in range(1, 9)]
    timing = [timing_clock(c, p) for c in range(15) for p in range(1, (152 if c == 14 else 168) + 1)]
    assert sorted(native + timing) == list(range(1, 5041))
    assert timing_clock(0, 32) == 96 and timing_clock(1, 1) == 369


def record(case="A", seed=1):
    return dict(seed=seed, gs=5, case_id=case, period=5, trajectory="timing",
                raw_reward=-3.9, penalized_e2e_ms=381., requests=77)


def test_partial_seeds_stay_visible_but_do_not_enter_the_full_seed_mean():
    r = pointwise({1:{5:record()}, 2:{}}, [5])[0]
    assert r["n_seeds"] == 1 and "raw_reward_mean" not in r
    with pytest.raises(ValueError, match="Incomparable"):
        pointwise({1:{5:record()}, 2:{5:record("B", 2)}}, [5])
    with pytest.raises(ValueError, match="Unequal"):
        pointwise({1:{5:record()}, 2:{5:{**record(seed=2), "requests":78}}}, [5])


def test_lines_stop_at_each_independent_episode_or_unreported_window():
    r = record()
    data = [r, {**r,"case_id":"B","gs":6,"period":1}, {**r,"case_id":"B","gs":8,"period":3}]
    assert [len(x) for x in segments(data,"raw_reward")] == [1,1,1]


def test_stream_keeps_settled_rows_on_interruption_and_separates_frozen_suffix(tmp_path):
    seed = 20261116
    worker = tmp_path / "workers/paired" / str(seed)
    worker.mkdir(parents=True)
    def row(period):
        return dict(period=period, reward_raw=-23.0, e2e_penalized=2.2, e2e_completed=0.37,
                    action="KEEP", requests=50, censored=1, drops=0, backlog_in=2, backlog_out=4,
                    holding_cost=0.1, switch_cost=0.0, trace_sha256="abc")
    current = json.dumps(row(152))
    unfinished = json.dumps(row(153))[:20]
    (worker / "timing.14.jsonl").write_text(current + "\n" + unfinished)
    (worker / "post_budget.14.jsonl").write_text(json.dumps(row(153)) + "\n")
    (worker / "stop.json").write_text(json.dumps({"reason": "registered stop"}))
    training, fixed, frozen = {}, {}, []
    stage = read_stage(tmp_path, seed, training, fixed, frozen)
    assert list(training) == [5032]
    assert training[5032]["raw_reward"] == -23.0
    assert training[5032]["scored_completed_e2e_ms"] == 370
    assert [(r["period"], r["trajectory"]) for r in frozen] == [(153, "post_budget_physics")]
    assert stage["persistent_stop"] == "registered stop"
    assert not fixed
