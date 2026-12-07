from research.DST_5040.horizon_controls import archived_candidates, eligible_horizons, metrics
from research.DST_5040.horizon_summary import group_metrics


def pair(period, gain, probability=.1):
    return dict(period=period, probability=probability, old_matrix="00", proposed_matrix="01",
                arms=[{"reward_sum": 0}, {"reward_sum": gain}])


def test_registered_subset_and_boundary():
    records = [pair(7, .2), pair(167, .3), pair(23, -.1), pair(31, -.2), pair(15, .2, .8)]
    selected = archived_candidates(records, 20261113, 2)
    assert len(selected) == 3
    assert {7, 167} <= set(selected)
    assert bool(23 in selected) ^ bool(31 in selected)
    assert selected == archived_candidates(list(reversed(records)), 20261113, 2)
    assert eligible_horizons(161) == [2, 8]
    assert eligible_horizons(162) == [2]
    assert eligible_horizons(167) == [2]


def test_horizon_metrics_use_all_requests_and_physical_costs():
    a = dict(penalized_delays=[1.], reward_raw=-4., requests=1, holding_cost=.2,
             switch_cost=.1, censored=0, drops=0)
    b = dict(penalized_delays=[3., 4.], reward_raw=-20., requests=2, holding_cost=.2,
             switch_cost=0., censored=1, drops=0)
    values = metrics([a, b], terminal=1)
    assert round(values["penalized_ms"], 6) == round(8000/3, 6)
    assert values["raw_reward"] == -12.
    assert values["requests"] == 3 and values["severe"] == 1 and values["censored"] == 1
    assert values["hold_cost"] == .4 and values["switch_cost"] == .1 and values["terminal_backlog"] == 1


def test_aggregation_keeps_terminal_only_openings_separate():
    r = dict(historical_action="KEEP", delta_raw_reward_2=.1, archived_reward_delta_2=.1)
    summary = group_metrics([r])
    assert summary["total"] == 1 and summary["eligible8"] == 0
    assert summary["frozen2_positive_all"] == 1 and summary["frozen2_positive_eligible"] == 0
    assert summary["mean_delta_raw_reward_8"] is None
