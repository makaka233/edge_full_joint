"""Synthetic static aliases and accounting only, no simulator or original arrivals."""
import pytest

from edge_joint.native7200.validation.urban_review import STATIC, _contrasts, _validate


def examples():
    aliases = {k:k for k in (*STATIC, "C","D")}
    aliases["C9"] = "A"
    aliases["D5"] = "D1"
    plans = {k:[k]*12 for k in aliases.values()}
    for a in "CD":
        plans[a] = [aliases[a+str(i)] for i in (1,5,9) for _ in range(4)]
    return aliases, plans


def test_first_block_is_independent_of_day_static():
    aliases, plans = examples()
    _validate(plans, aliases, list(plans))
    plans["D"][:4] = ["B"]*4
    with pytest.raises(ValueError, match="snapshot"):
        _validate(plans, aliases, list(plans))


def test_omitted_physical_arm_rejected():
    aliases, plans = examples()
    with pytest.raises(ValueError, match="arm"):
        _validate(plans, aliases, list(plans)[:-1])


def test_ex_post_best_uses_whole_day_reward_and_real_names():
    aliases, plans = examples()
    arms = {a: dict(arm=a, arrived=1000, reward=-40, completed_ms=200, p99_completed_ms=400,
                    penalized_ms=200, share_pct=17, cpu_ms=120, wireless_ms=30, access_ms=10,
                    inter_ms=40, penalty_ms=0, timeouts=0, changes=0, end_active=0,
                    tail_active=0, holding=1, switch=0, total_cost=1) for a in plans}
    arms["C5"].update(reward=-36, penalized_ms=235)
    arms["D1"].update(reward=-35, penalized_ms=230)
    arms["D"].update(reward=-33.8, changes=1)
    rows = {r["pair"]:r for r in _contrasts({}, arms, aliases)}
    assert len(rows) == 6 and rows["C_vs_full"]["reference"] == "C5"
    assert rows["best_vs_full"]["challenger"] == "D1"
    primary = rows["D_vs_best"]
    assert primary["reference"] == "D1" and primary["D_share_pct"] == 17
    assert primary["net_ms_per_gs"] == pytest.approx(10)
    assert primary["saved_ms"] == 30 and primary["positive_and_10ms"]
    arms["D"]["p99_completed_ms"] = 401
    assert not next(_contrasts({}, arms, aliases))["positive_and_10ms"]
