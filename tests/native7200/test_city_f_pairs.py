"""Synthetic ledgers only. No request generation or simulation."""
import pytest

from edge_joint.native7200.validation.city_f_pairs import contrasts


def ledger():
    rewards = dict(A=-45, C5=-44, C9=-44, B=-48, D5=-43, D9=-49, C=-43.5, D=-42)
    return [dict(hardware=h, day=d, key=100+d, arm=a, gs=0, arrived=100+d,
                 reward=r, completed_ms=250-r, penalized_ms=250-r, p99_completed_ms=610-r,
                 cpu_ms=200-r, wireless_ms=25, access_ms=15, inter_ms=10, penalty_ms=0,
                 holding=2, switch=fee, total_cost=2+fee, changes=int(fee>0), timeouts=0,
                 end_active=int(a=="D"), tail_active=0)
            for h in (1, 2) for d in (16, 19) for a, r in rewards.items()
            for fee in [0.1 if a in ("C", "D") else 0.]]


def test_winners_and_signs_are_local_to_day_and_hardware():
    rows = ledger()
    rows[0]["reward"] = -41
    results = contrasts(rows[::-1])
    assert len(results) == 24
    assert results[2]["reference"] == "A" and results[2]["delta_reward"] == -1
    assert results[4]["delta_reward"] == 0
    paired = {r["pair"]:r for r in results[6:12]}
    trial = paired["D_vs_best6"]
    assert trial["reference"] == "D5" and trial["challenger"] == "D"
    assert trial["net_ms_per_gs"] == pytest.approx(100/12)
    assert trial["saved_ms"] == trial["cpu_saved_ms"] == trial["p99_saved_ms"] == 1
    assert trial["delta_total_cost"] == pytest.approx(.1)
    assert trial["delta_end_active"] == 1
    assert paired["C_vs_best3"]["reference"] == "C5"
    assert paired["best6_vs_best3"]["challenger"] == "D5"


@pytest.mark.parametrize("field,value", [("inter_ms", 11), ("arm", "B"), ("arrived", 9),
                                         ("changes", 1), ("reward", float("nan"))])
def test_invalid_arm_rejected(field, value):
    rows = ledger()
    rows[0][field] = value
    with pytest.raises(ValueError):
        contrasts(rows)


def test_no_completions_preserves_timeout_result():
    rows = ledger()
    rows[7].update(completed_ms=None, p99_completed_ms=None, timeouts=116, reward=-1380,
                   cpu_ms=0, wireless_ms=0, access_ms=0, inter_ms=0,
                   penalty_ms=11500, penalized_ms=11500)
    trial = contrasts(rows)[0]
    assert trial["extra_timeouts"] == 116 and trial["saved_ms"] < 0
    assert trial["completed_saved_ms"] is trial["p99_saved_ms"] is None
    assert not trial["positive"]
