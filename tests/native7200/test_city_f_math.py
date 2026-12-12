"""City F identities, timing controls and empty-network optimality checks."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from edge_joint.native7200.validation import city_e, city_f_math as m
from edge_joint.native7200.validation.city_f_plan import Planner, seed_full
from edge_joint.native7200.validation.city_f_resources import audit
from edge_joint.native7200.validation.environment_b_design import fees, legal
from edge_joint.native7200.validation.environment_b_build import routes


def example():
    hw = city_e.make_profile(2026122301)["hardware"]
    city_e.change_interfaces(hw, city_e.read(city_e.SPEC))
    return m.scaled(hw, Fraction(2, 3))


def test_midpoint_requires_certification():
    rows = [dict(kind="full", r=r, lower_fraction=f, upper_fraction=f, exact=True)
            for r, f in [(6, "13/18"), (5, "11/18")]]
    assert m.design_fraction(rows, 5) == Fraction(2, 3)
    rows[1]["exact"] = False
    with pytest.raises(ValueError):
        m.design_fraction(rows, 5)


def test_empty_system_footprint_and_admissible_sites():
    x = example()
    assert sum(x["ram_GiB"]) == 157 and sum(x["ssd_GiB"]) == 1166
    sizes, cap = m.resources(x)
    sub = np.stack([sizes[c].sum(0) for c in x["services"]])
    assert (sub[:,None] <= cap).all(2).sum() == 305
    assert (sizes[:,None] <= cap).all()


def test_fastest_matches_path_enumeration():
    hw = example()
    x = seed_full(hw, np.ones((32,10)))
    d = routes(hw)[2]
    best = m.fastest(hw, x)
    for sid, c in enumerate(hw["services"]):
        for ap in (1, 12):
            def ms(seq):
                t = hw["input_Mbit"][c[0]]/hw["ap_Mbps"]
                prev = ap
                for k, i in zip(c, seq):
                    t += hw["input_Mbit"][k]*d[prev,i]+hw["work_by_host_CU"][k][i]/hw["cpu_CU_s"][i]
                    prev = i
                return t*1000
            assert best[ap,sid] == pytest.approx(min(ms(v) for v in product(
                *[np.flatnonzero(x[k]) for k in c])))


def test_switch_has_separate_one_time_and_recurring_costs():
    hw = example()
    x = seed_full(hw, np.ones((32,10)))
    y = x.copy()
    k = int(y.sum(axis=1).argmax())
    y[k, np.flatnonzero(y[k])[0]] = False
    assert legal(y, hw)
    for new, old in ((x,y), (y,x), (x,x)):
        holding, switch = m.prices(hw, new, old)
        assert (holding, switch) == pytest.approx(fees(new, old, hw))
        delta = holding-fees(old, old, hw)[0]
        assert 4*(.01*m.threshold_ms(delta,switch,4)-delta) == pytest.approx(switch)


def test_small_search_and_no_change_option():
    hw = example()
    amount = np.ones((12,32,10),int)
    p = Planner(hw, dict(key=4, static_rounds=1, adjustment_rounds=1, candidates_per_round=4,
                         flow_increments=2))
    plans, steps = p.plans(amount, 2026122301, 7)
    assert len(steps) == 6
    assert all(z["rounds"][0]["best"] <= z["rounds"][0]["base"] for z in steps)
    ledger = audit(hw, plans)
    charges, times = m.direct_costs(hw, amount, plans, ledger)
    assert len(charges) == 4
    for kind in ("full", "stage"):
        summary = m.finite_schedule(hw, plans, times, kind, amount)
        assert summary["timing_gain_ms_eq"] == pytest.approx(0,abs=1e-9)
        assert summary["schedules"] == summary["layouts"]**3

def test_shift_break_even_and_static_gap():
    # Three blocks: a tie at the daily mix. Only the middle prefers layout 1.
    costs = np.array([[4., 16., 4.], [8., 8., 8.]])
    volumes = np.zeros((12,32,10))
    volumes[:,0,0] = 1
    volumes[4:8,0,0] = 0
    volumes[4:8,0,1] = 1
    bill = np.array([[0., 2.], [2., 0.]])
    result = m.sensitivity(costs, bill, volumes)
    assert result["first_factor"] == pytest.approx(.5)
    assert result["max_mix_factor"] == pytest.approx(1.)
    assert result["static_regret"] == 0
    assert result["net_ms"] == pytest.approx(4/12)
    assert result["best_change"] == [0,1,0]
    assert result["crosses_in_domain"]
    flat = m.sensitivity(np.ones_like(costs), bill, np.ones_like(volumes))
    assert flat["first_factor"] is None and flat["net_ms"] < 0
