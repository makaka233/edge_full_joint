"""City F matrix constraints and cost arithmetic with no physical simulation."""
from itertools import product

import numpy as np
import pytest

from edge_joint.native7200.validation.city_f_resources import audit, inventory, _max_distinct
from edge_joint.native7200.validation.city_profile import profile
from edge_joint.native7200.validation.environment_b_design import fees


def example():
    chains = [list(range(i, i+3)) for i in range(0, 24, 3)]+[[24, 25], [26, 27]]
    hw = dict(services=chains, cpu_CU_s=[10.]*32, regions=list("abcd"), roles=["edge"]*32,
              stage_ram_GiB=[1.]*28, stage_ssd_GiB=[2.]*28,
              ram_GiB=[3.]*10+[1., 4., 4.]+[1.]*19, ssd_GiB=[6.]*10+[1., 4., 6.]+[2.]*19)
    a = np.zeros((12, 28, 32), dtype=bool)
    for i, chain in enumerate(chains):
        a[:, chain, i] = True
    b = a.copy()
    b[:, 2, 0] = False
    b[:, 2, 13] = b[:, 3, 14] = True
    c, d = a.copy(), b.copy()
    c[4:, :3, 0] = False
    c[4:, :3, 12] = True
    d[4:8, 3, 14] = d[4:8, 4, 1] = False
    d[4:8, 4, 15] = d[4:8, 5, 16] = True
    return hw, dict(A=a, B=b, C=c, D=d)


def test_packing_matches_exhaustive_choices():
    sizes = np.array([[1, 5], [5, 1], [3, 3], [2, 5], [2, 1], [1, 4]], float)
    limits = np.array(list(product(range(1, 11), repeat=2)))
    choices = np.array(list(product([0, 1], repeat=len(sizes))))
    optimum = [choices.sum(1)[(choices@sizes <= cap).all(1)].max() for cap in limits]
    np.testing.assert_array_equal(_max_distinct(sizes, limits), optimum)


def test_inventory_separates_eligible_types_from_capacity():
    hw, _ = example()
    rows = inventory(hw)
    assert len(rows) == 32 and rows[10]["region"] == "b"
    assert rows[10]["fit_services"] == rows[10]["max_stages"] == 0
    assert (rows[11]["fit_services"], rows[11]["max_services"]) == (2, 1)
    assert (rows[12]["fit_stages"], rows[12]["max_stages"]) == (28, 3)


def test_actual_and_possible_redundancy():
    hw, plans = example()
    rows = audit(hw, plans)
    assert [(r["arm"], r["gs"]) for r in rows] == list(product("ABCD", range(1, 13)))
    a, b, c, d = (rows[i] for i in (0, 12, 28, 40))
    assert a["replicas"] == 28 and a["full_hosts"] == 10
    assert a["addable_full"] == 12 and a["completable_full"] == 0
    assert a["addable_stages"] == 640 and a["addable_fragments"] == 608
    assert a["fragment_only_sites"] == 21
    assert b["split_services"] == 2 and b["nonuniform_services"] == 1
    assert b["redundancy"] == 1 and b["full_hosts"] == 9 and b["partial_hosts"] == 3
    assert b["fragment_replicas"] == 4 and b["completable_full"] == 1
    assert (c["moved"], c["changed_bits"]) == (3, 6)
    assert c["switch"] == pytest.approx(.04*(7/64+.25/8))
    assert (d["added"], d["removed"], d["moved"], d["changed_bits"]) == (2, 2, 1, 4)
    assert d["increased"] == d["decreased"] == 1
    assert [(r["arm"], r["gs"]) for r in rows if r["switch"]] == [("C", 5), ("D", 5), ("D", 9)]


def test_matches_original_fee_contract_with_city_costs():
    hw = profile()["hardware"]
    _, plans = example()
    for r in audit(hw, plans):
        arm, p = r["arm"], r["gs"]-1
        x = plans[arm][p]
        holding, switch = fees(x, plans[arm][max(p-1, 0)], hw)
        assert r["holding"] == pytest.approx(holding, abs=1.e-14)
        assert r["switch"] == pytest.approx(switch, abs=1.e-14)
        assert r["ram_GiB"]+r["free_ram_GiB"] == sum(hw["ram_GiB"])
        assert r["ssd_GiB"]+r["free_ssd_GiB"] == sum(hw["ssd_GiB"])


@pytest.mark.parametrize("fault, reason", [
    ("initial", "initial path"), ("premature", "calendar"), ("static", "calendar"),
    ("split", "co-location"), ("coverage", "coverage"), ("dtype", "Boolean"),
    ("ram", "capacity"), ("ssd", "capacity"), ("nan", "Invalid"), ("missing", "Expected arms")])
def test_invalid_plan_or_capacity(fault, reason):
    hw, plans = example()
    if fault == "initial":
        plans["D"] = plans["A"]
    elif fault == "premature":
        plans["C"][3] = plans["C"][4]
    elif fault == "static":
        plans["A"] = plans["C"]
    elif fault == "split":
        plans["C"][4:, 1, 0] = True
    elif fault == "coverage":
        plans["D"][4:8, 4] = False
    elif fault == "dtype":
        plans["A"] = plans["A"].astype("u1")
    elif fault == "ram":
        hw["ram_GiB"][0] = 2.75
    elif fault == "ssd":
        hw["ssd_GiB"][0] = 5.5
    elif fault == "nan":
        hw["ssd_GiB"][31] = np.nan
    else:
        del plans["C"]
    with pytest.raises(ValueError, match=reason):
        audit(hw, plans)
