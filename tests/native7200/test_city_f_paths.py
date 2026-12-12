"""Exact idle paths with deterministic synthetic CPU and network tables."""
from itertools import product

import numpy as np
import pytest

from edge_joint.native7200.validation.city_f_paths import compare


def example():
    work = np.full((28, 32), 10.)
    work[0, 0] = work[1, 1] = work[2, 0] = 1.
    return dict(services=[list(range(i, i+3)) for i in range(0, 24, 3)]+[[24, 25], [26, 27]],
                edges=[[0, i] for i in range(1, 32)], link_Mbps_each_direction=[100.]*31,
                ap_Mbps=100., input_Mbit=[1.]*28, work_by_host_CU=work.tolist(),
                work_CU=[100.]*28, cpu_CU_s=[100.]*32,
                stage_ram_GiB=[1.]*28, stage_ssd_GiB=[1.]*28,
                ram_GiB=[3., 3.]+[.5]*30, ssd_GiB=[3., 3.]+[.5]*30)


def test_full_layout_can_execute_across_distinct_complete_hosts():
    rows = compare(example())
    assert [(r["ap"], r["service"]) for r in rows] == list(product(range(32), range(10)))
    r = rows[0]
    assert r["full_path"] == r["stage_path"] == "0-1-0"
    assert r["full_candidates"] == r["stage_candidates"] == 8
    assert r["pinned_candidates"] == 2 and r["pinned_path"] == "0-0-0"
    assert r["full_ms"] == pytest.approx(60.) and r["pinned_ms"] == pytest.approx(130.)
    assert r["wireless_ms"] == 10. and r["full_access_ms"] == 0.
    assert r["full_cpu_ms"] == 30. and r["full_inter_ms"] == 20.
    assert all(r["stage_ms"] <= r["full_ms"] <= r["pinned_ms"] for r in rows)


@pytest.mark.parametrize("resource", ["ram_GiB", "ssd_GiB"])
def test_return_to_same_host_sums_nonadjacent_reservations(resource):
    hw = example()
    hw[resource][0] = 2.
    row = compare(hw)[0]
    assert row["stage_path"] == "0-1-0" and row["stage_candidates"] == 7
    assert row["full_path"] == row["pinned_path"] == "1-1-1"
    assert row["full_ms"] == pytest.approx(230.)
    hw[resource][0] = 1.
    row = compare(hw)[0]
    assert row["stage_candidates"] == 4 and row["stage_path"] == "0-1-1"
    assert row["stage_ms"] == pytest.approx(140.)


def test_no_feasible_path_differs_from_late_path():
    hw = example()
    hw["ram_GiB"][:2] = [1., 1.]
    del hw["work_by_host_CU"]
    rows = compare(hw)
    assert rows[0]["stage_ms"] is None and rows[0]["stage_candidates"] == 0
    assert rows[8]["stage_path"] == "0-1" and rows[8]["stage_ms"] == pytest.approx(2020.)
    assert rows[8]["stage_within_deadline"] is False
    assert rows[8]["full_ms"] is None and rows[8]["pinned_ms"] is None


def test_agrees_with_independent_small_host_enumeration():
    hw = example()
    hw["ram_GiB"][:3] = [3., 1., 2.]
    hw["ssd_GiB"][:3] = [3., 2., 3.]
    hw["link_Mbps_each_direction"][:2] = [80., 200.]
    hw["input_Mbit"][:3] = [2., .5, 3.]
    hw["cpu_CU_s"][2] = 150.
    rows = compare(hw)
    for ap in (0, 1, 2, 30):
        for mode in ("full", "stage", "pinned"):
            times = []
            for path in product(range(3), repeat=3):
                if mode == "pinned" and len(set(path)) > 1:
                    continue
                if any((path.count(host) if mode == "stage" else 3) >
                       min(hw["ram_GiB"][host], hw["ssd_GiB"][host]) for host in set(path)):
                    continue
                t = hw["input_Mbit"][0]/hw["ap_Mbps"]
                src = ap
                for k, dst in enumerate(path):
                    if src != dst:
                        for endpoint in (src, dst):
                            if endpoint:
                                t += hw["input_Mbit"][k]/hw["link_Mbps_each_direction"][endpoint-1]
                    t += hw["work_by_host_CU"][k][dst]/hw["cpu_CU_s"][dst]
                    src = dst
                times.append(t*1000)
            assert rows[ap*10][mode+"_candidates"] == len(times)
            assert rows[ap*10][mode+"_ms"] == pytest.approx(min(times))


def test_invalid_cost_is_rejected():
    hw = example()
    hw["work_by_host_CU"][1][1] = np.nan
    with pytest.raises(ValueError, match="Invalid idle"):
        compare(hw)
