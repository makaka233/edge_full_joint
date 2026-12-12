import json

import numpy as np
import pytest

from edge_joint.native7200.validation.city_f_paths import compare
from edge_joint.native7200.validation.city_f_shared import bounds


def _example():
    # Only the first stages of services 0 and 1 have a fast implementation on site 0.
    work = np.ones((28, 32))
    work[[0, 3], 1:] = 10.
    return dict(services=[list(range(i, i+3)) for i in range(0, 24, 3)]+[[24, 25], [26, 27]],
                edges=[[0, i] for i in range(1, 32)], link_Mbps_each_direction=[1000.]*31,
                ap_Mbps=100., input_Mbit=[1.]*28, work_by_host_CU=work.tolist(),
                cpu_CU_s=[100.]*32, stage_ram_GiB=[1.]*28, stage_ssd_GiB=[1.]*28,
                ram_GiB=[3.]*32, ssd_GiB=[3.]*32)


def _counts():
    a = np.zeros((12, 32, 10), dtype=int)
    a[0, 0, 0], a[11, 0, 1] = 2, 1
    return a


@pytest.mark.parametrize("scarce", ["ram_GiB", "ssd_GiB"])
def test_fixed_all_day_and_shared_site(scarce):
    hw = _example()
    hw["ssd_GiB" if scarce == "ram_GiB" else "ram_GiB"][0] = 6.
    rows = json.loads(json.dumps(bounds(hw, compare(hw)[::-1], _counts())))
    assert len(rows) == 64
    for row in rows:
        assert row["requests"] == 3
        assert row["ideal_ms"] == pytest.approx(40.)
        if row["host"] != 0:
            assert row["ideal_path_requests"] == row["lower_ms"] == 0
            continue
        # Full must give up one of two services (+90 ms CPU, +1 ms access).
        # Stage can place both first stages locally, pay one 1 ms hop per request.
        expected = 91/3 if row["kind"] == "full" else 1.
        assert row["ideal_path_requests"] == 3
        assert row["lower_ms"] == pytest.approx(expected)
        assert row["shared_floor_ms"] == pytest.approx(40. + expected)


def test_alternate_equal_optima_do_not_force_a_penalty():
    hw = _example()
    del hw["work_by_host_CU"]
    hw["work_CU"] = [1.]*28
    hw["link_Mbps_each_direction"] = [1.e20]*31  # ties at floating precision
    rows = bounds(hw, compare(hw), _counts())
    assert all(x["lower_ms"] == pytest.approx(0.) for x in rows)


def test_missing_or_mismatched_baseline_rejected():
    hw = _example()
    paths = compare(hw)
    with pytest.raises(ValueError, match="320"):
        bounds(hw, paths[:-1], _counts())
    with pytest.raises(ValueError, match="counts"):
        bounds(hw, paths, _counts()*0)
    paths[0]["full_ms"] += 1
    with pytest.raises(ValueError, match="minima"):
        bounds(hw, paths, _counts())
