"""Zero GS. Check site inventory, independent shortest paths and route diversity."""
import numpy as np
import pytest

from edge_joint.native7200.validation.city_infrastructure import hardware, _diameter
from edge_joint.native7200.validation.city_profile import profile


def test_sites():
    hw = profile()["hardware"]
    assert hw["key"] == 2026121206
    assert hw["regions"] == ["residential", "office", "commercial", "mixed"]
    assert len(hw["roles"]) == 32 and len(set(hw["roles"])) == 8
    assert hw["ap_Mbps"] == 300
    for key, totals in (("cpu_CU_s", [65, 110, 89, 90]),
                        ("ram_GiB", [51, 63, 62, 63]),
                        ("ssd_GiB", [376, 448, 464, 480])):
        assert np.array_equal(np.reshape(hw[key], (4, 8)).sum(1), totals)
    hw["cpu_CU_s"][1] = -1
    assert hardware()["cpu_CU_s"][1] == 10


def test_paths_and_circuits():
    hw = hardware()
    edges = hw["edges"]
    assert len(edges) == len(hw["link_Mbps_each_direction"]) == 52
    assert sum(i//8 != j//8 for i, j in edges) == 8
    assert np.array_equal(np.unique(hw["link_Mbps_each_direction"], return_counts=True),
                          [[100, 200, 400, 1000], [16, 12, 15, 9]])
    # Compute all-pairs hop counts independently of the generator's BFS.
    hops = np.full((32, 32), 100)
    np.fill_diagonal(hops, 0)
    for i, j in edges:
        hops[i, j] = hops[j, i] = 1
    for k in range(32):
        hops = np.minimum(hops, hops[:, k, None] + hops[k, None, :])
    assert hops.max() == hw["hop_diameter"] == 5
    for i in range(len(edges)):
        assert _diameter(edges[:i]+edges[i+1:]) < 32


def test_illegal_routes():
    edges = hardware()["edges"]
    with pytest.raises(ValueError, match="repeated"):
        _diameter(edges + [edges[0][::-1]])
    with pytest.raises(ValueError, match="Disconnected"):
        _diameter([e for e in edges if 0 not in e])
