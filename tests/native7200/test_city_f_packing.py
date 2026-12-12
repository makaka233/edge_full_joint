"""Static resource proofs only. No request, policy or simulator calls."""
import copy
import itertools
import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from edge_joint.native7200.validation import city_f_frontier as limits
from edge_joint.native7200.validation import city_f_packing as packing
from edge_joint.native7200.validation.city_profile import profile


@pytest.mark.parametrize("name,level,min_hosts", [("E", 8, (32, 32)), ("F", 5, (21, 28))])
def test_certificates(name, level, min_hosts):
    hw = profile()["hardware"]
    if name == "F":
        limits = {"micro": (2, 16), "access": (3, 24), "edge": (5, 32), "cache": (8, 80),
                  "gateway": (6, 48), "compute": (6, 32), "campus": (8, 64), "storage": (10, 96)}
        hw["ram_GiB"], hw["ssd_GiB"] = map(list, zip(*(limits[r] for r in hw["roles"])))
    before = copy.deepcopy(hw)
    results = json.loads(json.dumps(packing.diagnose(hw)))
    assert hw == before
    for name, hosts in zip(("full", "stage"), min_hosts):
        cert = results[name]
        assert cert["optimal"] and cert["covered"]
        assert cert["lower"] == cert["upper"] == level
        assert min(cert["eligible_hosts"]) == hosts
        rows = np.frombuffer(bytes.fromhex(cert["matrix"]), dtype="u1")
        x = np.unpackbits(rows).reshape(28, 32)
        assert (x.sum(axis=1) == level).all()
        for key in ["ram_GiB", "ssd_GiB"]:
            assert (x.T @ hw["stage_"+key] <= hw[key]).all()
            assert sum(hw[key]) // sum(hw["stage_"+key]) == cert["bounds"][key[:3]]
        if name == "full":
            for chain in hw["services"]:
                assert (x[chain] == x[chain[0]]).all()


def test_local_maxima_against_exhaustive_subsets():
    items = np.array([[1, 4], [3, 2], [2, 5], [3, 1], [12, 12]])
    cap = np.array([[1, 2], [3, 5], [6, 6], [8, 10]])
    subsets = np.array(list(itertools.product([0, 1], repeat=len(items))))
    use = subsets @ items
    rows = np.column_stack([use, subsets.sum(axis=1)])
    expected = [rows[(use <= c).all(axis=1)].max(axis=0) for c in cap]
    np.testing.assert_array_equal(packing._local(items, cap), expected)


def test_timeout_is_no_infeasibility_proof(monkeypatch):
    monkeypatch.setattr(packing, "milp", lambda *a, **k: SimpleNamespace(status=1, x=None))
    for cert in packing.diagnose(profile()["hardware"]).values():
        assert cert["solver_status"] == 1
        assert cert["lower"] == 0 and cert["upper"] == 8
        assert not cert["covered"] and not cert["optimal"]


def test_invalid_partition_and_units():
    hw = profile()["hardware"]
    hw["services"][0][0] = 1
    with pytest.raises(ValueError, match="partition"):
        packing.diagnose(hw)
    hw = profile()["hardware"]
    hw["ram_GiB"][0] = 2.02
    with pytest.raises(ValueError, match="quarter-GiB"):
        packing.diagnose(hw)


def test_frontier_exact_certificates():
    hw = profile()["hardware"]
    before = copy.deepcopy(hw)
    rows = json.loads(json.dumps(limits.frontier(hw)))
    assert hw == before
    expected = {"full": ["21/40", "11/18", "13/18"], "stage": ["17/36", "13/22", "17/24"]}
    assert {(a["kind"], a["r"]) for a in rows} == set(itertools.product(expected, [4, 5, 6]))
    cap = np.column_stack([np.array(hw["ram_GiB"])*4, hw["ssd_GiB"]]).astype(int)
    sizes = np.column_stack([np.array(hw["stage_ram_GiB"])*4, hw["stage_ssd_GiB"]]).astype(int)
    grid = sorted({Fraction(i, int(v)) for v in cap.flat for i in range(v+1)})
    assert len(grid) == 313
    chains = np.array([sizes[c].sum(axis=0) for c in hw["services"]])
    choices = np.array(list(itertools.product((0, 1), repeat=len(chains))))
    for row in rows:
        k, r = row["kind"], row["r"]
        point = Fraction(expected[k][r-4])
        assert row["exact"] and row["lower"] == row["upper"] == float(point)
        assert row["lower_fraction"] == row["upper_fraction"] == str(point)
        x = np.unpackbits(np.frombuffer(bytes.fromhex(row["matrix"]), dtype="u1")).reshape(28, 32)
        assert (x.sum(axis=1) == r).all()
        assert (x.T @ sizes <= cap * point.numerator // point.denominator).all()
        previous = grid[grid.index(point) - 1]
        proof = row["excluded"]
        assert proof["alpha"] == str(previous)
        prior_cap = cap * previous.numerator // previous.denominator
        if k == "full":
            assert all((x[c] == x[c[0]]).all() for c in hw["services"])
            cost, value = choices @ chains, choices @ proof["weights"]
            maximum = sum(value[(cost <= c).all(axis=1)].max() for c in prior_cap)
            requirement = r * sum(proof["weights"])
        else:
            maximum = prior_cap[:, 0].sum()
            requirement = r * sizes[:, 0].sum()
        assert maximum == proof["available"] < proof["required"] == requirement


def test_frontier_timeout_preserves_unknown(monkeypatch):
    monkeypatch.setattr(limits, "milp", lambda *a, **k: SimpleNamespace(status=1, x=None))
    for row in limits.frontier(profile()["hardware"]):
        assert row["status"] == "unknown" and not row["exact"]
        assert row["upper"] is None and row["matrix"] is None
        assert row["lower"] > 0
        assert all(a["solver_status"] == 1 for a in row["attempts"])
