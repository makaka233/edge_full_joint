"""Zero-GS offline invariants. No historical checkpoints or C++ DLL."""
from copy import deepcopy
from itertools import product
import json

import numpy as np
import pytest

from edge_joint.native7200.configuration import audit
from edge_joint.native7200.validation.environment_b import (
    SPEC, capacity, counts, count_variance, graph, longest_run, scenario,
)
from edge_joint.native7200.validation.environment_b_demand import Demand,H
from scripts.native_7200s import command_for

SPEC_B = json.loads(SPEC.read_text(encoding="utf8"))


def test_launcher_is_offline():
    cmd,_,out = command_for("audit-env-b",["--output","runs/results/NATIVE7200_ENV_B_20261212/new"])
    assert "edge_joint.native7200.validation.environment_b" in cmd and out.name=="new"
    with pytest.raises(ValueError):
        command_for("audit-env-b",["--output","configs/native7200"])


def test_physical_contract_and_repeatable_hardware():
    reg = audit()
    assert reg["status"] == "PASS"
    eff = reg["effective_configuration"]
    base = eff["physical"]
    original = deepcopy(eff)
    edges,hops = graph(SPEC_B)
    assert len(edges)==52 and hops.max()<=6 and np.array_equal(hops.T,hops)
    assert np.count_nonzero(hops==1)==104
    rankings = set()
    for key in SPEC_B["resource_keys"]:
        hw = scenario(SPEC_B,eff,key)
        assert hw == scenario(SPEC_B,eff,key)
        assert hw["edges"]==edges
        assert hw["work_CU"]==base["work"]
        assert np.isclose(sum(hw["cpu_CU_s"]),sum(base["cpu"]))
        assert np.isclose(2*sum(hw["link_Mbps_each_direction"]),sum(eff["compiled_tables"]["BANDWIDTH"]))
        assert hw["ap_Mbps"]==300 and len(hw["services"])==10
        for chain in hw["services"]:
            assert hw["input_Mbit"][chain[0]]==base["input"][chain[0]]
            for i,j in zip(chain,chain[1:]):
                assert hw["output_Mbit"][i]==hw["input_Mbit"][j]
        row = capacity(SPEC_B,hw)
        assert row["full_nodes"] == 0
        assert min(row["ram_independently_binding"],row["ssd_independently_binding"]) > 0
        assert 1<=row["uniform_coverage_witness"]<=row["uniform_coverage_upper_bound"]
        assert 0<row["coverage_failure_union_bound"]<1
        rankings.add(tuple(np.argsort(hw["cpu_CU_s"])))
    assert len(rankings)==len(SPEC_B["resource_keys"])
    assert eff==original


def test_counting_against_exhaustive_reference():
    r,d = np.array([3,1,2,1]),np.array([1,3,1,2])
    x = np.array(list(product([0,1],repeat=len(r))))
    c = counts(r,d)
    for a,b in np.ndindex(c.shape):
        selected = x[((x@r)<=a)&((x@d)<=b)]
        assert c[a,b]==len(selected)
        assert np.isclose(count_variance(r,d,a,b,c[a,b]),selected.sum(1).var())
    assert longest_run(np.array([[1,0],[1,0],[0,1],[0,1],[0,1]],bool))==3
    assert longest_run(np.zeros((5,4),bool))==0


@pytest.fixture(scope="module")
def preview():
    return Demand(dict(SPEC_B,days=8),20261113)


def test_boundary_population_and_intensity(preview):
    for step in [1,2,12,60,84]:
        edge = step*H
        lhs = preview.snapshot(preview.interval(step-1),np.nextafter(float(edge),-np.inf))
        rhs = preview.snapshot(preview.interval(step),edge)
        assert lhs[1:]==rhs[1:] and rhs[1]==len(preview.plan.active[step])
        np.testing.assert_allclose(lhs[0],rhs[0],rtol=0,atol=1e-9)
    # One GS cannot be collapsed into its initial rate.
    c = preview.interval(5)
    assert preview.snapshot(c,5*H)[2]>0
    assert not np.allclose(preview.snapshot(c,5*H)[0],preview.snapshot(c,6*H-1)[0])


def test_request_identity_and_causality(preview):
    step = 5
    cohort = preview.interval(step)
    rows = preview.requests(step)
    t = rows["seconds"]
    i = np.searchsorted(preview.uid[cohort[0]],rows["uid"])
    assert np.array_equal(preview.uid[cohort[0]][i],rows["uid"])
    assert np.all((t>=cohort[1][i]) & (t<cohort[2][i]))
    assert np.all(np.diff(t)>=0) and rows["service"].max()<10
    assert np.array_equal(preview.intensity(cohort,t,i)[0],rows["ap"])
    assert rows.tobytes()==preview.requests(step).tobytes()
    assert not preview.plan.config["forecast_offsets"]
    other = Demand(dict(SPEC_B,days=10),20261113)
    assert rows.tobytes()==other.requests(step).tobytes()
    assert rows.tobytes()!=preview.requests(step+1).tobytes()


def test_bad_graph_rejected():
    bad=deepcopy(SPEC_B)
    bad["local_edges"][1]=[1,0]
    with pytest.raises(ValueError):
        graph(bad)
