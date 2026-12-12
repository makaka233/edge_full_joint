"""Matched synthetic execution profiles. No replacement of production CPU tables."""
import csv
import json
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import CONFIG, RESULTS
from .city_profile import profile
from .environment_b_pair import require
from .parameter_history import SOURCE, _verified

ROUND="NATIVE7200_CITY_D_20261212"
SPEC=CONFIG/"city_d.json"
EVIDENCE=RESULTS/"NATIVE7200_PARAM_20261212"/"run1"


def work_matrix(hw, speedups, mapping, labels):
    """Apply only the task residual, preserving isolated aggregate throughput."""
    c=np.asarray(hw["cpu_CU_s"],float)
    w=np.asarray(hw["work_CU"],float)
    labels=np.asarray(labels)
    require(labels.shape==(32,) and set(labels.tolist())=={0,1}, "Invalid profile allocation")
    require(set(speedups)==set(mapping.values()) and len(mapping)==len(speedups)
            and all(np.isfinite(v) and v>0 for v in speedups.values()),"Operator reference")
    table=np.repeat(w[:,None],32,axis=1)
    baseline=np.exp(np.mean(np.log(list(speedups.values()))))
    for k,op in mapping.items():
        require(0<=k<28,"Invalid stage")
        relative=(speedups[op]/baseline)**(labels-.5)
        rate=relative/np.average(relative,weights=c)
        table[k]=w[k]/rate
    require(np.isfinite(table).all() and (table>0).all(), "Invalid workload")
    np.testing.assert_allclose((c/table).sum(1), c.sum()/w, rtol=1e-13, atol=0)
    return table


def make_profile(key=None):
    spec=json.loads(SPEC.read_text(encoding="utf8"))
    require(spec["schema"]=="city-d-prototype-v1" and (key is None or key in spec["hardware_keys"]),
            "Unregistered hardware")
    city=profile()
    require(_verified(SOURCE/"scenario.json",spec["reference_city"])==city,"Reference city changed")
    hw=city["hardware"]
    # Check the service boundaries against the independent serialization ledger.
    payload=EVIDENCE/"payload.csv"
    require(digest(payload)==spec["payload_sha256"],"Payload identity")
    with payload.open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    bounds={(int(r["service"]),int(r["boundary"])):r for r in rows}
    require(len(bounds)==len(rows)==38,"Missing boundaries")
    for sid,chain in enumerate(hw["services"]):
        for j,k in enumerate(chain):
            for shift,field in enumerate(("input_Mbit","output_Mbit")):
                n=int(bounds[sid,j+shift]["serialized_B"])
                require(abs(n*8e-6-hw[field][k])<1e-12,"Payload size mismatch")
    bench=_verified(EVIDENCE/"cpu_summary.json",spec["cpu_probe_sha256"])
    speed={n:r["median_speedup"] for n,r in bench["operators"].items()}
    mapping={int(i):op for i,op in spec["residual_operator_by_stage"].items()}
    if key is not None:
        rng=np.random.Generator(np.random.PCG64(key))
        n=spec["sites_per_profile_per_region"]
        require(n==4, "Expected balanced assignment")
        labels=np.concatenate([rng.permutation(np.repeat([0,1],n)) for _ in range(4)])
        work=work_matrix(hw,speed,mapping,labels)
        hw["execution_profile"]=labels.tolist()
        hw["key"]=key
    else:
        work=np.repeat(np.array(hw["work_CU"])[:,None],32,axis=1)
        hw["execution_profile"]=None
    hw["work_by_host_CU"]=work.tolist()
    city.update(protocol=spec, demand_keys=[c["key"] for c in spec["cohorts"]],
                operator_speedups=speed, calibrated_production_stages=0)
    return city
