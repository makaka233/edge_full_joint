"""Synthetic stage clocks for offline aggregation. No simulator or weights."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from edge_joint.native7200.validation.city_e_metrics import measure
from edge_joint.native7200.validation.environment_b import dump, table
from edge_joint.native7200.validation.environment_b_design import fees
from edge_joint.native7200.validation.environment_b_pair import H, ROW, stats
from edge_joint.native7200.validation.prototype_verify import verify


def fixture(folder):
    hw = dict(edges=[[0, k] for k in range(1, 32)], link_Mbps_each_direction=[8.]*31,
              services=[list(range(k, k+3)) for k in range(0, 24, 3)]+[[24, 25], [26, 27]],
              work_CU=[.125]*28, input_Mbit=[1.]*28, output_Mbit=[1.]*28,
              cpu_CU_s=[1.]*32, ap_Mbps=8., stage_ram_GiB=[1.]*28, stage_ssd_GiB=[1.]*28,
              ram_GiB=[32.]*32, ssd_GiB=[32.]*32)
    hw["work_CU"][3] = 1.25
    for k in (0, 3):
        hw["output_Mbit"][k] = hw["input_Mbit"][k+1] = 2.
    plan = np.zeros((2, 28, 32), bool)
    plan[:, :, 0] = True
    plan[:, 1, 1] = plan[:, 2, 2] = plan[:, 4, 1] = True
    # A complete remote chain, a timeout on the first inter-stage transfer,
    # a timeout before dispatch, then a short local chain in the second GS.
    batch = np.zeros(4, dtype=ROW)
    batch["id"] = np.arange(4)
    batch["uid"] = [1, -2, -3, 4]
    batch["service"] = [0, 1, 0, 9]
    batch["t"] = [1., 3., 5., H+1]
    np.save(folder/"requests.npy", batch)
    sha = sha256(batch).hexdigest()
    external = np.empty(4, dtype=[("seconds", "<f8"), ("uid", "<i8"), ("ap", "u1"), ("service", "u1")])
    external["seconds"] = batch["t"]
    for key in ("uid", "ap", "service"):
        external[key] = batch[key]
    records = [dict(gs=i+1, first=a, count=b-a, tail=i == 2,
                    sha256=sha256(external[a:b]).hexdigest())
               for i, (a, b) in enumerate(((0, 3), (3, 4), (4, 4)))]
    dump(folder/"input.json", dict(records=records, day_offset=0, abi_sha256=sha))
    end = np.array([2., -4.5, -6.5, H+1.375])
    node = np.array([[1, 2, 3], [1, 2, 0], [0, 0, 0], [1, 1, 0]], dtype="u1")
    tick = np.zeros((4, 3, 2))
    tick[0] = [[1.125, 1.125], [1.25, 1.5], [1.625, 1.875]]
    tick[1, :2] = [[3.125, 3.125], [4.375, 0.]]
    tick[3, :2] = [[H+1.125, H+1.125], [H+1.25, H+1.25]]
    np.save(folder/"run_terminal.npy", end)
    np.save(folder/"run_ticks.npy", tick)
    np.save(folder/"run_hosts.npy", node)
    util = np.zeros((2, 168))
    util[0, :3] = np.array([1.375, .125, .125])/H
    util[1, 0] = .25/H
    hold, _ = fees(plan[0], plan[0], hw)
    delay = np.array([1., -1., -1., .375])
    reward = 0.
    with (folder/"run.jsonl").open("x") as f:
        for i, sl in enumerate((slice(0, 3), slice(3, 4))):
            cur = stats(delay[sl])
            raw = -.01*cur["penalized_ms"]-hold
            reward += raw
            f.write(json.dumps(dict(**cur, arm="run", gs=i+1, changed_bits=0, replicas=31,
                    active=0, stage_dispatches=(5, 2)[i], utilization=util[i].tolist(),
                    work_error=0., capacity_error=0., terminal_sha256=sha256(end[sl]).hexdigest(),
                    holding=hold, switch=0., reward_raw=raw))+"\n")
    table(folder/"summary.csv", [dict(**stats(delay), arm="run", request_sha256=sha, gs=2,
          holding=2*hold, switch=0., total_cost=2*hold, changes=0, reward=reward,
          end_active=0, tail_active=0, pending_target=0, dispatches=7)])
    verify(folder, hw, {"run": plan})
    return hw


def test_all_request_denominators_and_clipped_time(tmp_path):
    hw = fixture(tmp_path)
    out = tmp_path/"independent"
    (day, first, second), boundaries = measure(tmp_path, hw, output=out)
    assert not (tmp_path/"inter.csv").exists()
    assert (day["gs"], first["gs"], second["gs"]) == (0, 1, 2)
    assert (day["arrived"], day["timeouts"], day["unfinished_remote"]) == (4, 2, 1)
    assert day["penalized_ms"] == 24375/4
    assert day["inter_ms"] == 625/4 and day["share_pct"] == pytest.approx(100*625/24375)
    assert day["inter1_ms"] == 375/4 and day["inter2_ms"] == 250/4
    assert day["idle_delivered_ms"] == 500/4 and day["idle_full_ms"] == 750/4
    assert day["idle_inter_ms"] == 625/4
    assert day["wire_Mbit"] == 5/4 and day["logical_Mbit"] == 10/4
    assert day["offered_Mbit_hops"] == 6/4
    assert (day["remote_pct"], day["remote_request_pct"]) == (75, 50)
    assert first["inter_ms"] == pytest.approx(625/3) and second["inter_ms"] == 0.
    assert len(boundaries) == 18 and sum(r["all_request_ms"] for r in boundaries) == day["inter_ms"]
    assert boundaries[0]["arrived"] == 2 and boundaries[0]["inter_ms"] == 125.
    assert boundaries[3]["dispatched"] == 0 and boundaries[3]["remote_pct"] is None
    assert boundaries[4]["arrived"] == 0 and boundaries[4]["inter_ms"] is None
    for name, size in (("inter", 3), ("boundaries_inter", 18)):
        with (out/f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == size
    with pytest.raises(ValueError, match="already exist"):
        measure(tmp_path, hw, output=out)


@pytest.mark.parametrize("fault, reason", [
    ("tick", "Trace identity"), ("end", "terminal_sha256"), ("payload", "message"),
    ("source", "inter_ms"), ("verified", "inter")])
def test_rejects_inconsistent_evidence(tmp_path, fault, reason):
    hw = fixture(tmp_path)
    if fault == "tick":
        trace = np.load(tmp_path/"run_ticks.npy", mmap_mode="r+")
        trace[0, 1, 1] -= .05
        trace.flush()
    elif fault == "end":
        end = np.load(tmp_path/"run_terminal.npy", mmap_mode="r+")
        end[-1] -= .01
        end.flush()
    elif fault == "payload":
        hw["input_Mbit"][1] = 1.
    elif fault == "source":
        f = tmp_path/"sources.csv"
        with f.open() as stream:
            data = list(csv.DictReader(stream))
        data[0]["inter_ms"] = 100.
        with f.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    else:
        f = tmp_path/"verified.json"
        record = json.loads(f.read_text())
        record["arms"]["run"]["per_period_ms"][0]["inter"] += .1
        f.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=reason):
        measure(tmp_path, hw)
    assert not (tmp_path/"inter.csv").exists()
