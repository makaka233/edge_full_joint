"""Synthetic event ledgers only. No simulation, model or compiled target is needed."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from edge_joint.native7200.validation.city_verify import verify
from edge_joint.native7200.validation.environment_b import dump, table
from edge_joint.native7200.validation.environment_b_design import fees
from edge_joint.native7200.validation.environment_b_pair import H, ROW, stats


def fixture(folder, *, trace=False, fault=None):
    # Synthetic star and unit jobs, independent of all research configurations.
    hw = dict(edges=[[0, k] for k in range(1, 32)], link_Mbps_each_direction=[100.]*31,
              services=[list(range(k, k+3)) for k in range(0, 24, 3)]+[[24, 25], [26, 27]],
              work_CU=[1.]*28, input_Mbit=[1.]*28, cpu_CU_s=[10.]*32,
              stage_ram_GiB=[1.]*28, stage_ssd_GiB=[2.]*28,
              ram_GiB=[4.]*32, ssd_GiB=[8.]*32)
    # The only mobile request arrives in GS 1 but uses the newly deployed
    # second stage in GS 2. The single device request expires on its uplink.
    a = np.zeros(3, dtype=ROW)
    a["id"] = np.arange(3)
    a["uid"] = [7, -1, 8]
    a["service"] = [9, 0, 1]
    a["t"] = [H-.25, H+1, 2*H+.125]
    sha = sha256(a).hexdigest()
    np.save(folder/"requests.npy", a)
    records = []
    original = np.empty(3, dtype=[("seconds", "<f8"), ("uid", "<i8"), ("ap", "u1"), ("service", "u1")])
    original["seconds"] = a["t"]+23*86400
    for k in ("uid", "ap", "service"):
        original[k] = a[k]
    for i in range(3):
        records.append(dict(gs=i+1, first=i, count=1, tail=i == 2,
                            sha256=sha256(original[i:i+1]).hexdigest()))
    if fault == "source":
        records[2]["sha256"] = "bad"
    dump(folder/"input.json", dict(records=records, day_offset=23, abi_sha256=sha,
                                    external_sha256=sha256(original).hexdigest()))
    plan = np.zeros((2, 28, 32), bool)
    plan[:, np.arange(28), (np.arange(28)-26) % 32] = True
    plan[1, 27, 1] = False
    plan[1, 27, 2] = True
    ends = np.array([H+.5, -H-2.5, 0.])
    if fault == "deadline":
        ends[1] += .1
    np.save(folder/"run_terminal.npy", ends)
    if trace:
        ticks = np.zeros((3, 3, 2))
        ticks[0, :2] = [[H-.125, H-.125], [H+.125, H+.25]]
        hosts = np.zeros((3, 3), "u1")
        hosts[0] = [1, 2 if fault == "host" else 3, 0]
        np.save(folder/"run_ticks.npy", ticks)
        np.save(folder/"run_hosts.npy", hosts)
    logs = []
    for i in range(2):
        cur = stats(np.array([.75 if i == 0 else -1.]))
        holding, switch = fees(plan[i], plan[max(0, i-1)], hw)
        logs.append(dict(**cur, arm="run", gs=i+1, changed_bits=2*i, replicas=28,
                         active=int(i == 0), stage_dispatches=1,
                         terminal_sha256=sha256(ends[i:i+1]).hexdigest(),
                         holding=holding, switch=switch, reward_raw=-.01*cur["penalized_ms"]-holding-switch))
    hold = sum(r["holding"] for r in logs)
    row = dict(**stats(np.array([.75, -1.])), arm="run", request_sha256=sha, gs=2,
               holding=hold, switch=switch, total_cost=hold+switch, changes=1,
               reward=sum(r["reward_raw"] for r in logs), end_active=0, tail_active=1,
               pending_target=0, dispatches=2, extra="ignored")
    if fault in ("active", "switch", "reward_raw"):
        logs[0][fault] += 1
    if fault == "terminal":
        logs[0]["terminal_sha256"] = "bad"
    if fault == "p99_completed_ms":
        row[fault] -= 1
    if fault == "coverage":
        plan[1, 27] = False
    if fault == "ram":
        hw["ram_GiB"][2] = .05
    table(folder/"summary.csv", [row])
    with (folder/"run.jsonl").open("x") as f:
        for r in logs:
            f.write(json.dumps(r)+"\n")
    return hw, dict(run=plan)


@pytest.mark.parametrize("trace", [False, True])
def test_end_to_end_with_timeout_and_carry_over(tmp_path, trace):
    receipt = verify(tmp_path, *fixture(tmp_path, trace=trace))
    assert json.loads((tmp_path/"verified.json").read_text()) == receipt
    assert (receipt["target_requests"], receipt["tail_requests"]) == (2, 1)
    run = receipt["arms"]["run"]
    assert run["timeouts"] == 1 and run["penalized_ms"] == 6125
    assert run["completed_ms"] == run["p99_completed_ms"] == 750
    with (tmp_path/"sources.csv").open() as f:
        mobile, fixed = list(csv.DictReader(f))
    assert mobile["source"] == "mobile" and fixed["source"] == "fixed"
    assert float(mobile["work_CU"]) == 2 and float(fixed["work_CU"]) == 3
    assert fixed["p99_completed_ms"] == "" and float(fixed["penalized_ms"]) == 11500
    if trace:
        assert float(mobile["cpu_ms"]) == 500 and float(mobile["network_ms"]) == 250
        assert float(fixed["penalty_ms"]) == 10000
        assert run["per_period_ms"][1]["wireless"] == 1500
    else:
        assert fixed["network_ms"] == "" and run["per_period_ms"] == []


@pytest.mark.parametrize("fault,description", [
    ("source", "External fingerprint"), ("deadline", "Terminal clock"),
    ("active", "active"), ("terminal", "terminal_sha256"),
    ("switch", "switch"), ("reward_raw", "reward_raw"),
    ("p99_completed_ms", "p99_completed_ms"), ("host", "Ineligible dispatch"),
    ("coverage", "coverage"), ("ram", "ram_GiB")])
def test_invalid_ledger_has_no_pass_receipt(tmp_path, fault, description):
    with pytest.raises(ValueError, match=description):
        verify(tmp_path, *fixture(tmp_path, trace=True, fault=fault))
    assert not (tmp_path/"verified.json").exists()
