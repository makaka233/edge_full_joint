"""Synthetic clocks and capacities only. No model, compiler or physical GS."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from edge_joint.native7200.validation.environment_b import dump, table
from edge_joint.native7200.validation.environment_b_design import fees
from edge_joint.native7200.validation.environment_b_pair import H, ROW, stats
from edge_joint.native7200.validation.prototype_verify import _busy, _demand, verify


def fixture(folder, fault=None, scalar=False):
    hw = dict(edges=[[0, k] for k in range(1, 32)], link_Mbps_each_direction=[8.]*31,
              services=[list(range(k, k+3)) for k in range(0, 24, 3)]+[[24, 25], [26, 27]],
              work_CU=[15.]+[2.5 if scalar else 5.]*27, input_Mbit=[1.]*28,
              cpu_CU_s=[10.]*32, ap_Mbps=8., stage_ram_GiB=[1.]*28, stage_ssd_GiB=[2.]*28,
              ram_GiB=[4.]*32, ssd_GiB=[8.]*32)
    if not scalar:
        work = np.full((28, 32), 5.)
        work[26, 0] = work[27, 2] = 2.5
        work[0, 6] = 15.
        if fault == "wrong_cost":
            work[27, 2] = 2.
        if fault == "slow":
            work[26, 0] = 4.
        if fault == "timeout":
            work[0, 6] = 1.
        hw["work_by_host_CU"] = work.tolist()
    plan = np.zeros((2, 28, 32), bool)
    plan[:, np.arange(28), (np.arange(28)-26) % 32] = True
    plan[1, 27, 1] = False
    plan[1, 27, 2] = True
    # One carry-in, one cancellation on CPU, one request finishing in the
    # drain, and an unscored arrival that has not completed at the final tick.
    a = np.zeros(4, dtype=ROW)
    a["id"] = np.arange(4)
    a["uid"] = [7, -1, 8, 9]
    a["service"] = [9, 0, 9, 1]
    a["t"] = [H-.25, H+1, 2*H-.25, 2*H+.125]
    sha = sha256(a).hexdigest()
    np.save(folder/"requests.npy", a)
    records = []
    original = np.empty(4, dtype=[("seconds", "<f8"), ("uid", "<i8"), ("ap", "u1"), ("service", "u1")])
    original["seconds"] = a["t"]
    for key in ("uid", "ap", "service"):
        original[key] = a[key]
    for i, (lo, hi) in enumerate(((0, 1), (1, 3), (3, 4))):
        records.append(dict(gs=i+1, first=lo, count=hi-lo, tail=i == 2,
                            sha256=sha256(original[lo:hi]).hexdigest()))
    dump(folder/"input.json", dict(records=records, day_offset=0, abi_sha256=sha))
    ends = np.array([H+.5, -H-2.5, 2*H+.5, 0.])
    np.save(folder/"run_terminal.npy", ends)
    ticks = np.zeros((4, 3, 2))
    ticks[0, :2] = [[H-.125, H-.125], [H+.125, H+.25]]
    ticks[1, 0] = [H+1.125, H+1.25]
    ticks[2, :2] = ticks[0, :2] + H
    hosts = np.array([[1, 3, 0], [7, 0, 0], [1, 3, 0], [0, 0, 0]], "u1")
    if fault == "drain":
        hosts[3, 0] = 1
    if fault != "missing":
        np.save(folder/"run_ticks.npy", ticks)
        np.save(folder/"run_hosts.npy", hosts)
    logs = []
    util = np.zeros((2, 168))
    util[0, 0] = 1.25/(10*H)
    util[1, [0, 2, 6]] = np.array([2.5, 2.5, 12.5])/(10*H)
    if fault == "wrong_clock":
        util[0, 0] = 0.
    for i, sl in enumerate((slice(0, 1), slice(1, 3))):
        cur = stats(np.array([.75, -1., .75])[sl])
        holding, switch = fees(plan[i], plan[max(0, i-1)], hw)
        logs.append(dict(**cur, arm="run", gs=i+1, changed_bits=2*i, replicas=28,
                         active=1, stage_dispatches=1+2*i, utilization=util[i].tolist(),
                         work_error=0., capacity_error=0., terminal_sha256=sha256(ends[sl]).hexdigest(),
                         holding=holding, switch=switch, reward_raw=-.01*cur["penalized_ms"]-holding-switch))
    if fault == "dispatches":
        logs[0]["stage_dispatches"], logs[1]["stage_dispatches"] = 2, 2
    hold = sum(r["holding"] for r in logs)
    table(folder/"summary.csv", [dict(**stats(np.array([.75, -1., .75])), arm="run",
          request_sha256=sha, gs=2, holding=hold, switch=switch, total_cost=hold+switch, changes=1,
          reward=sum(r["reward_raw"] for r in logs), end_active=1, tail_active=1,
          pending_target=0, dispatches=4)])
    with (folder/"run.jsonl").open("x") as f:
        for r in logs:
            f.write(json.dumps(r)+"\n")
    return hw, dict(run=plan)


@pytest.mark.parametrize("scalar", [True, False])
def test_pending_and_cancelled_work(tmp_path, scalar):
    receipt = verify(tmp_path, *fixture(tmp_path, scalar=scalar))
    assert json.loads((tmp_path/"verified.json").read_text()) == receipt
    run = receipt["arms"]["run"]
    assert (run["timeouts"], run["dispatches"], run["tail_active"]) == (1, 4, 1)
    cpu = run["cpu"]
    assert cpu["served_CU"] == pytest.approx(18.75)
    assert cpu["submitted_CU"] == 22.5
    assert cpu["completed_CU"] == 5.
    assert cpu["cancelled_face_CU"] == 15.
    assert cpu["pending_face_CU"] == 2.5
    with (tmp_path/"sources.csv").open() as f:
        mobile, fixed = list(csv.DictReader(f))
    assert float(mobile["stage_completed_CU"]) == 10.
    assert float(fixed["cpu_admitted_CU"]) == 15. and float(fixed["stage_completed_CU"]) == 0.
    with (tmp_path/"cpu_ledger.csv").open() as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == 64
    assert float(ledger[0]["lower_CU"]) == float(ledger[0]["upper_CU"]) == 1.25


def test_busy_intervals_union_and_empty_nodes():
    h = np.array([3, 2, 3, 3, 3])
    t = _busy(h, np.array([3., 1., 1., 2., 7.]), np.array([6., 3., 5., 3., 8.]))
    assert t[3] == 6. and t[2] == 2. and t.sum() == 8.


def test_decimal_cost_aggregated_by_integer_counts():
    work = np.full((28, 32), .1)
    work[5, 7] = 2.35
    demand = _demand(np.full(120000, 5*32+7), work)
    assert demand[7] == demand.sum() == 120000*2.35


@pytest.mark.parametrize("fault,reason", [
    ("wrong_cost", "host work"), ("timeout", "host work"), ("slow", "uncongested"),
    ("wrong_clock", "busy time"), ("dispatches", "dispatch count"),
    ("drain", "drain trace"), ("missing", "Missing CPU trace")])
def test_does_not_certify_bad_traces(tmp_path, fault, reason):
    with pytest.raises(ValueError, match=reason):
        verify(tmp_path, *fixture(tmp_path, fault))
    assert not (tmp_path/"verified.json").exists()
