"""Verify independent scheduling rollouts and export their original window series."""
import argparse
import csv
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from research.S_LATENCY.replay import PAIRED_FIELDS


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_arm(folder):
    metrics = read(folder / "metrics.json")
    flows = read(folder / "flows.json")
    rows = [json.loads(line) for line in (folder / "periods.jsonl").read_bytes().splitlines()]
    identity = hashlib.sha256()
    pack = struct.Struct("<QQIIdI").pack
    latencies = []
    with gzip.open(folder / "requests.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            identity.update(pack(item["id"], item["user"], item["access"], item["service"],
                                 item["arrival"], item["period"]))
            latencies.append(item["penalized_e2e_seconds"])
    if identity.hexdigest() != flows["request_identity_sha256"]:
        raise ValueError(f"{folder}: request identities or ledger order changed")
    latencies = np.asarray(latencies)
    if len(latencies) != metrics["requests"] or metrics["requests"] != sum(r["requests"] for r in rows):
        raise ValueError(f"{folder}: physical reports have different cohort sizes")
    np.testing.assert_allclose([latencies.mean(), np.quantile(latencies,.99), np.mean([r["reward_raw"] for r in rows])],
                               [metrics["task_penalized"], metrics["p99"], metrics["reward"]], rtol=0, atol=1e-10)
    return metrics, flows, rows, latencies


def summarize(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    totals, windows, comparisons = [], [], []
    for case in args.cases:
        case_name, policies = case["case"], case["policies"]
        arms = {name:load_arm(Path(path)) for name,path in policies.items()}
        ref_metric, ref_flows, ref_rows, _ = arms["P3"]
        for name, (metrics, flows, rows, delays) in arms.items():
            if len(rows)!=len(ref_rows) or flows!=ref_flows:
                raise ValueError(f"{case_name}/{name}: different external request population or horizon")
            control = name not in case.get("autonomous", [])
            matches = sum(all(a[k] == b[k] for k in PAIRED_FIELDS) for a,b in zip(rows,ref_rows,strict=True))
            if control and matches != len(rows):
                raise ValueError(f"{case_name}/{name}: fixed D/T matched conditions failed")
            totals.append(dict(case=case_name, policy=name, requires_matched_dt=control, matched_dt_windows=matches, periods=len(rows),
                               requests=len(delays), completed=metrics["completed"],
                               mean_ms=1000*metrics["task_penalized"], P99_ms=1000*metrics["p99"],
                               raw_reward=metrics["reward"], fees=metrics["total"], changes=metrics["changes"],
                               censored=metrics["censored"], dropped=metrics["dropped"], terminal=metrics["terminal"],
                               severe=metrics["severe"], worst_reward=metrics["worst_reward"],
                               request_sha256=flows["request_identity_sha256"]))
            for r in rows:
                windows.append(dict(case=case_name, policy=name, **{k:r[k] for k in (
                    "period","requests","completed","e2e_penalized","p99","reward_raw","censored",
                    "drops","backlog_in","backlog_out","action","holding_cost","switch_cost")}))
            for reference in ("P3", "Calibrated", "Initial"):
                if name == reference or reference not in arms:
                    continue
                m, _, baseline, times = arms[reference]
                delta = delays - times
                daily = []
                for i in range(0,len(rows),12):
                    x, y = rows[i:i+12], baseline[i:i+12]
                    daily.append(sum((r["e2e_penalized"]-s["e2e_penalized"])*r["requests"]
                                     for r,s in zip(x,y,strict=True)) / sum(r["requests"] for r in x))
                differences = [r["e2e_penalized"] - s["e2e_penalized"] for r,s in zip(rows,baseline,strict=True)]
                comparisons.append(dict(case=case_name, policy=name, reference=reference,
                    mean_delta_ms=1000*float(delta.mean()), P99_delta_ms=1000*(metrics["p99"]-m["p99"]),
                    reward_delta=metrics["reward"]-m["reward"], fees_delta=metrics["total"]-m["total"],
                    winning_windows=sum(d < 0 for d in differences), windows=len(rows),
                    winning_days=sum(d < 0 for d in daily), day_blocks=len(daily),
                    improved_requests=int(np.count_nonzero(delta < -1e-8)),
                    worsened_requests=int(np.count_nonzero(delta > 1e-8))))
    write(root/"summary.csv",totals)
    write(root/"raw_windows.csv",windows)
    write(root/"paired_comparison.csv",comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
        help='JSON list of {"case": name, "policies": {"P3": folder, ...}, "autonomous": [names]}')
    parser.add_argument("--output", type=Path, required=True)
    options=parser.parse_args()
    options.cases=read(options.manifest)
    summarize(options)
