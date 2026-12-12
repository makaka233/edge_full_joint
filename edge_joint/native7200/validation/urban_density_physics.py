"""Cold-window Q/M deployment replay against locked A/B score controls."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from ..configuration import digest
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_design import legal
from .environment_b_pair import H, S_FILE, S_SHA, require
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_profile import city_profile
from .urban_review import CASES
from .urban_score_audit import matrix
from .urban_score_physics import _day, _runtime

ROOT = RESULTS / "URBAN_D_DENSITY_20261213"
OLD = RESULTS / "URBAN_D_SCORE_20261213"
PHYSICAL_SHA = "913c8fc0956df3cba32dbdb589fda423027b2849e99987d691171bdd15df11b0"
SCORES_SHA = "df143c3256025388618c07632184af0383c6d3ba68793e8389560cf375b67894"
SEEDS = (13, 14)
MODES = ("mean", "sample")
ARMS = tuple(f"s{s}_{a}_{m}" for s in SEEDS for a in "QM" for m in MODES)
PAIRED = ("key", "main_external_sha256", "request_sha256", "arrived", "tail_requests")


def _validate(cases, hw):
    require(set(cases) == set(dict(CASES)), "Expected both days")
    for day, runs in cases.items():
        require(set(runs) == set(ARMS), f"Wrong arm budget for day {day}")
        for name, x in runs.items():
            require(isinstance(x, np.ndarray) and legal(x, hw), f"Illegal layout {day} {name}")
            require(x.sum() == runs[name.replace("_Q_", "_M_")].sum(), "Unequal Q/M counts")


def _archive(source, hw):
    """Bind each historical result to its scored matrix and random key, without training."""
    old = json.loads(_sealed(OLD/"physical/physical.json", PHYSICAL_SHA))
    scores = json.loads(_sealed(OLD/"completed/summary.json", SCORES_SHA))
    require(old["status"] == "PASS" and old["source"] == source and old["training_updates"] == 0
            and old["simulation_seconds"] == H and old["tail_seconds"] == 1.50001
            and old["latency_unit"] == "ms" and scores["status"] == "verified",
            "Historical runtime or frozen model mismatch")
    index = {(r["day"], r["arm"]): r for r in old["rows"]}
    require(len(index) == len(old["rows"]) == 26, "Incomplete historical results")
    references = []
    for day, key in CASES:
        ref = index[day, "ref"]
        require(ref["key"] == key, "Wrong reference key")
        for seed in SEEDS:
            name = f"s{seed}_day{day}_p0.json"
            meta = json.loads(_sealed(OLD/"completed"/name, scores["hashes"][name]))
            require((meta["seed"], meta["day"], meta["period"]) == (seed, day, 0)
                    and meta["input"]["key"] == key, "Wrong score archive")
            for a in "AB":
                first = meta["samples"][a][0]
                require(first["key"] == 10000*seed + day*100, "Wrong historical draw")
                for mode, action in zip(MODES, (meta["means"][a], first)):
                    r = index[day, f"s{seed}_{a}_{mode}"]
                    require(legal(matrix(action), hw) and r["matrix_sha256"] == action["matrix_sha256"]
                            and r["replicas"] == action["replicas"]
                            and all(r[k] == ref[k] for k in PAIRED), "Unpaired historical deployment")
                    references.append(r)
    return old["commit"], references, {day: index[day, "ref"] for day, _ in CASES}


def _compare(rows, references):
    all_rows = rows + references
    index = {(r["day"], r["arm"]): r for r in all_rows}
    require(len(index) == len(all_rows) == 34, "Missing or repeated result")
    counts = {mode: dict.fromkeys("MAB", 0) for mode in MODES}
    pairs = []
    for day, key in CASES:
        for seed in SEEDS:
            for mode in MODES:
                q = index[day, f"s{seed}_Q_{mode}"]
                for control in "MAB":
                    other = index[day, f"s{seed}_{control}_{mode}"]
                    require(q["key"] == key and all(q[k] == other[k] for k in PAIRED),
                            "Unpaired external inputs")
                    require(control != "M" or q["replicas"] == other["replicas"], "Q/M density mismatch")
                    passed = (q["reward_raw"] > other["reward_raw"]
                              and q["penalized_ms"] < other["penalized_ms"]
                              and q["timeouts"] <= other["timeouts"]
                              and q["p99_completed_ms"] is not None and other["p99_completed_ms"] is not None
                              and q["p99_completed_ms"] <= other["p99_completed_ms"])
                    counts[mode][control] += int(passed)
                    row = dict(day=day, key=key, seed=seed, mode=mode, control=control, passed=passed,
                               request_sha256=q["request_sha256"], arrived=q["arrived"])
                    for field in ("replicas", "reward_raw", "completed_ms", "penalized_ms",
                                  "p99_completed_ms", "timeouts", "holding", "switch", "total_cost",
                                  "end_active", "pending_target"):
                        x, y = q[field], other[field]
                        row["Q_"+field], row["control_"+field] = x, y
                        row["delta_"+field] = None if x is None or y is None else x-y
                    pairs.append(row)
    return counts, pairs


def run(out: Path, cases: dict[int, dict[str, np.ndarray]]) -> dict:
    """Run 18 independent engines. The 16 matched A/B controls cost no new GS."""
    started = time.perf_counter()
    require(ROOT.resolve() in out.resolve().parents and
            all(not (out/p).exists() for p in ("physics", "physical.json", "physical_pairs.csv")),
            "Fresh density replay path required")
    city = city_profile()
    hw = city["hardware"]
    _validate(cases, hw)
    receipt = json.loads(_sealed(STUDY/"receipt.json", RECEIPT_SHA))
    lib, weights, source = _runtime(receipt, city)
    archive_commit, references, prior = _archive(source, hw)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    root = out / "physics"
    root.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(_day, root, day, key, {a: cases[day][a] for a in ARMS}, city,
                            receipt, lib, weights.copy(), None) for day, key in CASES]
        results = [job.result() for job in jobs]
    rows = [r for records, _ in results for r in records]
    require(len(rows) == 18 and digest(S_FILE) == S_SHA, "Budget or scheduler changed")
    for r in rows:
        day, arm = r["day"], r["arm"]
        ref = prior[day]
        require(all(r[k] == ref[k] for k in PAIRED), "Different historical inputs")
        if arm == "ref":
            require(all(r[k] == ref[k] for k in ("matrix_sha256", "terminal_sha256", "hosts_sha256",
                                                  "ticks_sha256")), "Different reference trajectory")
        else:
            require(sha256(cases[day][arm].tobytes()).hexdigest() == r["matrix_sha256"],
                    "Executed layout does not match the registered matrix")
    counts, pairs = _compare(rows, references)
    table(out/"physical_pairs.csv", pairs)
    result = dict(status="PASS", commit=commit, source=source, gs=len(rows), simulation_seconds=H,
                  tail_seconds=1.50001, latency_unit="ms", training_updates=0, rows=rows,
                  archive=dict(commit=archive_commit, physical_sha256=PHYSICAL_SHA,
                               scores_sha256=SCORES_SHA, folder=OLD.relative_to(PROJECT).as_posix()),
                  references=references, reference_checks=[check for _, check in results],
                  distinct_requests=sum(records[0]["arrived"] for records, _ in results),
                  scored_requests=sum(r["arrived"] for r in rows), archived_gs=len(references),
                  pass_counts=counts, pairs_per_control_per_mode=4, seconds=time.perf_counter()-started)
    dump(out/"physical.json", result)
    print("DENSITY_PAIRED_COUNTS", counts, flush=True)
    return result
