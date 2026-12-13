"""Compare sealed historical windows. No generation, training or simulator entry."""
import json

import numpy as np

from ..paths import RESULTS
from .environment_b_design import legal
from .environment_b_pair import H, require
from .urban_graph_history import _sealed
from .urban_profile import city_profile
from .urban_review import CASES
from .urban_score_audit import matrix, SCORES_SHA

ROOT = RESULTS / "URBAN_D_DENSITY_20261213"
OLD = RESULTS / "URBAN_D_SCORE_20261213"
PHYSICAL_SHA = "913c8fc0956df3cba32dbdb589fda423027b2849e99987d691171bdd15df11b0"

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
