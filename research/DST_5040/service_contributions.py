"""Attribute matched layout latency changes to request services, with equal weight per seed."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
from struct import Struct

from research.DST_5040.summarize_layout_controls import CASES, CONTRASTS, SEEDS, extract, read, write_csv
from scripts.prepare_joint_inputs import PROJECT

COMPARISONS = ("expand_preserve_current", "positions_at_low_count",
               "expand_historical_positions", "positions_at_high_count")
ARMS = tuple(dict.fromkeys(arm for name in COMPARISONS for arm in CONTRASTS[name]))
# No decimal rounding of request arrival times. Fields have the same format across arms and seeds.
REQUEST_ID = Struct(">QQdHHH")


def request_key(row):
    return row["id"], row["user"], row["arrival"], row["access"], row["service"], row["period"]


def matched_seed(root, case, seed, chains):
    folder = root / case / str(seed)
    registration = read(folder / "registration.json")
    model = registration["model"]
    if (model["seed"], model["training_gs"]) != (seed, 1712):
        raise ValueError(f"Unexpected frozen model in {folder}")
    metrics = {arm: extract(folder, arm, registration) for arm in ARMS}
    counts = Counter()
    sums = {arm: Counter() for arm in ARMS}
    censored = {arm: Counter() for arm in ARMS}
    unique = set()
    identity = sha256()
    with ExitStack() as stack:
        streams = [stack.enter_context(gzip.open(folder / arm / "requests.jsonl.gz", "rt")) for arm in ARMS]
        for lines in zip(*streams, strict=True):
            rows = [json.loads(line) for line in lines]
            key = request_key(rows[0])
            if any(request_key(row) != key for row in rows[1:]) or key[0] in unique:
                raise ValueError(f"Unmatched or duplicated request {key[0]} in {folder}")
            unique.add(key[0])
            identity.update(REQUEST_ID.pack(*key))
            service = rows[0]["service"]
            if service < 0 or service >= len(chains):
                raise ValueError(f"Unknown service {service} in {folder}")
            counts[service] += 1
            for arm, row in zip(ARMS, rows):
                score = row["penalized_e2e_seconds"] * 1000
                if not math.isfinite(score) or score < 0:
                    raise ValueError(f"Invalid request latency in {folder}/{arm}")
                sums[arm][service] += score
                if not row["on_time"]:
                    censored[arm][service] += 1
    n = counts.total()
    results = []
    for arm, m in metrics.items():
        if (not n or n != m["requests"] or censored[arm].total() != m["censored"]
                or not math.isclose(sums[arm].total() / n, m["e2e_ms"], abs_tol=1e-8)):
            raise ValueError(f"Request totals differ from frozen metrics in {folder}/{arm}")
    for comparison in COMPARISONS:
        before, after = CONTRASTS[comparison]
        for service, count in sorted(counts.items()):
            saved_ms = sums[before][service] - sums[after][service]
            results.append(dict(case=case, comparison=comparison, seed=seed, request_service_id=service,
                                stages="|".join(map(str, chains[service])), n=count, requests=n,
                                benefit_ms_of_all=saved_ms / n, within_service_gain_ms=saved_ms / count,
                                censored_before=censored[before][service], censored_after=censored[after][service]))
    return results, identity.digest()


def run(root, output):
    chains = read(PROJECT / "configs/world.json")["services"]
    individual = []
    for case in CASES:
        identities = set()
        for seed in SEEDS:
            rows, identity = matched_seed(root, case, seed, chains)
            identities.add(identity)
            individual.extend(rows)
        if len(identities) != 1:
            raise ValueError(f"Request identities differ across seeds on {case}")
    by_service = defaultdict(list)
    for row in individual:
        key = (row["case"], row["comparison"], row["request_service_id"])
        by_service[key].append(row)
    summary = []
    for (case, comparison, service), rows in by_service.items():
        if {row["seed"] for row in rows} != set(SEEDS):
            raise ValueError("Incomplete five-seed service contrast")
        gains = [row["benefit_ms_of_all"] for row in rows]
        first = rows[0]
        summary.append(dict(case=case, comparison=comparison, request_service_id=service,
                            stages=first["stages"], n=first["n"], requests=first["requests"],
                            request_share=first["n"] / first["requests"], benefit_ms_of_all=mean(gains),
                            within_service_gain_ms=mean(row["within_service_gain_ms"] for row in rows),
                            improved_seeds=sum(gain > 0 for gain in gains), median_contribution_ms=median(gains),
                            censored_before=sum(r["censored_before"] for r in rows),
                            censored_after=sum(r["censored_after"] for r in rows),
                            min_contribution_ms=min(gains), max_contribution_ms=max(gains)))
    total_gain = Counter()
    for row in summary:
        total_gain[row["case"], row["comparison"]] += row["benefit_ms_of_all"]
    for row in summary:
        total = total_gain[row["case"], row["comparison"]]
        row["joint_gain_ms"] = total
        row["share_of_net_gain"] = row["benefit_ms_of_all"] / total if abs(total) > .01 else None
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "service_contribution_by_seed.csv", individual)
    write_csv(output / "service_contribution.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Frozen layout experiment containing A and test2")
    parser.add_argument("--output", required=True, type=Path, help="Destination directory for the paired CSVs")
    options = parser.parse_args()
    run(options.root, options.output)
