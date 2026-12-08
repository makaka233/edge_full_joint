"""Verify the completed frozen comparison and summarize matched results."""

from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from comparison.exp116_frozen import run as runner


ROOT = runner.COLD_START_ROOT
METRICS = ("task_e2e", "task_penalized", "p99", "reward", "total", "holding",
           "switch", "changes", "censored", "dropped", "terminal", "severe")
RELIABILITY = ("censored", "dropped", "terminal", "severe")


def audit_restarted_requests(folder, receipt):
    digest = hashlib.sha256()
    requests = censored = completed = 0
    scored = []
    delays = []
    with gzip.open(folder / "requests.jsonl.gz", "rt", encoding="utf-8") as ledger:
        for line in ledger:
            row = json.loads(line)
            identity = [row[k] for k in ("id", "user", "period", "arrival", "service", "access")]
            digest.update(runner.dumps(identity).encode() + b"\n")
            requests += 1
            censored += not row["on_time"]
            scored.append(row["penalized_e2e_seconds"])
            if row["finish"] is not None:
                completed += 1
                delays.append(row["finish"] - row["arrival"])
    metrics = receipt["metrics"]
    assert (requests, censored, completed) == tuple(metrics[k] for k in ("requests", "censored", "completed")), folder
    assert digest.hexdigest() == receipt["request_sha256"], folder
    assert math.isclose(math.fsum(scored) / requests, metrics["task_penalized"], rel_tol=0, abs_tol=1e-10), folder
    assert math.isclose(math.fsum(delays) / completed, metrics["task_e2e"], rel_tol=0, abs_tol=1e-10), folder
    return {"requests": requests, "request_sha256": digest.hexdigest()}


def paired_summary(deltas):
    return {key: dict(n=len(rows), median=median(rows), mean=mean(rows), minimum=min(rows), maximum=max(rows),
                      lower=sum(value < -1e-10 for value in rows), higher=sum(value > 1e-10 for value in rows),
                      tied=sum(abs(value) <= 1e-10 for value in rows)) for key, rows in deltas.items()}


def verify():
    runner.ROOT = ROOT
    preflight = runner.read(ROOT / "resume02.preflight.json")
    registration = ROOT / preflight["registration"]
    assert runner.file_hash(registration) == preflight["registration_sha256"]
    plan = runner.read(registration)
    runner.source_check(plan["source"])
    assert len(plan["jobs"]) == 360
    assert runner.read(ROOT / "progress.json") == dict(jobs_complete=360, accounted_jobs=360,
        cases_with_five_completed=72, registered_jobs=360, physical_GS=60480, gradients=0)
    pairs = defaultdict(dict)
    restarted, exceptions, receipts = {}, [], {}
    by_scheme = defaultdict(list)
    history = defaultdict(list)
    for name, job in plan["jobs"].items():
        folder = runner.job_path(plan, name)
        path = folder / "receipt.json"
        row = runner.read(path)
        scheme, seed = job["scheme"], job["seed"]
        assert all(row[key] == value for key, value in job.items()), name
        assert (row["status"], row["physical_GS"], row["gradients"]) == ("complete", 168, 0), name
        assert row["model"] == plan["models"][str(seed)]["P2" if scheme == "P2" else "P1"], name
        old = plan["historical_receipts"][name]
        assert row["request_sha256"] == old["request_sha256"], name
        assert row["network_calls"]["T"] == (167 if scheme in ("P1", "P3") else 0), name
        assert (row["network_calls"]["S"] == 0) == (scheme == "P3"), name
        assert all((folder / ledger).stat().st_size > 0 for ledger in ("requests.jsonl.gz", "periods.jsonl.gz")), name
        identity = {"path": path.relative_to(ROOT).as_posix(), "sha256": runner.file_hash(path)}
        if name in preflight["retained_receipts"]:
            assert identity == preflight["retained_receipts"][name], name
        if name in preflight["rerouted_jobs"]:
            restarted[name] = audit_restarted_requests(folder, row)
        receipts[name] = identity
        pairs[job["environment"], seed][scheme] = row
        metrics = row["metrics"]
        by_scheme[scheme].append(metrics)
        if any(metrics[key] for key in RELIABILITY):
            exceptions.append(dict(job=name, requests=metrics["requests"], **{key: metrics[key] for key in METRICS}))
        if scheme == "P1":
            history[seed].append({key: metrics[key] - old["metrics"][key] for key in METRICS})
    assert len(pairs) == 72 and len(restarted) == 6
    by_comparator = defaultdict(lambda: defaultdict(list))
    ranked = {}
    family_results = {}
    for key, arms in pairs.items():
        assert set(arms) == set(runner.SCHEMES) and len({row["request_sha256"] for row in arms.values()}) == 1, key
        for scheme, row in arms.items():
            if scheme != "P1":
                for metric in METRICS:
                    by_comparator[scheme][metric].append(arms["P1"]["metrics"][metric] - row["metrics"][metric])
    for metric in ("task_e2e", "task_penalized", "reward", "total"):
        ranked[metric] = dict.fromkeys(runner.SCHEMES, 0)
        for env in plan["environments"]:
            means = {scheme: mean(pairs[env, seed][scheme]["metrics"][metric] for seed in runner.SEEDS)
                     for scheme in runner.SCHEMES}
            best = (max if metric == "reward" else min)(means.values())
            for scheme, value in means.items():
                ranked[metric][scheme] += abs(value - best) <= 1e-10
    for family in dict.fromkeys(p["family"] for p in plan["aliases"]):
        points = [p for p in plan["aliases"] if p["family"] == family]
        family_results[family] = [dict(level=p["level"], environment=p["environment"], schemes={
            scheme: {metric: mean(pairs[p["environment"], seed][scheme]["metrics"][metric] for seed in runner.SEEDS)
                     for metric in METRICS} for scheme in runner.SCHEMES}) for p in points]
    return dict(source=plan["source"], registration=registration.name, trajectories=len(receipts), pairing_groups=len(pairs),
                environment_count=len(plan["environments"]), alias_count=len(plan["aliases"]),
                evaluation_GS=len(receipts)*168, training_GS=0, retained=len(preflight["retained_receipts"]),
                restarted_request_audit=restarted, reliability_exceptions=exceptions, receipt_manifest=receipts,
                scheme_means={scheme: {key: mean(row[key] for row in rows) for key in METRICS}
                              for scheme, rows in by_scheme.items()},
                p1_minus_comparator={scheme: paired_summary(values) for scheme, values in by_comparator.items()},
                current_minus_historical_p1={seed: paired_summary({key: [r[key] for r in rows] for key in METRICS})
                                             for seed, rows in history.items()},
                best_environment_counts=ranked, scenario_levels=family_results)


if __name__ == "__main__":
    report = verify()
    path = ROOT / "completed_audit.json"
    runner.write(path, report)
    print(json.dumps({k: report[k] for k in ("trajectories", "pairing_groups", "environment_count", "evaluation_GS")}))
