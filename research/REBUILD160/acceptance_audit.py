"""Read-only audit of frozen REBUILD160 acceptance populations.

Usage: python -B research/REBUILD160/acceptance_audit.py --run RUN_DIRECTORY
Supports acceptance/<seed>/ and acceptance/ full-population runs. This module
never imports the environment, loads weights, generates actions, or runs a step.
"""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.deployment_feedback import outcome

TAG = re.compile(r"^(\d+)-(initial|final|repeat)$")
PERIODS, PERIOD_SECONDS = 168, 7200


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def divide(a, b):
    return a/b if a is not None and b is not None and b > 0 else None


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def csv_dump(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, keys)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in rows)


def audit_row(row, model_seed, group, source, complete_file):
    """Conservation and terminal semantics; no inference from an unseen suffix."""
    steps = row.get("steps", [])
    horizon = 4 if group == "repeat" else PERIODS
    scenario = row.get("seed")
    draw = row.get("draw", row.get("rep", 0))
    errors = []
    status = row.get("status", "interrupted")
    result = dict(model_seed=model_seed, group=group, scenario=scenario, draw=draw,
                  expected=True, source=source, source_is_complete_batch=complete_file,
                  registered_horizon=horizon, recorded_horizon=row.get("horizon"), status=status,
                  steps=len(steps), policy_decisions=sum(bool(s.get("policy_called")) for s in steps),
                  tail_steps=sum(not bool(s.get("policy_called", True)) for s in steps),
                  result_resolved=False, audit_ok=False, audit_errors=errors)
    if not steps:
        result.update(status="not_started", seconds=0., physical_periods_elapsed=0.,
                      full_arrival_periods_elapsed=0, arrivals=0, completed=0, pending=0,
                      observed_residence_seconds=0., completed_delay_seconds=0., unfinished_age_seconds=0.,
                      observed_residence_per_arrival_s=None, completed_requests_mean_s=None,
                      natural_end_to_end_mean_s=None, native_protection=False, severe=None,
                      observed_below_1s=None, nonrisk_complete_observation_below_1s=False,
                      naturally_settled=False, observation_horizon_completed=False)
        if row.get("calls", 0) != 0 or row.get("arrivals", 0) != 0:
            errors.append("empty trajectory has nonzero counters")
        result["audit_ok"] = not errors
        return result
    last = steps[-1].get("report", {})
    seconds, arrived, completed, pending, delay, age = [finite(last.get(key)) for key in
                                                       ("time", "arrived", "completed", "pending", "delay", "age")]
    area = delay+age if delay is not None and age is not None else None
    observed, conditional = divide(area, arrived), divide(delay, completed)
    try:
        if row.get("horizon") != horizon:
            raise ValueError("trajectory horizon differs from the registered population")
        checked = outcome(steps, horizon)
        if checked.status != status:
            raise ValueError(f"recorded status {status} differs from audited {checked.status}")
        if row.get("calls") != len(steps) or row.get("rep", draw) != draw:
            raise ValueError("call count or draw identity mismatch")
        if row.get("terminal") != (status in ("risk", "settled")):
            raise ValueError("terminal flag disagrees with the physical outcome")
        if row.get("failed") != checked.failure:
            raise ValueError("failed flag disagrees with the physical outcome")
        if row.get("delay") != checked.delay:
            raise ValueError("saved natural-settlement latency is missing, wrong or reported before settlement")
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (arrived, completed, pending)):
            raise ValueError("request counts are not nonnegative integers")
        if (arrived != completed+pending or arrived != row.get("arrivals") or completed != row.get("completed")
                or pending != row.get("pending") or row.get("reason") != checked.reason
                or not math.isclose(seconds, row["seconds"], rel_tol=0, abs_tol=1e-8)
                or not math.isclose(area, row["area"], rel_tol=1e-8, abs_tol=1e-6)):
            raise ValueError("final trajectory counters disagree with the last physical report")
        if row.get("sum_s") is not None and not math.isclose(row["sum_s"], observed, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("saved A/N differs from observed residence")
        severe = status == "risk" or area >= 10*arrived
        if bool(row.get("severe")) != severe:
            raise ValueError("severe label differs from native risk or A/N >= 10s rule")
        for index, step in enumerate(steps):
            report = step["report"]
            if not all(finite(report.get(k)) is not None and report[k] >= 0 for k in ("delay", "age")):
                raise ValueError("negative or nonfinite completed delay or unfinished age")
            if not all(isinstance(report.get(k), int) and not isinstance(report[k], bool) and report[k] >= 0
                       for k in ("arrived", "completed", "pending")):
                raise ValueError("intermediate request counters are not nonnegative integers")
            if step.get("period") != index or bool(step.get("policy_called")) != (index < PERIODS):
                raise ValueError("period order or natural-settlement policy-call flag is inconsistent")
            packed = bytes.fromhex(step["packed"])
            if len(packed) != 88:
                raise ValueError("deployment does not contain 704 bits")
            counts = [int.from_bytes(packed[4*i:4*i+4], "big").bit_count() for i in range(22)]
            policy = step["policy"]
            if (min(counts) < 1 or counts != step["copies"] or counts != policy["counts"]
                    or step["packed"] != policy["emitted"]):
                raise ValueError("matrix coverage/counts/emitted evidence disagree")
            if index < PERIODS:
                expected_key = [16006 if group == "repeat" else 16005, scenario, index, draw]
                if policy.get("key") != expected_key:
                    raise ValueError("policy random key differs from the registered scenario, period or draw")
            elif step.get("held_from_period") != PERIODS-1 or step["packed"] != steps[PERIODS-1]["packed"]:
                raise ValueError("natural settlement did not retain the final deployment")
            if "service_counts" in step and sum(step["service_counts"]) != step["report"]["arrived"]:
                raise ValueError("service arrivals do not sum to total arrivals")
            if "service_delay" in step and not math.isclose(sum(step["service_delay"]), step["report"]["delay"],
                                                             rel_tol=1e-8, abs_tol=1e-5):
                raise ValueError("service completion delays do not sum to total completion delay")
        if status == "settled" and (len(steps) < PERIODS or pending or age or not last["done"]):
            raise ValueError("false natural-settlement claim")
        if status == "risk" and (last["done"] or steps[-1]["risk"]["reason"] not in (1, 2, 3)):
            raise ValueError("risk outcome lacks a native protective-stop reason")
    except (KeyError, TypeError, ValueError, ArithmeticError, IndexError) as exc:
        errors.append(str(exc))
    verified = not errors
    settled = verified and status == "settled"
    resolved = verified and status in ("settled", "risk", "window")
    result.update(audit_ok=verified, result_resolved=resolved, seconds=seconds,
                  physical_periods_elapsed=divide(seconds, PERIOD_SECONDS),
                  full_arrival_periods_elapsed=min(PERIODS, int(seconds//PERIOD_SECONDS)) if seconds is not None else None,
                  arrivals=arrived, completed=completed, pending=pending,
                  observed_residence_seconds=area, completed_delay_seconds=delay, unfinished_age_seconds=age,
                  observed_residence_per_arrival_s=observed, completed_requests_mean_s=conditional,
                  native_reason=steps[-1].get("risk", {}).get("reason"), native_protection=status == "risk",
                  severe=(status == "risk" or area >= 10*arrived) if area is not None and arrived is not None else None,
                  observed_below_1s=observed < 1 if observed is not None else None,
                  nonrisk_complete_observation_below_1s=bool(verified and status in ("window", "settled")
                                                          and observed is not None and observed < 1),
                  naturally_settled=settled, natural_end_to_end_mean_s=observed if settled else None,
                  observation_horizon_completed=verified and status in ("window", "settled"),
                  tail_seconds=max(0., seconds-PERIODS*PERIOD_SECONDS) if seconds is not None else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if run.name == "acceptance":
        run = run.parent
    elif run.parent.name == "acceptance":
        run = run.parent.parent
    training = json.loads((run/"status.json").read_bytes())
    config = training["config"]
    if config.get("experiment") != "REBUILD160":
        raise ValueError("expected a REBUILD160 training run")
    sources, metadata, issues, candidates = [], [], [], defaultdict(list)
    acceptance = run/"acceptance"
    folders = [acceptance]+sorted(path for path in acceptance.glob("*") if path.is_dir())
    for folder in folders:
        recorded = None
        if (folder/"status.json").exists():
            path = folder/"status.json"
            try:
                recorded = json.loads(path.read_bytes())
                metadata.append(dict(folder=str(folder.relative_to(run)), state=recorded.get("state"),
                                     evaluation_seed=recorded.get("evaluation_seed"), version=recorded.get("version"),
                                     training_version=recorded.get("training_version"), current=recorded.get("current")))
                if recorded.get("config") != config:
                    issues.append(dict(source=str(path.relative_to(run)), error="acceptance config differs from training"))
                if recorded.get("version", {}).get("engine") != training["version"]["engine"]:
                    issues.append(dict(source=str(path.relative_to(run)), error="simulation engine hash differs from training"))
                for filename in ("agents/deployment/actor.py", "agents/deployment/distribution.py"):
                    old = training["version"].get("source", {}).get(filename)
                    new = recorded.get("version", {}).get("source", {}).get(filename)
                    if old != new:
                        issues.append(dict(source=str(path.relative_to(run)), error="policy source changed: "+filename,
                                           training_sha256=old, evaluation_sha256=new))
                for seed, value in recorded.get("initial", {}).items():
                    if value != training.get("initial", {}).get(seed):
                        issues.append(dict(source=str(path.relative_to(run)), error="random initialization fingerprint differs", model_seed=seed))
                sources.append(dict(path=str(path.relative_to(run)), sha256=digest(path), kind="status"))
            except (json.JSONDecodeError, OSError) as exc:
                issues.append(dict(source=str(path.relative_to(run)), error="unreadable status snapshot: "+str(exc)))
        complete_tags = set()
        files = [(path, True) for path in sorted(folder.glob("*.json")) if TAG.fullmatch(path.stem)]
        if (folder/"latest.json").exists():
            files.append((folder/"latest.json", False))
        for path, complete in files:
            try:
                raw = path.read_bytes()
                saved = json.loads(raw)
                tag = path.stem if complete else saved["tag"]
                match = TAG.fullmatch(tag)
                if not match or (not complete and tag in complete_tags):
                    continue
                if complete:
                    complete_tags.add(tag)
                model_seed, group = int(match[1]), match[2]
                source = str(path.relative_to(run))
                sources.append(dict(path=source, sha256=hashlib.sha256(raw).hexdigest(), kind="complete_batch" if complete else "latest_snapshot"))
                for row in saved["rows"]:
                    item = audit_row(row, model_seed, group, source, complete)
                    candidates[model_seed, group, item["scenario"], item["draw"]].append(item)
            except (json.JSONDecodeError, KeyError, OSError) as exc:
                issues.append(dict(source=str(path.relative_to(run)), error="unreadable result snapshot: "+str(exc)))
    expected = {}
    for seed in config["seeds"]:
        for group in ("initial", "final", "repeat"):
            population = [(config["repeat"], draw) for draw in range(0, 16, 2)] if group == "repeat" else [(s, 0) for s in config["acceptance"]]
            for scenario, draw in population:
                expected[seed, group, scenario, draw] = 4 if group == "repeat" else PERIODS
    rows, incomplete, nonsettled, duplicate_sources = [], [], [], []
    for key, horizon in expected.items():
        found = candidates.pop(key, [])
        if len(found) == 1:
            item = found[0]
        else:
            item = dict(model_seed=key[0], group=key[1], scenario=key[2], draw=key[3], expected=True,
                        registered_horizon=horizon, status="ambiguous_duplicate" if found else "missing",
                        result_resolved=False, audit_ok=False, audit_errors=[], source=None)
            if found:
                duplicate_sources.append(dict(key=list(key), candidates=found))
                issues.append(dict(key=list(key), error="multiple independent source files for one registered trajectory; none selected"))
        rows.append(item)
        if not item["result_resolved"]:
            incomplete.append(dict(model_seed=key[0], group=key[1], scenario=key[2], draw=key[3],
                                   status=item["status"], source=item.get("source"), pending=item.get("pending"),
                                   reason="missing/ambiguous/invalid/in-progress result", audit_errors=item.get("audit_errors", [])))
        if not item.get("naturally_settled", False):
            nonsettled.append(dict(model_seed=key[0], group=key[1], scenario=key[2], draw=key[3],
                                  status=item["status"], pending=item.get("pending"), seconds=item.get("seconds"),
                                  four_period_window_expected=key[1] == "repeat"))
    for key, values in candidates.items():
        issues.append(dict(key=list(key), error="trajectory outside the preregistered acceptance population"))
        for item in values:
            rows.append(item | {"expected": False})
    groups, outcome_groups = [], []
    for seed in config["seeds"]:
        for group in ("initial", "final", "repeat"):
            population = [r for r in rows if r["expected"] and r["model_seed"] == seed and r["group"] == group]
            valid = [r for r in population if r["audit_ok"] and r.get("steps", 0) > 0]
            resolved = [r for r in valid if r["result_resolved"]]
            settled = [r for r in valid if r["naturally_settled"]]
            planned, known = len(population), len(resolved)
            count = lambda key: sum(bool(r.get(key)) for r in valid)
            resolved_count = lambda key: sum(bool(r.get(key)) for r in resolved)
            total = lambda key: math.fsum(r[key] for r in valid)
            arrived, completed = total("arrivals"), total("completed")
            all_settled = len(settled) == planned
            groups.append(dict(model_seed=seed, group=group, planned_episodes=planned,
                               observed_audited_episodes=len(valid), resolved_results=known, unknown_or_invalid=planned-known,
                               native_protection_count=count("native_protection"), severe_count=count("severe"),
                               nonrisk_observed_below_1s_count=count("nonrisk_complete_observation_below_1s"),
                               naturally_settled_count=len(settled),
                               observed_native_protection_fraction=divide(count("native_protection"), len(valid)),
                               resolved_native_protection_fraction=divide(resolved_count("native_protection"), known),
                               resolved_severe_count=resolved_count("severe"),
                               resolved_severe_fraction=divide(resolved_count("severe"), known),
                               severe_fraction_lower_bound=resolved_count("severe")/planned,
                               severe_fraction_upper_bound=(resolved_count("severe")+planned-known)/planned,
                               quality_fraction_lower_bound=count("nonrisk_complete_observation_below_1s")/planned,
                               quality_fraction_upper_bound=(count("nonrisk_complete_observation_below_1s")+planned-known)/planned,
                               native_protection_fraction_lower_bound=count("native_protection")/planned,
                               native_protection_fraction_upper_bound=(count("native_protection")+planned-known)/planned,
                               all_registered_results_resolved=known == planned,
                               all_registered_episodes_naturally_settled=all_settled,
                               observed_arrivals=int(arrived), observed_completions=int(completed), pending=int(total("pending")),
                               observed_residence_seconds=total("observed_residence_seconds"),
                               unfinished_age_seconds=total("unfinished_age_seconds"),
                               observed_residence_per_arrival_s=divide(total("observed_residence_seconds"), arrived),
                               completed_requests_mean_s=divide(total("completed_delay_seconds"), completed),
                               full_population_end_to_end_mean_s=divide(total("observed_residence_seconds"), arrived) if all_settled else None,
                               naturally_settled_subset_end_to_end_mean_s=divide(
                                   math.fsum(r["observed_residence_seconds"] for r in settled), math.fsum(r["arrivals"] for r in settled)),
                               request_median_s=None, request_p95_s=None, request_p99_s=None))
            for status in ("settled", "risk", "window", "interrupted"):
                subset = [r for r in valid if r["status"] == status]
                add = lambda key: math.fsum(r[key] for r in subset)
                n, arrivals, completions = len(subset), add("arrivals"), add("completed")
                outcome_groups.append(dict(model_seed=seed, group=group, status=status, episodes=n,
                                           observed_seconds=add("seconds"), policy_decisions=int(add("policy_decisions")),
                                           tail_steps=int(add("tail_steps")), observed_arrivals=int(arrivals),
                                           observed_completions=int(completions), pending=int(add("pending")),
                                           observed_residence_seconds=add("observed_residence_seconds"),
                                           unfinished_age_seconds=add("unfinished_age_seconds"),
                                           observed_residence_per_arrival_s=divide(add("observed_residence_seconds"), arrivals),
                                           completed_requests_mean_s=divide(add("completed_delay_seconds"), completions),
                                           natural_end_to_end_mean_s=divide(add("observed_residence_seconds"), arrivals)
                                           if status == "settled" else None))
    checkpoints = []
    for seed, record in training.get("final", {}).items():
        path = run/f"{seed}-final.pt"
        actual = digest(path) if path.exists() else None
        checkpoints.append(dict(model_seed=int(seed), expected_sha256=record["sha256"], actual_sha256=actual,
                                matches=actual == record["sha256"]))
        if actual != record["sha256"]:
            issues.append(dict(model_seed=int(seed), error="final checkpoint bytes are missing or changed"))
    bad_rows = [r for r in rows if r.get("audit_errors")]
    report = dict(generated_utc=datetime.now(timezone.utc).isoformat(), run=str(run), experiment="REBUILD160",
                  training_version=training["version"], evaluation_runs=metadata, checkpoint_integrity=checkpoints,
                  sources=sources, groups=groups, outcome_groups=outcome_groups, trajectories=rows, incomplete_results=incomplete,
                  not_naturally_settled=nonsettled, duplicate_sources=duplicate_sources,
                  integrity_issues=issues, trajectory_audit_failures=bad_rows,
                  all_registered_results_resolved=not incomplete,
                  audit_passed_for_observed_evidence=not issues and not bad_rows,
                  interpretation={
                      "groups": "initial/final are separate 168-period plus natural-settlement populations; repeat is an independent four-period repeated-draw population.",
                      "risk": "Native risk is an observed terminal failure, not a missing result. Its unobserved completion suffix is never fabricated.",
                      "unfinished": "Missing/interrupted results and not-naturally-settled episodes are separate lists. A planned four-period repeat window is intentionally not natural settlement.",
                      "residence": "Observed A/N includes every recorded completed delay and unfinished age, including risk outcomes; different stopping times imply different exposure populations.",
                      "completion": "Completed-request means are conditional on completion. Full-population E2E is only available if every registered episode naturally settled.",
                      "rates": "Observed failure fractions show their observed denominator. Planned-population bounds include unresolved cases; these are missing-data bounds, not confidence intervals.",
                      "severe": "Snapshot severe counts include unfinished prefixes. Final severe fractions and missing-data bounds use resolved outcomes only; an interrupted high A/N prefix is not assigned a terminal outcome.",
                      "quantiles": "Request median and tails cannot be reconstructed from saved aggregate counters; reported as null.",
                      "legality": "Offline audit checks emitted matrix bytes, binary coverage and replica counts. Full RAM/SSD re-audit requires frames not saved in these result rows; no simulator is invoked.",
                      "selection": "No candidate or checkpoint selection. An immutable complete batch supersedes its own latest progress snapshot; duplicate independent sources are marked ambiguous."})
    out = run/"analysis"
    out.mkdir(exist_ok=True)
    dump(out/"acceptance_audit.json", report)
    csv_dump(out/"acceptance_trajectories.csv", rows)
    csv_dump(out/"acceptance_groups.csv", groups)
    csv_dump(out/"acceptance_outcomes.csv", outcome_groups)
    csv_dump(out/"acceptance_incomplete.csv", incomplete)
    csv_dump(out/"acceptance_not_settled.csv", nonsettled)
    print(json.dumps(dict(output=str(out/"acceptance_audit.json"), groups=len(groups),
                          registered_results=len(expected), unresolved=len(incomplete),
                          observed_results=sum(g["observed_audited_episodes"] for g in groups),
                          integrity_issues=len(issues), trajectory_audit_failures=len(bad_rows)), ensure_ascii=False))


if __name__ == "__main__":
    main()
