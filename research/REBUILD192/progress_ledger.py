"""REBUILD192 development ledger. JSON/JSONL only, never opens models or tapes.

python -B -m research.REBUILD192.progress_ledger --out progress_ledger_a
Training executions only. A completed line is newline-terminated. No attempt
to infer process liveness, simultaneous CPU usage, or did-X-change from D calls.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time


ROOT = Path(__file__).resolve().parents[2]/"runs/results/REBUILD192"
LOGS = ("episodes.jsonl", "updates.jsonl")
QUARTET = "quartet learn"
QUARTET_UNITS = {"h10_quartet": (1931001, 1536), "quartet_interface": (1931100, 2)}
QUARTET_EDGES = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
D_ROUTES = {"learn", "controls shared learn", "field", "compact learn", "ensemble learn",
            "admission learn", "loginlinear learn", "stagebalance learn", "groupmass learn", "plain learn",
            QUARTET, "separate learn"}
JOINT = "jointlearn"
RISKS = ("severe", "long_drain", "either")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def equal(a, b):
    return finite(a) and finite(b) and math.isclose(a, b, rel_tol=1.e-9, abs_tol=1.e-11)


def option(args, name):
    require(args.count(name) == 1 and args.index(name)+1 < len(args), "missing/duplicate "+name)
    return args[args.index(name)+1]


def plan(unit, run, design=None):
    args = run["argv"]
    require(args[1] == "study192" and option(args, "--run") == unit, "wrong round or unit")
    route = " ".join(args[2:args.index("--run")])
    require(route in D_ROUTES or route == JOINT, "unknown training entry "+route)
    require((route == QUARTET) == (unit in QUARTET_UNITS), "quartet unit or route")
    require(re.fullmatch("[0-9a-f]{40}", run["revision"]) and not run.get("world_dll"),
            "revision or physics override")
    runs11 = {"h11_check_a": (1931200,2), "h11_separate": (1931001,3072)}
    require((route == "separate learn") == (unit in runs11), "H11 unit or route")
    joint = route == JOINT
    if joint:
        seed, steps, pairs, budget, lr = (design["seed"], design["steps"], 2, design["budget"], design["rate"])
        require(steps == 36 and design["repeat_first_batch"] == (budget == 2)
                and (seed, budget) == {"joint0_check": (1932230, 2), "joint0_a": (1932231, 48)}[unit],
                "unexpected J0 design")
        category = "joint_interface" if budget == 2 else "joint_development"
    else:
        seed, steps, pairs, budget = (int(option(args, "--"+k)) for k in ("seed", "steps", "pairs", "updates"))
        lr = float(option(args, "--lr")) if "--lr" in args else .04
        if route == QUARTET:
            require((seed, budget) == QUARTET_UNITS[unit] and steps == 12 and pairs == 2
                    and option(args, "--workers") == "4" and len(args) == 16, "unexpected quartet design")
        if route == "separate learn":
            require((seed,budget)==runs11[unit] and steps==12 and pairs==2
                    and option(args,"--workers")=="4" and len(args)==16, "unexpected H11 design")
        category = {2: "interface", 1536: "D_1536", 3072: "D_3072"}.get(budget, "short")
    require(min(seed, steps, pairs, budget) > 0 and finite(lr) and lr >= 0, "invalid design")
    return dict(unit=unit, category=category, route=route, sha=run["revision"], argv=args,
                seed=seed, steps=steps, pairs=pairs, planned=budget, lr=lr, joint=joint,
                arms_per_source=4 if route == QUARTET else 2,
                frozen_D=lr == 0, started_unix=run["time"], dll=run["dll"])


def source_index(p, u, j):
    purpose = ("joint-learning" if p["joint"] else "estate", u, j)
    raw = f"192-v1/fit/{p['seed']}/{purpose}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def split_log(data):
    end = data.rfind(b"\n")+1
    lines = data[:end].splitlines(keepends=True)
    require(all(x.strip() for x in lines), "empty log line")
    return lines, len(data)-end


def prefix(p, episodes, updates, done=False):
    """Return the common committed prefix and explicitly account for every tail."""
    e, et = split_log(episodes)
    u, ut = split_log(updates)
    batch = 2*p["pairs"]
    count = min(len(u), len(e)//batch)
    ne, nu = len(e)-count*batch, len(u)-count
    require(len(u) <= p["planned"] and count <= p["planned"], "updates exceed budget")
    require(ne + int(et > 0) <= batch and nu + int(ut > 0) <= 1, "more than one pending batch")
    require(not nu or et, "committed update without episodes")
    if done or count == p["planned"]:
        require(count == p["planned"] and not (ne or nu or et or ut), "incomplete or extra final rows")
    e0, u0 = e[:count*batch], u[:count]
    info = dict(pending_episodes=ne, pending_updates=nu, episode_tail_bytes=et, update_tail_bytes=ut,
                episodes_sha=sha(b"".join(e0)), updates_sha=sha(b"".join(u0)),
                snapshot_episodes_sha=sha(episodes), snapshot_updates_sha=sha(updates))
    return e0, u0, e[count*batch:], u[count:], info


def snapshot(path):
    # Episode receipts are published first. If an update commits while the
    # two ledgers are being read, re-read them before accepting the snapshot.
    for _ in range(5):
        u = (path/LOGS[1]).read_bytes()
        e = (path/LOGS[0]).read_bytes()
        summary = path/"summary.json"
        raw = summary.read_bytes() if summary.exists() else None
        if u == (path/LOGS[1]).read_bytes():
            try:
                return e, u, None if raw is None else json.loads(raw)
            except json.JSONDecodeError:
                pass
        time.sleep(.05)
    raise ValueError("changing updates or corrupt summary "+path.name)


def flags(r):
    a = r["backlog"] > 10000
    b = r["elapsed_physical"] > r["steps"]*7200+900
    return a, b, a or b


def episode(p, u, slot, record):
    j = p["joint"]
    r = record["row"] if j else record
    width = p["arms_per_source"]
    require((record["update"], r["arm"], r["split"], r["seed"], r["index"], r["steps"]) ==
            (u, slot % width, "fit", p["seed"], source_index(p, u, slot//width), p["steps"]),
            f"episode address at update {u} slot {slot}")
    require(all(type(r[k]) is int and r[k] >= 0 for k in
                ("requests", "hash", "nodes", "backlog", "decisions", "free"))
            and r["nodes"] > 0 and r["decisions"] >= r["requests"] > 0 and r["decisions"] >= r["free"]
            and finite(r["elapsed_physical"]) and r["elapsed_physical"] >= p["steps"]*7200
            and finite(r["total"]) and r["total"] > 0 and equal(r["total"]/r["requests"], r["delay"])
            and finite(r["engine_s"]) and r["engine_s"] >= 0, "episode inventory or cost")
    require(equal(r["raw_return"], -r["total"] if j else -r["delay"]), "return convention")
    if p["route"] == QUARTET:
        require(r["source_count"] == 1 and equal(r["area_return"], -r["total"]),
                "quartet source or area return")
    if j:
        sr = record["s_report"]
        require(record["side"] == r["arm"] and 0 <= r["changes"] <= r["calls"] <= r["opportunities"]
                == r["steps"]-1 and sr["events"] == r["decisions"] and sr["free"] == r["free"]
                and 0 <= sr["drain_free"] <= sr["drain_events"] <= sr["events"]
                and equal(sr["final_area"], r["total"]), "J0 clock or terminal S report")
    return r


def verify_pairs(p, u, records):
    rows = [episode(p, u, i, r) for i, r in enumerate(records)]
    if p["route"] == QUARTET:
        # Check even the third row of a pending batch against this one tape.
        require(all(a[k] == rows[0][k] for a in rows[1:] for k in
                    ("index", "hash", "requests", "nodes", "decisions")), f"mismatched quartet sources at {u}")
        return rows
    for i in range(0, len(rows)-1, 2):
        a, b = rows[i:i+2]
        require(all(a[k] == b[k] for k in ("index", "hash", "requests", "nodes", "decisions")),
                f"mismatched sources at {u}")
        if p["joint"]:
            left, right = records[i:i+2]
            require(left["external"] == right["external"] and left["policy"] == right["policy"]
                    and (left["stream"], left["side"]) != (right["stream"], right["side"]),
                    "mixed J0 policy, tape or stream")
    return rows


def verify_quartet(record, rows):
    """Check six contrasts against four receipts. Vector verification needs the score files."""
    reports = record["pair"]
    require(len(rows) == 4 and len(reports) == len(QUARTET_EDGES), "quartet batch size")
    norms = []
    for (a, b), pair in zip(QUARTET_EDGES, reports):
        require(pair["arms"] == [a, b], "quartet pair order")
        gap, bad = pair["source_area_gap"], pair["severe"]
        require(len(gap) == len(bad) == rows[a]["steps"] and all(finite(x) for x in gap)
                and all(type(x) is bool for x in bad)
                and any(bad) == (flags(rows[a])[0] or flags(rows[b])[0]), "quartet step receipts")
        # The recorded exposure gap and the two independent elapsed-cost totals
        # can differ by roundoff. Scale tolerance by the inputs even near a tie.
        left, right = rows[a]["total"], rows[b]["total"]
        require(abs(math.fsum(gap)-(left-right)) <= 2.e-8*(left+right)+1.e-7, "quartet pair area")
        require(finite(pair["max_error"]) and 0 <= pair["max_error"] <= 1.e-7
                and finite(pair["norm"]) and pair["norm"] >= 0, "quartet gradient or replay")
        norms.append(pair["norm"])
    # Both stored norms are norms of means. Individual lengths only bound
    # these quantities because directions and inner products are unobserved.
    for k, lengths in (("raw_norm", norms), ("direction_norm", [n/(n+1.e-12) for n in norms])):
        upper = math.fsum(lengths)/len(lengths)
        lower = max(0., 2*max(lengths)/len(lengths)-upper)
        require(finite(record[k]) and record[k] >= 0
                and (record[k] >= lower or equal(record[k], lower))
                and (record[k] <= upper or equal(record[k], upper)), "quartet mean norm "+k)


def batch(p, u, record, entries, prior):
    rows = verify_pairs(p, u, entries)
    n = sum(r["requests"] for r in rows)
    area = math.fsum(r["total"] for r in rows)
    require(record["update"] == u and equal(area/n, record["delay"])
            and record["peak"] == max(r["backlog"] for r in rows)
            and finite(record["seconds"]) and record["seconds"] >= 0, f"update {u} totals")
    if p["joint"]:
        require(record["episodes"] == len(rows) and n == record["requests"] and equal(area, record["area"])
                and all(r["policy"] == record["previous"] for r in entries)
                and (prior is None or prior["current"] == record["previous"]), "J0 receipt chain")
        counts = dict(D=sum(r["calls"]+1 for r in rows), changes=sum(r["changes"] for r in rows),
                      T=sum(r["opportunities"] for r in rows), S=sum(r["decisions"] for r in rows),
                      S_drain=sum(e["s_report"]["drain_free"] for e in entries),
                      severe=sum(flags(r)[0] for r in rows), failures=sum(flags(r)[2] for r in rows))
        require(all(record[k] == v for k, v in counts.items())
                and equal(record["flagged_area"], math.fsum(r["total"] for r in rows if flags(r)[2])),
                "J0 activity")
        drift = record["drift"]
        norms = {k: record["checks"][k]["direction_norm"] for k in "TDS"}
        require(set(drift) == set(norms), "J0 blocks")
    else:
        if p["route"] == QUARTET:
            verify_quartet(record, rows)
            require(equal(record["area_return"], -area/4) and
                    record["changed"] == (prior["changed"] if prior else 0)+int(record["delta"] > 0.),
                    "quartet update inventory")
        else:
            require(len(record["pair"]) == p["pairs"], "D pair count")
        require(equal(record["mean_reward"],
                math.fsum(r["reward"] for r in rows)/len(rows)), "D training totals")
        require(finite(record["cumulative"]) and record["cumulative"] >= 0
                and (prior is None or record["cumulative"] >= prior["cumulative"]), "elapsed time")
        drift, norms = {"D": record["delta"]}, {"D": record["direction_norm"]}
    require(all(finite(drift[k]) and drift[k] >= 0 and finite(v) and v >= 0
                and equal(drift[k], p["lr"]*v) for k, v in norms.items()), "actor parameter drift")
    return rows, drift


def aggregate(p, batches):
    rows = [r for _, group, _ in batches for r in group]
    n = sum(r["requests"] for r in rows)
    area = math.fsum(r["total"] for r in rows)
    steps = len(rows)*p["steps"]
    joint = p["joint"]
    calls = sum(r["calls"] for r in rows) if joint else steps-len(rows)
    inputs = rows[::p["arms_per_source"]]
    result = dict(first_update=batches[0][0]["update"] if batches else None,
                  last_update=batches[-1][0]["update"] if batches else None,
                  updates=len(batches), episodes=len(rows), system_pairs=len(rows)//2,
                  source_systems=len(inputs), source_requests=sum(r["requests"] for r in inputs),
                  gradient_pairs=len(batches)*(len(QUARTET_EDGES) if p["route"] == QUARTET else p["pairs"]),
                  request_executions=n,
                  opportunities=steps, deployments=len(rows)+calls, redeployment_calls=calls,
                  T_opportunities=steps-len(rows) if joint else 0,
                  changed_matrices=sum(r["changes"] for r in rows) if joint else None,
                  S_events=sum(r["decisions"] for r in rows), S_free=sum(r["free"] for r in rows),
                  S_drain_free=int(sum(b["S_drain"] for b, _, _ in batches)) if joint else None,
                  area_s=area, delay_s=area/n if n else None,
                  peak_backlog=max((r["backlog"] for r in rows), default=None),
                  engine_worker_s=math.fsum(r["engine_s"] for r in rows),
                  update_seconds=math.fsum(b["seconds"] for b, _, _ in batches))
    for block in "DTS":
        result[block+"_nonzero"] = (sum(d[block] > 0 for _, _, d in batches)
                                    if joint or block == "D" else None)
    for idx, name in enumerate(RISKS):
        bad = [r for r in rows if flags(r)[idx]]
        cost = math.fsum(r["total"] for r in bad)
        result[name+"_episodes"] = len(bad)
        result[name+"_rate"] = len(bad)/len(rows) if rows else None
        result[name+"_area_s"] = cost
        result[name+"_cost_share"] = cost/area if area else None
    return result


def summarize(p, episodes, updates, final=None):
    e, u, pe, pu, info = prefix(p, episodes, updates, final is not None)
    verify_pairs(p, len(u)+1, [json.loads(x) for x in pe])
    if pu:
        require(json.loads(pu[0])["update"] == len(u)+1, "unexpected pending update")
    width = 2*p["pairs"]
    batches, sources = [], {}
    previous = None
    for i, line in enumerate(u):
        record = json.loads(line)
        entries = [json.loads(x) for x in e[i*width:(i+1)*width]]
        rows, drift = batch(p, i+1, record, entries, previous)
        for r in rows[::p["arms_per_source"]]:
            addr = (r["index"], r["steps"])
            require(addr not in sources, "duplicate system within run")
            sources[addr] = (r["hash"], r["requests"], r["nodes"], r["decisions"])
        batches.append((record, rows, drift))
        previous = record
    all_rows = aggregate(p, batches)
    if final is not None:
        require(final["updates"] == len(u) and final["episodes"] == len(e), "summary inventory")
        if p["joint"]:
            require(final["seed"] == p["seed"] and final["repeat"] == (p["planned"] == 2)
                    and all(final["nonzero"][k] == all_rows[k+"_nonzero"] for k in "TDS")
                    and final["requests"] == all_rows["request_executions"]
                    and final["D"] == all_rows["deployments"] and final["T"] == all_rows["T_opportunities"]
                    and final["S"] == all_rows["S_events"] and equal(final["delay"], all_rows["delay_s"])
                    and equal(final["flagged_share"], all_rows["either_cost_share"]), "J0 summary")
        else:
            require(final["deployments"] == all_rows["deployments"], "summary deployments")
            if p["route"] == QUARTET:
                require(final["systems"] == all_rows["source_systems"]
                        and final["changed"] == all_rows["D_nonzero"], "quartet summary")
    complete = final is not None
    elapsed = (final["training_s" if p["joint"] else "wall"] if complete else
               (previous.get("cumulative") if previous else None))
    if elapsed is not None:
        require(finite(elapsed) and elapsed >= 0, "invalid runtime")
    status = "complete" if complete else ("budget_logged" if len(u) == p["planned"] else "partial")
    # Only the J0 interface duplicates its first four physical executions
    # as a determinism check. Never count them as additional learning data.
    repeated = (sum(r["requests"] for r in batches[0][1])
                if batches and p["category"] == "joint_interface" else 0)
    return dict(**p, **info, status=status, training_elapsed_s=elapsed,
                replay_check_extra_requests=repeated, all=all_rows,
                last128=aggregate(p, batches[-128:])), sources


def merge(seen, sources):
    for address, witness in sources.items():
        require(seen.setdefault(address, witness) == witness, "same source key but different input")


def catalog(root=ROOT):
    start = now()
    units, aliases, partial, seen = {}, [], [], {}
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not (path/"run.json").is_file():
            continue
        files = [(path/f).is_file() for f in LOGS]
        if not any(files):
            continue
        raw = (path/"run.json").read_bytes()
        run = json.loads(raw)
        args = run["argv"]
        if not all(files):
            partial.append(dict(name=path.name, present=[f for f, yes in zip(LOGS, files) if yes]))
            continue
        name = option(args, "--run")
        if name != path.name:
            require(re.fullmatch("[A-Za-z0-9_-]+", name) and raw == (root/name/"run.json").read_bytes(),
                    "unmatched copy "+path.name)
            # Verify both copied logs are exact prefixes, without inspecting
            # any raw simulations, parameters or gradient files.
            fingerprints = {}
            for f in LOGS:
                copied = (path/f).read_bytes()
                with (root/name/f).open("rb") as src:
                    require(copied == src.read(len(copied)), "divergent copy "+path.name)
                fingerprints[f] = sha(copied)
            aliases.append(dict(name=path.name, source=name, sha256=fingerprints))
            continue
        design = (path/"design.json").read_bytes() if JOINT in args else None
        p = plan(name, run, json.loads(design) if design else None)
        try:
            entry, sources = summarize(p, *snapshot(path))
            merge(seen, sources)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{name} ledger: {exc}") from exc
        entry.update(run_sha=sha(raw), design_sha=sha(design) if design else None, captured_utc=now())
        units[name] = entry
    require(units and all(a["source"] in units for a in aliases), "empty or missing training source")
    totals = {k: sum(v["all"][k] for v in units.values()) for k in (
        "system_pairs", "source_systems", "gradient_pairs", "episodes", "request_executions", "deployments", "opportunities",
        "T_opportunities", "S_events", "updates", "update_seconds")}
    totals.update(distinct_estates=len({i for i, _ in seen}), distinct_source_horizons=len(seen),
                  requests_once_per_source_horizon=sum(v[1] for v in seen.values()),
                  replay_check_extra_requests=sum(v["replay_check_extra_requests"] for v in units.values()))
    return dict(round="REBUILD192", script_sha=_sha_self(), started_utc=start, finished_utc=now(),
                units=units, executions=totals, excluded_exact_copies=aliases, incomplete_file_sets=partial,
                notes=[
                    "Logged training only. Category comes from the registered entry and update budget. "
                    "No independent verification of random initialization, weights, or unlogged rollouts.",
                    "system_pairs counts disjoint pairs of logged arms. H10 has four arms, two disjoint "
                    "pairs and six gradient pairs on one source per update. Scalar receipts bound the "
                    "mean gradient norms but cannot reconstruct their vectors.",
                    "source_systems and source_requests count each input once within a unit. Across units "
                    "H10 and ext_full_1 reuse estate slot 0. Distinct (fit index, horizon) counts and "
                    "requests_once_per_source_horizon deduplicate these inputs. Independence is not inferred.",
                    "Updates count committed batches. D/T/S_nonzero count positive logged parameter deltas. "
                    "D-only deployments follow the external clock. T is absent. S is fixed uniform.",
                    "Opportunities include forced opening. J0 T excludes opening. J0 D includes opening. "
                    "Unknown D-only changes are null. J0 duplicate interface checks are separate.",
                    "Severe means any frame-end backlog >10000. Long drain means >900 seconds beyond "
                    "intake. Cost shares use whole flagged episodes. Overlaps count once in either.",
                    "Delay is total residence seconds / all executed requests. Update seconds sum batch "
                    "times, including interface checks. Parallel units overlap. Sums are not wall or CPU time.",
                    "Per-run snapshots are asynchronous. Partial does not establish process liveness. "
                    "Only committed prefixes enter metrics. Last128 means up to 128 complete updates."])


def _sha_self():
    return sha(Path(__file__).read_bytes())


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", required=True)
    name = cli.parse_args(argv).out
    require(Path.cwd().resolve() == ROOT.parents[2].resolve(), "run from project root")
    require(re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_-]*", name), "unique run identifier")
    out = ROOT/name
    require(not out.exists() and not out.is_symlink(), "output already exists")
    report = catalog()
    out.mkdir(exist_ok=False)
    common = ("unit", "category", "status", "sha", "seed", "planned", "steps", "pairs", "arms_per_source", "lr",
              "training_elapsed_s", "replay_check_extra_requests", "pending_episodes", "argv")
    rows = []
    for entry in report["units"].values():
        for window in ("all", "last128"):
            r = {k: entry[k] for k in common}
            r["argv"] = json.dumps(r["argv"], ensure_ascii=False)
            rows.append(dict(**r, window=window, **entry[window]))
    csv_path = out/"units.csv"
    with csv_path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["csv_sha"] = sha(csv_path.read_bytes())
    with (out/"summary.json").open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print(out, len(report["units"]), "units", len(report["excluded_exact_copies"]), "verified copies")


if __name__ == "__main__":
    main()
