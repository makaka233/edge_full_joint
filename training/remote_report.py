"""Compact remote evidence. Only the server reads trusted local action archives."""
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from .paired import check_group, compare, read, require
from .rollout import digest


def summarize_group(path):
    """Keep exact numerators, denominators and one digest per paired exogenous path."""
    result = check_group(path)
    lanes = []
    for lane in result["trajectories"]:
        r, steps = lane["report"], lane["steps"]
        audit = steps[-1]["audit"]
        np.testing.assert_allclose(lane["mean_ms"], 1000*r["delay"]/r["arrived"])
        external = [(s["frame_sha"], s["audit"]["marks"], s["audit"]["fingerprint"])
                    for s in steps]
        fingerprint = hashlib.sha256(json.dumps(external, separators=(",", ":")).encode())
        lanes.append(dict(seed=lane["seed"], policy_seed=lane["policy_seed"],
                          external_sha256=fingerprint.hexdigest(), mean_ms=lane["mean_ms"],
                          delay_s=r["delay"], arrived=r["arrived"], completed=r["completed"],
                          throughput=r["arrived"]/(168*7200), skipped=audit["marks"]-r["arrived"],
                          peak=audit["peak"], tail_s=r["time"]-168*7200,
                          parts_s=audit["parts"], service_counts=audit["counts"],
                          service_delay_s=audit["delay"],
                          replicas=float(np.mean([s["replicas"] for s in steps]))))
    np.testing.assert_allclose(result["mean_ms"], pooled(lanes))
    summary = dict(group=result["group"], mean_ms=result["mean_ms"], trajectories=lanes,
                   seconds_this_invocation=result.get("elapsed_s_this_invocation",
                                                      result.get("collect_s_this_invocation")))
    if "performance_reward_s" in result:
        np.testing.assert_allclose(result["performance_reward_s"], -pooled(lanes)/1000)
        summary["performance_reward_s"] = result["performance_reward_s"]
    return summary


def pooled(lanes):
    return 1000*sum(l["delay_s"] for l in lanes)/sum(l["arrived"] for l in lanes)


def acceptance(rows, versions, *, matching=False):
    require(set(rows) == (set(versions) if matching else {*versions, "R0"}), "incomplete evaluation")
    expected = None
    for row in rows.values():
        sig = [(l["seed"], l["policy_seed"], l["external_sha256"]) for l in row["trajectories"]]
        require(len(sig) == len(set(sig)) == 8, "missing or duplicate paired seeds")
        if expected is None:
            expected = sig
        require(expected == sig, "unpaired evaluation")
    end = versions[-1]
    comparisons = {}
    bases = [("learning", 0), ("longer", 168)]
    if not matching:
        bases.append(("fixed", "R0"))
    for label, base in bases:
        score = compare(rows, end, base)
        a, b = (rows[v]["trajectories"] for v in (end, base))
        changes = [1-pooled(a[:i]+a[i+1:])/pooled(b[:i]+b[i+1:]) for i in range(8)]
        score["leave_one_out"] = [min(changes), max(changes)]
        comparisons[label] = score
    times = [rows[v]["mean_ms"] for v in versions[-3:]]
    span = (max(times)-min(times))/times[0]
    result = dict(mean_ms={str(v): r["mean_ms"] for v, r in rows.items()},
                  comparisons=comparisons, late_span=span)
    if not matching:
        result["plateau"] = span <= .02 and all(comparisons[k]["passed"] for k in ("learning", "fixed"))
    return result


def score_diagnostics(mask, log_probs):
    """Relative logits on legal stage pairs, see REBUILD40/EVIDENCE.md."""
    valid = mask[:, :22]
    n = valid.sum(1)
    free = mask[:, 22] & (n > 0)
    q = np.exp(log_probs[:, :22]).sum(1)
    many = n > 1
    m = valid[many].astype(float)
    k = n[many]
    lp = np.where(m, log_probs[many, :22], 0.)
    h = lp - np.log(q[many])[:, None]
    entropy = -(np.exp(h*m)*m*h).sum(1)/np.log(k)
    x = (lp - lp.sum(1, keepdims=True)/k[:, None])*m
    c = m.T @ m
    g = x.T @ m
    rhs = (g-g.T).sum(1)
    scores = np.linalg.lstsq(np.diag(c.sum(1))-c, rhs, rcond=None)[0]
    pairs = int((k*(k-1)).sum()//2)
    total = float((k*(x*x).sum(1)).sum())
    residual = max(0., total-float(scores @ rhs))
    return dict(free_rows=int(free.sum()), mean_continue=float(q[free].mean()) if free.any() else None,
                multi_rows=len(k), normalized_entropy=float(entropy.mean()) if len(k) else None,
                legal_pairs=pairs, stage_explained=1-residual/total if total > 1e-20 else None,
                residual_rms=(residual/pairs)**.5 if pairs else None)


def behavior(folder, catalog, seeds, *, fixed):
    """One pass over the 168 archived batches. No environment or inference calls."""
    previous, matrices, retention, utilization, masks, logs = {}, [], [], [], [], []
    for t in range(1, 169):
        batch = torch.load(folder/f"actions-{t:05}.pt", map_location="cpu", weights_only=False)
        require(set(batch) == set(seeds), "incomplete evaluation archive")
        for seed, action in batch.items():
            d = action["decision"]
            x = d["layout"]
            if seed in previous:
                old = previous[seed]
                require(not fixed or np.array_equal(old, x), "R0 switched")
                retention.append((old*x).sum()/old.sum())
            previous[seed] = x
            matrices.append(x)
            cap = action["frame"][32:96].reshape(2, 32).T
            used = x.T @ catalog.stages[:, 6:]
            require((used <= cap).all() and x.any(1).all(), "invalid layout in archive")
            utilization.append(used.sum(0)/cap.sum(0))
            if not fixed:
                masks.append(d["mask"])
                logs.append(d["log_probs"])
    x = np.stack(matrices)
    counts = x.sum(2)
    succ = np.flatnonzero(catalog.stages[:, 1] > 0)
    return dict(matrices=len(x), replicas=float(counts.sum(1).mean()),
                per_stage=counts.mean(0).tolist(), single_copy=float((counts == 1).sum(1).mean()),
                empty_nodes=float((x.sum(1) == 0).sum(1).mean()),
                colocated=float((x[:, succ]*x[:, succ-1]).sum((1, 2)).mean()),
                retained=float(np.mean(retention)), ram_ssd=np.mean(utilization, 0).tolist(),
                policy=None if fixed else score_diagnostics(np.concatenate(masks), np.concatenate(logs)))


def update_summary(u, *, matching=False):
    stats = {k: v for k, v in u.items() if not isinstance(v, list)}
    stats["mean_reference_s"] = float(np.mean(u["reference_s"]))
    stats["advantage_sq"] = float(np.square(u["advantages"]).sum())
    if u["terminal"]:
        last = np.asarray(u["values"])[:, -1]
        cost = np.asarray(u["rewards"])[:, -1]
        if not matching:
            cost = -cost
        stats["last_rmse"] = float(np.mean((cost-last)**2)**.5)
        stats["last_zero_rmse"] = float(np.mean(cost**2)**.5)
    if matching:
        stats.update(per_stage=u["per_stage"], ram_ssd=u["ram_ssd"])
    return stats


def bundle(root, plan, states):
    """Export only committed metrics. Never glob for arbitrary files to transmit."""
    matching = plan.get("experiment") == "REBUILD49"
    target = root/("REBUILD49-analysis.zip" if matching else "REBUILD41-analysis.zip")
    tmp = target.with_suffix(".zip.tmp")
    summary = dict(states=states, finished=False, outcomes={})
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        def write(name, data):
            archive.writestr(name, json.dumps(data, separators=(",", ":"), allow_nan=False))

        write("run.json", plan)
        for name, state in states.items():
            folder = root/name
            for key in ("pilot", "acceptance"):
                path = folder/f"{key}.json"
                if path.is_file():
                    data = read(path)
                    write(f"{name}/{key}.json", data)
                    if key == "acceptance" and state["stage"] == "complete":
                        summary["outcomes"][name] = data
            for failure in sorted(folder.glob("failure-*.json")):
                write(f"{name}/{failure.name}", read(failure))
            progress = state.get("training", {})
            updates = []
            for i in range(1, progress.get("updates", 0)+1):
                u = read(folder/"train"/f"update-{i:03}.json")
                require(u["index"] == i, "update index mismatch")
                updates.append(update_summary(u, matching=matching))
            write(f"{name}/updates.json", updates)
            groups = []
            for i in range(1, progress.get("group", 0)+1):
                row = read(folder/f"train-{i:03}.json")
                block = updates[(i-1)*42:i*42]
                total = sum(u["advantage_sq"] for u in block)
                row["terminal_advantage_share"] = block[-1]["advantage_sq"]/total if total else None
                groups.append(row)
            write(f"{name}/groups.json", groups)
            complete = state["stage"] == "complete"
            if complete:
                require(name in summary["outcomes"] and len(groups) == 24 and len(updates) == 1008,
                        f"incomplete evidence for {name}")
            for version in (plan["versions"] if matching else [*plan["versions"], "R0"]):
                path = folder/f"frozen-{version}.json"
                require(not complete or path.exists(), f"missing frozen version {version}")
                if path.exists():
                    write(f"{name}/{path.name}", read(path))
        outcomes = summary["outcomes"]
        summary["finished"] = len(outcomes) == len(plan["lines"])
        if summary["finished"]:
            summary["all_passed"] = {
                k: all(row["comparisons"][k]["passed"] for row in outcomes.values())
                for k in (("learning", "longer") if matching else ("learning", "longer", "fixed"))}
        write("summary.json", summary)
    tmp.replace(target)
    print(f"{target}  {target.stat().st_size:,} bytes  SHA256 {digest(target)}", flush=True)
    return summary
