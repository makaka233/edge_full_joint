"""Offline H3/H5/H6/H7/H8 pair and displacement audit. No model inference or simulation.

python -B -m research.REBUILD192.gradient_pressure --run h3_duration --through 512 --block 128 --out pressure512

Only the requested committed prefix is read, so later appends cannot change
the evidence. Source JSONL bytes are preserved, including line endings.
"""
import argparse
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

if __package__:
    from .learning_curves import plan, require, series, validate, verify_updates
    from .paired_runs import digest, folder
else:
    from learning_curves import plan, require, series, validate, verify_updates
    from paired_runs import digest, folder


def prefix(path, size):
    with path.open("rb") as f:
        lines = [f.readline() for _ in range(size)]
    require(all(x.endswith(b"\n") for x in lines), f"incomplete {path} prefix")
    return b"".join(lines)


def sources(path, through):
    files = {"run.json": (path/"run.json").read_bytes(),
             "updates.jsonl": prefix(path/"updates.jsonl", through),
             "episodes.jsonl": prefix(path/"episodes.jsonl", through*4)}
    meta = json.loads(files["run.json"])
    argv = meta["argv"]
    budget = plan(argv)
    if path.name == "h6_joint":
        from .ensemble_audit import training_sources
        headers,_ = training_sources()
        require(headers[path.name]==meta and budget==dict(seed=192941, steps=12, pairs=2, updates=1536)
                and argv[1:4]==["study192","ensemble","learn"], "wrong H6 training source")
    elif path.name in ("h7_login", "h8_balance", "h6_linear", "h8_linear"):
        from . import admission_audit, balanced_audit, compact_audit, plain_audit
        require(budget==dict(seed=192941,steps=12,pairs=2,updates=1536), "unregistered budget")
        if path.name == "h6_linear":
            compact_audit.sources([path.name])
            require(meta["argv"][1:] == compact_audit.fit_command(path.name), "wrong linear run")
        else:
            audit={"h7_login":admission_audit,"h8_balance":balanced_audit,"h8_linear":plain_audit}[path.name]
            require(audit.sources()[0][path.name] == meta, "wrong training source")
    elif path.name == "h5_exposure":
        from .field_audit import source_proof
        source_proof(meta, json.loads((folder("h3_duration")/"run.json").read_bytes()))
    else:
        require(argv[1:3] == ["study192", "learn"] and argv[argv.index("--run")+1] == path.name
                and budget == dict(seed=192941, steps=12, pairs=2, updates=1536)
                and {"--extend", "--context", "--metered"} <= set(argv)
                and not {"--scale", "--lr", "--factor", "--counts", "--work", "--unit"} & set(argv)
                and meta["hashes"]["learn192.py"] ==
                "4a74fa3b4e1669a38d909493264061d7dac8f6a0265f9af7c9398024aed6a140",
                "this audit is specific to the original H3 training rule")
    ul = files["updates.jsonl"].splitlines()
    el = files["episodes.jsonl"].splitlines()
    verify_updates(ul, series(validate(el, budget), 1))
    # validate sorts systems by index. Restore original launch order before
    # joining per-pair gradient norms, which are in job order, not key order.
    updates = [json.loads(x) for x in ul]
    episodes = [json.loads(x) for x in el]
    for u, row in enumerate(updates, 1):
        require(row["update"] == u and len(row["pair"]) == 2, f"bad update {u}")
        for j in range(4):
            # Check the key independently of catalog192 and without creating a world.
            raw = f"192-v1/fit/192941/{('estate', u, j//2)}".encode()
            idx = int.from_bytes(sha256(raw).digest()[:8], "little")
            e = episodes[4*(u-1)+j]
            require(e["index"] == idx and e["update"] == u and e["arm"] == j % 2
                    and e["split"] == "fit" and type(e["hash"]) is int
                    and e["elapsed_physical"] >= 86400 and 0 <= e["forced"] <= 12
                    and e["max_logit_spread"] >= 0 and e["exp_underflow"] >= 0,
                    f"invalid episode or pair order {u}/{j}")
    json.dumps([updates, episodes], allow_nan=False)
    return files, meta, updates, episodes


def checkpoints(path, updates):
    records, previous, shape = [], None, None
    for u in range(len(updates)+1):
        name = f"w{u:05d}.pt"
        raw = (path/name).read_bytes()
        w = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        actor = w["actor"]
        spec = [(key, tuple(p.shape), p.dtype) for key, p in actor.items()]
        if u == 0:
            shape = spec
        x = torch.cat([v.flatten() for v in actor.values()]).numpy()
        require(w["seed"] == 192941 and w["update"] == u and spec == shape
                and x.size == (30 if path.name in ("h6_linear","h8_linear") else 3387)
                and x.dtype == np.float64 and np.isfinite(x).all(),
                f"wrong actor or checkpoint {name}")
        r = dict(file=name, update=u, sha256=digest(raw), actor_norm=float(np.linalg.norm(x)))
        if u:
            step = updates[u-1]
            delta = float(np.linalg.norm(x-previous))
            error = abs(delta-step["delta"])
            require(error < 1.e-12 and abs(delta-.04*step["direction_norm"]) < 1.e-12,
                    f"actor displacement mismatch at {u}")
            r.update(delta=delta, delta_error=error)
        previous = x
        records.append(r)
    return records


def dominance(p):
    """Counterfactual algebra only: keep the same scores, omit non-severe costs.

    Let g=s+n, ||n||<=B, r=B/||g||. If r<1 the ray along s intersects
    a ball about g of radius B. Its angle to g is at most asin(r).
    The unit-vector displacement is at most twice the half-angle sine.
    Include the correction for the training denominator epsilon.
    """
    lengths, flags = p["contribution_norm"], p["severe"]
    require(len(lengths) == len(flags) == 12 and all(math.isfinite(x) and x>=0 for x in lengths),
            "invalid source lengths")
    if not any(flags):
        return None, 0.0
    norm = p["norm"]
    r = math.fsum(n for n, severe in zip(lengths, flags) if not severe)/norm
    bound = 2.
    if r < 1:
        bound = min(bound, 2*math.sin(.5*math.asin(r)) + 1.e-12/((1-r)*norm+1.e-12))
    return r, bound


def audit_step(step, episodes, checkpoint):
    """Two vectors determine a triangle. Reconstruct scalar projections only."""
    u, d, raw = step["update"], step["direction_norm"], step["raw_norm"]
    a, b = (p["norm"] for p in step["pair"])
    require(min(d, raw, a, b) > 0., f"undefined direction at update {u}")
    ra, rb = a/(a+1.e-12), b/(b+1.e-12)
    c = (4*d*d-ra*ra-rb*rb)/(2*ra*rb)
    require(abs(c) <= 1+1.e-12 and math.isclose(raw*raw, a*a+b*b+2*a*b*c, rel_tol=1.e-9),
            f"inconsistent pair geometry at {u}")
    # For each source, measure projection on a step of the same radius.
    raw_cos = [(a+b*c)/raw, (b+a*c)/raw]
    unit_cos = [(ra+rb*c)/(2*d), (rb+ra*c)/(2*d)]
    alignment = (a*unit_cos[0]+b*unit_cos[1])/raw
    require(abs(alignment-step["cosine"]) < 1.e-10, f"cosine mismatch at {u}")
    pairs, bounds = [], []
    for i, p in enumerate(step["pair"]):
        left, right = episodes[2*i:2*i+2]
        worst = max(left["backlog"], right["backlog"])
        severe = worst > 10000
        drain = max(left["elapsed_physical"], right["elapsed_physical"])-86400
        total = left["total"] + right["total"]
        err = abs(math.fsum(p["source_area_gap"])-(left["total"]-right["total"]))
        require(len(p["source_area_gap"]) == len(p["severe"]) == 12
                and err <= 1.e-8*total and any(p["severe"]) == severe
                and 0 <= p["max_error"] <= 1.e-7, f"pair ledger mismatch {u}/{i}")
        projection = checkpoint["delta"]**2 * (ra, rb)[i]*unit_cos[i]/(2*d)
        ratio, bound = dominance(p)
        bounds.append(bound)
        pairs.append(dict(index=left["index"], source_pair=i, total=total, nonsevere_bound=ratio,
                          requests=left["requests"]+right["requests"], area_error=err,
                          gap_s=abs(left["delay"]-right["delay"]), norm=p["norm"],
                          severe=severe, stable=not severe and drain <= 900, strict=worst <= 20,
                          delta2_projection=projection, raw_cos=raw_cos[i], unit_cos=unit_cos[i]))
    require(math.isclose(sum(p["delta2_projection"] for p in pairs), checkpoint["delta"]**2,
                         rel_tol=1.e-10), f"projection sum {u}")
    return dict(update=u, delta=checkpoint["delta"], pair_cos=c, alignment=alignment,
                relative_step_bound=sum(bounds)/(2*d),
                ratio=max(a, b)/min(a, b), cross_raw_unit=(a*rb+b*ra)*c/2,
                cross_raw_raw=a*b*c, cross_unit_unit=ra*rb*c, pairs=pairs)


def distribution(values):
    if not values:
        return None
    q = np.quantile(values, [0., .1, .5, .9, 1.]).tolist()
    return dict(mean=math.fsum(values)/len(values), min=q[0], p10=q[1],
                median=q[2], p90=q[3], max=q[4])


def cross(rows, field):
    if not rows:
        return None
    x = np.array([r[field] for r in rows])
    k = int(abs(x).argmax())
    n = len(x)
    return dict(mean=float(x.mean()), positive=int((x > 0).sum()),
                sd_over_root_n=float(x.std(ddof=1)/math.sqrt(n)) if n > 1 else None,
                max_abs_update=rows[k]["update"], max_abs_value=float(x[k]),
                omit_largest_sensitivity=float(np.delete(x, k).mean()) if n > 1 else None)


def geometry(rows):
    return dict(steps=len(rows), raw_unit_cos=distribution([r["alignment"] for r in rows]),
                norm_ratio=distribution([r["ratio"] for r in rows]),
                **{k: cross(rows, k) for k in ("cross_raw_unit", "cross_unit_unit", "cross_raw_raw")})


def behavior(rows):
    if not rows:
        return dict(episodes=0)
    return dict(episodes=len(rows), forced=sum(r["forced"] for r in rows),
                underflow=sum(r["exp_underflow"] for r in rows),
                weighted_s=math.fsum(r["total"] for r in rows)/sum(r["requests"] for r in rows),
                **{k: distribution([r[k] for r in rows]) for k in
                   ("copies", "max_logit_spread", "delay", "backlog")})


def discordant(episodes):
    """Same system and exogenous flow. Averages may include post-failure reactions."""
    matched = []
    for i in range(0, len(episodes), 2):
        a, b = sorted(episodes[i:i+2], key=lambda e: e["backlog"])
        if a["backlog"] <= 10000 < b["backlog"]:
            matched.append((b, a))
    result = dict(pairs=len(matched))
    for field in ("copies", "max_logit_spread", "forced"):
        gaps = [bad[field]-other[field] for bad, other in matched]
        result[field] = dict(higher=sum(x > 0 for x in gaps), lower=sum(x < 0 for x in gaps),
                             severe_minus_other=distribution(gaps))
    return result


def summarize(steps, episodes):
    pairs = [p for s in steps for p in s["pairs"]]
    severe = [e for e in episodes if e["backlog"] > 10000]
    strict = [e for e in episodes if e["backlog"] <= 20]

    def share(group, base, f):
        return math.fsum(map(f, group))/math.fsum(map(f, base))

    strata = {}
    for k in ("severe", "stable", "strict"):
        selected = [p for p in pairs if p[k]]
        strata[k] = dict(count=len(selected),
            area_share=share(selected, pairs, lambda p: p["total"]),
            norm_share=share(selected, pairs, lambda p: p["norm"]),
            norm2_share=share(selected, pairs, lambda p: p["norm"]**2),
            delta2_share=share(selected, pairs, lambda p: p["delta2_projection"]),
            weighted_s=math.fsum(p["total"] for p in selected)/sum(p["requests"] for p in selected)
                       if selected else None,
            gap_s=distribution([p["gap_s"] for p in selected]),
            raw_opposed=sum(p["raw_cos"] < 0 for p in selected),
            unit_opposed=sum(p["unit_cos"] < 0 for p in selected),
            raw_cos=distribution([p["raw_cos"] for p in selected]),
            unit_cos=distribution([p["unit_cos"] for p in selected]),
            both_pairs=geometry([s for s in steps if all(p[k] for p in s["pairs"])]))
    worst = sorted(episodes, key=lambda e: -e["total"])[:5]
    risky = [p for p in pairs if p["severe"]]
    both = [s for s in steps if any(p["severe"] for p in s["pairs"])]
    return dict(first=steps[0]["update"], through=steps[-1]["update"], pairs=len(pairs),
                severe_direction=dict(pairs=len(risky), updates=len(both),
                    within_1pct_norm=sum(p["nonsevere_bound"] <= .01 for p in risky),
                    within_10pct_norm=sum(p["nonsevere_bound"] <= .1 for p in risky),
                    within_1pct_step=sum(s["relative_step_bound"] <= .01 for s in both)),
                requests=sum(r["requests"] for r in episodes),
                by_pair=strata, all_steps=geometry(steps),
                severe_episode_area_share=share(severe, episodes, lambda e: e["total"]),
                severe_episode_display_share=share(severe, episodes, lambda e: -e["reward"]),
                top5_episode_area_share=share(worst, episodes, lambda e: e["total"]),
                largest=[{k: e[k] for k in ("update", "index", "arm", "delay", "total",
                         "backlog", "copies", "forced", "max_logit_spread")} for e in worst],
                behavior=dict(all=behavior(episodes), severe=behavior(severe), strict=behavior(strict),
                              one_arm_severe=discordant(episodes)))


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run", required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    path, out = folder(args.run), folder(args.out)
    require(0 < args.through <= 1536 and args.block > 0 and not out.exists(), "budget or occupied output")
    torch.set_num_threads(1)
    files, meta, updates, episodes = sources(path, args.through)
    ck = checkpoints(path, updates)
    steps = [audit_step(r, episodes[4*i:4*i+4], ck[i+1]) for i, r in enumerate(updates)]
    result = dict(run=args.run, source_revision=meta["revision"], through=args.through,
                  block=args.block, checkpoint_delta_error_max=max(c["delta_error"] for c in ck[1:]),
                  logged_max_replay_error=max(p["max_error"] for s in updates for p in s["pair"]),
                  all=summarize(steps, episodes), blocks=[
                      summarize(steps[i:i+args.block], episodes[4*i:4*(i+args.block)])
                      for i in range(0, len(steps), args.block)])
    result["definitions"] = [
        "Episode metrics use 12 deployments. Copies are episode means and logit spreads are episode maxima.",
        "one_arm_severe compares matched arms. Post-failure responses can affect the whole-episode measures.",
        "Severe if either arm exceeds 10000 at any frame end. Stable requires neither and both drains <=900 s.",
        "Strict requires both frame-end maxima <=20. Pair shares include both arms. All shares are fractions.",
        "g is the pair cost gradient. v=g/(norm(g)+1e-12). H3, H5 and H6 take the negative of d=(v1+v2)/2 times 0.04.",
        "delta2_share uses each component dotted with the actual step, divided by total step energy.",
        "Only step lengths are checked directly from weights. Pair geometry follows logged norms, not vector replay.",
        "raw_cos and unit_cos compare each g to the raw sum and d. raw_unit_cos compares these two directions.",
        "cross_raw_unit=(g1.v2+g2.v1)/2 estimates E[g].E[v] conditional on the current controller for iid pairs.",
        "Both-pair strata condition on outcomes. Changing controllers preclude a fixed-policy interpretation.",
        "sd_over_root_n is descriptive. Omitting one term is sensitivity only. No observations are excluded.",
        "An in-sample projection or an extreme legal logit range does not establish any causal performance effect."
    ]
    files["summary.json"] = encode(result)
    files["checkpoints.json"] = encode(ck)
    files["geometry.jsonl"] = b"".join((json.dumps(s, allow_nan=False)+"\n").encode() for s in steps)
    audit = dict(command=vars(args), source_revision=meta["revision"], source=args.run,
                 source_prefix_lines={"episodes.jsonl": 4*args.through, "updates.jsonl": args.through},
                 source_run_metadata="run.json", source_checkpoint_hashes="checkpoints.json",
                 code_sha256={p.name: digest(p.read_bytes()) for p in
                              [Path(__file__), Path(__file__).with_name("learning_curves.py"),
                               Path(__file__).with_name("paired_runs.py")]},
                 sha256={name: digest(data) for name, data in files.items()})
    files["manifest.json"] = encode(audit)
    out.mkdir()
    for name, data in files.items():
        with (out/name).open("xb") as f:
            f.write(data)
        require((out/name).read_bytes() == data, name)
    print(out, "manifest sha256", digest(files["manifest.json"]))


if __name__ == "__main__":
    main()
