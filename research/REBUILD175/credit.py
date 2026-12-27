"""REBUILD175 pre-update branch audit. No environment or training calls.

python -B research/REBUILD175/credit.py --run F_175001_b --until 20 --checkpoint 10
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents.actor175 import Legal, Policy
from research.REBUILD175.diagnose import read
from research.REBUILD175.pressure import path_incidence

RESULTS = ROOT / "runs/results/REBUILD175"
INPUTS = ("h", "valid", "nodes", "stages", "links", "previous", "residual", "feedback",
          "alpha", "demand_beta", "carry", "t")
MODELS = ("odds", "negative_q", "negative_resource_q", "odds_without_cost",
          "suffix", "suffix_excess", "suffix_entropy_centered")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(run, meta, step):
    files = list(run.glob(f"u{step:04d}_*/integrity.json"))
    if not files:
        return None
    if len(files) != 1:
        raise ValueError(f"ambiguous checkpoint at {step}")
    manifest = json.loads(files[0].read_text("utf8"))
    f = files[0].parent / "state.pt"
    if manifest["step"] != step or digest(f) != manifest["files"]["state.pt"]:
        raise ValueError("invalid local checkpoint")
    data = torch.load(f, map_location="cpu", weights_only=False)
    if data["step"] != step or data["meta"] != meta:
        raise ValueError("wrong training run")
    model = Policy(meta["variant"]).eval()
    model.load_state_dict(data["learner"]["policy"])
    return model, dict(step=step, path=str(f.parent.name), sha256=manifest["files"]["state.pt"])


def boundary(d, i, routes, variant):
    # Whitelist pre-action tensors. Neither Y, target, V, branch costs nor the
    # next boundary may enter the policy. Traces store full observations for L.
    state = {}
    for field in INPUTS:
        a = d[field]
        np.testing.assert_array_equal(a[i], a[8])
        state["beta" if field == "demand_beta" else field] = torch.tensor(a[i])
    if variant == "L":
        h = state["h"].numpy()
        valid = state["valid"].numpy().astype(bool)
        h[:] = h.transpose(2, 0, 1)[valid].mean() if valid.any() else 0.
        h[:, :, ~valid] = 0.
        # The low model consumes h.mean() and aggregate CPU information only.
        for f in ("previous", "residual", "stages", "links", "feedback", "carry", "alpha", "beta"):
            state[f].zero_()
        state["nodes"][:, 1:] = 0.
    state["routes"] = routes if variant == "F" else torch.zeros_like(routes)
    return state


def sequence(legal, x, order, ids, logs):
    # Reconstruct *continuation-feasible* supports, not the capacity tables.
    covered, choices = 0, []
    if not np.isfinite(logs).all() or (logs > 1.e-8).any():
        raise ValueError("recorded log probabilities")
    for k, j in enumerate(order):
        masks, rows, valid = legal.candidates(k, covered)
        ix = int(ids[k])
        if not 0 <= ix < len(valid) or not valid[ix] or not np.array_equal(rows[ix], x[:, j]):
            raise ValueError("recorded choice or mask")
        choices.append((torch.from_numpy(rows), torch.from_numpy(valid), ix))
        covered |= int(masks[ix])
    if covered != 2**22-1:
        raise ValueError("incomplete coverage")
    return choices


@torch.no_grad()
def frozen(snapshot, step, state, order, split, seq, logs, log_count_gap):
    policy, meta = snapshot
    if meta["step"] >= step:
        raise ValueError("future checkpoint")
    static = policy.prefix.encode(state)
    order = torch.from_numpy(order.astype(np.int64))
    same_policy = meta["step"] + 1 == step
    result = dict(checkpoint=meta, matching_behavior=same_policy)
    totals = []
    max_err = 0.
    for side, path in enumerate(seq):
        # Construct the actual prefix from earlier choices only. At the cut
        # evaluate both sets before committing either one to the prefix.
        x, known = torch.zeros(1, 22, 32), torch.zeros(1, 32)
        lp_sum = entropy = 0.
        for k, (rows, ok, ix) in enumerate(path):
            if k >= split:
                values = policy.prefix.decode(static, x, known, order[k:k+1])
                lp, signal, q = policy.distribution(values, 0, rows, ok)
                max_err = max(max_err, abs(float(lp[ix])-logs[side, k]))
                lp_sum += float(lp[ix])
                entropy -= float(lp[ok].exp() @ lp[ok])
                if k == split and side == 0:
                    a, b = ix, seq[1][k][2]
                    va = values.realized(rows[a:a+1]).double()[0]
                    vb = values.realized(rows[b:b+1]).double()[0]
                    delta = (va-vb)*1.e6
                    odds = float(lp[a]-lp[b])
                    gain = float(torch.nn.functional.softplus(policy.actor.gain(values.features[0].mean(0))))
                    signal_gap = float(signal[a]-signal[b])
                    result.update(odds=odds, negative_q=float(q[b]-q[a])*1.e6,
                                  negative_resource_q=-float(delta[:136].sum()),
                                  q_cpu_delta=float(delta[:32].sum()),
                                  q_link_delta=float(delta[32:136].sum()),
                                  q_future_delta=float(delta[-1]),
                                  gain=gain, cost_odds=-gain*signal_gap,
                                  odds_without_cost=odds+gain*signal_gap,
                                  cut_entropy=-float(lp[ok].exp() @ lp[ok]))
            x[0, :, order[k]] = rows[ix]
            known[0, order[k]] = 1.
        totals.append((lp_sum, entropy))
    if same_policy and max_err > 1.e-6:
        raise AssertionError(("pre-update replay mismatch", step, max_err))
    raw, ent = np.subtract(*totals).tolist()
    result.update(suffix=raw, suffix_excess=raw+log_count_gap,
                  suffix_entropy_centered=raw+ent, entropy_by_path=[r[1] for r in totals],
                  replay_error=max_err if same_policy else None)
    return result


def pair(run, meta, row, routes, fixed):
    step, split, i = row["step"], row["split"], 2*row["pair"]
    if not 0 <= split < 32 or Path(row["trace"]).name != row["trace"]:
        raise ValueError("recorded trace")
    path = run / row["trace"]
    if row["seeds"][row["pair"]] != row["seeds"][4] or row["starts"][row["pair"]] != row["starts"][4]:
        raise ValueError("different branch origin")
    with np.load(path, allow_pickle=False) as d:
        order = d["order"][i]
        np.testing.assert_array_equal(order, d["order"][8])
        state = boundary(d, i, routes, meta["variant"])
        ids, logs = d["indices"][[i, 8]], d["logp"][[i, 8]].astype(float)
        np.testing.assert_array_equal(ids[0, :split], ids[1, :split])
        np.testing.assert_allclose(logs[0, :split], logs[1, :split], atol=1.e-7, rtol=0)
        legal = Legal(d["nodes"][i], d["stages"][i], order)
        x = d["x"]
        seq = [sequence(legal, x[j], order, ids[u], logs[u]) for u, j in enumerate((i, 8))]
        counts = np.array([[int(ok.sum()) for _, ok, _ in p[split:]] for p in seq])
        if not torch.equal(seq[0][split][1], seq[1][split][1]):
            raise ValueError("cut supports differ")
        gap = float(np.log(counts[0]).sum()-np.log(counts[1]).sum())
        ll = float((logs[0]-logs[1])[split:].sum())
        out = dict(step=step, trace=row["trace"], trace_sha256=digest(path), main_stream=i//2,
                   split=split, node=int(order[split]), cut_ids=ids[:, split].tolist(),
                   counts=counts.tolist(), same_support_sizes=bool(np.array_equal(*counts)),
                   same_cut_choice=bool(ids[0, split] == ids[1, split]),
                   suffix=ll, uniform_suffix=-gap, suffix_excess=ll+gap,
                   odds=float(logs[0, split]-logs[1, split]))
        if step > fixed[1]["step"]:
            out["fixed"] = frozen(fixed, step, state, order, split, seq, logs, gap)
        # Separate exact behavior-policy evidence from later off-policy reuse.
        if step == fixed[1]["step"] + 1:
            out["behavior"] = out["fixed"]
        elif step > 1:
            previous = checkpoint(run, meta, step-1)
            if previous:
                out["behavior"] = frozen(previous, step, state, order, split, seq, logs, gap)

        # The logged physical prediction was produced before optimizing the
        # current batch. Only first-period full matrices share the same state.
        prediction = d["prediction"][:, 3296:].astype(float).sum(1)
        pred_delta = float(prediction[i]-prediction[8])
        cost = d["cost"].astype(float)
        now = float(cost[i]-cost[8])
        two = float(cost[i:i+2].sum()-cost[8:].sum())
        # Training logged the double sum of elementwise float32 differences.
        # Reconstruct precisely that order for the log check. Keep independent
        # float64 billing above for the measured intervention effects.
        def logged_delta(v):
            return float((v[i].astype(np.float32)-v[8].astype(np.float32)).astype(float).sum())
        np.testing.assert_allclose([logged_delta(d["prediction"][:,3296:]),
                                    logged_delta(d["boundary_dwell"]), two],
                                   [row["delta_pred"],row["delta_actual"],row["pair_delta"]],
                                   rtol=1.e-11,atol=1.e-5)

        out.update(negative_predicted=-pred_delta, current_delta=now, two_delta=two,
                   main_cost=cost[i:i+2].tolist(), sibling_cost=cost[8:].tolist())
    return out


def compare(p, target):
    x, y = np.sign(p), np.sign(target)
    active = (x != 0) & (y != 0)
    agree = int((x[active] == y[active]).sum())
    n = int(active.sum())
    return dict(agree=agree, disagree=n-agree, ties=int(len(x)-n),
                fraction=agree/n if n else None)


def report(rows, key=None):
    sub = [r for r in rows if key is None or key in r]
    if not sub:
        return dict(pairs=0)
    data = sub if key is None else [r[key] for r in sub]
    now, two = ([-r[k] for r in sub] for k in ("current_delta", "two_delta"))
    methods = MODELS if key else ("suffix", "uniform_suffix", "suffix_excess", "odds", "negative_predicted")
    scores = {m: [d[m] for d in data] for m in methods}
    summary = dict(pairs=len(sub), split_ties=sum(r["same_cut_choice"] for r in sub),
                   current_vs_two=compare(now, two))
    for m, values in scores.items():
        summary[m] = dict(current=compare(values, now), two=compare(values, two))
    comparisons = [("suffix", "suffix_excess"), ("odds", "suffix")]
    if key:
        comparisons += [("odds", "negative_q"), ("odds", "odds_without_cost"),
                        ("negative_q", "negative_resource_q"), ("suffix", "suffix_entropy_centered")]
    else:
        comparisons += [("odds", "negative_predicted"), ("suffix_excess", "negative_predicted")]
    summary["preference_comparisons"] = {a+"_vs_"+b: compare(scores[a], scores[b])
                                         for a, b in comparisons}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="F_175001_b")
    parser.add_argument("--until", type=int)
    parser.add_argument("--checkpoint", type=int, default=10)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args.run):
        parser.error("invalid run ID")
    run = RESULTS / args.run
    meta = json.loads((run/"run.json").read_text("utf8"))
    for source in ("agents/actor175.py", "agents/legal174.py", "simulation/native/scenario.hpp"):
        if digest(ROOT/source) != meta["source"][source]:
            raise ValueError("source drift: " + source)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = read(run, args.until)
    if not 0 < args.checkpoint < len(rows):
        parser.error("freeze a saved checkpoint strictly before the last update")
    fixed = checkpoint(run, meta, args.checkpoint)
    if fixed is None:
        parser.error("missing frozen snapshot")
    routes = torch.from_numpy(path_incidence().reshape(1024, 104).T.astype(np.uint8).copy())
    pairs = [pair(run, meta, r, routes, fixed) for r in rows]
    results = dict(run=args.run, commit=meta["commit"], script_sha256=digest(Path(__file__)),
                   through=len(rows), fixed_checkpoint=fixed[1],
                   definitions=[
                       "Deltas are main minus sibling in request seconds. Positive scores favor main.",
                       "suffix is first-period log-likelihood difference from the preselected cut.",
                       "suffix_excess removes log likelihood under per-prefix uniform feasible draws.",
                       "That removes support size, not all entropy. suffix_entropy_centered adds the difference in exact on-path Shannon entropies.",
                       "odds compares the two sets at the original shared cut, with identical legal support.",
                       "negative_q uses the model cost including centered future. negative_predicted uses the first-period full-matrix physical estimate.",
                       "Two-period realized cost includes settlement if present. No second-period state enters any score.",
                       "Behavior snapshots are from step-1. Fixed snapshot is scored only on later rows, which use evolving behavior suffixes.",
                       "These are paired observational concordances. Likelihood is not value. Later actions vary and one pair cannot isolate a causal set effect."
                   ], recorded=report(pairs),
                   same_support_sizes=report([r for r in pairs if r["same_support_sizes"]]),
                   differing_support_sizes=report([r for r in pairs if not r["same_support_sizes"]]),
                   behavior=report(pairs, "behavior"), fixed=report(pairs, "fixed"), pairs=pairs)
    dest = run / f"credit_{args.checkpoint:04d}_{len(rows):04d}.json"
    dest.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(dest)
    print(json.dumps({k:results[k] for k in ("recorded", "behavior", "fixed")}))


if __name__ == "__main__":
    main()
