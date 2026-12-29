"""Frozen H3 cold-start audit, 8 policy draws crossed with 8 external streams.

Every row is drawn once before any traffic outcomes are known. Selection is
retrospective diagnostics only. This module has no optimizer or training API.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from hashlib import sha256
import json
import time

import numpy as np
import torch

from simulation.catalog192 import AP, B, draw, provision, key
from simulation.world192 import OUT, STEP, World
from training.agent192 import estimate, sample
from training.management192 import config
from training.run192 import start, write
from training.validate192 import get

SOURCE = "h3_duration"
UPDATE = 160
SYSTEMS = range(193001, 193025)
SIZE = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decompose(delay, weights):
    """Orthogonal finite-grid effects. Uniform rows, specified column mass."""
    w = weights / weights.sum()
    row = delay @ w
    column = delay.mean(0)
    mean = row.mean()
    residual = delay - row[:, None] - column + mean
    variance = dict(deployment=np.mean((row - mean)**2),
                    traffic_and_dispatch=((column - mean)**2) @ w,
                    interaction=(residual**2 @ w).mean())
    total = (((delay - mean)**2) @ w).mean()
    np.testing.assert_allclose(sum(variance.values()), total, rtol=1e-10, atol=1e-16)
    return dict(mean_s=mean, row_s=row, column_s=column, total_s2=total,
                effects_s2=variance, fractions=(
                    {k: v / total for k, v in variance.items()} if total else None))


def equal_grid_moments(grid, n):
    """Method of moments for iid rows and iid columns, conditional on the estate.

    The empirical variance of each row mean includes interaction variance / n.
    Retain negative estimates. This correction does not apply to size weights.
    """
    v = grid["effects_s2"]
    interaction = v["interaction"] * (n / (n - 1))**2
    return dict(deployment=v["deployment"] * n / (n - 1) - interaction / n,
                traffic_and_dispatch=v["traffic_and_dispatch"] * n / (n - 1) - interaction / n,
                interaction=interaction)


def diagnostics(total, requests, backlog, drain_s):
    """Columns 0..n/2-1 nominate one row. All comparisons use the remaining columns."""
    n = len(total)
    shape = (n, n)
    require(n >= 2 and n % 2 == 0 and all(a.shape == shape and np.isfinite(a).all()
            and (a >= 0).all() for a in (total, requests, backlog, drain_s)), "invalid grid")
    require((requests > 0).all() and (requests == requests[0]).all(), "unpaired requests")
    require((total > 0).all(), "missing area")
    severity = backlog > 10000
    unstable = severity | (drain_s > 900.)
    delay = total / requests
    weighted = decompose(delay, requests[0])
    equal = decompose(delay, np.ones(n))

    def summarize(c, a, b, d):
        return dict(total_s=float(c.sum()), requests=int(a.sum()), cases=c.size,
                    delay_s=c.sum()/a.sum(), severe=int(b.sum()), unstable=int(d.sum()),
                    severe_rate=b.mean(), unstable_rate=d.mean())

    split = n // 2
    first = total[:, :split].sum(1)
    held = total[:, split:]
    # Every row sees exactly the same requests within each column. Minimizing
    # total residence therefore minimizes the all-request mean. Ties use first.
    choices = dict(all_draws=slice(None), nominated=int(first.argmin()),
                   hindsight_fixed=int(held.sum(1).argmin()),
                   hindsight_per_stream=held.argmin(0))
    comparisons = {}
    for label, rows in choices.items():
        cols = np.arange(split, n)
        part = summarize(*(x[rows, cols] for x in (total, requests, severity, unstable)))
        comparisons[label] = part
    base = comparisons["all_draws"]["delay_s"]
    picked = comparisons["nominated"]["delay_s"]
    return dict(
        all=summarize(total, requests, severity, unstable), peak=int(backlog.max()),
        distinct_stream_requests=int(requests[0].sum()), first_row_delay_s=first/requests[0, :split].sum(),
        indices={k: v for k,v in choices.items() if k != "all_draws"},
        held=comparisons, held_gain=1 - picked/base,
        held_gap_to_fixed_s=picked - comparisons["hindsight_fixed"]["delay_s"],
        held_gap_to_per_stream_s=picked - comparisons["hindsight_per_stream"]["delay_s"],
        request_weighted=weighted, equal_grid=equal, equal_grid_moments_s2=equal_grid_moments(equal, n))


def aggregate(reports):
    """Paired system bootstrap. Do not count 64 correlated cells as 64 systems."""
    n = len(reports)
    require(n > 0, "no systems")
    rng = np.random.default_rng(key("audit", SYSTEMS.start, "crossed-bootstrap"))
    ix = np.vstack((np.arange(n), rng.integers(n, size=(4000, n))))

    def measure(items):
        def sums(k):
            return np.array([z[k] for z in items])[ix].sum(1)
        cost, req, cases = sums("total_s"), sums("requests"), sums("cases")
        delay = cost/req
        severe, unstable = sums("severe"), sums("unstable")
        summary = dict(total_s=cost[0], requests=req[0], cases=cases[0], delay_s=delay[0],
                       severe=severe[0], unstable=unstable[0], severe_rate=severe[0]/cases[0],
                       unstable_rate=unstable[0]/cases[0])
        return summary, delay

    def interval(x):
        return dict(value=x[0], paired_system_95=np.quantile(x[1:], [.025,.975]))

    all_cells, _ = measure([r["all"] for r in reports])
    held, series = {}, {}
    for k in reports[0]["held"]:
        held[k], series[k] = measure([r["held"][k] for r in reports])
    gains = np.array([r["held_gain"] for r in reports])
    chosen = series["nominated"]
    components = {}
    for scheme in ("request_weighted", "equal_grid", "equal_grid_moments_s2"):
        parts = [x[scheme] if scheme.endswith("_s2") else x[scheme]["effects_s2"] for x in reports]
        components[scheme] = {k: np.mean([row[k] for row in parts]) for k in parts[0]}
    return dict(systems=n, all=all_cells, held=held,
                distinct_stream_requests=sum(r["distinct_stream_requests"] for r in reports),
                held_weighted_gain=interval(1-chosen/series["all_draws"]),
                held_median_gain=interval(np.median(gains[ix], axis=1)),
                held_system_wins=int((gains > 0).sum()), held_system_ties=int((gains == 0).sum()),
                held_gap_to_fixed_s=interval(chosen - series["hindsight_fixed"]),
                held_gap_to_per_stream_s=interval(chosen - series["hindsight_per_stream"]),
                mean_within_system_effects_s2=components)


def traffic(s, j):
    """Change the traffic and uniform dispatch keys only. Ignore newly generated caps."""
    clone = replace(s, index=key("audit", s.index, ("traffic", j)))
    require(all(getattr(s, f.name) is getattr(clone, f.name)
                for f in fields(s) if f.name != "index"), "physical estate changed")
    cdf, _ = clone.exogenous(STEP)
    return clone, cdf


def cold(w):
    require(w.t == 0 and w.last is None and w.net is None and not any(
        a.any() for a in (w.pins, w.previous, w.cached, w.history, w.residual)), "not cold")


@torch.no_grad()
def deployments(s, caps, management, model, n):
    actor, fore, response, factor, _ = model
    xs, traces = [], []
    seed = key("audit", s.index, "eval")
    # No actual future traffic is even generated for the crossed columns yet.
    with World(s, STEP, tape=(np.zeros((STEP, AP*B)), caps), management=management) as w:
        cold(w)
        rate = estimate(fore, w.history[:0]).double().numpy()
        for d in range(n):
            action_key = key("audit", s.index, ("actor", seed, d, 0))
            t = sample(w, actor, response, rate, np.random.default_rng(action_key), factor=factor)
            replay = sample(w, actor, response, rate, None, fixed=t.ids, factor=factor)
            for k in ("ids", "x", "mask", "dynamic", "load", "logp"):
                np.testing.assert_array_equal(getattr(t, k), getattr(replay, k))
            err = float(np.max(np.abs(t.replay(actor)[0].numpy() - t.logp)))
            require(err <= 1e-7, "action replay mismatch")
            xs.append(t.x)
            traces.append(dict(key=action_key, ids=t.ids, logp=t.logp, copies=int(t.x.sum()),
                               forced=bool(t.mask[-1].sum() == 1), replay_error=err,
                               exp_underflow=t.underflow, max_logit_spread=t.max_range))
            cold(w)
            del t, replay
    require(len({t["key"] for t in traces}) == n, "duplicate policy key")
    return np.stack(xs), traces, rate


def experiment(i, model, n=SIZE):
    """One in-memory grid. Nonstandard n is used only by small regression tests."""
    t0 = time.perf_counter()
    s = provision(draw("audit", i))
    _, caps = s.exogenous(STEP)
    original_caps = caps.copy()
    management = config(s, 100.)
    x, traces, rate = deployments(s, caps, management, model, n)
    original_x = x.copy()
    streams, rows = [], [[None]*n for _ in range(n)]
    ledger = dict(x=x, caps=caps, rates=rate, layers=management[0], ingress=management[1],
                  history=np.empty((n, STEP, AP, B), dtype=np.int32),
                  cdf=np.empty((n, STEP, AP*B)))
    radio = None
    for j in range(n):
        col, cdf = traffic(s, j)
        ledger["cdf"][j] = cdf
        info = dict(index=col.index, arrival_key=key("audit", col.index, "arrival"),
                    dispatch_key=key("audit", col.index, ("S", 0)))
        streams.append(info)
        for d in range(n):
            t = time.perf_counter()
            with World(col, STEP, tape=(cdf, caps), management=management) as w:
                cold(w)
                w.advance(x[d])
                row = w.summary()
                row.update(d=d, j=j, drain_s=row["elapsed_physical"] - STEP*900,
                           wall_s=time.perf_counter()-t)
                rows[d][j] = row
                np.testing.assert_array_equal(w.previous, original_x[d])
                np.testing.assert_array_equal(w.cached, original_x[d])
                np.testing.assert_array_equal(w.caps, original_caps)
                np.testing.assert_array_equal(w.cdf, ledger["cdf"][j])
                require(w.out[-1,23] == 0 and row["requests"] > 0, "unsettled or empty flow")
                # Every request uses the same AP on ingress and final return.
                # Dispatch can alter timing, but not aggregate radio workload.
                ap_work = w.resources_sum[-AP:, 1]
                if d == 0:
                    ledger["history"][j] = w.history
                    info.update(hash=row["hash"], requests=row["requests"])
                    radio = ap_work.copy()
                require((info["hash"], info["requests"]) == (row["hash"], row["requests"]),
                        "external event mismatch")
                np.testing.assert_array_equal(w.history, ledger["history"][j])
                np.testing.assert_allclose(ap_work, radio, rtol=1e-10, atol=1e-9)
                for k, v in dict(frames=w.out, hist=w.hist, resources=w.resources_sum,
                                 pairs=w.pairs_sum, exposure=w.exposure[0], pulls=w.pulls[0]).items():
                    if k not in ledger:
                        ledger[k] = np.empty((n, n, *v.shape), dtype=v.dtype)
                    ledger[k][d, j] = v
    for name in ("index", "arrival_key", "dispatch_key"):
        require(len({stream[name] for stream in streams}) == n, "duplicate external key")

    def grid(k):
        return np.array([[cell[k] for cell in row] for row in rows])

    stats = diagnostics(grid("total"), grid("requests"), grid("backlog"), grid("drain_s"))
    report = dict(index=i, nodes=s.n, sources=s.sources, streams=streams, actions=traces,
                  distinct_matrices=len({a.tobytes() for a in x}), rows=rows,
                  stats=stats, wall_s=time.perf_counter()-t0)
    return report, ledger


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args(argv)
    require(args.workers > 0, "workers must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()
    model = get(SOURCE, UPDATE, "base", snapshot=True)
    original = json.loads((OUT/SOURCE/"run.json").read_bytes())
    require("--context" in original["argv"] and model[2].extend and not model[2].scale,
            "expected the original H3 configuration")
    folder = start(args)
    current = json.loads((folder/"run.json").read_bytes())
    require(original["dll"] == current["dll"], "engine changed")
    for name in ("catalog192.py", "world192.py", "management192.py", "forecast192.py", "noise192.py"):
        require(original["hashes"][name] == current["hashes"][name], f"{name} changed")
    write(folder/"protocol.json", dict(
        source=f"{SOURCE}:{UPDATE}:base", revision=original["revision"], checkpoint_sha256=model[-1],
        systems=list(SYSTEMS), draws=SIZE, streams=SIZE, steps=1, split="audit", management_mbps=100,
        notes=[
            "Rows are independent policy draws from empty history. Repeated matrices are retained.",
            "Columns vary both traffic and uniform S noise. Fixed population, capacities and topology.",
            "Ledger axes: x[d], history[j], cdf[j], all physical outcomes [d,j]. All cells settle.",
            "All request totals count repeated execution. distinct_stream_requests counts each column once.",
            "Severe: frame end >10000. Unstable: severe or natural drain >900s.",
            "Columns 0..3 nominate a single row by pooled request mean. Columns 4..7 score it.",
            "Hindsight fixed and per-stream choices are retrospective diagnostics only.",
            "Positive gain is lower delay. Hindsight gaps are nominated minus hindsight delay.",
            "Weighted and equal-grid effects are finite-grid variances of cell mean delays.",
            "Equal-grid iid moments correct finite row/column bias and can be negative.",
            "Resampling is by system. This development diagnostic cannot establish learnability."]))

    def run_one(i):
        record, tape = experiment(i, model)
        path = folder/f"{i}.npz"
        np.savez_compressed(path, **tape)
        record["ledger_sha256"] = sha256(path.read_bytes()).hexdigest()
        write(folder/f"{i}.json", record)
        print(i, "delay", record["stats"]["all"]["delay_s"],
              "held gain", record["stats"]["held_gain"], flush=True)
        return record["stats"]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(run_one, SYSTEMS))
    result = aggregate(reports)
    require(result["all"]["cases"] == len(SYSTEMS)*SIZE**2, "incomplete crossing")
    write(folder/"summary.json", dict(wall_s=time.perf_counter()-t0, **result))
