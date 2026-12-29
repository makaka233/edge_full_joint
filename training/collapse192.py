"""Frozen H3 feature ablations, one checkpoint per call. No policy fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from types import SimpleNamespace
import time

import numpy as np
import torch

from simulation.catalog192 import AP, B, M, draw, key, provision
from simulation.world192 import OUT, STEP
from training.learn192 import rollout
from training.run192 import start, write
from training.validate192 import get


SOURCE = "h3_duration"
PANELS = (0, 24)
STEPS = 12
MODES = ("base", "mean_b", "mean_c", "mean_bc", "flat_ap")
TIMERS = {"actor_s", "engine_s", "wall_s"}
KEYS = set("history x frames hist pulls resources pairs exposure paths logp count rates load measured offered".split())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def mean_cells(values):
    """One mean per output channel over the entire unmasked M*n grid."""
    cells = values[:-1]
    return torch.cat((cells.mean(0, keepdim=True).expand_as(cells), values[-1:]))


class MeanActor(torch.nn.Module):
    def __init__(self, actor, mode):
        super().__init__()
        require(mode in ("mean_b", "mean_c", "mean_bc"), "unknown actor ablation")
        self.actor = actor
        self.mode = mode

    def forward(self, z):
        b, c = self.actor(z)
        size = M * z.shape[1] + 1
        require(z.shape[0] == M and b.shape == (size,) and c.shape == (size, 11),
                "expected H3 cell coefficients plus STOP")
        return (mean_cells(b) if self.mode != "mean_c" else b,
                mean_cells(c) if self.mode != "mean_b" else c)


class FlatForecast(torch.nn.Module):
    def __init__(self, forecast):
        super().__init__()
        self.forecast = forecast

    def forward(self, history, lengths):
        # The production rollout promotes the output to float64. Promote
        # before summing so AP flattening does not round the service totals.
        rate = self.forecast(history, lengths).double()
        require(rate.shape == (len(history), AP, B), "expected AP by service forecast")
        return rate.mean(1, keepdim=True).expand_as(rate).contiguous()


def policies(model):
    actor, forecast, response, factor, _ = model
    require(not factor and response.extend and not response.scale, "expected frozen H3")
    pairs = {"base": (actor, forecast)}
    for mode in ("mean_b", "mean_c", "mean_bc"):
        pairs[mode] = (MeanActor(actor, mode).eval(), forecast)
    pairs["flat_ap"] = (actor, FlatForecast(forecast).eval())
    return pairs


def references(checkpoint, digest):
    """Require completed, matching validate panels before launching a new run."""
    label = f"{SOURCE}-{checkpoint}-base"
    refs = {}
    for first in PANELS:
        path = OUT/f"h3_dev_{first}_{checkpoint}"
        meta, sources, summary = (read(path/f"{k}.json") for k in ("run", "sources", "summary"))
        argv = meta["argv"]
        require(argv[1:3] == ["study192", "validate"] and sources.get(label) == digest
                and summary["results"][label]["cases"] == 12, f"reference mismatch {path}")
        for name, value in (("--first", first), ("--systems", 12), ("--steps", STEPS)):
            require(int(argv[argv.index(name)+1]) == value, f"reference {name} {path}")
        for i in range(first, first+12):
            rows = read(path/f"{i}.json")[label]
            tape = path/f"{i}_{label}_0.npz"
            require(len(rows) == 1 and rows[0]["index"] == i and rows[0]["arm"] == 0
                    and rows[0]["steps"] == STEPS and rows[0]["split"] == "dev"
                    and rows[0]["seed"] == key("dev", i, "eval") and tape.is_file(),
                    f"invalid validation system {i}")
            refs[i] = (rows[0], tape)
    return refs


def check_reference(episode, reference):
    expected, path = reference
    require(expected.keys() == episode.row.keys() and TIMERS <= expected.keys(),
            "different reference fields")
    for k in expected.keys() - TIMERS:
        require(episode.row[k] == expected[k], f"base row mismatch {k} in {path}")
    with np.load(path, allow_pickle=False) as prior:
        require(len(prior.files) == len(KEYS) and set(prior.files) == episode.tape.keys() == KEYS,
                "different tape fields")
        for k in KEYS:
            # rollout retains pulls as a list until np.savez converts it.
            a, b = prior[k], np.asarray(episode.tape[k])
            require(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(b).all()
                    and a.tobytes() == b.tobytes(), f"base tape mismatch {k} in {path}")


def check_pair(base, other, mode):
    for k in ("index", "arm", "split", "steps", "seed", "hash", "requests", "decisions", "nodes"):
        require(base.row[k] == other.row[k], f"unpaired {k}")
    a, b = base.tape, other.tape
    np.testing.assert_array_equal(a["history"], b["history"])
    np.testing.assert_array_equal(a["offered"][:, 2], b["offered"][:, 2])
    if mode == "flat_ap":
        np.testing.assert_allclose(a["rates"].sum(1), b["rates"].sum(1), rtol=1e-13, atol=1e-13)
        require((b["rates"] == b["rates"][:, :1]).all(), "unequal AP rate")
    else:
        np.testing.assert_array_equal(a["rates"], b["rates"])
    require(b["frames"][-1, 23] == 0 and b["hist"].sum() == other.row["requests"] > 0,
            "incomplete settlement")
    np.testing.assert_allclose(b["exposure"].sum(), other.row["total"], rtol=1e-8)
    return dict(changed_deployments=int(np.any(a["x"] != b["x"], axis=(1,2)).sum()),
                changed_cells=int(np.count_nonzero(a["x"] != b["x"])))


def evaluate(i, model, variants, reference):
    s = provision(draw("dev", i))
    tape = s.exogenous(STEPS * STEP)
    args = SimpleNamespace(seed=key("dev", i, "eval"), steps=STEPS, factor=model[3])
    for mode in MODES:
        actor, forecast = variants[mode]
        e = rollout(s, tape, actor, forecast, model[2], None, 0, args)
        if mode == "base":
            check_reference(e, reference)
            base = e
        changes = check_pair(base, e, mode)
        yield mode, e, changes


def point(row):
    elapsed = row["elapsed_physical"] - 7200*row["steps"]
    require(elapsed >= 0 and row["requests"] > 0, "unsettled episode")
    peak = row["backlog"]
    return dict(index=row["index"], requests=row["requests"], total=row["total"],
                delay=row["delay"], peak=peak, drain_s=elapsed, severe=peak>10000,
                unstable=(peak>10000 or elapsed>900), strict=peak<=20)


def level(rows):
    requests = sum(r["requests"] for r in rows)
    total = sum(r["total"] for r in rows)
    return dict(cases=len(rows), requests=requests, total=total, delay=total/requests,
                median=np.median([r["delay"] for r in rows]), peak=max(r["peak"] for r in rows),
                severe=sum(r["severe"] for r in rows), unstable=sum(r["unstable"] for r in rows),
                max_drain_s=max(r["drain_s"] for r in rows))


def contrast(base, other):
    n = len(base)
    require(len(other) == n and len({x["index"] for x in base}) == n and
            all((x["index"], x["requests"]) == (y["index"], y["requests"])
                for x, y in zip(base, other)), "unpaired systems")
    if not n:
        return dict(cases=0, status="empty diagnostic subset")
    rng = np.random.default_rng(192941)
    ix = np.vstack((np.arange(n), rng.integers(n, size=(4000, n))))

    def values(rows, field):
        return np.asarray([x[field] for x in rows], float)[ix]

    def interval(a):
        return dict(value=a[0], paired95=np.quantile(a[1:], [.025, .975]) if n>1 else None)

    def risk(field):
        return interval((values(other, field) - values(base, field)).mean(1))

    x, y = values(base, "total"), values(other, "total")
    req = values(base, "requests")
    signed = (y[0] - x[0])/req[0].sum()
    largest = int(np.argmax(np.abs(signed)))
    return dict(cases=n, base=level(base), ablated=level(other),
                base_wins=int((y[0]>x[0]).sum()), base_losses=int((y[0]<x[0]).sum()),
                ties=int((y[0]==x[0]).sum()),
                weighted_delta_s=interval((y-x).sum(1)/req.sum(1)),
                weighted_change=interval(y.sum(1)/x.sum(1)-1),
                median_pair_change=interval(np.median(y/x-1, axis=1)),
                severe_risk_delta=risk("severe"), unstable_risk_delta=risk("unstable"),
                largest_absolute_contributor=dict(index=base[largest]["index"], signed_s=signed[largest]))


def summary(items):
    rows = {k: [item[k] for item in items] for k in MODES}
    contrasts = {}
    for mode in MODES[1:]:
        x, y = rows["base"], rows[mode]
        result = dict(all=contrast(x, y))
        for group, flag, value in (("jointly_stable", "unstable", False), ("strict", "strict", True)):
            keep = [i for i in range(len(x)) if x[i][flag] == y[i][flag] == value]
            result[group] = contrast([x[i] for i in keep], [y[i] for i in keep])
        contrasts[mode] = result
    return dict(results={k:level(v) for k,v in rows.items()}, contrasts=contrasts, by_system=items)


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--checkpoint", type=int, required=True, choices=(384,512))
    args = cli.parse_args(argv)
    require(args.workers > 0, "workers must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()
    model = get(SOURCE, args.checkpoint, "base", snapshot=True)
    variants = policies(model)
    refs = references(args.checkpoint, model[-1])
    folder = start(args)
    meta = read(folder/"run.json")
    for first in PANELS:
        original = read(OUT/f"h3_dev_{first}_{args.checkpoint}"/"run.json")
        require(meta["dll"] == original["dll"], "different engine")
        for k in ("world192.py", "catalog192.py", "management192.py", "forecast192.py", "noise192.py"):
            require(meta["hashes"][k] == original["hashes"][k], f"reference mismatch {k}")
    labels = {m:f"{SOURCE}-{args.checkpoint}-{m}" for m in MODES}
    write(folder/"sources.json", {label:model[-1] for label in labels.values()})
    write(folder/"protocol.json", dict(checkpoint=args.checkpoint, source=SOURCE, labels=labels,
          references=[f"h3_dev_{i}_{args.checkpoint}" for i in PANELS],
          notes=[
              "12 two-hour deployments with natural drain. All groups share exogenous and sampling keys.",
              "Mean b and c over M*n cells before masking. STOP outputs from the same state are retained.",
              "Uniform AP forecast preserves service totals. Each trajectory evolves under its own decisions.",
              "Base reproduces all non-timing fields and all archived tape arrays byte for byte.",
              "Positive differences mean ablation increased cost or risk. Relative changes divide by base.",
              "Severe means frame-end >10000. Stable also requires final drain <=900s. Strict means peak <=20.",
              "4000 paired system draws per panel. Post-outcome subsets never replace all cases.",
              "Frozen interventions can shift the state distribution. No independent from-scratch comparison."]))

    def run_one(i):
        detail, ledger, fingerprints = {}, {}, {}
        for mode, episode, changes in evaluate(i, model, variants, refs[i]):
            label = labels[mode]
            path = folder/f"{i}_{label}_0.npz"
            np.savez_compressed(path, **episode.tape)
            fingerprints[label] = sha256(path.read_bytes()).hexdigest()
            ledger[label] = [episode.row]
            detail[mode] = dict(**point(episode.row), **changes)
            detail[mode]["delta_s"] = episode.row["delay"] - detail["base"]["delay"]
        write(folder/f"{i}.json", ledger)
        print(i, "base matched", *(round(x["delay"], 5) for x in detail.values()), flush=True)
        return detail, fingerprints

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(run_one, refs))
    details = [item[0] for item in runs]
    panels = {first:summary([x for x in details if first <= x["base"]["index"] < first+12])
              for first in PANELS}
    require(len(details) == 24 and all(v["results"]["base"]["cases"] == 12
                                      for v in panels.values()), "missing validation cases")
    write(folder/"ledger_sha256.json", {i:x[1] for i,x in zip(refs, runs)})
    write(folder/"summary.json", dict(wall_s=time.perf_counter()-t0, checkpoint=args.checkpoint,
          panels=panels, pooled=summary(details), base_cases_matched=len(details)))
