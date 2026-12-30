"""Cross three frozen modules at the registered relapse endpoints. No learning."""
import argparse
import itertools
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from research.REBUILD192.paired_runs import require
from simulation.catalog192 import draw, provision, key
from simulation.world192 import OUT, STEP
from training.admission192 import frozen, run
from training.calibration192 import LABELS
from training.ensemble192 import integrate
from training.persistlogin192 import digest, physical
from training.run192 import start, write, aggregate


SOURCE = "ext_full_1"
CHECKS = {
    1000: "4be12f2cee25ca9a547b69a5d6a5081cd077efb8543d64ff40643acc4b29d6fe",
    1136: "6221e190b7e4cf14d2200d3406143cdc76d4c4207380c7f28301ef2a15f21a66",
}
SYSTEMS = range(19649000, 19649016)
ARMS = tuple(format(i, "03b") for i in range(8))


def evaluate(index, models, out):
    s = provision(draw("audit", index))
    tape = s.exogenous(12*STEP)
    opts = SimpleNamespace(seed=key("audit", index, "eval"), steps=12)
    rows, common, forecasts = {}, {}, {}
    for bits in ARMS:
        a, b, c = map(int, bits)
        _, fore, _, counts, beta = models[b]
        e = run(s, tape, models[a][0], fore, models[c][2], counts, beta, None, 0, opts)
        z, r = e.tape, e.row
        require((r["index"], r["split"], r["arm"], r["seed"], r["steps"], r["observations"])
                == (index, "audit", 0, opts.seed, 12, len(counts)), "wrong source")
        for k in ("opening", "history"):
            np.testing.assert_array_equal(common.setdefault(k, z[k]), z[k], strict=True)
        for k in ("rates", "indices", "market"):
            np.testing.assert_array_equal(forecasts.setdefault((b, k), z[k]), z[k], strict=True)
        expected, ids = integrate("audit", index, counts, z["rates"][0].sum(0))
        np.testing.assert_array_equal(z["market"], expected)
        np.testing.assert_array_equal(z["indices"], ids)
        check = physical(r, z)
        path = out/f"{index}_{bits}.npz"
        np.savez_compressed(path, **z)
        r.update(tape_sha256=digest(path), **check)
        rows[bits] = r
    require(len({(r["requests"], r["hash"]) for r in rows.values()}) == 1, "external mismatch")
    write(out/f"{index}.json", rows)
    return rows


def analyze(costs, counts):
    y = np.asarray(costs, dtype=float)
    n = np.asarray(counts, dtype=float)
    require(n.ndim == 1 and n.size > 1 and y.shape == (len(n), 8) and np.isfinite(n).all()
            and (n > 0).all() and np.isfinite(y).all() and (y >= 0).all(), "bad paired areas")
    boot = np.random.default_rng(19299818).integers(len(n), size=(10000, len(n)))
    denom = n[boot].sum(1)

    def metric(d):
        leave = (d.sum()-d)/(n.sum()-n)
        return dict(delta_s=d.sum()/n.sum(), ci=np.quantile(d[boot].sum(1)/denom, [.025, .975]),
                    leave=[leave.min(), leave.max()], worse=int((d > 0).sum()), per_system=d/n)

    effects = np.zeros((len(n), 3))
    for order in itertools.permutations(range(3)):
        k = 0
        for j in order:
            bit = 4 >> j
            effects[:, j] += (y[:, k+bit]-y[:, k])/6
            k += bit
    net = y[:, 7]-y[:, 0]
    if np.any(np.abs(effects.sum(1)-net) > 1.e-12*np.maximum(1, y.max(1))):
        raise ArithmeticError("inexact sum")
    total = metric(net)
    decline = bool(total["delta_s"] > 0 and total["ci"][0] > 0 and total["worse"] > len(n)/2)
    report = dict(net=total, decline=decline, factors={})
    for j, name in enumerate(("actor", "demand", "response")):
        bit = 4 >> j
        v = metric(effects[:, j])
        first = metric(y[:, bit]-y[:, 0])
        last = metric(y[:, 7]-y[:, 7-bit])
        support = bool(decline and v["delta_s"] >= total["delta_s"]/2 and v["ci"][0] > 0
                       and v["leave"][0] > 0 and all(q["delta_s"] > 0 and q["worse"] > len(n)/2
                                                    for q in [first, last]))
        report["factors"][name] = dict(average=v, first=first, last=last, supported=support)
    report["third"] = metric(y @ np.array([-1, 1, 1, -1, 1, -1, -1, 1]))
    return report


def main(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(digest(OUT/SOURCE/"run.json") == LABELS[SOURCE][1], "run changed")
    models = []
    for u, stamp in CHECKS.items():
        model, got = frozen(SOURCE, u)
        require(stamp == got and model[-1] is not None, "wrong checkpoint")
        models.append(model)
    out = start(args)
    now = json.loads((out/"run.json").read_bytes())
    old = json.loads((OUT/SOURCE/"run.json").read_bytes())
    require(now["dll"] == old["dll"] and all(now["hashes"].get(k) == v for k,v in old["hashes"].items())
            and now["hashes"]["relapse192.py"] == digest(Path(__file__)), "wrong code")
    write(out/"design.json", dict(systems=list(SYSTEMS), source=SOURCE, stamps=CHECKS, arms=ARMS,
                                  protocol=digest(Path("research/REBUILD192/RELAPSE.md"))))
    t = time.perf_counter()
    rows = [evaluate(i, models, out) for i in SYSTEMS]
    q = analyze([[r[b]["total"] for b in ARMS] for r in rows], [r["000"]["requests"] for r in rows])
    q["arms"] = {b: aggregate([r[b] for r in rows]) for b in ARMS}
    q["wall"] = time.perf_counter()-t
    write(out/"summary.json", q)
