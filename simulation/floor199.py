"""Policy-independent 14-day latency certificates. No simulation or training.

python -B -m simulation.floor199
python -B -m simulation.floor199 --label main

The first computes conditional expectation bounds using the frozen external
intensities. The second also uses completed source ledgers, if present.
The latter makes no distributional assumption about realised marks.

For a 4h arrival block, allow all stages on all nodes, at peak capacity,
without queues, and the fastest paths permitted by the fixed physical routes.
Price CPU work on each host by any nonnegative vector l. Subtract l times
the total block CPU supply plus a terminal guard. Requests not finishing
by the guard have already cost at least their relaxed priced lower bound.
Overlapping guards count capacity twice (conservative). The optimisation
merely finds candidate dual prices; validity requires no convergence.
"""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from simulation.world199 import make


ROOT = Path("runs/results/REBUILD199")
SEEDS = tuple(range(1994101, 1994109))
GUARD = 5.  # seconds, a proof allowance only; no simulated wait


class Bound:
    def __init__(self, w):
        self.w = w
        self.n = n = len(w["ram"])
        self.home = np.arange(n)
        self.off = w["offset"]
        self.work = w["work"]
        self.unit = (self.work / w["p"][:, None]).min(axis=1)
        self.min_b = np.add.reduceat(self.unit, self.off[:-1])
        maxrate = np.minimum(w["p"][:, None], w["cpu"].max(axis=0))
        self.fast = self.work / maxrate
        # Each flow traverses its links simultaneously. The fastest it
        # can ever get is bounded above by min_e max_t B_e(t).
        peak = w["bw"].max(axis=0) * (1 + 1.e-8)
        self.inv = (w["routes"][:n] / peak).max(axis=2)
        self.prop = w["prop"][:n] / 1.5  # size multiplier X never exceeds 1.5
        self.cap = w["cpu"].reshape(-1, 48, n).sum(axis=1)*300
        self.cap = self.cap * (1 + 1.e-7) + GUARD * w["cpu"].max(axis=0)
        self.count = w["demand"].reshape(-1, 16, n, 8).sum(axis=1) * 900.
        self.all = self.count.sum(axis=0)
        self.btot = self.count.sum(axis=1)
        self.size = self.btot.sum()
        self.upload = .008 + w["inputs"]*(8 * 2**20 / 1.e6)*np.log(3.) / 80.
        self.upload_max = .012 + w["inputs"]*1.5*(8 * 2**20 / 1.e6)/40.

    def residual(self, price, slope):
        """DP for the residual after subtracting slope[b] times the measured
        per-request ideal CPU floor. Every path has the same term removed.
        The result is divided by X. Minimise over all epsilon and xi marks.
        """
        c = self.fast + price * self.work - slope[self.w["biz"], None]*self.unit[:, None]
        eps = np.where(c >= 0, .85, 1.15)
        cpu = c * eps
        value = np.empty_like(self.all)
        gradient = -self.cap.sum(axis=0)
        marginal = self.all.sum(axis=0) * self.min_b
        for b, (lo, hi) in enumerate(zip(self.off, self.off[1:])):
            # Rows index the current node; columns the home site.
            hops = {}
            dp = self.prop + .8*self.w["data"][hi-1]*self.inv + cpu[hi-1, :, None]
            for i in range(hi-2, lo-1, -1):
                wire = self.prop + .8*self.w["data"][i]*self.inv
                edges = wire[:, :, None] + dp[None, :, :]
                idx = hops[i] = edges.argmin(axis=1)
                dp = edges[self.home[:, None], idx, self.home] + cpu[i, :, None]
            initial = self.prop + self.w["inputs"][b]*self.inv + dp.T
            dest = initial.argmin(axis=1)
            value[:, b] = initial[self.home, dest]
            for i in range(lo, hi):
                mass = np.bincount(dest, weights=self.all[:, b], minlength=self.n) * eps[i]
                gradient += self.work[i] * mass
                marginal[b] -= self.unit[i] * mass.sum()
                if i+1 < hi:
                    dest = hops[i][dest, self.home]
        return value, np.r_[gradient, marginal]

    def prices(self):
        def fun(v):
            price, slope = v[:self.n], v[self.n:]
            reduced, grad = self.residual(price, slope)
            gain = ((self.all * reduced).sum() + self.all.sum(axis=0) @ ((slope-1)*self.min_b)
                    - self.cap.sum(axis=0) @ price)
            return -gain / self.size, -grad / self.size
        res = minimize(fun, np.r_[np.zeros(self.n), np.ones(8)], jac=True,
                       method="L-BFGS-B", bounds=[(0., .5)]*self.n + [(1., 1.5)]*8,
                       options={"maxiter": 100, "maxfun": 160, "ftol": 1.e-10, "maxcor": 5})
        return res.x[:self.n], res.x[self.n:], int(res.nfev)

    def robust(self, price, slope):
        reduced, _ = self.residual(price, slope)
        limit = self.upload_max + 1.5 * (slope*1.15*self.min_b + np.maximum(0., reduced.max(axis=0)))
        assert (price >= 0.).all() and (slope >= 0.).all() and (limit <= GUARD).all()
        return reduced

    def expected(self, price):
        """Concavity: minimum over paths of affine functions of stage marks.
        Replace each independent centred mark by its two endpoints with
        equal probabilities. This *reduces* the expected minimum. X cancels
        since propagation is lower bounded by X times prop/1.5.
        """
        relaxed = np.zeros_like(self.all)
        c = self.fast + price*self.work
        for b, (lo, hi) in enumerate(zip(self.off, self.off[1:])):
            k = hi-lo
            guard = 0.
            for signs in product((-1., 1.), repeat=2*k):
                eps = 1. + .15*np.array(signs[:k])
                xi = 1. + .2*np.array(signs[k:])
                dp = self.prop + xi[-1]*self.w["data"][hi-1]*self.inv + eps[-1]*c[hi-1, :, None]
                for i in range(hi-2, lo-1, -1):
                    wire = self.prop + xi[i-lo]*self.w["data"][i]*self.inv
                    dp = (wire[:, :, None] + dp[None, :, :]).min(axis=1) + eps[i-lo]*c[i, :, None]
                val = (self.prop + self.w["inputs"][b]*self.inv + dp.T).min(axis=1)
                guard = max(guard, self.upload_max[b] + 1.5*val.max())
                relaxed[:, b] += val / (1 << (2*k))
            assert guard <= GUARD
        return (self.count * (relaxed + self.upload)).sum(axis=(1, 2)) - self.cap @ price

    def actual(self, data, candidates):
        # stats[...,23] includes the actual upload and sum X*eps_i*unit_i.
        s = data["stats"]
        assert s.shape == (len(self.cap), 8, 24)
        observed = np.diff(s, axis=0, prepend=0.)
        seen = np.diff(data["seen"], axis=0, prepend=0.)
        assert np.array_equal(observed[:, :, 0], seen.sum(axis=1))
        X = observed[:, :, 22] / self.w["inputs"]
        volume = seen.sum(axis=1)
        assert (X >= .5*volume-1.e-5).all() and (X <= 1.5*volume+1.e-5).all()
        best = observed[:, :, 23].sum(axis=1)
        plain = best.copy()
        for index, (price, slope, d) in enumerate(candidates):
            cost = ((observed[:, :, 23] - observed[:, :, 3])*slope + observed[:, :, 3]).sum(axis=1)
            for b in range(8):
                order = d[:, b].argsort()
                counts = seen[:, order, b]
                # Total X known for each business, home partition unknown.
                # Allocate the excess over X=.5 to the lowest-cost homes.
                capacity = np.cumsum(counts, axis=1) - counts
                excess = X[:, b] - .5 * volume[:, b]
                weights = .5*counts + np.clip(excess[:, None] - capacity, 0., counts)
                cost += weights @ d[order, b]
            cost -= self.cap @ price
            best = np.maximum(best, cost)
            if index == 0:
                path_only = best.sum()
        count = int(volume.sum())
        return dict(count=count, base_ms=plain.sum()*1000/count, dp_ms=path_only*1000/count,
                    certified_ms=best.sum()*1000/count, block_bound_s=best,
                    hash=data["meta"][-1, 6:8].astype(np.int64))


def one(seed, label):
    if label and label.startswith(('delivery','exit')):
        from simulation.products199 import make as create
    else:
        create=make
    model = Bound(create(seed, 1 if label in ('delivery','exit') else 14))
    price, slope, calls = model.prices()
    path = model.expected(np.zeros(model.n))
    budget = model.expected(price)
    base = (model.btot @ (model.min_b + model.upload)).sum()
    stronger = np.maximum(path, budget)
    h = dict(seed=seed, count=model.size, base_ms=base*1000/model.size,
             dp_ms=path.sum()*1000/model.size, certified_ms=stronger.sum()*1000/model.size,
             price=price, slope=slope, price_evaluations=calls, block_bound_s=stronger)
    if label:
        files = sorted((ROOT / label).glob(f"{seed}_*.npz"))
        if files:
            candidates = []
            for factor in (0., .5, .75, 1., 1.25, 1.5):
                p = price*factor
                v = 1. + factor*(slope-1.)
                candidates.append((p, v, model.robust(p, v)))
            # Only pre-decision-identical exogenous data, never an arm's
            # realised placement, dispatch, backlog or performance.
            for f in files:
                with np.load(f, allow_pickle=False) as d:
                    actual = model.actual(d, candidates)
                    if "observed" in h:
                        assert np.array_equal(actual["hash"], h["observed"]["hash"])
                        assert np.array_equal(actual["block_bound_s"], h["observed"]["block_bound_s"])
                    h["observed"] = actual
            h["sources"] = [f.stem for f in files]
    return h


def pool(items):
    total = sum(x["count"] for x in items)
    return dict(systems=len(items), count=total, **{
        k: sum(x[k]*x["count"] for x in items)/total
        for k in ("base_ms", "dp_ms", "certified_ms")})


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", choices=["main", "port","delivery","delivery_long","exit","exit_long"])
    args = cli.parse_args()
    dest = ROOT / "floor"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in SEEDS:
        h = one(seed, args.label)
        rows.append(h)
        print(seed, h["base_ms"], h["dp_ms"], h["certified_ms"], flush=True)
    summary = dict(expected=pool(rows), observed_seeds=[h["seed"] for h in rows if "observed" in h])
    if summary["observed_seeds"]:
        summary["observed"] = pool([h["observed"] for h in rows if "observed" in h])
    print(summary)
    stem = args.label or "conditional"
    (dest/f"{stem}.json").write_text(json.dumps(dict(summary=summary, details=rows),
           default=lambda x: x.tolist(), allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
