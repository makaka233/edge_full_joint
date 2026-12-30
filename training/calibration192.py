"""Frozen physical tests of within-system causal demand scale calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import provision, draw, key
from simulation.world192 import OUT, STEP
from training.admission192 import run, frozen
from training.dayshift192 import period, PERIODS
from training.persistlogin192 import digest
from training.run192 import start, write
from research.REBUILD192.paired_runs import require

SYSTEMS = tuple(range(19645000, 19645008))
LABELS = {
    "ext_full_1": (512, "2eb5b199d47cbbb5fdc2e7ae91dc29bf5ac980c643d89d369869b2afa5169226",
                   "772af4fbe138d19b08b8c8c87b73e50f8f785eb67a6dff58876e72143aea71b6"),
    "h7_login": (1536, "f3ccc10323fb3d80dd6b3446d21343442a98f66acd134245925316dcf5ad5cee",
                 "7c47d2a308c626f6ee26e502c5f30e59081616dea39ab62e35ba63fc4373ee7b"),
}
MODES = ("native", "global", "service")


class Online:
    """Allocated per episode. The frozen model is shared but accounting is private."""
    def __init__(self, model, mode):
        require(mode in MODES[1:], "calibration mode")
        self.model = model
        self.global_level = mode == "global"
        self.expected = torch.zeros(8, dtype=torch.float64)
        self.completed = torch.zeros_like(self.expected)
        self.t = 1

    def __call__(self, history, lengths):
        # At t=0 the Opening object uses its own login estimate and never calls here.
        require(history.shape == (1, self.t*STEP, 32, 8) and lengths.shape == (1,)
                and lengths.item() == self.t*STEP, "incomplete or repeated observation")
        raw = self.model(history, lengths).double()
        require(bool(torch.isfinite(raw).all() and (raw > 0.).all()), "invalid raw forecast")
        if self.t > 1:
            self.completed += history[0, -STEP:].double().sum((0, 1))
            ratio = (self.completed.sum()/self.expected.sum() if self.global_level
                     else self.completed/self.expected)
            result = raw * ratio
        else:
            result = raw
        self.expected += raw[0].sum(0) * 7200.
        self.t += 1
        return result


def verify(native, alt, mode):
    for k in ("history", "opening", "market", "indices"):
        np.testing.assert_array_equal(native[k], alt[k])
    m = int(native["count"][:2].sum())
    for k, n in (("x",2), ("count",2), ("paths",m), ("logp",m), ("rates",2), ("exposure",2),
                 ("frames",STEP*2), ("load",2), ("measured",2), ("offered",2), ("pulls",2)):
        np.testing.assert_array_equal(native[k][:n], alt[k][:n])
    truth = native["history"].reshape(-1, STEP, 32, 8).sum((1,2))
    rates = native["rates"]
    num = truth[1:-1].cumsum(0)
    den = (rates[1:-1].sum(1)*7200.).cumsum(0)
    if mode == "global":
        num, den = (a.sum(1, keepdims=True) for a in (num, den))
    np.testing.assert_allclose(alt["rates"][2:], rates[2:]*(num/den)[:,None,:],
                               rtol=1.e-12, atol=1.e-15)


def evaluate(index, models, out):
    estate = provision(draw("audit",index))
    tape = estate.exogenous(336*STEP)
    args = SimpleNamespace(seed=key("audit",index,"eval"),steps=336)
    rows, common = {}, None
    for name, (actor, forecast, *rest) in models.items():
        base = None
        rows[name] = {}
        for mode in MODES:
            proxy = forecast if mode == "native" else Online(forecast, mode)
            e = run(estate,tape,actor,proxy,*rest,None,0,args)
            z = e.tape
            if base is None:
                base = z
            else:
                require(proxy.t == args.steps, "forecast count")
                verify(base,z,mode)
            if common is None:
                common = (e.row["hash"],e.row["requests"],z["history"])
            require(common[:2] == (e.row["hash"],e.row["requests"]), "arrival stream")
            np.testing.assert_array_equal(common[2], z["history"])
            path = out/f"{index}_{name}_{mode}.npz"
            np.savez_compressed(path, **z)
            rows[name][mode] = dict(row=e.row, sha=digest(path), period=period(e.row,z))
            del z, e
        print(index,name,[round(r["row"]["delay"],5) for r in rows[name].values()],flush=True)
    write(out/f"{index}.json", rows)
    return rows


def compare(records, a, b):
    rows = [[r[k] for k in (a,b)] for r in records]

    def values(field):
        return np.array([[r["row"][field] for r in pair] for pair in rows])
    require(len(rows) == len(SYSTEMS) and tuple(values("index")[:,0]) == SYSTEMS, "panel identities")
    np.testing.assert_array_equal(*values("index").T)
    risk = (values("backlog") > 10000).sum(0)
    drain = (values("elapsed_physical") > 336*7200+900).sum(0)
    ix = np.random.default_rng(19299816).integers(len(rows),size=(10000,len(rows)))
    periods = {}
    for label in PERIODS:
        def info(k):
            return np.array([[r["period"][label][k] for r in pair] for pair in rows])

        def gain(x):
            return 1. - x[...,1]/x[...,0]
        costs = info("area")
        np.testing.assert_array_equal(*info("actual").swapaxes(0,1))
        requests = info("requests").sum(0)
        total = costs.sum(0)
        require(requests.min() > 0 and costs.min() > 0, "empty data")
        periods[label] = dict(requests=requests, seconds=total/requests, gain=gain(total),
                               paired_95=np.quantile(gain(costs[ix].sum(1)), [.025,.975]),
                               leave_one=gain(total-costs), wins=int(np.sum(costs[:,0]>costs[:,1])),
                               ratio=info("prediction").sum((0,2))/requests,
                               wape=info("absolute").sum((0,2))/requests,
                               **{k:info(k).sum(0)/requests for k in ("cpu","wire","radio","startup")})
    v = periods["all"]
    w = periods["late"]["wape"]
    passed = bool(v["gain"]>=.10 and v["paired_95"][0]>0 and min(v["leave_one"])>0
                  and v["wins"]>=5 and risk[1]<=risk[0] and drain[1]<=drain[0] and w[1]<w[0])
    return dict(order=[a,b], severe=risk, long_drain=drain, periods=periods, supported=passed)


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, choices=(1,2), required=True)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = {}
    for name,(n,meta,stamp) in LABELS.items():
        require(digest(OUT/name/"run.json")==meta and digest(OUT/name/f"w{n:05d}.pt")==stamp,
                "source stamp")
        model,got = frozen(name,n)
        require(got==stamp and model[-1] is not None, "invalid source")
        models[name] = model
    out = start(args)
    now = json.loads((out/"run.json").read_bytes())
    for name in models:
        old = json.loads((OUT/name/"run.json").read_bytes())
        require(old["dll"] == now["dll"] and all(now["hashes"].get(k)==v for k,v in old["hashes"].items())
                and now["hashes"]["calibration192.py"]==digest(Path(__file__)), "source mismatch")
    write(out/"design.json",dict(sources=LABELS,systems=SYSTEMS,modes=MODES,periods=PERIODS,
          protocol=digest(Path("research/REBUILD192/CALIBRATION.md"))))
    tick = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda i:evaluate(i,models,out),SYSTEMS))
    results = {}
    for name in models:
        sub = [r[name] for r in rows]
        results[name] = {b+"_vs_"+a:compare(sub,a,b) for a,b in
                         (("native","service"),("native","global"),("global","service"))}
    write(out/"summary.json", dict(wall=time.perf_counter()-tick, results=results,
        learned_benefit=False, both_supported=all(r["service_vs_native"]["supported"] for r in results.values())))
