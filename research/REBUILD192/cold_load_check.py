"""Static CPU loading audit of REBUILD192 H5/H6. No World, training or evaluation.

python -B -m research.REBUILD192.cold_load_check --out cold_load_0256

Each row is one logged deployment. All interventions here keep that deployment
and change a term in a diagnostic ratio. None is an executable policy. Only
the original load uses pre-action rate and capacity. Actual counts imply
ideal expected work for independent uniform dispatch and unit mean request
size, as if every stage of those arrivals used the current matrix. In reality,
requests already in flight can reach later stages under a new deployment.
Route, radio, image readiness, contention, random sizes and assignment affect
which tasks reach the CPU within a step. The physical ledger remains primary.
"""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

from simulation import catalog192 as catalog

BASE = Path(__file__).resolve().parents[2] / "runs/results/REBUILD192"
NAMES = ("h5_exposure", "h6_joint")
SEED = 192941
METHODS = ("point", "actual_counts", "avg_supply", "both")
THRESHOLDS = METHODS + ("worst_supply", "max_frame", "metered", "max_point_any_cpu")


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def read(path, fingerprints):
    data = path.read_bytes()
    fingerprints[str(path.relative_to(BASE).as_posix())] = sha256(data).hexdigest()
    return data


def cases(fingerprints):
    # Only the immutable prefix of each append-only training ledger is read.
    ledgers = {}
    for name in NAMES:
        path = BASE / name / "episodes.jsonl"
        with path.open("rb") as stream:
            prefix = [stream.readline() for _ in range(256 * 4)]
        require(all(line.endswith(b"\n") for line in prefix), "incomplete training prefix")
        fingerprints[f"{name}/episodes.jsonl:1-1024"] = sha256(b"".join(prefix)).hexdigest()
        ledgers[name] = [json.loads(line) for line in prefix]
    for u in range(161, 257):
        for pair in range(2):
            ix = catalog.key("fit", SEED, ("estate", u, pair))
            batch = []
            for name in NAMES:
                for arm in range(2):
                    r = ledgers[name][4*(u-1) + 2*pair + arm]
                    require((r["seed"], r["index"], r["update"], r["arm"], r["split"])
                            == (SEED, ix, u, arm, "fit"), "training order")
                    batch.append((name, arm, r, BASE/name/f"e{u:05d}_{ix}_{arm}.npz"))
            yield "fit", u, ix, 12, batch
    for u, start, size, steps in ((160, 0, 12, 12), (160, 24, 12, 12), (48, 36, 8, 336)):
        for ix in range(start, start + size):
            batch = []
            for name in NAMES:
                root = BASE/f"{name[:2]}_dev_{start}_{u}"
                tag = f"{name}-{u}-base"
                r, = json.loads(read(root/f"{ix}.json", fingerprints))[tag]
                require((r["index"], r["arm"], r["split"]) == (ix, 0, "dev"), "dev order")
                batch.append((name, 0, r, root/f"{ix}_{tag}_0.npz"))
            yield "dev", u, ix, steps, batch


def ideal_cpu(x, work, rates, history, capacity):
    """MI per second for the model and the post-hoc count substitution."""
    weight = x * work / x.sum(2, keepdims=True)
    predicted = (rates.sum(1)[:, catalog.BUS, None] * weight).sum(1)
    realized = (history.sum(2)[:, :, catalog.BUS, None] * weight[:, None]).sum(2) / 900.
    current = capacity[:, 0]
    avg = capacity.mean(1)
    loads = dict(point=predicted/current, actual_counts=realized.mean(1)/current,
                 avg_supply=predicted/avg, both=realized.mean(1)/avg,
                 worst_supply=predicted/capacity.min(1),
                 max_frame=(realized/capacity).max(1))
    return weight, predicted, realized, loads


def inspect(z, s, caps, steps, meta, row, shared):
    n = s.n
    history = z["history"].reshape(steps, 8, 32, 8)
    rates, x, area = z["rates"], z["x"], z["exposure"]
    frames = z["frames"].reshape(steps, 8, 24)
    load, measured, offered = z["load"], z["measured"], z["offered"]
    require(x.shape == (steps, 22, n) and x.max() == 1 and x.min() >= 0
            and x.sum(2).min() > 0 and row["nodes"] == n, "shape or coverage")
    require(all(np.isfinite(v).all() for v in (rates, area, frames, load, measured, offered))
            and area.min() >= 0 and offered.min() >= 0, "invalid ledger")
    require(history.sum() == row["requests"] == frames[:, :, 1].sum()
            and frames[-1, -1, 23] == 0 and not offered[0, 0].any(), "request inventory")
    np.testing.assert_array_equal(history.sum((2, 3)), frames[:, :, 0])
    np.testing.assert_allclose(area.sum(1), frames[:, :, 3].sum(1), rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose(area.sum(), row["total"], rtol=2e-8, atol=1e-7)
    np.testing.assert_array_equal(offered[:, 2], caps.sum(1)*900.)
    np.testing.assert_array_equal(measured, ((offered[:, 0]+offered[:, 1])/offered[:, 2])[:, :n+s.edges])
    stamp = (row["hash"], sha256(history.tobytes()).hexdigest(), sha256(rates.tobytes()).hexdigest())
    require(shared.setdefault("input", stamp) == stamp, "different exogenous stream or forecasts")
    cap = caps[:, :, :n]
    weight, pred, realized, ratios = ideal_cpu(x, s.work, rates, history, cap)
    np.testing.assert_allclose(ratios["point"], load[:, :n], rtol=2e-13, atol=1e-13)
    peak = frames[:, :, 4].max(1)
    require(peak.max() == row["backlog"], "backlog")
    first = (peak > 10000) & (np.cumsum(peak > 10000) == 1)
    market = None
    if meta["group"] == "h6":
        rates_k = z["market"]
        require(rates_k.shape == (32, 8) and rates_k.min() >= 0, "market coverage")
        np.testing.assert_allclose(rates_k.mean(0), rates[0].sum(0), rtol=1e-12, atol=1e-13)
        require(shared.setdefault("market", rates_k.tobytes()) == rates_k.tobytes(), "arm-specific market")
        market = (rates_k[:, catalog.BUS, None]*weight[0]).sum(1)/cap[0, 0]
        np.testing.assert_allclose(market.mean(0), load[0, :n], rtol=1e-12, atol=1e-13)
    for t in range(steps):
        # Maximum-area CPU, even if the highest individual contributor was a link.
        j = int(area[t, :n].argmax())
        d = int(area[t].argmax())
        dominant = ("cpu" if d < n else "wire" if d < n+s.edges else
                    "radio" if d < area.shape[1]-1 else "startup")
        m = measured[t, :n]
        rec = dict(meta, t=t, first=bool(first[t]), peak=int(peak[t]),
                   start=int(frames[t-1, -1, 4]) if t else 0,
                   arrivals=int(history[t].sum()), terminal=t == steps-1,
                   drain_s=float(frames[t, -1, 19]-frames[t, -1, 18]),
                   dominant=dominant, dominant_resource=d, cpu_node=j,
                   total=area[t].sum(), cpu=area[t, :n].sum(),
                   wire=area[t, n:n+s.edges].sum(), radio=area[t, n+s.edges:-1].sum(),
                   startup=area[t, -1], node_area=area[t, j],
                   point_max_error=abs(ratios["point"][t]-load[t, :n]).max(),
                   max_point_any_cpu=load[t, :n].max(), metered=m[j],
                   predicted_mi_s=pred[t, j], count_mi_s=realized[t, :, j].mean(),
                   current_mi_s=cap[t, 0, j], mean_mi_s=cap[t, :, j].mean(),
                   min_mi_s=cap[t, :, j].min(), initial_mi=offered[t, 0, j],
                   admitted_mi=offered[t, 1, j], supplied_mi=offered[t, 2, j],
                   l1_denominator=m.sum())
        rec.update({k: v[t, j] for k, v in ratios.items()})
        rec.update({"l1_"+k: abs(ratios[k][t]-m).sum() for k in METHODS})
        if market is not None and t == 0:
            rec.update(market_max=market[:, j].max(), market_gt1=int((market[:, j] > 1).sum()),
                       market_size=len(market))
        yield rec


def summary(rows):
    def total(k):
        return float(sum(x[k] for x in rows))

    def firsts(subset):
        cpu = [r for r in subset if r["dominant"] == "cpu"]
        market = [r for r in cpu if "market_gt1" in r]
        return dict(events=len(subset), cpu=len(cpu),
                    wire=sum(r["dominant"] == "wire" for r in subset),
                    cpu_gt1={k: sum(int(r[k] > 1) for r in cpu) for k in THRESHOLDS},
                    cpu_median={k: float(np.median([r[k] for r in cpu])) for k in THRESHOLDS} if cpu else {},
                    market_cases=len(market), market_zero=sum(r["market_gt1"] == 0 for r in market),
                    market_ge4=sum(r["market_gt1"] >= 4 for r in market))

    return dict(steps=len(rows), arrivals=sum(r["arrivals"] for r in rows),
                max_replay_error=max((r["point_max_error"] for r in rows), default=None),
                area_s={k: total(k) for k in ("total", "cpu", "wire", "radio", "startup")},
                l1_denominator=total("l1_denominator"),
                relative_l1={k: total("l1_"+k)/total("l1_denominator") for k in METHODS}
                            if total("l1_denominator") else {},
                first_over_10000=firsts([r for r in rows if r["first"]]))


def audit():
    sources, panels, revisions = {}, {}, {}
    for name in NAMES:
        meta = json.loads(read(BASE/name/"run.json", sources))
        revisions[name] = meta["revision"]
    for split, u, ix, steps, batch in cases(sources):
        # Only the deterministic catalog and supply formulas are evaluated.
        # No events or requests are generated. Discard the unused intensity CDF.
        s = catalog.provision(catalog.draw(split, ix))
        caps = s.exogenous(8*steps)[1].reshape(steps, 8, -1)
        shared = {}
        for name, arm, row, path in batch:
            label = "fit161_256" if split == "fit" else f"dev{steps}_u{u}"
            m = dict(group=name[:2], panel=label, index=ix, arm=arm, update=u,
                     source=str(path.relative_to(BASE).as_posix()))
            with np.load(io.BytesIO(read(path, sources)), allow_pickle=False) as z:
                records = list(inspect(z, s, caps, steps, m, row, shared))
            panels.setdefault(label+"_"+name[:2], []).extend(records)
    details = {}
    for panel, rows in panels.items():
        expected = 384*12 if panel.startswith("fit") else 8*336 if "336" in panel else 24*12
        require(len(rows) == expected, "panel size")
        hot = [r for r in rows if r["t"]]
        details[panel] = dict(all=summary(rows), cold=summary([r for r in rows if not r["t"]]),
                             hot=summary(hot), hot_low_entry=summary([r for r in hot if r["start"] <= 20]),
                             hot_high_entry=summary([r for r in hot if r["start"] > 20]))
    report = dict(training_revisions=revisions, panels=details,
                  checkout=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  catalog_sha256=sha256(Path(catalog.__file__).read_bytes()).hexdigest(),
                  notes=[
                      "fit uses update numbers, dev uses frozen checkpoint numbers. Step t is zero based.",
                      "First event per episode with any frame-end backlog > 10000 before final drain.",
                      "Dominant resource by single largest exposure. Select max-area CPU post hoc.",
                      "Ratio denominator current MI/s for point and actual_counts, eight-frame mean for avg_supply and both.",
                      "worst_supply uses predicted rate divided by minimum supply. max_frame uses each frame's counts and supply.",
                      "Actual counts assume unit mean sizes and independent uniform dispatch on one fixed matrix, with no delays.",
                      "Real metered work includes initial residual and actual CPU admissions, including routed and in-flight work.",
                      "Actual dispatch, size, communication, loading and competition affect CPU admission times.",
                      "Last area and admitted work include natural drain. Supply denominator covers only scheduled 7200 seconds.",
                      "relative_l1 is summed absolute load error over all CPUs divided by summed metered ratios.",
                      "H6 market is only for the first step, evaluated here on its final matrix. Counts are correlated across arms.",
                      "No simulation, policy comparison or causal intervention. A ratio above one need not imply severe backlog.",
                  ])
    return panels, sources, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier() or not args.out.startswith("cold_load_"):
        parser.error("use a new cold_load_ folder")
    folder = BASE/args.out
    if folder.exists():
        raise FileExistsError(folder)
    panels, sources, report = audit()
    folder.mkdir()
    with (folder/"samples.jsonl").open("x", encoding="utf8") as f:
        for rows in panels.values():
            for r in rows:
                f.write(json.dumps(r, allow_nan=False) + "\n")
    for key, obj in (("sources", sources), ("summary", report)):
        with (folder/(key+".json")).open("x", encoding="utf8") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
    print(folder, {k: len(v) for k, v in panels.items()})


if __name__ == "__main__":
    main()
