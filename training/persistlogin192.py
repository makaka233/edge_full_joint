"""Frozen five-arm H7 transport check. Entry via study192 persistlogin."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import STEP, OUT
from training.admission192 import frozen, run
from training.ensemble192 import integrate
from training.run192 import start, write


SOURCE = "h7_login"
REVISION = "745a25f4d2fae9111f5cf785d34899b11291065d"
ARCHIVE = {
    "run.json": "f3ccc10323fb3d80dd6b3446d21343442a98f66acd134245925316dcf5ad5cee",
    "summary.json": "ef466fa242b6b0840eb906c4660917e3a6f72c7f76b8a05f9761cbd3df21e055",
    "updates.jsonl": "5896f8deec76f368af1d392cfe6e4249eaad36732787b957ed96bd96129c3e61",
    "episodes.jsonl": "415e09dcbae5bd181b5edd7708b76a0007276640cedf4614521ebc74f17cbf39",
}
CHECKPOINTS = {
    1280: "0c68776163f686e162dfdb4894e093dba76c2e7fdd78e212168ea639c6640a47",
    1408: "0f3f352da53ab0dbe7371482bfbc0063af4093aa19d6a582770b9a235d20315c",
    1536: "7c47d2a308c626f6ee26e502c5f30e59081616dea39ab62e35ba63fc4373ee7b",
}
SYSTEMS = tuple(range(19293248, 19293296))
LEVELS = ((1280, 1280), (1408, 1408), (1536, 1536), (1536, 1280), (1280, 1536))
CONTRASTS = dict(all=(0, 2), first=(0, 1), second=(1, 2), actor_old=(0, 3),
                 actor_new=(4, 2), physics_old=(0, 4), physics_new=(3, 2))
BOOTSTRAP, DRAWS = 19290571, 4000


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_models():
    source = OUT/SOURCE
    for filename, stamp in ARCHIVE.items():
        if digest(source/filename) != stamp:
            raise ValueError("changed H7 archive "+filename)
    src = json.loads((source/"run.json").read_bytes())
    if src["revision"] != REVISION or src["argv"][6:8] != ["--seed", "192941"]:
        raise ValueError("H7 source")
    models = {}
    for u, stamp in CHECKPOINTS.items():
        if digest(source/f"w{u:05d}.pt") != stamp:
            raise ValueError("H7 checkpoint")
        model, observed = frozen(SOURCE, u)
        if observed != stamp or len(model[3]) != 2*u or model[4] is None:
            raise ValueError("wrong H7 estimates")
        models[u] = model
    return src, models


def physical(row, z):
    """Check the ledger before splitting any costs by period and resource."""
    f, n, k = z["frames"], row["nodes"], row["requests"]
    counts, ids, p, x = (z[name] for name in ("count", "paths", "logp", "x"))
    if (k <= 0 or f.shape != (12*STEP, 24) or not np.isfinite(f).all()
            or f[-1, 23] != 0 or f[:, 0].sum() != k or f[:, 1].sum() != k or z["hist"].sum() != k
            or f[:, 4].max() != row["backlog"] or f[-1, 19] != row["elapsed_physical"]
            or f[-1, 20] != row["total"] or not 0 <= row["integration_error"] <= 1.e-7):
        raise ArithmeticError("inconsistent drain, costs or opening replay")
    np.testing.assert_array_equal(f[:, 0], z["history"].sum((1, 2)))
    if (counts.shape != (12,) or x.shape != (12, 22, n) or (counts < 1).any()
            or ids.shape != p.shape or len(ids) != counts.sum() or not np.isfinite(p).all()
            or (p > 1.e-7).any() or not x.any(axis=2).all()):
        raise ArithmeticError("incomplete paths")
    np.testing.assert_array_equal(x, x.astype(bool))
    for a, path in zip(x, np.split(ids, counts.cumsum()[:-1]), strict=True):
        if path[-1] != a.size:
            raise ArithmeticError("missing stop")
        np.testing.assert_array_equal(np.sort(path[:-1]), np.flatnonzero(a))
    u = z["exposure"]
    costs = np.column_stack((u[:, :n].sum(1), u[:, n:-33].sum(1), u[:, -33:-1].sum(1), u[:, -1]))
    if not np.isfinite(costs).all():
        raise ArithmeticError("invalid exposure")
    np.testing.assert_allclose(costs.sum(1), f[:, 3].reshape(12, STEP).sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(costs.sum(0)/k, [*row["cpu_wire_radio"], row["startup"]],
                               rtol=2.e-8, atol=1.e-8)
    np.testing.assert_allclose([row["delay"], costs.sum()/k], row["total"]/k, rtol=2.e-8, atol=1.e-8)
    peaks = f[:, 4].reshape(12, STEP).max(1).astype(np.int64)
    failures = np.flatnonzero(peaks > 10000)
    return dict(costs=[costs[0], costs[1:].sum(0)], peaks=peaks,
                first_hot_step=int(failures[0]) if len(failures) else None,
                severe_frames=int((f[:, 4] > 10000).sum()))


def one(index, models, out):
    system = provision(draw("audit", index))
    opts = SimpleNamespace(seed=key("audit", index, "eval"), steps=12)
    external = system.exogenous(12*STEP)
    rows, common, estimator = [], {}, {}
    for a, b in LEVELS:
        # Only the first object is the Actor. Transfer the rest as one frozen block.
        episode = run(system, external, models[a][0], *models[b][1:], None, 0, opts)
        z, row = episode.tape, episode.row
        if (row["index"], row["split"], row["arm"], row["seed"], row["steps"], row["observations"]) != (
                index, "audit", 0, opts.seed, 12, 2*b):
            raise ValueError("system, key or history mismatch")
        for k in ("opening", "history"):
            np.testing.assert_array_equal(common.setdefault(k, z[k]), z[k], strict=True)
        for k in ("rates", "indices", "market"):
            np.testing.assert_array_equal(estimator.setdefault((b, k), z[k]), z[k], strict=True)
        market, ids = integrate("audit", index, models[b][3], z["rates"][0].sum(0))
        np.testing.assert_array_equal(z["market"], market)
        np.testing.assert_array_equal(z["indices"], ids)
        path = out/f"{index}_{a}_{b}.npz"
        np.savez_compressed(path, **z)
        row.update(actor=a, sensors=b, tape_sha256=digest(path), **physical(row, z))
        rows.append(row)
    if len({(r["requests"], r["hash"]) for r in rows}) != 1:
        raise ArithmeticError("exogenous request mismatch")
    write(out/f"{index}.json", rows)
    print(index, flush=True)
    return rows


def resample(n):
    return np.random.default_rng(BOOTSTRAP).integers(n, size=(DRAWS, n))


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def savings(area, n, indices):
    """Per-system signed areas from both substitution orders. Positive means saving."""
    a, _, d, c, b = area.T
    actor = .5*((a-c)+(b-d))
    physics = .5*((a-b)+(c-d))
    np.testing.assert_allclose(actor+physics, a-d, rtol=1.e-12, atol=1.e-6)
    boot = resample(len(n))
    stats = {}
    for label, v in (("actor", actor), ("physics", physics), ("interaction", (b-d)-(a-c)),
                     ("net", a-d)):
        delete = (v.sum()-v)/(n.sum()-n)
        stats[label] = dict(saving_s=float(v.sum()/n.sum()),
            ci_s=interval(v[boot].sum(1)/n[boot].sum(1)),
            omitting_one_s=[delete.min(), delete.max()],
            omitted_at_bounds=[indices[delete.argmin()], indices[delete.argmax()]])
    return stats


def trial(rows):
    if (len(rows) != len(SYSTEMS) or any(
            tuple((r["actor"], r["sensors"]) for r in group) != LEVELS
            or {r["index"] for r in group} != {index}
            or len({(r["requests"], r["hash"]) for r in group}) != 1
            for index, group in zip(SYSTEMS, rows, strict=True))):
        raise ValueError("incomplete or mispaired five-arm panel")

    def array(k):
        return np.array([[r[k] for r in g] for g in rows])

    indices, n = np.asarray(SYSTEMS), array("requests")[:, 0]
    area, costs = array("total"), array("costs")
    if not np.isfinite(area).all() or not (area > 0).all() or not (n > 0).all():
        raise ValueError("nonpositive cost or request count")
    d = area/n[:, None]
    np.testing.assert_allclose(array("delay"), d)
    np.testing.assert_allclose(area, costs.sum((2, 3)), rtol=2.e-8, atol=1.e-7)
    peaks = array("backlog")
    hot, long = peaks > 10000, array("elapsed_physical") > 87300
    stable = ~(hot | long)
    strict = stable & (peaks <= 20)
    full = np.ones(len(n), bool)
    half = np.arange(len(n)) < len(n)//2

    def compare(i, j, mask):
        ids = indices[mask]
        if not len(ids):
            return dict(systems=0, positive=False, material=False)
        w = n[mask]
        x, y = area[mask, i], area[mask, j]
        v = d[mask][:, [i, j]]
        med = np.median(v, axis=0)
        gain, mgain = 1-y.sum()/x.sum(), 1-med[1]/med[0]
        ix = resample(len(ids))
        ci = interval(1-y[ix].sum(1)/x[ix].sum(1)) if len(ids) > 1 else None
        worse = hot[mask, j] & ~hot[mask, i]
        later = long[mask, j] & ~long[mask, i]
        ok = bool((x > y).sum()*2 > len(ids) and gain > 0 and not (worse | later).any())
        effect = (costs[mask, i]-costs[mask, j]).sum(0)/w.sum()
        np.testing.assert_allclose(effect.sum(), (x.sum()-y.sum())/w.sum(), rtol=1.e-7, atol=1.e-8)
        omit = bounds = None
        if len(w) > 1:
            values = 1-(y.sum()-y)/(x.sum()-x)
            omit = [values.min(), values.max()]
            bounds = [ids[values.argmin()], ids[values.argmax()]]
        return dict(systems=len(ids), ids=ids, requests=w.sum(), means=[x.sum()/w.sum(), y.sum()/w.sum()],
                    medians=med, wins=(x > y).sum(), ties=(x == y).sum(), gain=gain, median_gain=mgain,
                    ci=ci, omitting_one=omit, omitted_at_bounds=bounds, positive=ok,
                    material=bool(ok and gain >= .10 and mgain >= .10), contributions_s=effect,
                    hot=hot[mask][:, [i, j]].sum(0), long=long[mask][:, [i, j]].sum(0),
                    new_hot=worse.sum(), new_long=later.sum(), new_hot_ids=ids[worse],
                    new_long_ids=ids[later], removed_hot_ids=ids[hot[mask, i] & ~hot[mask, j]],
                    removed_long_ids=ids[long[mask, i] & ~long[mask, j]])

    result = {}
    for name, (i, j) in CONTRASTS.items():
        data = {}
        for label, mask in (("all", full), ("both", stable[:, i] & stable[:, j]),
                            ("strict", strict[:, i] & strict[:, j]),
                            ("stable1280", stable[:, 0]), ("strict1280", strict[:, 0])):
            total = compare(i, j, mask)
            halves = [compare(i, j, mask & v) for v in (half, ~half)]
            valid = all(z["systems"] >= 12 for z in halves) and total["ci"][0] > 0
            data[label] = dict(total=total, halves=halves,
                               positive=bool(valid and all(z["positive"] for z in halves)),
                               material=bool(valid and all(z["material"] for z in halves)))
        result[name] = data

    def supported(names, target):
        return all(result[name][scope][target] for name in names for scope in ("all", "both"))

    per_system = []
    for k, index in enumerate(indices):
        per_system.append(dict(index=index, requests=n[k], delays_s=d[k], peak=peaks[k],
            stable=stable[k], hot=hot[k], long=long[k],
            contrasts={name: dict(saving_s=d[k, i]-d[k, j], gain=1-area[k, j]/area[k, i],
                                   contribution_s=(area[k, i]-area[k, j])/n.sum())
                       for name, (i, j) in CONTRASTS.items()}))
    risk = []
    for j, (actor, sensors) in enumerate(LEVELS):
        onset = np.asarray([g[j]["first_hot_step"] if g[j]["first_hot_step"] is not None else -1
                           for g in rows])
        np.testing.assert_array_equal(onset >= 0, hot[:, j])
        risk.append(dict(actor=actor, sensors=sensors, hot_ids=indices[hot[:, j]],
                         long_ids=indices[long[:, j]], first_cold_ids=indices[onset == 0],
                         first_warm_ids=indices[onset > 0], severe_frames=array("severe_frames")[:, j].sum(),
                         hot_rate=hot[:, j].mean(), max_backlog=peaks[:, j].max(),
                         strict_count=strict[:, j].sum(), stable_count=stable[:, j].sum()))
    attribution = savings(area, n, indices)
    return dict(systems=len(n), requests_per_arm=n.sum(), levels=LEVELS,
                means_s=area.sum(0)/n.sum(), medians_s=np.median(d, axis=0),
                better=supported(("all",), "material"),
                both_steps=supported(("first", "second"), "positive"),
                both_steps_material=supported(("first", "second"), "material"),
                actor=all(result[k]["all"]["positive"] for k in ("actor_old", "actor_new")),
                actor_saving=attribution["actor"]["saving_s"],
                physics_saving=attribution["physics"]["saving_s"],
                change_in_actor_saving=attribution["interaction"]["saving_s"],
                attribution=attribution, risk=risk,
                native_zero_failures=bool(stable[:, :3].all()),
                improved_twice_ids=indices[(d[:, 0] > d[:, 1]) & (d[:, 1] > d[:, 2])],
                worse_twice_ids=indices[(d[:, 0] < d[:, 1]) & (d[:, 1] < d[:, 2])],
                comparison=result, paired=per_system)


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), required=True)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src, models = load_models()
    out = start(args)
    now = json.loads((out/"run.json").read_bytes())
    if (now["dll"] != src["dll"] or now.get("world_dll")
            or any(now["hashes"].get(k) != v for k, v in src["hashes"].items())
            or now["hashes"]["persistlogin192.py"] != digest(Path(__file__))):
        raise ValueError("changed H7 source or engine")
    write(out/"design.json", dict(source=SOURCE, revision=REVISION, archive=ARCHIVE,
        systems=SYSTEMS, domain="audit", arm=0, steps=12, levels=LEVELS, contrasts=CONTRASTS,
        checkpoints=CHECKPOINTS, costs=["cpu", "wire", "radio", "startup"], periods=["cold", "remaining"],
        draws=DRAWS, bootstrap=BOOTSTRAP, protocol=digest(Path("research/REBUILD192/PERSISTLOGIN.md"))))
    before = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda i: one(i, models, out), SYSTEMS))
    elapsed = time.perf_counter()-before
    report = trial(rows)
    write(out/"summary.json", dict(seconds=time.perf_counter()-before, physics_wall_s=elapsed, **report))
    print("complete", report["better"], report["both_steps"], report["actor"], flush=True)
