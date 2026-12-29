"""Read-only REBUILD192-A deployment change and waiting-time sensitivity.

Run from the checkout root: python -B -m research.REBUILD192.activation_stats
No simulation, model loading, policy generation or output files.
"""
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np

from simulation.catalog192 import BUS, CATALOG, INTERVAL, MEAN, TABLE, draw


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "runs/results/REBUILD192"
VERSION = "e6a90bffbd38b85d19b042c323592310cc26c026"
CATALOG_192A = "6d1a33fc06319cc484b7dc6364c1d7f307eb003aef5fb708385d8abbe08b59fa"
INPUTS_192A = "63ad5cc60512befb63350b3577cea64ae51dc03e33d374e42e74777687c09d6a"
MODES = ("keep", "flat", "joint")
IDS = range(40, 44)
STEPS, FRAMES, SECONDS = 336, 8, 900
MIB = TABLE[:, 4].astype(np.int64)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cache_hits(x, capacity, *, stable):
    """Illustrative spare-disk cache. No old pins, layer sharing or warm-up time."""
    last = np.full(x.shape[1:], -1, dtype=np.int64)
    hits = []
    for t, target in enumerate(x):
        hits.append(target & (last >= 0))
        last[target] = t
        excess = MIB @ (last >= 0) - capacity
        for node in np.flatnonzero(excess > 0):
            order = np.argsort(last[:, node], kind="stable" if stable else "quicksort")
            for stage in order:
                if last[stage, node] < 0:
                    continue
                check(last[stage, node] < t, "evicting a target")
                last[stage, node] = -1
                excess[node] -= MIB[stage]
                if excess[node] <= 0:
                    break
        check(np.all(MIB @ (last >= 0) <= capacity), "cache over capacity")
    return np.asarray(hits[1:])


def sensitivity(x, arrivals, disk):
    # All 335 noninitial boundaries. The first deployment remains in total cost.
    adjacent = x[1:] & x[:-1]
    hits = {"adjacent": adjacent,
            "cache_original": cache_hits(x, disk, stable=False),
            "cache_stage_tie": cache_hits(x, disk, stable=True)}
    by_step = arrivals.reshape(STEPS, FRAMES, 32, 8)[1:].sum(axis=2, dtype=np.int64)
    out = {"boundaries": len(adjacent),
           "matrix_changes": int(np.any(x[1:] != x[:-1], axis=(1, 2)).sum()),
           "added_copies": int(np.count_nonzero(x[1:] & ~adjacent))}
    for key, hit in hits.items():
        missing = ~hit.any(axis=2)
        exposed = np.stack([missing[:, BUS == b].any(axis=1) for b in range(8)], axis=1)
        out[key] = dict(unreused_stages=int(missing.sum()),
                        exposed_services=int(exposed.sum()),
                        footprint_mib=int((MIB[:, None] * (x[1:] & ~hit)).sum()),
                        exposed_first_frame=int((by_step[:, 0] * exposed).sum()))
    return out


def audit(folder, mode, s):
    tag = f"{s.index:04d}_{mode}_0"
    info = read(folder / (tag + ".json"))
    with np.load(folder / (tag + ".npz"), allow_pickle=False) as z:
        x, w, by_ap = z["x"], z["records"], z["by_ap"]
        n = int(by_ap.sum(dtype=np.int64))
        check(info["index"] == s.index and info["mode"] == mode and not info["neural"]
              and info["steps"] == STEPS and info["nodes"] == s.n, "wrong record")
        check(x.shape == (STEPS, 22, s.n) and np.isin(x, [0, 1]).all()
              and x.any(axis=2).all(), "invalid target")
        x = x.astype(bool)
        for capacity in (s.ram, s.disk):
            check(np.all(capacity[:22].astype(np.int64) @ x <= capacity[22:]),
                  "target exceeds capacity")
        if mode == "keep":
            check((x == x[0]).all(), "keep changed")
        check(by_ap.shape == (STEPS * FRAMES, 32, 8) and (by_ap >= 0).all()
              and w.shape == (STEPS * FRAMES, 24) and np.isfinite(w).all(),
              "incomplete frames")
        np.testing.assert_array_equal(by_ap.sum(axis=(1, 2)), w[:, 0])
        np.testing.assert_array_equal(np.arange(1, len(w) + 1) * SECONDS, w[:, 18])
        check(n == info["requests"] == w[:, 1].sum() == z["hist"].sum()
              and w[-1, 19] == info["elapsed_physical"] >= w[-1, 18]
              and w[-1, 23] == 0, "unsettled ledger")
        total = float(w[-1, 20])
        np.testing.assert_allclose([w[:, 2].sum(), w[:, 3].sum(), w[:, 8:11].sum(),
                                    w[-1, 21], w[-1, 22], z["resources"][:, 2].sum(),
                                    info["total"], n * info["delay"]],
                                   total, rtol=1e-8, atol=1e-9)
    row = dict(index=s.index, requests=n, total_s=total, mean_ms=1000 * total / n,
               drain_s=float(w[-1, 19] - w[-1, 18]),
               recorded_s={k: info[k] for k in ("init_s", "actor_s", "engine_s", "wall_s")},
               **sensitivity(x, by_ap, s.disk[22:]))
    return row, (info["hash"], x[0], by_ap, w[:FRAMES])


def aggregate(rows, keep):
    n = sum(r["requests"] for r in rows)
    count = sum(r["boundaries"] for r in rows)
    total = sum(r["total_s"] for r in rows)
    saved = sum(r["total_s"] for r in keep) - total
    out = dict(requests=n, mean_ms=1000 * total / n, gain_vs_keep_ms=1000 * saved / n,
               boundaries=count, matrix_changes=sum(r["matrix_changes"] for r in rows),
               added_per_boundary=sum(r["added_copies"] for r in rows) / count)
    for key in ("adjacent", "cache_original", "cache_stage_tie"):
        seen = sum(r[key]["exposed_first_frame"] for r in rows)
        tau = sqrt(2 * SECONDS * saved / seen) if seen and saved > 0 else None
        out[key] = {k + "_per_boundary": sum(r[key][k] for r in rows) / count
                    for k in ("unreused_stages", "exposed_services", "footprint_mib")}
        out[key].update(exposed_first_frame=seen,
                        break_even_s=tau if tau is not None and tau <= SECONDS else None)
    return out


def scale_examples():
    """Illustrative uncached, uncompressed transfer over a single link."""
    retrieval = next(i for i, entry in enumerate(CATALOG) if entry[0] == "retrieval")
    rates = MEAN / INTERVAL
    p = float(rates[retrieval] / rates.sum())
    mbit = 8 * 2**20 / 1e6
    catalog = int(MIB.sum())
    one = int(MIB[BUS == retrieval].max())
    example = dict(catalog_mib=catalog, catalog_mbit=catalog * mbit,
                   retrieval_largest_mib=one, retrieval_nominal_share=p, links=[])
    for bandwidth in (79, 790):
        t = one * mbit / bandwidth
        example["links"].append(dict(mbps=bandwidth, catalog_s=catalog * mbit / bandwidth,
                                     retrieval_s=t,
                                     hypothetical_wait_ms=1000 * p * t**2 / (2 * FRAMES * SECONDS)))
    return example


def main():
    paths = {mode: RAW / f"carry_{mode}_a" for mode in MODES}
    runs = {mode: read(path / "run.json") for mode, path in paths.items()}
    for m, run in runs.items():
        check(run["revision"] == VERSION and run["hashes"] == runs["keep"]["hashes"]
              and run["dll"] == runs["keep"]["dll"], "mixed physics")
        check(run["hashes"]["catalog192.py"] == CATALOG_192A, "wrong source catalog")
        check(sorted(p.stem for p in paths[m].glob("*.npz")) ==
              [f"{i:04d}_{m}_0" for i in IDS], "unexpected panel")
    # Future arrival generators may change. Never regenerate traffic. Only
    # permit exactly the catalog and node dimensions used by this analysis.
    estates = [draw("physics", i) for i in IDS]
    inputs = [CATALOG, BUS.tolist(), MIB.tolist(), MEAN.tolist(), INTERVAL.tolist()]
    inputs.extend((s.index, s.n, s.ram.tolist(), s.disk.tolist()) for s in estates)
    digest = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    check(digest == INPUTS_192A, "reproduce with the original 192-A catalog and capacities")
    rows = {m: [] for m in MODES}
    for s in estates:
        for mode in MODES:
            row, match = audit(paths[mode], mode, s)
            if mode == "keep":
                reference = match
            for x, y in zip(reference, match):
                np.testing.assert_array_equal(x, y)
            rows[mode].append(row)
    result = dict(revision=VERSION, numpy=np.__version__, inputs_sha256=digest,
                  scale_examples=scale_examples(),
                  pooled={m: aggregate(rows[m], rows["keep"]) for m in MODES},
                  per_system=rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
