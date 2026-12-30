"""H10 committed-prefix audit. No model loading, rollout or parameter changes.

python -B -m research.REBUILD192.quartet_tail --through 128 --out quartet_tail_0128
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from . import four_variance as fv, progress_ledger as ledger
from .progress_ledger import require, sha

SOURCE = "h10_quartet"
STAMP = "fed39ef5e6d1ebadebcf39043c2722f734db48399ea219822faf74cbbaea1be7"
ORDER = tuple(edge for split in fv.PAIRS for edge in split)
EPS, LR = 1.e-12, .04
NOTES = [
    "One system per update, four executions of its arrivals, six dependent pairs. The 12 steps "
    "include final settlement. Area is minus area_return, never the bounded reward field.",
    "A failed episode has any frame-end backlog >10000 or elapsed time >87300 s. An affected "
    "pair touches at least one failed episode. This tags both sides and their entire trajectory.",
    "For g=mean(v) across six pairs, projection = dot(sum_affected(v)/6,g)/dot(g,g). "
    "Signed and unbounded. Pooled projection uses summed numerators and squared norms. "
    "Medians weight defined updates equally. Undefined ratios are null, never replaced by zero.",
    "raw uses the cost gradient h. unit uses h/(norm(h)+1e-12) per pair before averaging. "
    "Only unit drives the actual step -0.04*g. Pair normalization is biased for the raw objective.",
    "Omission re-averages unchanged vectors of the remaining pairs. Three or four failed arms "
    "leave no such pairs. Affected-only comparisons exclude zero failures and require a remaining "
    "pair. Whole-batch attribution is not a single-arm causal effect.",
    "Top 1% ranks episodes by raw area. Both ceil count and fractional last rank are reported. "
    "Windows and cumulative prefixes overlap. No independence or causal inference across updates.",
    "Logged scores and step norms are verified against tapes and update receipts, not redifferentiated "
    "or compared with weight files. No successor physics. Omission is post-outcome and biased."
]


def ratio(a, b):
    return a/b if b else None


def measure(v, affected):
    """Decompose the mean, then separately re-average the remaining pairs."""
    keep = v[~affected]
    g = v.mean(0)
    part = v[affected].sum(0)/len(v)
    energy, cross = float(g@g), float(part@g)
    size = math.sqrt(energy)
    out = dict(norm=size, energy=energy, affected_norm=float(np.linalg.norm(part)),
               projection_num=cross, projection=ratio(cross, energy), kept_norm=None,
               norm_drop=None, norm_drop_fraction=None, distance=None, relative_distance=None,
               cosine=None, cosine_loss=None)
    if len(keep):
        alt = keep.mean(0)
        length, distance = float(np.linalg.norm(alt)), float(np.linalg.norm(g-alt))
        cos = ratio(float(g@alt), size*length)
        out.update(kept_norm=length, norm_drop=size-length, norm_drop_fraction=ratio(size-length, size),
                   distance=distance, relative_distance=ratio(distance, size),
                   cosine=cos, cosine_loss=None if cos is None else 1.-cos)
    return out


def decompose(h, failed):
    h = np.asarray(h, dtype=float)
    failed = np.asarray(failed)
    require(h.ndim == 2 and h.shape[0] == 6 and h.shape[1] and np.isfinite(h).all()
            and failed.shape == (4,) and failed.dtype == bool, "four arms, six gradients")
    hit = np.array([failed[a] or failed[b] for a, b in ORDER])
    unit = h/(np.linalg.norm(h, axis=1, keepdims=True)+EPS)
    raw, actual = measure(h, hit), measure(unit, hit)
    return dict(failed_arms=int(failed.sum()), affected_pairs=int(hit.sum()),
                remaining_pairs=int((~hit).sum()), raw=raw, unit=actual,
                step=LR*actual["norm"], affected_step=LR*actual["affected_norm"],
                kept_step=None if hit.all() else LR*actual["kept_norm"],
                step_drop=None if hit.all() else LR*actual["norm_drop"],
                step_distance=None if hit.all() else LR*actual["distance"])


def check_episode(z, r, area, severe):
    """Verify per-step totals, boundary backlog and final settlement independently."""
    f, exposure, history = z["frames"], z["exposure"], z["history"]
    require(f.shape == (96, 24) and exposure.ndim == 2 and exposure.shape[0] == 12
            and history.shape == (96, 32, 8) and np.isfinite(f).all() and np.isfinite(exposure).all()
            and (history >= 0).all() and f[-1, 23] == 0 and f[:, 4].max() == r["backlog"]
            and f[:, 0].sum() == f[:, 1].sum() == z["hist"].sum() == r["requests"]
            and f[-1, 19] == r["elapsed_physical"] and f[-1, 20] == r["total"], "episode ledger")
    np.testing.assert_array_equal(history.sum((1, 2)), f[:, 0])
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    np.testing.assert_array_equal(f[:, 4].reshape(12, 8).max(1) > 10000, severe)
    np.testing.assert_array_equal(exposure.sum(1), area)
    np.testing.assert_allclose(f[:, 3].reshape(12, 8).sum(1), area, rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(area.sum(), r["total"], rtol=2.e-8, atol=1.e-7)
    return history


def reconstruct(scores, areas, severe, errors, record):
    """Match the production future-cost sum and an independent prefix-score sum."""
    require(severe.shape == areas.shape and severe.dtype == bool and errors.shape == (4,)
            and (errors >= 0).all() and (errors <= 1.e-7).all(), "invalid severe or replay data")
    h = fv.pairing(scores, areas).reshape(6, -1)
    norms = np.linalg.norm(h, axis=1)
    for k, ((a, b), pair) in enumerate(zip(ORDER, record["pair"], strict=True)):
        inc = areas[a]-areas[b]
        require(pair["arms"] == [a, b] and pair["max_error"] == max(errors[a], errors[b]),
                "changed pair or replay error")
        np.testing.assert_array_equal(inc, pair["source_area_gap"])
        np.testing.assert_array_equal(severe[a] | severe[b], pair["severe"])
        terms = np.cumsum(.5*(scores[a]-scores[b]), axis=0)*inc[:, None]
        np.testing.assert_allclose(terms.sum(0), h[k], rtol=1.e-8, atol=1.e-5)
        np.testing.assert_allclose(np.linalg.norm(terms, axis=1), pair["contribution_norm"],
                                   rtol=1.e-10, atol=1.e-8)
    np.testing.assert_allclose(norms, [q["norm"] for q in record["pair"]], rtol=1.e-10, atol=1.e-8)
    raw = h.mean(0)
    unit = (h/(norms[:, None]+EPS)).mean(0)
    r, d = np.linalg.norm(raw), np.linalg.norm(unit)
    np.testing.assert_allclose([r, d, raw@unit/((r+EPS)*(d+EPS)), LR*d],
                               [record[k] for k in ("raw_norm", "direction_norm", "cosine", "delta")],
                               rtol=1.e-10, atol=1.e-12)
    return h


def stats(values):
    v = [x for x in values if x is not None]
    return dict(n=len(v), mean=ratio(math.fsum(v), len(v)),
                median=float(np.median(v)) if v else None)


def group(rows):
    out = dict(updates=len(rows), no_remaining=sum(not r["remaining_pairs"] for r in rows),
               affected_pairs=sum(r["affected_pairs"] for r in rows))
    for k in ("step", "affected_step", "kept_step", "step_drop", "step_distance"):
        out[k] = stats(r[k] for r in rows)
    for label in ("raw", "unit"):
        data = [r[label] for r in rows]
        q = {k: stats(d[k] for d in data) for k in
             ("projection", "norm", "kept_norm", "norm_drop_fraction", "relative_distance", "cosine", "cosine_loss")}
        q["energy"] = math.fsum(d["energy"] for d in data)
        q["pooled_projection"] = ratio(math.fsum(d["projection_num"] for d in data), q["energy"])
        out[label] = q
    return out


def summarize(rows):
    require(rows and all(b["update"] == a["update"]+1 for a, b in zip(rows, rows[1:])), "update sequence")
    episodes = sorted((a for r in rows for a in r["episodes"]), key=lambda x: -x["area"])
    bad = [a for a in episodes if a["failed"]]
    area = math.fsum(a["area"] for a in episodes)
    failure_area = math.fsum(a["area"] for a in bad)
    k, rest = divmod(len(episodes), 100)
    top = episodes[:k+int(rest > 0)]
    exact = math.fsum(a["area"] for a in episodes[:k]) + rest/100*episodes[k]["area"]
    marked = [r for r in rows if r["failed_arms"]]
    clean = [r for r in rows if not r["failed_arms"]]
    mixed = [r for r in marked if r["remaining_pairs"]]
    base, affected, unmarked = group(rows), group(marked), group(clean)
    shift = {}
    for name in ("mean", "median"):
        ref, hit = unmarked["step"][name], affected["step"][name]
        shift[name] = None if not ref or hit is None else 1.-hit/ref
    requests = sum(a["requests"] for a in episodes)
    return dict(first=rows[0]["update"], through=rows[-1]["update"], updates=len(rows),
                episodes=len(episodes), requests=requests, area=area, area_return=-area, delay=area/requests,
                failures=len(bad), failure_rate=len(bad)/len(episodes),
                severe=sum(a["severe"] for a in episodes), long_drain=sum(a["long_drain"] for a in episodes),
                failure_area=failure_area, failure_area_share=failure_area/area,
                max_episode_share=top[0]["area"]/area, top1pct_count=len(top),
                top1pct_ceil_share=math.fsum(a["area"] for a in top)/area, top1pct_fractional_share=exact/area,
                top1pct_failures=sum(a["failed"] for a in top),
                all_batches=base, affected=affected, unaffected=unmarked,
                affected_comparable=group(mixed), observed_step_drop_fraction=shift,
                affected_energy_share={k: ratio(affected[k]["energy"], base[k]["energy"])
                                       for k in ("raw", "unit")},
                by_failed_arms={str(i): group([r for r in rows if r["failed_arms"] == i]) for i in range(5)})


def one(folder, record, rows):
    u = record["update"]
    raw = (folder/f"score_{u:05d}.npz").read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        require(set(z.files) == {"scores", "areas", "severe", "errors"}, "unexpected score archive")
        scores, areas, severe, errors = (z[key] for key in ("scores", "areas", "severe", "errors"))
    require(scores.shape == (4, 12, 3387) and areas.shape == (4, 12), "wrong score dimensions")
    h = reconstruct(scores, areas, severe, errors, record)
    episodes, shared = [], None
    for a, row in enumerate(rows):
        require(row["observations"] == u-1, "unexpected number of past systems")
        data = (folder/f"e{u:05d}_{row['index']}_{a}.npz").read_bytes()
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            history = check_episode(z, row, areas[a], severe[a])
        if shared is not None:
            np.testing.assert_array_equal(history, shared)
        shared = history
        hot, long, failed = ledger.flags(row)
        episodes.append(dict(arm=a, requests=row["requests"], area=row["total"], severe=hot,
                             long_drain=long, failed=failed, backlog=row["backlog"],
                             drain_s=row["elapsed_physical"]-86400, tape_sha=sha(data)))
    result = decompose(h, [x["failed"] for x in episodes])
    return dict(update=u, index=rows[0]["index"], score_sha=sha(raw), episodes=episodes,
                replay_error=float(errors.max()), delta_error=abs(record["delta"]-result["step"]),
                logged_step=record["delta"], **result)


def audit(through, out):
    path = ledger.ROOT/SOURCE
    raw = (path/"run.json").read_bytes()
    require(sha(raw) == STAMP, "unrecognized H10 run")
    p = ledger.plan(SOURCE, json.loads(raw))
    eh, uh = hashlib.sha256(), hashlib.sha256()
    rows, seen, prior = [], set(), None

    def receipt(stream, digest):
        line = stream.readline()
        require(line.endswith(b"\n"), "uncommitted record")
        digest.update(line)
        return json.loads(line)

    with (path/"episodes.jsonl").open("rb") as es, (path/"updates.jsonl").open("rb") as us:
        for u in range(1, through+1):
            update = receipt(us, uh)
            entries = [receipt(es, eh) for _ in range(4)]
            current, _ = ledger.batch(p, u, update, entries, prior)
            require(current[0]["index"] not in seen, "duplicate estate")
            seen.add(current[0]["index"])
            item = one(path, update, current)
            rows.append(item)
            out.write(json.dumps(item, allow_nan=False)+"\n")
            prior = update
    blocks = [summarize(rows[i:i+128]) for i in range(0, through, 128)]
    cumulative = [summarize(rows[:i]) for i in range(128, through, 128)]
    cumulative.append(summarize(rows))
    return dict(source=SOURCE, through=through, training_revision=p["sha"], run_sha=sha(raw),
                episodes_sha=eh.hexdigest(), updates_sha=uh.hexdigest(),
                audit_sha=sha(Path(__file__).read_bytes()), ledger_sha=sha(Path(ledger.__file__).read_bytes()),
                pairing_sha=sha(Path(fv.__file__).read_bytes()), notes=NOTES, blocks=blocks, cumulative=cumulative,
                max_replay_error=max(x["replay_error"] for x in rows),
                max_delta_error=max(x["delta_error"] for x in rows))


def low_priority():
    if os.name != "nt":
        os.nice(10)
        return "nice+10"
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    return "below_normal"


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--through", type=int, choices=(128, 256, 512, 1000, 1536), required=True)
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    require(args.out.isidentifier() and Path.cwd().resolve() == ledger.ROOT.parents[2].resolve(),
            "use a fresh identifier from the project root")
    start = time.perf_counter()
    priority = low_priority()
    dest = ledger.ROOT/args.out
    dest.mkdir(exist_ok=False)
    receipt = dest/"batches.jsonl"
    with receipt.open("x", encoding="utf8") as out:
        result = audit(args.through, out)
    with receipt.open("rb") as src:
        digest = hashlib.sha256()
        for line in src:
            digest.update(line)
    result.update(batches_sha=digest.hexdigest(), priority=priority, wall=time.perf_counter()-start)
    with (dest/"summary.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(dest, args.through, result["wall"], "s")


if __name__ == "__main__":
    main()
