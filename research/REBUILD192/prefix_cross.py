"""Frozen conditional choice and four-way physical intervention. See PREFIX_CROSS.md."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch

from simulation.catalog192 import M, draw, key, provision
from simulation.world192 import HORIZON, OUT, STEP, World
from training.agent192 import estimate, sample
from training.management192 import config
from training.run192 import start, write


H5, H6 = "h5_exposure", "h6_joint"
PANELS = {(H5, 512), (H6, 48), (H6, 512)}
SITES = tuple(range(36, 44))
N_STEPS = HORIZON // STEP
LABELS = ("00", "01", "10", "11")  # first bit: prefix swap, second: alternate host
EPS = 1.e-9


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Move:
    u: int
    v: int
    a: tuple
    b: tuple
    k: int
    row: int
    src: int
    dst: int


def bundles(need):
    """Exact equal two-stage RAM and storage reservations, independent of traffic."""
    bins = defaultdict(list)
    for i, j in combinations(range(len(need)), 2):
        bins[tuple(need[i]+need[j])].append((i, j))
    return [(a, b) for v in bins.values() for a, b in combinations(v, 2)
            if set(a).isdisjoint(b)]


def unpack(ids, shape):
    D = int(np.prod(shape))
    require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) and ids[-1] == D
            and np.all((ids[:-1] >= 0) & (ids[:-1] < D))
            and len(np.unique(ids)) == len(ids), "invalid action sequence")
    result = np.zeros(shape, np.uint8)
    result.flat[ids[:-1]] = 1
    require(result.any(1).all(), "missing stage")
    return result


def options(x, ids, pins, need, cap, pairs):
    """Uses only the deployment, its order and pre-action reservations."""
    np.testing.assert_array_equal(unpack(ids, x.shape), x)
    n = x.shape[1]
    occupied = np.maximum(x, pins).T @ need
    require(np.all(occupied <= cap), "infeasible recorded action")
    order = np.full(x.shape, -1, dtype=int)
    order.flat[ids[:-1]] = np.arange(len(ids)-1)
    stats = dict(exchanges=0, later=0, room=0, unpinned=0)
    moves = []
    for a, b in pairs:
        hosts = lambda p, q: np.flatnonzero(x[list(p)].all(0) & ~x[list(q)].any(0))
        for uu in hosts(a, b):
            for vv in hosts(b, a):
                u, v = int(uu), int(vv)
                stats["exchanges"] += 1
                cut = max(order[list(a), u].max(), order[list(b), v].max())
                for k in range(int(cut)+1, len(ids)-1):
                    row, src = divmod(int(ids[k]), n)
                    if row in a+b or src not in (u, v):
                        continue
                    dst = u+v-src
                    if x[row, dst]:
                        continue
                    stats["later"] += 1
                    if (occupied[dst]+need[row] > cap[dst]).any():
                        continue
                    stats["room"] += 1
                    if pins[np.ix_(a+b+(row,), (u, v))].any():
                        continue
                    stats["unpinned"] += 1
                    moves.append(Move(u, v, a, b, k, row, src, dst))
    return moves, stats


def paths(x, ids, pins, need, cap, move):
    """Only change four already sampled destinations, and/or one later choice."""
    m = move
    n = x.shape[1]
    old, new = m.row*n+m.src, m.row*n+m.dst
    require(m.src != m.dst and {m.src, m.dst} == {m.u, m.v}
            and len(set(m.a+m.b+(m.row,))) == 5 and ids[m.k] == old
            and not pins[np.ix_(m.a+m.b+(m.row,), (m.u, m.v))].any(), "bad target")
    swapped = ids.copy()
    for group, u, v in ((m.a, m.u, m.v), (m.b, m.v, m.u)):
        for row in group:
            at = np.flatnonzero(ids == row*n+u)
            require(len(at) == 1 and at[0] < m.k, "exchange not inside prefix")
            swapped[at] = row*n+v
    records = {}
    for label in LABELS:
        seq = (swapped if label[0] == "1" else ids).copy()
        if label[1] == "1":
            seq[m.k] = new
        y = unpack(seq, x.shape)
        require(np.all(np.maximum(y, pins).T @ need <= cap), "infeasible branch")
        np.testing.assert_array_equal(seq[m.k+1:], ids[m.k+1:])
        np.testing.assert_array_equal(y.sum(1), x.sum(1))
        p = np.zeros_like(x)
        p.flat[seq[:m.k]] = 1
        records[label] = (seq, y, p)
    np.testing.assert_array_equal(records["00"][1], x)
    for j in "01":
        for r in (1, 2):
            a, b = (records[i+j][r] for i in "01")
            for axis in (0, 1):
                np.testing.assert_array_equal(a.sum(axis), b.sum(axis))
            for hold in (np.zeros_like(pins), pins):
                np.testing.assert_array_equal(np.maximum(a, hold).T @ need,
                                              np.maximum(b, hold).T @ need)
    return records


def decompose(b, c, d, pair_lp):
    """For two contexts and two candidate cells, audit the exact log odds."""
    require(b.shape == (2,) and c.shape == (2, 11) and d.shape == (2, 2, 11)
            and pair_lp.shape == (2, 2), "conditional geometry")
    require(all(np.isfinite(v).all() for v in (b, c, d, pair_lp)), "nonfinite odds")
    np.testing.assert_array_equal(d[0, :, :3], d[1, :, :3])
    pieces = d*c
    terms = pieces[:, 1]-pieces[:, 0]
    fixed = float(b[1]-b[0]+terms[0, :3].sum())
    cpu = terms[:, [3, 5, 7, 9]].sum(1)
    wire = terms[:, [4, 6, 8, 10]].sum(1)
    odds = pair_lp[:, 1]-pair_lp[:, 0]
    np.testing.assert_allclose(fixed+cpu+wire, odds, atol=1.e-7, rtol=0)
    return dict(log_odds=odds, pair_log_mass=np.logaddexp.reduce(pair_lp, axis=1),
                constant=fixed, cpu=cpu, wire=wire, shift=float(odds[1]-odds[0]),
                cpu_shift=float(cpu[1]-cpu[0]), wire_shift=float(wire[1]-wire[0]))


def sign(x):
    return int(x > EPS)-int(x < -EPS)


def contrast(area, odds, n):
    """Positive gain favours the alternative destination. No matrix probabilities."""
    area, odds = np.asarray(area, float), np.asarray(odds, float)
    require(area.shape == (2, 2) and odds.shape == (2,) and n > 0 and np.isfinite(area).all()
            and np.isfinite(odds).all() and (area >= 0).all(), "invalid physical contrast")
    gain = (area[:, 0]-area[:, 1])/n
    shift = odds[1]-odds[0]
    interaction = gain[1]-gain[0]
    reverse = sign(gain[0])*sign(gain[1]) < 0
    agree = [sign(g)*sign(o) for g, o in zip(gain, odds)]
    q = np.exp(-np.logaddexp(0., -odds))
    # Matched versus a context-independent choice with the same mean
    # conditional probability. Both contexts have weight 1/2.
    matched = .25*(q[1]-q[0])*interaction
    return dict(gain_s=gain, interaction_s=interaction, reversal=reverse,
                odds_reversal=sign(odds[0])*sign(odds[1]) < 0,
                both_correct=agree == [1, 1], agree=agree,
                direction=sign(shift)*sign(interaction), conditional_alt=q, matched_s=matched)


def replay(w, actor, resp, rates, initial, records, m):
    """Replay all legal suffixes, including STOP, before any arm is physically scored."""
    cells = [m.row*w.s.n+m.src, m.row*w.s.n+m.dst]
    kept, errors = {}, []
    for label in LABELS:
        seq, x, _ = records[label]
        tr = initial if label == "00" else sample(w, actor, resp, rates, None, fixed=seq)
        np.testing.assert_array_equal(tr.ids, seq)
        np.testing.assert_array_equal(tr.x, x)
        np.testing.assert_array_equal(tr.z.numpy(), initial.z.numpy())
        require(tr.mask[m.k, cells].all() and tr.mask[-1, -1], "illegal probe or STOP")
        lp, full = tr.replay(actor)
        err = float(np.abs(lp.numpy()-tr.logp).max())
        require(np.isfinite(err) and err <= 1.e-7, "action probability mismatch")
        errors.append(err)
        kept[label] = (full[m.k, cells].numpy(), tr.dynamic[m.k, cells].copy(),
                       tr.mask[m.k].copy(), tr.logp.copy(), tr.load.copy())
    for i in "01":
        for h in (0, 1, 2):
            np.testing.assert_array_equal(kept[i+"0"][h], kept[i+"1"][h])
    b, c = (v.numpy()[cells] for v in actor(initial.z))
    lp, d, mask = (np.stack([kept[i+"0"][h] for i in "01"]) for h in range(3))
    row = slice(m.row*w.s.n, (m.row+1)*w.s.n)
    np.testing.assert_array_equal(mask[0, row], mask[1, row])
    result = decompose(b, c, d, lp)
    result.update(max_replay_error=max(errors), k=m.k,
                  conditional_candidates=cells, prefix_length=m.k,
                  prefix_logp=[kept[i+"0"][3][:m.k].sum() for i in "01"])
    data = dict(b=b, c=c, d=d, pair_lp=lp, mask=mask, z=initial.z.numpy(),
                rates=rates, paths=np.stack([records[l][0] for l in LABELS]),
                x=np.stack([records[l][1] for l in LABELS]),
                logp=np.stack([kept[l][3] for l in LABELS]),
                load=np.stack([kept[l][4] for l in LABELS]))
    return result, data


def physical(w, x, expected):
    """One 7200-s arrival window, then natural settlement on a copy only."""
    start_at, end = w.t, w.t+STEP
    with w.branch(end) as branch:
        branch.advance(x)
        np.testing.assert_array_equal(branch.previous, x)
        np.testing.assert_array_equal(branch.history[start_at:], expected)
        frames = branch.out[start_at:]
        exposure = branch.exposure[-1]
        full = branch.summary()
        require(frames[-1, 23] == 0 and int(frames[:, 0].sum()) == int(expected.sum()),
                "incomplete drain or stream")
        np.testing.assert_allclose(w.out[:start_at, 3].sum()+exposure.sum(), full["total"],
                                   rtol=2.e-8, atol=1.e-7)
        n, e = w.s.n, w.s.edges
        row = dict(area=exposure.sum(), backlog=int(frames[:, 4].max()),
                   peak=int(frames[:, 5].max()), cpu=exposure[:n].sum(),
                   wire=exposure[n:n+e].sum(), radio=exposure[n+e:-1].sum(),
                   startup=exposure[-1], drain_s=full["elapsed_physical"]-end*900.,
                   whole_prefix=full)
        return row, (frames.copy(), exposure.copy(), branch.hist.copy(), branch.pulls[-1])


def recover_choice(w, model, archive, t):
    """Verify the source path and probabilities, including the H6 cold quadrature."""
    actor, forecast, resp, counts = model
    ix, begin = w.s.index, w.t
    rates = estimate(forecast, w.history[:begin]).double().numpy()
    np.testing.assert_array_equal(rates, archive["rates"][t])
    rng = np.random.default_rng(key("dev", ix, ("actor", key("dev", ix, "eval"), 0, t)))
    if t == 0 and counts is not None:
        from training.ensemble192 import integrate
        from training.bracket192 import policy
        market, indices = integrate("dev", ix, counts, rates.sum(0))
        np.testing.assert_array_equal(indices, archive["indices"])
        np.testing.assert_array_equal(market, archive["market"])
        tr, _ = policy(w, actor, resp, rates, rng, market)
    else:
        tr = sample(w, actor, resp, rates, rng)
    sl = slice(int(archive["count"][:t].sum()), int(archive["count"][:t+1].sum()))
    for a, b in ((tr.logp, archive["logp"][sl]), (tr.ids, archive["paths"][sl]),
                 (tr.load, archive["load"][t]), (tr.x, archive["x"][t])):
        np.testing.assert_array_equal(a, b)
    return rates, tr


def probe(w, model, archive, t, records, move, stats, seed, out):
    actor, _, resp, _ = model
    ix, begin = w.s.index, w.t
    rates, tr = recover_choice(w, model, archive, t)
    decision, data = replay(w, actor, resp, rates, tr, records, move)
    tag = f"{ix}_{t:03d}"
    write(out/f"{tag}_plan.json", dict(system=ix, step=t, seed=seed, selection=asdict(move),
                                        inventory=stats, decision=decision, labels=LABELS))
    expected = archive["history"][begin:begin+STEP]
    n = int(expected.sum())
    results, arrays = {}, []
    for label in LABELS:
        row, evidence = physical(w, records[label][1], expected)
        results[label] = row
        arrays.append(evidence)
    require(len({(r["whole_prefix"]["hash"], r["whole_prefix"]["requests"])
                 for r in results.values()}) == 1, "different external stream")
    # A local settlement changes the last frame only. The unmodified
    # long-running parent must still match every frame, including the last.
    np.testing.assert_array_equal(arrays[0][0][:-1], archive["frames"][begin:begin+STEP-1])
    np.testing.assert_array_equal(arrays[0][0][-1, [0, 4, 18]],
                                  archive["frames"][begin+STEP-1, [0, 4, 18]])
    area = np.array([results[l]["area"] for l in LABELS]).reshape(2, 2)
    comparison = contrast(area, decision["log_odds"], n)
    for j, name in enumerate(("frames", "exposure", "hist", "pulls")):
        data[name] = np.stack([v[j] for v in arrays])
    data.update(pins=w.pins, previous=w.previous, cached=w.cached, residual=w.residual,
                history=expected, caps=w.caps[begin:begin+STEP], cdf=w.cdf[begin:begin+STEP])
    np.savez_compressed(out/f"{tag}.npz", **data)
    row = dict(system=ix, step=t, move=asdict(move), requests=n,
               entry_backlog=int(w.out[begin-1, 4]), decision=decision, branches=results,
               comparison=comparison, max_backlog=max(r["backlog"] for r in results.values()),
               max_drain_s=max(r["drain_s"] for r in results.values()))
    write(out/f"{tag}.json", row)
    return row


@torch.no_grad()
def site(ix, source, at, folder, expected, model, out):
    tag = f"{source}-{at}-base"
    file = folder/f"{ix}_{tag}_0.npz"
    s = provision(draw("dev", ix))
    require((expected["index"], expected["split"], expected["steps"], expected["arm"],
             expected["seed"], expected["nodes"]) ==
            (ix, "dev", N_STEPS, 0, key("dev", ix, "eval"), s.n), "wrong source panel")
    with np.load(file, allow_pickle=False) as f:
        archive = {k: f[k] for k in f.files}
    require(len(archive["x"]) == len(archive["count"]) == N_STEPS
            and archive["count"].sum() == len(archive["paths"]) == len(archive["logp"]),
            "incomplete archive")
    need = np.stack((s.ram, s.disk), axis=1).astype(np.int64)
    need, cap = need[:M], need[M:]
    pairs = bundles(need)
    tape = s.exogenous(HORIZON)
    name = f"site_{ix}"
    write(out/f"{name}_source.json", dict(index=ix, archive=file.name, archive_sha=sha(file),
          system_sha=sha(folder/f"{ix}.json"), equal_pairs=pairs,
          tape_sha=[hashlib.sha256(a).hexdigest() for a in tape]))
    t0 = time.perf_counter()
    inventory, rows, pos = [], [], 0
    with World(s, HORIZON, tape=tape, management=config(s, 100.)) as w:
        for t in range(N_STEPS):
            x = archive["x"][t]
            ids = archive["paths"][pos:pos+archive["count"][t]]
            pos += len(ids)
            np.testing.assert_array_equal(unpack(ids, x.shape), x)
            if t == 0:
                recover_choice(w, model, archive, t)
            else:
                moves, stats = options(x, ids, w.pins, need, cap, pairs)
                inventory.append(dict(step=t, **stats))
                if moves:
                    seed = key("audit", ix, ("prefix_cross", source, at, t))
                    move = moves[int(np.random.default_rng(seed).integers(len(moves)))]
                    records = paths(x, ids, w.pins, need, cap, move)
                    rows.append(probe(w, model, archive, t, records, move, stats, seed, out))
            start_at = w.t
            w.advance(x)
            sl = slice(start_at, w.t)
            for a, b in ((w.history[sl], archive["history"][sl]), (w.out[sl], archive["frames"][sl]),
                         (w.exposure[-1], archive["exposure"][t]), (w.pulls[-1], archive["pulls"][t])):
                np.testing.assert_array_equal(a, b)
        for k, a in (("resources", w.resources_sum), ("pairs", w.pairs_sum), ("hist", w.hist)):
            np.testing.assert_array_equal(a, archive[k])
        actual = w.summary()
        for k, v in actual.items():
            require(v == expected[k], "source endpoint mismatch "+k)
    stats = {k: dict(steps=sum(r[k] > 0 for r in inventory), count=sum(r[k] for r in inventory))
             for k in ("exchanges", "later", "room", "unpinned")}
    require(len(rows) == stats["unpinned"]["steps"], "incomplete cases")
    write(out/f"{name}.json", dict(system=ix, inventory=inventory, eligible=stats, parent=actual,
                                   seconds=time.perf_counter()-t0, summary=summarize(rows)))
    print(ix, len(rows), "crosses", round(time.perf_counter()-t0, 2), "s", flush=True)
    return rows


def summarize(rows):
    if not rows:
        return dict(cases=0, systems=0)
    cmp = [r["comparison"] for r in rows]
    n = sum(r["requests"] for r in rows)
    rev = [c for c in cmp if c["reversal"]]
    def directions(items):
        return dict(positive=sum(c["direction"] == 1 for c in items),
                    negative=sum(c["direction"] == -1 for c in items),
                    tied=sum(c["direction"] == 0 for c in items))
    arms = {}
    for l in LABELS:
        q = [r["branches"][l] for r in rows]
        arms[l] = dict(area_per_new_request=sum(r["area"] for r in q)/n,
                       severe=sum(r["backlog"] > 10000 for r in q),
                       long_drain=sum(r["drain_s"] > 900 for r in q))
    return dict(cases=len(rows), systems=len({r["system"] for r in rows}), new_requests=n,
                arms=arms, direction=directions(cmp), reversals=len(rev),
                reversed_direction=directions(rev), odds_reversals=sum(c["odds_reversal"] for c in cmp),
                reversed_both_correct=sum(c["both_correct"] for c in rev),
                median_abs_interaction_s=np.median([abs(c["interaction_s"]) for c in cmp]),
                reversal_smaller_abs_gain_s_p10_p50_p90=(
                    np.quantile([min(abs(c["gain_s"])) for c in rev], [.1, .5, .9]) if rev else None),
                matched_s=sum(r["requests"]*r["comparison"]["matched_s"] for r in rows)/n,
                median_log_pair_mass=np.median([r["decision"]["pair_log_mass"] for r in rows]),
                max_replay_error=max(r["decision"]["max_replay_error"] for r in rows))


def panel(groups):
    rows = [r for g in groups for r in g]
    data = summarize(rows)
    data["common_stable"] = summarize([r for r in rows if r["entry_backlog"] <= 10000
            and r["max_backlog"] <= 10000 and r["max_drain_s"] <= 900])
    data["common_le20"] = summarize([r for r in rows if max(r["entry_backlog"], r["max_backlog"]) <= 20])
    if data["systems"] >= 2:
        sums = np.array([[sum(r["requests"]*r["comparison"]["matched_s"] for r in g),
                          sum(r["requests"] for r in g)] for g in groups])
        ids = np.random.default_rng(192964).integers(len(groups), size=(4096, len(groups)))
        samples = sums[ids].sum(1)
        valid = samples[:, 1] > 0
        data["empty_resamples"] = int((~valid).sum())
        data["matched_s_paired95"] = np.quantile(samples[valid, 0]/samples[valid, 1], [.025, .975])
        loo = sums.sum(0)-sums
        data["matched_s_leave_one_site_out"] = loo[:, 0]/loo[:, 1]
    return data


def main(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--run", required=True)
    p.add_argument("--source", choices=(H5, H6), default=H5)
    p.add_argument("--at", type=int, default=512)
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = p.parse_args(argv)
    src, at = args.source, args.at
    require((src, at) in PANELS, "unregistered source or checkpoint")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from research.REBUILD192.ensemble_audit import training_sources, validation_directory
    meta, _ = training_sources()
    folder = OUT/f"{src[:2]}_dev_36_{at}"
    doc = validation_directory(folder, meta, at)
    require(doc["source"] == src and doc["first"] == 36 and doc["at"] == [at],
            "unexpected checkpoint group")
    if src == H5:
        from training.validate192 import get
        actor, forecast, resp, factor, digest = get(src, at, "base", snapshot=True)
        require(not factor, "wrong sampler")
        counts = None
    else:
        from training.ensemble192 import frozen
        (actor, forecast, resp, counts), digest = frozen(src, at)
    label = f"{src}-{at}-base"
    require(digest == doc["hashes"][label], "checkpoint mismatch")
    out = start(args)
    run = json.loads((out/"run.json").read_bytes())
    require(meta[src]["dll"] == run["dll"] and
            all(run["hashes"].get(k) == v for k, v in meta[src]["hashes"].items()),
            "changed native binary or original implementation")
    write(out/"sources.json", dict(folder=folder.name, checkpoint=digest, label=label,
          declared=doc["provenance"], script=sha(Path(__file__)),
          protocol=sha(Path(__file__).with_name("PREFIX_CROSS.md")), sites=SITES))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(site, i, src, at, folder, doc["docs"][i][label][0],
                            (actor, forecast, resp, counts), out) for i in SITES]
        groups = [job.result() for job in jobs]
    summary = panel(groups)
    summary.update(wall_s=time.perf_counter()-t0, parents=len(groups),
                   screened_warm_steps=len(SITES)*(N_STEPS-1), status="diagnostic_only")
    write(out/"summary.json", summary)
    print("cases", summary["cases"], "physical reversals", summary.get("reversals", 0), flush=True)
