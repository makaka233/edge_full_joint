"""One frozen H6 intervention on intact development systems. See ROWTEST.md."""
import argparse
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

from research.REBUILD192 import compatibility, duration, ensemble_audit as audit, h6_audit as history
from research.REBUILD192.paired_runs import digest, folder, read, require
from simulation.catalog192 import draw, key, provision
from simulation.world192 import OUT, STEP, World
from training import ensemble192 as h6, stagebalance192 as balance
from training.management192 import config
from training.run192 import start, write
from training.weighttest192 import probabilities

SOURCE, LABEL = "h6_joint", "h6_joint-1536-base"
WEIGHT = "d64fec3378d159765a9cc7a411cccfd1c70b4677ca44ed0f482e60ec06f4fc1c"
DLL = "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54"
BALANCE = "3d81f12238f08dc0f5c119a30e63dd4512d86b124808a3bd8126f98b7bf5d324"
PANELS = {0: "0a86ee6e2d21cf3d15248bf72c752a67803aec758082328eca98eda9220dd0c8",
          24: "af72b4984cee99565805ab8066a48672d327dd874f791bc71f230e758e63644d",
          36: "abceef65ce542b6b83e06f8b25dd57a22f301f1744663a4f8247fe7d2335ca20"}
CASES = {39: 26, 40: 219}
ARMS = ("base", "separated")
equal = np.testing.assert_array_equal


def sha(path):
    return digest(path.read_bytes())


def manifest(path):
    return {p.name: sha(p) for p in path.iterdir() if p.suffix in (".json", ".npz")}


def panels(meta):
    refs, sources = {}, {}
    for first, expected in PANELS.items():
        path = folder(f"h6_dev_{first}_1536")
        files = manifest(path)
        require(digest(compatibility.canonical(files)) == expected, "baseline bytes changed")
        doc = audit.validation_directory(path, meta, 1536)
        require(doc["source"] == SOURCE and doc["hashes"] == {LABEL: WEIGHT}
                and doc["first"] == first and doc["at"] == [1536], "wrong H6 panel")
        size, steps, _ = duration.PANELS[first]
        rows = []
        for i in range(first, first+size):
            row, = doc["docs"][i][LABEL]
            require((row["index"], row["seed"], row["split"], row["steps"], row["arm"], row["update"])
                    == (i, key("dev", i, "eval"), "dev", steps, 0, None), "different baseline mode")
            rows.append(row)
            archive = path/f"{i}_{LABEL}_0.npz"
            refs[i] = (row, archive, files[archive.name])
        check = doc["summary"][LABEL]
        n = sum(r["requests"] for r in rows)
        equal([n, len(rows), max(r["backlog"] for r in rows), sum(r["backlog"] > 10000 for r in rows)],
              [check[k] for k in ("requests", "cases", "peak", "severe")])
        equal([sum(r["total"] for r in rows)/n, np.median([r["delay"] for r in rows]),
               np.mean([r["copies"] for r in rows])], [check[k] for k in ("delay", "median", "copies")])
        sources[path.name] = dict(sha=expected, files=files, proof=doc["provenance"])
    return refs, sources


def prior():
    p = folder("interrupt_a")
    require(sha(p/"run.json") == "255570a6eab1fce47f973a2e1fe4d82820af4de2c64d40bf206be4c108cb013f"
            and sha(p/"summary.json") == "8055d50ccc7bb2c61ec283d25f13532e7a15cfc351f768e485b060ee644b0e4a",
            "different interrupt study")
    data = read(p/"summary.json")
    require(data["weight"] == WEIGHT and {r["ix"]: r["step"] for r in data["cases"]} == CASES,
            "different frozen forks")
    return dict(revision=read(p/"run.json")["revision"], sha=sha(p/"summary.json"),
                row={r["ix"]: {k: r["summary"]["row"][k] for k in ("trials", "step_severe", "severe")}
                     for r in data["cases"]})


def action_key(i, t):
    return key("dev", i, ("actor", key("dev", i, "eval"), 0, t))


def checked(path, row, counts):
    a = history.tape(path, row, counts)
    require(all(np.isfinite(v).all() for v in a.values()), "non-finite archive")
    equal(a["frames"][:-1, 4], a["frames"][:-1, 23])
    equal(a["frames"][:, 18], 900*np.arange(1, len(a["frames"])+1))
    require(a["x"].sum()/len(a["x"]) == row["copies"], "deployment count")
    history.market_check(a, row, counts)
    return a


def same_external(left, base, right, changed):
    require(history.identity(left, base) == history.identity(right, changed), "different external stream")
    for k in ("rates", "indices", "market", "history"):
        equal(base[k], changed[k])
    equal(base["offered"][:, 2], changed["offered"][:, 2])


@torch.no_grad()
def rollout(row, base, model):
    """Stream draw_trace and replay now. Keeping a month of dense masks would be wasteful."""
    actor, fore, resp, counts = model
    ix, steps = row["index"], row["steps"]
    s = provision(draw("dev", ix))
    times = time.perf_counter()
    stream = s.exogenous(STEP*steps)
    arrays = {k: [] for k in ("x", "rates", "load", "offered", "measured", "paths", "logp", "count")}
    errors = []
    lost = forced = 0
    span = acting = physics = 0.
    with World(s, STEP*steps, tape=stream, management=config(s, 100.)) as w:
        for t in range(steps):
            tick = time.perf_counter()
            rate = h6.estimate(fore, w.history[:w.t]).double().numpy()
            equal(rate, base["rates"][t])
            if not t:
                market, ids = h6.integrate("dev", ix, counts, rate.sum(0))
                equal(market, base["market"])
                equal(ids, base["indices"])
            tr = balance.draw_trace(w, actor, resp, rate, np.random.default_rng(action_key(ix, t)),
                                    market if not t else None)
            require(isinstance(tr, balance.AdjustedTrace), "unadjusted trace")
            errors.append(probabilities(actor, [tr]))
            forced += int(tr.mask[-1].sum() == 1)
            lost += tr.underflow
            span = max(span, tr.max_range)
            acting += time.perf_counter()-tick
            tick = time.perf_counter()
            start_frame = w.t
            prior_work = w.residual[:, 1].copy()
            w.advance(tr.x)
            equal(w.previous, tr.x)
            equal(w.history[start_frame:w.t], base["history"][start_frame:w.t])
            work = w.last[0][:, 1]
            capacity = w.caps[start_frame:w.t].sum(0)*900.
            equal(capacity, base["offered"][t, 2])
            offered = np.stack((prior_work, work, capacity))
            measured = ((prior_work+work)/capacity)[:len(tr.load)]
            for k, v in zip(arrays, (tr.x, rate, tr.load, offered, measured, tr.ids, tr.logp, len(tr.ids)),
                            strict=True):
                arrays[k].append(v)
            del tr
            physics += time.perf_counter()-tick
        a = {k: np.concatenate(v) if k in ("paths", "logp") else np.asarray(v) for k, v in arrays.items()}
        a.update(history=w.history, frames=w.out, hist=w.hist, pulls=np.asarray(w.pulls),
                 resources=w.resources_sum, pairs=w.pairs_sum, exposure=np.asarray(w.exposure),
                 market=market, indices=ids)
        r = w.summary()
    r.update(index=ix, steps=steps, nodes=s.n, arm=0, seed=key("dev", ix, "eval"), split="dev", update=None,
             observations=len(counts), integration_error=errors[0], exp_underflow=lost,
             max_logit_spread=span, forced=forced, copies=float(a["x"].sum()/steps),
             reward=-r["delay"]/(1+r["delay"]), raw_return=-r["delay"],
             actor_s=acting, engine_s=physics, wall_s=time.perf_counter()-times)
    return r, a, errors


def events(tape, system):
    """Separate an onset from the continuation of an old queue."""
    x, ids, count = (tape[k] for k in ("x", "paths", "count"))
    n = x.shape[-1]
    f = tape["frames"][:, 4].reshape(len(x), STEP)
    peak = f.max(1)
    severe = peak > 10000
    onset = severe & (np.r_[0, f[:-1, -1]] <= 10000)
    hot = tape["measured"][:, :n].argmax(1)
    last, site = np.divmod(ids[count.cumsum()-2], n)
    copies = x.sum(2)
    singleton = (copies == 1) & x[np.arange(len(x)), :, hot].astype(bool)
    signature = (copies[np.arange(len(x)), last] == 1) & (site == hot)
    starts = [dict(step=int(t), peak=int(peak[t]), prior=int(f[t-1, -1]) if t else 0,
                   last_stage=int(last[t]), last_node=int(site[t]), max_node=int(hot[t]),
                   cpu=float(tape["measured"][t, hot[t]]), singleton_stages=np.flatnonzero(singleton[t]).tolist(),
                   last_singleton=bool(signature[t])) for t in np.flatnonzero(onset)]
    result = dict(over_steps=int(severe.sum()), onset_steps=len(starts),
                  singleton_onsets=int((onset & singleton.any(1)).sum()),
                  last_onsets=int((onset & signature).sum()), first=starts[0] if starts else None, starts=starts)
    if system in CASES:
        t = CASES[system]
        end = count.cumsum()[t]
        selected = ids[end-count[t]:end-1]//n
        result["original_window"] = dict(step=t, prior=int(f[t-1, -1]), first_position=int(np.flatnonzero(selected == 18)[0]),
                                         nodes=np.flatnonzero(x[t, 18]).tolist(),
                                         copies=copies[t:t+12, 18].tolist(), peaks=peak[t:t+12].tolist(),
                                         step_severe=bool(severe[t]), window_severe=bool(severe[t:t+12].any()))
    return result


def endpoint(row, tape):
    drain = float(row["elapsed_physical"]-7200*row["steps"])
    severe = row["backlog"] > 10000
    return dict(**row, drain_s=drain, severe=int(severe), stable=not severe and drain <= 900,
                events=events(tape, row["index"]))


def pair(ix, ref, model, out):
    row, path, expected = ref
    require(sha(path) == expected, "changed reference")
    counts = model[3]
    base = checked(path, row, counts)
    sep, new, errors = rollout(row, base, model)
    file = out/f"{ix}_separated.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, **new)
    saved = checked(file, sep, counts)
    require(saved.keys() == new.keys(), "unexpected fields")
    for k, v in new.items():
        v = np.asarray(v)
        require(saved[k].dtype == v.dtype and saved[k].shape == v.shape
                and saved[k].tobytes() == v.tobytes(), "archive drift "+k)
    same_external(row, base, sep, saved)
    return dict(index=ix, base=endpoint(row, base), separated=endpoint(sep, saved),
                delay_change_s=sep["delay"]-row["delay"], costs_delta=sep["total"]-row["total"],
                changed_cells=(base["x"] != saved["x"]).sum((1, 2)), replay_errors=errors,
                base_sha=expected, archive=file.name, sha=sha(file))


def compare(pairs):
    if not pairs:
        return dict(systems=0)
    rows = [tuple(d[k] for k in ARMS) for d in pairs]
    require(all(a["index"] == b["index"] == d["index"] and a["requests"] == b["requests"]
                for (a, b), d in zip(rows, pairs)), "unpaired comparison")
    result = duration.relative(rows, 4096)
    for k in ARMS:
        records = [d[k] for d in pairs]
        values = duration.point(records)
        values.update(unstable=sum(not r["stable"] for r in records),
                      long_drain=sum(r["drain_s"] > 900 for r in records),
                      **{kind: sum(r["events"][kind] for r in records) for kind in
                         ("over_steps", "onset_steps", "singleton_onsets", "last_onsets")})
        result[k] = values
    result["new_over"] = [a["index"] for a, b in rows if b["severe"] and not a["severe"]]
    result["removed_over"] = [a["index"] for a, b in rows if a["severe"] and not b["severe"]]
    result["new_unstable"] = [a["index"] for a, b in rows if a["stable"] and not b["stable"]]
    result["delay_change_s"] = result["separated"]["weighted_s"]-result["base"]["weighted_s"]
    if len(rows) > 1:
        total = sum(b["total"]-a["total"] for a, b in rows)
        result["omitting_system_s"] = {a["index"]: (total-(b["total"]-a["total"])) /
                                       (result["requests"]-a["requests"]) for a, b in rows}
    return result


def summarize(pairs):
    ix = [d["index"] for d in pairs]
    require(sorted(ix) == [*range(12), *range(24, 44)] and all(
        len(r["replay_errors"]) == (12 if r["index"] < 36 else 336)
        and 0 <= min(r["replay_errors"]) <= max(r["replay_errors"]) <= 1.e-7 for r in pairs),
        "incomplete panels or replay error")
    def group(indices):
        p = [d for d in pairs if d["index"] in indices]
        return dict(all=compare(p),
                    both_stable=compare([d for d in p if all(d[k]["stable"] for k in ARMS)]),
                    both_at_most_20=compare([d for d in p if all(d[k]["backlog"] <= 20 for k in ARMS)]))
    groups = {k: group(ids) for k, ids in dict(day0=range(12), day24=range(24, 36),
              days=range(36), long=range(36, 44), known=CASES, other_long=set(range(36, 44))-CASES.keys()).items()}
    windows = {d["index"]: {k: d[k]["events"]["original_window"] for k in ARMS}
               for d in pairs if d["index"] in CASES}
    main = groups["long"]["all"]
    require(all(w["base"]["step_severe"] for w in windows.values()), "original cases missing")
    evidence = (all(not w["separated"]["step_severe"] for w in windows.values())
                and main["delay_change_s"] < 0 and main["separated"]["severe"] < main["base"]["severe"]
                and not any(groups[k]["all"]["new_unstable"] for k in ("other_long", "days")))
    return dict(groups=groups, original_windows=windows, frozen_pattern_only=evidence,
                max_replay_error=max(max(d["replay_errors"]) for d in pairs),
                deployments=sum(len(d["replay_errors"]) for d in pairs))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, default=1, choices=(1,))
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    then = time.perf_counter()
    meta, _ = audit.training_sources()
    refs, sources = panels(meta)
    model, weight = h6.frozen(SOURCE, 1536)
    require(weight == WEIGHT and sha(Path(balance.__file__)) == BALANCE, "changed model or intervention")
    out = start(args)
    run = read(out/"run.json")
    version = audit.verify_version(meta, SOURCE, run)
    require(run["argv"][1:3] == ["study192", "rowtest"] and "rowtest" in version["added_commands"]
            and sha(OUT/"native"/run["dll"]) == DLL, "wrong launch or native build")
    write(out/"sources.json", dict(version=version, weight=weight, dll=DLL, panels=sources,
          interrupt=prior(), balance=BALANCE, run_sha=sha(out/"run.json"),
          protocol=sha(Path(audit.__file__).with_name("ROWTEST.md"))))
    pairs, records = [], {}
    for i, ref in refs.items():
        try:
            d = pair(i, ref, model, out)
            write(out/f"{i}.json", d)
            records[i] = sha(out/f"{i}.json")
            pairs.append(d)
            print(i, "paired", len(pairs), "of", len(refs), "seconds", round(time.perf_counter()-then, 1), flush=True)
        except Exception as exc:
            write(out/"error.json", dict(index=i, completed=list(records), error=repr(exc)))
            raise
    report = summarize(pairs)
    report.update(records_sha=records, sources_sha=sha(out/"sources.json"), seconds=time.perf_counter()-then)
    write(out/"summary.json", report)
