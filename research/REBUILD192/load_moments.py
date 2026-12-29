"""Offline REBUILD192 ranking audit. No rollout, deployment selection or fitting.

python -B -m research.REBUILD192.load_moments --run h3_duration --first 385 --through 768 --out moments_a

Each held trajectory is evaluated only against the other arm of its system.
The two arms start together but may diverge physically from step 1 onwards.
The four previously selected hot-state forks are kept entirely separate.
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path

if __package__:
    from .gradient_pressure import digest, encode, folder, require, sources
else:
    from gradient_pressure import digest, encode, folder, require, sources
import numpy as np
import torch


NAMES = ("sum_rho", "sum_rho2", "peak_rho", "sum_log", "sum_work", "sum_inverse")
BASE = NAMES.index("sum_log")
BOOT_SEED = 192941
REPS = 4000


def read(path, hashes):
    data = path.read_bytes()
    name = path.parent.name + "/" + path.name
    sha = digest(data)
    require(hashes.setdefault(name, sha) == sha, f"changed input {name}")
    return data


def table(path, u, hashes):
    """Only the CPU row of the existing response table is used."""
    blob = read(path/f"w{u:05d}.pt", hashes)
    ck = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    require(ck["update"] == u and ck["seed"] == 192941, f"wrong table {u}")
    tab = ck["response"]["table"][0].numpy().copy()
    require(tab.shape == (513,) and np.isfinite(tab).all(), f"bad CPU table {u}")
    # Mirror the historical work_readout transform on the grid, then interpolate.
    grid = np.arange(1, 513, dtype=float)/512.
    v = grid/np.maximum(1.-grid, 1./512)
    inv = np.expm1(np.maximum(0., tab))
    work = np.r_[0., v*np.log1p(inv[1:]/v)]
    return tab, work, inv


def features(x, tabs):
    require(x.ndim == 2 and np.isfinite(x).all() and np.min(x) >= 0, "invalid predicted load")
    u = 512.*x/(1.+x)
    axis = np.arange(513)
    pred = np.column_stack((x.sum(1), (x*x).sum(1), x.max(1),
                            np.interp(u, axis, tabs[0]).sum(1),
                            np.interp(u, axis, tabs[1]).sum(1),
                            np.interp(u, axis, tabs[2]).sum(1)))
    require(np.isfinite(pred).all(), "nonfinite scores")
    return pred


def order(scores, cost):
    """Correct = 1, reversed = 0, exact tie in either quantity = 1/2."""
    return .5 + .5*np.sign(scores)*np.sign(cost)[:, None]


def arm(path, e, tabs, hashes):
    name = "e{update:05d}_{index}_{arm}.npz".format(**e)
    n = e["nodes"]
    with np.load(io.BytesIO(read(path/name, hashes)), allow_pickle=False) as tape:
        frames, past, rates = tape["frames"], tape["history"], tape["rates"]
        load, area = tape["load"][:, :n], tape["exposure"]
        supply = tape["offered"][:, 2, :n]
        count = tape["count"]
        require(np.array_equal(count, tape["x"].sum((1, 2))+1), name)
    require(frames.shape == (96, 24) and past.shape == (96, 32, 8)
            and rates.shape == (12, 32, 8) and load.shape == supply.shape == (12, n)
            and area.shape[0] == 12 and count.shape == (12,)
            and frames[:, 0].sum() == frames[:, 1].sum() == past.sum() == e["requests"]
            and frames[-1, 20] == e["total"] and frames[:, 4].max() == e["backlog"]
            and np.isclose(area.sum(), e["total"], rtol=1.e-8)
            and np.allclose(area.sum(1), frames[:, 3].reshape(12, 8).sum(1), rtol=2.e-8)
            and np.array_equal(past.sum((1, 2)), frames[:, 0]), f"ledger {name}")
    return dict(scores=features(load, tabs), area=area.sum(1), cpu=area[:, :n].sum(1),
                copies=count-1, backlog=frames[:, 4].reshape(12, 8).max(1),
                prior=np.r_[0., frames[7:-1:8, 4]], history=past, rates=rates, supply=supply)


def strata(peak, prior):
    """Masks for matched external flow. No equality of warm physical states assumed."""
    t = np.arange(12)
    hot = t > 0
    first = hot & (peak > 10000) & (prior <= 10000)
    strict = hot & (np.maximum(peak, prior) <= 20)
    return dict(cold=t == 0, cold_severe=(t == 0) & (peak > 10000),
                cold_strict=(t == 0) & (peak <= 20), warm_all=hot,
                warm_first_severe=first, warm_first_severe_before_last=first & (t < 11),
                warm_first_severe_previously_strict=first & (prior <= 20),
                warm_strict_through_step=strict,
                warm_strict_through_step_before_last=strict & (t < 11),
                warm_strict_whole_episode=hot & (peak.max() <= 20),
                warm_current_step_strict=hot & (peak <= 20), warm_last=t == 11)


def collect(groups, masks, scores, area, cpu, system):
    truth = np.stack([order(scores, area), order(scores, cpu)], axis=1)
    for name, sel in masks.items():
        bucket = groups[name]
        if sel.any():
            require(system not in bucket, f"duplicate system {system}")
            bucket[system] = (int(sel.sum()), truth[sel].mean(0))


def fit_system(path, rows, tabs, hashes, groups):
    a, b = (arm(path, e, tabs, hashes) for e in rows)
    e = rows[0]
    for k in ("history", "rates", "supply"):
        require(np.array_equal(a[k], b[k]), f"pair mismatch {k} at {e['index']}")
    peak = np.maximum(a["backlog"], b["backlog"])
    prev_max = np.r_[0., np.maximum.accumulate(peak)[:-1]]
    masks = strata(peak, prev_max)
    collect(groups, masks, a["scores"]-b["scores"], a["area"]-b["area"],
            a["cpu"]-b["cpu"], e["index"])
    def fields(arm):
        return {k: arm[k].tolist() for k in ("scores", "area", "cpu", "backlog", "prior", "copies")}
    return dict(index=e["index"], update=e["update"], table_update=e["update"]-1,
                requests_per_arm=e["requests"], hash=e["hash"],
                steps={k: np.flatnonzero(v).tolist() for k, v in masks.items()},
                arms=[fields(a), fields(b)])


def frozen(path, source, hashes, groups):
    """One original failure per selected system, with 64 new arms from that state."""
    report = json.loads(read(path/"summary.json", hashes))
    tabs = table(source, 512, hashes)
    require(report["weight"] == hashes[source.name+"/w00512.pt"], "fork table mismatch")
    cases = [r["case"] for r in report["results"]]
    require(cases == [[37, 135, 6, 9], [39, 271, 12, 20], [40, 225, 18, 15],
                      [42, 195, 12, 31]], "unexpected hot fork cases")
    for case in cases:
        idx, _, stage, _ = case
        ledger = json.loads(read(path/f"{idx}.json", hashes))
        rows = ledger["rows"]
        require(ledger["case"] == case and [r["arm"] for r in rows] == list(range(65))
                and len({(r["hash"], r["requests"]) for r in rows}) == 1, f"fork {idx}")
        # Arm zero is a selected failure and must not count as an independent replicate.
        scores, area, cpu, single = [], [], [], []
        for r in rows[1:]:
            name = str(idx)+"_"+str(r["arm"])+".npz"
            with np.load(io.BytesIO(read(path/name, hashes)), allow_pickle=False) as tape:
                x = tape["x"]
                n = x.shape[1]
                load = tape["load"][:n]
                cost = tape["exposure"]
                require(x[stage].sum() == r["count"] and tape["history"].sum() == r["requests"]
                        and np.isclose(cost.sum(), r["area"], rtol=1.e-9)
                        and np.isclose(cost[:n].sum(), r["cpu_area"], rtol=1.e-9)
                        and np.isclose(load.max(), r["cpu_load"]), name)
                if r["arm"] == 1:
                    history, rate = tape["history"], tape["rates"]
                require(np.array_equal(history, tape["history"]) and np.array_equal(rate, tape["rates"]), name)
            scores.append(features(load[None], tabs)[0])
            area.append(r["area"])
            cpu.append(r["cpu_area"])
            single.append(r["count"] == 1)
        i, j = np.triu_indices(64, 1)
        single = np.array(single)
        masks = dict(fork_all=np.ones(len(i), bool), fork_single_vs_multi=single[i] ^ single[j],
                     fork_both_multi=~single[i] & ~single[j])
        def diff(v):
            a = np.asarray(v)
            return a[i]-a[j]
        collect(groups, masks, diff(scores), diff(area), diff(cpu), idx)
        yield dict(case=case, table_update=512, arms=list(range(1, 65)), scores=np.array(scores).tolist(),
                   area=area, cpu=cpu, single=single.tolist())


def summarize(systems):
    n = len(systems)
    if n == 0:
        return dict(systems=0, status="empty stratum")
    count, values = zip(*systems.values())
    values = np.stack(values)
    # Resample entire systems, never decisions, arms or pairs within a fork.
    # Descriptive only, since training updates adapt to earlier systems.
    draw = np.random.default_rng(BOOT_SEED).integers(0, n, size=(REPS, n)) if n > 1 else None
    out = dict(systems=n, comparisons=sum(count))
    for target, v in zip(("area", "cpu"), values.transpose(1, 0, 2)):
        metrics = {}
        for j, name in enumerate(NAMES):
            d = v[:, j]-v[:, BASE]
            ci = None if draw is None else np.quantile(d[draw].mean(1), [.025, .975]).tolist()
            metrics[name] = dict(concordance=float(v[:, j].mean()), difference=float(d.mean()),
                                 higher=int((d > 0).sum()), lower=int((d < 0).sum()), paired95=ci)
        out[target] = metrics
    return out


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--run", default="h3_duration")
    p.add_argument("--first", type=int, default=385)
    p.add_argument("--through", type=int, default=768)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    src, out = folder(args.run), folder(args.out)
    require(args.run == "h3_duration" and 1 <= args.first <= args.through <= 1536
            and not out.exists(), "unexpected run, budget or occupied directory")
    torch.set_num_threads(1)
    files, meta, _, episodes = sources(src, args.through)
    hashes, groups, lines = {}, defaultdict(dict), []
    for u in range(args.first, args.through+1):
        tabs = table(src, u-1, hashes)
        for i in (0, 2):
            k = (u-1)*4+i
            r = fit_system(src, episodes[k:k+2], tabs, hashes, groups)
            lines.append((json.dumps(r, allow_nan=False)+"\n").encode())
    forks = list(frozen(folder("fork512_a"), src, hashes, groups))
    summary = dict(run=args.run, revision=meta["revision"], first=args.first, through=args.through,
                   score_order=NAMES, bootstrap=dict(reps=REPS, seed=BOOT_SEED),
                   strata={k: summarize(v) for k, v in groups.items()})
    summary["definitions"] = [
        "Post-hoc screening of logged CPU loads, no action selection or simulations. Not policy performance.",
        "Scores use predicted load only, excluding prior backlog, hidden request realizations and later supply.",
        "For update u read only response.table[0] of w(u-1). Forks use fixed w512. No model or optimizer restoration.",
        "sum_work and sum_inverse (expm1) transform the grid before interpolation. Neither is an unbiased inverse.",
        "Low score predicts low realized in-step total or CPU residence area. Ties receive 1/2.",
        "Steps are zero-based. Cold arms share physical state. Warm trajectories can have different internal states.",
        "Warm and cold fit arms share exogenous inputs. The last step includes natural drain. Earlier steps do not.",
        "First severe is the first ever frame-end backlog above 10000 in either arm, excluding cold onsets.",
        "Strict denotes both arms at most 20 at every frame boundary in the named period. Strata overlap.",
        "Forks use 64 random draws per outcome-selected warm state, all paired comparisons and step-end drain.",
        "Average within system first, then equally across systems. Difference and higher/lower are versus sum_log.",
        "Paired intervals resample systems and are descriptive for adaptive training and selected states."
    ]
    evidence = {"summary.json": encode(summary), "systems.jsonl": b"".join(lines), "forks.json": encode(forks)}
    code = [Path(__file__).with_name(k+".py") for k in
            ("load_moments", "gradient_pressure", "learning_curves", "paired_runs")]
    manifest = dict(args=vars(args), revision=meta["revision"], source_sha256=hashes,
                    source_log_prefix={k: dict(bytes=len(v), sha256=digest(v)) for k, v in files.items()},
                    code_sha256={p.name: digest(p.read_bytes()) for p in code},
                    output_sha256={k: digest(v) for k, v in evidence.items()})
    evidence["manifest.json"] = encode(manifest)
    out.mkdir()
    for name, data in evidence.items():
        with (out/name).open("xb") as f:
            f.write(data)
        require((out/name).read_bytes() == data, name)
    print(out, digest(evidence["manifest.json"]))


if __name__ == "__main__":
    main()
