"""Offline, system-wide REBUILD25 audit. Does not create or step an engine."""
import json

import numpy as np

from verify_rebuild25 import (BASE, DLL, DRAWS, FIXED, FORK, ROOT, SEEDS, SHORT,
                              WEEK, Feasibility, digest, filename, load_library,
                              read_catalog, rows, write)

PERIOD = 7200


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def interval(history, start=0, end=None):
    """Area since the boundary, including inherited pending work and final settlement."""
    a = history[start-1] if start else None
    b = history[end-1] if end is not None else history[-1]
    count = b["arrived"] - (a["arrived"] if a else 0)
    area = b["delay"] + b["age"] - (a["delay"] + a["age"] if a else 0)
    return 1000 * area / count


def gain(base, test):
    return 100 * (1 - test / base)


def summarize(group, periods):
    endpoints = [h[-1] for h in group]
    count = sum(e["arrived"] for e in endpoints)
    parts = np.sum([e["parts"] for e in endpoints], axis=0) * 1000 / count
    ms = sum(e["delay"] for e in endpoints) * 1000 / count
    boundaries = [r for h in group for r in h[:periods]]
    sec = periods * PERIOD
    busy = np.array([h[periods-1]["busy"] for h in group])
    shared = np.array([h[periods-1]["shared"] for h in group])
    summary = dict(n=count, ms=ms, parts=parts.tolist(), rate=count/(sec*len(group)),
                   wired_pct=100*sum(parts[1:3])/ms,
                   pending_avg=float(np.mean([e["pending"] for e in boundaries])),
                   pending_max=max(e["pending"] for e in boundaries),
                   peak=max(e["peak"] for e in endpoints),
                   max_tail=max(e["time"]-sec for e in endpoints),
                   marks=sum(e["audit"]["marks"] for e in endpoints))
    for kind, sl in (("cpu", slice(32)), ("wired", slice(32, None))):
        used = busy[:, sl]
        summary[kind] = dict(busy_pct=100*float(used.mean())/sec,
                             max_pct=100*float(used.max())/sec,
                             shared_pct=100*float(shared[:, sl].sum()/used.sum()),
                             mean_count_50=float(np.mean((used >= .5*sec).sum(axis=1))))
    return summary


class RunAudit:
    def __init__(self, root=ROOT):
        self.root = root
        self.streams = {}
        self.periods = self.tails = self.requests = 0
        self.checked = set()

    def check(self, seed, name, periods, flags=None, origin=None, prefix=None):
        tag = filename(seed, name, flags, origin)
        unique = rows(self.root/f"{tag}.jsonl")
        history = (prefix[:FORK] if origin else []) + unique
        start = FORK if origin else 0
        assert tag not in self.checked
        self.checked.add(tag)
        assert periods <= len(history) <= periods+1 and history[-1]["done"]
        self.periods += periods-start
        self.tails += len(history)-periods
        self.requests += history[-1]["arrived"]-(history[start-1]["arrived"] if start else 0)
        assert history[-1]["pending"] == 0 and history[-1]["age"] == 0
        previous = np.zeros((2, 136))
        for tick, e in enumerate(history, 1):
            assert e["tick"] == tick and e["tail"] == (tick > periods)
            assert e["done"] == (tick == len(history))
            assert e["arrived"] == sum(e["audit"]["counts"]) == e["completed"]+e["pending"]
            assert abs(sum(e["parts"])-e["delay"]) <= 1e-8*e["delay"]
            assert abs(sum(e["audit"]["delay"])-e["delay"]) <= 1e-8*e["delay"]
            assert e["arrived"] <= e["audit"]["marks"]
            clocks = np.array([e["busy"], e["shared"]])
            elapsed = e["time"]-(tick-1)*PERIOD
            assert 0 <= elapsed <= PERIOD
            delta = clocks-previous
            assert np.all(delta >= -1e-6) and np.all(delta[0] <= elapsed+1e-5)
            assert np.all(delta[1] <= delta[0]+1e-5)
            previous = clocks
            stream = e["audit"]["marks"], e["audit"]["fingerprint"]
            assert self.streams.setdefault((seed, min(tick, periods)), stream) == stream
        return history


def switches(audit, fixed):
    stored = read(audit.root/"prefix.json")
    table = []
    diagnostics = []
    for s in SEEDS:
        prefix_cost = {k: interval(fixed[s, k], end=FORK) for k in FIXED}
        for k in FIXED:
            assert abs(prefix_cost[k] - 1000*stored[str(s)][k]) < 1e-6
        origin = min(FIXED, key=prefix_cost.get)
        base = fixed[s, origin]
        alternatives = {origin: base}
        for k in FIXED:
            if k != origin:
                alternatives[k] = audit.check(s, k, WEEK, origin=origin, prefix=base)
        for k, test in alternatives.items():
            if k == origin:
                continue
            blocks = []
            for j in range(FORK, WEEK, 12):
                end = j+12 if j+12 < WEEK else None
                blocks.append(gain(interval(base, j, end), interval(test, j, end)))
            post = gain(interval(base, FORK), interval(test, FORK))
            whole = gain(interval(base), interval(test))
            table.append(dict(seed=s, origin=origin, target=k, post_pct=post, whole_pct=whole,
                              days_pct=blocks, sustained=post >= 5 and min(blocks)>0 and whole>0,
                              post_count=test[-1]["arrived"]-test[FORK-1]["arrived"],
                              result=summarize([test], WEEK)))
        best = min(FIXED, key=lambda k: interval(fixed[s, k]))
        choice = min(FIXED, key=lambda k: interval(alternatives[k]))
        best_ms = interval(fixed[s, best])
        chosen_ms = interval(alternatives[choice])
        diagnostics.append(dict(seed=s, origin=origin, best=best, best_ms=best_ms,
                                choice=choice, chosen_ms=chosen_ms,
                                gain_pct=gain(best_ms, chosen_ms)))
    return dict(paths=table, hindsight=diagnostics)


def contrasts(cross):
    output = {}
    for bit, key in ((1, "S"), (2, "CPU"), (4, "wired")):
        pairs = []
        matched = {}
        for f in range(8):
            if f & bit:
                continue
            block = []
            for s in SEEDS:
                for k in FIXED:
                    base = cross[s, k, f | bit]
                    original = cross[s, k, f]
                    block.append(gain(interval(base), interval(original)))
            pairs.extend(block)
            matched[f] = dict(mean_pct=float(np.mean(block)), positive=sum(v>0 for v in block),
                              min_pct=min(block), max_pct=max(block))
        output[key] = dict(mean_pct=float(np.mean(pairs)), median_pct=float(np.median(pairs)),
                           n=len(pairs), positive=sum(v>0 for v in pairs), blocks=matched)
    return output


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    manifest = read(ROOT/"manifest.json")
    assert manifest["dll"] == digest(DLL) and manifest["engine"] == digest(BASE/"engine.dll")
    cat = read_catalog(load_library(DLL))
    check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    for name in FIXED+DRAWS:
        file = ROOT/f"{name}.bin"
        assert digest(file) == manifest["hashes"][name]
        check.validate(np.fromfile(file, np.uint8).reshape(22, 32))
    status = read(ROOT/"status.json")
    if not status["complete"]:
        print("Incomplete run. Endpoints must not be interpreted as settled:", status)
        return

    audit = RunAudit()
    fixed = {(s, k): audit.check(s, k, WEEK) for s in SEEDS for k in FIXED}
    switching = switches(audit, fixed)
    agents = {(s, k): audit.check(s, k, SHORT) for s in SEEDS for k in DRAWS}
    cross = {(s, k, f): audit.check(s, k, SHORT, flags=f)
             for s in SEEDS for k in FIXED for f in range(8)}
    for s, k in fixed:
        assert fixed[s, k][:SHORT] == cross[s, k, 0][:SHORT]
    assert audit.periods == manifest["budget"] == 2464
    assert len(audit.checked) == status["settled"] == 164
    assert {p.stem for p in ROOT.glob("*.jsonl")} == audit.checked
    assert len(audit.streams) == len(SEEDS)*WEEK
    # Compare with nominal system demand using capacity weights, not a mean of percentages.
    utilization = np.mean([h[WEEK-1]["busy"] for h in fixed.values()], axis=0) / (WEEK * PERIOD)
    weighted = dict(cpu_pct=100*float(np.average(utilization[:32], weights=cat.nodes[:, 0])),
                    wired_pct=100*float(np.average(utilization[32:], weights=cat.links[:, 2])))
    out = dict(commit=manifest["commit"], periods=audit.periods, tails=audit.tails,
               capacity_weighted=weighted,
               requests=audit.requests, switching=switching, contrasts=contrasts(cross),
               overall=summarize(list(fixed.values()), WEEK),
               fixed={k: summarize([fixed[s, k] for s in SEEDS], WEEK) for k in FIXED},
               per_seed={s: {k: interval(fixed[s, k]) for k in FIXED} for s in SEEDS},
               agent={k: summarize([agents[s, k] for s in SEEDS], SHORT) for k in DRAWS},
               cross={f: summarize([cross[s, k, f] for s in SEEDS for k in FIXED], SHORT)
                      for f in range(8)})
    write(ROOT/"analysis.json", out)
    print(audit.periods, audit.tails, audit.requests, out["overall"])


if __name__ == "__main__":
    main()
