"""Check deployment-prefix costs using frozen first-period observations only."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

HASH = {
    94: "c695f7cfcabf7c3315421837e416f31bed27d2bc296eb52a92017846e00cfd12",
    103: "9ef72d152e0e1f86b7487351da7d5a08482b6236f356594bb4804452ac23980a",
    105: "b7242fbbbdb6a82ae72c138d0ae9082e83a43f83b17e5cee6115116ae0e19697",
}
LETTERS = "ABCDE"
EPS = 1e-8


def load(i):
    raw = Path(f"runs/results/REBUILD{i}/r1-offline.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == HASH[i]
    return json.loads(raw)


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-11, abs_tol=EPS), (x, y)


def compare(cost, parent, choices):
    assert sorted(itertools.chain.from_iterable(choices.values())) == sorted(parent)
    metrics = {}
    for key, xs in choices.items():
        metrics[key] = dict(count=len(xs), mean=statistics.fmean(cost[k] for k in xs),
                            low=min(cost[k] for k in xs), high=max(cost[k] for k in xs))
    low = min(cost[k] for k in parent)
    avg = min(v["mean"] for v in metrics.values())
    chosen = min((k for k, v in metrics.items() if v["mean"] <= avg+EPS),
                 key=lambda k: metrics[k]["low"])
    loss = metrics[chosen]["low"]-low
    if loss <= EPS:
        loss = 0.
    return dict(branch=metrics, chosen=chosen, loss=loss)


def split(xs, fn):
    parts = {}
    for x in xs:
        parts.setdefault(fn(x), []).append(x)
    return parts


def inspect(cost, label):
    # A level records a complete joint choice. Single-child prefixes are forced.
    probs = {"": 1.}
    groups = {"": list(cost)}
    excess = statistics.fmean(cost.values())-min(cost.values())
    levels, events = [], []
    for j in range(1, 6):
        new, weights = {}, {}
        for h, xs in groups.items():
            parts = split(xs, lambda x: label(x, j))
            assert new.keys().isdisjoint(parts)
            if len(parts) > 1:
                events.append(dict(level=j, prefix=h, mass=probs[h], **compare(cost, xs, parts)))
            new.update(parts)
            for key, ys in parts.items():
                weights[key] = probs[h]*len(ys)/len(xs)
        close(sum(weights.values()), 1.)
        best = sum(weights[k]*min(cost[x] for x in xs) for k, xs in new.items())
        locked = best-min(cost.values())
        remaining = sum(weights[k]*(statistics.fmean(cost[x] for x in xs)-min(cost[x] for x in xs))
                        for k, xs in new.items())
        close(locked+remaining, excess)
        assert locked+EPS >= (levels[-1]["locked"] if levels else 0.)
        levels.append(dict(groups=len(new), locked=locked, remaining=remaining))
        probs, groups = weights, new
    assert len(groups) == len(cost)
    for p in probs.values():
        close(p, 1/len(cost))
    close(levels[-1]["locked"], excess)
    close(levels[-1]["remaining"], 0.)
    return dict(levels=levels, branches=len(events), conflicts=sum(e["loss"] > 0 for e in events),
                over01=sum(e["loss"] > .1 for e in events), worst=max(events, key=lambda e: e["loss"]),
                root=events[0], conflicts_detail=[e for e in events if e["loss"] > 0])


def edits(cost):
    near = {x: [y for y in cost if len(set(x)^set(y)) <= 1] for x in cost}
    low = min(cost.values())
    result, reachable = [], dict(cost)
    for budget in range(6):
        result.append(dict(budget=budget, can_reach=sum(y-low <= EPS for y in reachable.values()),
                           gap=statistics.fmean(reachable.values())-low))
        reachable = {x: min(reachable[y] for y in near[x]) for x in cost}
    assert all(b["gap"] <= a["gap"]+EPS for a, b in zip(result, result[1:]))
    return result


def analyze(cost, nodes):
    def groups(x, j):
        return ",".join(map(str, sorted({nodes[a]//(32 >> j) for a in x})))

    def bit(x, order, j):
        return "".join("1" if a in x else "0" for a in order[:j])

    tree = inspect(cost, groups)
    roots, orders = {}, {}
    for seq in itertools.permutations(LETTERS):
        order = "".join(seq)
        r = inspect(cost, lambda x, j: bit(x, order, j))
        assert r["branches"] == len(cost)-1 and r["root"]["level"] == 1
        root = r.pop("root")
        assert root == roots.setdefault(order[0], root)
        orders[order] = r
    flat = compare(cost, cost, {x: [x] for x in cost})
    close(flat["loss"], 0.)
    direct = {a: compare(cost, [x for x in cost if a in x],
                        split([x for x in cost if a in x], lambda x: str(int("E" in x)))) for a in "ABCD"}
    worst = max(orders, key=lambda k: orders[k]["worst"]["loss"])
    return dict(cost=cost, nodes=nodes, tree=tree, roots=roots, worst_order=worst,
                worst=orders[worst]["worst"], after_including=direct,
                order_count=len(orders), conflicted_orders=sum(v["conflicts"] > 0 for v in orders.values()),
                over01_orders=sum(v["over01"] > 0 for v in orders.values()),
                locked_ranges=[[min(v["levels"][j]["locked"] for v in orders.values()),
                                max(v["levels"][j]["locked"] for v in orders.values())] for j in range(5)],
                edits=edits(cost), joint=flat)


def report():
    if not __debug__:
        raise ValueError("assertions required")
    a, b, c = [load(i) for i in HASH]
    assert b["old"][0] == a["input_sha256"]
    for i in (94, 103):
        assert c["sources"][str(i)]["digest"] == HASH[i]
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    out = dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
               sources=HASH, full={}, old9={}, fresh9={})
    nine = {"ABC", "ABCD", "ABCE", "ABD", "ABE", "ACD", "ACE", "BCD", "BCE"}
    full = {"".join(k) for j in range(1, 6) for k in itertools.combinations(LETTERS, j)}
    for group, data in (("old", a["seeds"]), ("fresh", b["data"])):
        ref = {r["seed"]: r for r in c[group]["rows"]}
        assert data.keys() == ref.keys()
        for seed, item in sorted(data.items()):
            raw = item["rows"]
            nodes = {k: v["node"] for k, v in item["sites"].items()}
            assert len(set(nodes.values())) == 5 and all(0 <= n < 32 for n in nodes.values())
            assert set(raw) == (full if group == "old" else nine)
            cost = {}
            for x, r in sorted(raw.items()):
                assert r["n"] == ref[seed]["n"]
                close(1000*r["area"]/r["n"], r["ms"])
                cost[x] = r["ms"]
            for x in nine:
                close(cost["ABC"]-cost[x], ref[seed]["gain"][x])
            if group == "old":
                out["full"][seed] = analyze(cost, nodes)
            out[group+"9"][seed] = analyze({k: v for k, v in cost.items() if k in nine}, nodes)
    assert len(out["full"]) == 4 and len(out["fresh9"]) == 8
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
