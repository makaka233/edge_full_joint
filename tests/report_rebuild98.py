"""REBUILD98. Cross-round audit of frozen local records. No simulator calls."""
import hashlib
import importlib
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

ROOT = Path("runs/results")
ROUND = (94, 95, 96, 97)
HASHES = (
    "c695f7cfcabf7c3315421837e416f31bed27d2bc296eb52a92017846e00cfd12",
    "5fabb0a5ade4a5ae2017bb637e8dae143fa809d2844dce600cceca6bd0e04345",
    "8653ac9fc05651614d0a7df979aff3d6e687597bf2682348bb551277efb4ae63",
    "d3e714fc9fd40e7a45e3cba66e579095c932009621a9b003e7ad6f4c75cdb984",
)


def read(file):
    return json.loads(file.read_bytes())


def lane(folder, seed, arm):
    return [json.loads(line)["end"] for line in (folder/f"{seed}-{arm}.jsonl").read_bytes().splitlines()]


def get_inputs():
    reports, directories, meta, refs = [], [], [], {}
    for j, checksum in zip(ROUND, HASHES):
        path = ROOT/f"REBUILD{j}"/("r2" if j == 97 else "r1")
        file = path.with_name(path.name+"-offline.json")
        assert hashlib.sha256(file.read_bytes()).hexdigest() == checksum
        saved = read(file)
        fresh = importlib.import_module(f"report_rebuild{j}").report()
        recomputed = json.loads(json.dumps(fresh, allow_nan=False))
        analyser = saved.pop("analysis_sha")
        recomputed.pop("analysis_sha")
        assert recomputed == saved
        cfg = read(path/"manifest.json")
        assert cfg["seeds"] == list(range(90000001, 90000005)) and cfg["horizon"] == 168
        assert saved["sha"] == cfg["sha"]
        refs[j] = dict(run=cfg["sha"], offline=analyser, offline_digest=checksum,
                       input_digest=saved["input_sha256"])
        directories.append(path)
        reports.append(saved["seeds"])
        meta.append(cfg["design"])
    return directories, reports, meta, refs


def paid(t):
    return t["report"]["delay"]+t["report"]["age"]


def close(x, y):
    assert math.isclose(x, y, abs_tol=1e-5, rel_tol=1e-9), (x, y)


def overlap(seed, paths, settings, lanes):
    """Match only the empty-start two-hour records, not tails or inherited states."""
    a, b, c, d = settings
    assert a["base"] == b["base"] == c["base"] == d["B"]
    assert a["start"] == b["start"] == c["start"] == d["start"]
    assert a["nodes"] == b["nodes"] == c["nodes"]
    base = np.array(a["base"], np.uint8)
    ref = lanes["B"][0]
    ids, repeats, seen = {}, [], []
    first = {}

    def add(label, m, t):
        assert m.shape == (22, 32) and t["report"]["time"] == 7200 and not t["risk"]["reason"]
        assert t["frame"] == ref["frame"] and t["arrivals"] == ref["arrivals"]
        assert all(t["audit"][k] == ref["audit"][k] for k in ("counts", "fingerprint", "marks"))
        key = m.tobytes()
        if key in ids:
            assert first[key] == t
            repeats.append([ids[key], label])
        else:
            ids[key], first[key] = label, t
        seen.append(label)

    for mask in range(1, 32):
        m = base.copy()
        m[10, a["nodes"]] = [(mask >> i) & 1 for i in range(5)]
        add(f"94/{mask:02}", m, read(paths[0]/f"{seed}-{mask:02}.json")["end"])
    for tag in b["keys"]:
        m = base.copy()
        if tag != "base":
            for v in tag.split("-"):
                m[int(v[:-1]), a["nodes"]["ABCDE".index(v[-1])]] ^= 1
        row = read(paths[1]/f"{seed}-{tag}.json")
        assert hashlib.sha256(m.tobytes()).hexdigest() == row["layout"]
        add("95/"+tag, m, row["end"])
    for tag, perm in c["perms"].items():
        row = read(paths[2]/f"{seed}-{tag}.json")
        m = base[:, perm]
        assert hashlib.sha256(m.tobytes()).hexdigest() == row["layout"]
        add("96/"+tag, m, row["end"])
    for arm, seq in lanes.items():
        add("97/"+arm, np.array(d["X" if arm == "X" else "B"], np.uint8), seq[0])
    return dict(records=len(seen), distinct=len(ids), duplicates=repeats,
                fixed=2, settled=sum(lanes[k][-1]["report"]["done"] for k in "BX"))


def paths_to_target(f, arcs, base, margin):
    """Reverse BFS and local traps, independently of the previous dynamic program."""
    dist = {a: 0 for a in f if f[a] <= base}
    pairs = [(a, b) for a, b in arcs if f[a] > f[b] and f[a]-f[b] >= margin]
    while True:
        pred = {a for a, b in pairs if b in dist and a not in dist}
        if not pred:
            break
        level = max(dist.values())+1
        dist.update({a: level for a in pred})
    return dict(reachable=len(dist)-sum(x <= base for x in f.values()),
                longest=max(dist.values(), default=None),
                traps=sorted(a for a in f if f[a] > base and not any(u == a for u, v in pairs)))


def transitions(f, arcs, base):
    valid = [(a, b) for a, b in arcs if f[a] <= base]
    misses = [(a, b) for a, b in valid if f[b] > base]
    return dict(n=len(valid), lost=len(misses), above5=sum(f[b] > 1.05*f[a] for a, b in valid),
                exposed=len({a for a, b in misses}))


def static(a, b, c):
    f = {tag: r["ms"] for tag, r in a["rows"].items()}
    assert c["row"]["costs"] == f
    base = f["ABC"]
    arcs = {"add": [], "drop": [], "move": []}
    for u, v in itertools.permutations(f, 2):
        kind = {(1, 0): "add", (0, 1): "drop", (1, 1): "move"}.get(
            (len(set(v)-set(u)), len(set(u)-set(v))))
        if kind:
            arcs[kind].append((u, v))
    result = {}
    for k, e in arcs.items():
        result[k] = transitions(f, e, base)
        original = c["row"]["transitions"][k]["good"]
        assert result[k]["lost"] == original["crossed"] and result[k]["n"] == original["n"]
        if k != "drop":
            gains = {v: base-f[v] for u, v in e if u == "ABC"}
            result[k].update(gains=gains, best=max(gains.values()), wins=sum(v > 0 for v in gains.values()))
    local = {k: r["ms"] for k, r in c["rows"].items() if k.startswith("L")}
    broad = {k: r["ms"] for k, r in c["rows"].items() if k.startswith("R")}
    local_edges = [(a, b) for a, b in itertools.permutations(local, 2)
                   if (int(a[1:]) ^ int(b[1:])).bit_count() == 1]
    assert len(local_edges) == 160 and base == local["L00"]
    result["local"] = transitions(local, local_edges, base)
    for k, costs, edges, old in [
        ("toggle", f, arcs["add"]+arcs["drop"], c["row"]["toggle"]),
        ("swap", f, arcs["move"], c["row"]["move"]),
        ("cube", local, local_edges, c["local_path"]),
    ]:
        missed = [(u, v) for u, v in edges if costs[u] > base]
        hits = [(u, v) for u, v in missed if costs[v] <= base]
        result[k+"_step"] = dict(n=len(missed), hits=len(hits),
                                 origins=len({u for u, v in hits}),
                                 descending=sum(costs[u] > costs[v] for u, v in missed))
        for label, margin in [("strict", 0), ("material", .1)]:
            check = paths_to_target(costs, edges, base, margin)
            assert check["reachable"] == old[label]["reachable"]
            result[k+"_"+label] = check
    for k, costs in [("row", f), ("L", local), ("R", broad)]:
        result[k+"_hits"] = [sum(x <= q*base for x in costs.values()) for q in (.95, 1., 1.05)]
    result["one_to_two"] = sum(f[v] < f[u] for u, v in arcs["add"] if len(u) == 1)
    result["good_add"] = sum(f[v] < f[u] for u, v in arcs["add"])
    result["bad_add"] = sum(f[v] > f[u] for u, v in arcs["add"])
    result["single_compare"] = result["move"]["best"]-result["add"]["best"]
    losses, effects = [], []
    for p in b["pairs"]:
        y, u, v, w = p["f"]
        interaction = (w-v)-(u-y)
        loss = p["f"][int(u < y)+2*int(v < y)]-min(p["f"])
        close(interaction, p["I"])
        close(loss, p["loss"])
        assert loss <= abs(interaction)+1e-8
        losses.append(loss)
        effects.append(abs(interaction))
    result["interaction"] = dict(absi=effects, loss=losses,
                                 thirds=[x["third"] for x in b["within"]["triples"]])
    return result



def temporal(d, path, seed, lanes):
    result = {}
    for t, i in (("first", 0), ("week", 83), ("end", -1)):
        if t == "end" and not all(seq[i]["report"]["done"] for seq in lanes.values()):
            result[t] = None
            continue
        n, = {seq[i]["report"]["arrived"] for seq in lanes.values()}
        if i == -1:
            assert all(seq[i]["report"]["age"] == 0 for seq in lanes.values())
        costs = {arm: 1000*paid(seq[i])/n for arm, seq in lanes.items()}
        result[t] = dict(n=n, ms=costs, best_fixed=min("BX", key=costs.get),
                         V_gain=min(costs[k] for k in "BX")-costs["V"])
    result["stop"] = {k: [seq[-1]["report"]["time"], seq[-1]["risk"]["reason"]]
                      for k, seq in lanes.items()}
    b = lanes["B"]
    for p in d["points"]:
        j = p["cut"]
        changed = lane(path, seed, f"P{j:03}")
        assert p["first"]
        for name, u, v in (("first", j, 0), ("after", j+1, 1), ("settled", -1, -1)):
            w = p[name]
            if w:
                n = b[u]["report"]["arrived"]-b[j-1]["report"]["arrived"]
                assert n == w["n"]
                gain = paid(b[u])-paid(changed[v])
                close(gain, w["gain"])
                close(1000*gain/n, w["ms"])
    return result


def pooled(points):
    n = sum(p["first"]["n"] for p in points)
    values = [p["first"]["ms"] for p in points]

    def saving(use):
        return 1000*sum(p["first"]["gain"] for p in points if use(p))/n

    return dict(points=len(points), n=n, wins=sum(x > 0 for x in values),
                median=statistics.median(values), all_X=saving(lambda p: True),
                visible=saving(lambda p: p["action"] == "X"),
                correct=sum((p["action"] == "X") == (p["first"]["gain"] > 0) for p in points),
                hindsight=saving(lambda p: p["first"]["gain"] > 0))


def report():
    paths, reports, meta, refs = get_inputs()
    results, points = {}, {}
    for seed in sorted(reports[0]):
        a, b, c, d = [r[seed] for r in reports]
        lanes = {arm: lane(paths[3], seed, arm) for arm in "BXV"}
        points[seed] = d["points"]
        results[seed] = dict(overlap=overlap(seed, paths, [m[seed] for m in meta], lanes),
                             static=static(a, b, c), temporal=temporal(d, paths[3], seed, lanes),
                             pulses=pooled(points[seed]))
    sensitivity = {skip: pooled([p for s, group in points.items() if s != skip for p in group])
                   for skip in ["none", *points]}
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                inputs=refs, seeds=results, omitted=sensitivity)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
