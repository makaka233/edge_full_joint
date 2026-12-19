"""Read-only checks from the REBUILD62 transfer archive and REBUILD63 controls."""
from collections import Counter
import json
from zipfile import ZipFile

import numpy as np

import accept_rebuild63 as trial
from agents.deployment.global_mask import END, GlobalMask
from training.environment import Environment, read_catalog

ARCHIVE = trial.ROOT.parent/"REBUILD62"/"REBUILD62-analysis.zip"
SHA = "c2cf3a2d9cccd15a10abfa0194db83b063e00ebeb12d39ac9e1a381748b64a50"


def stages(cat):
    p = np.flatnonzero((cat.stages[:,1] == 0) & (cat.stages[:,2] == 3))
    v = np.flatnonzero(cat.stages[:,1]+1 == cat.stages[:,2])
    assert (len(p),len(v)) == (6,8)
    return p, v-1, v


def audit_space(manifest):
    # No env.step or policy sampling. Validate each existing control in row-major order.
    dll, layouts = trial.prepare()
    groups = stages(read_catalog(dll))
    for seed, mapping in layouts.items():
        with Environment(dll, seed, trial.HORIZON, occupancy=True) as env:
            mask = GlobalMask(read_catalog(dll), env.resources())
            for key, x in mapping.items():
                assert trial.fingerprint(x) == manifest["layout_sha"][str(seed)][key]
                states, _, _ = mask.unpack(np.flatnonzero(x).tolist()+[END])
                assert np.array_equal(x, states[-1])
                assert [x[g].sum() for g in groups] == [36,16,31]
    return groups


def actions(z, name, groups, begin=1, end=168):
    data = [r for r in map(json.loads,z.open(name+"/slots.jsonl")) if begin <= r["block"] <= end]
    rows = [r for r in data if "slot" in r]
    placements = {r["block"]: np.array(r["placement_counts"]) for r in data if "placement_counts" in r}
    assert set(placements) == {s["block"] for s in rows}
    for block, m in placements.items():
        assert m.shape == (22,32) and m.sum() == sum(r["replicas"] for r in rows if r["block"] == block)
    counts = sum(placements.values())
    print(name, begin, end, "graphs",len(rows),"P I V total",
          [round(counts[g].sum()/len(rows),5) for g in groups],round(counts.sum()/len(rows),5))
    return rows


def review():
    assert __debug__ and trial.digest(ARCHIVE) == SHA
    trial.system.RUN = trial.RUN
    manifest = trial.read(trial.RUN/"manifest.json")
    results = trial.summarize()
    assert {str(k):v for k,v in results.items()} == trial.read(trial.RUN/"summary.json")
    groups = audit_space(manifest)
    print("Masks checked:", len(trial.SEEDS)*len(trial.FIXED))
    totals = {}
    counts = Counter()
    for paths in results.values():
        for r in paths.values():
            counts[r["outcome"]] += 1
            counts["below_1s"] += int(r.get("delay_ms", np.inf) < 1000)
            counts["scored"] += min(trial.HORIZON, r.get("calls", 0))
            counts["tails"] += max(0, r.get("calls", 0)-trial.HORIZON)
            if r["outcome"] == "risk":
                counts[f"risk_{r['risk']['reason']}"] += 1
    print("fixed",counts)
    assert counts["scored"] <= 5376
    for key in trial.FIXED:
        paths = [results[s][key] for s in trial.SEEDS]
        good = [r for r in paths if r["outcome"] == "settled"]
        pooled = None
        if len(good) == len(paths):
            pooled = sum(r["arrived"]*r["delay_ms"] for r in good)/sum(r["arrived"] for r in good)
        print(key, Counter(r["outcome"] for r in paths), "below 1s",
              sum(r["delay_ms"] < 1000 for r in good), "pooled_ms", pooled)
    for seed, paths in results.items():
        n = {r["arrived"] for r in paths.values() if r["outcome"] == "settled"}
        if n:
            assert len(n) == 1
            totals[seed] = n.pop()
        print(seed, [round(r["delay_ms"],3) if "delay_ms" in r else r["outcome"] for r in paths.values()])

    with ZipFile(ARCHIVE) as z:
        origin = json.loads(z.read("manifest.json"))
        assert (origin["source_commit"],origin["engine"],origin["config_sha"]) == (
            manifest["reference"],manifest["engine"],manifest["config"])
        train = actions(z,"train",groups)
        assert len(train) == 5376 and all(r["update_recorded"] for r in train)
        for first in range(1,169,42):
            actions(z,"train",groups,first,first+41)
        print("train starts", len(set(s["seed"] for s in train)), "failures",sum(s["failed"] for s in train))
        for horizon in (1,4,12,24,48,84,168):
            print("reached end of",horizon,sum(r["period"]==horizon and not r["failed"] for r in train))

        for version in origin["config"]["versions"]:
            name = f"eval-{version}"
            rows = actions(z,name,groups)
            finals = json.loads(z.read(name+"/results.json"))
            assert [r["seed"] for r in finals] == list(trial.SEEDS)
            comparable = set()
            bounds = []
            incurred = []
            budget_crossing = []
            for final in finals:
                seed = final["seed"]
                agent = [s for s in rows if s["seed"] == seed]
                assert agent[-1]["report"] == final["report"] and final["missing"]
                for key in trial.FIXED:
                    for a,b in zip(agent,trial.system.rows(seed,key)):
                        if a["report"]["time"] == b["time"]:
                            assert a["report"]["arrived"] == b["arrived"] and a["counts"] == b["counts"]
                            comparable.add((seed,a["period"]))
                if seed in totals:
                    # At cutoff this much time is already incurred. No missing latency is imputed.
                    r = final["report"]
                    incurred.append(r["delay"]+r["age"])
                    bounds.append(incurred[-1]/totals[seed])
                    budget_crossing.append(next((a["period"] for a in agent
                                                 if a["risk"]["area"] >= totals[seed]),None))
            print(name,"matched boundaries",len(comparable),"full agent periods",
                  sum(not s["failed"] for s in rows),"irreversible cost / known arrivals (s)",bounds)
            if len(totals) == len(trial.SEEDS):
                print("pooled lower bound (s)",sum(incurred)/sum(totals.values()),
                      "first observed above 1s budget",budget_crossing)


if __name__ == "__main__":
    review()
