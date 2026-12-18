"""Offline only. Retain unfinished paths and exclude them from settled means."""
import json
import sys

import numpy as np

from verify_rebuild51 import (DLL, DYNAMIC, FIXED, HORIZON, ROOT, SEEDS, STRESS,
                              digest, path, read, replay_plan)

KEYS = (*FIXED, DYNAMIC, STRESS)
FOLDER = ROOT/"paired-r1"


def history(file):
    if not file.exists():
        return []
    data = file.read_bytes()
    # The time limit may interrupt a write. Only newline-committed rows count.
    return [json.loads(line) for line in data.split(b"\n")[:-1]]


def check(rows, peer, plan):
    last = rows[-1]
    for i, r in enumerate(rows):
        assert r["tick"] == i+1 and r["layout"] == plan[min(i, HORIZON-1)]
        assert not r["done"] or (i+1 >= HORIZON and r is last)
        assert r["time"] == (i+1)*7200 or (r["done"] and i*7200 < r["time"] < (i+1)*7200)
        assert r["marks"] == r["arrived"] == sum(r["counts"]) == r["completed"]+r["pending"]
        assert r["resource"][0] < 1e-4 and r["resource"][1] < 1e-8
        assert r["resource"][4] == min(i+2, HORIZON)
        ref = peer[min(i, HORIZON-1)]
        assert all(r[k] == ref[k] for k in ("fingerprint", "sources", "counts", "frame_sha"))
        if i:
            previous = rows[i-1]
            assert r["delay"]+r["age"] >= previous["delay"]+previous["age"]
            assert (r["arrived"] > previous["arrived"]) == (i < HORIZON)
    np.testing.assert_allclose([sum(last["parts"]), sum(last["service_delay"])],
                               last["delay"], rtol=1e-8)
    if last["done"]:
        assert last["pending"] == last["age"] == 0
        assert last["time"] >= HORIZON*7200


def summarize(rows):
    if not rows:
        return dict(status="no_boundary", scored=0)
    end = rows[-1]
    scored = min(HORIZON, len(rows))
    cutoff = rows[scored-1]
    result = dict(status="settled" if end["done"] else "incomplete",
                  scored=scored, tails=len(rows)-scored, arrivals=end["arrived"],
                  completions=end["completed"], pending=end["pending"], peak=end["peak"],
                  pending_at_last_score=cutoff["pending"], area_s=end["delay"]+end["age"],
                  recorded_wall_s=sum(r["wall"] for r in rows),
                  work_error=max(r["resource"][0] for r in rows),
                  rate_error=max(r["resource"][1] for r in rows))
    if end["done"]:
        result.update(ms=end["delay"]*1000/end["arrived"], parts_s=end["parts"],
                      tail_s=end["time"]-HORIZON*7200,
                      throughput_at_cutoff=cutoff["completed"]/(HORIZON*7200),
                      switches=sum(r["layout"] != p["layout"] for p, r in zip(rows, rows[1:])))
    return result


def pooled(rows):
    if not rows:
        return None
    assert all(r["status"] == "settled" for r in rows)
    n = sum(r["arrivals"] for r in rows)
    ms = 1000*sum(r["area_s"] for r in rows)/n
    return dict(paths=len(rows), arrivals=n, ms=ms, below_one_s=sum(r["ms"] < 1000 for r in rows),
                components_ms=(np.sum([r["parts_s"] for r in rows], axis=0)*1000/n).tolist(),
                arrivals_s=n/(HORIZON*7200*len(rows)),
                completed_s_at_cutoff=float(np.mean([r["throughput_at_cutoff"] for r in rows])),
                peak=max(r["peak"] for r in rows), max_tail_s=max(r["tail_s"] for r in rows))


def analyze():
    manifest = read(FOLDER/"manifest.json")
    assert tuple(manifest["seeds"]) == SEEDS and digest(DLL) == manifest["dll"]
    assert len(manifest["hashes"]) == len(SEEDS)*(len(FIXED)+1)
    for name, value in manifest["hashes"].items():
        assert digest(FOLDER/name) == value
    pairs, results, timing = {}, {}, []
    for seed in SEEDS:
        group = results[seed] = {}
        peer = history(path(seed, FIXED[0]))
        for k in KEYS:
            f = path(seed, k)
            rows = peer if k == FIXED[0] else history(f)
            if rows:
                plan = replay_plan(seed) if k == DYNAMIC else [k]*HORIZON
                if k == DYNAMIC:
                    assert plan == read(f.with_suffix(".plan.json"))
                check(rows, peer, plan)
                if k != STRESS:
                    timing.extend(r["wall"] for r in rows[:HORIZON])
            group[k] = summarize(rows)
            if not f.exists():
                group[k]["status"] = "not_started"
        if all("ms" in group[k] for k in (*FIXED, DYNAMIC)):
            best = min(FIXED, key=lambda k: group[k]["ms"])
            ms = group[best]["ms"]
            dynamic = group[DYNAMIC]
            pairs[seed] = dict(best=best, fixed_ms=ms, dynamic_ms=dynamic["ms"],
                               gain_pct=100*(1-dynamic["ms"]/ms), switches=dynamic["switches"],
                               worst_fixed_ms=max(group[k]["ms"] for k in FIXED))
    summary = {}
    if pairs:
        fixed = pooled([results[s][p["best"]] for s, p in pairs.items()])
        dynamic = pooled([results[s][DYNAMIC] for s in pairs])
        gains = [p["gain_pct"] for p in pairs.values()]
        summary = dict(best=fixed, dynamic=dynamic, gain_pct=100*(1-dynamic["ms"]/fixed["ms"]),
                       positive=sum(g > 1e-8 for g in gains), over_5=sum(g > 5 for g in gains),
                       median_gain_pct=float(np.median(gains)),
                       fixed_on_pairs={k: pooled([results[s][k] for s in pairs]) for k in FIXED})
        common = min(FIXED, key=lambda k: summary["fixed_on_pairs"][k]["ms"])
        common_ms = summary["fixed_on_pairs"][common]["ms"]
        summary.update(common_fixed=common, common_ms=common_ms,
                       common_gain_pct=100*(1-dynamic["ms"]/common_ms))
    all_rows = [r for g in results.values() for r in g.values()]
    completed = [r for r in all_rows if "ms" in r]
    active = [r for r in all_rows if r["scored"]]
    return dict(commit=manifest["commit"], paired=summary, pairs=pairs, paths=results,
                scored=sum(r["scored"] for r in all_rows),
                tails=sum(r.get("tails", 0) for r in all_rows),
                statuses={status: sum(r["status"] == status for r in all_rows)
                          for status in ("settled", "incomplete", "no_boundary", "not_started")},
                settled=len(completed), settled_requests=sum(r["arrivals"] for r in completed),
                settled_subsecond=sum(r["ms"] < 1000 for r in completed),
                max_work_error=max((r["work_error"] for r in active), default=None),
                max_rate_error=max((r["rate_error"] for r in active), default=None),
                main_slowest_step_s=max(timing, default=None),
                main_slow_steps=sum(t > 60 for t in timing),
                main_slow_time_share=sum(t for t in timing if t > 60)/sum(timing) if timing else None,
                main_step_p50_p95_s=np.percentile(timing, [50, 95]).tolist() if timing else None,
                groups={k: pooled([g[k] for g in results.values() if "ms" in g[k]]) for k in KEYS})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    result = analyze()
    if sys.argv[1:] == ["--final"]:
        result["run"] = read(ROOT/"status.json")
        assert result["scored"] <= 8064
        (ROOT/"analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False), "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "paths"}, indent=2))
