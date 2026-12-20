"""Offline checks only. No DLL load, simulation, generation or policy inference."""
import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
from pathlib import Path

OLD = Path("runs/results/REBUILD63/fixed")
ROOT = Path("runs/results/REBUILD90")
ENGINE = "6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f"
TARGET = 168*7200


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(z) for z in path.read_text(encoding="utf8").splitlines()]


def stats(xs):
    return [min(xs), statistics.median(xs), max(xs)]


def close(x, y, tol=1e-7):
    if not math.isclose(x, y, abs_tol=1e-5, rel_tol=tol):
        raise ValueError((x, y))


def exclusive_upper():
    # Any admissible execution, including stages which have not started.
    text = Path("simulation/native/scenario.hpp").read_text(encoding="utf8")
    def array(name, cast):
        values = re.search(r"\b"+name+r"\[.*?\] = \{(.*?)\}", text, re.S)[1]
        return [cast(v) for v in values.split(",")]
    w, inp = array("WORK", float), array("INPUT", float)
    bw = [.80*float(v) for v in re.search(r"mbps = \{([^}]+)", text)[1].split(",")]
    hops = re.findall(r"\{([-0-9,]+)\}", text.split("ROUTE[32][32][6] =")[1])[:1024]
    assert len(hops) == 1024 and len(bw) == 104
    path = max(sum(1/bw[int(h)] for h in z.split(",") if int(h) >= 0) for z in hops)
    out = []
    for start, n in zip(array("START", int), array("LEN", int)):
        cpu = sum(w[start:start+n])*1.15*1.10/(18*.85)
        # Scaling the whole message including the constant header rounds upwards.
        out.append([inp[start]/300, inp[start]*path,
                    sum(inp[start+1:start+n])*1.15*path, cpu])
    return path, out


def archive():
    manifest = json.loads((OLD/"manifest.json").read_text())
    assert manifest["engine"] == ENGINE and manifest["periods"] == 168
    assert manifest["commit"] == "68facab86b0e1131881f58d1cbfdd10fa29f13a0"
    path, upper = exclusive_upper()
    groups = {}
    inputs, same, pairs, seen, err = {}, {}, [], 0, 0.
    for seed, label in itertools.product(manifest["seeds"], manifest["controls"]):
        key = f"{seed}-{label}"
        fn = OLD/(key+".jsonl")
        inputs[key] = sha(fn)
        data = rows(fn)
        prev = 0.
        for j, r in enumerate(data, 1):
            a = r["risk"]
            assert r["tick"] == j and r["layout"] == label
            assert r["arrived"] == r["marks"] == sum(r["counts"]) == r["completed"]+r["pending"]
            assert a["time"] == r["time"] and a["pending"] == r["pending"]
            close(sum(r["parts"]), r["delay"])
            close(sum(r["service_delay"]), r["delay"])
            close(r["age"]+r["delay"], r["area"])
            close(a["area"], r["area"])
            close(r["area"]-prev, r["delta"])
            assert r["area"] >= prev
            err = max(err, abs(a["area"]-r["area"]))
            prev = r["area"]
            if j != len(data):
                assert not a["reason"] and not r["done"] and r["time"] == 7200*j
            if j <= 168:
                assert r["time"] <= j*7200
                if j > 1:
                    assert r["frame"] == data[j-2]["exogenous"]
            if j <= 168 and r["time"] == j*7200:
                sig = [r[k] for k in ("sources", "counts", "marks", "fingerprint", "frame", "exogenous")]
                assert same.setdefault((seed,j), sig) == sig
                seen += 1
        r = data[-1]
        reason, done = r["risk"]["reason"], r["done"]
        assert bool(reason) != done
        if done:
            assert r["time"] >= TARGET and r["pending"] == 0 and r["arrived"] == data[167]["arrived"]
        else:
            if reason & 1:
                close(r["area"], 4436208000.)
            if reason & 2:
                close(r["risk"]["high"], 3600.)
        n = r["arrived"]
        bounds = [sum(x*y for x,y in zip(r["counts"],col)) for col in zip(*upper)]
        area = r["area"]
        # For censored paths the upper budget even includes all unfinished work.
        min_share = max(0., 1-sum(bounds)/area)
        parts = [v/area for v in r["parts"]]
        boundaries = [x for x in data if x["time"] == 7200*x["tick"] and x["tick"] <= 168]
        groups[key] = dict(seed=seed, tick=r["tick"], done=done, reason=reason,
                           time=r["time"], n=n, area=area, age=r["age"], pending=r["pending"],
                           observed_parts=r["parts"], parts_frac=parts, min_contention=min_share,
                           prefix_ms=[1000*x["area"]/x["arrived"] for x in data[:3]],
                           ms=1000*area/n if done else None, peak=r["peak"],
                           tail_area=area-data[167]["area"] if done else None,
                           tail_time=r["time"]-TARGET if done else None,
                           epochs=len(boundaries), small_age=sum(x["age"]<7200 for x in boundaries),
                           peak_mean_age=max(x["age"]/max(x["pending"],1) for x in boundaries))
    all_rows = list(groups.values())
    assert len(all_rows) == 32
    for (i,a),(j,b) in itertools.combinations(groups.items(),2):
        if a["seed"]!=b["seed"] or not (a["done"] and b["done"]):
            continue
        assert a["n"] == b["n"]
        delta = [(v-u)*1000/a["n"] for u,v in zip(a["observed_parts"],b["observed_parts"])]
        close(delta[0], 0.)
        close(sum(delta), b["ms"]-a["ms"])
        pairs.append(dict(pair=[i,j], delta_ms=delta, total=b["ms"]-a["ms"],
                          both_subsecond=max(a["ms"],b["ms"])<1000,
                          oppose=delta[3]*(delta[1]+delta[2])<0,
                          reverse=(b["ms"]-a["ms"])*(b["prefix_ms"][2]-a["prefix_ms"][2])<0))
    quick = [x for x in all_rows if x["done"] and x["ms"]<1000]
    severe = [x for x in all_rows if x not in quick]
    def details(seq):
        return dict(count=len(seq), first6h_ms=stats([x["prefix_ms"][2] for x in seq]),
                    epochs=sum(x["epochs"] for x in seq), small_age=sum(x["small_age"] for x in seq),
                    peak=stats([x["peak"] for x in seq]),
                    min_contention=stats([x["min_contention"] for x in seq]))
    def comparisons(seq):
        return dict(n=len(seq), flips=sum(x["reverse"] for x in seq),
                    flips_over5=sum(x["reverse"] and abs(x["total"])>5 for x in seq),
                    oppose=sum(x["oppose"] for x in seq),
                    oppose_over1=sum(x["oppose"] and min(abs(x["delta_ms"][3]),
                                      abs(sum(x["delta_ms"][1:3])))>1 for x in seq))
    return dict(commit=manifest["commit"], digests=inputs, max_path=path, upper=upper,
                complete_pairs=comparisons(pairs),
                subsecond_pairs=comparisons([x for x in pairs if x["both_subsecond"]]),
                stopped=details([x for x in all_rows if not x["done"]]),
                digest_set=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
                max_area_residual=err, common_checks=seen-len(same), results=groups, pairs=pairs,
                subsecond=details(quick), other=details(severe))


def early_certificate(start, first, node):
    # Only observations available at t=7200 and the speed ceiling, no future data.
    c = first["frame"][node]
    q, f = [first["residual"][node+k]*c for k in (0, 32)]
    # The two allowed CPU ranges [15.3,20.7] and [22.95,31.05] are disjoint.
    ceiling = 1.15*(18 if start["frame"][node]<22 else 27)
    maxwork = max(start["frame"][122], start["frame"][131])
    # The first two 900 s bins enclose the expiring part at 1600 s.
    oldest = sum(first["occupancy"][-512:])*900
    old_high = first["risk"]["high"]
    lower = max(0., (q+f-ceiling*1600)/maxwork)
    high = max(0., old_high-oldest/73350) + (1600 if lower >= 73350 else 0)
    return dict(queued=q, inflight=f, cap_ceiling=ceiling, old_high=old_high, area1800=oldest,
                maxwork=maxwork, pending_lb1600=lower, high_lb1600=high,
                forced_risk=high>=3600, min_clear=(q+f)/ceiling)


def current(run):
    end = json.loads((run/"end.json").read_text())
    meta = json.loads((run/"manifest.json").read_text())
    assert meta["sha"] == end["sha"] and meta["engine"] == ENGINE and meta["horizon"] == 168
    assert all(sha(run/k)==v for k,v in end["files"].items())
    assert meta["seeds"] == list(range(90000001,90000005))
    assert meta["schedule"] == dict(base="BBB", plus="PPP", stress="SSS", repeat="B", **{"return":"SBB"})
    out, count = {}, 0
    total = [0.]*6
    for seed in meta["seeds"]:
        arms = {}
        for key, plan in meta["schedule"].items():
            head, start, *ticks = rows(run/f"{seed}-{key}.jsonl")
            assert head["sha"] == meta["sha"] and head["seed"] == seed and head["arm"] == key
            assert "".join(x["map"] for x in ticks) == plan[:len(ticks)]
            assert len(ticks)==len(plan) or ticks[-1]["risk"]["reason"]
            assert not any(x["risk"]["reason"] for x in ticks[:-1])
            for j,r in enumerate(ticks,1):
                assert r["report"]["arrived"] == sum(r["audit"]["counts"]) == r["audit"]["marks"]
                if not r["risk"]["reason"]:
                    assert r["report"]["time"] == 7200*j
                    prev = start if j==1 else ticks[j-2]
                    close(900*sum(r["occupancy"]), r["risk"]["area"]-prev["risk"]["area"])
                    close(900*sum(r["arrivals"]), r["report"]["arrived"]-prev["report"]["arrived"])
                close(sum(r["parts"]),r["report"]["delay"])
                close(sum(r["audit"]["delay"]),r["report"]["delay"])
                close(r["report"]["delay"]+r["report"]["age"],r["risk"]["area"])
                assert r["report"]["arrived"]-r["report"]["completed"]==r["risk"]["pending"]
            count += len(ticks)
            if arms:
                assert initial == start and header["maps"] == head["maps"]
            else:
                initial, header = start, head
            arms[key] = ticks
        assert arms["base"][:1] == arms["repeat"] and arms["stress"][:1] == arms["return"][:1]
        assert not initial["report"]["arrived"]
        v, h = header["extra"], header["forced"]
        x, p, s = [header["maps"][k] for k in "BPS"]
        assert [(j,n) for j in range(22) for n in range(32) if x[j][n]!=p[j][n]] == [(10,v)]
        assert [j for j in range(22) if p[j][v]] == [10]
        assert [j for j in range(22) if s[j][h]] == [10,19]
        assert sum(s[10])==sum(s[19])==1
        for a,b in itertools.combinations(arms.values(),2):
            for aa,bb in zip(a,b):
                if aa["report"]["time"]==bb["report"]["time"]:
                    for k in ("fingerprint","counts","marks"):
                        assert aa["audit"][k] == bb["audit"][k]
                    assert aa.get("frame")==bb.get("frame")
        base, plus = arms["base"], arms["plus"]
        assert len(base)==len(plus)==3 and all(not r["risk"]["reason"] for r in base+plus)
        w = initial["frame"]
        added = plus[0]
        service = added["busy"][v]*w[v]
        remaining = sum(added["residual"][v+k] for k in (0,32))*added["frame"][v]
        assignments = (service+remaining)/w[122]
        close(assignments, round(assignments),1e-9)
        assert 0 <= round(assignments) <= added["audit"]["counts"][3]
        a,b = base[-1],plus[-1]
        # For any subset of services, its unpaid age allocation is in [0, total age].
        by_service = [v-u for u,v in zip(a["audit"]["delay"], b["audit"]["delay"])]
        assert len(by_service)==8
        def bounds(d):
            return [d-a["report"]["age"], d+b["report"]["age"]]
        n = a["report"]["arrived"]
        cpu = sum(b["busy"][:32])-sum(a["busy"][:32])
        link = sum(b["busy"][32:])-sum(a["busy"][32:])
        j0,j1 = a["risk"]["area"],b["risk"]["area"]
        extra = j1-j0-cpu-link
        total = [a+b for a,b in zip(total,[n,j0,j1,cpu,link,extra])]
        def window(t):
            return dict(area=t["risk"]["area"], time=t["risk"]["time"], age=t["report"]["age"],
                        pending=t["report"]["pending"], reason=t["risk"]["reason"])
        delta = [b["risk"]["area"]-a["risk"]["area"] for a,b in zip(base,plus)]
        record = dict(nodes=[v,h], counts=[sum(map(sum,m)) for m in (x,p,s)],
                      service_area_delta_bounds=[bounds(d) for d in by_service],
                      non_s4_area_delta_bounds=bounds(sum(by_service)-by_service[3]),
                      arrivals=n, base_s=window(a), plus_s=window(b),
                      per_step_area_delta=[z-y for y,z in zip([0]+delta,delta)],
                      work=[service,remaining,w[122]], dispatch=round(assignments),
                      s4=added["audit"]["counts"][3], ms=[x*1000/n for x in (j0,j1,cpu,link,extra,j1-j0)],
                      regular=[window(i) for i in base+plus])
        first = arms["stress"][0]
        demand = sum(first["audit"]["counts"][j]*w[112+k] for j,k in [(3,10),(6,19)])
        budget = w[h]*first["report"]["time"]
        lower = max(0.,(demand-budget)/max(w[122],w[131]))
        assert lower<=first["report"]["pending"]+1e-5
        record["stress"] = dict(first=window(first), demand=demand, budget=budget, ratio=demand/budget,
                                lower=lower, busy=first["busy"][h], keep=window(arms["stress"][-1]),
                                revert=window(arms["return"][-1]))
        if not first["risk"]["reason"]:
            record["certificate"] = early_certificate(initial,first,h)
        out[seed] = record
    assert count==end["calls"]<=52
    return dict(manifest=meta, run_summary=end, end_digest=sha(run/"end.json"), per_seed=out, totals=total,
                pooled_ms=[1000*z/total[0] for z in total[1:]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="r1")
    parser.add_argument("--archive", action="store_true", help="also audit local REBUILD63 capacity records")
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch(r"[a-z0-9_-]+",args.run):
        raise ValueError("enable assertions and use a simple run name")
    assert sha(Path("tests/fixtures/rebuild62/engine.dll")) == ENGINE
    output = {"experiment":current(ROOT/args.run)}
    if args.archive:
        output["archive"] = archive()
    print(json.dumps(output, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
