"""Audit REBUILD97 logs without loading or stepping the simulator."""
import argparse
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np
import report_rebuild90 as src

FIRST = Path("runs/results/REBUILD97/r1")
ROOT = FIRST.parent/"r2"
INITIAL = "1543f1ca3f5fcc3735298b03cc1e1334cdfa3789"
SHA = "82089d25e8427c1d45cd15aea88a8f88e63740f3"
CUTS = (1, 12, 36, 60, 84, 108, 132, 156, 166, 167)


def stopped(t):
    return t["report"]["done"] or t["risk"]["reason"] != 0


def arrival_id(t):
    a = t["audit"]
    return a["fingerprint"], a["marks"], a["counts"]


def area(t):
    return t["risk"]["area"]


def count(t):
    return t["report"]["arrived"]


def cost(t):
    return 1000*area(t)/count(t)


def choice(t, pair, last):
    # Independently reconstruct observables, including the AP-major history order.
    n = [round(900*math.fsum(t["arrivals"][j::8])) for j in (3, 6)]
    f = t["frame"]
    work = [n[0]*sum(f[120:123]), n[1]*sum(f[129:132])]
    if work[0] == work[1] or f[pair[0]] == f[pair[1]]:
        return last
    return "B" if (work[0] > work[1]) == (f[pair[0]] > f[pair[1]]) else "X"


def audit(t, before, step):
    u, r, a = t["report"], t["risk"], t["audit"]
    assert 0 <= before["report"]["time"] <= r["time"] == u["time"] <= step*7200
    assert u["pending"] == r["pending"] == u["arrived"]-u["completed"]
    assert sum(a["counts"]) == a["marks"] == u["arrived"]
    assert count(t) >= count(before) and area(t) >= area(before)
    src.close(sum(t["parts"]), u["delay"])
    src.close(sum(a["delay"]), u["delay"])
    src.close(u["age"]+u["delay"], area(t))
    if r["reason"]:
        assert not u["done"]
        return
    if u["done"]:
        assert step >= 168 and u["pending"] == u["age"] == 0
    if step > 168:
        assert arrival_id(t) == arrival_id(before)
    else:
        assert r["time"] == step*7200
        if not u["done"]:
            bins = np.array(t["arrivals"]).reshape(8, 32, 8)
            arrival = np.rint(bins.sum((0, 1))*900).astype(int)
            np.testing.assert_array_equal(arrival, np.subtract(a["counts"], before["audit"]["counts"]))
            np.testing.assert_allclose(900*sum(t["occupancy"]), area(t)-area(before),
                                       rtol=1e-7, atol=.001)


def summary(rows):
    t = rows[-1]["end"]
    u = t["report"]
    seq = "".join(row["action"] for row in rows[:168])
    status = "settled" if u["done"] else "risk" if t["risk"]["reason"] else "budget"
    return dict(status=status, reason=t["risk"]["reason"], n=count(t), completed=u["completed"],
                pending=u["pending"], age=u["age"], peak=t["peak"], time=u["time"],
                J=area(t), delay=u["delay"], ms=1000*u["delay"]/count(t) if u["done"] else None,
                seq=seq, switches=sum(a != b for a, b in zip(seq, seq[1:])),
                paid_per_arrival=cost(t), at168=rows[167]["end"]["report"] if len(rows) >= 168 else None)


def fixed_comparison(start, arms):
    """Same-time descriptive series only. No mixing as counterfactual trajectories."""
    last = {key: start for key in arms}
    periods = []
    for j in range(min(168, *(len(v) for v in arms.values()))):
        rows = {key: v[j] for key, v in arms.items()}
        if any(r["end"]["risk"]["reason"] for r in rows.values()):
            break
        n = count(rows["B"]["end"])-count(last["B"])
        delta = {k: area(r["end"])-area(last[k]) for k, r in rows.items()}
        diff = delta["B"]-delta["X"]
        act = rows["V"]["action"]
        periods.append(dict(j=j+1, n=n, area=delta, diff=1000*diff/n, action=act,
                            B_pending=rows["B"]["end"]["report"]["pending"],
                            X_pending=rows["X"]["end"]["report"]["pending"],
                            V_pending=rows["V"]["end"]["report"]["pending"],
                            best="B" if diff < 0 else "X" if diff > 0 else "=",
                            history_gap=1000*(delta[act]-delta["V"])/n))
        last = {k: r["end"] for k, r in rows.items()}
    if not periods:
        return dict(periods=[])
    n = sum(v["n"] for v in periods)
    scores = {k: 1000*sum(v["area"][k] for v in periods)/n for k in arms}
    low = 1000*sum(min(v["area"]["B"], v["area"]["X"]) for v in periods)/n
    selected = 1000*sum(v["area"][v["action"]] for v in periods)/n
    tail = None
    net = None
    if all(seq[-1]["end"]["report"]["done"] for seq in arms.values()):
        assert len(periods) == 168
        terminal = {k: 1000*v[-1]["end"]["report"]["delay"]/n for k, v in arms.items()}
        tail = {k: terminal[k]-scores[k] for k in "BXV"}
        net = min(terminal["B"], terminal["X"])-terminal["V"]
        tail_term = min(terminal["B"], terminal["X"])-min(scores["B"], scores["X"])-tail["V"]
        src.close(net, min(scores["B"], scores["X"])-low-(selected-low)+selected-scores["V"]+tail_term)
    return dict(periods=periods, n=n, scores=scores, X_lower=sum(v["diff"] > 0 for v in periods),
                changes=sum(a["best"] != b["best"] for a, b in zip(periods, periods[1:])),
                selected=selected, selection_loss=selected-low, history_term=selected-scores["V"],
                tail=tail, net=net, matches=sum(v["action"] == v["best"] for v in periods),
                apparent_min=low, apparent_gap=min(scores["B"], scores["X"])-low,
                largest_history_gap=max(abs(v["history_gap"]) for v in periods))


def window(start, hold, pulse):
    b, x = hold["end"], pulse["end"]
    if b["risk"]["reason"] or x["risk"]["reason"]:
        return None
    terminal = b["report"]["done"] and x["report"]["done"]
    if not terminal and b["report"]["time"] != x["report"]["time"]:
        return None
    assert arrival_id(b) == arrival_id(x)
    n = count(b)-count(start)
    assert n > 0
    return dict(n=n, hold_area=area(b)-area(start), pulse_area=area(x)-area(start),
                gain=area(b)-area(x), ms=1000*(area(b)-area(x))/n,
                hold_pending=b["report"]["pending"], pulse_pending=x["report"]["pending"],
                terminal=terminal)


def contrast(j, old, anchor, changed, pair):
    t = old[j-1]["end"]
    assert anchor[0]["end"] == old[j]["end"]
    first = window(t, old[j], changed[0])
    after = None
    if j <= 166 and len(old) >= j+2 and len(changed) >= 2:
        after = window(t, old[j+1], changed[1])
    settled = None
    if j >= 166 and all(v[-1]["end"]["report"]["done"] for v in [old, changed]):
        settled = window(t, old[-1], changed[-1])
        settled["full_ms"] = 1000*settled["gain"]/count(old[-1]["end"])
    pending = t["report"]["pending"]
    result = dict(cut=j, pending=pending, age=t["report"]["age"], high=t["risk"]["high"],
                  action=choice(t, pair, "B"), first=first, after=after, settled=settled,
                  hold_risk=anchor[-1]["end"]["risk"]["reason"],
                  pulse_risk=changed[-1]["end"]["risk"]["reason"])
    if first and after:
        result["spill_ms"] = 1000*(after["gain"]-first["gain"])/first["n"]
        later = [old[j+1]["end"], changed[1]["end"]]
        if all("occupancy" in r for r in later):
            assert later[0]["arrivals"] == later[1]["arrivals"]
            n = np.array(later[0]["arrivals"]).reshape(8, 32, 8)[::-1].sum((1, 2))*900
            occ = np.array([r["occupancy"] for r in later]).reshape(2, 8, 32, 8)[:, ::-1].sum(2)
            diff = (occ[0]-occ[1])*900000
            src.close(float(diff.sum()/first["n"]), result["spill_ms"])
            result.update(later_ms=float(diff.sum()/n.sum()),
                          later_services=(diff.sum(0)/n.sum()).tolist(),
                          later_by_bin=(diff.sum(1)/n).tolist(),
                          later_average_pending=occ.sum(2).tolist())
    if first:
        b, p = old[j]["end"], changed[0]["end"]
        busy = (np.array(b["busy"])-p["busy"])*1000/first["n"]
        result.update(cpu=float(busy[:32].sum()), wire=float(busy[32:].sum()),
                      extra=first["ms"]-float(busy.sum()))
        if "occupancy" in b and "occupancy" in p:
            services = (np.array(b["occupancy"])-p["occupancy"]).reshape(8, 32, 8)
            services = services.sum((0, 1))*900000/first["n"]
            src.close(float(services.sum()), first["ms"])
            result["service"] = services.tolist()
        result["cpu_pair"] = [t["frame"][i] for i in pair]
        result["previous_counts"] = [round(900*sum(t["arrivals"][s::8])) for s in (3, 6)]
        result["work"] = [sum(t["frame"][112+i:115+i]) for i in (8, 17)]
    return result


def aggregate(points, name):
    pairs = [v for v in points if v[name]]
    if not pairs:
        return dict(k=0)
    n = sum(v[name]["n"] for v in pairs)
    values = [v[name]["ms"] for v in pairs]
    def pooled(test):
        return 1000*sum(v[name]["gain"] for v in pairs if test(v))/n
    return dict(k=len(pairs), n=n, positive=sum(x > 0 for x in values),
                over01=sum(abs(x) > .1 for x in values), over1=sum(abs(x) > 1 for x in values),
                switches=sum(v["action"] == "X" for v in pairs),
                correct=sum((v["action"] == "X") == (v[name]["gain"] > 0)
                            or v[name]["gain"] == 0 for v in pairs),
                always=pooled(lambda v: True), visible=pooled(lambda v: v["action"] == "X"),
                hindsight=pooled(lambda v: v[name]["gain"] > 0),
                span=[min(values), statistics.median(values), max(values)])


def stress(arms):
    """Post-hoc inspection of the onset of the fourth scene's risk, common periods only."""
    rows = []
    for j in range(97, 100):
        for arm, lane in arms.items():
            rec = lane[j-1]
            t, prev = rec["end"], lane[j-2]["end"]
            assert not stopped(t)
            n = count(t)-count(prev)
            seconds = t["busy"][33]-prev["busy"][33]
            src.close(seconds+prev["busy"][33], t["busy"][33])
            rem = t["residual"][65]
            arrivals = np.array(t["arrivals"]).reshape(8, 32, 8)[::-1]
            occ = np.array(t["occupancy"]).reshape(8, 32, 8)[::-1]
            by_service = occ.sum((0, 1))*900000/n
            ms = (area(t)-area(prev))*1000/n
            src.close(float(sum(by_service)), ms)
            rows.append(dict(j=j, arm=arm, action=rec["action"], n=n, ms=ms,
                             pending=t["report"]["pending"], left=rem, busy=seconds,
                             ratio=(seconds+rem-prev["residual"][65])/7200,
                             s1=round(float(arrivals[:, :, 0].sum()*900)), s1_ms=by_service[0],
                             occupancy=occ.sum((1, 2)).tolist()))
    return rows


def check_seed(seed, cfg, costs, ledger, calls, prior, seen):
    m, x = (np.array(cfg[k]) for k in ["B", "X"])
    quota = np.array(cfg["start"]["frame"][32:96]).reshape(2, 32).T
    pair = cfg["pair"]
    for a in [m, x]:
        assert np.all(a.T @ costs <= quota) and a.any(axis=1).all()
    expect = m.copy()
    expect[:, pair] = m[:, pair[::-1]]
    assert np.array_equal(x, expect) and (x != m).sum() == 12
    assert all(m[r:r+3, h].all() for r, h in zip([8, 17], pair))
    old = src.rows(src.ROOT/"r1"/f"{seed}-base.jsonl")
    assert old[1] == cfg["start"]
    exo, frames = {}, {}

    def lane(arm, t, offset=0):
        path = ROOT/f"{seed}-{arm}.jsonl"
        seq = src.rows(path)
        old_path = FIRST/path.name
        earlier = src.rows(old_path) if old_path.exists() else []
        for i, old_record in enumerate(earlier):
            idx = old_record["call"]
            seen.append(idx)
            assert {k: v for k, v in old_record.items() if k != "end"} == prior[idx-1]
            if i < len(seq):
                assert old_record["end"] == seq[i]["end"] and old_record["action"] == seq[i]["action"]
        last = "B"
        for p, rec in enumerate(seq, 1+offset):
            call = rec["call"]
            if (arm == "B" and p <= 12) or arm == "H001":
                assert rec == earlier[p-1-offset]
            else:
                calls.append(call)
                assert {k: v for k, v in rec.items() if k != "end"} == ledger[call-1]
            assert rec["period"] == p and rec["arm"] == arm and rec["seed"] == seed
            if arm.startswith("P"):
                action = "X" if p == offset+1 or offset == 167 else "B"
            elif arm == "V":
                action = last if p == 1 or p > 168 else choice(t, pair, last)
            else:
                action = "X" if arm == "X" else "B"
            assert rec["action"] == action and not stopped(t)
            last = action
            prev, t = t, rec["end"]
            audit(t, prev, p)
            if not t["risk"]["reason"]:
                key = min(168, p)
                assert exo.setdefault(key, arrival_id(t)) == arrival_id(t)
                if p < 168:
                    assert frames.setdefault(key, t["frame"]) == t["frame"]
            if arm == "B" and p <= 3:
                assert dict(t, map="B") == old[p+1]
        return seq

    arms = {arm: lane(arm, cfg["start"]) for arm in "BXV"}
    assert arms["B"][0]["end"] == arms["V"][0]["end"]
    for j, (b, v) in enumerate(zip(arms["B"], arms["V"])):
        if v["action"] != "B":
            break
        assert b["end"] == v["end"]
    points = []
    b = arms["B"]
    for j in CUTS:
        if len(b) <= j:
            continue
        cut = (FIRST if j <= 12 else ROOT)/f"{seed}-cut{j:03}.bin"
        assert cut.is_file() and Path(str(cut)+".demand").is_file()
        hold = lane(f"H{j:03}", b[j-1]["end"], j)
        changed = lane(f"P{j:03}", b[j-1]["end"], j)
        assert len(hold) == 1 and hold[0]["end"] == b[j]["end"]
        assert len(changed) >= 2 or stopped(changed[-1]["end"])
        points.append(contrast(j, b, hold, changed, pair))
    summary_arms = {k: summary(a) for k, a in arms.items()}
    comparison = fixed_comparison(cfg["start"], arms)
    for pt in points:
        if pt["first"] and pt["cut"] < len(comparison["periods"]):
            period = comparison["periods"][pt["cut"]]
            assert pt["action"] == period["action"]
            pt["fixed_diff"] = period["diff"]
    return dict(pair=pair, arms=summary_arms, points=points, series=comparison,
                stress=stress(arms) if seed == 90000004 else [],
                week=fixed_comparison(cfg["start"], {a: lane[:84] for a, lane in arms.items()}),
                first=aggregate(points, "first"), after=aggregate(points, "after"))


def full_comparison(seeds):
    paired = {k: t for k, t in seeds.items() if all(r["status"] == "settled" for r in t["arms"].values())}
    if not paired:
        return dict(keys=[])
    n = sum(t["arms"]["B"]["n"] for t in paired.values())
    scores = {k: 1000*sum(t["arms"][k]["delay"] for t in paired.values())/n for k in "BXV"}
    best = 1000*sum(min(t["arms"][k]["delay"] for k in "BX") for t in paired.values())/n
    return dict(keys=list(paired), n=n, ms=scores, best=best, vs_best=best-scores["V"],
                vs_B=scores["B"]-scores["V"], versus_one_fixed=min(scores["B"], scores["X"])-scores["V"])


def report():
    meta, end = [json.loads((ROOT/key).read_bytes()) for key in ("manifest.json", "end.json")]
    assert meta["sha"] == end["sha"] == SHA
    assert meta["previous"] == INITIAL and meta["limit"] == 2700 and meta["seconds"] == 9000
    assert all(src.sha(FIRST/k) == v for k, v in meta["first_files"].items())
    first = json.loads((FIRST/"manifest.json").read_bytes())
    assert first["sha"] == INITIAL and first["design"] == meta["design"]
    assert meta["engine"] == src.ENGINE and meta["horizon"] == 168 and tuple(meta["cuts"]) == CUTS
    assert meta["seeds"] == list(range(90000001, 90000005))
    assert meta["reference"] == src.sha(src.ROOT/"r1"/"end.json")
    assert all(src.sha(ROOT/k) == v for k, v in end["files"].items())
    ledger = src.rows(ROOT/"calls.jsonl")
    prior = src.rows(FIRST/"calls.jsonl")
    calls, seen = [], []
    assert len(prior) == meta["prior_calls"] == 182
    assert len(ledger)+len(prior) == end["calls"] <= 2700 and end["seconds"] < 9000
    seeds = {k: check_seed(int(k), cfg, np.array(meta["costs"]), ledger, calls, prior, seen)
             for k, cfg in meta["design"].items()}
    assert sorted(calls) == list(range(1, len(ledger)+1))
    assert len(set(seen)) == len(seen) and len(prior)-len(seen) <= 12
    points = [v for t in seeds.values() for v in t["points"]]
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(sha=SHA, input_sha256=src.sha(ROOT/"end.json"), seeds=seeds,
                first_completed=len(seen), interrupted=len(prior)-len(seen), rerun_calls=len(ledger),
                calls=end["calls"], seconds=end["seconds"], engine=meta["engine"],
                full=full_comparison(seeds), first=aggregate(points, "first"), after=aggregate(points, "after"),
                analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip())


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", action="store_true")
    text = json.dumps(report(), sort_keys=True, indent=2, allow_nan=False)
    if parser.parse_args().html:
        template = Path("research/REBUILD97/VIEWER.html").read_text(encoding="utf-8")
        assert "</" not in text and template.count(">null</script>") == 1
        (ROOT.parent/"REBUILD97.html").write_text(
            template.replace(">null</script>", ">"+text+"</script>"), encoding="utf-8")
    print(text)
