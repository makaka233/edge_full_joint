"""REBUILD104. Recompute and reconcile the five offline reports, without simulation."""
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import subprocess

CHECKS = {
    99: "7bf4141450c8e97cade00211beac2417bcea045d83988f051f2583c5757d0b22",
    100: "e5427f67cd4e1c184ea4507d7c4361fe04a6bb79ae9668e5dcafc7c440b8ba7f",
    101: "656b65bcb68075bf2e6e156ced3b24a5ce91898e21ba3790b3f3c40576d3670d",
    102: "f2f1083fb9bf0507ad1af0e524538b708380a447aa168398900241db769e18cc",
    103: "9ef72d152e0e1f86b7487351da7d5a08482b6236f356594bb4804452ac23980a",
}


def load():
    results, refs = [], {}
    for i, checksum in CHECKS.items():
        path = Path(f"runs/results/REBUILD{i}/r1-offline.json")
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == checksum
        saved = json.loads(raw)
        current = importlib.import_module(f"report_rebuild{i}").report()
        current = json.loads(json.dumps(current, allow_nan=False))
        refs[i] = dict(digest=checksum, analysis=saved.pop("analysis_sha"))
        current.pop("analysis_sha")
        assert current == saved, i
        results.append(saved)
    return results, refs


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-5), (x, y)


def merge(a, b, c, d, e):
    digest = a["input_sha256"]
    assert digest == b["inputs"]["97"]["digest"] == c["inputs"][1]["digest"]
    assert digest == d["inputs"]["97"]["digest"] == e["old"][1]
    assert b["inputs"]["96"]["digest"] == d["inputs"]["96"]["digest"]
    assert e["old"][0] == d["inputs"]["94"]["digest"]
    assert set(e["discovery"]) == set(d["scenes"]) == set(b["scenes"])
    assert set(e["discovery"]).isdisjoint(e["replication"])
    tables = [{r["id"]: r for r in rows} for rows in (a["rows"], b["samples"], c["rows"])]
    assert all(len(t) == 32 and t.keys() == tables[0].keys() for t in tables)
    out = []
    for key in sorted(tables[0]):
        v, f, t = [tab[key] for tab in tables]
        seed = str(90000000+v["scene"])
        assert key == f"{v['scene']}.{v['cut']:03}"
        assert v["n"] == f["n"] == t["n"][7] and v["pending"] == t["inherited"]
        close(v["ms"], f["ms"])
        close(v["ms"], t["net"][7])
        close(v["target"], t["target"][7])
        close(v["last_ms"], f["previous"])
        close(v["gain"], f["gain"])
        close(v["gain"], t["seconds"][7])
        if str(v["cut"]) in e["common"]:
            close(v["ms"], e["common"][str(v["cut"])][seed])
        decisions = dict(visible=v["action"] == "X", future=v["future_action"] == "X",
                         sequential=f["before_after"] > 0, own=v["target"] > 0,
                         paired=v["gain"] > 0)
        r = dict(id=key, scene=v["scene"], cut=v["cut"], first=v["gain"], n=v["n"],
                 risk_B=bool(d["scenes"][seed]["paths"]["B"]["risk"]), decisions=decisions)
        if "later" in t:
            r.update(both=t["seconds"][-1], n2=t["n"][-1])
            decisions["own_both"] = t["target"][-1] > 0
        if "full" in t:
            r.update(settled=t["settled_seconds"], full=t["full"])
        out.append(r)
    for seed, scene in d["scenes"].items():
        reached = {r["cut"] for r in out if int(seed) == r["scene"]+90000000}
        assert reached.isdisjoint(scene["unreached"])
        assert reached.union(scene["unreached"]) == {1, 12, 36, 60, 84, 108, 132, 156, 166, 167}
    return out


def analyze(rows, end):
    group = [r for r in rows if end in r]
    n = sum(r["n" if end == "first" else "n2"] for r in group)
    scale = 1000/n
    pos = sum(max(0, r[end]) for r in group)
    neg = sum(max(0, -r[end]) for r in group)
    assert all(abs(r[end]) > 1e-6 for r in group)
    tests = {}
    keys = set.intersection(*(set(r["decisions"]) for r in group))
    if end == "first":
        keys.discard("own_both")
    for k in sorted(keys):
        wrong = [r for r in group if r["decisions"][k] != (r[end] > 0)]
        missed = [r for r in wrong if r[end] > 0]
        false = [r for r in wrong if r[end] < 0]
        forgone = sum(r[end] for r in missed)
        incurred = -sum(r[end] for r in false)
        total = forgone+incurred
        realized = sum(r[end] for r in group if r["decisions"][k])
        close(pos-realized, total)
        largest = max(wrong, key=lambda r: abs(r[end]), default=None)
        tests[k] = dict(error=len(wrong), missed=[r["id"] for r in missed],
                        false=[r["id"] for r in false], forgone=forgone, incurred=incurred,
                        loss_ms=total*scale, net_ms=realized*scale,
                        largest=largest["id"] if largest else None,
                        share=abs(largest[end])/total if largest else None)
    errors = {k: set(t["missed"]+t["false"]) for k, t in tests.items()}
    worst = sorted(group, key=lambda r: r[end])[:2]
    assert len(worst) == 2 and all(r[end] < 0 for r in worst)
    visible = tests["visible"]
    overlap = dict(own_sequential=sorted(errors["own"] & errors["sequential"]),
                   all_three=sorted(errors["own"] & errors["sequential"] & errors["visible"]),
                   any_three=sorted(errors["own"] | errors["sequential"] | errors["visible"]),
                   worst=[r["id"] for r in worst],
                   share_of_losses=-sum(r[end] for r in worst)/neg,
                   share_of_visible_regret=-sum(r[end] for r in worst if r["id"] in errors["visible"])
                   /(visible["forgone"]+visible["incurred"]))
    return dict(k=len(group), n=n, wins=sum(r[end] > 0 for r in group), overlap=overlap,
                gain=pos, loss=neg, always=(pos-neg)*scale, hindsight=pos*scale, tests=tests)


def crosscheck(rows, a, b, c, d):
    reports = {}
    for part, subset in (("all", rows), ("risk", [r for r in rows if r["risk_B"]]),
                         ("settled", [r for r in rows if not r["risk_B"]]),
                         ("common", [r for r in rows if r["cut"] <= 84])):
        reports[part] = {}
        for end, label in [("first", "first"), ("both", "after")]:
            stats = analyze(subset, end)
            ref = d["selection"][part][label]
            for field in ("n", "k", "wins", "gain", "loss"):
                close(stats[field], ref[field])
            close(stats["always"], ref["net"])
            reports[part][end] = stats
    first, both = reports["all"]["first"], reports["all"]["both"]
    for k in ("visible", "future"):
        close(first["tests"][k]["net_ms"], a["overall"][k])
    close(first["tests"]["sequential"]["forgone"]/first["gain"], b["summary"]["missed_fraction"])
    for x, y in [("paired", "net"), ("own", "target")]:
        close(both["tests"][x]["loss_ms"], c["curves"]["both"][y][7]["ms"])
    close(both["tests"]["own_both"]["loss_ms"], c["curves"]["both"]["target"][-1]["ms"])
    return reports


def review_new(e):
    fresh = e["replication"]
    assert len(fresh) == 8 and all(v["gap"] is not None for v in fresh.values())
    moves = ["ABD", "ABE", "ACD", "ACE", "BCD", "BCE"]
    adds = ["ABCD", "ABCE"]
    out = {}
    for omitted in [None, *fresh]:
        group = [v for k, v in fresh.items() if k != omitted]
        n = sum(v["n"] for v in group)
        def pool(fn):
            return sum(fn(v)*v["n"] for v in group)/n
        def best(keys):
            return pool(lambda v: max([0]+[v["gain"][k] for k in keys]))
        fixed = {k: pool(lambda v: v["gain"][k]) for k in moves+adds}
        item = dict(n=n, base=pool(lambda v: v["base"]), fixed=fixed, moves=best(moves),
                    adds=best(adds), combined=best(moves+adds))
        item["combined_pct"] = 100*item["combined"]/item["base"]
        out[omitted or "all"] = item
    for label in ("moves", "adds"):
        close(out["all"][label], e["fresh"][label]["with_hold"])
    for k, v in out["all"]["fixed"].items():
        close(v, e["fresh"]["arms"][k]["weighted"])
    return out


def report():
    (a, b, c, d, e), refs = load()
    rows = merge(a, b, c, d, e)
    reports = crosscheck(rows, a, b, c, d)
    reports["common_cohort_first"] = analyze([r for r in rows if "both" in r], "first")
    assert len([r for r in rows if "settled" in r]) == 4
    omitted = {i: {end: analyze([r for r in rows if r["scene"] != i], end)
                   for end in ("first", "both")} for i in range(1, 5)}
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                sources=refs, rows=rows, matched=reports, omitted=omitted, fresh=review_new(e))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
