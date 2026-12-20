"""REBUILD101. Offline spatial and temporal credit checks, no simulator calls."""
import json
import shutil
import subprocess

import numpy as np
import report_rebuild95 as spatial
import report_rebuild97 as timepairs

EPS = 1e-6  # ms per system arrival


def read(file):
    return json.loads(file.read_bytes())


def sign(value):
    return int(value > EPS)-int(value < -EPS)


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-5)


def squares(seed, old, config):
    data = {k: read(spatial.RAW/f"{seed}-{k}.json") for k in config["keys"]}
    r = data["base"]["end"]
    scale = 1000/r["report"]["arrived"]
    out, seen = [], {}
    for index, q in enumerate(old["pairs"], 1):
        a, b = q["a"], q["b"]
        keys = ["base", a, b, a+"-"+b]
        f = [scale*data[k]["end"]["risk"]["area"] for k in keys]
        check(f, q["f"])
        joint = f[0]-f[3]
        changes = []
        for i, k in enumerate((a, b), 1):
            node = config["nodes"]["ABCDE".index(k[-1])]
            alone, last = f[0]-f[i], f[3-i]-f[3]
            check(alone-last, q["I"])
            changes.append(dict(action=k, alone=alone, last=last))
            for start in [0, 3-i]:
                u, v = keys[start], keys[start+i]
                key = u+"/"+k
                edge, = [e for e in q["edges"] if e["action"] == k and e["background"] == u]
                cpu = scale*(data[u]["residence"][node]-data[v]["residence"][node])
                all_cpu = scale*(sum(data[u]["residence"][:32])-sum(data[v]["residence"][:32]))
                wire = scale*(sum(data[u]["residence"][32:])-sum(data[v]["residence"][32:]))
                total = f[start]-f[start+i]
                check(all_cpu+wire, total)
                check(total, -edge["total"])
                row = dict(scene=seed, action=k, background=u, owner=edge["owner"], node=node,
                           cpu=cpu, all_cpu=all_cpu, wire=wire, own=-edge["own"], total=total)
                assert seen.setdefault(key, row) == row
        for i in (0, 1):
            check(changes[i]["alone"]+changes[1-i]["last"], joint)
        out.append(dict(id=f"{seed[-1]}.{index:02}", joint=joint, group=q["group"], changes=changes))
    return out, list(seen.values())


def bins(t, key):
    return 900*np.array(t[key]).reshape(8, 32, 8)[::-1].sum(1)


def time_profile(seed, b, p):
    j = p["cut"]
    tag = f"{seed[-1]}.{j:03}"
    x = [r["end"] for r in timepairs.src.rows(timepairs.ROOT/f"{seed}-P{j:03}.jsonl")]
    n = 2 if p["after"] else 1
    base = b[j:j+n]
    assert (j == 167) == (n == 1)
    diff, arrivals = [], []
    for h, (hold, pulse) in enumerate(zip(base, x)):
        assert timepairs.arrival_id(hold) == timepairs.arrival_id(pulse)
        assert not hold["risk"]["reason"] and not pulse["risk"]["reason"]
        assert hold["arrivals"] == pulse["arrivals"]
        assert hold["report"]["time"] == pulse["report"]["time"] == 7200*(j+h+1)
        gain = bins(hold, "occupancy")-bins(pulse, "occupancy")
        count = bins(hold, "arrivals").sum(1)
        assert (count > 0).all()
        diff.extend(gain)
        arrivals.extend(count)
        saved = p["first" if h == 0 else "after"]
        check(np.sum(diff), saved["gain"])
        check(np.sum(arrivals), saved["n"])
    cumulative = np.cumsum(diff, axis=0)
    denom = np.rint(np.cumsum(arrivals)).astype(int)
    ms = cumulative*1000/denom[:, None]
    check(ms[7], p["service"])
    ages = [v["report"]["age"] for v in (base[0], x[0])]
    out = dict(id=tag, n=denom.tolist(), bins=np.array(diff).tolist(),
               net=ms.sum(1).tolist(), target=ms[:, [3, 6]].sum(1).tolist(),
               seconds=cumulative.sum(1).tolist(), inherited=p["pending"], ages=ages)
    if n == 2:
        a, c = base[1], x[1]
        later = np.array(diff[8:])
        gross = np.abs(later).sum(1)
        def last(tolerance):
            return max((i*15 for i, v in enumerate(gross, 1) if v > tolerance), default=0)
        service = 1000*later.sum(0)/(denom[-1]-denom[7])
        check(service, p["later_services"])
        check(service.sum(), p["later_ms"])
        out.update(later=float(service.sum()), later_service=service.tolist(),
                   equivalent=float(1000*later.sum()/denom[7]),
                   last=last(.0001), last_coarse=last(.01),
                   end_pending=[v["report"]["pending"] for v in (a, c)],
                   end_age=[v["report"]["age"] for v in (a, c)],
                   same_residual=a["residual"] == c["residual"])
    if p["settled"]:
        assert b[-1]["report"]["done"] and x[-1]["report"]["done"]
        total = b[-1]["report"]["delay"]-x[-1]["report"]["delay"]
        check(total, p["settled"]["gain"])
        out.update(settled_seconds=total, tail_seconds=total-out["seconds"][-1],
                   full=1000*total/b[-1]["report"]["arrived"])
        check(out["full"], p["settled"]["full_ms"])
    return out


def disagreement(rows, field, end, i):
    ties, flips, wrong = [], [], []
    for r in rows:
        truth = sign(r["net"][end])
        guess = sign(r[field][i])
        assert truth
        if not guess:
            ties.append(r["id"])
        if truth*guess < 0:
            flips.append(r["id"])
        if (guess > 0) != (truth > 0):
            wrong.append(r)
    regret = sum(abs(r["seconds"][end]) for r in wrong)
    denom = sum(r["n"][end] for r in rows)
    return dict(flips=flips, ties=ties, regret=regret, ms=1000*regret/denom)


def analyze_space(squares, edges):
    marginals = [e for q in squares for e in q["changes"]]
    def flip(e):
        return sign(e["alone"])*sign(e["last"]) < 0
    summary = dict(pairs=len(squares), n=len(marginals), edges=len(edges),
                   changes=sum(flip(e) for e in marginals),
                   strong=sum(flip(e) and min(abs(e["alone"]), abs(e["last"])) > .1
                              for e in marginals),
                   to_zero=sum(bool(sign(e["alone"])) and not sign(e["last"]) for e in marginals),
                   from_zero=sum(not sign(e["alone"]) and bool(sign(e["last"])) for e in marginals),
                   pairs_flipped=[q["id"] for q in squares if any(flip(e) for e in q["changes"])],
                   joint_opposes_last=[q["id"] for q in squares if any(
                       sign(q["joint"])*sign(e["last"]) < 0 for e in q["changes"])],
                   zeros=sum(not sign(e["total"]) for e in edges))
    for name in ("cpu", "all_cpu", "wire", "own"):
        summary[name] = dict(opposite=sum(sign(e["total"])*sign(e[name]) < 0 for e in edges),
                             missing=sum(bool(sign(e["total"])) and not sign(e[name]) for e in edges),
                             zero=sum(not sign(e[name]) for e in edges))
    return summary


def propagation(both):
    def increment(r):
        return r["seconds"][-1]-r["seconds"][7]

    duration = {}
    for limit in (15, 30, 45, 60, 75, 90, 105, 120):
        group = [r for r in both if r["last"] == limit]
        if group:
            duration[limit] = dict(ids=[r["id"] for r in group],
                                   gross=sum(abs(increment(r)) for r in group))
    return dict(duration=duration,
                sensitive=[r["id"] for r in both if r["last"] != r["last_coarse"]],
                old_excluded=[r["id"] for r in both if max(r["ages"]) < 7200],
                same_end=[r["id"] for r in both if r["same_residual"]
                          and r["end_pending"][0] == r["end_pending"][1]
                          and r["end_age"][0] == r["end_age"][1]],
                bigger=[r["id"] for r in both if abs(increment(r)) > abs(r["seconds"][7])],
                later_opposite=[r["id"] for r in both if sign(r["net"][7])*sign(r["later"]) < 0],
                small=[r["id"] for r in both if abs(r["later"]) < .1])


def report():
    geo, logs = spatial.report(), timepairs.report()
    assert geo["input_sha256"] == "089d9fbe3a35c41c2b2f6214dada8244ee684ba1f55b2db4a925c246bd07d3f1"
    assert logs["input_sha256"] == "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b"
    cfg = read(spatial.RAW/"manifest.json")["design"]
    rows, pairs, edges = [], [], []
    for seed in sorted(cfg):
        q, e = squares(seed, geo["seeds"][seed], cfg[seed])
        pairs.extend(q)
        edges.extend(e)
        base = [t["end"] for t in timepairs.src.rows(timepairs.ROOT/f"{seed}-B.jsonl")]
        rows.extend(time_profile(seed, base, p) for p in logs["seeds"][seed]["points"])
    both = [r for r in rows if "later" in r]
    assert len(rows) == 32 and len(both) == 30 and len(edges) == 154
    curves = {}
    for label, group, end in [("first", rows, 7), ("both", both, 15)]:
        curves[label] = {field: [disagreement(group, field, end, i) for i in range(end+1)]
                         for field in ["net", "target"]}
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                inputs=[dict(run=r["sha"], digest=r["input_sha256"]) for r in (geo, logs)],
                spatial=analyze_space(pairs, edges), propagation=propagation(both),
                pairs=pairs, edges=edges, rows=rows, curves=curves)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
