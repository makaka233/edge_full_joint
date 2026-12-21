"""Read-only REBUILD119 analysis. Requires local 116/118/119 records. No policy calls."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT = Path("runs/results/REBUILD119/r2")
PREV = ROOT.parents[1]/"REBUILD118/r1"
FIRST = ROOT.parents[1]/"REBUILD116/r1"
ARMS = ("old", "one", "raw", "ppo")
PAIRS = (("old","one"), ("old","raw"), ("old","ppo"), ("one","raw"), ("one","ppo"), ("raw","ppo"))


def read(path, digest=None):
    buf = path.read_bytes()
    if digest:
        assert sha256(buf).hexdigest() == digest
    return json.loads(buf)


def unpack(item):
    return np.unpackbits(np.frombuffer(bytes.fromhex(item["packed"]),np.uint8)).reshape(22,32).astype(int)


def records(root=ROOT, complete=True):
    if complete:
        end = read(root/"end.json")
        assert end["steps"] == 1016 and len(end["files"]) == 530
        for name, sha in end["files"].items():
            assert sha256((root/name).read_bytes()).hexdigest() == sha
    design = read(root/"design.json")
    if complete:
        assert end["sha"] == design["sha"] and end["count"] == design["count"]
    source = read(PREV/"end.json", design["source"])
    files = source["files"]
    old = read(PREV/"design.json", files["design.json"])
    assert old["engine"] == design["engine"]
    data = []
    for k, action in sorted(old["actions"].items()):
        sid, init, rev, mode, j = k.split("-")
        test = int(sid) >= 116790003
        assert test == (k in design["actions"])
        options = {"old":action["choices"], **design["actions"].get(k, {})}
        for i in range(4):
            name = k + f"-next{i}.json"
            rec = read(PREV/name, files[name])
            first = read(FIRST/(k+".json"), rec["first"])["end"]
            row = dict(key=k, i=i, sid=sid, mode=mode, init=init, rev=rev, group=init+"-"+mode,
                       level=action["level"], split="test" if test else "train")
            for a in (ARMS if test and complete else ["old"]):
                if a == "old":
                    t = rec["end"]
                else:
                    record = read(root/(k+f"-{a}{i}.json"))
                    assert (record["sha"], record["key"], record["arm"], record["i"]) == (design["sha"],k,a,i)
                    t = record["end"]
                r = t["risk"]
                x = unpack(options[a][i])
                d = None if r["reason"] else (r["area"]-first["risk"]["area"])/880200
                row[a] = dict(f=int(bool(r["reason"])), d=d, n=r["pending"], x=x, t=r["time"]-7200)
            data.append(row)
    assert len(data) == 384
    with np.load(root/"changes.npz") as f:
        changes = dict(f)
    assert len(changes) == 288
    for i in range(0,len(data),4):
        batch = data[i:i+4]
        f = sum(r["old"]["f"] for r in batch)
        for row in batch:
            row["a"] = (f-4*row["old"]["f"])/3
            row["log"] = {a:changes[row["key"]+"-"+a][row["i"]] for a in ARMS[1:]}
    return design, data


def ratio(rows, a):
    ad = np.array([r["a"] for r in rows])
    diff = [r["log"][a] for r in rows]
    log = np.array([d.sum() for d in diff])
    r = np.exp(log)
    active = (ad != 0)
    out = (r < .8) | (r > 1.2)
    cut = ((r < .8) & (ad < 0)) | ((r > 1.2) & (ad > 0))
    inside = np.array([np.all((d >= np.log(.8)) & (d <= np.log(1.2))) for d in diff])
    assert np.isfinite(r).all()
    return dict(n=len(rows), active=int(active.sum()), outside=int(out.sum()), cut=int(cut.sum()),
                local_ok_joint_out=int((inside & out).sum()),
                joint_ok_local_out=int((~inside & ~out).sum()),
                ess=float(r.sum()**2/(r@r)), ratio=np.quantile(r,[0,.5,1]).tolist(),
                avg_ratio=float(r.mean()), rms_log=float(np.sqrt(np.mean(log**2))),
                objective=float(np.mean(r*ad)), clipped=float(np.minimum(r*ad,r.clip(.8,1.2)*ad).mean()))


def distribution(v):
    if not v:
        return None
    return dict(n=len(v), mean=float(np.mean(v)), median=float(np.median(v)), total=float(np.sum(v)))


def rates(rows, a):
    z = [r[a] for r in rows]
    full = [s for s in z if not s["f"]]
    return dict(stop=sum(s["f"] for s in z), delay=distribution([s["d"] for s in full]),
                pending=distribution([s["n"] for s in full]),
                high=sum(int(s["n"]>=73350) for s in full),
                copies=distribution([s["x"].sum() for s in z]))


def paired(rows, left, right):
    x, y = [np.stack([r[a]["x"] for r in rows]) for a in (left,right)]
    delta = y-x
    added = (delta>0).sum(2)
    lost = (delta<0).sum(2)
    moves = np.minimum(added,lost)
    count = np.abs(added-lost)
    assert 2*moves.sum()+count.sum() == np.abs(delta).sum()
    pairs = [(r[left],r[right]) for r in rows]
    wins = [b["d"]-a["d"] for a,b in pairs if not a["f"] and not b["f"]]
    return dict(n=len(rows), avoided=sum(a["f"]>b["f"] for a,b in pairs),
                new=sum(a["f"]<b["f"] for a,b in pairs),
                changes=int((delta!=0).any((1,2)).sum()), flips=int(np.abs(delta).sum()),
                net=int(delta.sum()), moves=int(moves.sum()), count=int(count.sum()),
                equal_rows=int(((added==lost)&(added>0)).sum()),
                delay=distribution(wins), faster=sum(d<0 for d in wins), slower=sum(d>0 for d in wins),
                pending=distribution([b["n"]-a["n"] for a,b in pairs if not a["f"] and not b["f"]]))

def subsets(data):
    yield "all", data
    for field in ("sid","mode","init","level","group","rev"):
        for value in sorted(set(r[field] for r in data)):
            yield str(value), [r for r in data if r[field]==value]
    # Retrospective strata only. Membership depends on the old four outcomes.
    for name, active in [("mixed", True), ("same", False)]:
        selected = [r for r in data if (r["a"] != 0) == active]
        if selected:
            yield name, selected


def summarize(design, data, complete=True):
    answer = dict(sha=design["sha"], source=design["source"])
    for split in ("train", "test"):
        result = answer[split] = {}
        for name, rows in subsets([r for r in data if r["split"]==split]):
            z = result[name] = dict(ratios={a:ratio(rows,a) for a in ARMS[1:]})
            if split=="test" and complete:
                z["rates"] = {a:rates(rows,a) for a in ARMS}
                z["pairs"] = {a+"-"+b:paired(rows,a,b) for a,b in PAIRS}
                common = [r for r in rows if all(not r[a]["f"] for a in ARMS)]
                if common:
                    z["common"] = {a:rates(common,a) for a in ARMS}
                for (a,b) in PAIRS:
                    p = z["pairs"][a+"-"+b]
                    assert p["new"]-p["avoided"] == z["rates"][b]["stop"]-z["rates"][a]["stop"]
    for g, steps in design["history"].items():
        # Both continued objectives are evaluated at the exact same one-step weights.
        v = answer["train"][g]["ratios"]["one"]
        np.testing.assert_allclose([steps[a][0]["obj"] for a in ("raw","ppo")],
                                   [v["objective"], v["clipped"]], atol=1e-12)
        assert abs(steps["one"][0]["obj"]) < 1e-12
    return answer


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("requires assertions")
    print(json.dumps(summarize(*records()), allow_nan=False, indent=2))
