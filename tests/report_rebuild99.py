"""REBUILD99. Reconstruct observations and audit paired contrasts offline."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import report_rebuild97 as src


def obs(lane, j, layout):
    """Only use earlier completed periods. Latest 15 minutes first."""
    t = lane[j]
    assert t["report"]["time"] == j*7200 and not src.stopped(t)
    hist = lane[max(1, j-2):j+1][::-1]
    valid = 8*len(hist)
    blocks = {"resource": np.array(t["frame"]), "residual": np.array(t["residual"])}
    for key in ("arrivals", "occupancy"):
        blocks[key] = np.array([v[key] for v in hist]).flatten()
        assert len(blocks[key]) == valid*256
    assert all(np.isfinite(x).all() and (x >= 0).all() for x in blocks.values())
    pad = np.full((24-valid)*256, np.nan)
    raw = np.concatenate([blocks["arrivals"], pad, layout.flatten() if j else np.full(704, np.nan),
                          blocks["residual"], blocks["occupancy"], pad])
    assert len(raw) == 13160 and sha256(raw.tobytes()).hexdigest() == t["observation"]
    return blocks


def ranks(counts, frame, pair):
    a, b = counts[3]*sum(frame[120:123]), counts[6]*sum(frame[129:132])
    c, d = [frame[i] for i in pair]
    assert a != b and c != d
    return ("4" if a > b else "7")+("4" if c > d else "7")


def counts(t):
    z = np.array(t["arrivals"]).reshape(8, 32, 8).sum(0)*900
    np.testing.assert_allclose(z, np.rint(z), rtol=0, atol=1e-7)
    return np.rint(z).astype(int)


def diagnose(lane, p, pair):
    j = p["cut"]
    t = lane[j]
    f = t["frame"]
    now = counts(t)
    code = ranks(now.sum(0), f, pair)
    prev = lane[j-1]
    last_ms = 900000*sum(t["occupancy"])/now.sum()
    row = dict(cut=j, code=code, action="X" if code[0] != code[1] else "B",
               bin_count=min(8*j, 24), last_ms=float(last_ms), cpu=[f[k] for k in pair],
               cpu_change=any(f[k] != prev["frame"][k] for k in pair),
               frame_change=f != prev["frame"], observation=t["observation"],
               frame_digest=sha256(np.array(f).tobytes()).hexdigest(),
               ap_change=None, service_change=None)
    if j > 1:
        old = counts(prev)
        for key, axis in [("ap_change", 1), ("service_change", 0)]:
            row[key] = bool(old.sum(axis).argmax() != now.sum(axis).argmax())

    # Below this line: retrospective diagnostics only, never part of the input.
    assert row["action"] == p["action"]
    nxt = counts(lane[j+1])
    future = ranks(nxt.sum(0), f, pair)
    w = p["first"]
    assert nxt.sum() == w["n"] and w["gain"] != 0
    services = p["service"]
    target = services[3]+services[6]
    np.testing.assert_allclose(sum(services), w["ms"], rtol=1e-7, atol=1e-5)
    assert target != 0
    row.update(services=services, target=target, other=sum(services)-target,
               target_choice="X" if target > 0 else "B")
    row.update(n=w["n"], gain=w["gain"], ms=w["ms"], best="X" if w["gain"] > 0 else "B",
               future_code=future, future_action="X" if future[0] != future[1] else "B",
               pending=p["pending"], previous=now.sum(0)[[3, 6]].tolist(),
               future=nxt.sum(0)[[3, 6]].tolist())
    return row


def summarize(rows):
    if not rows:
        return dict(k=0)
    wrong = [p for p in rows if p["action"] != p["best"]]
    gain = lambda key: 1000*sum(p["gain"] for p in rows if p[key] == "X")/sum(p["n"] for p in rows)
    return dict(k=len(rows), wins=sum(p["gain"] > 0 for p in rows), errors=len(wrong),
                changes=sum(p["code"] != p["future_code"] for p in rows),
                fixed=sum(p["future_action"] == p["best"] for p in wrong),
                spoiled=sum(p["future_action"] != p["best"] and p["action"] == p["best"] for p in rows),
                visible=gain("action"), future=gain("future_action"), hindsight=gain("best"))


def grouped(rows, keys):
    groups = defaultdict(list)
    for p in rows:
        groups["/".join(str(p[k]) for k in keys)].append(p)
    errors = 0
    loss = 0.
    mixed = []
    for name, group in groups.items():
        x, b = [[p for p in group if p["best"] == act] for act in ["X", "B"]]
        if b and x:
            mixed.append(name)
            errors += min(len(x), len(b))
            loss += min(sum(p["gain"] for p in x), -sum(p["gain"] for p in b))
    return dict(groups=len(groups), mixed=mixed, min_errors=errors,
                min_regret=1000*loss/sum(p["n"] for p in rows))


def distance(a, b):
    total = a.sum()+b.sum()
    return float(np.abs(a-b).sum()/total) if total else 0.


def neighbors(rows, blocks, gap):
    pairs = defaultdict(list)
    for p, q in combinations(rows, 2):
        if p["scene"] != q["scene"] or p["bin_count"] != q["bin_count"]:
            continue
        if abs(p["cut"]-q["cut"]) < gap:
            continue
        a, b = blocks[p["id"]], blocks[q["id"]]
        d = {k: distance(a[k], b[k]) for k in a}
        for left, right in [(p, q), (q, p)]:
            pairs[left["id"]].append(dict(other=right["id"], cut=right["cut"], blocks=d,
                                          same=left["best"] == right["best"],
                                          arrivals=d["arrivals"], both=(d["arrivals"]+d["resource"])/2,
                                          full=sum(d.values())/len(d)))
    all_pairs = [v for group in pairs.values() for v in group]
    result = dict(total=len(all_pairs), same=sum(v["same"] for v in all_pairs))
    for kind in ["arrivals", "both", "full"]:
        selected = {key: min(v, key=lambda z: (z[kind], z["cut"])) for key, v in pairs.items()}
        result[kind] = dict(selected=selected, same=sum(v["same"] for v in selected.values()),
                            k=len(selected))
    return result



def report():
    old = src.report()
    assert old["input_sha256"] == "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b"
    design = json.loads((src.ROOT/"manifest.json").read_bytes())["design"]
    rows, blocks, starts, scenes = [], {}, {}, {}
    for seed, cfg in design.items():
        scene = int(seed)-90000000
        s = old["seeds"][seed]
        lane = [cfg["start"]]+[r["end"] for r in src.src.rows(src.ROOT/f"{seed}-B.jsonl")]
        layout = np.array(cfg["B"], dtype=float)
        obs(lane, 0, layout)
        starts[scene] = dict(hash=lane[0]["observation"], first_ms=s["series"]["periods"][0]["diff"],
                             frame=sha256(np.array(lane[0]["frame"]).tobytes()).hexdigest())
        data = []
        for p in s["points"]:
            j = p["cut"]
            key = f"{scene}.{j:03}"
            blocks[key] = obs(lane, j, layout)
            data.append(dict(scene=scene, id=key, **diagnose(lane, p, s["pair"])))
        rows.extend(data)
        scenes[scene] = summarize(data)
    assert len(rows) == 32 and len(blocks) == 32
    groups = {name: grouped(rows, keys) for name, keys in
              [("action", ["action"]), ("signs", ["code"]), ("layout_signs", ["scene", "code"]),
               ("full", ["scene", "observation", "frame_digest"])]}
    strata = {}
    for item in ["ap_change", "service_change", "frame_change", "cpu_change", "above_second"]:
        for val in [True, False]:
            strata[f"{item}_{val}"] = summarize([p for p in rows if
                ((p["last_ms"] > 1000) if item == "above_second" else p[item]) == val])
    conflicts = [p["id"] for p in rows if p["target_choice"] != p["best"]]
    residual_errors = [p["id"] for p in rows if p["future_action"] != p["best"]]
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                run=old["sha"], input_sha256=old["input_sha256"], starts=starts, scenes=scenes,
                overall=summarize(rows), groups=groups, strata=strata, rows=rows,
                conflicts=conflicts, residual_errors=residual_errors,
                neighbors=neighbors(rows, blocks, 1), nonoverlap=neighbors(rows, blocks, 3))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
