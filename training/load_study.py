"""REBUILD129. Replay the same saved first layouts at three nested offered loads."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Timer
from time import monotonic
from types import SimpleNamespace

import numpy as np

from training.agent_d_run import advance, save_json, sha, version
from training.deployment_feedback import outcome
from training.environment import Environment, load_library

ROOT = Path("runs/results/REBUILD129")
OLD = ROOT.parent/"REBUILD128"
RATES = (122.25, 80, 50)
ENGINE = ROOT/"load.dll"


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    paths = [OLD/"manifest.json", OLD/"old.json"]
    records = []
    for model in (12401, 12402):
        folder = OLD/str(model)
        for name in ["eval-000", "eval-024"]+[f"train-{i:03d}" for i in range(1,25)]:
            p = folder/f"{name}.json"
            paths.append(p)
            if name == "eval-000":
                continue
            for row in read(p)["rows"]:
                first = row["steps"][0]
                assert not first["risk"]["reason"]
                test = name == "eval-024"
                if test or first["risk"]["area"] >= first["report"]["arrived"]:
                    records.append(dict(model=model, seed=row["seed"], origin=name, first=first,
                                        h=1 if test else 3))
    lines = sorted(f"{p.relative_to(OLD).as_posix()} {sha(p)}\n" for p in paths)
    digest = sha256("".join(lines).encode()).hexdigest()
    assert digest in Path("research/REBUILD128/EVIDENCE.md").read_text(encoding="utf8")
    records.sort(key=lambda r:(r["h"],r["seed"],r["model"]))
    assert len(records)==51 and sum(r["h"]==1 for r in records)==32
    assert len({(r["model"],r["seed"]) for r in records})==51
    return records,digest


def label(r,arm):
    return f'{r["seed"]}-{r["model"]}-{RATES[arm]}'


def library():
    dll = load_library(ENGINE)
    dll.rebuild129_select.argtypes = [ct.c_void_p,ct.c_int]
    dll.rebuild129_streams.argtypes = [ct.c_void_p,ct.POINTER(ct.c_uint64),ct.c_size_t]
    return dll


def run(dll, r, arm):
    saved = r["first"]
    x = np.unpackbits(np.frombuffer(bytes.fromhex(saved["packed"]),np.uint8)).reshape(22,32)
    # The likelihood is from the frozen first action only. No actor is queried.
    act = SimpleNamespace(action=x, logp=saved["lp"])
    steps = []
    last = (0,0.)
    with Environment(dll,r["seed"],168,occupancy=True) as env:
        assert dll.rebuild129_select(env.handle,arm)==0
        for j in range(r["h"]):
            frame = sha256(env.resources().tobytes()).hexdigest()
            if j==0:
                assert frame == saved["exogenous"]
            s = advance(env,act,j,last)
            del s["lp"]
            if arm==0 and j==0:
                assert dict(s,lp=saved["lp"],exogenous=frame)==saved
            streams = (ct.c_uint64*6)()
            assert dll.rebuild129_streams(env.handle,streams,6)==arm
            audit = env.audit()
            s.update(frame=frame, streams=list(streams), counts=audit["counts"])
            steps.append(s)
            last = s["report"]["arrived"],s["risk"]["area"]
            validate_step(s,arm)
            if s["risk"]["reason"]:
                break
    z = outcome(steps,r["h"])
    assert z.failure is not None
    result = dict(seed=r["seed"],model=r["model"],origin=r["origin"],arm=arm,
                  steps=steps,h=r["h"],f=z.failure,n=z.arrivals,area=z.area,pending=z.pending)
    save_json(ROOT/(label(r,arm)+".json"),result)
    return result


def validate_step(s,arm):
    streams = s["streams"]
    assert streams[0]>=streams[1]>=streams[2]>=0
    assert sum(s["counts"])==streams[arm]==s["report"]["arrived"]
    assert streams[3+arm]==s["fingerprint"]


def validate_group(r,group):
    for row in group:
        assert all(row[k]==r[k] for k in ("model","seed","origin","h"))
        z = outcome(row["steps"],r["h"])
        assert (z.failure,z.arrivals,z.pending,z.area)==(row["f"],row["n"],row["pending"],row["area"])
        for s in row["steps"]:
            assert s["packed"]==r["first"]["packed"]
            validate_step(s,row["arm"])
    base = group[0]["steps"][0]
    assert all(base[k]==r["first"][k] for k in ("report","risk","fingerprint","packed"))
    assert [x["arm"] for x in group]==[0,1,2]
    for i in range(r["h"]):
        steps = [x["steps"][i] for x in group if i<len(x["steps"])]
        assert len({s["frame"] for s in steps})<=1
        complete = [s for s in steps if not s["risk"]["reason"]]
        assert len({tuple(s["streams"]) for s in complete})<=1
        for a,b in zip(complete,complete[1:]):
            assert np.all(np.array(a["counts"])>=b["counts"])


def main():
    if not __debug__ or (ROOT/"manifest.json").exists() or list(ROOT.glob("*-1240*-*.json")):
        raise RuntimeError("require assertions and an unused output directory")
    t = monotonic()
    guard = Timer(35*60,lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    records,digest = inputs()
    meta = dict(sha=version(),engine=sha(ENGINE),source=digest,rates=RATES,done=False,progress=[])
    save_json(ROOT/"manifest.json",meta)
    dll = library()
    results = {}

    def stage(tag,jobs,pool):
        tasks = [pool.submit(run,dll,records[i],k) for i,k in jobs]
        for job,task in zip(jobs,tasks):
            assert job not in results
            results[job] = task.result()
        for i in sorted(set(j[0] for j in jobs)):
            if (i,2) in results:
                validate_group(records[i],[results[i,k] for k in range(3)])
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        calls = sum(len(v["steps"]) for v in results.values())
        assert size<490000000 and calls<=267
        meta.update(calls=calls,seconds=monotonic()-t,size=size)
        meta["progress"].append([tag,calls,meta["seconds"],size])
        save_json(ROOT/"manifest.json",meta)
        print(tag,calls,round(meta["seconds"],1),size,flush=True)

    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            pilot = [0,32]
            stage("pilot-base",[(i,0) for i in pilot],pool)
            stage("pilot-nested",[(i,k) for i in pilot for k in (1,2)],pool)
            v = [x["steps"][0]["risk"]["area"]/x["steps"][0]["report"]["arrived"]
                 for x in results.values()]
            meta["variance"] = float(np.var(v))
            assert np.isfinite(meta["variance"]) and meta["variance"]>0
            for arms in ((0,),(1,2)):
                jobs = [(i,k) for i in range(len(records)) if i not in pilot for k in arms]
                jobs.sort(key=lambda p:-records[p[0]]["h"])
                for j in range(0,len(jobs),16):
                    stage(f"arms-{arms[0]}-{j}",jobs[j:j+16],pool)
        assert len(results)==153
        meta["done"] = True
        save_json(ROOT/"manifest.json",meta)
    finally:
        guard.cancel()
