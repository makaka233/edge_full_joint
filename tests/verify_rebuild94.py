"""Enumerate a single verification row under the original engine via training.deployment."""
import argparse
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from training.environment import Environment, load_library, read_catalog

TOOLS=runpy.run_path("tests/verify_rebuild90.py")
DLL, ENGINE, SEEDS=(TOOLS[k] for k in ("DLL","ENGINE","SEEDS"))
digest,encode,snapshot=(TOOLS[k] for k in ("digest","encode","snapshot"))
REF=Path("runs/results/REBUILD90/r1")
ROOT=Path("runs/results/REBUILD94")
RUN=ROOT/"r1"
CODES=range(1,32)


def positions(base,frame,extra,forced):
    original=np.flatnonzero(base[10]).tolist()
    anchor,=[n for n in original if base[9,n]]
    others=sorted(set(original)-{anchor},key=lambda n:(-frame[n],n))
    nodes=[anchor,*others,extra,forced]
    assert len(set(nodes))==len(nodes)==5
    return nodes


def build(cat,frame):
    maps,extra,forced=TOOLS["layouts"](cat,frame)
    base=maps["B"]
    nodes=positions(base,frame,extra,forced)
    quota=frame[32:96].reshape(2,32).T
    variants={}
    for code in CODES:
        m=base.copy()
        m[10,nodes]=[(code>>j)&1 for j in range(5)]
        assert m[10].sum()==code.bit_count() and m.sum()==88+code.bit_count()
        assert m.any(axis=1).all() and np.all(m.T@cat.stages[:,6:8]<=quota)
        variants[code]=m
    assert np.array_equal(variants[7],base) and np.array_equal(variants[15],maps["P"])
    return nodes,variants


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["rebuild94"])
    parser.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    git=shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha=subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip()
    subprocess.run([git,"diff","--quiet","HEAD","--","simulation/native","training",
                    "tests/verify_rebuild90.py",__file__,str(DLL)],check=True)
    assert digest(DLL.read_bytes())==ENGINE
    dll=load_library(DLL)
    cat=read_catalog(dll)
    assert dll.rebuild60_version()==600
    ref=digest((REF/"end.json").read_bytes())
    assert ref=="a45042c3f2a70409070d54f6ce19cb44c7a18cabbb3eac4c8ccd85d62ad1c81e"
    hashes=json.loads((REF/"end.json").read_text())["files"]
    controls,matrices,design={},{},{}
    for seed in SEEDS:
        for code,arm in ((7,"base"),(15,"plus")):
            path=REF/f"{seed}-{arm}.jsonl"
            assert digest(path.read_bytes())==hashes[path.name]
            head,start,old=map(json.loads,path.read_text().splitlines()[:3])
            controls[seed,code]=old
            if code==7:
                nodes,matrices[seed]=build(cat,np.array(start["frame"]))
                design[seed]=dict(nodes=nodes,start=start,base=matrices[seed][7].tolist())
            assert design[seed]["start"]==start
            assert matrices[seed][code].tolist()==head["maps"][old["map"]]
    RUN.mkdir(parents=True,exist_ok=False)
    before=time.monotonic()
    meta=dict(sha=sha,engine=ENGINE,reference=ref,seeds=SEEDS,design=design,horizon=168,
              quota_cost=cat.stages[:,6:8].tolist(),python=platform.python_version(),numpy=np.__version__,
              started=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    (RUN/"manifest.json").write_text(encode(meta))
    lock=threading.Lock()
    calls=0
    stop=threading.Event()
    timer=threading.Timer(1150,lambda:os._exit(124))
    timer.daemon=True
    timer.start()

    def measure(seed,code):
        nonlocal calls
        if stop.is_set():
            return
        path=RUN/f"{seed}-{code:02d}.json"
        refrow=controls[seed,7]
        m=matrices[seed][code]
        with Environment(dll,seed,168,occupancy=True) as env:
            assert snapshot(env)==design[seed]["start"]
            with lock:
                if stop.is_set():
                    return
                assert calls<124 and sum(p.stat().st_size for p in RUN.iterdir())<490_000_000
                calls+=1
                record=dict(sha=sha,seed=seed,code=code,call=calls,hosts=np.flatnonzero(m[10]).tolist())
                with path.open("x") as output:
                    output.write(encode(record))
            done=env.step(m)
            t=snapshot(env)
            path.write_text(encode(dict(record,end=t)))
            assert not done
            if code in (7,15):
                old=controls[seed,code]
                assert dict(t,map=old["map"])==old
            if not t["risk"]["reason"]:
                assert t["report"]["time"]==7200
                assert t["arrivals"]==refrow["arrivals"] and t["frame"]==refrow["frame"]
                for k in ("fingerprint","counts","marks"):
                    assert t["audit"][k]==refrow["audit"][k]
                observed=env.observe()[0][6144:6848].reshape(22,32)
                np.testing.assert_array_equal(observed,m)
                np.testing.assert_allclose(900*sum(t["occupancy"]),t["risk"]["area"],rtol=1e-7)
                assert round(900*sum(t["arrivals"]))==t["report"]["arrived"]
            print(seed,code,t["report"]["time"],t["risk"]["reason"],round(time.monotonic()-before,2),flush=True)

    def group(seed,codes):
        try:
            for code in codes:
                measure(seed,code)
        except Exception:
            stop.set()
            raise

    group(SEEDS[0],[7,15])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda seed:group(seed,[7,15]),SEEDS[1:]))
        todo=sorted(set(CODES)-{7,15},key=lambda c:(-c.bit_count(),c))
        list(pool.map(lambda seed:group(seed,todo),SEEDS))
    assert calls==124
    end=dict(sha=sha,calls=calls,seconds=time.monotonic()-before,
             files={p.name:digest(p.read_bytes()) for p in sorted(RUN.iterdir())})
    (RUN/"end.json").write_text(encode(end))
    timer.cancel()
    print("verified",calls,end["seconds"],flush=True)


if __name__=="__main__":
    main()
