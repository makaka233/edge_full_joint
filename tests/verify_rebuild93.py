"""Approved one-period conditional permutations. Run through training.deployment."""
import argparse
import ctypes as ct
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

from training.environment import Environment, DoublePtr, checked, load_library, read_catalog

ROOT = Path("runs/results/REBUILD93")
REF = Path("runs/results/REBUILD90/r1")
DLL = ROOT/"engine.dll"
RUN = ROOT/"r1"
TOOLS = runpy.run_path("tests/verify_rebuild90.py")
encode, digest = TOOLS["encode"], TOOLS["digest"]
SEEDS = TOOLS["SEEDS"]
ARMS = {"base":"B","plus":"P"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rebuild93"])
    parser.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip()
    subprocess.run([git,"diff","--quiet","HEAD","--","simulation/native","training",
                    "tests/verify_rebuild90.py",__file__],check=True)
    dll = load_library(DLL)
    dll.rebuild93_order.argtypes = [ct.c_void_p,ct.c_uint64]
    dll.rebuild93_minutes.argtypes = [ct.c_void_p,DoublePtr,ct.c_size_t]
    cat = read_catalog(dll)
    ref = digest((REF/"end.json").read_bytes())
    assert ref=="a45042c3f2a70409070d54f6ce19cb44c7a18cabbb3eac4c8ccd85d62ad1c81e"
    hashes = json.loads((REF/"end.json").read_text())["files"]
    baseline={}
    for seed in SEEDS:
        for arm in ARMS:
            path = REF/f"{seed}-{arm}.jsonl"
            assert digest(path.read_bytes())==hashes[path.name]
            baseline[seed,arm]=[json.loads(line) for line in path.read_text().splitlines()[:3]]
    used=sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    assert used<900_000_000
    RUN.mkdir(exist_ok=False)
    start=time.monotonic()
    timer=threading.Timer(1100,lambda: os._exit(124))
    timer.daemon=True
    timer.start()
    meta=dict(sha=sha,engine=digest(DLL.read_bytes()),reference=ref,seeds=SEEDS,iterations=16,
              started=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),horizon=168,
              python=platform.python_version(),numpy=np.__version__,prior_bytes=used)
    (RUN/"manifest.json").write_text(encode(meta))
    lock=threading.Lock()
    calls=0

    def pair(task):
        nonlocal calls
        seed,j=task
        key=0 if j==0 else 1000*seed+j
        rows={}
        for arm,m in ARMS.items():
            header,empty,old=baseline[seed,arm]
            path=RUN/f"{seed}-{j:02d}-{arm}.json"
            with Environment(dll,seed,168,occupancy=True) as env:
                maps,_,_=TOOLS["layouts"](cat,env.resources())
                assert maps[m].tolist()==header["maps"][m] and TOOLS["snapshot"](env)==empty
                checked(dll.rebuild93_order(env.handle,key))
                with lock:
                    assert calls<136 and used+sum(p.stat().st_size for p in RUN.iterdir())<990_000_000
                    calls+=1
                    path.write_text(encode(dict(sha=sha,key=key,call=calls)))
                done=env.step(maps[m])
                row=TOOLS["snapshot"](env)
                row["map"]=m
                if done or row["risk"]["reason"]:
                    path.write_text(encode(dict(sha=sha,key=key,stop=row)))
                    raise RuntimeError(f"stop {seed} {arm} {j}")
                a=np.empty((120,4),dtype=np.float64)
                checked(dll.rebuild93_minutes(env.handle,a.ctypes.data_as(DoublePtr),a.size))
                data=dict(sha=sha,seed=seed,arm=arm,key=key,repeat=j,minutes=a.tolist(),end=row)
                path.write_text(encode(data))
                assert row["report"]["time"]==7200 and row["arrivals"]==old["arrivals"]
                assert row["frame"]==old["frame"] and row["audit"]["counts"]==old["audit"]["counts"]
                if not j:
                    assert row==old, [k for k in row if row[k]!=old[k]]
                else:
                    assert row["audit"]["fingerprint"]!=old["audit"]["fingerprint"]
                np.testing.assert_allclose(a[-1],[row["report"]["arrived"],row["risk"]["area"],
                                            row["report"]["pending"],row["report"]["age"]],rtol=1e-8)
                inc=np.diff(a[:,:2],axis=0,prepend=np.zeros((1,2)))
                assert (inc>0).all()
                for col,k in enumerate(("arrivals","occupancy")):
                    check=900*np.array(row[k]).reshape(8,256).sum(axis=1)[::-1]
                    np.testing.assert_allclose(inc[:,col].reshape(8,15).sum(axis=1),check,rtol=1e-7,atol=1e-5)
                rows[arm]=data
        assert rows["base"]["end"]["audit"]["fingerprint"]==rows["plus"]["end"]["audit"]["fingerprint"]
        assert [x[0] for x in rows["base"]["minutes"]]==[x[0] for x in rows["plus"]["minutes"]]
        print(seed,j,"paired",round(time.monotonic()-start,2),flush=True)

    pair((SEEDS[0],0))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(pair,[(s,0) for s in SEEDS[1:]]))
        pair((SEEDS[0],1))
        list(pool.map(pair,[(s,j) for j in range(1,17) for s in SEEDS if (s,j)!=(SEEDS[0],1)]))
    assert calls==136
    end=dict(sha=sha,calls=calls,seconds=time.monotonic()-start,
             files={p.name:digest(p.read_bytes()) for p in sorted(RUN.iterdir())})
    (RUN/"end.json").write_text(encode(end))
    timer.cancel()
    print("checked",calls,end["seconds"],flush=True)


if __name__=="__main__":
    main()
