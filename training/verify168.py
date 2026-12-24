"""Windows only. Independent process exits between genuine safe boundaries."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from contextlib import redirect_stdout
from hashlib import sha256

import psutil
import torch

from training.verify165 import build, Tee
from training.verify166 import FLAGS
from training.live168 import Session, digest
from training.live166 import GS, require
from training.environment import load_library


CASES = {"formal":(16620,0,168,5), "formal2":(16601,0,168,5),
         "formal3":(16602,0,168,5), "diagnostic":(16644,2,10,10),
         "actor":(16701,0,168,1)}


def config(case,folder):
    scene,arm,periods,_ = CASES[case]
    return dict(scene=scene,arm=arm,periods=periods,task=f"{case}-{scene}",
                model=scene,stream=scene*1000,source=json.loads((folder/"identity.json").read_text()))


def emit(key,**kw):
    print(key,json.dumps(kw,sort_keys=True,allow_nan=False),flush=True)


def worker(case,folder,mode,start,limit):
    from continuity168 import check_state, summary, rebill, negative
    sys.path.insert(0,str(folder))
    import _joint165 as lib
    dll = load_library(folder/"engine.dll")
    cfg = config(case,folder)
    if case=="actor":
        from actor168 import suite
        suite(dll,lib,cfg)
        return
    s = Session(dll,lib,cfg)
    io = {}
    if start:
        point = folder/f"check-{start}"
        if start==1:
            negative(s,point)
        t = time.perf_counter()
        s.restore(point)
        io["restore"] = time.perf_counter()-t
        require(len(s.trace)==start,"wrong resume index")
    emit("PROCESS",pid=os.getpid(),mode=mode,start=start,catalog=s.policy.catalog_id,version=s.version)
    out = folder/(mode+".jsonl")
    while not s.b.stop and len(s.trace)<limit:
        with torch.no_grad():
            inputs = check_state(s) if s.b.report.time<s.env.periods*GS else None
        s.step()
        row = summary(s)
        row["state"] = inputs
        row["trace"] = digest(s.trace)
        row["costs"] = rebill(s.trace,s.book)
        output = dict(**row,timing=s.timings[-1],rss=psutil.Process().memory_info().rss)
        with out.open("a",encoding="utf8") as f:
            print(json.dumps(output,allow_nan=False),file=f)
        emit(mode,**{k:v for k,v in output.items() if k not in ("hashes","input_hash")})
    stop = s.b.stop
    if mode=="B" and not stop and limit<CASES[case][-1]+4:
        path = folder/f"check-{len(s.trace)}"
        t = time.perf_counter()
        s.save(path)
        io["save"] = time.perf_counter()-t
        io["bytes"] = sum(f.stat().st_size for f in path.iterdir())
    require(s.version==s.policy.fingerprint(),"mutation")
    emit("END",i=len(s.trace),terminal=stop,io=io,updates=0,version=s.version)
    s.close()


def rows(folder,mode):
    return [json.loads(x) for x in (folder/(mode+".jsonl")).read_text().splitlines()]


def verify(case,folder):
    from continuity168 import constructed
    from training.kernel164 import frozen_oracle
    def run(mode,start,limit):
        subprocess.run([sys.executable,"-B","-u","-m","training.deployment","verify168",
                        case,"--worker",str(folder),mode,str(start),str(limit)],check=True)
    if case=="actor":
        constructed()
        frozen_oracle()
        run("actor",0,0)
        return
    _,arm,periods,limit = CASES[case]
    top = limit+4 if limit==periods else limit
    run("A",0,top)
    a = rows(folder,"A")
    last = a[-1]
    terminal = bool(last["done"] or last["reason"])
    require(terminal or (len(a)==limit<periods),"unsettled tail budget")
    cuts = [1,2,8,10] if arm else list(range(1,limit))
    start = 0
    for end in sorted(set(i for i in cuts if i<len(a)) | {len(a)}):
        run("B",start,top if end==len(a) else end)
        b = rows(folder,"B")
        require(len(b)==end,"different stopping instant")
        for i in range(start,end):
            keys = [k for k in a[i] if k not in ("timing","rss") and a[i][k]!=b[i][k]]
            if keys:
                diff = [k for k,v in a[i]["hashes"].items() if b[i]["hashes"][k]!=v]
                raise AssertionError((i+1,keys,diff))
        start = end
    live = [a[i-1] for i in cuts if i<len(a)]
    emit("EXACT",case=case,steps=len(a),restores=[r["i"] for r in live],
         coverage={k:max([r["physical"][k] for r in live]+[0]) for k in ("cpu","wire","changed")},
         high=max([r["high"] for r in live]+[0]),max_abs=0,max_rel=0,
         peak_rss=max(r["rss"] for r in a),result=last["costs"])
    if case=="formal3":
        require(any(r["high"]>0 and r["physical"]["cpu"] and r["physical"]["wire"] and
                    r["pending"] and not r["reason"] for r in live),"rolling recovery")
        require(last["reason"] and last["costs"]["sum_f"]==1,"protection coverage")
    if case=="formal":
        require(any(r["physical"]["changed"]>0 for r in live),"old frame recovery")
    if arm:
        require(len(a)>10 and a[7]["bootstrap"] and last["done"] and
                last["tail"] and last["gs"]==10 and last["background"]>0,"diagnostic coverage")


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("case",choices=CASES)
    p.add_argument("--worker",nargs=4)
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if os.name!="nt" or not __debug__ or Path.cwd()!=root:
        p.error("Windows repository root and assertions required")
    sys.path.insert(0,str(root/"tests"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    if args.worker:
        folder,mode,start,end = args.worker
        with (Path(folder)/"worker.log").open("a",encoding="utf8") as log,redirect_stdout(Tee(log)):
            worker(args.case,Path(folder),mode,int(start),int(end))
        return
    folder = root/"runs/results/REBUILD168"/f"{args.case}-{time.time_ns()}"
    folder.mkdir(parents=True)
    sha = os.getenv("GITHUB_SHA") or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    files = [f for path in ("agents/deployment","simulation/native","training","tests")
             for f in Path(path).iterdir() if f.suffix in (".cpp",".hpp",".py")]
    identity = dict(commit=sha,host=platform.platform(),flags=FLAGS,case=args.case,
                    compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                    sha256={str(f):sha256(f.read_bytes()).hexdigest() for f in files})
    with (folder/"verification.log").open("w") as log,redirect_stdout(Tee(log)):
        emit("BUILD",sha=sha,host=identity["host"],case=args.case,compiler=identity["compiler"])
        flags = ["-std=c++17","-O2","-shared","-DNDEBUG","-static","-static-libgcc","-static-libstdc++"]
        subprocess.run(["g++",*flags,*["-DREBUILD"+v for v in FLAGS.split()],
                        "simulation/native/interface168.cpp","-o",str(folder/"engine.dll")],check=True)
        build(root,folder)
        for f in (folder/"engine.dll",next(folder.glob("_joint165*.pyd"))):
            identity[f.name] = sha256(f.read_bytes()).hexdigest()
        (folder/"identity.json").write_text(json.dumps(identity,indent=2))
        verify(args.case,folder)
        print("PASS",args.case,sha,flush=True)
