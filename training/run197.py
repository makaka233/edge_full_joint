"""Standalone physical audits. No training imports, checkpoints or model data."""
from simulation.system197 import ROOT, generate
from simulation.balance197 import ledger
import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def save(p, d):
    p.write_text(json.dumps(d,indent=2),encoding="utf8")

def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs():
    return [*sorted(Path("simulation/edge197").glob("*.*")),
            *sorted(Path("configs/REBUILD197/domain").glob("*.json")),
            *[Path("simulation")/(s+"197.py") for s in ("system","balance","profile","corepair")],
            Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__)]

def build(root):
    exe=root/"engine"
    command=(["wsl.exe","-e"] if os.name=="nt" else [])+[
        "g++","-std=c++17","-O3","-Wall","-Wextra","-Wpedantic","simulation/edge197/main.cpp","-o",exe.as_posix()]
    subprocess.run(command,check=True)
    save(root/'version.json',dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        hashes={p.as_posix():filehash(p) for p in inputs()},binary=filehash(exe),compile=command))

def run(root, seed, mode, name=None, cold=False):
    world=root/f"{seed}.world"
    out=root/f"{seed}_{name or mode}"
    command=(["wsl.exe","-e"] if os.name=="nt" else [])+[(root/"engine").as_posix(),world.as_posix(),
             mode,out.as_posix(),"cold" if cold else "warm"]
    start=time.time()
    result=subprocess.run(command,capture_output=True,text=True)
    timing=time.time()-start
    record=dict(command=command,source=filehash(world),seconds=timing,
                status=result.returncode,stdout=result.stdout,stderr=result.stderr)
    save(out.with_suffix(".run"),record)
    if result.returncode:
        print(out.name,"FAIL",result.stderr[:300],flush=True)
        return False
    d=json.loads(out.with_suffix(".json").read_text())
    print(out.name,"N",d["N"],"ms",round(d["ms"],3),"boundary",d["max_boundary"],
          "drain",round(d["drain"],3),"wall",round(timing,2),flush=True)
    return True

def panel(path,jobs,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(lambda a:run(path,*a),jobs))
    if not all(results):
        raise RuntimeError(f"{results.count(False)} units failed. See .run files.")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("phase",choices=["prepare","test","panel","long","checks","all"])
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    if not args.folder.isidentifier():raise ValueError("use a unique label")
    root=ROOT/args.folder
    if args.phase in ("prepare","all"):
        root.mkdir(parents=True,exist_ok=False)
        build(root)
        pairs=[(s,48) for s in range(197100,197108)]+[(197120,288),(197001,1),(197121,2),(197122,2)]
        screen={}
        for s,f in pairs:
            m=generate(root/(str(s)+'.world'),s,f,24 if s==197001 else None,
                       wired=2. if s==197122 else 1.)
            screen[s]=ledger(m)
        save(root/'screen.json',screen)
    else:
        rec=json.loads((root/"version.json").read_text())
        assert all(filehash(Path(p))==h for p,h in rec['hashes'].items())
        assert filehash(root/'engine')==rec['binary']
    jobs=[]
    if args.phase in ("test","all"):
        jobs.extend([(197001,"joint"),(197001,"chain"),(197001,"price")])
    if args.phase in ("panel","all"):
        jobs.extend((s,a) for s in range(197100,197108) for a in ("chain","price","joint","hold"))
    if args.phase in ("checks","all"):
        jobs.extend([(197121,"joint"),(197121,"joint","repeat"),(197121,"joint","cold",True)])
    if args.phase in ("long","all"):
        jobs.extend((197120,a) for a in ("chain","price","joint","hold"))
    if jobs:
        for s,a,*rest in jobs:
            if (root/f'{s}_{rest[0] if rest else a}.run').exists():
                raise FileExistsError("preserve previous evidence")
        panel(root,jobs,args.workers)

if __name__=="__main__":
    main()
