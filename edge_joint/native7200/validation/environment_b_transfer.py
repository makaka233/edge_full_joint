"""Prespecified paired transfer diagnostics. No training or policy changes."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from ..configuration import digest
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_build import inputs, compile_probe, ROUND as PREVIOUS
from .environment_b_design import designs, resources, legal
from .environment_b_pair import N, H, scheduler, arm, require, tape, S_SHA, compare_prefix

ROUND = "NATIVE7200_ENV_B_TRANSFER_20261212"
DAYS = (0,2,5)
HARDWARE = (2026121201,2026121202)
KEYS = (20261113,20261117)


def paths(hw,delay):
    refs = designs(hw,delay)
    base, office = refs["base"],refs["office"]
    clock = base.copy()
    clock[5:9] = office[5:9]
    # One offline sweep: move a successor replica to an uncovered predecessor
    # host if possible. Keep the previous stage and all service heads fixed.
    x = base[0].copy()
    sizes,cap = resources(hw)
    for chain in hw["services"]:
        for prev,k in zip(chain,chain[1:]):
            for n in np.flatnonzero(x[prev] & ~x[k]):
                if (x[:,n]@sizes+sizes[k]>cap[n]).any():
                    continue
                hosts = np.flatnonzero(x[k] & ~x[prev])
                old = hosts[np.argmin(delay[n,hosts])]
                x[k,old],x[k,n] = False,True
    heads = [s[0] for s in hw["services"]]
    require(legal(x,hw) and np.array_equal(x[heads],base[0,heads]) and
            (x.sum(1)==base[0].sum(1)).all() and (x!=base[0]).any(),"Chain control")
    return dict(base=base,office=office,chain=np.repeat(x[None],N,axis=0),clock=clock)


def measured(lib,hw,dest,data,weights,name,layouts):
    count = len(data[0])
    prefix = dest/name
    ticks = np.lib.format.open_memmap(str(prefix)+"_ticks.npy",mode="w+",dtype="<f8",shape=(count,3,2))
    hosts = np.lib.format.open_memmap(str(prefix)+"_hosts.npy",mode="w+",dtype="u1",shape=(count,3))
    ticks.fill(0)
    hosts.fill(0)
    lib.eb_bind(ticks.ctypes.data,hosts.ctypes.data,count)
    try:
        result = arm(lib,hw,dest,data,weights,name,layouts)
    finally:
        lib.eb_bind(None,None,0)
        ticks.flush()
        hosts.flush()
    return result


def verify_day(dest, hw, day, data, result):
    def ends(name):
        return np.load(dest/f"{name}_terminal.npy",mmap_mode="r")
    prefix = compare_prefix(data[0]["t"],ends("base"),ends("clock"),5*H)
    if day==0 and hw["key"]==HARDWARE[0]:
        src = RESULTS/PREVIOUS/("paired" if int(dest.name)==KEYS[0] else "final")/dest.name
        require(digest(dest/"input.json")==digest(src/"input.json"),"First day inputs changed")
        for name in ("base","office"):
            old = list(map(json.loads,(src/f"{name}.jsonl").read_text().splitlines()))
            require(len(old)==N and all(old[i]["terminal_sha256"]==g["terminal_sha256"]
                    for i,g in enumerate(result[name][1])),"Observer changed terminal times")
        prefix["first_day_terminals_exact"]=True
    dump(dest/"boundary.json",prefix)
    table(dest/"summary.csv",[r[0] for r in result.values()])
    table(dest/"periods.csv",[g for _,rows in result.values() for g in rows])
    dump(dest/"hashes.json",{f.name:digest(f) for f in sorted(dest.iterdir()) if f.is_file()})


def run_transfer(out):
    require(out.parent==(RESULTS/ROUND).resolve(),"New folder expected in "+ROUND)
    weights = scheduler()
    stamp = sha256(weights).hexdigest()
    out.mkdir(parents=True,exist_ok=False)
    source = Path(__file__).parent
    dump(out/"identity.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],
         cwd=PROJECT,text=True).strip(),days=DAYS,hardware=HARDWARE,keys=KEYS,
         scheduler_archive=S_SHA,weight_sha256=stamp,updates=0,
         sources={f.name:digest(f) for f in sorted(source.glob("environment_b*")) if f.is_file()}))
    for hardware in HARDWARE:
        spec,hw,effective = inputs(hardware)
        root = out/str(hardware)
        root.mkdir()
        lib,delay = compile_probe(root/"build",hw,effective,transfer=True)
        lib.eb_run.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*7
        lib.eb_bind.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]
        lib.eb_bind.restype = None
        maps = paths(hw,delay)
        dump(root/"layouts.json",{k:[np.packbits(x).tobytes().hex() for x in seq] for k,seq in maps.items()})
        for day in DAYS:
            for key in KEYS:
                dest = root/f"day{day}"/str(key)
                dest.mkdir(parents=True)
                data = tape(spec,hw,key,dest,day=day)
                if hardware!=HARDWARE[0]:
                    other = out/str(HARDWARE[0])/f"day{day}"/str(key)/"input.json"
                    require(data[-1]==json.loads(other.read_text())["abi_sha256"],"Different external inputs")
                print("START",hardware,day,key,flush=True)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    jobs = [pool.submit(measured,lib,hw,dest,data,weights,n,x) for n,x in maps.items()]
                    result = dict(zip(maps,[job.result() for job in jobs]))
                require(sha256(weights).hexdigest()==stamp,"Changed scheduler")
                verify_day(dest,hw,day,data,result)
                print("PASS",hardware,day,key,flush=True)
                del data
    dump(out/"receipt.json",dict(physical_gs=len(HARDWARE)*len(DAYS)*len(KEYS)*N*len(maps),
         hashes={f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob("hashes.json"))}))
