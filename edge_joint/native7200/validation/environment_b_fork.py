"""Matched 48h placement branches, anchored to a real engine checkpoint."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from ..configuration import digest
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_build import inputs, compile_probe
from .environment_b_design import legal, resources
from .environment_b_pair import scheduler, tape, require, arm, H, S_SHA, compare_prefix
from .environment_b_transfer import paths, KEYS, HARDWARE, ROUND as TRANSFER

ROUND = "NATIVE7200_ENV_B_FORK_20261212"
CUT, AFTER = 5, 24
TOTAL = CUT+AFTER
DAYS = (2,12)


def candidate(x,hw,delay,previous,hosts,busy):
    """One move only. All inputs are known by the split time."""
    sizes,cap = resources(hw)
    slack = cap-x.T@sizes
    cpu = np.array(hw["cpu_CU_s"])
    ranked = []
    for sid,chain in enumerate(hw["services"]):
        selected = previous["service"]==sid
        nodes = hosts[selected].astype(int)-1
        for j,k in enumerate(chain):
            counts = np.bincount(nodes[:,j],minlength=32)
            for src in np.flatnonzero(counts):
                ranked.append((busy[src],counts[src]*hw["work_CU"][k],int(src),k,sid,j))
    for load,work,src,k,sid,j in sorted(ranked,key=lambda r:(-r[0],-r[1],r[2],r[3])):
        targets = np.flatnonzero((~x[k]) & (slack>=sizes[k]).all(1))
        if not len(targets):
            continue
        mask = (previous["service"]==sid)&(hosts[:,j]==src+1)
        nodes = hosts[mask].astype(int)-1
        origins = nodes[:,j-1] if j else previous["ap"][mask]
        score = hw["work_CU"][k]/cpu + hw["input_Mbit"][k]*(np.bincount(origins,minlength=32)@delay)/len(nodes)
        chain = hw["services"][sid]
        if j+1<len(chain):
            score += hw["output_Mbit"][k]*(delay@np.bincount(nodes[:,j+1],minlength=32))/len(nodes)
        dst = int(targets[np.argmin(score[targets])])
        y = x.copy()
        y[k,src],y[k,dst] = False,True
        require(legal(y,hw) and np.array_equal(x.sum(1),y.sum(1)),"Move infeasible")
        return y,dict(service=sid,stage=k,src=src,dst=dst,source_util=float(load),
                      target_util=float(busy[dst]),count=len(nodes),source_work=float(work),
                      old_idle_s=float(score[src]),new_idle_s=float(score[dst]))
    raise ValueError("No legal occupied source")


def bind(lib,ticks,hosts):
    lib.eb_bind(ticks.ctypes.data,hosts.ctypes.data,len(hosts))


def warm(lib,hw,data,weights,layouts,checkpoint):
    batch,offsets,rates,stamp = data
    require(len(rates)>CUT and len(offsets)==len(rates)+2 and len(layouts)==len(rates),
            "Inconsistent checkpoint horizon")
    limit = int(offsets[CUT])
    ticks = np.zeros((limit,3,2))
    hosts = np.zeros((limit,3),"u1")
    ends = np.zeros(len(batch))
    raw = np.zeros((CUT,316))
    bind(lib,ticks,hosts)
    try:
        lib.eb_split(1,CUT,bytes(checkpoint))
        rc = lib.eb_run(batch.ctypes.data,offsets.ctypes.data,len(rates),layouts.ctypes.data,weights.ctypes.data,
                        rates.ctypes.data,ends.ctypes.data,raw.ctypes.data,None,None)
    finally:
        lib.eb_bind(None,None,0)
    require(rc==0 and checkpoint.is_file() and sha256(batch).hexdigest()==stamp,"Checkpoint write")
    require(not ends[limit:].any() and np.sum(ends[:limit]==0)==raw[-1,146],"In-flight ledger")
    return ends[:limit].copy(),raw,ticks,hosts


def continuation(lib,hw,dest,data,weights,name,maps,prefix,checkpoint):
    count = len(data[0])
    ticks = np.lib.format.open_memmap(dest/(name+"_ticks.npy"),mode="w+",dtype="<f8",shape=(count,3,2))
    hosts = np.lib.format.open_memmap(dest/(name+"_hosts.npy"),mode="w+",dtype="u1",shape=(count,3))
    ticks.fill(0)
    hosts.fill(0)
    if prefix:
        ends,raw,t,x = prefix
        ticks[:len(t)],hosts[:len(x)] = t,x
        lib.eb_split(0,CUT,bytes(checkpoint))
    bind(lib,ticks,hosts)
    try:
        return arm(lib,hw,dest,data,weights,name,maps,prefix=(ends,raw) if prefix else None)
    finally:
        lib.eb_bind(None,None,0)
        ticks.flush()
        hosts.flush()


def verify(dest,data,hw,day,run,prefix):
    batch,offsets,_,stamp=data
    a,b = [np.load(dest/(n+"_terminal.npy"),mmap_mode="r") for n in ("keep","move")]
    report = compare_prefix(batch["t"],a,b,CUT*H)
    mask = prefix[0]!=0
    require(np.array_equal(a[:len(mask)][mask],prefix[0][mask]) and
            report["in_flight"]==int(prefix[1][-1,146]),"State split")
    if day==2:
        old = RESULTS/TRANSFER/"paired"/str(hw["key"])/"day2"/dest.name
        previous = list(map(json.loads,(old/"chain.jsonl").read_text().splitlines()))
        match = [r["terminal_sha256"]==run["keep"][1][p]["terminal_sha256"]
                 for p,r in enumerate(previous)]
        require(len(match)==12 and all(match[:11]),"KEEP did not reproduce uninterrupted simulation")
        if not match[-1]:
            # Midnight updates stage pressure only on the longer path.
            prior = np.load(old/"chain_terminal.npy",mmap_mode="r")
            report["midnight"]=compare_prefix(batch["t"][:len(prior)],prior,a[:len(prior)],12*H)
        report["exact_uninterrupted_periods"]=sum(match)
    require(all(r[0]["request_sha256"]==stamp for r in run.values()),"Demand pairing")
    dump(dest/"boundary.json",report)
    table(dest/"summary.csv",[r[0] for r in run.values()])
    table(dest/"periods.csv",[g for _,rows in run.values() for g in rows])
    dump(dest/"hashes.json",{f.name:digest(f) for f in sorted(dest.iterdir()) if f.is_file()})


def run_forks(out):
    require(out.parent==(RESULTS/ROUND).resolve(),"Expected a new run folder in "+ROUND)
    weights = scheduler()
    stamp = sha256(weights).hexdigest()
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"identity.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],
         cwd=PROJECT,text=True).strip(),days=DAYS,hardware=HARDWARE,keys=KEYS,
         scheduler_archive=S_SHA,weight_sha256=stamp,updates=0,
         sources={f.name:digest(f) for f in sorted(Path(__file__).parent.glob("environment_b*")) if f.is_file()}))
    for h in HARDWARE:
        spec,hw,effective = inputs(h)
        root = out/str(h)
        root.mkdir()
        lib,delay = compile_probe(root/"build",hw,effective,transfer=True)
        lib.eb_run.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*7
        lib.eb_bind.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]
        lib.eb_split.argtypes = [ct.c_int,ct.c_int,ct.c_char_p]
        lib.eb_bind.restype = lib.eb_split.restype = None
        base = paths(hw,delay)["chain"][0]
        keep = np.repeat(base[None],TOTAL,axis=0)
        for day in DAYS:
            for key in KEYS:
                dest = root/f"day{day}"/str(key)
                dest.mkdir(parents=True)
                print("START",h,day,key,flush=True)
                data = tape(spec,hw,key,dest,day=day,periods=TOTAL)
                batch,offsets,rates,request_hash = data
                if h!=HARDWARE[0]:
                    other = out/str(HARDWARE[0])/f"day{day}"/str(key)/"input.json"
                    require(request_hash==json.loads(other.read_text())["abi_sha256"],"Different external inputs")
                checkpoint = dest/"fork.chk"
                prefix = warm(lib,hw,data,weights,keep,checkpoint)
                identity = digest(checkpoint)
                ends,raw,ticks,hosts=prefix
                left = int(offsets[CUT-1])
                done = np.flatnonzero(ends[left:]>0)+left
                busy = (raw[-1,148:180]-raw[-2,148:180])/hw["cpu_CU_s"]/H
                y,info = candidate(base,hw,delay,batch[done],hosts[done],busy)
                early = np.repeat(y[None],TOTAL,axis=0)
                move = keep.copy()
                move[CUT:] = y
                plans = dict(keep=keep,move=move,early=early)
                dump(dest/"decision.json",dict(**info,checkpoint_sha256=identity,active=int(raw[-1,146]),
                     observed=len(done),old=np.packbits(base).tobytes().hex(),new=np.packbits(y).tobytes().hex()))
                with ThreadPoolExecutor(max_workers=3) as pool:
                    jobs = [pool.submit(continuation,lib,hw,dest,data,weights,n,x,
                            prefix if n!="early" else None,checkpoint) for n,x in plans.items()]
                    run = dict(zip(plans,[job.result() for job in jobs]))
                require(digest(checkpoint)==identity and sha256(weights).hexdigest()==stamp,"State changed")
                verify(dest,data,hw,day,run,prefix)
                print("PASS",h,day,key,flush=True)
                del prefix,data,batch,ends,hosts,ticks
    dump(out/"receipt.json",dict(physical_gs=len(HARDWARE)*len(DAYS)*len(KEYS)*(CUT+2*AFTER+TOTAL),
         hashes={f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob("hashes.json"))}))
