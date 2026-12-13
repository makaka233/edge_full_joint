"""City D engineering tests and an explicit isolated urban D learning probe."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from ..configuration import audit, digest
from ..paths import CONFIG, PROJECT, RESULTS
from .city_value import tape, encode
from .environment_b import dump, table
from .environment_b_build import compile_probe
from .environment_b_design import legal
from .environment_b_fork import warm, continuation, CUT
from .environment_b_pair import scheduler, compare_prefix, S_SHA, H, require
from .parameter_history import _verified, SOURCE
from .parameter_study import PREFLIGHT
from .prototype_build import bind, certify
from .prototype_demand import PrototypeDemand
from .prototype_layouts import static_layouts, exchange
from .prototype_profile import make_profile, ROUND
from .prototype_verify import verify

SCALAR="scalar"
N=12
BACK=9
ARMS=("keep","exchange","back","early","uneven","pinned","split5")


def identity(out,mode):
    files=[*CONFIG.glob("city_d*.json"), CONFIG/"environment_c.json",
           CONFIG/"city_infrastructure.json",CONFIG/"city_workloads.json",
           PROJECT/"scripts/native_7200s.py", PROJECT/"research"/ROUND/"PROTOCOL.md"]
    for pattern in ("prototype_*","city_demand.py","city_profile.py","city_value.py",
                    "city_verify.py","environment_b*","parameter_history.py","parameter_study.py"):
        files.extend(f for f in Path(__file__).parent.glob(pattern) if f.is_file())
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
    dump(out/"identity.json",dict(commit=sha,mode=mode,python=sys.version,numpy=np.__version__,
         sources={f.relative_to(PROJECT).as_posix():digest(f) for f in sorted(files)}))
    return sha


def maps_for(hw):
    m=static_layouts(hw)
    code=_verified(SOURCE/"preflight.json",PREFLIGHT)["split5"]["matrix"]
    m["split5"]=np.unpackbits(np.frombuffer(bytes.fromhex(code),dtype="u1")).reshape(28,32).astype(bool)
    require(all(legal(x,hw) for x in m.values()),"Prototype coverage or capacity")
    require(all((m["whole5"][chain]==m["whole5"][chain[0]]).all() for chain in hw["services"]),
            "First-host control requires co-location")
    return m


def plan_for(hw, maps, data, prefix, replay):
    ends,raw,_,hosts=prefix
    batch, offsets, _, _=data
    start=int(offsets[CUT-1])
    observed=np.flatnonzero(ends[start:] > 0)+start
    util=(raw[-1,148:180]-raw[-2,148:180])/hw["cpu_CU_s"]/H
    require((ends[observed]<=CUT*H).all(),"Decision used unsettled requests")
    old=maps["whole5"]
    new,info=exchange(hw,old,batch[observed],hosts[observed],util)
    info.update(observed=int(len(observed)),active=int(raw[-1,146]),
                applied_after=CUT,restore_after=BACK,old=encode(old),new=encode(new))
    plans={}
    for name in ARMS:
        x=maps.get(name,old)
        path=np.repeat(x[None],N,axis=0)
        if name=="exchange":
            path[CUT:]=new
        elif name=="early":
            path[:]=new
        elif name=="back":
            path[CUT:BACK]=new
        plans[name]=path
    if replay:
        plans["replay"]=plans["keep"].copy()
    return plans,info


def run_group(pool,folder,lib,city,maps,cohort,weights,*,scalar=False,replay=False):
    folder.mkdir(parents=True,exist_ok=False)
    hw=city["hardware"]
    data=tape(city,cohort["day"],cohort["key"],N,folder,demand=PrototypeDemand)
    batch,offsets,_,fingerprint=data
    start=np.repeat(maps["whole5"][None],N,axis=0)
    checkpoint=folder/"fork.chk"
    shared=()
    prefix=None
    if scalar:
        plans={SCALAR:start}
    else:
        prefix=warm(lib,hw,data,weights,start,checkpoint)
        shared=("keep","exchange","back")
        plans,decision=plan_for(hw,maps,data,prefix,replay)
        signature=digest(checkpoint)
        dump(folder/"decision.json",dict(checkpoint=signature,**decision))
    dump(folder/"plans.json",{a:[encode(x) for x in xs] for a,xs in plans.items()})
    print("START",folder.parent.name,folder.name,list(plans),flush=True)

    def execute(name):
        if not scalar:
            lib.pd_pin_chain(int(name=="pinned"))
        try:
            return continuation(lib,hw,folder,data,weights,name,plans[name],
                                prefix if name in shared else None,checkpoint)
        finally:
            if not scalar:
                lib.pd_pin_chain(0)

    jobs={name:pool.submit(execute,name) for name in plans}
    results={name:j.result() for name,j in jobs.items()}
    table(folder/"summary.csv",[s for s,_ in results.values()])
    table(folder/"periods.csv",[r for _,gs in results.values() for r in gs])
    if not scalar:
        require(digest(checkpoint)==signature,"Fork changed")
        def logged(arm,suffix="terminal"):
            return np.load(folder/(arm+"_"+suffix+".npy"),mmap_mode="r")
        keep=logged("keep")
        boundaries={a:compare_prefix(batch["t"],keep,logged(a),CUT*H) for a in ("exchange","back")}
        boundaries["restore"]=compare_prefix(batch["t"],logged("exchange"),logged("back"),BACK*H)
        require(boundaries["exchange"]["in_flight"]==decision["active"],"Wrong fork")
        if replay:
            for suffix in ("terminal","ticks","hosts"):
                require(np.array_equal(logged("keep",suffix),logged("replay",suffix)),
                        "Checkpoint didn't reproduce uninterrupted "+suffix)
            require(results["keep"][1]==[dict(g,arm="keep") for g in results["replay"][1]],
                    "Checkpoint accounting mismatch")
        nodes=logged("pinned","hosts")
        require(not ((nodes>0)&(nodes!=nodes[:,:1])).any(),"Pinned action changed host")
        dump(folder/"boundaries.json",boundaries)
    count=int(offsets[N])
    actual=dict(gs=N*len(plans)-(0 if scalar else 2*CUT),
                requests=count*len(plans)-(0 if scalar else 2*int(offsets[CUT])),
                unique=count,tail=len(batch)-count,fingerprint=fingerprint,arms=list(plans))
    dump(folder/"execution.json",actual)
    print("SIMULATED",folder.parent.name,folder.name,actual["gs"],flush=True)
    seal(folder,hw,plans)
    return actual


def seal(folder,hw,plans):
    receipt=verify(folder,hw,plans)
    require(receipt["status"]=="PASS","Verification incomplete")
    dump(folder/"hashes.json",{f.name:digest(f) for f in sorted(folder.iterdir()) if f.is_file()})
    print("VERIFIED",folder.parent.name,folder.name,flush=True)

def prepare(out):
    base=make_profile()
    spec=base["protocol"]
    require((spec["periods"],spec["exchange_after"],spec["restore_after"])==(N,CUT,BACK),
            "Unregistered decision calendar")
    require(spec["cohorts"]==[dict(day=9,key=20261221),dict(day=12,key=20261222)]
            and spec["hardware_keys"]==[2026122301,2026122302],"Unregistered random keys")
    cases={SCALAR:base, **{str(k):make_profile(k) for k in spec["hardware_keys"]}}
    prepared={}
    for label,city in cases.items():
        hw=city["hardware"]
        folder=out/label
        folder.mkdir()
        maps=maps_for(hw)
        dump(folder/"scenario.json",city)
        dump(folder/"controls.json",{k:dict(matrix=encode(x),replicas=x.sum(1).tolist())
                                    for k,x in maps.items()})
        prepared[label]=(city,maps)
    require(cases[str(spec["hardware_keys"][0])]["hardware"]["execution_profile"]!=
            cases[str(spec["hardware_keys"][1])]["hardware"]["execution_profile"],"Same execution profiles")
    return prepared


def simulate(out,mode):
    out=out.resolve()
    require(out.parent==(RESULTS/ROUND).resolve(),"Use a fresh folder under "+ROUND)
    out.mkdir(parents=True,exist_ok=False)
    sha=identity(out,mode)
    prepared=prepare(out)
    check=audit()
    require(check["status"]=="PASS","Reference environment changed")
    if mode=="preflight":
        print("INPUTS VERIFIED",sha)
        return
    root=out.parent
    os.environ["ZIG_GLOBAL_CACHE_DIR"]=str(root/"zig_global")
    os.environ["ZIG_LOCAL_CACHE_DIR"]=str(root/"zig_local")
    if mode=="run":
        require(shutil.disk_usage(out).free>12*1024**3,"Need free space for stage traces")
        weights=scheduler()
        wsha=sha256(weights).hexdigest()
        dump(out/"scheduler.json",dict(archive=S_SHA,s24=wsha,resource_prior=True,epsilon=0,updates=0))
    libs={}
    for label,(city,_) in prepared.items():
        path=out/label/"build"
        hw=city["hardware"]
        lib,delay=compile_probe(path,hw,check["effective_configuration"],
                                transfer=True,prototype=label!=SCALAR)
        if label!=SCALAR:
            certify(lib,delay,hw,path)
        else:
            bind(lib)
        libs[label]=lib
        print("BUILT",label,flush=True)
    if mode=="probe":
        print("PROBES VERIFIED",sha)
        return
    totals=dict(gs=0,requests=0)
    seen={}
    # Separate queues, bounded outer concurrency, thread-local hooks.
    with ThreadPoolExecutor(max_workers=6) as pool, ThreadPoolExecutor(max_workers=2) as groups:
        for label,(city,maps) in prepared.items():
            jobs={}
            for i,cohort in enumerate(city["protocol"]["cohorts"]):
                k=str(cohort["key"])
                jobs[k]=groups.submit(run_group,pool,out/label/k,libs[label],city,maps,cohort,weights,
                    scalar=label==SCALAR,replay=(label=="2026122301" and i==0))
            for k,j in jobs.items():
                row=j.result()
                pair=(row["fingerprint"],row["unique"])
                require(seen.setdefault(k,pair)==pair,"Unpaired exogenous stream")
                for name in totals:
                    totals[name]+=row[name]
    require(len(seen)==2 and totals["gs"]==332 and sha256(weights).hexdigest()==wsha,
            "Budget, pairing or scheduler identity")
    files=sorted(f for f in out.rglob("*.json") if len(f.relative_to(out).parts)<3
                 or f.name in ("hashes.json","receipt.json","checks.json"))
    result=dict(commit=sha,physical_gs=totals["gs"],physical_requests=totals["requests"],
                distinct_target_requests=sum(v[1] for v in seen.values()),updates=0,
                hashes={p.relative_to(out).as_posix():digest(p) for p in files})
    dump(out/"receipt.json",result)
    print("COMPLETE",totals,flush=True)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    for label in ("preflight","probe","run"):
        group.add_argument("--"+label,dest="mode",action="store_const",const=label)
    group.add_argument("--review",type=Path)
    urban=parser.add_mutually_exclusive_group()
    urban.add_argument("--urban-d-learning", action="store_true")
    urban.add_argument("--urban-d-holdout", action="store_true")
    urban.add_argument("--urban-d-v3", action="store_true")
    urban.add_argument("--urban-d-v3-locked", action="store_true")
    urban.add_argument("--urban-d-v4", action="store_true")
    urban.add_argument("--urban-d-v5", action="store_true")
    urban.add_argument("--urban-d-v6", action="store_true")
    parser.add_argument("--forecast", type=Path)
    args=parser.parse_args()
    if args.forecast and not args.urban_d_v6:
        parser.error("--forecast requires --urban-d-v6")
    if args.urban_d_v6:
        if args.mode not in ("preflight", "run") or (args.mode == "run") != bool(args.forecast):
            parser.error("Urban D V6 needs --preflight or --run --forecast <locked preflight>")
        from .urban_v6 import run
        return run(args.output.resolve(), args.forecast.resolve() if args.forecast else None)
    if args.urban_d_v5:
        if args.mode == "probe":
            parser.error("Urban D V5 supports --preflight or --run")
        from .urban_v5 import run
        return run(args.output.resolve(), preflight=args.mode == "preflight")
    if args.urban_d_v4:
        if args.mode == "probe":
            parser.error("Urban D V4 supports --preflight or --run")
        from .urban_v4 import run
        return run(args.output.resolve(), preflight=args.mode == "preflight")
    if args.urban_d_learning or args.urban_d_holdout or args.urban_d_v3 or args.urban_d_v3_locked:
        if args.mode != "run":
            parser.error("Urban D runs require --run")
        if args.urban_d_v3 or args.urban_d_v3_locked:
            from .urban_v3 import run
            return run(args.output.resolve(),locked_only=args.urban_d_v3_locked)
        elif args.urban_d_holdout:
            from .urban_value_holdout import run
        else:
            from .urban_value import run
        run(args.output.resolve())
    elif args.review is not None:
        from .prototype_report import review
        review(args.review.resolve(),args.output.resolve())
    else:
        simulate(args.output,args.mode)


if __name__=="__main__":
    main()
