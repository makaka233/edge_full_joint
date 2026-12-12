"""City E: isolate inter-stage tensor interfaces, retaining the original native runtime."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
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
from .environment_b import dump, table
from .environment_b_build import compile_probe
from .environment_b_design import legal
from .environment_b_pair import require, scheduler, S_SHA, ROW
from .prototype_build import certify
from .prototype_profile import make_profile, ROUND as BASE

ROUND = "NATIVE7200_CITY_E_20261212"
SPEC = CONFIG/"city_e.json"
REFERENCE = RESULTS/BASE/"study"
ARMS = ("keep", "split5", "uneven", "exchange", "back", "early")
CASES = ((9,20261221), (12,20261222))
HARDWARE = (2026122301, 2026122302)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def checked(p, expected):
    require(digest(p) == expected, f"Identity mismatch {p.name}")
    return read(p)


def reference():
    spec = read(SPEC)
    require(spec["schema"] == "city-e-dense-v1" and spec["envelope_bytes"] == 32 and
            spec["share_pct"] == [10,30], "Interface protocol")
    receipt = checked(REFERENCE/"receipt.json", spec["receipt_sha256"])
    require(receipt["commit"] == "62759a246e25baf672ac578c7dc6f0f27f480b66" and
            receipt["physical_gs"] == 332, "Expected registered D run")
    return spec,receipt["hashes"]


def change_interfaces(hw, spec):
    original = read(CONFIG/"city_workloads.json")["services"]
    replacements = {(i["service"], i["after"]):i for i in spec["interfaces"]}
    require(len(replacements)==len(spec["interfaces"])==9, "Missing or duplicate tensor")
    ledger=[]
    for sid,(service,chain) in enumerate(zip(original,hw["services"],strict=True)):
        for j,(prev,stage) in enumerate(zip(chain,chain[1:]),1):
            old=hw["input_Mbit"][stage]
            require(hw["output_Mbit"][prev] == old, "Unmatched interface")
            row=dict(service=sid,after=j,src=prev,dst=stage,old_Mbit=old)
            entry=replacements.pop((service["name"],j),None)
            if entry:
                shape=entry["shape"]
                require(entry["dtype"] in ("float16","float32") and shape and
                        all(type(x) is int and x>0 for x in shape), "Invalid tensor")
                dtype=np.dtype(entry["dtype"]).newbyteorder("<")
                # Byte-contract check only. This is not a model inference.
                size=int(np.prod(shape,dtype=object))*dtype.itemsize
                require(0 < size <= 8*1024**2, "Unexpected prototype allocation")
                tensor=np.arange(size//dtype.itemsize,dtype="u4").astype("u1").astype(dtype).reshape(shape)
                payload=bytes(spec["envelope_bytes"])+tensor.tobytes()
                require(len(payload)==32+size and np.array_equal(tensor,
                        np.frombuffer(payload,dtype=dtype,offset=32).reshape(shape)), "Tensor packing")
                new=len(payload)*8e-6
                hw["output_Mbit"][prev]=hw["input_Mbit"][stage]=new
                row.update(name=entry["name"],shape="x".join(map(str,shape)),dtype=entry["dtype"],
                           packed_bytes=len(payload),synthetic_sha256=sha256(payload).hexdigest(),new_Mbit=new)
            else:
                row.update(name="unchanged",shape="",dtype="",packed_bytes=round(old/8e-6),
                           synthetic_sha256="",new_Mbit=old)
            ledger.append(row)
    require(not replacements and len(ledger)==18, "Unknown or non-intermediate interface")
    return ledger


def controls(h,k,hw,refs):
    relative = f"{h}/{k}/hashes.json"
    src = REFERENCE/str(h)/str(k)
    seals = checked(src/"hashes.json",refs[relative])
    raw = checked(src/"plans.json",seals["plans.json"])
    plans = {a:np.array([np.unpackbits(np.frombuffer(bytes.fromhex(s),dtype="u1"))
                        for s in raw[a]],dtype=bool).reshape(12,28,32) for a in ARMS}
    old,new=plans["keep"][0],plans["early"][0]
    require(np.count_nonzero(old!=new)==4 and all(legal(x,hw) for arm in plans.values() for x in arm),
            "Unmatched controls or capacity")
    for name,seq in plans.items():
        for i,x in enumerate(seq):
            expected = seq[0] if name in ("keep","early","uneven","split5") else (
                new if i>=5 and (name=="exchange" or i<9) else old)
            require(np.array_equal(x,expected), "Wrong D schedule")
    return plans, seals


def probe(lib,delay,hw,dest,*,reserve_probe_hosts=False):
    """Force each boundary over two known paths, check isolation and accounting."""
    ptr=ct.c_void_p
    lib.fast_create.argtypes=[ct.c_int]
    lib.fast_create.restype=ptr
    lib.fast_destroy.argtypes=[ptr]
    lib.fast_destroy.restype=None
    lib.fast_add_arrivals.argtypes=[ptr,ptr,ct.c_int]
    lib.fast_set_layout.argtypes=[ptr,ptr]
    lib.fast_advance.argtypes=[ptr,ct.c_double]
    results=[]
    for sid,chain in enumerate(hw["services"]):
        for j,k in enumerate(chain[1:],1):
            for u,v in ((8,0),(0,25)):
                assign=np.array([u]*j+[v]*(len(chain)-j))
                x=np.eye(28,32,dtype="u1")
                if reserve_probe_hosts:
                    # Keep unrelated test stages off both endpoints, one per free site.
                    x.fill(0)
                    others = [i for i in range(28) if i not in chain]
                    free = [n for n in range(32) if n not in (u,v)]
                    x[others,free[:len(others)]] = 1
                x[chain]=0
                x[chain,assign]=1
                require(legal(x.astype(bool),hw),"Probe layout capacity")
                ticks=np.zeros((3,2))
                hosts=np.zeros(3,dtype="u1")
                req=np.zeros(1,dtype=ROW)
                req["ap"],req["service"]=u,sid
                engine=lib.fast_create(0)
                require(engine,"Engine unavailable")
                try:
                    lib.eb_bind(ticks.ctypes.data,hosts.ctypes.data,1)
                    require(lib.fast_set_layout(engine,x.ctypes.data)==0 and
                            lib.fast_add_arrivals(engine,req.ctypes.data,1)==0 and
                            lib.fast_advance(engine,1.50001)==0, "Cross-host probe")
                finally:
                    lib.eb_bind(None,None,0)
                    lib.fast_destroy(engine)
                target=hw["input_Mbit"][k]*delay[u,v]
                actual=ticks[j,1]-ticks[j,0]
                require(np.array_equal(hosts[:len(chain)],assign+1) and target>0 and
                        abs(actual-target)<1e-9,"Intermediate wire time or stage order")
                results.append(dict(service=sid,after=j,src=u,dst=v,expected_s=target,actual_s=actual))
    table(dest/"inter_probe.csv",results)


def reuse_static(source,folder,plans,data,weights):
    """Recover only the six finished paths from the interrupted, sealed-spec run."""
    require(source.parent==RESULTS/ROUND and read(source/"identity.json")["commit"]==
            "61f1ac350efc6ee9b6ade139f89970d26167c45c", "Unexpected source for recovery")
    root=source/folder.parent.name
    previous=root/folder.name
    require(read(root/"scenario.json")==read(folder.parent/"scenario.json") and
            read(previous/"plans.json")==read(folder/"plans.json") and
            read(previous/"input.json")==read(folder/"input.json") and
            read(source/"scheduler.json")["s24"]==sha256(weights).hexdigest() and
            digest(previous/"requests.npy")==digest(folder/"requests.npy"),"Failed run mismatch")
    prior=read(root/"build/receipt.json")
    current=read(folder.parent/"build/receipt.json")
    for key in ("instrumented_kernel","compiled_api","compiled_probe","source_header","compiler","arguments"):
        require(prior[key]==current[key],"Different build inputs")
    lines=source.with_suffix(".log").read_text(encoding="utf16").splitlines()
    recovered={}
    for name in ("early","uneven","split5"):
        prefix=folder.name+" "+name+" "
        summary,=[json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
        require(summary["gs"]==12 and summary["request_sha256"]==data[3],"Wrong previous summary")
        for ext in (".jsonl","_terminal.npy","_ticks.npy","_hosts.npy"):
            key=name+ext
            shutil.copyfile(previous/key,folder/key)
            require(digest(previous/key)==digest(folder/key),"Failed evidence copy")
        rows=[json.loads(line) for line in (folder/(name+".jsonl")).read_text().splitlines()]
        for row in rows:
            del row["queues_300s"],row["utilization"]
        recovered[name]=summary,rows
    return recovered


def full_day(pool,folder,lib,city,plans,day,k,weights,reuse,*,arms=ARMS,demand_factory=None,
             prefixes=(("keep","exchange",5),("keep","back",5),("exchange","back",9))):
    from .city_value import tape, encode
    from .environment_b_fork import continuation
    from .environment_b_pair import compare_prefix, H
    from .prototype_city import seal
    from .prototype_demand import PrototypeDemand

    require(set(plans)==set(arms) and len(arms)==len(plans) and (not reuse or arms==ARMS),
            "Day arm identity")
    folder.mkdir()
    hw=city["hardware"]
    data=tape(city,day,k,12,folder,demand=demand_factory or PrototypeDemand)
    batch,offsets,_,stamp=data
    dump(folder/"plans.json",{name:[encode(x) for x in seq] for name,seq in plans.items()})
    recovered=reuse_static(reuse,folder,plans,data,weights) if reuse else {}
    print("START",folder.parent.name,k,"recovered",list(recovered),flush=True)
    jobs={name:pool.submit(continuation,lib,hw,folder,data,weights,name,plans[name],None,None)
          for name in arms if name not in recovered}
    results={name:recovered[name] if name in recovered else jobs[name].result() for name in arms}
    table(folder/"summary.csv",[s for s,_ in results.values()])
    table(folder/"periods.csv",[r for _,gs in results.values() for r in gs])

    def arr(arm,suffix):
        return np.load(folder/(arm+"_"+suffix+".npy"),mmap_mode="r")
    boundaries={}
    for a,b,cut in prefixes:
        report=compare_prefix(batch["t"],arr(a,"terminal"),arr(b,"terminal"),cut*H)
        require(report["in_flight"]==results[a][1][cut-1]["active"],"In-flight count")
        for field in ("hosts","ticks"):
            n=offsets[cut]
            x=arr(a,field)[:n]
            y=arr(b,field)[:n]
            if field=="ticks":
                x,y=np.where(x<=cut*H,x,0),np.where(y<=cut*H,y,0)
            else:
                x,y=(np.where(arr(z,"ticks")[:n,:,0]<=cut*H,v,0) for z,v in ((a,x),(b,y)))
            require(np.array_equal(x,y),"Prefix stage history")
        require([dict(r,arm=b) for r in results[a][1][:cut-1]]==results[b][1][:cut-1],
                "Settled history changed")
        boundaries[a+"_"+b]=report
    dump(folder/"boundaries.json",boundaries)
    if reuse:
        old=reuse/folder.parent.name/folder.name
        prefix=np.load(old/"keep_terminal.npy",mmap_mode="r")
        now=arr("keep","terminal")
        require(np.array_equal(prefix,np.where(abs(now)<=5*H,now,0)), "Cold replay vs interrupted run")
    count=int(offsets[12])
    actual=dict(gs=12*len(arms),requests=count*len(arms),unique=count,tail=len(batch)-count,fingerprint=stamp,
                arms=list(arms),recovered=list(recovered),fresh_gs=12*len(jobs))
    dump(folder/"execution.json",actual)
    print("SIMULATED",folder.parent.name,k,flush=True)
    seal(folder,hw,plans)
    return actual


def run(out,mode,reuse=None):
    spec,refs=reference()
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
    code=Path(__file__).parent
    files={PROJECT/"research"/ROUND/"PROTOCOL.md",SPEC,PROJECT/"scripts/native_7200s.py",
           Path(__file__),*[PROJECT/n for n in read(REFERENCE/"identity.json")["sources"]]}
    dump(out/"identity.json", dict(commit=sha,mode=mode,python=sys.version,numpy=np.__version__,
         base_receipt=spec["receipt_sha256"], files={p.relative_to(PROJECT).as_posix():digest(p)
                                                    for p in sorted(files)}))
    check=audit()
    require(check["status"]=="PASS","Reference configuration mismatch")
    os.environ["ZIG_GLOBAL_CACHE_DIR"]=str(out.parent/"zig_global")
    os.environ["ZIG_LOCAL_CACHE_DIR"]=str(out.parent/"zig_local")
    prepared={}
    libs={}
    for h in HARDWARE:
        root=out/str(h)
        root.mkdir()
        city=make_profile(h)
        baseline=checked(REFERENCE/str(h)/"scenario.json",refs[f"{h}/scenario.json"])
        require(city==baseline,"Changed D baseline")
        hw=city["hardware"]
        ledger=change_interfaces(hw,spec)
        city["interface_protocol"]=spec
        dump(root/"scenario.json",city)
        table(root/"interfaces.csv",ledger)
        for day,k in CASES:
            plans,seals=controls(h,k,hw,refs)
            prepared[h,k]=city,plans,seals
        if mode!="preflight":
            build=root/"build"
            lib,delay=compile_probe(build,hw,check["effective_configuration"],transfer=True,prototype=True)
            certify(lib,delay,hw,build)
            probe(lib,delay,hw,build)
            libs[h]=lib
            print("CROSS-HOST PROBES PASS",h,flush=True)
    if mode!="run":
        print("PASS",mode,sha)
        return
    require(shutil.disk_usage(out).free>12*1024**3,"Insufficient free space")
    weights=scheduler()
    identity=checked(REFERENCE/"scheduler.json",refs["scheduler.json"])
    require(identity==dict(archive=S_SHA,s24=sha256(weights).hexdigest(),
            resource_prior=True,epsilon=0,updates=0),"Different scheduler")
    dump(out/"scheduler.json",identity)
    total=clients=fresh=duplicate=0
    unique={}
    with ThreadPoolExecutor(max_workers=6) as pool, ThreadPoolExecutor(max_workers=2) as groups:
        for h in HARDWARE:
            jobs={}
            for day,k in CASES:
                city,plans,seals=prepared[h,k]
                folder=out/str(h)/str(k)
                jobs[k]=groups.submit(full_day,pool,folder,libs[h],city,plans,day,k,weights,
                                      reuse if h==HARDWARE[0] else None)
            for k,j in jobs.items():
                count=j.result()
                folder=out/str(h)/str(k)
                src=REFERENCE/str(h)/str(k)
                seals=prepared[h,k][2]
                require(checked(src/"input.json",seals["input.json"])==read(folder/"input.json")
                        and digest(folder/"requests.npy")==seals["requests.npy"],"Different tape")
                old=checked(src/"verified.json",seals["verified.json"])
                now=read(folder/"verified.json")
                require(old["work_by_host_sha256"]==now["work_by_host_sha256"] and
                        all(now["arms"][a]["layout_sha256"]==old["arms"][a]["layout_sha256"]
                            for a in ARMS),"Unpaired work or deployment")
                require(unique.setdefault(k,count["unique"])==count["unique"],"Demand budget")
                total+=count["gs"]
                clients+=count["requests"]
                fresh+=count["fresh_gs"]
                if count["recovered"]:
                    duplicate+=sum(r["count"] for r in read(folder/"input.json")["records"][:5])
    require(total==288 and fresh==(216 if reuse else 288) and sha256(weights).hexdigest()==identity["s24"],
            "Budget or model")
    paths=[p for p in sorted(out.rglob("*")) if p.is_file() and
           (len(p.relative_to(out).parts)<3 or p.name in
            ("checks.json","receipt.json","inter_probe.csv","hashes.json"))]
    dump(out/"receipt.json",dict(commit=sha,physical_gs=total,physical_requests=clients,
         distinct_target_requests=sum(unique.values()),updates=0, fresh_gs=fresh,
         prior_attempt_gs=82 if reuse else 0, repeated_prefix_gs=10 if reuse else 0,
         additional_prefix_arrivals=duplicate,
         hashes={p.relative_to(out).as_posix():digest(p) for p in paths}))
    print("COMPLETE",sha,total,clients,flush=True)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reuse",type=Path,help="Existing interrupted E run from 61f1ac35")
    group=parser.add_mutually_exclusive_group(required=True)
    for label in ("preflight","probe","run"):
        group.add_argument("--"+label,dest="mode",action="store_const",const=label)
    group.add_argument("--review",type=Path)
    args=parser.parse_args()
    require(not args.reuse or args.mode=="run","--reuse requires --run")
    out=args.output.resolve()
    require(out.parent==(RESULTS/ROUND).resolve(),"Fresh output directory under "+ROUND+" required")
    out.mkdir(exist_ok=False,parents=True)
    if args.review:
        from .city_e_review import review
        review(args.review.resolve(),out)
    else:
        run(out,args.mode,args.reuse.resolve() if args.reuse else None)


if __name__=="__main__":
    main()
