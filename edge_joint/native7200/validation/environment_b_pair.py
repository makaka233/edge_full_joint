"""First-day Env B paired physics study. Fixed budget, no training or model writes."""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from ..configuration import digest
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_build import ROUND, PREVIEW, compile_probe, inputs
from .environment_b_demand import Demand, H
from .environment_b_design import designs, fees, legal

N = 12
S_FILE = RESULTS/"NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt"
S_SHA = "fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d"
ROW = np.dtype([("t","<f8"),("id","<i4"),("uid","<i8"),("ap","<i4"),("service","<i4")],align=True)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def scheduler():
    import torch
    from edge_s.native7200 import DuelingS24
    require(digest(S_FILE)==S_SHA, "Historical scheduler archive identity mismatch")
    with torch.serialization.safe_globals([np.ndarray,np.dtype,np._core.multiarray._reconstruct,
                                           np.dtypes.BoolDType,np.dtypes.Float64DType,np.dtypes.Float32DType]):
        sd = torch.load(S_FILE,map_location="cpu",weights_only=True)["late_S"]
    s = DuelingS24()
    s.load_state_dict(sd,strict=True)
    s.eval()
    keys = ["encoder.0","encoder.2","advantage.0","advantage.2"]
    w = np.concatenate([sd[k+"."+field].numpy().flatten() for k in keys for field in ("weight","bias")])
    require(w.dtype==np.float32 and w.shape==(14081,) and np.isfinite(w).all(),"Invalid S")
    return w


def tape(spec, hw, key, dest, *, day=0, periods=N):
    dem = Demand(spec,key)
    stage_service = np.repeat(np.arange(10),[len(s) for s in hw["services"]])
    rates = np.empty((periods,28),float)
    h = sha256()
    blocks, ids = [], []
    cursor = 0
    expected = json.loads((PREVIEW/f"demand_{key}.json").read_text())["prefix_sha256"]
    for p in range(periods+1):
        step = day*N+p
        rows = dem.requests(step)
        if p==periods:
            rows = rows[rows["seconds"] < step*H+1.50001]
        else:
            now = dem.snapshot(dem.interval(step),step*H)[0].sum(0)
            rates[p] = now[stage_service]*hw["work_CU"]
        h.update(rows.tobytes())
        if p==1 and day==0:
            require(h.hexdigest()==expected,"Four-hour source prefix changed")
        block = np.zeros(len(rows),dtype=ROW)
        block["id"] = np.arange(cursor,cursor+len(rows))
        block["t"],block["uid"],block["ap"],block["service"] = (
            rows[field] for field in ("seconds","uid","ap","service"))
        block["t"] -= day*N*H
        require((np.diff(block["t"])>=0).all() and (block["t"]>=p*H).all()
                and (block["t"]<(p+1)*H).all(),"Arrival clock mismatch")
        blocks.append(block)
        ids.append(dict(gs=p+1,tail=p==periods,first=cursor,count=len(rows),
                        sha256=sha256(rows.tobytes()).hexdigest()))
        cursor+=len(rows)
    batch = np.zeros(cursor,dtype=ROW)
    for entry,block in zip(ids,blocks):
        batch[entry["first"]:entry["first"]+len(block)] = block
    offsets = np.array([e["first"] for e in ids]+[cursor],dtype=np.int32)
    require(batch.itemsize==32 and batch.dtype.fields["uid"][1]==16,"Bad ABI")
    stamp = sha256(batch).hexdigest()
    dump(dest/"input.json",dict(key=key,records=ids,abi_sha256=stamp,stage_pressure_CU_s=rates.tolist(),
                                external_sha256=h.hexdigest(),first_four_hours=expected if not day else None,
                                **({"day_offset":day} if day else {})))
    np.save(dest/"requests.npy",batch,allow_pickle=False)
    return batch,offsets,rates,stamp


def stats(delay):
    valid = delay[delay>=0]
    return dict(arrived=len(delay),completed=len(valid),timeouts=len(delay)-len(valid),
                completed_ms=float(valid.mean()*1000) if len(valid) else None,
                p99_completed_ms=float(np.quantile(valid,.99)*1000) if len(valid) else None,
                penalized_ms=float(np.where(delay<0,11.5,delay).mean()*1000))


def arm(lib, hw, dest, data, weights, name, layouts, *, prefix=None):
    started = time.perf_counter()
    batch,offsets,rates,stamp = data
    n=len(rates)
    require(all(legal(x,hw) for x in layouts) and layouts.shape==(n,28,32),"Layout infeasible")
    require(sha256(batch).hexdigest()==stamp and layouts.flags.c_contiguous,"Input identity")
    ends = np.zeros(len(batch),float)
    raw = np.zeros((n,144+4+168),float)
    if prefix is not None:
        old_ends,old_raw=prefix
        ends[:len(old_ends)]=old_ends
        raw[:len(old_raw)]=old_raw
    scores = np.zeros((n,6),float)
    tail = np.zeros(3,float)
    rc = lib.eb_run(batch.ctypes.data,offsets.ctypes.data,n,layouts.ctypes.data,weights.ctypes.data,
                    rates.ctypes.data,ends.ctypes.data,raw.ctypes.data,scores.ctypes.data,tail.ctypes.data)
    np.save(dest/f"{name}_terminal.npy",ends,allow_pickle=False)
    require(rc==0 and sha256(batch).hexdigest()==stamp,"Engine or request identity failure")
    count = int(offsets[n])
    signed = ends[:count]
    dt = abs(signed)-batch["t"][:count]
    require((signed!=0).all() and (dt>=0).all() and (dt<=1.50000001).all(),"Missing or late terminal")
    require(np.allclose(dt[signed<0],1.5,rtol=0,atol=1e-8),"Wrong timeout instant")
    delay = np.where(signed<0,-1.,dt)
    cap = np.r_[hw["cpu_CU_s"],np.repeat(hw["link_Mbps_each_direction"],2),np.full(32,hw["ap_Mbps"])]
    utilization = np.diff(raw[:,148:],axis=0,prepend=np.zeros((1,168)))/cap/H
    require(utilization.min()>=-1e-9 and utilization.max()<=1+1e-9,"Served work exceeds capacity")
    series = []
    with (dest/f"{name}.jsonl").open("x") as log:
        for p,x in enumerate(layouts):
            start,end = offsets[p:p+2]
            cohort = delay[start:end]
            row = stats(cohort)
            native = scores[p]
            require(tuple(native[:4])==(len(cohort),row["completed"],row["timeouts"],0),"Cohort count")
            require(abs(native[4]*1000-row["penalized_ms"])<1e-7 and
                    abs(native[5]-cohort[cohort>=0].sum())<1e-6,"Cohort sum")
            old = layouts[max(0,p-1)]
            holding,switch = fees(x,old,hw)
            q = raw[p,:144].reshape(24,6)[:,:5]
            row.update(gs=p+1,arm=name,replicas=int(x.sum()),changed_bits=int((x!=old).sum()),
                       holding=holding,switch=switch,reward_raw=-(10*native[4]+holding+switch),
                       active=int(raw[p,146]),stage_dispatches=int(raw[p,147]-(raw[p-1,147] if p else 0)),
                       work_error=raw[p,144],capacity_error=raw[p,145],
                       cpu_peak_util=utilization[p,:32].max(),wired_peak_util=utilization[p,32:136].max(),
                       cpu_queue_samples=q[:,0].mean(),wired_queue_samples=q[:,1].mean(),
                       terminal_sha256=sha256(signed[start:end]).hexdigest())
            series.append(row)
            log.write(json.dumps(dict(**row,queues_300s=q.tolist(),utilization=utilization[p].tolist()),
                                 allow_nan=False)+"\n")
    summary = stats(delay)
    summary.update(demand=int(dest.name),arm=name,gs=n,request_sha256=stamp,
                   holding=sum(r["holding"] for r in series),switch=sum(r["switch"] for r in series),
                   changes=sum(r["changed_bits"]>0 for r in series),
                   reward=sum(r["reward_raw"] for r in series),end_active=series[-1]["active"],
                   pending_target=0,tail_active=int(tail[2]),dispatches=int(raw[-1,147]),
                   max_work_error=max(tail[0],raw[:,144].max()),max_capacity_error=max(tail[1],raw[:,145].max()),
                   cpu_peak_util=utilization[:,:32].max(),wired_peak_util=utilization[:,32:136].max(),
                   seconds=time.perf_counter()-started)
    summary["total_cost"]=summary["holding"]+summary["switch"]
    require(summary["tail_active"]==int((ends[count:]==0).sum()),"End accounting mismatch")
    print(dest.name,name,json.dumps(summary),flush=True)
    return summary,series


def compare_prefix(t, base, switched, boundary):
    """End-time equality up to the decision; do not truncate crossing arrivals."""
    prior = t<boundary
    completed = prior & (np.abs(base)<=boundary)
    require(np.array_equal(completed,prior & (np.abs(switched)<=boundary)) and
            np.array_equal(base[completed],switched[completed]),"Pre-switch terminals diverged")
    active = np.flatnonzero(prior & ~completed)
    return dict(terminal_before=int(completed.sum()),in_flight=len(active),
                differing_after=int((base[active]!=switched[active]).sum()),
                crossing=[dict(id=int(i),arrival=t[i],base_end=base[i],switch_end=switched[i]) for i in active])


def recover_first(out, maps, data):
    """Read the first CPU run stopped by the arrival-vs-terminal assertion."""
    root = RESULTS/ROUND/"paired"
    src = root/"20261113"
    old = json.loads((root/"identity.json").read_text())
    new = json.loads((out/"identity.json").read_text())
    require(old["commit"]=="a38f808b6873854f135552d3dd9a5adfd8ccf413" and
            old["weight_sha256"]==new["weight_sha256"] and
            digest(root/"layouts.json")==digest(out/"layouts.json"),"First-run identity")
    receipts = [json.loads((path/"build/receipt.json").read_text()) for path in (root,out)]
    require(all(receipts[0][k]==receipts[1][k] for k in receipts[0] if k!="dll"),"Build inputs differ")
    batch,offsets,_,stamp = data
    require(digest(src/"input.json")==digest(out/src.name/"input.json"),"Different demand")
    lines = (root.parent/"paired.stdout.log").read_text(encoding="utf-16").splitlines()
    original = {s.split()[1]:json.loads(s.split(" ",2)[2]) for s in lines if s.startswith("20261113 ")}
    result = {}
    for name in maps:
        summary = original[name]
        require(summary["request_sha256"]==stamp,"Different first-run tape")
        rows = list(map(json.loads,(src/f"{name}.jsonl").read_text().splitlines()))
        require(len(rows)==N,"Incomplete first-run trajectory")
        ends = np.load(src/f"{name}_terminal.npy",allow_pickle=False)
        delay = np.where(ends<0,-1.,ends-batch["t"])
        for p,row in enumerate(rows):
            sl=slice(*offsets[p:p+2])
            require(sha256(ends[sl]).hexdigest()==row["terminal_sha256"],"Different terminals")
            require(all(row[k]==v for k,v in stats(delay[sl]).items()),"First-run metric mismatch")
        require(all(summary[k]==v for k,v in stats(delay[:offsets[N]]).items()),"First-run aggregate")
        keys = ("queues_300s","utilization")
        result[name]=(summary,[{k:v for k,v in row.items() if k not in keys} for row in rows])
    dump(out/"first_source.json",dict(first_commit=old["commit"],path=str(src.relative_to(PROJECT)),
         hashes={p.name:digest(p) for p in src.iterdir() if p.is_file()}))
    return result,src


def run(out,reuse_first=False):
    require(out.is_relative_to((RESULTS/ROUND).resolve()) and out!=(RESULTS/ROUND).resolve(),
            "Expected a fresh directory under runs/results/"+ROUND)
    spec,hw,effective = inputs()
    weights = scheduler()
    out.mkdir(parents=True,exist_ok=False)
    source = Path(__file__).parent
    dump(out/"identity.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
         source={p.name:digest(p) for p in sorted(source.glob("environment_b*")) if p.is_file()},
         scheduler_path=S_FILE.relative_to(PROJECT).as_posix(),scheduler_archive=S_SHA,
         weight_sha256=sha256(weights).hexdigest(),scheduler="late_S, prior on, epsilon zero",
         layout_activation="immediate",costs="original coefficients, Env B denominator",
         demand_keys=spec["demand_keys"],hardware=hw["key"],gs_per_path=N))
    lib,delay = compile_probe(out/"build",hw,effective)
    lib.eb_run.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*7
    maps = designs(hw,delay)
    dump(out/"layouts.json",{k:[np.packbits(x).tobytes().hex() for x in seq] for k,seq in maps.items()})
    all_rows,summary = [],[]
    for key in spec["demand_keys"]:
        dest = out/str(key)
        dest.mkdir()
        data = tape(spec,hw,key,dest)
        if reuse_first and key==20261113:
            result,src = recover_first(out,maps,data)
        else:
            src=dest
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = [pool.submit(arm,lib,hw,dest,data,weights,n,x) for n,x in maps.items()]
                result = dict(zip(maps,[job.result() for job in jobs]))
        a,b=[np.load(src/f"{name}_terminal.npy",allow_pickle=False) for name in ("base","switch")]
        prefix=compare_prefix(data[0]["t"],a,b,5*H)
        logs=[list(map(json.loads,(src/f"{n}.jsonl").read_text().splitlines())) for n in ("base","switch")]
        for p in range(5):
            for k in ("queues_300s","utilization","active","stage_dispatches","holding","switch"):
                require(logs[0][p][k]==logs[1][p][k],"Pre-switch state diverged: "+k)
        require(prefix["in_flight"]==logs[0][4]["active"],"Boundary active count")
        dump(dest/"boundary.json",prefix)
        for row,series in result.values():
            summary.append(row)
            all_rows.extend(dict(demand=key,**item) for item in series)
        require(sha256(weights).hexdigest()==json.loads((out/"identity.json").read_text())["weight_sha256"],
                "Scheduler data changed")
    table(out/"summary.csv",summary)
    table(out/"periods.csv",all_rows)
    dump(out/"receipt.json",dict(physical_gs=len(all_rows),unique_requests=sum(r["arrived"] for r in summary if r["arm"]=="base"),
         reused_gs=4*N if reuse_first else 0,
         executed_requests=sum(r["arrived"] for r in summary),training_updates=0,
         hashes={p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file()}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-first",action="store_true",help="Recover archived first demand locally")
    mode.add_argument("--transfer",action="store_true",help="Run the registered multi-day transfer audit")
    mode.add_argument("--transfer-audit",type=Path,help="Read recorded resources and terminal times offline")
    mode.add_argument("--fork",action="store_true",help="48-hour same-checkpoint placement diagnostic")
    mode.add_argument("--fork-audit",type=Path,help="Offline accounting of placement branches")
    args=parser.parse_args()
    if args.fork_audit:
        from .environment_b_fork_audit import analyze
        analyze(args.fork_audit.resolve(),args.output.resolve())
    elif args.fork:
        from .environment_b_fork import run_forks
        run_forks(args.output.resolve())
    elif args.transfer_audit:
        from .environment_b_transfer_audit import analyze
        analyze(args.transfer_audit.resolve(),args.output.resolve())
    elif args.transfer:
        from .environment_b_transfer import run_transfer
        run_transfer(args.output.resolve())
    else:
        run(args.output.resolve(),args.reuse_first)
