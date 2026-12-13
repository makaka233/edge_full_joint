"""Zero-GS checks for a coupled stage / resource parameter design."""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ..configuration import digest
from ..paths import CONFIG, PROJECT, RESULTS
from . import parameter_history as history, parameter_payload
from .city_demand import CityDemand
from .city_profile import profile
from .city_value import idle_max
from .environment_b import dump, table
from .environment_b_build import routes
from .environment_b_design import legal, resources
from .environment_b_pair import require

ROUND = "NATIVE7200_PARAM_20261212"
PREFLIGHT = "515e725daf1ac12c4575f0f0e320004c4a0bb7c9492972ca6b563db2ba64e435"
TOL_MS = 1e-6


def replay(spec, out):
    """Regenerate absolute arrivals (including the tail), without a model or DLL."""
    receipt = history._verified(history.SOURCE/"receipt.json", history.PROOF)
    cases = []
    total = np.zeros((32,10), np.int64)
    for day, key in product((23,33), spec["demand_keys"]):
        group = f"day{day}/{key}"
        folder = history.SOURCE/group
        hashes = history._verified(folder/"hashes.json", receipt["hashes"][group+"/hashes.json"])
        doc = history._verified(folder/"input.json", hashes["input.json"])
        city = CityDemand(spec, key)
        external = sha256()
        records = doc["records"]
        require(len(records)==30 and doc["day_offset"]==day and doc["key"]==key, "Wrong cohort")
        count = 0
        for p, record in enumerate(records):
            step = day*12+p
            b = city.requests(step)
            if p == 29:
                b = b[b["seconds"] < step*7200+1.50001]
            require(record["first"]==count and len(b)==record["count"]
                    and record["tail"]==(p==29) and sha256(b).hexdigest()==record["sha256"],
                    f"Arrival mismatch {day}/{key}/{p}")
            external.update(b)
            if p < 29:
                index = 10*b["ap"].astype(int)+b["service"]
                total += np.bincount(index, minlength=320).reshape(32,10)
                count += len(b)
        require(external.hexdigest()==doc["external_sha256"], "Incomplete replay")
        cases.append(dict(day=day, key=key, target=count, tail=len(b), sha256=external.hexdigest()))
    table(out/"arrivals.csv", cases)
    return total


def enumerate_idle(hw, delay, mask):
    """Fastest fixed-host versus per-stage path, excluding queues, fees and downlink."""
    cpu = np.array(hw["cpu_CU_s"])
    work = np.array(hw["work_CU"])
    bits = np.array(hw["input_Mbit"])
    chain_only, separate = [], []
    for chain in hw["services"]:
        paths = np.array(list(product(*(np.flatnonzero(mask[k]) for k in chain))))
        fixed = (paths==paths[:, :1]).all(1)
        require(fixed.any(), "No common chain host")
        cost = (work[chain]/cpu[paths]).sum(1) + bits[chain[0]]/hw["ap_Mbps"]
        for j in range(1,len(chain)):
            cost += bits[chain[j]]*delay[paths[:,j-1], paths[:,j]]
        per_ap = cost[None,:] + bits[chain[0]]*delay[:, paths[:,0]]
        chain_only.append(per_ap[:,fixed].min(1))
        separate.append(per_ap.min(1))
    best = np.stack(separate,axis=1)
    np.testing.assert_allclose(best, idle_max(hw,delay,mask), rtol=0, atol=1e-11)
    return 1000*np.stack(chain_only,axis=1), 1000*best


def paths_and_rates(hw, delay, controls, counts, out):
    results, paths, rates = {}, [], []
    for label in ("whole4","whole5","relaxed"):
        mask = controls[label] if label!="relaxed" else np.ones((28,32),bool)
        same, split = enumerate_idle(hw,delay,mask)
        diff = same-split
        require(diff.min()>=-TOL_MS, "Same-host path lost")
        results[label] = dict(better=int((diff>TOL_MS).sum()), mean_ms=diff.mean(),
            max_ms=diff.max(), weighted_ms=np.average(diff, weights=counts),
            weighted_fraction=float(counts[diff>TOL_MS].sum()/counts.sum()),
            same_ms=np.average(same, weights=counts), stages_ms=np.average(split, weights=counts))
        for ap, sid in np.ndindex(diff.shape):
            paths.append(dict(layout=label, ap=ap, service=sid, requests=counts[ap,sid],
                              same_ms=same[ap,sid], stages_ms=split[ap,sid], gain_ms=diff[ap,sid]))
    cpu = np.array(hw["cpu_CU_s"])
    i,j = np.where(cpu[:,None]<cpu[None,:])
    for sid,chain in enumerate(hw["services"]):
        for k in chain:
            compute = hw["work_CU"][k]*(1/cpu[i]-1/cpu[j])*1000
            wire = hw["input_Mbit"][k]*delay[i,j]*1000
            threshold = compute/(1000*delay[i,j])
            for pair,ix in (("all",np.ones(len(i),bool)),
                            ("10_to_22",(cpu[i]==10)&(cpu[j]==22))):
                d=compute[ix]-wire[ix]
                rates.append(dict(service=sid,stage=k,pairs=pair,n=len(d),
                    remote_faster=(d>TOL_MS).sum(), local_faster=(d < -TOL_MS).sum(),
                    tied=(abs(d)<=TOL_MS).sum(), min_wire_ms=wire[ix].min(),max_wire_ms=wire[ix].max(),
                    min_cpu_saved_ms=compute[ix].min(), max_cpu_saved_ms=compute[ix].max(),
                    input_Mbit=hw["input_Mbit"][k], break_even_Mbit_median=np.median(threshold[ix])))
    table(out/"idle_paths.csv",paths)
    table(out/"stage_tradeoffs.csv",rates)
    return results


def alternatives(mask, hw):
    """Count exact feasible actions at constant per-stage replication, never score them."""
    sizes, cap = resources(hw)
    free = cap-mask.T@sizes
    cpu = np.array(hw["cpu_CU_s"])
    # A moving replica cannot use its released capacity at a different destination.
    can_add = (~mask) & (free[None,:,:]>=sizes[:,None,:]).all(2)
    rows, swaps = [], []
    placements = list(zip(*np.where(mask)))
    for k,i in placements:
        destinations = np.flatnonzero(can_add[k])
        rows.append(dict(stage=k,src=i,cpu=cpu[i],moves=len(destinations),
                         to_fast=int((cpu[destinations]>=18).sum()),
                         to_no_slower=int((cpu[destinations]>=cpu[i]).sum())))
    for (k,i),(l,j) in combinations(placements,2):
        if mask[k,j] or mask[l,i]:
            continue
        if (free[i]+sizes[k]>=sizes[l]).all() and (free[j]+sizes[l]>=sizes[k]).all():
            swaps.append((k,i,l,j))
    return rows, swaps


def space(hw,controls,out):
    detail, summaries = [], {}
    cpu = np.array(hw["cpu_CU_s"])
    for arm in ("whole5","split5"):
        mask = controls[arm]
        moves,swaps = alternatives(mask,hw)
        for row in moves:
            detail.append(dict(layout=arm,**row))
        high = [r for r in moves if r["cpu"]>=18]
        summaries[arm] = dict(legal_moves=sum(r["moves"] for r in moves),
            from_fast=sum(r["moves"] for r in high), to_fast=sum(r["to_fast"] for r in moves),
            from_fast_no_slower=sum(r["to_no_slower"] for r in high),
            exchanges=len(swaps), between_fast=sum(int(min(cpu[i],cpu[j])>=18) for _,i,_,j in swaps),
            fast_and_other=sum(int((cpu[i]>=18)!=(cpu[j]>=18)) for _,i,_,j in swaps))
    table(out/"legal_moves.csv", detail)
    return summaries

def scaled_error(times):
    """Leave out a whole task. Infer its hardware ratio from all other tasks."""
    x = np.asarray(times, float)
    require(x.ndim==2 and min(x.shape)>=2 and np.isfinite(x).all() and (x>0).all(),
            "Expected positive times for at least two tasks and hosts")
    # Use one direction per pair. Absolute log errors are symmetric in the two hosts.
    i,j = np.triu_indices(x.shape[1],1)
    y = np.log(x[:,i]/x[:,j])
    predicted = (y.sum(axis=0)-y)/(len(x)-1)
    return np.expm1(abs(predicted-y)), ((y.min(0)<0)&(y.max(0)>0))


def hardware(reference, hw, out):
    sample = np.genfromtxt(reference, delimiter=",", names=True, dtype=None, encoding="utf8")
    labels = sample.dtype.names[1:]
    public = np.column_stack([sample[k] for k in labels])
    require(public.shape==(7,8), "Reference shape")
    internal = np.array(hw["work_CU"])[:,None]/hw["cpu_CU_s"]
    reports = {}
    for name, t in (("city",internal),("external",public)):
        err, flip = scaled_error(t)
        reports[name] = dict(tasks=len(t), pairs=len(flip), reversals=int(flip.sum()),
                             trials=err.size, median=float(np.median(err)),
                             p90=float(np.quantile(err,.90)), maximum=float(err.max()))
        if name=="external":
            table(out/"reference_errors.csv",[
                dict(task=sample["task"][k], host_a=labels[i], host_b=labels[j],
                     multiplicative_error=err[k,l])
                for k in range(len(t)) for l,(i,j) in enumerate(combinations(range(len(labels)),2))])
    require(reports["city"]["maximum"]<1e-12, "Single capacity model no longer valid")
    return reports


def run(out: Path, portable=False, review=None):
    out=out.resolve()
    require(out.parent==(RESULTS/ROUND).resolve(), "Use a new directory inside "+ROUND)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
    if review is not None:
        from .parameter_readout import summarize
        return summarize(review, out, commit)
    out.mkdir(parents=True,exist_ok=False)
    reference = PROJECT/"research"/ROUND/"arm_relative.csv"
    files = [*Path(__file__).parent.glob("parameter_*.py"), PROJECT/"scripts/native_7200s.py",
             reference, CONFIG/"environment_c.json", CONFIG/"city_workloads.json",
             CONFIG/"city_infrastructure.json", PROJECT/"research"/ROUND/"PROTOCOL.md"]
    dump(out/"identity.json",dict(commit=commit, portable=portable, physical_gs=0, updates=0,
         python=sys.version, numpy=np.__version__, hashes={
             f.relative_to(PROJECT).as_posix():digest(f) for f in sorted(files)}))
    spec = history._verified(history.SOURCE/"scenario.json",history.SCENARIO)
    require(spec==profile(), "Changed city inputs")
    hw=spec["hardware"]
    pre=history._verified(history.SOURCE/"preflight.json",PREFLIGHT)
    controls = {k:np.unpackbits(np.frombuffer(bytes.fromhex(v["matrix"]),dtype="u1"))
                .reshape(28,32).astype(bool) for k,v in pre.items()}
    require(all(legal(x,hw) for x in controls.values()), "Infeasible reference")
    result = dict(commit=commit, portable=portable, physical_gs=0, updates=0)
    if not portable:
        from . import parameter_cpu
        timing=parameter_cpu.run(out)
        result["micro_samples"]=timing["timings"]
        print("Operator samples",timing["timings"],flush=True)
    batch = parameter_payload.run(out)
    require(batch["mismatches"]==0, "Unexpected payload size")
    result["format_matches"]=batch["boundaries"]
    counts = replay(spec,out)
    result["requests"]=int(counts.sum())
    print("External request identities verified",result["requests"],flush=True)
    result["scalar_model"]=hardware(reference,hw,out)
    result["idle"]=paths_and_rates(hw,routes(hw)[2],controls,counts,out)
    result["actions"]=space(hw,controls,out)
    if not portable:
        trace=history.run(out)
        require(trace["unique_requests"]==result["requests"],"Historical count mismatch")
        print("Historical dispatches checked",flush=True)
    result["scope"]="Calibration evidence only. No new city profile or learning run."
    result["sha256"]={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    dump(out/"receipt.json",result)
    print("VERIFIED",commit,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--portable",action="store_true")
    mode.add_argument("--review",type=Path)
    mode.add_argument("--credit",action="store_true",help="Zero-GS deployment gradient audit")
    args=parser.parse_args()
    if args.credit:
        from .urban_credit import run as credit
        credit(args.output.resolve())
    else:
        run(args.output,args.portable,args.review)
