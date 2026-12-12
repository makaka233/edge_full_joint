"""Bounded physics check of a single shared-inference scenario, via scripts.native_7200s."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from ..configuration import audit, digest
from ..paths import CONFIG, PROJECT, RESULTS
from . import city_e as e
from .environment_b import dump, table
from .environment_b_pair import require, scheduler, S_SHA
from .urban_demand import UrbanDemand, reference_counts
from .urban_profile import SPEC, city_profile, audit_profile, plan
from .urban_review import HARDWARE, CASES, review

ROUND = "URBAN_INFERENCE_20261213"
LOCKS = {9:"062bf97b28091cfba390c444942a97ca223f275375d9612cb5be3142adc9aeff",
         12:"7f9ac60834fe93190e39ae08138045103731b3a62715f01fd71241d619adcb80"}


def schedule_digest(data):
    return sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def prepare(out, city):
    require(HARDWARE == city["hardware"]["key"], "Unexpected host set")
    reference = city["urban"]["reference_and_test"]
    require([(d,k) for _,_,d,k in reference] == list(CASES), "Holdout keys changed")
    table(out/"profiles.csv",audit_profile(city))
    dump(out/"scenario.json",city)
    groups = {}
    for day,key,target,seed in reference:
        amount,stamps = reference_counts(city,day,key)
        layouts,detail = plan(city,amount)
        require(schedule_digest(detail["selected"]) == LOCKS[day], "Changed intervention")
        dump(out/f"prior_{day}.json",dict(reference_day=day,reference_key=key,
             sha256=stamps,counts_by_ap=amount.tolist(),**detail))
        groups[seed] = layouts,detail["aliases"]
        print("LOCKED",day,key,"target",target,seed,len(layouts),flush=True)
    require(sum(len(m) for m,_ in groups.values())==18,"Unregistered budget")
    return groups


def run(out, holdout):
    started = time.perf_counter()
    city = city_profile()
    hw = city["hardware"]
    h = out/str(HARDWARE)
    h.mkdir()
    sha = subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
    files = [SPEC,PROJECT/"scripts/native_7200s.py",PROJECT/"research"/ROUND/"PROTOCOL.md"]
    files.extend(CONFIG/n for n in ("city_infrastructure.json","city_workloads.json",
                                   "environment_c.json","city_d_demand.json"))
    files.extend(Path(__file__).with_name(n+".py") for n in (
        "urban_study","urban_demand","urban_profile","urban_review","city_demand","prototype_demand",
        "city_e","city_f_plan","city_value","environment_b_pair","environment_b_build","prototype_build",
        "prototype_verify","city_verify","environment_b_fork","city_e_review"))
    dump(out/"identity.json",dict(commit=sha,locks=LOCKS,holdout=holdout,
         files={p.relative_to(PROJECT).as_posix():digest(p) for p in files}))
    groups = prepare(h,city)
    if not holdout:
        return
    require(shutil.disk_usage(out).free > 8*1024**3, "Free space")
    cfg = audit()
    require(cfg["status"]=="PASS","Native configuration")
    model = e.checked(e.REFERENCE/"scheduler.json",e.reference()[1]["scheduler.json"])
    weights = scheduler()
    require(model==dict(archive=S_SHA,s24=sha256(weights).hexdigest(),
                       resource_prior=True,epsilon=0,updates=0),"Frozen S")
    dump(out/"scheduler.json",model)
    for scope in ("GLOBAL","LOCAL"):
        os.environ[f"ZIG_{scope}_CACHE_DIR"]=str(out.parent/("zig_"+scope.lower()))
    build=h/"build"
    lib,delay=e.compile_probe(build,hw,cfg["effective_configuration"],transfer=True,prototype=True)
    e.certify(lib,delay,hw,build)
    e.probe(lib,delay,hw,build,reserve_probe_hosts=True)
    print("CERTIFIED",HARDWARE,flush=True)
    gs = 0
    with ThreadPoolExecutor(max_workers=6) as pool, ThreadPoolExecutor(max_workers=2) as days:
        jobs = {}
        for day,k in CASES:
            layouts,aliases=groups[k]
            pairs = tuple((aliases[a+"1"],aliases[a],4) for a in "CD"
                          if aliases[a+"1"] != aliases[a])
            jobs[k]=days.submit(e.full_day,pool,h/str(k),lib,city,layouts,day,k,weights,
                                None,arms=tuple(layouts),prefixes=pairs,demand_factory=UrbanDemand)
        for k,job in jobs.items():
            actual=job.result()
            gs+=actual["fresh_gs"]
            dump(h/str(k)/"aliases.json",groups[k][1])
    require(gs==216 and sha256(weights).hexdigest()==model["s24"], "Budget or weights changed")
    files = [p for p in sorted(out.rglob("*")) if p.is_file() and
             (len(p.relative_to(out).parts)<=2 or p.name in
              {"receipt.json","checks.json","inter_probe.csv","aliases.json","hashes.json"})]
    dump(out/"receipt.json",dict(commit=sha,gs=gs,updates=0,seconds=time.perf_counter()-started,
         hashes={p.relative_to(out).as_posix():digest(p) for p in files}))
    print("COMPLETE",gs,sha,flush=True)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    m=parser.add_mutually_exclusive_group(required=True)
    m.add_argument("--plan",action="store_true")
    m.add_argument("--holdout",action="store_true")
    m.add_argument("--review",type=Path)
    parser.add_argument("--position",action="store_true",help="Offline, fixed per-stage position audit")
    parser.add_argument("--from-plan",type=Path)
    args=parser.parse_args()
    out=args.output.resolve()
    if args.position:
        if args.review or bool(args.from_plan) != args.holdout:
            parser.error("Position audit needs --plan or --holdout --from-plan PATH")
        from .urban_position import run as position
        return position(out, args.from_plan)
    if args.from_plan:
        parser.error("--from-plan requires --position")
    require(out.parent==(RESULTS/ROUND).resolve(),"Choose a new folder under "+ROUND)
    out.mkdir(exist_ok=False,parents=True)
    if args.review:
        src=args.review.resolve()
        require(src.parent==out.parent,"Invalid source folder")
        for prior,_,_,k in city_profile()["urban"]["reference_and_test"]:
            raw=e.read(src/str(HARDWARE)/str(k)/"plans.json")
            require(schedule_digest(raw)==LOCKS[prior],"Holdout schedule changed")
        review(src,out)
    else:
        run(out,args.holdout)


if __name__ == "__main__":
    main()
