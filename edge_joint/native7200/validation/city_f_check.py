"""One held-out City F check. Only signed reference schedules enter the simulator."""
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from ..configuration import audit, digest
from ..paths import PROJECT, RESULTS
from . import city_e as e, city_f as f
from .city_e_review import per_arm
from .city_f_pairs import ARMS, contrasts
from .city_f_resources import audit as check_plan
from .city_value import encode
from .environment_b import dump, table
from .environment_b_pair import require, scheduler, S_SHA
from .prototype_report import check_files

ROUND = "NATIVE7200_CITY_F_CHECK_20261212"
DESIGN = RESULTS/f.ROUND/"design"
LOCK = "3809110c3caf787f5ebec6b7beae290bd9cb1c6568831bed44d639ac490740b2"
CASES = ((16,20270111,20261221), (19,20270112,20261222))
PREFIXES = (("A","C",4), ("B","D",4))


def layouts(raw, hw):
    base = {a:np.unpackbits(np.frombuffer(bytes.fromhex("".join(xs)),dtype="u1"))
            .reshape(12,28,32).astype(bool) for a,xs in raw.items()}
    check_plan(hw, base)
    for arm in "CD":
        for start in (5,9):
            x = base[arm][start-1:start]
            base[arm+str(start)] = np.repeat(x, 12, axis=0)
    return {a:base[a] for a in ARMS}


def inputs():
    receipt = e.checked(DESIGN/"receipt.json", LOCK)
    hashes = receipt["hashes"]
    metadata = e.checked(DESIGN/"identity.json", hashes["identity.json"])
    require(digest(f.SPEC)==metadata["files"][f.SPEC.relative_to(PROJECT).as_posix()],
            "City F definition changed")
    require([(c["day"],c["key"],c["reference_key"]) for c in e.read(f.SPEC)["cases"]]
            == list(CASES), "Holdout days changed")
    result = {}
    for h in e.HARDWARE:
        path = f"{h}/scenario.json"
        city = e.checked(DESIGN/path, hashes[path])
        for day, key, prior in CASES:
            path = f"{h}/reference_{prior}.json"
            ref = e.checked(DESIGN/path, hashes[path])
            require((ref["hardware"],ref["reference_key"],ref["day"]) == (h,prior,day-7),
                    "Reference mismatch")
            result[h,key] = city, layouts(ref["plans"],city["hardware"])
    return result


def run(out):
    start = time.perf_counter()
    frozen = inputs()
    require(shutil.disk_usage(out).free > 12*1024**3, "Insufficient disk space")
    sha = subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
    cfg = audit()
    require(cfg["status"]=="PASS", "Native configuration")
    weights = scheduler()
    refs = e.reference()[1]
    model = e.checked(e.REFERENCE/"scheduler.json",refs["scheduler.json"])
    require(model == dict(archive=S_SHA,s24=sha256(weights).hexdigest(),resource_prior=True,
                          epsilon=0,updates=0), "Scheduler changed")
    files = [Path(__file__),Path(f.__file__),Path(e.__file__),PROJECT/"scripts/native_7200s.py",
             PROJECT/"research"/ROUND/"PROTOCOL.md",Path(__file__).with_name("city_f_pairs.py")]
    dump(out/"identity.json", dict(commit=sha, design=LOCK, scheduler=model, cases=CASES,
         files={p.relative_to(PROJECT).as_posix():digest(p) for p in files}))
    os.environ["ZIG_GLOBAL_CACHE_DIR"] = str(out.parent/"zig_global")
    os.environ["ZIG_LOCAL_CACHE_DIR"] = str(out.parent/"zig_local")
    libs = {}
    for h in e.HARDWARE:
        root = out/str(h)
        root.mkdir()
        city = frozen[h,CASES[0][1]][0]
        dump(root/"scenario.json",city)
        hw = city["hardware"]
        lib,delay = e.compile_probe(root/"build", hw, cfg["effective_configuration"],
                                    transfer=True, prototype=True)
        e.certify(lib,delay,hw,root/"build")
        e.probe(lib,delay,hw,root/"build")
        libs[h] = lib
        print("CERTIFIED",h,flush=True)
    stamps = {}
    with ThreadPoolExecutor(max_workers=6) as pool, ThreadPoolExecutor(max_workers=2) as groups:
        for h in e.HARDWARE:
            jobs = {}
            for day,key,_ in CASES:
                city,plans = frozen[h,key]
                jobs[key] = groups.submit(e.full_day,pool,out/str(h)/str(key),libs[h],city,
                    plans,day,key,weights,None,arms=ARMS,prefixes=PREFIXES)
            for key,job in jobs.items():
                actual = job.result()
                require(actual["fresh_gs"]==96 and stamps.setdefault(key,actual["fingerprint"])
                        ==actual["fingerprint"], "Day count or fingerprint")
    require(sha256(weights).hexdigest()==model["s24"],"Scheduler mutation")
    paths = [p for p in out.rglob("*") if p.is_file() and p.name in
             ("identity.json","scenario.json","receipt.json","checks.json","inter_probe.csv","hashes.json")]
    dump(out/"receipt.json", dict(commit=sha,gs=384,updates=0,seconds=time.perf_counter()-start,
         hashes={p.relative_to(out).as_posix():digest(p) for p in sorted(paths)}))
    print("PHYSICS COMPLETE",sha,flush=True)


def review(src, out):
    from .city_f_pairs import plot
    frozen = inputs()
    receipt = e.read(src/"receipt.json")
    files = receipt["hashes"]
    for name, expected in files.items():
        require(digest(src/name)==expected,"Study file changed "+name)
    identity = e.checked(src/"identity.json",files["identity.json"])
    require(identity["commit"]==receipt["commit"] and identity["design"]==LOCK and
            receipt["gs"]==384 and receipt["updates"]==0, "Unexpected run")
    daily, periods, demand, totals = [], [], {}, {}
    for (h,key), (city, plans) in frozen.items():
        day = next(d for d,k,_ in CASES if k==key)
        root = src/str(h)/str(key)
        require(e.read(root.parent/"scenario.json")==city,"Hardware or workload changed")
        seals = e.checked(root/"hashes.json",files[f"{h}/{key}/hashes.json"])
        check_files(root,seals,{"input.json","plans.json","verified.json","periods.csv","execution.json"})
        info, v, counts = [e.read(root/(name+".json")) for name in ("input","verified","execution")]
        require(info==demand.setdefault(key,info) and (info["day_offset"],info["key"])==(day,key)
                and v["status"]=="PASS" and v["request_sha256"]==info["abi_sha256"]==counts["fingerprint"]
                and v["target_requests"]==counts["unique"] and counts["requests"]==8*counts["unique"]
                and counts["fresh_gs"]==96 and set(v["arms"])==set(ARMS),"Unpaired group")
        require(e.read(root/"plans.json")=={a:[encode(m) for m in seq] for a,seq in plans.items()},
                "Unregistered layout")
        totals[key] = counts["unique"]
        with (root/"periods.csv").open(encoding="utf8",newline="") as fp:
            rows = list(csv.DictReader(fp))
        require(len(rows)==96,"Incomplete raw GS")
        for a in ARMS:
            tag = dict(hardware=h,day=day,key=key,arm=a)
            group = [r for r in rows if r["arm"]==a]
            summary, detail = per_arm(tag,v["arms"][a],group)
            daily.append(summary)
            periods.extend([dict(row,holding=r["holding"],switch=r["switch"],active=r["active"],
                                 replicas=r["replicas"],changed_bits=r["changed_bits"])
                            for row,r in zip(detail,group,strict=True)])
    pairs = contrasts(daily)
    for name,rows in (("daily",daily),("periods",periods),("contrasts",pairs)):
        table(out/(name+".csv"),rows)
    plot(out,daily,pairs)
    primary = [r for r in pairs if r["pair"]=="D_vs_best6"]
    require(len(primary)==4 and len(daily)==32 and len(periods)==384,"Incomplete evidence")
    passed = all(r["positive_and_10ms"] for r in primary)
    dump(out/"review.json",dict(source=receipt["commit"],run_sha256=digest(src/"receipt.json"),
         physical_gs=len(periods),distinct_target_requests=sum(totals.values()),
         physical_target_requests=sum(x["arrived"] for x in daily),updates=0,
         primary_pass=passed,qualified_groups=sum(r["positive_and_10ms"] for r in primary),
         hashes={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print("REVIEW COMPLETE",receipt["commit"],"primary_pass",passed)


def dispatch(out, source):
    require(out.parent==(RESULTS/ROUND).resolve(),"Fresh directory under "+ROUND+" required")
    out.mkdir(exist_ok=False, parents=True)
    if source is None:
        run(out)
    else:
        require(source.resolve().parent==out.parent, "Expected a City F holdout")
        review(source.resolve(), out)
