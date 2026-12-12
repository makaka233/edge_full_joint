"""City C registered physical comparison. The city is independent of B inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from ..configuration import audit, digest
from ..paths import CONFIG, PROJECT, RESULTS
from .city_profile import profile
from .city_demand import CityDemand
from .city_layouts import layouts
from .city_verify import verify
from .environment_b import dump, table
from .environment_b_build import compile_probe, routes
from .environment_b_design import legal, fees
from .environment_b_pair import require, ROW, H, S_SHA, scheduler, arm, compare_prefix
from .environment_b_fork import warm, continuation, candidate, CUT, TOTAL

ROUND = "NATIVE7200_ENV_C_20261212"
DESIGN, TEST = 7, (23, 33)
CONTROLS = ("whole4", "whole5", "split4", "split5", "chain")


def encode(x):
    return np.packbits(x).tobytes().hex()


def idle_max(hw, delay, x):
    """Fastest legal no-queue path by reverse DP, for each origin and service."""
    cpu = np.asarray(hw["cpu_CU_s"])
    costs = []
    for s in hw["services"]:
        tail = np.zeros(32)
        for k in reversed(s):
            task = np.where(x[k], hw["work_CU"][k]/cpu + tail, np.inf)
            tail = (delay*hw["input_Mbit"][k] + task[None, :]).min(axis=1)
        costs.append(tail + hw["input_Mbit"][s[0]]/hw["ap_Mbps"])
    return np.stack(costs, axis=1)


def tape(spec, day, key, n, dest, *, demand=CityDemand):
    city = demand(spec, key)
    hw = spec["hardware"]
    labels = np.repeat(np.arange(10), list(map(len, hw["services"])))
    pressure = np.empty((n, 28))
    rate = np.full(10, 2.)
    offsets = [0]
    external = sha256()
    records, blocks = [], []
    for p in range(n+1):
        step = day*12 + p
        b = city.requests(step)
        if p == n:
            b = b[b["seconds"] < step*H + 1.50001]
        else:
            pressure[p] = rate[labels]*hw["work_CU"]
            rate = np.bincount(b["service"], minlength=10)/H
        external.update(b)
        records.append(dict(first=offsets[-1], count=len(b), tail=p == n, gs=p+1,
                            sha256=sha256(b).hexdigest(), fixed=int((b["uid"] < 0).sum())))
        offsets.append(offsets[-1]+len(b))
        blocks.append(b)
    batch = np.zeros(offsets[-1], dtype=ROW)
    for p, b in enumerate(blocks):
        block = batch[offsets[p]:offsets[p+1]]
        block["t"] = b["seconds"] - day*86400
        block["id"] = np.arange(offsets[p], offsets[p+1])
        for name in ("uid", "ap", "service"):
            block[name] = b[name]
        require((np.diff(block["t"]) >= 0).all() and (block["t"] >= p*H).all()
                and (block["t"] < (p+1)*H).all(), "Unordered or irregular arrivals")
    stamp = sha256(batch).hexdigest()
    dump(dest/"input.json", dict(day_offset=day, key=key, abi_sha256=stamp,
         external_sha256=external.hexdigest(), records=records, stage_pressure_CU_s=pressure.tolist()))
    np.save(dest/"requests.npy", batch, allow_pickle=False)
    return batch, np.asarray(offsets, dtype=np.int32), pressure, stamp


def offline(hw, static, values):
    """Score a path with static proxies, never report the proxy as an execution."""
    toll = np.array([[fees(static[j], static[i], hw)[1] for j in static] for i in static])
    score = values[0].copy()
    prev = []
    for row in values[1:]:
        choices = score[:, None]-toll
        prev.append(choices.argmax(axis=0))
        score = choices.max(axis=0)+row
    route = [int(score.argmax())]
    for step in reversed(prev):
        route.append(int(step[route[-1]]))
    return [list(static)[i] for i in reversed(route)]


def deployment_plans(lib, hw, delay, data, weights, dest, static, selected):
    prefix = None
    checkpoint = dest/"fork.chk"
    n = len(data[2])
    plans = {k: np.repeat(x[None], n, axis=0) for k,x in static.items()}
    if selected:
        keep = plans[selected]
        prefix = warm(lib, hw, data, weights, keep, checkpoint)
        ends, raw, _, hosts = prefix
        first = int(data[1][CUT-1])
        ids = np.flatnonzero(ends[first:] > 0)+first
        require((ends[ids] <= CUT*H).all(), "Lookahead")
        busy = (raw[-1,148:180]-raw[-2,148:180])/hw["cpu_CU_s"]/H
        new, info = candidate(keep[0], hw, delay, data[0][ids], hosts[ids], busy)
        plans["early"] = np.repeat(new[None], n, axis=0)
        plans["move"] = keep.copy()
        plans["move"][CUT:] = new
        plans["back"] = keep.copy()
        plans["back"][CUT:CUT+4] = new
        dump(dest/"decision.json", dict(**info, n_observed=len(ids), active=int(raw[-1,146]),
             keep=selected, before=encode(keep[0]), after=encode(new), checkpoint=digest(checkpoint)))
    return plans, prefix, checkpoint


def group(lib, spec, static, delay, weights, root, day, key, pool, selected=None, replica=None):
    hw = spec["hardware"]
    test = selected is not None
    n = TOTAL if test else 12
    dest = root/f"day{day}"/str(key)
    dest.mkdir(parents=True)
    print("INPUT", day, key, flush=True)
    data = tape(spec, day, key, n, dest)
    plans, prefix, checkpoint = deployment_plans(lib, hw, delay, data, weights, dest, static, selected)
    replay = test and day == TEST[0] and key == spec["demand_keys"][0]
    if replay:
        plans["replay"] = plans[selected]
    executed = n*len(plans) - (2*CUT if test else 0)
    repeats = [selected,"move","back"]
    traced = {selected, "whole"+str(replica), "split"+str(replica)} if test else set()

    def simulate(name):
        from_checkpoint = test and name in repeats
        plan = plans[name]
        if name in traced:
            return continuation(lib,hw,dest,data,weights,name,plan,
                                prefix if from_checkpoint else None,checkpoint)
        if from_checkpoint:
            lib.eb_split(0, CUT, bytes(checkpoint))
        return arm(lib, hw, dest, data, weights, name, plan,
                   prefix=prefix[:2] if from_checkpoint else None)

    print("SIMULATE", day, key, list(plans), flush=True)
    jobs = {name: pool.submit(simulate, name) for name in plans}
    result = {name: future.result() for name, future in jobs.items()}
    if test:
        require(digest(checkpoint)==json.loads((dest/"decision.json").read_text())["checkpoint"],
                "Checkpoint changed")
        def ends(name):
            return np.load(dest/(name+"_terminal.npy"), mmap_mode="r")
        a = ends(selected)
        if replay:
            require(np.array_equal(a, ends("replay")) and result[selected][1] ==
                    [dict(g,arm=selected) for g in result["replay"][1]], "Full replay mismatch")
        pre = {name: compare_prefix(data[0]["t"], a, ends(name), CUT*H) for name in ("move","back")}
        pre["return"] = compare_prefix(data[0]["t"], ends("move"), ends("back"), (CUT+4)*H)
        require(pre["move"]["in_flight"] == int(prefix[1][-1,146]), "In-flight mismatch")
        dump(dest/"boundary.json", pre)
        values = np.array([[g["reward_raw"] for g in result[name][1]] for name in static]).T
        route = offline(hw, static, values)
        realized = route[0] if len(set(route)) == 1 else "offline"
        dump(dest/"offline.json", dict(path=route, executed_as=realized,
             leaders=[list(static)[i] for i in values.argmax(1)], future_information=True))
        if realized == "offline":
            plans["offline"] = np.stack([static[name] for name in route])
            result["offline"] = pool.submit(simulate,"offline").result()
            executed += n
    table(dest/"summary.csv", [s for s,_ in result.values()])
    table(dest/"periods.csv", [g for _,gs in result.values() for g in gs])
    dump(dest/"plans.json", {a:[encode(x) for x in xs] for a,xs in plans.items()})
    count = int(data[1][n])
    requests = count*len(plans) - (2*int(data[1][CUT]) if test else 0)
    dump(dest/"execution.json", dict(physical_gs=executed,physical_requests=requests,
         unique_requests=count,tail_arrivals=len(data[0])-count,settlements=len(plans)))
    verify(dest, hw, plans)
    dump(dest/"hashes.json", {f.name:digest(f) for f in sorted(dest.iterdir()) if f.is_file()})
    print("VERIFIED", day, key, executed, requests, flush=True)
    return {a:s["reward"] for a,(s,_) in result.items()}


def lock(runs):
    totals = {name: float(sum(r[name] for r in runs)) for name in CONTROLS}
    ranking = sorted(totals, key=lambda a: (-totals[a],a))
    ref = next(name[-1] for name in ranking if name.startswith("split"))
    return dict(totals=totals, selected=ranking[0], replica=ref)


def run(out, preflight):
    require(out.parent == (RESULTS/ROUND).resolve(), "Expected a new study folder in "+ROUND)
    out.mkdir(parents=True, exist_ok=False)
    spec = profile()
    hw = spec["hardware"]
    keys = spec["demand_keys"]
    contract = audit()
    require(contract["status"]=="PASS", "Core contract changed")
    effective = contract["effective_configuration"]
    tables = effective["compiled_tables"]
    require([tables["STAGES"][i:i+n] for i,n in zip(tables["START"],tables["LEN"])]
            == hw["services"], "Incompatible stage order")
    weights = scheduler()
    fingerprint = sha256(weights).hexdigest()
    files = [*CONFIG.glob("city_*.json"), CONFIG/"environment_c.json", PROJECT/"scripts/native_7200s.py",
             *Path(__file__).parent.glob("city_*.py"), *Path(__file__).parent.glob("environment_b*")]
    dump(out/"identity.json", dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],
        cwd=PROJECT,text=True).strip(), keys=keys, design=DESIGN, holdout=TEST, updates=0,
        scheduler_archive=S_SHA, weights=fingerprint, prior=True, epsilon=0,
        sources={f.relative_to(PROJECT).as_posix():digest(f) for f in sorted(files)
                 if f.is_file() and f.name not in ("city_services.json","city_screen.py","city_models.py")}))
    dump(out/"scenario.json",spec)
    delay = routes(hw)[2]
    controls = layouts(hw, delay)
    static = {name:controls[name] for name in CONTROLS}
    require(len(set(map(encode,static.values())))==len(static), "Duplicate controls")
    record = {}
    for name,x in static.items():
        checks = idle_max(hw,delay,x)
        require(legal(x,hw) and checks.shape==(32,10) and checks.max()<=1.5, "Invalid idle "+name)
        record[name] = dict(matrix=encode(x), max_idle_s=float(checks.max()), checks=checks.size,
                            holding=fees(x,x,hw)[0])
    for key in keys:
        a = CityDemand(spec,key).requests(12*DESIGN)
        require((a["uid"]<0).any() and (a["uid"]>=0).any() and a.tobytes()==
                CityDemand(spec,key).requests(12*DESIGN).tobytes(), "Source replay")
    dump(out/"preflight.json",record)
    print("PREFLIGHT PASS", record, flush=True)
    if preflight:
        return
    lib, delay = compile_probe(out/"build",hw,effective,transfer=True)
    lib.eb_run.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*7
    lib.eb_bind.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]
    lib.eb_split.argtypes = [ct.c_int,ct.c_int,ct.c_char_p]
    lib.eb_bind.restype = lib.eb_split.restype = None
    with ThreadPoolExecutor(max_workers=8) as pool, ThreadPoolExecutor(max_workers=2) as groups:
        def jobs(day, **kwargs):
            tasks = [groups.submit(group,lib,spec,static,delay,weights,out,day,key,pool,**kwargs) for key in keys]
            return [f.result() for f in tasks]
        decision = lock(jobs(DESIGN))
        dump(out/"selection.json",decision)
        print("LOCKED",decision,flush=True)
        for day in TEST:
            jobs(day,selected=decision["selected"],replica=decision["replica"])
    require(sha256(weights).hexdigest()==fingerprint, "Scheduler changed")
    records = [json.loads(p.read_text()) for p in out.glob("day*/*/execution.json")]
    totals = {k:sum(r[k] for r in records) for k in ("physical_gs","physical_requests","unique_requests")}
    require(len(records)==6 and totals["physical_gs"]<=1153,"Incomplete or excess budget")
    dump(out/"receipt.json",dict(**totals,updates=0,groups=len(records),
         hashes={p.relative_to(out).as_posix():digest(p) for p in sorted(out.glob("day*/*/hashes.json"))}))
    print("COMPLETE",totals,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--preflight-only",action="store_true")
    args=parser.parse_args()
    run(args.output.resolve(),args.preflight_only)
