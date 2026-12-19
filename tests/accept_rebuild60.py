"""One pre-registered system acceptance, using the project Environment DLL."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from time import time

import numpy as np

from training.environment import Environment
from verify_rebuild60 import (ROOT, OLD, SEEDS, FIXED, HORIZON, SECONDS, ENG_LIMIT,
                              checked, library, digest, read, record, version,
                              buffers, fingerprint, step)

RUN = ROOT/"system"
CROSS = {"old": 0, "new": 0, "cpu_equal": 2, "wire_equal": 4, "both_equal": 6}
PLAN = "dynamic"


def trace(seed, key):
    return RUN/f"{seed}-{key}.jsonl"


def rows(seed, key):
    path = trace(seed,key)
    if not path.exists():
        return []
    # Last line might be in flight during a read-only status query.
    return [json.loads(s) for s in path.read_text().splitlines() if s.endswith("}")]


def outcome(series):
    if not series:
        return "absent"
    last = series[-1]
    if last["risk"]["reason"]:
        return "risk"
    return "settled" if last["done"] else "partial"


def check_stream(a,b):
    # A risk cutoff midway through a period is not a full exposure.
    assert a["frame"] == b["frame"]
    if a["time"]==b["time"] or (a["done"] and b["done"]):
        for field in ("fingerprint","counts","arrived","sources"):
            assert a[field]==b[field],field


def make_plan(seed):
    # Never use a partial failed period as a cheap action. There is no
    # counterfactual fixed history beyond an early stop.
    choices = [rows(seed,k) for k in FIXED]
    changes = np.full((len(FIXED), HORIZON), np.inf)
    for idx,rs in enumerate(choices):
        for j,row in enumerate(rs[:HORIZON-1]):
            if not row["risk"]["reason"] and row["time"]==(j+1)*7200:
                changes[idx,j] = row["delta"]
        if outcome(rs)=="settled":
            assert len(rs)>=HORIZON
            changes[idx,-1] = rs[-1]["area"]-rs[HORIZON-2]["area"]
    if not np.isfinite(changes.min(axis=0)).all():
        return None
    return [FIXED[i] for i in np.argmin(changes,axis=0)]


def run_case(dll,seed,key,labels,flags,matrices,deadline,base=None):
    if time()>=deadline:
        return
    horizon = len(labels)
    with Environment(dll,seed,horizon,occupancy=True) as env, trace(seed,key).open("x") as out:
        if flags:
            checked(dll.rebuild25_compare(env.handle,flags))
        tick = 0
        while time()<deadline:
            label = labels[min(tick,horizon-1)]
            frame = fingerprint(env.resources())
            try:
                data = step(env,matrices[label],deadline)
            except TimeoutError:
                break
            tick += 1
            data.update(tick=tick,layout=label,frame=frame)
            # Publish only complete rows, including all real failure records.
            print(json.dumps(data,allow_nan=False),file=out,flush=True)
            if tick>horizon:
                assert data["frame"]==data["exogenous"]
            if base and tick<=min(len(base),horizon):
                check_stream(base[tick-1],data)
            if tick==1 or tick%12==0 or data["done"] or data["risk"]["reason"]:
                print(seed,key,tick,"pending",data["pending"],"risk",data["risk"]["reason"],
                      "wall",round(data["wall"],3),flush=True)
            if data["done"] or data["risk"]["reason"]:
                return


def rollup(series):
    result = outcome(series)
    if not series:
        return dict(outcome=result)
    last = series[-1]
    summary = dict(outcome=result, time=last["time"], calls=len(series),
                   wall=sum(r["wall"] for r in series), arrived=last["arrived"],
                   completed=last["completed"], peak=last["peak"], pending=last["pending"],
                   risk=last["risk"], max_step=max(r["wall"] for r in series))
    if result=="settled":
        n = last["arrived"]
        summary.update(delay_ms=1000*last["delay"]/n,
                       parts_ms=[1000*d/n for d in last["parts"]],
                       service_ms=[1000*d/c if c else None for d,c in
                                   zip(last["service_delay"],last["counts"])])
    return summary


def improvement(a,b):
    return 100*(1-b["delay_ms"]/a["delay_ms"])


def summarize():
    main, crossed, paired, gains = {}, {}, [], {}
    for s in SEEDS:
        group = {k:rollup(rows(s,k)) for k in (*FIXED,PLAN)}
        data = dict(paths=group)
        if all(group[k]["outcome"]=="settled" for k in FIXED):
            best = min(FIXED,key=lambda k:group[k]["delay_ms"])
            data["best_fixed"] = best
            if group[PLAN]["outcome"]=="settled":
                data["gain_pct"] = improvement(group[best],group[PLAN])
                plan = read(RUN/f"{s}-plan.json")
                data["switches"] = sum(a!=b for a,b in zip(plan,plan[1:]))
                paired.append(data["gain_pct"])
        main[s] = data
    contrasts = [("old","new"), ("cpu_equal","new"), ("wire_equal","new"),
                 ("both_equal","new"), ("both_equal","wire_equal"), ("both_equal","cpu_equal")]
    for s in SEEDS[:4]:
        for k in FIXED:
            group = {m:rollup(rows(s,f"{k}-{m}")) for m in CROSS}
            crossed[f"{s}-{k}"] = group
            for a,b in contrasts:
                if group[a]["outcome"]==group[b]["outcome"]=="settled":
                    gains.setdefault(f"{a}_to_{b}",[]).append(improvement(group[a],group[b]))
    return dict(main=main, short=crossed, short_gains_pct=gains, dynamic_gains_pct=paired,
                dynamic_over_five=sum(g>5 for g in paired))


def run():
    if not __debug__:
        raise RuntimeError("assertions required")
    gate = read(ROOT/"engineering/end.json")
    assert gate["passed"] and gate["periods"]<=ENG_LIMIT
    tested = read(ROOT/"engineering/start.json")["commit"]
    subprocess.run(["git","diff","--quiet",tested,"--","simulation/native",
                    "training/environment.py","tests/verify_rebuild60.py"],check=True)
    for name,expected in gate["binary"].items():
        assert digest(ROOT/name)==expected
    old = library(OLD/"engine.dll",0)
    assert digest(OLD/"engine.dll")==read(OLD/"first/manifest.json")["engine"]
    new = library(ROOT/"engine.dll",600)
    layouts = buffers()
    start = time()
    deadline = start+SECONDS-gate["total_seconds"]
    assert start<deadline
    RUN.mkdir()
    record(RUN/"manifest.json",dict(commit=version(), pid=os.getpid(), start=start,
           deadline=deadline, gate=gate, legacy=digest(OLD/"engine.dll"), seeds=SEEDS,
           layout_sha={s:{k:fingerprint(x) for k,x in m.items()} for s,m in layouts.items()},
           controls=CROSS, fixed=FIXED, periods=HORIZON))
    print("REBUILD60 system",os.getpid(),"deadline",deadline,flush=True)

    def short(pair):
        s,k = pair
        for mode,flags in CROSS.items():
            if time()>=deadline:
                return
            run_case(old if mode=="old" else new,s,f"{k}-{mode}",[k]*4,flags,
                     layouts[s],deadline,rows(s,f"{k}-old") if mode!="old" else None)

    def long(s):
        for k in FIXED:
            if time()>=deadline:
                return
            run_case(new,s,k,[k]*HORIZON,0,layouts[s],deadline,
                     rows(s,FIXED[0]) if k!=FIXED[0] else None)
        if time()>=deadline:
            return
        plan = make_plan(s)
        if plan is None:
            print(s,"no complete coverage for diagnostic",flush=True)
            return
        record(RUN/f"{s}-plan.json",plan)
        run_case(new,s,PLAN,plan,0,layouts[s],deadline,rows(s,FIXED[0]))

    state = "error"
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(short,[(s,k) for s in SEEDS[:4] for k in FIXED]))
            print("REBUILD60 fixed and dynamic phase",flush=True)
            list(pool.map(long,SEEDS))
        state = "deadline" if time()>=deadline else "ended"
    finally:
        record(RUN/"end.json",dict(state=state,finish=time()))
        record(RUN/"summary.json",summarize())
    print("REBUILD60",state,flush=True)


if __name__=="__main__":
    run()
