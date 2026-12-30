"""Recreate exact H7 prefixes including action feasibility and posterior diagnostics."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from research.REBUILD192.paired_runs import require
from research.REBUILD192.stall_stats import trace_stats
from simulation.catalog192 import provision, draw, key, BUS
from simulation.world192 import OUT, STEP
from training.admission192 import frozen, run
from training.calibration192 import LABELS
from training.persistlogin192 import digest
from training.run192 import start, write

WINDOWS = {"ext_full_1": (1931001, 769, 1000, 8), "h7_login": (192941, 1001, 1536, 17)}


def schedule(name):
    seed, lo, hi, expected = WINDOWS[name]
    affected = {}
    with (OUT/name/"episodes.jsonl").open("rb") as f:
        for u in range(1, hi+1):
            group = [json.loads(f.readline()) for _ in range(4)]
            if u < lo:
                continue
            for j, r in enumerate(group):
                ix = key("fit",seed,("estate",u,j//2))
                require((r["update"],r["index"],r["seed"],r["steps"],r["arm"],r["split"]) ==
                        (u,ix,seed,12,j%2,"fit"),"training order")
                if r["backlog"] > 10000 or r["elapsed_physical"] > 87300:
                    path = OUT/name/f"e{u:05d}_{ix}_{j%2}.npz"
                    with np.load(path,allow_pickle=False) as z:
                        where = np.flatnonzero(z["frames"][:,4] > 10000)
                        require(bool(len(where)) == (r["backlog"] > 10000),"boundaries")
                    if u not in affected:
                        affected[u] = (group,{})
                    affected[u][1][j] = int(where[0]//STEP) if len(where) else 11
    require(sum(len(w) for _,w in affected.values()) == expected, "cohort drift")
    return affected


def identify(estate, z, t):
    x = z["x"][t]
    top = int(z["exposure"][t].argmax())
    arrivals = z["history"][STEP*t:STEP*(t+1)].sum((0,1))
    order = z["paths"][int(z["count"][:t].sum()):int(z["count"][:t+1].sum())-1]//estate.n
    last = list(dict.fromkeys(order.tolist()))[-1]
    single = np.flatnonzero((x.sum(1)==1) & x[:,top]) if top < estate.n else np.empty(0,int)
    i = int(max(single, key=lambda j: arrivals[BUS[j]]*estate.work[j,top])) if len(single) else last
    return dict(index=i, top=top, single=single.tolist(), cpu=top<estate.n,
                copies=int(x.sum()), target_copies=int(x[i].sum()), matched=bool(len(single)),
                opening_position=int(np.flatnonzero(order==i)[0]), last_new=last,
                forecast=float(z["rates"][t,:,BUS[i]].sum()*7200.), actual=int(arrivals[BUS[i]]),
                area=float(z["exposure"][t].sum()), first_backlog=int(z["frames"][t*8-1,4]) if t else 0,
                peak=int(z["frames"][t*8:t*8+8,4].max()))


def inspect(name,u,batch,model,out):
    group,onsets = batch
    args = SimpleNamespace(seed=WINDOWS[name][0],steps=12)
    checked = []
    for j,row in enumerate(group):
        source = OUT/name/f"e{u:05d}_{row['index']}_{j%2}.npz"
        s = provision(draw("fit",row["index"]))
        tape = s.exogenous(96)
        e = run(s,tape,*model,u,j%2,args)
        with np.load(source,allow_pickle=False) as z:
            require(set(e.tape)==set(z.files), "fields")
            for k,v in e.tape.items():
                np.testing.assert_array_equal(v,z[k])
        require(all(e.row[k]==row[k] for k in ("requests","hash","total","elapsed_physical","delay",
                    "backlog","decisions","peak","maximum")), "physical replay")
        for t in sorted(set(onsets.values())):
            info = identify(s,e.tape,t)
            diagnostics = trace_stats(e.traces[t],model[0],e.tape["rates"][t],
                                      s.work,tape[1][t*STEP,:s.n],info["index"])
            stem = f"{name}_{u}_{j}_{t}.json"
            write(out/stem,diagnostics)
            checked.append(dict(name=name, u=u, j=j, arm=j%2, step=t, index=s.index,
                               file=stem, archive=digest(source), stats=digest(out/stem),
                               focus=info, onset=(onsets.get(j)==t), total=row["total"]))
        del e
    return checked


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run",required=True)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = start(args)
    meta = json.loads((folder/"run.json").read_bytes())
    start_time = time.perf_counter()
    script = Path("research/REBUILD192/stall_stats.py")
    stamp = digest(script)
    jobs = {name:schedule(name) for name in WINDOWS}
    write(folder/"design.json",dict(windows=WINDOWS,jobs={n:{u:b[1] for u,b in v.items()} for n,v in jobs.items()},
          stats=stamp,protocol=digest(Path("research/REBUILD192/STALL.md"))))
    results = []
    for name,group in jobs.items():
        source = OUT/name/"run.json"
        old = json.loads(source.read_bytes())
        require(digest(source)==LABELS[name][1] and old["dll"]==meta["dll"]
                and all(meta["hashes"].get(k)==v for k,v in old["hashes"].items()), "source mismatch")
        for u,batch in group.items():
            model,tag = frozen(name,u-1)
            rows = inspect(name,u,batch,model,folder)
            write(folder/f"{name}_{u}.json",dict(checkpoint=tag,rows=rows))
            results.extend(rows)
            print(name,u,len(rows),round(time.perf_counter()-start_time,1),flush=True)
    require(digest(script)==stamp and sum(r["onset"] for r in results)==25,"incomplete")
    write(folder/"summary.json",dict(seconds=time.perf_counter()-start_time,rows=results))
