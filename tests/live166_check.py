"""Frozen interface checks using the actual continuous-time engine."""
from dataclasses import asdict
import hashlib
import json
import time

import numpy as np

from training.environment import Environment, load_library, read_catalog, read_routes
from training.live166 import attach, snapshot, feedback, require, same, match, GS


def save(folder,row):
    raw = json.dumps(row,allow_nan=False)
    with (folder/"steps.jsonl").open("a",encoding="utf-8") as fp:
        fp.write(raw+"\n")
    print("LIVE",raw,flush=True)


def hotspot(env,cat):
    # Independent failure fixture. Never substitutes for a sampled matrix.
    frame = env.resources()
    ram,ssd = frame[32:64],frame[64:96]
    layout = np.zeros((22,32),dtype=np.uint8)
    used = set()
    for service in (1,2,3,4,5,6,0,7):
        group = cat.stages[:,0]==service
        r,d = cat.stages[group,6:].sum(axis=0)
        choices = [j for j in range(32) if j not in used and ram[j]>=r and ssd[j]>=d]
        j = min(choices,key=lambda host:frame[host])
        used.add(j)
        layout[group,j] = 1
    return layout


def run(case,seed,dll,control,lib,folder):
    d = load_library(dll)
    cat = read_catalog(d)
    with Environment(d,seed,168,occupancy=True) as env:
        attach(env)
        first = snapshot(env)
        x = hotspot(env,cat)
        env.validate_layout(x)
        require(not first.stop and first.report.time==0,"initial")
        steps = []
        for i in range(3):
            env.step(x)
            b = snapshot(env)
            same(x,b.values["installed"],"hotspot deployment")
            steps.append(b)
            save(folder,dict(test="stress",index=i,report=asdict(b.report),risk=b.risk,meta=b.meta))
            if b.stop:
                break
        out = feedback(steps,168)
        require(out["status"]=="risk" and out["failure"]==1,"missing real risk")
        save(folder,out)
