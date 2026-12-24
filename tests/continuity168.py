"""Independent rebilling, physical boundary checks and negative controls."""
from dataclasses import asdict
import json
import math
import shutil

import numpy as np

from training.ledger168 import Ledger
from training.live166 import GS, N0, AREA_LIMIT, feedback, require, match, buffer
from training.live168 import digest, restore_boundary
from live166_check import check_input, check_targets


def errors(a,b):
    d = np.abs(np.asarray(a)-np.asarray(b))
    return [float(d.max()),float((d/np.maximum(np.abs(b),1e-15)).max())]


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid transition or checkpoint accepted")


def negative(s,path):
    copy = path.with_name(path.name+"-invalid")
    copy.mkdir()
    # Work on an independent copy. Never corrupt the live recovery point.
    for f in path.iterdir():
        shutil.copyfile(f,copy/f.name)
    file = copy/"manifest.json"
    for key in ("schema","catalog","version"):
        manifest = json.loads((path/file.name).read_text())
        manifest["identity"][key] = "wrong"
        file.write_text(json.dumps(manifest))
        rejected(lambda:s.restore(copy))
    shutil.copyfile(path/file.name,file)
    for name in ("observer","engine","engine.demand","episode.pt"):
        with (copy/name).open("r+b") as f:
            f.truncate(8)
        rejected(lambda:s.restore(copy))
        shutil.copyfile(path/name,copy/name)
    print("REJECTED schema catalog version observer engine demand episode",flush=True)


def check_state(s):
    h,o,n = s.inputs()
    work = buffer(s.env,s.env.dll.rebuild166_work,168)[:64].reshape(2,32).T
    match(np.expm1(h.split.numpy()),work,"independent split")
    _,err = check_input(s.policy,h,o,n,s.b,s.prior,s.cat,s.env.periods)
    return dict(n=n,encoder=err,split=errors(np.expm1(h.split.numpy()),work),
                high=abs(s.b.meta["high"]-float(h.risk_bins.sum())*900))


def summary(s):
    item = s.trace[-1]
    b = s.b
    prev = s.prior
    l = item["labels"]
    x = s.trace[item["gs"]-1]["decision"]["x"]
    checks = check_targets({},prev,b,x,l["exposure"],l["y"],l["mask"],l["delta"])
    d = item["decision"]
    return dict(i=len(s.trace),gs=item["gs"],tail=item["tail"],end=b.report.time,
                arrivals=b.report.arrived,pending=b.report.pending,completed=b.report.completed,
                background=b.meta["background"],area=b.risk["area"],high=b.risk["high"],
                reason=b.risk["reason"],done=b.report.done,physical=item["physical"],
                old_changed=b.meta["old_changed"],checks=checks,x=digest(x),replicas=int(x.sum()),
                logs=None if d is None else d["logs"].tolist(),
                chain=None if d is None else abs(float(d["logs"][0]-d["logs"][1:].sum())),
                integral=errors(b.risk["area"],b.report.area),row=item["settlement"],
                bootstrap=item["bootstrap"],hashes={k:digest(v) for k,v in item.items()},
                input_hash=None if d is None else digest(d["inputs"]))


def rebill(trace,book):
    boundaries = [restore_boundary(t["boundary"]) for t in trace]
    oracle = feedback(boundaries,book.periods)
    endpoint = book.terminal
    rows = book.records
    costs = [r["c"] for r in rows]
    if book.pending:
        costs.append((book.area-book.pending["area0"])/N0)
    match(costs,oracle["increments"],"whole prefix",1e-10,1e-10)
    worst = [0.,0.]
    for pattern in ((1,),(8,),(3,2,4,1)):
        i = j = 0
        values = []
        while i<len(rows):
            block = rows[i:i+pattern[j%len(pattern)]]
            # Only the fragment and its true global start are available here.
            prior = block[0]["area0"]/N0
            # Independently instantiate the ledger at each actual fragment boundary.
            offset = block[0]["gs"]-1
            before = boundaries[offset-1].report.arrived if offset else 0
            replay = Ledger.fragment(book.task,book.periods,offset+1,block[0]["area0"],before)
            for row in block:
                g = row["gs"]
                replay.begin(g,row["action"])
                end = len(trace) if g==book.periods else g
                for k in range(g-1,end):
                    b = boundaries[k]
                    step = replay.post(g,row["action"],replay.time,replay.area,b.report.time,
                                       b.risk["area"],b.report.arrived,b.report.pending,
                                       b.risk["reason"],b.report.done)
                require(step==dict(row,segment=offset+1),"fragment replay")
                cur = row["area1"]/N0
                extra = (30+60/(1+row["end"]/(book.periods*GS))-cur) if row["reason"] else 0.
                values.append(cur-prior+extra)
                prior = cur
            require(replay.cut()["bootstrap"]==(not block[-1]["terminal"]),"cut semantics")
            i += len(block)
            j += 1
        if values:
            match(values,costs[:len(rows)],"fragment",1e-10,1e-10)
            worst = np.maximum(worst,errors(values,costs[:len(rows)])).tolist()
    suffix = [0.,0.]
    if endpoint:
        require(sum(r["f"] for r in rows)==oracle["failure"]==endpoint["f"],"failure count")
        match(math.fsum(costs),oracle["cost"],"final",1e-10,1e-10)
        for lam in (0.,1.,3.25):
            actual = [math.fsum(-r["c"]-lam*r["f"] for r in rows[i:]) for i in range(len(rows))]
            match(actual,book.returns(lam),"suffix",1e-10,1e-10)
            suffix = np.maximum(suffix,errors(actual,book.returns(lam))).tolist()
    else:
        require(oracle["cost"] is None,"false terminal")
        rejected(lambda:book.returns(1))
    return dict(prefix=errors(costs,oracle["increments"]),segments=worst,suffix=suffix,
                outcome=endpoint,actions=len(costs),settled=len(rows),unsettled=book.pending,
                sum_c=math.fsum(r["c"] for r in rows),sum_f=sum(r["f"] for r in rows))


def constructed():
    outcomes = []
    for reason in (0,1,2,3):
        book = Ledger("synthetic")
        for i in range(1,169):
            book.begin(i,str(i))
            row = book.post(i,str(i),book.time,book.area,i*GS,1000.*i,i*100,9,0,False)
            if i%8==0 and i<168:
                require(book.cut()["bootstrap"],"8 GS cut")
        require(row is None and book.terminal is None,"premature settlement")
        rejected(book.cut)
        rejected(lambda:book.begin(169,"extra"))
        book.post(168,"168",book.time,book.area,169*GS,200000.,16800,5,0,False)
        area = AREA_LIMIT if reason&1 else 210000.
        row = book.post(168,"168",book.time,book.area,169*GS+200.,area,16800,
                        1 if reason else 0,reason,not reason)
        require(not book.cut()["bootstrap"] and row["tail"] and len(book.records)==168,"tail")
        require(sum(r["f"] for r in book.records)==int(bool(reason)),"double fail")
        total = math.fsum(r["c"] for r in book.records)
        match(total,book.terminal["cost"],"tail cost",1e-10,1e-10)
        rejected(lambda:book.post(168,"168",0.,0.,1.,1.,1,1,0,False))
        for lam in (0.,1.,3.25):
            v = book.returns(lam)
            for i,r in enumerate(book.records):
                match(v[i],-r["c"]-lam*r["f"]+(v[i+1] if i+1<len(v) else 0.),"returns",1e-10,1e-10)
        outcomes.append(total)
    early = Ledger("area")
    early.begin(1,"one")
    rejected(lambda:early.post(1,"one",0.,0.,1.,1.,1,1,0,False))
    require(early.terminal is None and not early.records,"interruption")
    early.post(1,"one",0.,0.,6000.,AREA_LIMIT,1000000,800000,1,False)
    require(early.terminal["cost"]>outcomes[1]>30>=outcomes[0],"ordering")
    print("CONSTRUCTED 168 + two drains reasons 0/1/2/3",outcomes,"early",early.terminal,flush=True)
