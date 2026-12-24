"""Run the public CLI in distinct Windows processes. No in-process restore mock."""
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from training.storage170 import locate,lines,read,write,name
from training.live168 import digest,Session
from training.trainer170 import Trainer
from training.command170 import config


def cmd(*args):
    return [sys.executable,"-B","-u","-m","training.deployment",*args]


def invoke(*args):
    subprocess.run(cmd(*args),check=True)


def equivalent(a,b):
    skip = {"run","actor_s","replay_s","physics_s","drain_s","collect_s","gradient_s",
            "critic_s","wall_s","save_s","throughput","seconds","peak","rss","snapshot_mib"}
    def clean(d):
        if isinstance(d,list):
            return [clean(x) for x in d]
        if isinstance(d,dict):
            return {k:clean(x) for k,x in d.items() if k not in skip}
        return d
    for group in ("actions","settlements","episodes","updates"):
        rows = [lines(p,group,locate(p,verify_raw=False)[1]) for p in (a,b)]
        assert len(rows[0])==len(rows[1])
        for i,(x,y) in enumerate(zip(*rows)):
            for key in x:
                if key not in skip:
                    assert clean(x[key])==clean(y[key]),(group,i,key,str(x[key])[:300],str(y[key])[:300])
        print("IDENTICAL",group,len(rows[0]),digest(clean(rows[0])),digest(clean(rows[1])))
    for p in (a,b):
        last,meta = locate(p)
        s = torch.load(last/"learning.pt",weights_only=True)
        print("LEARNING",p.name,s["signature"],digest([s["adam"],s["value_adam"]]))
        if p==a:
            first = s["signature"]
        assert s["signature"]==first


def test_run(run,diag):
    profile = "diagnostic" if diag else "smoke"
    other = run.with_name(run.name+"-continuous")
    if diag:
        invoke("train170","--run",other.name,"--profile",profile)
    args = ["train170","--run",run.name,"--profile",profile]
    if not diag:
        args.extend(["--online","3","--seed","16601"])
    child = subprocess.Popen(cmd(*args))
    deadline = time.time()+2400
    target = 3 if diag else 2
    while child.poll() is None and time.time()<deadline:
        time.sleep(.2)
        if (run/"status.json").exists():
            state = read(run/"status.json")
            if state.get("batch")==target and state["state"]=="collecting":
                invoke("status170","--run",run.name)
                invoke("stop170","--run",run.name)
                break
    assert child.wait(timeout=2400)==0
    state = read(run/"status.json")
    assert state["state"]=="stopped" and state["progress"]["batches"]==target
    invoke("status170","--run",run.name,"--validate")
    point,meta = locate(run)
    u = lines(run,"updates",meta)[-1]
    if diag:
        assert len(set(u["lengths"]))>1 and any(u["bootstrap"])
        assert any(s and s["pending"] for s in u["slots"])
        assert u["progress"]["accepted"]>0
        print("LIVE_RESTART",u["starts"],u["lengths"],u["slots"])
    # Simulate interruption in an uncommitted next batch. No committed bytes removed.
    with (run/"actions.jsonl").open("ab") as f:
        f.write(b'{"interrupted":')
    invoke("resume170","--run",run.name,*(["--checkpoint",point.name] if diag else []))
    last,meta = locate(run)
    updates = lines(run,"updates",meta)
    actions = lines(run,"actions",meta)
    assert len(set(a["action"] for a in actions))==len(actions)
    u = updates[0]
    assert u["actor_before"]==u["actor_after"] and u["progress"]["accepted"]==0
    assert len(u["lengths"])==4 and u["budget"]==4
    accepted_next = False
    for k,v in enumerate(updates):
        m = v["progress"]
        assert v["critic_move"]>0 and m["batches"]==k+1 and m["attempts"]==k
        assert v["physical"]["limited"]<=v["physical"]["main"]*.1+1e-10
        assert v["budget"]==(32 if v["kind"]=="online" else 4)
        if v["kind"]=="online":
            assert v["lam_old"]==m["lam"]
        else:
            assert m["lam"]==max(0.,v["lam_old"]+m["risk"][-1]-.01) or abs(
                  m["lam"]-max(0.,v["lam_old"]+m["risk"][-1]-.01))<1e-12
        if k:
            prev = updates[k-1]
            assert v["actor_before"]==prev["actor_after"] and v["lam_old"]==prev["progress"]["lam"]
            if prev["proposal"] and prev["proposal"]["accepted"]:
                assert prev["pred_move"]>0
                x = next(a for a in actions if a["batch"]==k+1)
                assert x["actor"]==prev["actor_after"] and x["actor_version"]==prev["progress"]["accepted"]
                accepted_next = True
                print("NEXT_ACTION",x["action"],x["actor"],x["X"],x["logs"],x["reward"])
    assert accepted_next and read(run/"status.json")["state"]=="complete"
    if diag:
        assert updates[3]["kind"]=="calibration" and updates[4]["starts"]==[8,0,16,16]
        equivalent(other,run)
    else:
        print("FORMAL_FAILURES",[(a["task"],a["gs"],a["report"]["done"],a["reason"])
                                for a in actions if a["failure"]])
        assert any(a["failure"] and not a["report"]["done"] for a in actions)
        invoke("evaluate170","--run",run.name,"--checkpoint",last.name)
    for key in ("actor_s","replay_s","physics_s","partial_s","drain_s"):
        xs = [a.get(key,a["physics_s"]) for a in actions if
              (key not in ("physics_s","partial_s") or (key=="partial_s")==bool(a["failure"]))
              and (key!="drain_s" or a["drain_s"])]
        if xs:
            print("TIMING",key,len(xs),sum(xs)/len(xs),min(xs),max(xs))
    invoke("export170","--run",run.name)
    # Inject one bit in a test-only copy of the manifest. Put original bytes back.
    file = last/"commit.json"
    original = file.read_bytes()
    try:
        d = read(file)
        d["files"]["learning.pt"] = "0"*64
        write(file,d)
        try:
            locate(run,last.name)
            raise AssertionError("bad checkpoint admitted")
        except ValueError:
            pass
        assert locate(run)[0].name==name(len(updates)-1)
        print("FALLBACK",last.name,name(len(updates)-1))
    finally:
        file.write_bytes(original)
    assert locate(run)[0]==last


def tail(run,dll,lib,identity):
    c = config("diagnostic")
    tr = Trainer(dll,lib,c,identity)
    s = tr.fresh("initial",0)
    if not run.exists():
        run.mkdir()
        s.step()
        assert s.book.pending and s.b.report.pending
        s.save(run/"tail")
        while not s.b.stop:
            s.step()
        write(run/"expected.json",dict(trace=digest(s.trace),end=s.book.terminal))
        s.close()
        subprocess.run(cmd("verify170","--case","tail","--run",run.name),check=True)
    else:
        s.restore(run/"tail")
        assert s.book.pending
        print("TAIL_PENDING",s.book.pending,s.b.report.pending)
        while not s.b.stop:
            s.step()
        assert dict(trace=digest(s.trace),end=s.book.terminal)==read(run/"expected.json")
        assert len(s.book.records)==1 and s.book.records[0]["tail"] and s.b.report.done
        print("TAIL_IDENTICAL",digest(s.trace),s.book.terminal)
        s.close()


def verify(case,run,dll,lib,identity):
    if case=="math":
        from oracle170 import enumerate_kl,branches
        enumerate_kl(lib)
        branches()
    elif case=="tail":
        tail(run,dll,lib,identity)
    else:
        test_run(run,case=="continuity")
    print("PASS",case,identity["sha"],flush=True)
