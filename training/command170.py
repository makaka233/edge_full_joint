"""Windows Agent-D controls, always invoked from training.deployment."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import psutil
import torch
from training.credit169 import check
from training.environment import load_library
from training.live168 import digest
from training.storage170 import (LOGS,commit,encode,hashed,lines,locate,lock,read,resume_journal,write)
from training.trainer170 import Trainer,phase,episode
from training.verify166 import FLAGS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"runs/results/REBUILD170"
PROFILES = ["smoke","short","formal","diagnostic"]


def shell(*cmd):
    return subprocess.check_output(cmd,text=True).strip()


def config(profile,seed=None,online=None):
    c = read(Path(f"configs/deployment170_{profile}.json"))
    arm=os.environ.get("AGENTD171_ARM","corrected")
    check(arm in ("control","corrected"),"unknown 171 arm")
    c["arm171"]=arm
    if arm=="corrected":
        c["actor_beta1"]=0.
    if seed is not None:
        c["seed"] = seed
    if online is not None:
        c["online"] = online
    check(c["profile"]==profile and 0<=c["seed"]<2**32 and 1<=c["online"]<=100000
          and 1<=c["workers"]<=4 and c["interval"]==(2 if profile=="diagnostic" else 21)
          and [c[k] for k in ("envs","horizon","segment","gamma","device","dtype","torch_threads",
          "physical_limit","pure_fraction","max_halves","checkpoint_every","report_every","output")]
          ==[4,168,8,1,"cpu","float64",1,.1,.1,3,1,1,"runs/results/REBUILD170"]
          and c["entropy"]==dict(window=8,on=.5,off=.6,cap=.05) and c["keep"]>=2,
          "incompatible protocol")
    for key in ("streams","scenes"):
        seeds = sorted(v for row in c[key].values() for v in row)
        check(len(seeds)==len(set(seeds))==16 and seeds[0]>=0 and seeds[-1]+400004<2**32
              and all(b-a>400000 for a,b in zip(seeds,seeds[1:]) if (a-b)%4==0),
              "seed domains")
        for i,a in enumerate(seeds):
            check(all((b-a)%4 or b-a>400000 for b in seeds[i+1:]),"overlapping seed tables")
    return c


def prepare():
    t = time.perf_counter()
    check(sys.version_info[:2]==(3,11) and sys.maxsize>2**32,"Python 3.11 x64")
    deps = {}
    for line in Path("configs/requirements170.txt").read_text().splitlines():
        package,v = line.split("==")
        deps[package] = version(package)
        check(deps[package]==v,package+" expected "+v)
    code = {f.as_posix():hashed(f) for d in ["training","simulation/native","agents/deployment","configs"]
            for f in Path(d).rglob("*") if f.suffix in (".cpp",".h",".hpp",".py",".json",".txt")}
    identity = dict(schema=17101,sha=shell("git","rev-parse","HEAD"),sources=code,flags=FLAGS,
                    python=sys.version,dependencies=deps,compiler=shell("g++","--version").splitlines()[0],
                    cpu=platform.processor(),host=platform.platform())
    cache = BASE/"native"/digest(identity)[:16]
    hit = cache.is_dir()
    if not hit:
        tmp = cache.with_name(uuid4().hex)
        tmp.mkdir(parents=True)
        subprocess.run(["g++","-std=c++17","-O2","-shared","-DNDEBUG","-static","-static-libgcc",
                        "-static-libstdc++",*["-DREBUILD"+f for f in FLAGS.split()],
                        "simulation/native/interface168.cpp","-o",str(tmp/"engine.dll")],check=True)
        # Build the MSVC bridge in a child so no mapped pyd prevents directory rename.
        subprocess.run([sys.executable,"-B","-c","from training.verify165 import build; "
            "from pathlib import Path; import sys; build(Path.cwd(),Path(sys.argv[1]))",str(tmp)],check=True)
        write(tmp/"hashes.json",{p.name:hashed(p) for p in tmp.iterdir() if p.suffix in (".dll",".pyd")})
        tmp.rename(cache)
    identity["native"] = read(cache/"hashes.json")
    check(identity["native"]=={p.name:hashed(p) for p in cache.iterdir()
                              if p.suffix in (".dll",".pyd")},"damaged native cache")
    sys.path.insert(0,str(cache))
    import _joint165
    dll = load_library(cache/"engine.dll")
    print("BUILD",identity["sha"],identity["compiler"],identity["cpu"],identity["host"],
          deps,"cache",hit,cache,"seconds",time.perf_counter()-t,flush=True)
    return dll,_joint165,identity


def message(run,label,row):
    line = label+" "+encode(row)
    print(line,flush=True)
    with (run/"train.log").open("a",encoding="utf8") as f:
        f.write(line+"\n")


def report(run,u,acts,episodes):
    keep = "kind actor_before actor_after critic_before critic_after critic_move pred_move actor_adam critic_adam proposal progress pure lengths starts bootstrap lam_old physical physical_predict layer mse critic_parts actor_norm critic_norm reconstruction normalized budget entropy_used reward fixed collect_s gradient_s actor_s critic_s save_s wall_s rss peak snapshot_mib throughput signature".split()
    message(run,"UPDATE",{k:u[k] for k in keep})
    message(run,"SAMPLE",dict(**u["details"][0],record=acts[0]))
    message(run,"OUTCOMES",[dict(task=e["task"],gs=e["gs"],cost=e["cost"],f=e["f"],
                                   time=e["time"],done=e["report"]["done"],e2e=e["e2e"]) for e in episodes])
    message(run,"SLOTS",[(s["gs"],s["pending"],s["physics"]) if s else None for s in u["slots"]])


def train(args,run,dll,lib,identity):
    fresh = args.command=="train170"
    if fresh:
        c = config(args.profile,args.seed,args.online)
        run.mkdir(parents=True)
        for d in ("records","checkpoints","orphan","evaluation","figures"):
            (run/d).mkdir()
        for f in (*LOGS,"train.log","error.log"):
            (run/f).touch()
        write(run/"config.json",c)
        write(run/"identity.json",identity)
    else:
        c = read(run/"config.json")
        check(read(run/"identity.json")==identity,"incompatible engine, revision or host")
    with lock(run):
        tr = None
        proc = psutil.Process()
        state = dict(pid=proc.pid,born=proc.create_time(),start=time.time(),sha=identity["sha"],
                     slots=[None]*4,state="opening",checkpoint=None,run=str(run))
        status = run/"status.json"
        marker = run/"STOP"
        try:
            if fresh:
                tr = Trainer(dll,lib,c,identity)
                journal = []
                point = commit(run,tr,journal)
            else:
                clock = time.perf_counter()
                point,meta = locate(run,args.checkpoint)
                tr = Trainer(dll,lib,c,identity,point)
                journal = resume_journal(run,point,meta)
                marker.unlink(missing_ok=True)
                message(run,"RESTORED",dict(checkpoint=point.name,signature=tr.signature(),
                        progress=tr.m,seconds=time.perf_counter()-clock))
            state.update(progress=tr.m,checkpoint=point.name,state="ready")
            write(status,state)
            message(run,"START",state)
            def progress(kind,j,s,n):
                state["slots"][j] = dict(task=s.book.task,gs=n,settled=len(s.book.records),
                    physical=s.b.report.time,pending=s.b.report.pending,stopped=s.b.stop)
                state.update(state="collecting",batch=tr.m["batches"]+1,kind=kind,heartbeat=time.time())
                write(status,state)
                message(run,"GS",dict(slot=j,**state["slots"][j]))
            while phase(tr.m,c)!="complete" and not marker.exists():
                state["slots"] = [None]*4
                start = time.perf_counter()
                logs,raw = tr.run_batch(progress)
                state.update(state="saving")
                write(status,state)
                point = commit(run,tr,journal,logs,raw,start)
                u = logs["updates"][0]
                report(run,u,logs["actions"],logs["episodes"])
                for e in logs["episodes"]:
                    if e["f"]:
                        state["last_failure"] = e
                n = tr.m["batches"]
                state.update(state="committed",checkpoint=point.name,progress=tr.m,actor=u["actor_after"],
                             critic=u["critic_after"],reward=u["reward"],recent=u["proposal"],
                             eta_s=sum(x["wall_s"] for x in lines(run,"updates",read(point/"commit.json")))/n*
                             (1+c["online"]+c["online"]//c["interval"]-n))
                write(status,state)
                del raw,logs,u
                if args.pause_after and n>=args.pause_after:
                    break
            state.update(state="complete" if phase(tr.m,c)=="complete" else "stopped",end=time.time())
            write(status,state)
            message(run,"END",dict(state=state["state"],checkpoint=point.name,progress=tr.m))
        except BaseException:
            state.update(state="interrupted")
            write(status,state)
            with (run/"error.log").open("a",encoding="utf8") as f:
                traceback.print_exc(file=f)
            raise
        finally:
            if tr:
                tr.close()


def main(argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command",required=True)
    for key in ("prepare","check","verify","train","resume","status","stop","evaluate","export"):
        q = sub.add_parser(key+"170")
        if key not in ("prepare","check"):
            q.add_argument("--run",required=key not in ("train","verify"))
        if key=="train":
            q.add_argument("--profile",choices=PROFILES,default="smoke")
        if key=="verify":
            q.add_argument("--case",choices=["math","smoke","continuity","tail"],default="smoke")
        if key=="train":
            q.add_argument("--seed",type=int)
            q.add_argument("--online",type=int)
        if key in ("resume","train"):
            q.add_argument("--pause-after",type=int)
        if key in ("resume","evaluate"):
            q.add_argument("--checkpoint")
        if key=="status":
            q.add_argument("--validate",action="store_true")
        if key=="evaluate":
            q.add_argument("--slot",type=int,choices=range(4),default=0)
    args = p.parse_args(argv)
    check(os.name=="nt" and __debug__ and Path.cwd()==ROOT,"Windows repo root with assertions")
    cmd = args.command
    if hasattr(args,"run"):
        run = (BASE/(args.run or f"run-{time.time_ns()}-seed-{getattr(args,'seed',None) or 16601}")).resolve()
        check(run.parent==BASE and run.name.lower()!="native","use one run name below REBUILD170")
    if cmd in ("status170","stop170"):
        status = read(run/"status.json")
        status["alive"] = False
        try:
            pid = psutil.Process(status["pid"])
            if pid.create_time()==status["born"] and pid.is_running():
                status.update(alive=True,cpu=pid.cpu_percent(.15),rss=pid.memory_info().rss/2**20)
        except psutil.NoSuchProcess:
            pass
        status["elapsed"] = status.get("end",time.time())-status["start"]
        if cmd=="stop170":
            check(status["alive"] and "end" not in status,"no active trainer")
            (run/"STOP").touch()
            print("STOP requested at complete batch")
        elif args.validate:
            path,_ = locate(run)
            print("VALID",path.name)
        print(encode(status))
        return
    if cmd=="export170":
        from training.figures170 import export
        export(run)
        return
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dll,lib,identity = prepare()
    if cmd=="prepare170":
        return
    if cmd=="check170":
        for profile in PROFILES:
            c = config(profile)
            t = Trainer(dll,lib,c,identity)
            s = t.fresh("online",0)
            with torch.no_grad():
                d,_ = s.policy.decide(s.inputs()[0],s.stream.getrandbits(64))
                s.env.validate_layout(d.x.numpy())
            print("CHECK",profile,c["online"],s.version,s.policy.catalog_id,d.logs.tolist())
            s.close()
        print("READY",psutil.cpu_count(),psutil.virtual_memory().available,psutil.disk_usage(str(ROOT)).free)
    elif cmd=="verify170":
        sys.path.insert(0,str(ROOT/"tests"))
        from integration170 import verify
        verify(args.case,run,dll,lib,identity)
    elif cmd=="evaluate170":
        check(identity==read(run/"identity.json"),"evaluation identity")
        path,_ = locate(run,args.checkpoint)
        tr = Trainer(dll,lib,read(run/"config.json"),identity,path)
        sig = tr.signature()
        s = tr.fresh("evaluation",args.slot)
        t = time.perf_counter()
        while not s.b.stop:
            s.step()
        result = episode(s,"evaluation",time.perf_counter()-t,tr.c["fixed_lambda"])
        check(sig==tr.signature(),"evaluation mutated learner")
        result.update(checkpoint=path.name,signature=sig)
        write(run/"evaluation"/f"{path.name}-{args.slot}-{time.time_ns()}.json",result)
        print("EVAL",encode(result))
        s.close()
        tr.close()
    else:
        train(args,run,dll,lib,identity)
