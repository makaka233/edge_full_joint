"""Matched real-physics screen. Run from the single project root."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE/"runs/results/REBUILD176"
DEV=["175801","175802","175803"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def screen(seed,suffix,budget=7200):
    if not suffix.isalnum():
        raise ValueError("run suffix")
    name=f"{seed}_{suffix}"
    logdir=ROOT/("screen_"+name)
    logdir.mkdir(exist_ok=False,parents=True)
    jobs={}
    stop=time.monotonic()+budget
    def event(tag,**attrs):
        line=json.dumps(dict(event=tag,utc=datetime.now(timezone.utc).isoformat(),**attrs))
        with (logdir/"events.jsonl").open("a",encoding="utf8") as out:
            out.write(line+"\n")
        print(line,flush=True)
    def launch(task,*args):
        cmd=[sys.executable,"-B","-u","-m","training.deployment",*args]
        with (logdir/(task+".out")).open("x") as out, (logdir/(task+".err")).open("x") as err:
            jobs[task]=subprocess.Popen(cmd,cwd=BASE,stdout=out,stderr=err)
        event("start",name=task,pid=jobs[task].pid,command=cmd)
    f,a="F_"+name,"A_"+name
    if any((ROOT/run).exists() for run in (f,a)):
        raise FileExistsError(name)
    def train(run):
        launch(run,"joint176","--run",run,"--variant",run[0],"--size","16","--seed",str(seed),
               "--updates","84","--seconds","3500")
    def evaluate(run,initial=False):
        label="initial" if initial else "dev"
        launch(run+"_"+label,"evaluate176","--run",run,"--label",label,"--seeds",*DEV,
               *(["--initial"] if initial else []))
    train(f)
    done=set()
    waiting=[]
    first=True
    while jobs or waiting:
        for task,proc in list(jobs.items()):
            if proc.poll() is None:
                continue
            event("exit",name=task,code=proc.returncode)
            if proc.returncode:
                raise RuntimeError(task)
            del jobs[task]
            done.add(task)
            if task in (f,a):
                end=read(next((ROOT/task).glob("end_*.json")))
                if end["step"]!=84 or end["status"]!="complete":
                    raise RuntimeError("incomplete training")
                waiting.append(("eval",task))
            elif task==f+"_initial":
                waiting.append(("train",a))
        left=stop-time.monotonic()
        if (logdir/"pause").exists() or left<=0:
            event("stop_launch",seconds_left=left)
            return
        previous=ROOT.parent/"REBUILD175"/"L_175001_b"/"dev"
        older_active=(previous/"evaluation.json").is_file() and not (previous/"summary.json").exists()
        if first and (not older_active or left<budget-1200) and (ROOT/f/"latest.json").is_file():
            first=False
            evaluate(f,initial=True)
        while waiting and len(jobs)<2:
            mode,run=waiting.pop(0)
            if left<(2900 if mode=="train" else 1150):
                event("insufficient_time",seconds_left=left,omitted=run,mode=mode)
                return
            (train if mode=="train" else evaluate)(run)
        if jobs or waiting:
            time.sleep(10)
    result={k:read(ROOT/run/lab/"summary.json") for k,run,lab in
            (("F0",f,"initial"),("F",f,"dev"),("A",a,"dev"))}
    def cohort(y):
        return [(z["seed"],z["arrived"]) for z in y["results"]]
    assert all(cohort(r)==cohort(result["F0"]) for r in result.values())
    versions=[read(ROOT/run/"run.json") for run in (a,f)]
    if versions[0]["source"]!=versions[1]["source"] or versions[0]["dll"]!=versions[1]["dll"]:
        raise AssertionError("source or simulator mismatch")
    elapsed=time.monotonic()+budget-stop
    summary=dict(seconds=elapsed,seed=seed,commit=versions[1]["commit"],results=result)
    (logdir/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    event("comparison",seconds=elapsed,delay={k:v["mean_delay_s"] for k,v in result.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=176001)
    parser.add_argument("--suffix",default="a")
    args=parser.parse_args()
    screen(args.seed,args.suffix)
