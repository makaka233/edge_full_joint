"""Supervise the two-hour matched screen after the initial F run has started."""
from pathlib import Path
import subprocess
import sys
import json
import time
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/"runs/results/REBUILD175"
F, L = "F_175001_b", "L_175001_b"
SEEDS = ["175801","175802","175803"]
HERE = ROOT/"screen_175001_b"


def read(path):
    return json.loads(path.read_text("utf8"))


def log(event, **items):
    line = json.dumps(dict(event=event,time=datetime.now(timezone.utc).isoformat(),**items))
    with (HERE/"events.jsonl").open("a",encoding="utf8") as f:
        f.write(line+"\n")
    print(line,flush=True)


def launch(name,*arguments):
    cmd = [sys.executable, "-B","-u","-m","training.deployment",*arguments]
    with (HERE/(name+".out")).open("x") as out, (HERE/(name+".err")).open("x") as err:
        p = subprocess.Popen(cmd,cwd=BASE,stdout=out,stderr=err)
    log("start",name=name,pid=p.pid,command=cmd)
    return p


def main():
    HERE.mkdir(exist_ok=False)
    ref = read(ROOT/F/"run.json")
    since = datetime.fromisoformat(ref["start"]).timestamp()
    log("monitor",commit=ref["commit"],since=since)
    jobs = {}
    final = {}
    while True:
        remain = since+7200-time.time()
        if (HERE/"pause").exists() or remain <= 0:
            log("stop_launch",seconds_left=remain)
            return
        for name, p in list(jobs.items()):
            rc = p.poll()
            if rc is not None:
                log("exit",name=name,status=rc)
                if rc:
                    raise RuntimeError(name)
                del jobs[name]
        if "control" not in final and (ROOT/F/"init_dev"/"summary.json").exists():
            if remain < 2750:
                raise TimeoutError("not enough time for L and validation")
            jobs["control"] = launch("control","joint175","--run",L,"--seed","175001",
                                      "--variant","L","--updates","120","--seconds","2900")
            final["control"] = True
        for run in (F,L):
            if run in final or not (ROOT/run).exists():
                continue
            end = next((ROOT/run).glob("end_*.json"),None)
            if end is None:
                if (ROOT/run/"pause").exists():
                    raise RuntimeError("pause flag in "+run)
                continue
            if read(end)["step"] != 120 or read(end)["status"]!="complete":
                raise RuntimeError("unmatched runs")
            if read(ROOT/run/"run.json")["source"]!=ref["source"]:
                raise RuntimeError("different training versions")
            if remain < 1250:
                raise TimeoutError("insufficient time for a complete evaluation")
            jobs[run]=launch(run,"evaluate175","--run",run,"--label","dev","--seeds",*SEEDS)
            final[run] = True
        if F in final and L in final and not jobs:
            summaries = {n:read(ROOT/run/label/"summary.json") for n,run,label in
                         (("F0",F,"init_dev"),("F",F,"dev"),("L",L,"dev"))}
            def cohort(s):
                return [(row["seed"],row["arrived"]) for row in s["results"]]
            if not all(cohort(s)==cohort(summaries["F"]) for s in summaries.values()):
                raise RuntimeError("unmatched exogenous streams")
            result=dict(commit=ref["commit"],elapsed_s=time.time()-since,results=summaries)
            (HERE/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf8")
            log("complete",elapsed=result["elapsed_s"],delay={n:v["mean_delay_s"] for n,v in summaries.items()})
            return
        time.sleep(12)


if __name__=="__main__":
    main()
