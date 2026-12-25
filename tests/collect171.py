import hashlib, json, subprocess, sys, time, shutil
from pathlib import Path

# Observe immutable, fully renamed batch directories only. The CLI is unmodified.
out = Path("runs/results/REBUILD170")
run = out/"pair171"
local = out/"pair171-local-only"
local.mkdir()
cmd = [sys.executable,"-B","-u","-m","training.deployment","train170",
       "--profile","short","--seed","16601","--online","50","--run","pair171"]
import os
arm=os.environ["AGENTD171_ARM"]
print("ARM",arm)
print("COMMAND",cmd,flush=True)
with (local/"stdout.log").open("w",encoding="utf8") as stdout:
    child = subprocess.Popen(cmd,stdout=stdout)
    prior_end = {}
    n = 1
    while n<=53:
        point = run/"checkpoints"/f"batch-{n:06d}"
        if point.is_dir():
            d = json.loads((point/"commit.json").read_text())
            dst = local/f"frozen{n-1}.pt"
            shutil.copyfile(point/"learning.pt",dst)
            assert hashlib.sha256(dst.read_bytes()).hexdigest()==d["files"]["learning.pt"]
            chunk = run/"records"/point.name
            def rows(k):
                return [json.loads(x) for x in (chunk/(k+".jsonl")).read_text().splitlines()]
            u, = rows("updates")
            a = rows("actions")
            e = rows("episodes")
            assert u["progress"]["batches"]==n and len(a)==sum(u["lengths"])
            assert abs(u["reward"]-sum(r["reward"] for r in a)/u["budget"])<1e-10
            assert abs(u["fixed"]+sum(r["cost"] for r in a)/u["budget"])<1e-10
            delta = []
            for j in range(4):
                slot = [r for r in a if r["slot"]==j]
                first,last = slot[0],slot[-1]
                pre = 0.
                count = 0
                if first["gs"]>1:
                    prior = dict(prior_end[first["task"]])
                    pre,count = prior["delay"],prior["completed"]
                prior_end[first["task"]] = last["report"]
                delta.append([last["report"]["delay"]-pre,last["report"]["completed"]-count])
            p = u["proposal"]
            de = sum(x[0] for x in delta)
            co = sum(x[1] for x in delta)
            if arm=="corrected" and p and p["accepted"]:
                assert sum(p["slopes"])>0
            z = dict(arm=arm,cos=p.get("alignment") if p else None,
                     err=u["reconstruction"],online=u["progress"]["online"],n=n-1,kind=u["kind"],actor=u["actor_after"],before=u["actor_before"],
                     critic=u["critic_after"],lam=u["lam_old"],budget=u["budget"],lengths=u["lengths"],
                     starts=u["starts"],steps=len(a),reward=u["reward"],fixed=u["fixed"],
                     areaCost=sum(x["physical"] for x in a),extra=sum(x["extra"] for x in a),
                     f=sum(x["failure"] for x in a),e2e=[x["e2e"] for x in e if not x["f"]],
                     term=[[r["scene"],r["gs"],r["time"],r["f"],r["reason"],r["cost"]] for r in e],
                     pending=[x["pending"] if x else None for x in u["slots"]],
                     completed=co,delay=de,mean=de/co if co else None,
                     replicas=sum(x["replicas"] for x in a)/len(a),pure=u["pure"],
                     entropy=u["normalized"],entropy_on=u["progress"]["entropy"]["active"],
                     move=p["move"] if p else 0.,accept=p["accepted"] if p else None,
                     kl=[q["kl"] for q in p["trials"]] if p else [],
                     mainlayers=u["layer"],aux=u["physical"]["limited"],critic_move=u["critic_move"],g=u["physical"]["main"],grad=u["critic_norm"],
                     seconds=u["wall_s"],peak=u["peak"])
            print("BATCH",json.dumps(z,separators=(",",":"),allow_nan=False),flush=True)
            n += 1
        elif child.poll() is not None and not point.is_dir():
            break
        else:
            time.sleep(1)
    code = child.wait()
if code or n!=54:
    print((local/"stdout.log").read_text(encoding="utf8")[-2200:])
    raise RuntimeError((code,n))
status = json.loads((run/"status.json").read_text())
assert status["state"]=="complete"
print("TRAINED",json.dumps(status["progress"]),flush=True)

