"""Posthoc plotting and read-only archival valuation of the sealed forks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch

from edge_joint.core_value import R2Value
from scripts.exp125r4_calibrate import BASE, ROOT, PERIODS, load, predecision
from scripts import exp124_train as engine


def plots():
    plt_dir = ROOT/"figures"
    plt_dir.mkdir(exist_ok=True)
    for p in PERIODS:
        files = {a:ROOT/"jobs"/f"p{p}.{a}.json" for a in ("KEEP","REDEPLOY")}
        if not all(path.exists() for path in files.values()):
            continue
        fig, axes = plt.subplots(3,2,figsize=(11,8),sharex=True)
        for name,path in files.items():
            branch = engine.read(path)
            rows, pressure = branch["rows"],branch["pressures"]
            xs = range(1,len(rows)+1)
            for ax, ylabel, values in (
                (axes[0,0],"Raw Reward",[r["reward_raw"] for r in rows]),
                (axes[0,1],"Penalized E2E (ms)",[1000*r["e2e_penalized"] for r in rows]),
                (axes[1,0],"CPU outstanding work",[sum(r["cpu_work"]) for r in pressure[:-1]]),
                (axes[1,1],"Wired outstanding work",[sum(r["wired_work"]) for r in pressure[:-1]]),
                (axes[2,0],"Deployment cost",[r["holding_cost"]+r["switch_cost"] for r in rows]),
                (axes[2,1],"Censored requests",[r["censored"] for r in rows])):
                ax.plot(xs,values,"o-",ms=3,label=name)
                ax.set_ylabel(ylabel)
        axes[0,0].legend()
        fig.suptitle(f"Saved period {p}: identical requests, different initial action")
        fig.supxlabel("Scored decision period since intervention")
        fig.tight_layout()
        fig.savefig(plt_dir/f"pair_p{p}.png",dpi=150)
        plt.close(fig)


def compare_archived_r2():
    torch.set_num_threads(1)
    path = Path("runs/results/EXP125R2/value_replay_v2/D.train.C.20320111/critic.last.pt")
    index = engine.read("research/EXP125R2/evidence/local_artifact_index.json")
    assert engine.sha(path) == index["files"][path.as_posix()]["sha256"]
    critic = R2Value(1257101)
    critic.restore(torch.load(path,map_location="cpu",weights_only=False))
    protocol = engine.read(ROOT/"protocol.json")
    verdict = engine.read(ROOT/"calibration.json")
    out = {}
    for p in PERIODS:
        row = protocol["candidates"][str(p)]
        if not row.get("changed_bits"):
            continue
        s, _, _ = load(p)
        critic.reset_prediction_history()
        for past in s["rows"]:
            assert past["period"] < p
            critic.observe_reward(past["rho"],past["world"],past["period"])
        q = critic.q_values(critic.contextualize(predecision(s)),row["candidate"]["matrix"])
        out[str(p)] = dict(Q=q.tolist(), delta=float(q[1]-q[0]),
            preference="REDEPLOY" if q[1]>q[0] else "KEEP",
            physical=verdict["outcomes"][str(p)].get("difference"))
    engine.write(ROOT/"archival_R2_ranking.json",dict(checkpoint=str(path),sha256=engine.sha(path),states=out,
        scope="Posthoc frozen historical critic; no refitting; predicts different continuation from the fork."))


def protect():
    files = engine.read("runs/results/EXP125R2/protected_before.json")["files"]
    index = engine.read("research/EXP125R2/evidence/local_artifact_index.json")["files"]
    mutable = {"finish_stdout.log","finish_stderr.log","completion_status.json"}
    for name, record in index.items():
        path = Path(name)
        if path.parent==Path("runs/results/EXP125R2") and path.name in mutable:
            if path.name!="completion_status.json":
                with path.open("rb") as stream:
                    assert hashlib.sha256(stream.read(record["bytes"])).hexdigest()==record["sha256"]
            continue
        files[name] = record
    def mismatch(pair):
        name,record = pair
        p=Path(name)
        return name if not p.is_file() or p.stat().st_size!=record["bytes"] or engine.sha(p)!=record["sha256"] else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        changed=[p for p in pool.map(mismatch,files.items()) if p]
    old=set(subprocess.check_output(["git","ls-tree","-r","--name-only",BASE],text=True).splitlines())
    changed_tracked=set(subprocess.check_output(["git","diff",BASE,"--name-only"],text=True).splitlines()) & old
    unchanged=not changed and changed_tracked <= {"scripts/exp125_train.py"}
    engine.write(ROOT/"protection.json",dict(passed=unchanged,protected_files=len(files),changed=changed,
        authorized_driver_changes=sorted(changed_tracked),bytes=sum(r["bytes"] for r in files.values())))
    assert unchanged


if __name__=="__main__":
    engine.ROOT=ROOT
    plots()
    compare_archived_r2()
    protect()
