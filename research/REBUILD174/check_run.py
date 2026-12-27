"""Aggregate only complete recorded updates. No fitting, trajectory edits or projection."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"runs/results/REBUILD174"
GROUPS = ("dispatch", "traffic", "busy", "remaining", "cpu", "link", "access")


def report(root, limit=None):
    rows = [json.loads(s) for s in (root/"updates.jsonl").read_text("utf8").splitlines() if s]
    if limit is not None:
        if limit <= 0 or limit > len(rows):
            raise ValueError(f"requested {limit} updates, available {len(rows)}")
        rows = rows[:limit]
    if not rows or [r["step"] for r in rows] != list(range(1,len(rows)+1)):
        raise ValueError("need one uninterrupted prefix or a reconciled session")
    def v(key):
        return np.asarray([r[key] for r in rows])
    zeros = v("zero_diff_mse").sum(0)
    real = v("phys_diff_mse").sum(0)
    effect = {}
    for key, a,b in zip(GROUPS,real,zeros):
        effect[key] = float(a/b) if b > 0 else None
    target, forecast, sign, pair_diff = [], [], [], []
    for r in rows:
        with np.load(root/r["trace"],allow_pickle=False) as record:
            x = record["x"]
            if x.shape!=(10,22,32) or not np.all(x.sum(2)>=1) or not np.isin(x,[0,1]).all():
                raise ValueError("invalid physical coverage")
            for col in (0,1):
                load = record["stages"][:,:,6+col][:,None,:] @ x
                if np.any(load[:,0,:] > record["nodes"][:,:,1+col]):
                    raise ValueError("RAM or storage exceeded")
            if not np.isfinite(record["logp"]).all():
                raise ValueError("invalid probability")
            target.extend(record["targets"][:8])
            forecast.extend(record["values"][:8])
            i = 2*r["pair"]
            dx = (x[i].astype(float)-x[8]).ravel()
            changed = dx!=0
            diff = (record["prediction"][i,:704]-record["prediction"][8,:704])*dx
            sign.extend(diff[changed] < 0)
            pair_diff.append(int(changed.sum()))
    k = np.asarray(forecast)
    y = np.asarray(target)
    return dict(n=len(rows), time=rows[-1]["total_seconds"], main_periods=8*len(rows),
                shadow_periods=2*len(rows), arrivals=int(v("arrivals").sum()),
                throughput_s=rows[-1]["total_seconds"]/len(rows),
                peak_backlog=int(v("pending").max()), mean_replicas=float(v("replicas").mean()),
                current_backlog=int(v("pending")[-1,1::2].sum()),
                accepted=int((v("fraction")>0).sum()), median_fraction=float(np.median(v("fraction"))),
                max_joint_empirical_kl=float(v("kl").max()), mean_actor_step=float(v("actor_step").mean()),
                V=float(k.mean()), G=float(y.mean()), value_mse_over_zero=float(np.square(k-y).sum()/np.square(y).sum()),
                diff_mse_over_zero=effect, changed=int(sum(pair_diff)),
                dispatch_negative=float(np.mean(sign)) if sign else None,
                max_area_gap=float(v("max_area_gap").max()),
                latest_utc=rows[-1]["utc"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--limit", type=int)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if not args.run.replace("_","").isalnum():
        raise ValueError("run name")
    root = ROOT/args.run
    s = report(root, args.limit)
    data = json.dumps(s, indent=2, allow_nan=False)
    if args.save:
        with (root/f"review_{s['n']:04d}.json").open("x",encoding="utf8") as out:
            out.write(data+"\n")
    print(data)
