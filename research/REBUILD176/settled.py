"""Same-seed natural settlements. A partly completed scene is never reported as a delay."""
import argparse
from pathlib import Path
import json
import numpy as np

BASE=Path(__file__).resolve().parents[2]


def load(where):
    report=json.loads((where/"summary.json").read_text(encoding="utf8"))
    results={}
    for scene in report["results"]:
        rows=[json.loads(line) for line in (where/scene["evidence"]).read_text(encoding="utf8").splitlines()]
        if rows[0]["event"]!="begin" or rows[-1]["event"]!="complete":
            raise ValueError("incomplete evidence")
        seq=[r for r in rows if r["event"]=="step"]
        if len(seq)!=168 or seq[-1]["pending"] or seq[-1]["completed"]!=seq[-1]["arrived"]:
            raise ValueError("unsettled requests")
        x=np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(s["layout"]),dtype=np.uint8),
                                  bitorder="little").reshape(22,32) for s in seq]).astype(int)
        k=x.sum(2)
        if (k<1).any():
            raise ValueError("coverage")
        flips=np.abs(np.diff(x,axis=0)).sum((1,2))
        count=np.abs(np.diff(k,axis=0)).sum(1)
        # Minimal number of same-stage node substitutions once copies added or
        # removed at each stage are discounted. A change is not a quality gain.
        moved=(flips-count)/2
        p=np.asarray([r["boundary_pending"] for r in seq])
        costs=np.asarray([r["cost"] for r in seq])
        arrived=[r["arrived"] for r in seq]
        mean=float(costs.sum()/arrived[-1])
        if not np.isclose(mean,scene["mean_delay_s"],atol=1.e-9):
            raise ArithmeticError("wrong exposure denominator")
        results[scene["seed"]]=dict(arrived=arrived[-1],cost=float(costs.sum()),mean_delay_s=mean,
            peak_boundary_pending=int(p.max()),median_boundary_pending=float(np.median(p)),
            end_pending=int(p[-1]),tail=float(seq[-1]["tail"]),
            avg_replicas=float(k.sum(1).mean()),stage_means=k.mean(0).round(3).tolist(),
            stage_std=k.std(0).round(3).tolist(),mean_action_flips=float(flips.mean()),
            mean_matched_stage_moves=float(moved.mean()),unique_layouts=len({r["layout"] for r in seq}),
            unique_counts=len(np.unique(k,axis=0)),arrivals=arrived,
            exogenous=[r["fingerprint"][0] for r in seq])
    return results


def summarize(folders):
    data={k:load(path) for k,path in folders.items()}
    first=next(iter(data.values()))
    for entries in data.values():
        if set(entries)!=set(first):
            raise ValueError("different scenes")
        for seed,g in entries.items():
            if g["arrivals"]!=first[seed]["arrivals"] or g["exogenous"]!=first[seed]["exogenous"]:
                raise ValueError("different requests")
    for entries in data.values():
        for g in entries.values():
            g.pop("arrivals")
            g.pop("exogenous")
    metrics={}
    for label,entries in data.items():
        total=sum(z["arrived"] for z in entries.values())
        mean=sum(z["cost"] for z in entries.values())/total
        metrics[label]=dict(arrived=total,mean_delay_s=mean,peak_pending=max(z["peak_boundary_pending"] for z in entries.values()))
    return dict(metrics=metrics,per_seed=data)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--round",choices=(175,176),type=int,required=True)
    ap.add_argument("--suffix")
    ap.add_argument("--seed",type=int)
    args=ap.parse_args()
    root=BASE/f"runs/results/REBUILD{args.round}"
    name=str(args.seed or args.round*1000+1)+"_"+(args.suffix or ("b" if args.round==175 else "a"))
    control="L" if args.round==175 else "A"
    initial="init_dev" if args.round==175 else "initial"
    folders=dict(F0=root/("F_"+name)/initial,F=root/("F_"+name)/"dev")
    folders[control]=root/(control+"_"+name)/"dev"
    result=summarize(folders)
    (root/("screen_"+name)/"settled.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(result["metrics"])
