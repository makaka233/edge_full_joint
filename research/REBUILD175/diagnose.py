"""Blind pre-update diagnostics. Reference command in PROTOCOL.md."""
import argparse
from pathlib import Path
import json
import numpy as np

R = Path(__file__).resolve().parents[2]/"runs/results/REBUILD175"
STOPS = [0,704,2992,3128,3296,4000,6288,6320]
NAMES = ["assignment","traffic","busy","pending","cpu","wire","radio"]


def read(run, n=None):
    lines = [json.loads(line) for line in (run/"updates.jsonl").read_text("utf8").splitlines()]
    # Checkpoint recovery may supersede unsaved lines from an interrupted session.
    rows = []
    for z in lines:
        rows = rows[:z["step"]-1]
        if z["step"] != len(rows)+1:
            raise RuntimeError("missing update")
        rows.append(z)
    if n and len(rows)<n:
        raise ValueError("not enough real updates")
    return rows[:n]


def compare(actual, pred):
    total = np.square(actual).sum()
    residual = np.square(pred-actual).sum()
    return float(residual/total) if total else None


def audit(run, rows):
    err, pred, real, norm, delay, repl, ends = [], [], [], [], [], [], []
    streams = []
    stage = []
    for z in rows:
        with np.load(run/z["trace"]) as d:
            x = d["x"].astype(float)
            if not np.isin(x,[0,1]).all() or not (x.sum(2)>=1).all():
                raise AssertionError("coverage")
            if np.any(x.transpose(0,2,1) @ d["stages"][:,:,6:8] > d["nodes"][:,:,1:]):
                raise AssertionError("capacity")
            if not np.isfinite(d["logp"]).all() or np.any(d["logp"]>1.e-8):
                raise AssertionError("log probability")
            ia = 2*z["pair"]
            common = d["order"][ia,:z["split"]]
            if not np.array_equal(x[ia][:,common], x[8][:,common]):
                raise AssertionError("prefix")
            true = d["actual"].astype(float)
            if not np.allclose(true[:,3296:].sum(1), d["cost"], atol=.00002,rtol=1.e-7):
                raise AssertionError("area")
            # Dwell supervision excludes settlement, raw return always includes it.
            true[:,3296:] = d["boundary_dwell"]
            y = d["prediction"].astype(float)
            real.append(true[ia]-true[8])
            pred.append(y[ia]-y[8])
            delay.extend(d["cost"][:8])
            repl.extend(x[:8].sum((1,2)))
            ends.extend(z["pending"])
            stage.extend(x[:8].sum(2))
            norm.append(float(z["joint_kl"]))
            streams.append(np.stack((d["values"][:8], d["cost"][:8]/1.e6,
                                     d["t"][:8]),axis=-1).reshape(4,2,3))
            err.append(z["td_bias"])
    a,p = map(np.stack,(real,pred))
    s = np.stack(streams).transpose(1,0,2,3).reshape(4,-1,3)
    future = {}
    for k in (2,4,8,16,32,84,168):
        audit_rows = []
        for seq in s:
            for i in range(len(seq)-k+1):
                if seq[i,2]+k>168:
                    continue
                if seq[i,2]+k==168:
                    tail = 0.
                elif i+k==len(seq):
                    continue
                else:
                    tail = seq[i+k,0]
                audit_rows.append((seq[i,0],seq[i:i+k,1].sum(),tail))
        if audit_rows:
            v,g,t = np.array(audit_rows).T
            future[str(k)] = dict(samples=len(v),predicted=float(v.mean()),real_cost=float(g.mean()),
                                  bootstrap=float(t.mean()),bias=float((v-g-t).mean()),
                                  mae=float(abs(v-g-t).mean()))
    rdiff = a[:,3296:].sum(1)
    pdiff = p[:,3296:].sum(1)
    nonzero = np.abs(rdiff)>1.e-5
    done = sum(z["arrivals"] for z in rows)
    stats = dict(start=rows[0]["step"], step=rows[-1]["step"], updates=len(rows),
                 main_periods=8*len(rows), branch_periods=2*len(rows), main_arrived=done,
                 seconds=float(sum(z["seconds"] for z in rows)), all_legal=True,
                 avg_area_million=float(np.mean(delay)/1.e6),
                 median_area_million=float(np.median(delay)/1.e6), max_pending=int(max(ends)),
                 median_pending=float(np.median(ends)), last_pending=ends[-8:][1::2],
                 avg_replicas=float(np.mean(repl)), stage_replicas=np.mean(stage,0).round(2).tolist(),
                 corrected_coeff_mean=np.mean([z["beta"] for z in rows],0).round(5).tolist(),
                 avg_kl=float(np.mean(norm)), max_mean_kl=max(norm),
                 max_replay_error=max((z["replay_error"] for z in rows if z["replay_error"] is not None), default=None),
                 mean_step=float(np.mean([z["fraction"] for z in rows])),
                 ratio_to_zero={name:compare(a[:,i:j],p[:,i:j]) for name,i,j in zip(NAMES,STOPS,STOPS[1:])},
                 area_ratio=compare(rdiff,pdiff), informative=int(nonzero.sum()),
                 correct=int(((rdiff*pdiff>0)&nonzero).sum()), value_checks=future)
    if rows[0]["step"]==1 and not rows[-1]["step"]%84:
        stats["settled_training_delay_s"] = sum(delay)/done
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",required=True)
    parser.add_argument("--until", type=int)
    parser.add_argument("--last",type=int)
    args = parser.parse_args()
    run = R/args.run
    rows = read(run,args.until)
    data = audit(run,rows[-args.last:] if args.last else rows)
    content = json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)
    (run/f"diag_{data['start']:04d}_{data['step']:04d}.json").write_text(content,encoding="utf8")
    print(content)
