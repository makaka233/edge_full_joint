"""Audit REBUILD176 samples without assigning real returns to unexecuted draws."""
from pathlib import Path
import argparse
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/"runs/results/REBUILD176"


def read(path,n=None):
    rows=[]
    for line in (path/"updates.jsonl").read_text(encoding="utf8").splitlines():
        d=json.loads(line)
        rows=rows[:d["step"]-1]
        if len(rows)+1!=d["step"]:
            raise ValueError("nonconsecutive evidence")
        rows.append(d)
    if n and n>len(rows):
        raise ValueError("requested records do not exist")
    return rows[:n]


def ratio(a,b):
    den=np.square(a).sum()
    return float(np.square(a-b).sum()/den) if den else None


def level(x):
    return dict(mean=float(x.mean()),median=float(np.median(x)),max=float(x.max()))


def audit(root,rows):
    y,p,grid,probs,estimate,cost,actual,cleared = [],[],[],[],[],[],[],[]
    states=[]
    prediction=[]
    identities=[]
    for row in rows:
        i=2*row["pair"]
        with np.load(root/row["trace"]) as d:
            x=d["latent_x"].astype(float)
            if not (np.isin(x,[0,1]).all() and (x.sum(-1)>=1).all() and
                    (x.transpose(0,1,3,2)@d["stages"][:,None,:,6:8]<=d["nodes"][:,None,:,1:]).all()):
                raise AssertionError("invalid proposal")
            selected=d["selected"]
            ix=np.arange(len(selected))
            np.testing.assert_array_equal(x[ix,selected],d["x"])
            prob=d["prob"]
            if not np.isfinite(prob).all() or prob.min()<=0:
                raise AssertionError("support")
            np.testing.assert_allclose(prob.sum(-1),1.,rtol=1.e-12)
            np.testing.assert_allclose(d["latent_lp"].sum(-1)+np.log(prob[ix,selected]),
                                      d["logp"],rtol=1.e-11)
            np.testing.assert_allclose(d["actual"][:,3296:].sum(1),d["cost"],atol=2.e-5,rtol=1.e-7)
            truth=d["boundary_dwell"].astype(float)
            truth_grid=np.concatenate((truth[:,:704].reshape(-1,22,32).sum(1),
                truth[:,704:2992].reshape(-1,22,104).sum(1)),1)
            def delta(a):
                return a[i]-a[8]
            actual.append(delta(truth_grid))
            grid.append(delta(d["readout"].astype(float)))
            true=np.concatenate((d["actual"][:,:3296],truth),1)
            y.append(delta(true))
            p.append(delta(d["prediction"].astype(float)))
            probs.extend(prob[:8])
            estimate.extend(d["estimates"][:8])
            prediction.extend(d["estimates"][ix,selected][:8])
            cost.extend(d["cost"][:8])
            identities.extend(d["x"][:8].sum(2))
            states.append(np.stack((d["values"][:8],d["cost"][:8]/1.e6,
                                    d["t"][:8]),-1).reshape(4,2,3))
            if row["step"]%84==0:
                cleared.append(row["step"])
    y,p,actual,grid=map(np.stack,(y,p,actual,grid))
    probs,estimate,cost=map(np.asarray,(probs,estimate,cost))
    def accuracy(a,b):
        return dict(n=int((a!=0).sum()),correct=int((a*b>0).sum()),ratio=ratio(a,b))
    vchecks=[]
    s=np.stack(states).transpose(1,0,2,3).reshape(4,-1,3)
    for j in range(0,s.shape[1]-167,168):
        seg=s[:,j:j+168]
        if seg[0,0,2]!=0 or seg[0,-1,2]!=167:
            continue
        future=seg[:,::-1,1].cumsum(1)[:,::-1]
        for l,r in ((0,20),(20,64),(64,120),(120,160),(160,168)):
            pred=seg[:,l:r,0]
            true=future[:,l:r]
            vchecks.append(dict(first=j+l,last=j+r-1,mean_prediction=float(pred.mean()),
                                mean_realized=float(true.mean()),mae=float(np.abs(pred-true).mean())))
    limits=(0,704,2992,3128,3296,4000,6288,6320)
    summary=dict(start=rows[0]["step"],end=rows[-1]["step"],all_draws_legal=True,
        arrivals=sum(z["arrivals"] for z in rows),seconds=sum(z["seconds"] for z in rows),
        issued_periods=8*len(rows),branch_periods=2*len(rows),replicas=level(np.sum(identities,1)),
        pending=level(np.array([z["pending"] for z in rows])),
        period_area_million=level(cost/1.e6),max_kl=max(z["joint_kl"] for z in rows),
        publication_count=sum(z["physics_fraction"]>0 for z in rows),
        peak_probability=level(probs.max(1)),
        expected_cost_under_model=level((estimate*probs).sum(1)),
        uniform_cost_under_model=level(estimate.mean(1)),chosen_cost_under_model=level(np.array(prediction)),
        teacher_ratios=[ratio(y[:,a:b],p[:,a:b]) for a,b in zip(limits,limits[1:])],
        teacher_total=accuracy(y[:,3296:].sum(1),p[:,3296:].sum(1)),
        resource_readout=[accuracy(actual[:,a:b].sum(1),grid[:,a:b].sum(1)) for a,b in ((0,32),(32,136),(0,136))],
        value_million=vchecks,settled_at=cleared)
    if rows[0]["step"]%84==1 and rows[-1]["step"]%84==0:
        summary["settled_train_delay_s"]=float(cost.sum()/summary["arrivals"])
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",required=True)
    ap.add_argument("--until",type=int)
    args=ap.parse_args()
    root=ROOT/args.run
    rows=read(root,args.until)
    out=audit(root,rows)
    content=json.dumps(out,indent=2,allow_nan=False)
    (root/f"diagnosis_{len(rows):04d}.json").write_text(content,encoding="utf8")
    print(content)
