"""Diagnostic ranking only. Never emits a deployment, expert label or checkpoint."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from simulation.catalog192 import BUS,draw
from simulation.world192 import OUT,revision
from training.run192 import write

def factors(x,work,cap):
    k=x.sum(-1,keepdims=True)
    if np.any(k==0):raise ValueError('uncovered')
    z=x*work/cap/k
    return np.einsum('...ij,ib->...jb',z,np.eye(8)[BUS])

def cold_data():
    X=[];Y=[];L=[]
    folder=OUT/'h3_duration'
    for u in range(1,161):
        paths=sorted(folder.glob(f'e{u:05d}_*.npz'))
        if len(paths)!=4:raise ValueError(u)
        for path in paths:
            _,i,a=path.stem.split('_')
            s=draw('fit',int(i))
            with np.load(path) as f:
                w=f['exposure'][0,:s.n]/7200
                # Observed mean CPU capacity over the first two hours is
                # deliberately NOT used as a predictor of new systems.
                cap=s.exogenous(1)[1][0,:s.n]
                rate=f['history'][:8].sum((0,1))/7200
                if a=='0':L.append(rate)
                else:np.testing.assert_array_equal(rate,L[-1])
                X.extend(factors(f['x'][0],s.work,cap)@rate)
                Y.extend(w)
    return np.asarray(X),np.asarray(Y),np.stack(L)

def fit(x,y):
    positive=x[x>0.]
    if np.any(y[x==0.]!=0.):raise ValueError('unexplained CPU residence')
    edges=np.unique(np.quantile(positive,np.linspace(0.,1.,round(np.sqrt(len(positive)))+1)[1:-1]))
    def bucket(v):return np.where(v>0,1+np.searchsorted(edges,v),0)
    g=bucket(x)
    count=np.bincount(g)
    if np.any(count==0):raise ValueError('empty bin')
    means=np.bincount(g,y)/count
    logs=np.bincount(g,np.log1p(y))/count
    return bucket,dict(edges=edges,count=count,mean=means,log=logs)

def linear_score(rates,m,bucket,table):
    # rates: rows x business, m: action x node x business.
    u=np.einsum('ab,djb->adj',rates,m)
    return table[bucket(u)].sum(-1).mean(0)

def test(case,L,bucket,tables):
    p=OUT/'crossed_a'
    s=draw('audit',case)
    with np.load(p/f'{case}.npz') as f:
        m=factors(f['x'],s.work,f['caps'][0,:s.n])
        m0=L.mean(0,keepdims=True)
        collapsed=L.sum(1,keepdims=True)*(m0/m0.sum())
        scores={
            'mean_arrivals':linear_score(m0,m,bucket,tables['mean']),
            'joint_arrivals':linear_score(L,m,bucket,tables['mean']),
            'total_only':linear_score(collapsed,m,bucket,tables['mean']),
            'joint_log':linear_score(L,m,bucket,tables['log']),
            'max_cpu':np.max(m@f['rates'].sum(0),axis=1),
        }
        # Only now access held-out outcomes. No case-specific model fitting.
        held=f['frames'][:,4:]
        requests=held[:,:, :,0].sum((1,2))
        assert np.all(requests==requests[0])
        costs=held[:,:,-1,20].sum(1)
        severe=(held[:,:,:,4].max(-1)>10000).sum(1)
        cpu=f['exposure'][:,4:,:s.n].sum((1,2))
        # Each one-step ledger here includes final natural drain.
        np.testing.assert_allclose(f['exposure'][:,4:].sum((1,2)),costs,rtol=2.e-8)
    res={}
    i,j=np.triu_indices(len(costs),1)
    for key,v in scores.items():
        k=v.argmin()
        rank=np.sign(v[i]-v[j])*np.sign(costs[i]-costs[j])
        res[key]=dict(cost=costs[k],cpu=cpu[k],severe=severe[k],best=costs[k]==costs.min(),
            concordance=float(.5+.5*rank.mean()),ties=int((rank==0).sum()))
    return dict(index=case,requests=requests[0],mean=costs.mean(),results=res)

def assess(records):
    names=records[0]['results'].keys()
    col=lambda key:np.array([[r['results'][k][key] for r in records] for k in names])
    c=col('cost')
    total=sum(x['requests'] for x in records)
    out={k:dict(delay=c[i].sum()/total,cpu=col('cpu')[i].sum()/total,
                severe=col('severe')[i].sum(),top=int(col('best')[i].sum()),
                ties=col('ties')[i].sum(),concordance=col('concordance')[i].mean()) for i,k in enumerate(names)}
    rng=np.random.default_rng(192950)
    ix=rng.integers(0,len(records),(4000,len(records)))
    for i,k in enumerate(names):
        if i==1:continue
        wins=int((c[1]<c[i]).sum())
        draws=1-c[1,ix].sum(-1)/c[i,ix].sum(-1)
        out[k].update(joint_better=wins,equal=int((c[1]==c[i]).sum()),
                      gain=1-c[1].sum()/c[i].sum(),gain_interval=np.quantile(draws,[.025,.975]))
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    if not args.run.isidentifier():raise ValueError('name')
    out=OUT/args.run
    out.mkdir()
    write(out/'run.json',dict(revision=revision(),code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    x,y,L=cold_data()
    bucket,t=fit(x,y)
    write(out/'table.json',t)
    rec=[test(k,L,bucket,t) for k in range(193001,193025)]
    write(out/'systems.json',rec)
    scores=assess(rec)
    write(out/'summary.json',scores)
    for name,r in scores.items():
        print(name,round(r['delay'],3),r['severe'],round(r['concordance'],3),r['top'],r.get('joint_better','-'),r.get('gain_interval','-'))

if __name__=='__main__':main()
