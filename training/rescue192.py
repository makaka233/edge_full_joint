"""Case reconstruction only. Interventions use state at the deployment boundary."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
from simulation.catalog192 import draw,M,BUS,FIRST
from simulation.world192 import STEP,OUT,World
from training.management192 import config
from training.opportunity192 import physical_probe
from training.run192 import write

def risk(w,x):
    """Static expected loads, NOT true simulation labels."""
    s=w.s;n=s.n
    c=w.caps[w.t]
    h=w.history[w.t-STEP:w.t].sum(0)/7200.
    rates=h.sum(0)
    src=np.zeros((n,len(rates)))
    np.add.at(src,s.entry,h)
    p=x/x.sum(1,keepdims=True)
    cpu=(s.work*rates[BUS,None]*p).sum(0)/c[:n]
    before=np.roll(p,1,axis=0)*rates[BUS,None]
    before[FIRST[:-1]]=src.T
    mb=(before*s.mb[:M,None]).T@p
    mb+=(p[FIRST[1:]-1]*s.mb[M:,None]).T@src.T
    wire=mb.ravel()@s.paths.reshape(n*n,-1)/c[n:n+s.edges]
    return float(cpu.max()),float(wire.max()),float((np.r_[cpu,wire]**2).sum())

def run(i,folder,workers):
    step={800:68,802:282}[i]
    with np.load(OUT/'active_joint_b'/f'{i:04d}_joint_0.npz') as f:
        xx=f['x']; observed=f['records'];hist=f['by_ap']
    s=replace(draw('physics',i),sessions=True)
    end=(step+1)*STEP
    with World(s,end,management=config(s,100)) as main:
        for x in xx[:step]:main.advance(x)
        np.testing.assert_array_equal(main.out[:main.t],observed[:main.t])
        x=physical_probe(main,'joint',0)
        np.testing.assert_array_equal(x,xx[step])
        phase={800:18,802:13}[i]
        occ=np.maximum(x,main.pins)
        available=np.nonzero(x[phase]==0)[0]
        def allowed(j):
            return occ[phase,j] or all(v[:M]@occ[:,j]+v[phase]<=v[M+j] for v in (s.ram,s.disk))
        sites=[int(j) for j in available if allowed(j)]
        masks={'base':x}
        for a,j in enumerate(sites):
            m=x.copy();m[phase,j]=1;masks[str(j)]=m
            for l in sites[:a]:
                m2=m.copy();m2[phase,l]=1;masks[f'{l}_{j}']=m2
        scores={name:risk(main,y) for name,y in masks.items()}
        def rank(name):
            cpu,wire,sq=scores[name]
            return max(cpu,wire),sq,name
        single=min(map(str,sites),key=rank)
        best=min((k for k in masks if '_' in k),key=rank)
        # First pre-state pair chosen by minimum maximum load. Run every single
        # and all pairs predicted to take every CPU/link below capacity.
        cases=[t for t in masks if '_' not in t or t==best or rank(t)[0]<1.]
        write(folder/f'{i}_choice.json',dict(step=step,phase=phase,proposed=best,
              single=single,maximum_and_sum_squares=scores,cases=cases))
        def branch(t):
            with main.branch() as b:
                b.advance(masks[t])
                y=b.summary()
                np.testing.assert_array_equal(b.history,hist[:end])
                if t=='base':
                    np.testing.assert_array_equal(b.out[-STEP:-1],observed[end-STEP:end-1])
                    assert b.out[-1,4]==observed[end-1,4]
                dt=b.exposure[-1];k=s.n+s.edges
                n=b.out[-STEP:,0].sum()
                v=dict(cost=dt.sum()/n,area=dt.sum(),count=n,peak=b.out[-STEP:,4].max(),
                    drain=b.out[-1,19]-end*900,parts=np.array([dt[:s.n].sum(),dt[s.n:k].sum(),dt[k:-1].sum(),dt[-1]])/n,whole=y)
                return t,v,b.out[-STEP:].copy(),dt,b.last[1],b.hist
        rows={};arrays={}
        with ThreadPoolExecutor(workers) as pool:
            for t,v,o,d,p,h in pool.map(branch,cases):
                rows[t]=v
                arrays[t+'_out']=o;arrays[t+'_res']=d;arrays[t+'_x']=masks[t]
                arrays[t+'_pairs']=p;arrays[t+'_hist']=h
        assert len(set(v['whole']['hash'] for v in rows.values()))==1
        np.savez_compressed(folder/f'{i}.npz',**arrays)
        pairs=[t for t in rows if '_' in t]
        def win(t):
            return rows[t]['cost']<rows['base']['cost']
        report=dict(proposed=best,single=single,rows=rows,sites=len(sites),singles_better=sum(win(str(a)) for a in sites),
                    tested_pairs=len(pairs),pairs_better=sum(map(win,pairs)),
                    both_hurt_joint_better=sum(win(t) and all(rows[z]['cost']>rows['base']['cost'] for z in t.split('_')) for t in pairs))
        write(folder/f'{i}.json',report)
        print(i,{k:v for k,v in report.items() if k!='rows'},[(z,rows[z]['cost'],rows[z]['peak']) for z in ('base',single,*best.split('_'),best)],flush=True)
