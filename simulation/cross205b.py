"""Post-panel crossed placement effects, on the real cloned decision state."""
import sys,json,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation.replay205b import (ROOT,DLL,Engine,observe,fork,summary,layout,model,
                                    probe,verify,save,revision)

def rank_one(o,key):
    # Common host ordering, learned information and future excluded.
    w=o['work']
    median=np.median(w,axis=1,keepdims=True)
    slim=dict(o,work=median*(w/median).mean(0))
    best=np.inf
    action=o['prev']
    scores=[]
    for j in range(16):
        k=['whole','balance','alternate','cut','cutbalance'][j] if j<5 else 'mixed'
        if j==6 and o['prev'] is not None:y=o['prev']
        else:y=layout(slim,k,key+j,0 if j<5 else [2.,8.,24.][j%3])
        if y is None:y=action
        if y is None:raise ValueError('no initial proposal')
        # Only proposal generation uses a separable timing model.
        v,_=probe(Engine(model(o),key+98765),y,6)
        scores.append(v)
        if v<best:best,action=v,y
    return action,scores

def legal(o,x):
    if not x.any(1).all():return False
    y=x|o['pinned']
    return bool((o['r']@y<=o['ram']+1.e-9).all() and (o['s']@y<=o['ssd']+1.e-9).all())

def variants(o,x,y):
    # Both masks are defined without reference to outcome or future.
    changed=np.flatnonzero((x!=y).any(0))
    halves=[]
    for side in (0,1):
        z=x.copy()
        group=changed[side::2]
        z[:,group]=y[:,group]
        halves.append(z)
    if len(changed)>=2 and all(legal(o,z) for z in halves):
        yield 'left',halves[0]
        yield 'right',halves[1]
    # One deletion and the same deletion followed by relocating the copy.
    # Start from the first eligible deletion in row-major order.
    for i,j in zip(*np.nonzero(x&~y)):
        if x[i].sum()<=1:continue
        a=x.copy()
        a[i,j]=False
        yield 'delete',a
        for k in np.flatnonzero(~x[i]&y[i]):
            b=a.copy()
            b[i,k]=True
            if legal(o,b):
                yield 'relocate',b
                break
        break

def run(job):
    panel,archive,dest,seed=job
    with np.load(panel/f'{seed}_world.npz') as f:w=dict(f)
    with np.load(panel/f'{seed}_guided.npz') as f:a=dict(f)
    e=Engine(w,seed+500000,DLL)
    report=[]
    try:
        for t in [0,7200]:
            prev=counts=None
            if t:
                prev=a['target'][0].astype(bool)
                for k in range(8):e.run(prev if k==0 else None,(k+1)*900)
                for k,v in e.rec.items():np.testing.assert_array_equal(v,a[k][7])
                counts=e.rec['seen']/7200
            o=observe(w,t//300,prev,counts,e.rec['refs'])
            rows=json.loads((archive/f'{seed}_{t}.json').read_text())['rows']
            costs={row['uid']:row['test'] for row in rows}
            total=rows[0]['requests']
            def test(x):
                verify(w,x|o['pinned'])
                uid=hashlib.sha256(x.tobytes()).hexdigest()[:20]
                if uid not in costs:
                    c,z=probe(fork(e),x,t+300,e.rec['meta'][0],e.rec['seen'].sum())
                    q=summary(z,t+300,w)
                    assert q['all_requests']==e.rec['seen'].sum()+total
                    costs[uid]=c
                return costs[uid]
            one,scores=rank_one(o,seed*100+t//7200)
            s=dict(t=t,n=total,rank=test(one),scores=scores,combos=[])
            for k in ['portfolio','move']:
                s[k]=min((r for r in rows if r['kind']==k),key=lambda r:r['cold'])['test']
            with np.load(archive/f'{seed}_{t}.npz') as matrices:
                for r in rows:
                    if r['tag']!='move':continue
                    x,y=matrices[r['ref']],matrices[r['uid']]
                    record=dict(old=costs[r['ref']],both=costs[r['uid']],index=r['index'])
                    for mode,z in variants(o,x,y):record[mode]=test(z)
                    s['combos'].append(record)
            report.append(s)
    finally:e.close()
    save(dest/f'{seed}.json',report)
    print('cross',seed,flush=True)

def collect(dest,seeds):
    a=[i for s in seeds for i in json.loads((dest/f'{s}.json').read_text())]
    q=sum(i['n'] for i in a)
    out={k:1000*sum(i['n']*i[k] for i in a)/q for k in ['rank','portfolio','move']}
    b=[(v,i['n']) for i in a for v in i['combos']]
    for k in ['delete','relocate','both']:
        pairs=[(v['old']-v[k],n) for v,n in b if k in v]
        out[k]=dict(n=len(pairs),wins=sum(y>0 for y,n in pairs),
                    benefit_ms=1000*sum(y*n for y,n in pairs)/max(1,sum(n for y,n in pairs)))
    c=[(v,n) for v,n in b if 'left' in v]
    d=[(v,n) for v,n in c if min(v['left'],v['right'])>v['old']>v['both']]
    den=sum(n for v,n in c)
    out['factorial']=dict(valid=len(c),flips=len(d),weight=sum(n for v,n in d)/max(1,den),
        flip_ms=1000*sum((v['old']-v['both'])*n for v,n in d)/max(1,den),
        interaction_ms=1000*sum((v['left']+v['right']-v['old']-v['both'])*n for v,n in c)/max(1,den))
    save(dest/'summary.json',out)
    print(out)

if __name__=='__main__':
    panel,archive,dest=[ROOT/a for a in sys.argv[1:]]
    seeds=json.loads((panel/'run.json').read_text())['config']['seeds']
    dest.mkdir(exist_ok=False)
    save(dest/'run.json',dict(sha=revision(),seeds=seeds,panel=panel.name,archive=archive.name))
    from time import sleep,monotonic
    start=monotonic()
    with ProcessPoolExecutor(2) as pool:
        jobs={}
        while len(jobs)<len(seeds):
            for s in seeds:
                if s not in jobs and (archive/f'{s}_7200.json').exists():
                    jobs[s]=pool.submit(run,(panel,archive,dest,s))
            if len(jobs)<len(seeds):
                if monotonic()-start>4200:raise TimeoutError('matched replay not ready')
                sleep(10)
        for job in jobs.values():job.result()
    collect(dest,seeds)
