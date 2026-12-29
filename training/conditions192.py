"""Matched condition tests. No training imports this file."""
from dataclasses import replace
import numpy as np
from scipy.sparse.csgraph import shortest_path
from simulation.catalog192 import M, AP, BUS, draw, key
from simulation.world192 import STEP, World
from training.opportunity192 import physical_probe
from training.run192 import write

def variant(s,ethernet,double):
    n=s.n
    rates=s.rates.copy()
    sources=s.sources.copy()
    if double:
        # Conditional on this estate, provision one more independent terminal
        # with the same access point/business for each original subscriber.
        # Poisson superposition is exact for identical intensities.
        sources=sources*2
    if ethernet:
        rates[n:n+s.edges]=100.
    graph=np.zeros((n,n))
    graph[s.src,s.dst]=1./rates[n:n+s.edges]
    _,pr=shortest_path(graph,directed=True,return_predecessors=True)
    edge=np.full((n,n),-1,dtype='i');edge[s.src,s.dst]=np.arange(s.edges)
    route=np.ascontiguousarray(edge[np.arange(n)[:,None],np.maximum(0,pr.T)])
    np.fill_diagonal(route,-1)
    return replace(s,route=route,rates=rates,sources=sources)

def record(w,x):
    w.advance(x)
    r=w.summary()
    return dict(r,copies=int(x.sum()),post=w.out[STEP:,3].sum()/w.out[STEP:,0].sum(),
                extra=w.out[-1,19]-w.out[-1,18],endback=int(w.out[STEP:,4].max()))

def common(s,names,folder,label,chooser):
    tape=s.exogenous(2*STEP)
    state=None;rows={};data={}
    for mode in names:
        with World(s,2*STEP,tape=tape) as w:
            first=physical_probe(w,'flat',0)
            w.advance(first)
            anchor=(first.tobytes(),w.out[:STEP].tobytes(),w.residual.tobytes(),w.pins.tobytes())
            if state is None:state=anchor
            if state!=anchor:raise AssertionError('incompatible prefix')
            x=chooser(w,mode)
            if x is None:continue
            rows[mode]=record(w,x)
            data['first']=first;data[mode]=x
            data[mode+'_frames']=w.out
            data[mode+'_resources']=w.resources_sum
            data[mode+'_pairs']=w.pairs_sum
            data[mode+'_hist']=w.hist
    if len(set(x['hash'] for x in rows.values()))>1:raise AssertionError('input stream')
    np.savez_compressed(folder/(label+'.npz'),**data)
    return rows

def factorial(index,folder,activity=False):
    estate=draw('physics',index)
    rows={}
    for ethernet in ((0,) if activity else (0,1)):
        for double in (0,1):
            s=replace(estate,sessions=bool(double)) if activity else variant(estate,ethernet,double)
            tag=f'active{double}' if activity else f'E{ethernet}D{double}'
            k=key('physics',index,'factor')
            rows[tag]=common(s,('joint','flat','compute','permute'),folder,str(index)+tag,
                       lambda w,mode:physical_probe(w,mode,k))
            if ethernet:
                assert rows[tag]['joint']['hash']==rows['E0D'+str(double)]['joint']['hash']
    write(folder/f'{index}.json',rows)
    print(index,'factorial',flush=True)
    return []

def coupled(index,folder):
    s=draw('physics',index)
    plan={}
    def choose(w,mode):
        x=physical_probe(w,'joint',0)
        if mode=='base':
            mem=s.ram[M:]-s.ram[:M]@np.maximum(w.pins,x)
            disk=s.disk[M:]-s.disk[:M]@np.maximum(w.pins,x)
            arms=[]
            for i in range(M-1):
                if BUS[i]!=BUS[i+1]:continue
                for j in np.flatnonzero(~(x[i]|x[i+1]).astype(bool)):
                    add=1-w.pins[i:i+2,j]
                    if s.ram[i:i+2]@add>mem[j] or s.disk[i:i+2]@add>disk[j]:continue
                    for u in np.flatnonzero(x[i]):
                        for v in np.flatnonzero(x[i+1]):
                            arms.append([i,u,v,j])
            plan['eligible']=len(arms)
            if arms:
                r=np.random.default_rng(key('physics',index,'coupled'))
                plan['choice']=arms[r.integers(len(arms))]
            return x
        if not plan['eligible']:return None
        i,u,v,j=plan['choice']
        if 'A' in mode:x[i,u]=0;x[i,j]=1
        if 'B' in mode:x[i+1,v]=0;x[i+1,j]=1
        return x
    rows=common(s,('base','A','B','AB'),folder,str(index),choose)
    write(folder/f'{index}.json',dict(rows=rows,plan=plan))
    return []

def summarize(folder,cmd):
    import json
    raw=[json.loads(f.read_text()) for f in sorted(folder.glob('[0-9]*.json'))]
    def stable(r):return r['backlog']<=10000 and r['extra']<=900
    result={}
    if cmd in ('factorial','activity'):
        for t in raw[0]:
            arr=[r[t] for r in raw]
            for mode in ('flat','compute','permute'):
                paired=np.array([stable(r[mode]) and stable(r['joint']) for r in arr])
                v=np.asarray([1-r['joint']['post']/r[mode]['post'] for r in arr])
                result[t+mode]=dict(n=len(v),paired=int(paired.sum()),wins=int((v>0).sum()),
                    median=float(np.median(v)),stable_median=float(np.median(v[paired])) if paired.any() else None,
                    total=[sum(r[m]['total'] for r in arr)/sum(r[m]['requests'] for r in arr) for m in (mode,'joint')],
                    backlog=[sum(r[m]['backlog']>10000 for r in arr) for m in (mode,'joint')],
                    wire=np.median([r['joint']['cross'][1] for r in arr]))
    else:
        for subgroup in ('all','common','strict'):
            arr=[x['rows'] for x in raw if len(x['rows'])==4 and (subgroup=='all' or all(
                    stable(v) if subgroup=='common' else (v['post']<=2 and v['backlog']<=100)
                    for v in x['rows'].values()))]
            if not arr:continue
            o,a,b,ab=np.array([[r[m]['post'] for m in ('base','A','B','AB')] for r in arr]).T
            d=np.abs(ab-a-b+o)
            def flips(z):
                return sum(((a>o+z)&(ab<b-z))|((a<o-z)&(ab>b+z))|((b>o+z)&(ab<a-z))|((b<o-z)&(ab>a+z)))
            result[subgroup]=dict(n=len(arr),eligible=sum(len(x['rows'])==4 for x in raw),
                interaction_ms=1000*np.quantile(d,[.1,.5,.9]),above=[sum(d>v) for v in (.005,.02,o*.02,o*.10)],
                sign_reversals=[flips(v) for v in (0,.005,.02,o*.02,o*.10)],
                both_harmful_joint_beneficial=sum((a>o)&(b>o)&(ab<o)))
    print(result,flush=True);write(folder/'contrasts.json',result)

def activity(index,folder):
    return factorial(index,folder,activity=True)
