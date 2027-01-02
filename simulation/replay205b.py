"""P205-B matched candidate replay and independent physical ranking. No learner."""
import ctypes as ct
from copy import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import hashlib,os,subprocess,sys,json
import numpy as np
from simulation.physical205 import Engine,summary,pointers
from simulation.compare205 import observe,layout,exchange,_stream,verify
from simulation.build205 import ROOT

DLL=ROOT/'fork205.dll'
def build():
    cc=Path('runs/results/REBUILD199/compiler/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(Path('runs/results/REBUILD200/zig_cache').resolve()),
             ZIG_LOCAL_CACHE_DIR=str((ROOT/'zig').resolve()))
    subprocess.run([str(cc),'c++','-std=c++20','-O3','-shared',
                    'simulation/fork205.cpp','-o',str(DLL)],env=env,check=True)

def fork(e,seed=0):
    if e._running or e._drained or not e.handle or getattr(e,'_dispatch',None) is not None:
        raise ValueError('cannot fork a closed, active or callback-driven trajectory')
    # Preserve clock guards and array ownership alongside the native copy.
    a=copy(e)
    a._errors=[]
    f=a.dll.fork205
    f.argtypes=[ct.c_void_p,ct.c_uint64]
    f.restype=ct.c_void_p
    a.handle=f(e.handle,seed)
    if not a.handle:raise ValueError('invalid fork boundary')
    a.rec={k:v.copy() for k,v in e.rec.items()}
    a.out=pointers(list(a.rec.values()))
    return a

def model(o):
    return dict(o,cpu=np.tile(o['cpu'],(3,1)),bw=np.tile(o['bw'],(3,1)),
                demand=o['rates'][None],scale=o['sizes'][None])

def probe(e,x,end,base=0,old=0):
    try:
        rec=e.run(x,end,True)
        if rec['meta'][1] or rec['meta'][10]:raise ArithmeticError('drain or solver')
        cost=(rec['meta'][0]-base)/(rec['stats'][:,0].sum()-old)
        return float(cost),rec
    finally:e.close()

def move(o,x,obs,rng,span):
    """Repack whole multi-stage bundles across hosts. Pins still consume room.
    Pressure from the independent simulation only, never the scoring tape."""
    n=len(o['ram'])
    rate=o['forecast'].sum(0)[o['biz']]
    tau=o['work']/o['cpu']
    popularity=rate*tau.mean(1)
    traffic=obs['traffic']/span/o['bw']
    price=(1.+traffic)/o['bw']
    net=(o['routes']*price).max(2)+o['prop']
    busy=obs['offered']/span/o['cpu']
    util=obs['visits']
    pin=o['pinned']
    D=o['data']
    y=x.copy()
    # Destroy several underused copies on a subset of hosts, then reassess
    # stage and neighbor gains together. No physical feasibility restrictions
    # beyond coverage, active references and the actual RAM/SSD constraints.
    subset=rng.choice(n,max(3,n//4),replace=False)
    for j in subset:
        removable=y[:,j]&~pin[:,j]&(y.sum(1)>1)
        rank=(util[:,j]+.25)*tau[:,j]/o['r']*rng.uniform(.5,2,len(y))
        candidates=np.flatnonzero(removable)
        for i in candidates[np.argsort(rank[candidates])[:max(1,len(candidates)//2)]]:
            y[i,j]=False
    co=1.+busy
    for j in rng.permutation(subset):
        room=o['ram'][j]-o['r']@(y[:,j]|pin[:,j])
        disk=o['ssd'][j]-o['s']@(y[:,j]|pin[:,j])
        speed=tau*co
        alt=np.min(np.where(y,speed,np.inf),axis=1)
        marginal=rate*(alt-speed[:,j])
        delta=(rate*alt)/(1+y.sum(1))
        adjacent=np.zeros(len(y))
        for i in np.flatnonzero(D):
            adjacent[i]+=rate[i]*D[i]*np.min(net[j,y[i+1]])
            adjacent[i+1]+=rate[i]*D[i]*np.min(net[y[i],j])
        value=(np.maximum(0,marginal)+delta)*rng.uniform(.6,1.4,len(y))
        order=np.argsort(-(value-adjacent)/np.sqrt(o['r']))
        for i in order:
            if y[i,j]:continue
            members=[i]
            if i>0 and D[i-1] and not y[i-1,j]:members.append(i-1)
            if D[i] and not y[i+1,j]:members.append(i+1)
            for z in (members,[i]):
                changed=[t for t in z if not pin[t,j]]
                r=o['r'][changed].sum()
                s=o['s'][changed].sum()
                if r<=room+1.e-10 and s<=disk+1.e-10:
                    room-=r
                    disk-=s
                    y[z,j]=True
                    break
    verify(o,y|pin)
    return y

def proposals(o,key,kind):
    rng=_stream(key,20510)
    best=np.inf
    act=o['prev']
    bank=[]
    ref=None
    for j in range(16):
        if j<6:k=['whole','balance','alternate','cut','cutbalance','mixed'][j]
        elif j%2==1 and kind!='portfolio':k=kind
        else:k='mixed'
        if j==6 and o['prev'] is not None:k='hold'
        if k=='hold':y=o['prev']
        elif k=='exchange':y=exchange(o,act,rng)
        elif k=='move':y=move(o,act,ref,rng,6)
        else:y=layout(o,k,key+j,0 if j<5 else [2.,8.,24.][j%3])
        if y is None:y=act.copy()
        v,r=probe(Engine(model(o),key+98765),y,6)
        bank.append((k,y.copy(),v,r))
        if v<best:best,act,ref=v,y,r
    return bank

def diagnose(job):
    from training.physical203 import save
    seed,dest,*spec=job
    panel,anchor,kind=spec or ('panelA','joint','exchange')
    root=ROOT/panel
    with np.load(root/f'{seed}_world.npz') as z:w=dict(z)
    with np.load(root/f'{seed}_{anchor}.npz') as z:a=dict(z)
    original=json.loads((root/f'{seed}_{anchor}.json').read_text())
    e=Engine(w,seed+500000,DLL)
    try:
        for t in (0,7200):
            prev=counts=None
            if t:
                prev=a['target'][0].astype(bool)
                for k in range(8):
                    h=e.run(prev if k==0 else None,900*(k+1))
                    for name,v in h.items():
                        prior=a[name][k]
                        if name=='meta' and not prior[[11,12,14]].any():
                            # These previously unused cells now count events.
                            v=v.copy()
                            v[[11,12,14]]=0
                        np.testing.assert_array_equal(v,prior)
                counts=h['seen']/7200
            o=observe(w,t//300,prev,counts,e.rec['refs'])
            key=seed*100+t//7200
            bank={k:proposals(o,key,k) for k in ['exchange','portfolio','move']}
            original_scores=original['plans'][t//7200]['probes']
            for (k,v),(l,x,s,_) in zip(original_scores,bank[kind],strict=True):
                assert k==l and abs(v-s)<1.e-12
            rows=[]
            store={}
            cold={}
            for kind,c in bank.items():
                group=[]
                inc=0
                for j,(tag,x,s,rec) in enumerate(c):
                    leader=c[inc]
                    old=leader[1]
                    uid=hashlib.sha256(x.tobytes()).hexdigest()[:20]
                    store[uid]=x
                    cold[uid]=rec
                    group.append(dict(kind=kind,index=j,tag=tag,uid=uid,cold=s,change=int((x!=old).sum()),
                       changed_counts=int((x.sum(1)!=old.sum(1)).sum()),inc=leader[2],
                       ref=hashlib.sha256(old.tobytes()).hexdigest()[:20],
                       equal_visits=bool(np.array_equal(rec['visits'],leader[3]['visits'])),
                       equal_traffic=bool(np.array_equal(rec['traffic'],leader[3]['traffic']))))
                    if s<leader[2]:inc=j
                if kind==('exchange' if anchor=='joint' else 'move'):np.testing.assert_array_equal(c[inc][1],a['target'][t//900])
                rows.extend(group)
            # The first five minutes have a single supply frame. At the
            # boundary the engine replaces the arrival clock before use.
            outcome={}
            arrays={}
            hashes=set()
            for uid,x in store.items():
                v=[]
                for dt,tape in [(6,key+98765),(60,key+98765),(300,0)]:
                    cost,r=probe(fork(e,tape),x,t+dt,e.rec['meta'][0],e.rec['seen'].sum())
                    summary(r,t+dt,w)
                    v.append(cost)
                hashes.add(tuple(r['meta'][6:8]))
                visits=r['visits']-e.rec['visits']
                traffic=r['traffic']-e.rec['traffic']
                stats=(r['stats']-e.rec['stats']).sum(0)
                arrays[uid]=x
                arrays[uid+'v']=visits
                arrays[uid+'t']=traffic
                outcome[uid]=dict(warm=v[0],longer=v[1],test=v[2],requests=int(stats[0]),
                        cross=float(stats[12]),wire=float(stats[5]),cpu=float(stats[4]))
            assert len(hashes)==1
            for row in rows:
                row.update(outcome[row['uid']])
                for label in ['v','t']:
                    p=arrays[row['uid']+label]
                    v=arrays[row['ref']+label]
                    row[label]=float(abs(p-v).sum()/max(1.,v.sum()))
            np.savez_compressed(dest/f'{seed}_{t}.npz',**arrays)
            save(dest/f'{seed}_{t}.json',dict(seed=seed,time=t,open=int(e.rec['meta'][1]),unique=len(store),rows=rows))
            print(seed,t,len(store),flush=True)
    finally:e.close()

if __name__=='__main__':
    from training.physical203 import revision,save
    if sys.argv[1]=='build':build()
    else:
        path=ROOT/sys.argv[1]
        path.mkdir()
        start=perf_counter()
        save(path/'run.json',dict(sha=revision(),sha256=hashlib.sha256(DLL.read_bytes()).hexdigest()))
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(diagnose,[(s,path) for s in range(205101,205109)]))
        print('elapsed',perf_counter()-start)
