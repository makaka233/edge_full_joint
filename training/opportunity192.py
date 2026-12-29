"""Independent physical falsification only. No control data or policy enters training."""
import numpy as np
from simulation.catalog192 import key, draw, M, FIRST, BUS, TABLE
from simulation.world192 import World, Prefix, STEP
from training.run192 import control, write

def power(w,power,stop,seed):
    s=w.s;n=s.n
    efficiency=w.caps[w.t,:n]*TABLE[:,0,None]/s.work
    score=(efficiency/efficiency.mean(1,keepdims=True))**power
    x=np.zeros((M,n),np.uint8)
    rng=np.random.default_rng(seed)
    prev=-1
    with Prefix(s,w.pins) as f:
        while True:
            mask=f.choices(prev)
            p=(score/(1+x.sum(1,keepdims=True))**2).ravel()*mask[:-1]
            if p.sum()==0:break
            cp=np.cumsum(p)
            # Earlier voluntary stop on falling mean remaining attractiveness.
            u=rng.random()*(cp[-1]+stop*mask[-1])
            if u>=cp[-1]:break
            prev=int(np.searchsorted(cp,u,side='right'));x.flat[prev]=1
    return x

def physical_probe(w,mode,seed):
    # This is a diagnostic policy with explicit information the neural
    # actor must discover on its own. No search using simulator results.
    s=w.s;n=s.n
    h=(w.history[max(0,w.t-STEP):w.t].sum(0,dtype=float)/(900*min(STEP,w.t))
          if w.t else np.full((32,8),12./256))
    if mode=='permute':
        r=np.random.default_rng(seed)
        h=h[r.permutation(len(h))][:,r.permutation(8)]
    if mode=='flat':h.fill(h.mean())
    if mode=='separable':h=h.sum(1,keepdims=True)*h.sum(0,keepdims=True)/max(1e-15,h.sum())
    if mode=='class':h=np.broadcast_to(h.mean(0),h.shape)
    if mode=='last':h=w.history[w.t-1]/900.
    lam=h.sum(0)
    demand=lam[BUS,None]
    times=s.work/w.caps[w.t,:n]
    road=(s.paths@(1/w.caps[w.t,n:n+s.edges]))
    origin=np.zeros((n,8));np.add.at(origin,s.entry,h)
    source=(origin/np.maximum(1e-15,lam)).T
    x=np.zeros_like(times,dtype=np.uint8)
    prev=-1
    def loss(v):
        # Queue sensitivity on the stable side, tangent above .90 only for
        # scoring alternatives. Physical simulator and reports are uncapped.
        a=np.minimum(v,.90)
        return a/(1-a)+100*(v-a)
    with Prefix(s,w.pins) as f:
        while True:
            allowed=f.choices(prev)
            if not allowed[:-1].any():break
            can=allowed[:-1].reshape(M,n)
            k=x.sum(1,keepdims=True)
            prob=x/np.maximum(k,1)
            used=prob*times*demand
            load=used.sum(0)
            # Reassign a share of the existing traffic, then price one new cell.
            without=load-used/(k+1)
            delta=loss(without+times*demand/(k+1))-loss(without)
            delta+=(loss(without)-loss(load)).sum(1,keepdims=True)
            if mode!='compute':
                inp=np.roll(prob,1,axis=0)
                inp[FIRST[:-1]]=source
                out=np.roll(prob,-1,axis=0)
                out[FIRST[1:]-1]=source
                after=np.roll(s.mb[:M],-1)
                after[FIRST[1:]-1]=s.mb[M:]
                comm=(inp@road)*s.mb[:M,None]+(out@road.T)*after[:,None]
                delta+=demand*(comm-(prob*comm).sum(1,keepdims=True))/(k+1)
            delta[can==0]=np.inf
            if not allowed[-1]:
                # Coverage order belongs only to the non-learning diagnostic.
                need=np.where(k.ravel()==0,(times*demand).mean(1),-1.)
                i=int(need.argmax());prev=i*n+int(delta[i].argmin())
            else:
                prev=int(delta.argmin())
                if delta.flat[prev]>=0:break
            if not can.flat[prev]:raise ArithmeticError('probe chose impossible action')
            x.flat[prev]=1
    return x

def opportunity(index,folder):
    s=draw('physics',index)
    tape=s.exogenous(2*STEP)
    seed=key('physics',index,'probe')
    first=control(s,np.zeros((M,s.n),np.uint8),'equal',seed,tape[1][0])
    cases={}
    pairs={}
    anchor=None
    for mode in ('p3','p6','p12','p6stop','flat','compute','permute','joint'):
        with World(s,2*STEP,tape=tape) as w:
            w.advance(first)
            warm=(int(w.digest[0]),w.out[:STEP].tobytes(),w.pins.tobytes(),w.residual.tobytes())
            if anchor is None:anchor=warm
            if anchor!=warm:raise ArithmeticError('different warm state')
            if mode.startswith('p') and mode!='permute':
                x=power(w,int(mode[1:].replace('stop','')),int(mode.endswith('stop'))*3,seed)
            else:x=physical_probe(w,mode,seed)
            w.advance(x)
            metrics=w.summary()
            metrics.update(copies=int(x.sum()),increment=w.out[STEP:,3].sum()/w.out[STEP:,0].sum(),
                          drain_seconds=w.out[-1,19]-w.out[-1,18])
            cases[mode]=metrics
            pairs[mode+'_x']=x
            pairs[mode+'_frames']=w.out
            pairs[mode+'_pairs']=w.pairs_sum
            pairs[mode+'_resources']=w.resources_sum
            pairs[mode+'_hist']=w.hist
    if len({m['hash'] for m in cases.values()})!=1:raise ArithmeticError('unmatched')
    np.savez_compressed(folder/f'{index}.npz',initial=first,**pairs)
    write(folder/f'{index}.json',cases)
    print(index,[(m,round(v['increment'],4),v['copies']) for m,v in cases.items()],flush=True)
    return []

def report(folder):
    import json
    values=[json.loads(f.read_text()) for f in sorted(folder.glob('[0-9]*.json'))]
    modes=list(values[0])
    x={k:np.array([v[k]['increment'] for v in values]) for k in modes}
    stable={k:np.array([v[k]['backlog']<=10000 and v[k]['drain_seconds']<=900 for v in values]) for k in modes}
    summary={}
    for k in modes:
        both=stable[k]&stable['joint']
        rel=1-x['joint']/x[k]
        summary[k]=dict(all_request=sum(v[k]['total'] for v in values)/sum(v[k]['requests'] for v in values),
           median_extra=np.median(x[k]),copies=np.mean([v[k]['copies'] for v in values]),
           n=len(values),wins_joint=int((rel>0).sum()),common=int(both.sum()),
           common_wins_joint=int((rel[both]>0).sum()),median_gain_joint=np.median(rel),
           common_gain_joint=np.median(rel[both]) if both.any() else None)
    write(folder/'comparisons.json',summary)
    print('paired',summary)
