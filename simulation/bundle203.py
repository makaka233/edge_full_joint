"""P17 paired path exchanges and simultaneous combinations, physical diagnosis only."""
import numpy as np
from simulation.paths203 import best_path
from simulation.control203 import verify


def block(w,x,rng,rec,sec,idle,busy,work,r,cap,entry,stress,competition):
    """Compare a complete alternative path, paying for potentially displaced
    placements. Start with no exclusions other than actual RAM/SSD and coverage.
    Alternative is an atomic placement, never a restriction on the scheduler.
    """
    v=rec['visits']
    scale=v/np.maximum(1.,v.sum(1,keepdims=True))
    off=w['offset']
    waiting=competition+.05*rec['stats'][:,2]
    b=int(rng.choice(len(waiting),p=waiting/waiting.sum()))
    l,h=off[b:b+2]
    n=x.shape[1]
    y=x.copy()
    # Some proposals remove the source of redirected traffic in the same
    # operation. Keep at least one current location for every other stage.
    hot=v[l:h]*(.01+stress)*(x[l:h].sum(1)>1)[:,None]
    if rng.random()<.5 and hot.sum()>0:
        i,j=np.unravel_index(rng.choice(hot.size,p=hot.ravel()/hot.sum()),hot.shape)
        y[l+i,j]=0
    room=cap-r@y
    # Rank surplus incumbent copies by traffic at risk per unit of space.
    # Reserve one actual location per other stage, enabling joint releases
    # across several hosts without accidentally destroying coverage.
    movable=y.astype(bool)
    movable[l:h]=False
    priority=scale+rng.uniform(0,.005,x.shape)
    protected=np.argmax(np.where(movable,priority,-1),axis=1)
    movable[np.arange(len(y)),protected]=False
    free=room+r@movable
    weight=rng.uniform(.25,1.5)
    cpu=w['cpu'][0]
    load=rec['offered']/cpu/sec
    price=work[l:h]*(1+weight*(load**2+load**4))
    price*=rng.lognormal(0.,.04,price.shape)
    wire=idle+weight*busy
    price[0]+=entry[b]@(w['prop']+wire*w['inputs'][b])
    edges=[w['prop']+w['data'][i]*wire for i in range(l,h-1)]
    add=(1-y[l:h])[:,None,:]*r[:,l:h].T[:,:,None]
    allowed=(add<=free+1.e-10).all(1)
    price[~allowed]=np.inf
    # A joint opening at a dependency boundary, including the option to
    # place both stages together. Other candidates can still move one row.
    pivot=int(rng.integers(h-l-1))
    price[pivot:pivot+2][y[l+pivot:l+pivot+2].astype(bool)]=np.inf
    path=best_path(price,edges,lambda *ks:(sum(add[a] for a in ks)<=free+1.e-10).all(0))
    if path is None:return x
    for j in set(path):
        deficit=sum(add[a,:,j] for a,vv in enumerate(path) if vv==j)-room[:,j]
        while np.any(deficit>1.e-10):
            useful=np.minimum(np.maximum(deficit,0.)[:,None],r).T@(1/cap[:,j])
            value=np.where(movable[:,j],useful/priority[:,j],0.)
            z=value.argmax()
            if value[z]<=0:raise AssertionError("bad displacement cover")
            deficit-=r[:,z]
            movable[z,j]=False
            y[z,j]=0
    y[np.arange(l,h),list(path)]=1
    return y


def batch(x,r,cap,rng,observed,propose):
    """12 distinct proposals, followed by four feasible combinations.
    Both arms can compose changes across several stages in one round.
    """
    seen={x.tobytes()}
    trials=[]
    kinds=[]
    def insert(y,kind):
        key=y.tobytes()
        if key in seen:return False
        seen.add(key)
        trials.append((observed(y),y))
        kinds.append(kind)
        return True
    for attempt in range(256):
        if len(trials)==12:break
        insert(*propose(attempt))
    if len(trials)!=12:raise RuntimeError('insufficient proposals')
    order=np.argsort([q[0] for q in trials])
    for it in range(64):
        if len(trials)==16:break
        y=x.copy()
        active=np.zeros(len(x),bool)
        chosen=[]
        # Mix greedy packing with different starting edits. Accept an entire
        # component or skip it, never repair an infeasible candidate.
        sequence=order if not it else np.roll(order,-(it%5))
        if it>=5:sequence=order[np.argsort(np.arange(12)+rng.gumbel(size=12)*2)]
        target=(12,2,3,4)[it%4]
        for j in sequence:
            val,z=trials[j]
            on=(z!=x).any(1)
            if (active&on).any():continue
            if it%4==0 and val>=observed.base and len(chosen)>=2:break
            trial=y.copy()
            trial[on]=z[on]
            if (r@trial>cap+1.e-10).any():continue
            y=trial
            active|=on
            chosen.append(int(j))
            if len(chosen)>=target:break
        if len(chosen)>1:insert(y,'merge')
    for it in range(256):
        if len(trials)==16:break
        insert(*propose(it))
    if len(trials)!=16:raise RuntimeError('insufficient alternatives')
    return trials,kinds


def split_rows(x,y,r,cap,rng):
    """Two balanced disjoint row sets, both independently legal.
    The draw is blind to cost. Rejections mean physical incompatibility,
    not negative gain. Return None if the finite search finds no split.
    """
    rows=np.flatnonzero((x!=y).any(1))
    if len(rows)<2:return None
    dx=y-x
    room=cap-r@x
    for _ in range(96):
        ids=rng.permutation(rows)[:len(rows)//2]
        a=np.zeros_like(x)
        a[ids]=dx[ids]
        other=dx-a
        if (r@a<=room+1e-10).all() and (r@other<=room+1e-10).all():
            return x+a,x+other
    return None


def factorial(history,epoch_count,w,seed,probe):
    """After selection, independently repeat four physical costs for each
    retained, splittable transition. Never read by the search or by S.
    """
    from time import perf_counter
    start=perf_counter()
    rng=np.random.default_rng([seed,17004])
    r=np.stack([w['r'],w['s']])
    cap=np.stack([w['ram'],w['ssd']])
    data=[]
    for epoch,(x,y,kind) in enumerate(history[:epoch_count]):
        if np.array_equal(x,y):continue
        mask=x!=y
        rows=np.flatnonzero(mask.any(1))
        # Count how many whole final rows can be changed first. This
        # distinguishes a capacity dependency from a latency interaction.
        delta=(y-x)[rows,None,:]*r[:,rows].T[:,:,None]
        fits=(delta<=(cap-r@x)+1.e-10).all((1,2))
        row=dict(epoch=epoch,kind=kind,rows=rows.tolist(),bits=int(mask.sum()),
                 direct=int(fits.sum()),layout_delta=np.flatnonzero(mask).tolist())
        data.append(row)
        pair=split_rows(x,y,r,cap,rng)
        if pair is None:continue
        row['first']=np.flatnonzero((x!=pair[0]).any(1)).tolist()
        for z in pair:verify(w,z)
        row['costs']=[[probe(z,seed*10009+2100000011+epoch*2+rep,6.,w)[0]
                       for z in (x,*pair,y)] for rep in range(2)]
    return dict(changes=data,elapsed=perf_counter()-start)
