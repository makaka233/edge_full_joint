"""P16: non-learning, higher-compute deployment witness under fixed P14 physics.
No training labels, incumbent from file or future evaluation input.
"""
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from simulation.control203 import verify
from simulation.paths203 import best_path
from training.physical203 import Engine, observation, summary, compare_open


def search(w,seed,progress,*,one_row=False,grouped=False,slate=False,rounds=48,audit_prefix=False,trace=None):
    if trace is not None and not grouped:raise ValueError('trace requires grouped proposals')
    if rounds not in (48,192) or ((slate or audit_prefix) and (not grouped or one_row)):
        raise ValueError("unsupported physical comparison")
    obs=observation(w)
    # Neither planning nor probe simulation can address any later frame.
    forecasts=[]
    for nominal in (True,False):
        f=dict(obs)
        f['demand']=obs['demand'][None].copy()
        for k in ('cpu','bw'):
            v=.8*w['nominal_'+k] if nominal else obs[k]
            f[k]=np.repeat(v[None,:],3,axis=0)
        forecasts.append(f)
    starts=[]
    names=['easy','layers','pooled','separate']
    for name in names:
        # compare_open isolates the observation & builds the same two
        # causal probes as the standard P14 and P15 physical comparisons.
        x,info=compare_open(w,seed,name)
        starts.append((float(min(info['candidates'])),name,x))
    first=min(starts,key=lambda item:item[0])
    x=first[2].copy()
    n=x.shape[1]
    offset=w['offset']
    who=np.repeat(np.arange(len(offset)-1),np.diff(offset))
    r=np.stack([w['r'],w['s']])
    cap=np.stack([w['ram'],w['ssd']])
    cost=w['work']/w['p'][:,None]
    prop=w['prop']
    routes=csr_matrix(w['routes'].reshape(n*n,-1),dtype=float)
    src,idx=routes.nonzero()
    rng=np.random.default_rng(np.random.SeedSequence([seed,1603]))
    attempts=0
    def probe(layout,tape,sec,model):
        nonlocal attempts
        attempts+=1
        h=Engine(model,tape)
        try:
            rec=h.run(layout,sec,True)
            q=summary(rec,sec,model)
            if not q['meta']['numeric_pass']:raise ArithmeticError('probe certificate')
            return q['delay_ms'],rec
        finally:
            h.close()

    def sample(conf):
        z=np.cumsum(conf.ravel())
        if z[-1]<=0:raise ValueError('empty choice')
        return int(z.searchsorted(rng.random()*z[-1],side='right'))

    history=[]
    checkpoints=[x.copy()]
    transitions=[]
    for epoch in range(rounds):
        model=forecasts[int(epoch%4==3)]
        cpu=model['cpu'][0]
        bw=model['bw'][0]
        pilot=seed*10009+1700000011+epoch
        horizon=3.
        incumbent,rec=probe(x,pilot,horizon,model)
        cpu_u=rec['offered']/cpu/horizon
        link_u=rec['traffic']/bw/horizon
        idle=np.zeros(n*n)
        np.maximum.at(idle,src,1/bw[idx])
        idle=idle.reshape(n,n)
        busy=(routes@((2*link_u+3*link_u**2)/bw)).reshape(n,n)
        visits=rec['visits']
        stage_total=visits.sum(1,keepdims=True)
        fraction=visits/np.maximum(1,stage_total)
        # Approximate contention around the executed copies, both ports.
        stress=cpu_u**2+link_u[:n]**2+link_u[n:n*2]**2
        hot=visits*(stress+.01)
        bcost=rec['stats'][:,2]
        q=rec['stats']
        competition=(q[:,4]-q[:,7]+q[:,5]-q[:,11]).clip(0)
        entry=obs['demand'].T/np.maximum(obs['demand'].sum(0)[:,None],1e-15)
        def candidate(action,one_row=one_row):
            y=x.copy()
            focus=None
            # Each proposal starts from the same legal incumbent. A removal
            # is a real comparison of a smaller layout, not a deployment cap.
            for move in range(1 if action<4 else int(rng.integers(2,5))):
                if action in (0,3,4) or move:
                    priority=hot*y*(y.sum(1)>1)[:,None]
                    if one_row and focus is not None:
                        priority[np.arange(len(y))!=focus]=0
                    if priority.sum()>0:
                        i,j=divmod(sample(priority),n)
                        y[i,j]=0
                        if one_row:focus=i
                        b=who[i]
                        if action==0:continue
                    else:b=sample(bcost)
                else:
                    b=sample(competition+.1*bcost)
                if one_row and focus is not None:b=who[focus]
                l,h=offset[b:b+2]
                # Optionally trade low-use replicas to make new positions
                # possible. Only positions in the same proposal can be freed.
                price=cost[l:h].copy()
                intensity=rng.uniform(.25,2.5)
                price*=1+intensity*cpu_u**2
                price*=rng.lognormal(0.,.075,price.shape)
                wire=idle+intensity*busy
                price[0]+=entry[b]@(prop+wire*w['inputs'][b])
                tx=[prop+w['data'][i]*wire for i in range(l,h-1)]
                room=cap-r@y
                if not one_row and action in (2,4,5):
                    # The trade has to be feasible without a later repair.
                    # Only surplus copies of different businesses can leave.
                    can=(y>0)&(y.sum(1)[:,None]>1)&(who!=b)[:,None]
                    removable=np.where(can,fraction+rng.random(y.shape)*.02,np.inf)
                    which=removable.argmin(0)
                    valid=can.any(0)
                    swap=np.zeros_like(y)
                    swap[which[valid],np.flatnonzero(valid)]=1
                    # Prevent the same old stage being lost on multiple hosts.
                    for a in np.flatnonzero((y-swap).sum(1)==0):
                        swap[a,np.argmax(np.where(swap[a],fraction[a],-1.))]=0
                    free=room+r@swap
                else:
                    swap=np.zeros_like(y)
                    free=room
                extra=(1-y[l:h])[:,None,:]*r[:,l:h].T[:,:,None]
                def fits(*parts):
                    return (sum(extra[a] for a in parts)<=free+1.e-10).all(0)
                price[~(extra<=free+1.e-10).all(1)]=np.inf
                # Force the proposed path to try one previously unopened
                # location; S remains free to ignore it after installation.
                new=(1-y[l:h])&np.isfinite(price)
                if one_row and focus is not None:
                    new[np.arange(l,h)!=focus]=0
                if not new.any():continue
                a=int(rng.choice(np.flatnonzero(new.any(1))))
                if one_row:
                    focus=l+a
                    price[(y[l:h]==0)&(np.arange(l,h)!=focus)[:,None]]=np.inf
                price[a,y[l+a]>0]=np.inf
                nodes=best_path(price,tx,fits)
                if nodes is None:continue
                for j in set(nodes):
                    add=sum(extra[a,:,j] for a,v in enumerate(nodes) if v==j)
                    if (add>room[:,j]+1.e-10).any():
                        y[:,j]-=swap[:,j]
                y[np.arange(l,h),list(nodes)]=1
            if one_row and np.count_nonzero(np.any(x!=y,axis=1))>1:
                raise RuntimeError('row ablation violated')
            return y

        if grouped:
            from simulation.bundle203 import block,batch
            def observed(z):
                verify(w,z)
                return probe(z,pilot,horizon,model)[0]
            observed.base=incumbent
            def propose(it):
                if slate and it%2==0:
                    from simulation.slate203 import exchange
                    mode=(it//2+epoch)%4
                    return exchange(model,x,rng,rec,horizon,src,idx,idle,entry,mode),'slate'+str(mode)
                if slate:it//=2
                if one_row or it%3==0:
                    return candidate((it if one_row else it//3)%6,True),'row'
                if it%3==1:
                    return block(model,x,rng,rec,horizon,idle,busy,cost,r,cap,entry,stress,competition),'path'
                return candidate((2,4,5,3)[(it//3)%4],False),'exchange'
            trials,kinds=batch(x,r,cap,rng,observed,propose)
        else:
            seen={x.tobytes()}
            trials=[]
            for it in range(128):
                alt=candidate(it%6)
                key=alt.tobytes()
                if key in seen:continue
                seen.add(key)
                verify(w,alt)
                val,_=probe(alt,pilot,horizon,model)
                trials.append((val,alt))
                if len(trials)==16:break
        top=sorted(trials,key=lambda v:v[0])[:3]
        check=seed*10009+1800000011+epoch
        options=[x]+[z for _,z in top]
        values=[probe(z,check,horizon,forecasts[0])[0] for z in options]
        combined=(np.array([incumbent]+[v for v,_ in top])+np.array(values))/2
        win=int(combined.argmin())
        history.append([len(trials),int(np.count_nonzero(x!=options[win])),float(combined[0]),float(combined[win])])
        if grouped:
            tag=next((k for k,(_,z) in zip(kinds,trials) if z is options[win]),'hold')
            transitions.append((x,options[win],tag))
        if trace is not None:trace(x,incumbent,trials,kinds,values,win)
        x=options[win]
        if (epoch+1)%8==0:
            checkpoints.append(x.copy())
            progress(dict(physical_search=epoch+1,probe_count=attempts))
    final=np.array([[probe(y,seed*10009+1900000011+idx,12.,f)[0] for y in checkpoints]
                    for idx,f in enumerate(forecasts)]).mean(0)
    win=int(final.argmin())
    extra={}
    if audit_prefix:
        pick=int(final[:7].argmin())
        extra.update(prefix_pick=pick,prefix_sha=hashlib.sha256(checkpoints[pick].tobytes()).hexdigest(),
                     initial_sha=hashlib.sha256(checkpoints[0].tobytes()).hexdigest(),
                     hashes=[hashlib.sha256(z.tobytes()).hexdigest() for z in checkpoints],
                     tags=[k for _,_,k in transitions])
    elif grouped:
        from simulation.bundle203 import factorial
        calls=attempts
        extra['verification']=factorial(transitions,win*8,forecasts[0],seed,probe)
        extra['verification']['calls']=attempts-calls
        extra['initial_sha']=hashlib.sha256(checkpoints[0].tobytes()).hexdigest()
        attempts=calls
    return checkpoints[win],dict(selected=win,candidates=final.tolist(),start=first[1],**extra,
        start_values={name:val for val,name,_ in starts},steps=history,
        changed=int(np.count_nonzero(checkpoints[win]!=checkpoints[0])),probes=attempts+48)
