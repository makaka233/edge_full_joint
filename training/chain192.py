"""Warm adjacent-stage 2x2 diagnostic. No change to policy or admissible support."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from training import cube192 as cube
from training.run192 import start,write
from training.persistlogin192 import SOURCE, SYSTEMS, load_models, digest
from training.admission192 import sensor, Opening, frozen
from training.ensemble192 import integrate, policy
from training.management192 import config
from training.agent192 import estimate,sample
from research.REBUILD192.prefix_cross import physical,require
from simulation.catalog192 import BUS, M, provision,draw,key
from simulation.world192 import World, STEP, OUT


def choose(s,previous,x,ids,rng):
    require(ids[-1]==x.size and x.shape==previous.shape==(M,s.n),'origin')
    np.testing.assert_array_equal(np.sort(ids[:-1]),np.flatnonzero(x))
    which=np.full(M,-1,int)
    which[ids[:-1]//s.n]=np.arange(len(ids)-1)
    options=[]
    count=x.sum(1)
    for i in range(M-1):
        if BUS[i]!=BUS[i+1] or count[i]!=1 or count[i+1]!=1 or which[i]>=which[i+1]:
            continue
        taken=np.maximum(previous,x).copy()
        eligible=~taken[i:i+2].any(0)
        taken[i:i+2]=1
        for resource in (s.ram,s.disk):
            eligible&=(resource[:M].astype(np.int64)@taken<=resource[M:])
        hosts=np.flatnonzero(eligible)
        if len(hosts)>=2:
            options.append((i,hosts))
    require(options,'no eligible hosts')
    a,hosts=options[rng.integers(len(options))]
    u,v=rng.choice(hosts,2,replace=False)
    ia,ib=which[[a,a+1]]
    arms=np.tile(ids,(4,1))
    arms[:,ia]=a*s.n+np.repeat([u,v],2)
    arms[:,ib]=(a+1)*s.n+np.tile([u,v],2)
    return dict(a=a,b=a+1,ia=ia,ib=ib,n=s.n,u=u,v=v,
                stages=len(options),hosts=hosts,pairs=sum(len(j)*(len(j)-1)//2 for _,j in options)),arms


def predictions(g,odds):
    q=np.exp(-np.logaddexp(0.,-np.asarray(odds)))
    g=np.asarray(g)
    require(g.shape==q.shape==(2,) and np.isfinite([q,g]).all(),'conditional')
    dq=q[1]-q[0]
    net=dq*(g[1]-g[0])/4
    np.testing.assert_allclose(net,((q-q.mean())*g).mean(),rtol=1.e-10,atol=1.e-12)
    return dict(q=q,logodds=odds,response=dq,increment=net,
                fixed_host=((q-.5)*g).mean(),colocated=((q-[0,1])*g).mean(),
                apart=((q-[1,0])*g).mean(),correct=int(np.sum((q-.5)*g>0)))


@torch.no_grad()
def one(i,row,model,layers,out):
    s=provision(draw('audit',i))
    actor,fore,resp,counts,beta=model
    tape=cube.PANEL/f'{i}_1536_1536.npz'
    metadata=json.loads((cube.PANEL/f'{i}.json').read_bytes())[2]
    seed=key('audit',i,'eval')
    require((row['index'],metadata['seed'],metadata['arm'],metadata['actor'],metadata['sensors'],
             metadata['tape_sha256'],metadata['delay'])==
            (i,seed,0,1536,1536,digest(tape),row['delays_s'][2]),'wrong tape')
    with np.load(tape,allow_pickle=False) as f:
        z=dict(f)
    initial=sensor(s)
    np.testing.assert_array_equal(initial,z['opening'])
    predictor=Opening(fore,initial,beta)
    with World(s,12*STEP,tape=s.exogenous(12*STEP),management=config(s,100.)) as w:
        start_at=0
        for t in (0,1):
            rate=estimate(predictor,w.history[:w.t]).double().numpy()
            np.testing.assert_array_equal(rate,z['rates'][t])
            rng=np.random.default_rng(key('audit',i,('actor',seed,0,t)))
            if t:
                tr=sample(w,actor,resp,rate,rng)
            else:
                market,indices=integrate('audit',i,counts,rate.sum(0))
                np.testing.assert_array_equal(market,z['market'])
                np.testing.assert_array_equal(indices,z['indices'])
                tr,_=policy(w,actor,resp,rate,rng,market)
            piece=slice(start_at,start_at+z['count'][t])
            start_at=piece.stop
            for k,old in [('ids',z['paths'][piece]),('logp',z['logp'][piece]),('x',z['x'][t])]:
                np.testing.assert_array_equal(getattr(tr,k),old)
            if t==0:
                w.advance(tr.x)
        choice,arms=choose(s,w.previous,tr.x,tr.ids,np.random.default_rng(key('audit',i,'chain192')))
        a,b=choice['ia'],choice['ib']
        acells=arms[::2,a]
        cells=arms[:2,b]
        raw=[]
        for ids in arms:
            arm=sample(w,actor,resp,rate,None,fixed=ids)
            require(arm.mask[a,acells].all() and arm.mask[b,cells].all() and arm.mask[-1,-1],'missing support')
            np.testing.assert_array_equal(tr.x.sum(1),arm.x.sum(1))
            np.testing.assert_array_equal(arm.ids,ids)
            np.testing.assert_array_equal(arm.z.numpy(),tr.z.numpy())
            np.testing.assert_array_equal(np.sort(ids[:-1]),np.flatnonzero(arm.x))
            lp,all_lp=arm.replay(actor)
            np.testing.assert_allclose(lp.numpy(),arm.logp,atol=1.e-7,rtol=0)
            raw.append(dict(x=arm.x,logp=arm.logp,a_lp=all_lp[a,acells].numpy(),
                            b_lp=all_lp[b,cells].numpy(),mask=arm.mask[b],dynamic=arm.dynamic[b,cells]))
        data={k:np.stack([r[k] for r in raw]) for k in raw[0]}
        for j in (0,2):
            for k in ('dynamic','mask','b_lp'):
                np.testing.assert_array_equal(data[k][j],data[k][j+1])
            np.testing.assert_array_equal(data['logp'][j,:b],data['logp'][j+1,:b])
        np.testing.assert_array_equal(data['a_lp'],np.repeat(data['a_lp'][:1],4,axis=0))
        data.update(z=tr.z.numpy(),paths=arms,cells=cells,acells=acells,pins=w.pins.copy(),
                    previous=w.previous.copy(),cache=w.cached.copy(),rate=rate)
        odds={name:cube.readout(layer,data['z'],data['dynamic'][::2],cells) for name,layer in layers.items()}
        np.testing.assert_allclose(odds['late'],np.diff(data['b_lp'][::2],axis=1)[:,0],atol=1.e-7,rtol=0)
        fresh=z['history'][STEP:STEP*2]
        n=int(fresh.sum())
        rows,meters=zip(*(physical(w,x,fresh) for x in data['x']),strict=True)
        require(n>0 and len({r['whole_prefix']['hash'] for r in rows})==1,'stream')
        for name,col in zip(('frames','exposure','hist','pulls'),zip(*meters,strict=True),strict=True):
            data[name]=np.stack(col)
        w.advance(tr.x)
        np.testing.assert_array_equal(w.exposure,z['exposure'][:2])
        np.testing.assert_array_equal(w.out[:w.t],z['frames'][:w.t])
    filename=out/f'{i}.npz'
    np.savez_compressed(filename,**data)
    sources=np.array([[r[k] for k in cube.COMPONENTS] for r in rows])
    g=(sources[::2]-sources[1::2])/n
    amount=g.sum(1)
    area=np.array([r['area'] for r in rows])
    np.testing.assert_allclose((area[::2]-area[1::2])/n,amount,rtol=1.e-8,atol=1.e-8)
    part=slice(choice['b']*s.n,(choice['b']+1)*s.n)
    record=dict(index=i,requests=n,sha=digest(filename),results=rows,choice=choice,gain=amount,
        components=g,stable=all(r['backlog']<=10000 and r['drain_s']<=900 for r in rows),
        mass_a=np.exp(data['a_lp'][0]).sum(),mass_b=np.exp(data['b_lp'][::2]).sum(1),
        prefix_lp=data['logp'][::2,:b].sum(1),
        same_support=bool(np.array_equal(data['mask'][0,part],data['mask'][2,part])),
        estimates={tag:predictions(amount,l) for tag,l in odds.items()})
    write(out/f'{i}.json',record)
    print(i,flush=True)
    return record

def metric(y,x,g,w):
    """Weighted average or weighted covariance response component, including subset weights."""
    weights=w/w.sum(axis=-1,keepdims=True)
    mean=lambda v:(weights*v).sum(axis=-1)
    return mean(y) if y is not None else (mean(x*g)-mean(x)*mean(g))/4


def summarize(rows):
    require([r['index'] for r in rows]==list(SYSTEMS),'panel')
    labels=set(rows[0]['estimates'])
    require(all(set(r['estimates'])==labels for r in rows),'methods')
    summary=dict(equal_mask=sum(r['same_support'] for r in rows),
        failed_arms=sum(v['backlog']>10000 or v['drain_s']>900 for r in rows for v in r['results']),
        a_median=np.median([r['mass_a'] for r in rows]),b_median=np.median([r['mass_b'] for r in rows]))
    for key,part in [('all',rows),('stable',[r for r in rows if r['stable']])]:
        n=len(part)
        if n<2:
            summary[key]=dict(n=n)
            continue
        w=np.array([r['requests'] for r in part],float)
        gain=np.array([r['gain'] for r in part])
        g=np.diff(gain,axis=1)[:,0]
        draw=np.random.default_rng(19299813).integers(n,size=(10000,n))
        resampled=np.stack([np.bincount(row,minlength=n) for row in draw])*w
        deleted=(1-np.eye(n))*w
        def values(tag,k):
            return np.array([r['estimates'][tag][k] for r in part])
        def stats(y,tag='late'):
            x=values(tag,'response')
            return dict(mean=metric(y,x,g,w),ci99=np.quantile(metric(y,x,g,resampled),[.005,.995]),
                        lowest=np.min(metric(y,x,g,deleted)))
        methods={t:dict(increment=stats(values(t,'increment')),covariance=stats(None,t),
                        both_correct=int((values(t,'correct')==2).sum())) for t in sorted(labels)}
        tests={k:stats(values('late',k)) for k in ('increment','colocated','apart')}
        tests['covariance']=stats(None)
        tests.update({t:stats(values('late','fixed_host')-values(t,'fixed_host'))
                      for t in sorted(labels-{'late'})})
        flip=(gain[:,0]*gain[:,1]<0)
        summary[key]=dict(n=n,requests=w.sum(),reversals=flip.sum(),favor_apart=int((g<0).sum()),
            both_colocated=int((flip&(g>0)).sum()),both_apart=int((flip&(g<0)).sum()),
            mean_abs=np.average(abs(g),weights=w),mean_sources=np.average(
            np.diff(np.array([r['components'] for r in part]),axis=1)[:,0],weights=w,axis=0),
            oracle_increment=np.average(gain.clip(min=0).mean(1)-gain.mean(1).clip(min=0),weights=w),
            methods=methods,tests=tests)
    summary['supported']=bool(labels=={'init','before','late','linear'} and summary['stable']['n']>=2
       and all(r['ci99'][0]>0 and r['lowest']>0 for r in summary['all']['tests'].values())
       and all(r['mean']>0 for r in summary['stable']['tests'].values()))
    return summary


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--complete')
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(all(digest(p)==h for p,h in cube.PINS.items()),'wrong panel')
    meta,models=load_models()
    out=start(args)
    now=json.loads((out/'run.json').read_bytes())
    require(now['dll']==meta['dll'] and all(now['hashes'].get(k)==v for k,v in meta['hashes'].items())
        and now['hashes']['chain192.py']==digest(Path(__file__)),'source mismatch')
    base=Path('research/REBUILD192')
    write(out/'design.json',dict(domain='audit',systems=SYSTEMS,labels=['uu','uv','vu','vv'],
        components=cube.COMPONENTS,source=SOURCE,seed=19299813,
        inputs={str(p):digest(p) for p in (Path(__file__),Path(cube.__file__),base/'CHAIN.md',
               base/'prefix_cross.py',base/'cube_choices.py',*cube.PINS)}))
    start_at=time.perf_counter()
    if not args.complete:
        old,_=frozen(SOURCE,0)
        layers={'init':old[0],'before':models[1280][0],'late':models[1536][0]}
        ref=json.loads((cube.PANEL/'summary.json').read_bytes())['paired']
        rows=[one(i,r,models[1536],layers,out) for i,r in zip(SYSTEMS,ref,strict=True)]
    else:
        from training.loginlinear192 import frozen as simple
        require(args.complete.isidentifier(),'unsafe name')
        folder=OUT/args.complete
        layer,stamp=simple('h7_linear',1536)
        require(digest(folder/'design.json')==digest(out/'design.json'),'changed design')
        prior=json.loads((folder/'summary.json').read_bytes())
        write(out/'source.json',dict(origin=args.complete,summary=digest(folder/'summary.json'),linear=stamp))
        rows=[]
        for i,sha in zip(SYSTEMS,prior['rows_sha'],strict=True):
            file=folder/f'{i}.json'
            require(digest(file)==sha,'changed records')
            row=json.loads(file.read_bytes())
            data=folder/f'{i}.npz'
            require(row['index']==i and row['sha']==digest(data) and 'linear' not in row['estimates'],'source')
            with np.load(data,allow_pickle=False) as z:
                l=cube.readout(layer[0],z['z'],z['dynamic'][::2],z['cells'])
            row['estimates']['linear']=predictions(row['gain'],l)
            write(out/f'{i}.json',row)
            rows.append(row)
    result=summarize(rows)
    write(out/'summary.json',dict(seconds=time.perf_counter()-start_at,
        rows_sha=[digest(out/f'{i}.json') for i in SYSTEMS],**result))
    print('complete',result['stable']['n'],result['supported'])
