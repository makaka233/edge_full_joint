"""Paired diagnostics for completed cohorts only. Never a deployable policy."""
import json
from pathlib import Path
import numpy as np
from comparison.report228 import read
from training.physical228 import ROOT
from simulation.world228 import generate
from simulation.env228 import check


def explain(tag):
    folder=ROOT/tag
    report=read(folder/'audit.json')
    spec=report['manifest']
    names=spec['methods']
    order=list(range(spec['seed'],spec['seed']+spec['count']))
    rows=[]
    activity={}
    opportunities=[]
    pressure=[]
    timing={}
    for i in order:
        p=folder/str(i)
        system=read(p/'system.json')
        w=generate(i,installed=spec.get('installed',False))
        assert w.contract and w.kind.tolist()==system['kind']
        light=(np.asarray(system['size'])[:,0]<=8*2**30)&(np.asarray(system['size'])[:,1]<=64e9)&(w.work<=22.5)
        all_mats={}
        q=None
        values=[]
        for name in names:
            z=read(p/(name+'.json'))
            x=np.load(p/(name+'.npy'))
            check(w,x,z['whole'])
            assert q is None or q==z['q']
            q=z['q']
            all_mats[name]=x
            count=x.sum(1)
            used=w.size*count[:,None]
            amount=np.r_[used[light[w.stage]].sum(0),used.sum(0)]
            activity[name]=activity.get(name,np.zeros(4))+amount
            timing.setdefault(name,[]).append([z['wall'],z.get('cpu_replay',0),z['q'],z['events'],z['decisions']])
            if name=='jointsearch':
                packed=np.logical_and.reduceat(x.astype(bool),w.off[:-1],axis=0)
                standalone=w.size[:,None,:]<=w.capacity
                other=check(w,x)
                fits=(w.size[:,None,:]<=other).all(2)&(x==0)
                no_disk=(w.size[:,None,0]<=other[:,0])&(x==0)&~fits
                no_ram=(w.size[:,None,1]<=other[:,1])&(x==0)&~fits
                opportunities.append(dict(seed=i,full_copies=packed.sum(1).tolist(),
                    full_share=float(w.pop@(packed.sum(1)>0)),stage_copies=count.tolist(),
                    additional=int(fits.sum()),ram_only_blocked=int(no_ram.sum()),
                    disk_only_blocked=int(no_disk.sum()),
                    raw_stage_room=int(standalone.all(2).sum())))
                pressure.append(dict(seed=i,q=q,drain=z['elapsed']-spec['seconds'],
                    cutoff_outstanding=q-z['history'][-1][2],peak=z['max_live'],
                    last_cpu=z['history'][-1][5],last_wire=z['history'][-1][6],
                    mean=z['ms'],tails=z['max_delay'],cpu=max(z['cpu_load']),
                    edge=max(z['edge_load'])))
            values.append(z['delay'])
        row={'seed':i,'q':q,'seconds':values}
        if 'jointsearch' in names:
            row['bits_vs_portfolio']=int((all_mats['jointsearch']!=all_mats['portfolio']).sum())
            row['joint_after_probe']=int((all_mats['jointsearch']!=all_mats['jointsearchzero']).sum())
            row['portfolio_after_probe']=int((all_mats['portfolio']!=all_mats['portfoliozero']).sum())
        rows.append(row)
    data=np.array([r['seconds'] for r in rows])
    calls=sum(r['q'] for r in rows)
    idx=[i for i,m in enumerate(names) if not (m.startswith('whole') or m=='entire')]
    best=data[:,idx].min(axis=1).sum()*1000/calls
    evidence=dict(methods=names,systems=rows,pressure=pressure,coverage=opportunities,
                  oracle_observed_only_ms=float(best),
                  fixed_best_ms=float(data[:,idx].sum(0).min()*1000/calls),
                  replica_bytes_light_and_all={m:v.tolist() for m,v in activity.items()},
                  timings={m:np.sum(v,axis=0).tolist() for m,v in timing.items()})
    if 'jointsearch' in names:
        pred=data[:,names.index('jointsearch')]
        rng=np.random.default_rng(28425)
        sample=rng.integers(0,len(order),(20000,len(order)))
        intervals={}
        for name in names:
            ref=data[:,names.index(name)]
            gain=1.-pred[sample].sum(1)/ref[sample].sum(1)
            intervals[name]=np.percentile(gain,[2.5,50,97.5]).tolist()
        evidence['system_resampling']=intervals
    with (folder/'diagnosis.json').open('x') as f:json.dump(evidence,f,allow_nan=False)
    return evidence
