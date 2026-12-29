"""Offline aggregate service-work replay. Never an estimate of total queueing delay.

Use the first observation of each independently started flow only, before any
inherited queue. Counters cover ordinary 7200s service; pending work is excluded.
These are measured-work floors on offered load, not future policy outcomes.
"""
import argparse
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'runs'/'results'/'REBUILD183'


def check(name,end):
    data=[]
    d=ROOT/name
    for step in range(end-31,end+1,4):
        with np.load(d/f'episode_{step:04d}.npz') as z:
            for i in range(0,12,3):
                assert z['s_t'][i]==0 and not np.any(z['s_carry'][i])
                n=int(z['y_arrived'][i])
                served=z['y_served'][i].sum(0)
                cap=z['s_nodes'][i,:,0]
                work=served[:32]*cap
                # Each of 32 independent identical offered streams repeats the
                # same volume, stage-path and hardware mix. No dispatch rerun.
                full=cap*12
                per_job=np.minimum(full[None],np.array([1.5,2.25,4.5,np.inf])[:,None])
                cpu=(work[None]/per_job).sum(1)
                load=32.*np.array([(work/full).max(),served[32:].max()])/7200.
                data.append((n,int(z['y_boundary_pending'][i]),*cpu,served[:32].sum(),served[32:].sum(),*load))
    a=np.array(data)
    observed=a[:,0].sum()
    return dict(streams=8,actions=len(data),end=end,new_arrivals=int(observed),max_pending=int(a[:,1].max()),
                cap_ms=(1000*a[:,2:6].sum(0)/observed).tolist(),served_ms=(1000*a[:,6:8].sum(0)/observed).tolist(),
                restored_median_max_work_ratio=np.median(a[:,8:10],axis=0).tolist(),
                exceeds_capacity=(a[:,8:10]>1.).sum(0).tolist(),
                exceeds_either=int((a[:,8:10].max(1)>1.).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--end', type=int,default=256,choices=[256,512,1024,2048])
    p.add_argument('--sources', nargs='+',default=['G1','T1'])
    args=p.parse_args()
    out={'cap_gcycles_s':[1.5,2.25,4.5,'pooled'],'scope':'cold, 7200s active work only, no queue or terminal claims'}
    for s in args.sources:
        out[s]=[]
        for k in [32,256,512,1024,2048]:
            if k>args.end:break
            r=check(s,k)
            print(s,k,r,flush=True)
            out[s].append(r)
    path=ROOT/('capacity_work_'+str(args.end)+'_'+'_'.join(args.sources)+'.json')
    path.write_text(json.dumps(out,allow_nan=False,indent=2),encoding='utf8')
