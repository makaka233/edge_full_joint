"""Account for all finite trajectories by initial queue and ordinary resource saturation."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'runs/results/REBUILD182'
BINS=[0,.2,.3,.4,.5,1,2,10,float('inf')]


def collect(name, limit):
    folder=ROOT/name
    result=[]
    with (folder/'updates.jsonl').open(encoding='utf8') as f:
        for step in range(1,limit+1):
            info=json.loads(next(f))
            assert info['step']==step
            s=info['check']['start_metrics']
            with np.load(folder/info['trace']) as a:
                n=a['y_arrived'][2::3]-s['completed']
                cost=a['y_delay'][2::3]-s['delay']
                load=a['y_served'].reshape(4,3,22,136).sum(2)/7200
                peak=a['y_boundary_pending'].reshape(4,3).max(1)
                for j in range(4):
                    result.append([step,n[j],cost[j],cost[j]/n[j],s['pending'],peak[j],
                                   load[j,:,:32].max(),load[j,:,32:].max(),load[j].sum()*7200/n[j]])
    return np.array(result)


def summary(x):
    if not len(x):
        return dict(count=0)
    return dict(count=len(x), mean_s=x[:,2].sum()/x[:,1].sum(),
                q_s=np.quantile(x[:,3],[.1,.5,.9,.99]).tolist(),
                bins=np.histogram(x[:,3],BINS)[0].tolist(),
                active_per_request_s=(x[:,8]*x[:,1]).sum()/x[:,1].sum())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,required=True)
    args=p.parse_args()
    banks={name:collect(name,args.limit) for name in ('G1','L1','G2','L2')}
    report={}
    for key,a in list(banks.items())+[('all',np.concatenate(list(banks.values())))]:
        quiet=(a[:,4]<=100)&(a[:,5]<=100)
        u=a[:,6:8].max(1)
        group={'all':a,'quiet':a[quiet],'low':a[quiet&(u<.90)],
               'mid':a[quiet&(u>=.90)&(u<.99)],'busy':a[quiet&(u>=.99)],
               'boundary101_10k':a[~quiet&(a[:,4:6].max(1)<=10000)],
               'severe':a[a[:,4:6].max(1)>10000]}
        report[key]={n:summary(x) for n,x in group.items()}
        if key=='all':
            for n,v in report[key].items():
                print(n,v)
    (ROOT/f'spectrum_{args.limit:04d}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
