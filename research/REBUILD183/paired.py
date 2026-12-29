"""Post-registration check of *where* measured latency gains occur, no policy updates.

For each pair, partition all aligned cycles by the two real boundary queues.
Their resource residence sums, including settlement, add back to the full result.
Conditioning is descriptive and is never an objective or a way to select a model.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

D=Path(__file__).resolve().parents[2]/'runs'/'results'/'REBUILD183'
THRESHOLDS=(10,30,100,10000)


def panel(label):
    d=D/label
    j=json.loads((d/'summary.json').read_text('utf8'))
    assert j['complete'] and j['temperature']==1.
    rows=[]
    for f in sorted(j['flows'],key=lambda q:q['seed']):
        group=[json.loads(l) for l in (d/f['path']).read_text('utf8').splitlines()]
        assert group[-1]['remaining']==0 and group[-1]['completed']==group[-1]['arrived']
        last,prev=0,0
        for k,r in enumerate(group):
            assert r['index']==k and r['seed']==f['seed']
            rows.append((f['inputs'],r['seed'],k,r['arrived']-last,max(r['pending'],prev),
                         r['request_s'],*r['parts']))
            last,prev=r['arrived'],r['pending']
    a=j['aggregate']['7']
    assert sum(x[3] for x in rows)==a['n']
    assert math.isclose(sum(x[5] for x in rows),a['request_s'],rel_tol=3e-8)
    return rows


def compare(before,after):
    old,new=panel(before),panel(after)
    assert [x[:4] for x in old]==[x[:4] for x in new]
    a,b=(np.asarray([x[3:] for x in seq],np.float64) for seq in (old,new))
    n=a[:,0].sum()
    risk=np.maximum(a[:,1],b[:,1])
    full=1000.*(a[:,2].sum()-b[:,2].sum())/n

    def subset(mask):
        count=a[mask,0].sum()
        result={'cycles':int(mask.sum()),'new_arrivals':int(count)}
        delta=1000.*(a[mask,2:]-b[mask,2:]).sum(0)/n
        np.testing.assert_allclose(delta[0],delta[1:].sum(),atol=1e-5,rtol=3e-8)
        result.update(net_gain_ms=delta[0],component_gain_ms=delta[1:].tolist())
        if count:
            result.update(area_per_arrival_ms=[1000.*x[mask,2].sum()/count for x in (a,b)],
                          improved_cycles=int(np.count_nonzero(a[mask,2]>b[mask,2])))
        return result

    cuts={}
    for t in THRESHOLDS:
        low,rest=subset(risk<=t),subset(risk>t)
        assert math.isclose(low['net_gain_ms']+rest['net_gain_ms'],full,abs_tol=1.e-6)
        cuts[str(t)]={'both_low':low,'other':rest}
    per_flow={str(seed):subset(np.array([x[1]==seed for x in old])) for seed in sorted({x[1] for x in old})}
    return dict(before=before,after=after,cohort=int(n),gain_ms=full,peak=[int(x[:,1].max()) for x in [a,b]],
                paired_ms=[1000*x[:,2].sum()/n for x in (a,b)],by_queue=cuts,by_seed=per_flow)


def pairs(source):
    h=[0,32,512,1024,1536,2048] if source.startswith('B') else [0,32,128,256,512,768,1024,1536,2048]
    for a,b in zip(h,h[1:]):
        yield f'dev_{source}_{a:04d}',f'dev_{source}_{b:04d}'
    h=[32,2048] if source.startswith('B') else [32,512,1024,1536,2048]
    for a,b in sorted(set(list(zip(h,h[1:]))+[(32,2048),(1024,2048)]*(len(h)>2))):
        yield f'main_{source}_{a:04d}',f'main_{source}_{b:04d}'
    if source.startswith('G'):
        for step in [32,512,1024,1536,2048]:
            yield f'main_T{source[1]}_{step:04d}',f'main_{source}_{step:04d}'
        for before in ['prefix','history','identity','graph']:
            yield f'{before}_{source}_2048',f'main_{source}_2048'
        yield f'main_B{source[1]}_2048',f'main_{source}_2048'
        yield f'uniform_{source}_0000',f'main_{source}_2048'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    p.add_argument('--sources',nargs='+',default=['G1','T1','G2','T2','B1','B2'])
    args=p.parse_args()
    rows=[]
    for name in args.sources:
        for a,b in pairs(name):
            if args.partial and not all((D/n/'summary.json').is_file() for n in [a,b]):
                continue
            result=compare(a,b)
            rows.append(result)
            q=result['by_queue']['100']['both_low']
            print(a,b,'gain ms',round(result['gain_ms'],2),'low',q['cycles'],round(q['net_gain_ms'],2),
                  'peak',result['peak'])
    if not args.partial:
        (D/'paired_gains.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
