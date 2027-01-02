"""Unselected paired full-request aggregation, by system and method."""
import sys
from pathlib import Path
import json
import numpy as np
from collections import defaultdict

ROOT=Path("runs/results/REBUILD221")


def evaluate(tag,baseline=None):
    protocol=json.loads((ROOT/f"{tag}_protocol.json").read_text())
    rows=defaultdict(list)
    for path in sorted(ROOT.glob(f"{tag}_*_*json")):
        r=json.loads(path.read_text())
        rows[r['method']].append(r)
    assert len(rows)==len(protocol['methods'].split(','))
    assert all(len(records)==protocol['count'] for records in rows.values())
    ref=next(iter(rows.values()))
    for seq in rows.values():
        for z,r in zip(seq,ref):
            assert all(z[k]==r[k] for k in ('seed','q','done','hash_lo','hash_hi'))
    indices=np.random.default_rng(221).integers(len(ref),size=(5000,len(ref)))
    q=np.array([r['q'] for r in ref])
    allq=q.sum()
    def interval(t):
        a=t[indices].sum(1)/q[indices].sum(1)*1000
        return np.percentile(a,[2.5,97.5]).tolist()
    results={}
    for method,group in rows.items():
        def arr(k):return np.array([z[k] for z in group])
        delay=arr('delay')
        row=dict(q=int(allq),n=len(q),interval=interval(delay),mean_ms=1000*delay.sum()/allq,
                 components_ms={k:1000*arr(k).sum()/allq for k in ('upload','compute','ingress','inter',
                                                         'cpu_contention','ingress_contention','inter_contention')},
                 pct_wire=100*(arr('ingress')+arr('inter')).sum()/delay.sum(),
                 max_live=arr('max_live').max(),max_tail=(arr('elapsed')-arr('physical')).max(),
                 max_delay=arr('max_delay').max(),ms_range=np.percentile(arr('ms'),[0,50,95,100]).tolist(),
                 mean_qps=allq/arr('wall').sum(),mean_design=arr('design_s').mean(),
                 max_error={k:arr(k).max() for k in ('relative_residual','dual_gap','cpu_error','time_error','link_error')},
                 logical_MB=125*arr('logical').sum()/allq,cross_MB=125*arr('cross').sum()/allq,
                 hop_MB=125*arr('hop').sum()/allq,
                 occupied=np.mean(arr('utilization'),axis=0).tolist(),
                 max_cpu=max(max(z['cpu_load']) for z in group),max_net=max(max(z['edge_load']) for z in group),
                 phases=arr('stages').sum()/allq,transfers=arr('transfers').sum()/allq)
        row['cells']={}
        for lo,hi in ((20,29),(30,39),(40,50)):
            for low,high in ((8,11),(12,15),(16,20)):
                mask=(arr('n')>=lo)&(arr('n')<=hi)&(arr('s')>=low)&(arr('s')<=high)
                if mask.any():
                    row['cells'][f'{lo}-{hi}/{low}-{high}']=[int(mask.sum()),int(q[mask].sum()),1000*delay[mask].sum()/q[mask].sum()]
        if baseline and baseline!=method:
            b=np.array([z['delay'] for z in rows[baseline]])
            delta=delay-b
            diff=delta[indices].sum(1)
            comp=dict(gain=100*delta.sum()/delay.sum(),ms=1000*delta.sum()/allq,
                      interval_ms=interval(delta),interval_pct=np.percentile(100*diff/delay[indices].sum(1),[2.5,97.5]).tolist(),
                      better_q=float(q[delta>0].sum()/allq),system_gain=(1000*delta/q).tolist(),
                      svc_deltas=[(np.array(z['by_service'])[:,1]-np.array(h['by_service'])[:,1]).tolist()
                                  for z,h in zip(group,rows[baseline])])
            sign,pos,neg=0,0.,0.
            for z in group:
                def read(name):return np.load(ROOT/f"{tag}_{z['seed']}_{name.replace(':','-')}.npy",mmap_mode='r')
                c,h=read(method),read(baseline)
                for start in range(0,len(c),300000):
                    val=c[start:start+300000]-h[start:start+300000]
                    sign+=(val>0).sum()
                    pos+=val[val>0].sum()
                    neg+=val[val<0].sum()
            assert np.isclose(pos+neg,delta.sum(),rtol=1.e-6,atol=.00001)
            comp.update(positive_ms=1000*pos/allq,negative_ms=1000*neg/allq,positive_q=float(sign/allq))
            row['against_'+baseline]=comp
        print(tag,method,'Q',int(allq),'ms',round(row['mean_ms'],3),np.round(row['interval'],2),
              'wired',round(row['pct_wire'],2),'inter',round(row['components_ms']['inter'],2),
              'tail',round(row['max_tail'],3),'max',round(row['max_delay'],3),flush=True)
        results[method]=row
    (ROOT/f'{tag}_summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    evaluate(*sys.argv[1:])
