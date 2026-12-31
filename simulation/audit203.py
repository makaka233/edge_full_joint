"""Full, paired, naturally drained physical ledger. No incomplete cell omitted."""
import json
import sys
import numpy as np
from training.physical203 import ROOT, STATS, make, summary
from simulation.control203 import verify

def compare(label,first,second,seeds):
    d=ROOT/label
    rows=[]
    for seed in seeds:
        identity=None
        for arm in (first,second):
            stem=d/f"{seed}_{arm}"
            a=json.loads(stem.with_suffix('.json').read_text())
            z=np.load(stem.with_suffix('.npz'))
            w=make(seed,(a['seconds']+86399)//86400,a['profile'])
            rec={k:(z[k] if k=='hist' else z[k][-1]) for k in z.files}
            q=summary(rec,a['seconds'],w)
            digest=(a['catalogue_sha'],a['dll'],rec['meta'][6:8].tolist(),
                    rec['stats'][:,[0,3,22]].tolist(),rec['seen'].tolist())
            # The same marked objects are produced in different completion
            # orders. Audit only this floating sum within rounding error.
            if identity is None:
                mid=rec['stats'][:,10].copy()
            else:
                np.testing.assert_allclose(mid,rec['stats'][:,10],rtol=1e-12,atol=1e-10)
            if identity is not None and digest!=identity:raise ValueError(('unpaired',stem))
            identity=digest
            for x in z['target']:verify(w,x)
            limits=300*w['cpu'][:a['seconds']//300].sum(0)
            t=rec['stats'].sum(0)
            r=rec['target']
            lo=w['offset'][:-1]
            whole=np.minimum.reduceat(r,lo,axis=0)
            capacity=np.logical_and.reduce([np.add.reduceat(w[k],lo)[:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
            rows.append(dict(seed=seed,arm=arm,sha=a['sha'],n=len(w['ram']),names=a['names'],N=int(t[0]),
                total=t[2],cpu=t[4],wire=t[5],middle=t[20],solo=t[7],upload=t[3],ingress=t[19],
                bytes_MiB=t[10],remote_MiB=t[12],remote=t[13],edges=t[14]-t[0],stage_count=len(w['p']),
                whole=int(whole.sum()),chains=int(whole.any(1).sum()),types=len(lo),can_fit=capacity.mean(),
                cpu_time=float(rec['offered'].sum()),capacity=float(limits.sum()),
                busiest=float((rec['offered']/limits).max()),boundary=q['meta']['boundary'],
                drain=q['meta']['drain_s'],gap=q['meta']['max_gap'],error=max(q['checks'].values()),
                stable=q['stable'],numeric=q['meta']['numeric_pass'],wall=a['wall_s'],
                tail=q['percentiles_s'],longest=q['longest_s'],cost_ms=q['delay_ms'],
                wire_pct=100*t[5]/t[2]))
    out={}
    for arm in (first,second):
        part=[r for r in rows if r['arm']==arm]
        def total(k):return sum(r[k] for r in part)
        acc={k:1000*total(k)/total('N') for k in ['total','cpu','solo','ingress','wire','middle','upload']}
        acc.update(requests=total('N'),share=100*total('wire')/total('total'),middle_share=100*total('middle')/total('total'),
            logical=total('bytes_MiB')/total('N'),actual=total('remote_MiB')/total('N'),
            remote_share=100*total('remote_MiB')/total('bytes_MiB'),crossings=100*total('remote')/total('edges'),
            busy=100*total('cpu_time')/total('capacity'),max_boundary=max(r['boundary'] for r in part),
            max_drain=max(r['drain'] for r in part),gap=max(r['gap'] for r in part),
            error=max(r['error'] for r in part),complete_chains=total('chains'),chains=total('types'),
            both=int(sum(200<=r['cost_ms']<=400 and 15<=r['wire_pct']<=40 for r in part)),
            stable=sum(r['stable'] for r in part),numeric=sum(r['numeric'] for r in part))
        out[arm]=acc
    ref=np.array([r['total'] for r in rows if r['arm']==first])
    new=np.array([r['total'] for r in rows if r['arm']==second])
    ix=np.random.default_rng(3203).integers(len(ref),size=(20000,len(ref)))
    delta=100*(1-new[ix].sum(1)/ref[ix].sum(1))
    out.update(gain_pct=100*(1-new.sum()/ref.sum()),wins=int((new<ref).sum()),
               interval=np.percentile(delta,[2.5,97.5]).tolist())
    print(json.dumps(out,ensure_ascii=False))
    path=d/(f'audit_{first}.json' if first in ('easy','whole_service') else 'audit.json')
    path.write_text(json.dumps(dict(totals=out,cells=rows),indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    compare(*sys.argv[1:4],list(map(int,sys.argv[4:])))
