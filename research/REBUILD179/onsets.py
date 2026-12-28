"""Descriptive secondary audit, using only already settled main-panel records."""
import numpy as np

from research.REBUILD179.analyze import ROOT, ORDER, read, lines, write, check


def extract(source):
    folder=ROOT/('main_'+source)
    samples=[]
    for seed in (179911,179912,179913):
        prev=arrivals=0
        for row in lines(folder/f'trace_0096_{seed}.jsonl'):
            with np.load(folder/row['trace']) as data:
                x=data['x'].astype(int)
                stages=data['stages']
                nodes=data['nodes']
                od=data['od']
                cpu=data['boundary_dwell'][:704].reshape(22,32)
                wire=data['boundary_dwell'][704:2992].reshape(22,104)
            assigned=od.sum(1)
            routes=od.sum((1,2))
            local=np.trace(od,axis1=1,axis2=2)
            check(np.all(assigned[x==0]==0),'nonexistent host')
            n=row['arrived']-arrivals
            k=x.sum(1)
            samples.append(dict(ext=np.uint64(row['input_hash']),new=n,prev=prev,
              end=row['boundary_pending'],k=k,ram=float(k@stages[:,6]/nodes[:,1].sum()),
              ssd=float(k@stages[:,7]/nodes[:,2].sum()),stop=not row['forced'],
              cpu=cpu.sum(1),wire=wire.sum(1),cpu_by_node=cpu.sum(0),
              wire_by_link=wire.sum(0),local=local,routes=routes,
              peak=assigned.max(1),none=(x*(assigned==0)).sum(1),
              stage_power=x@nodes[:,0],max_cap=nodes[:,0].max(),
              leverage=(x*nodes[:,0]).max(1)))
            prev=row['boundary_pending']
            arrivals=row['arrived']
    return {k:np.stack([item[k]for item in samples])for k in samples[0]}


def group(stats,flag):
    n=flag.sum()
    if not n:return None
    d={k:v[flag]for k,v in stats.items()}
    a=d['new'].sum()
    p=d['cpu_by_node'].sum(0)
    q=d['wire_by_link'].sum(0)
    return dict(count=int(n),active=int(d['stop'].sum()),k=float(d['k'].sum(1).mean()),
                ram=float(d['ram'].mean()),ssd=float(d['ssd'].mean()),
                cpu_s=float(p.sum()/a),wire_s=float(q.sum()/a),
                cpu_concentration=float(p.max()/p.sum()),wire_concentration=float(q.max()/q.sum()),
                local_share=float(d['local'].sum()/d['routes'].sum()),
                per_stage_k=d['k'].mean(0).tolist(),per_stage_cpu_s=(d['cpu'].sum(0)/a).tolist(),
                per_stage_wire_s=(d['wire'].sum(0)/a).tolist())


def phases(r):
    start=r['prev']>10000
    end=r['end']>10000
    return {name:group(r,f) for name,f in [('below',~start&~end),('onset',~start&end),
                                            ('persistence',start&end),('cleared',start&~end)]}


def contrast(p,q):
    check(np.array_equal(p['ext'],q['ext']) and np.array_equal(p['new'],q['new']),'external flows')
    # Conditional on common low inherited inventory and the same count at *this*
    # stage only. Exclude terminal steps, never include drain in boundary dwell.
    common=(p['prev']<=10000)&(q['prev']<=10000)&((np.arange(504)%168)!=167)
    results=[]
    for i in range(22):
        f=common&(p['k'][:,i]==q['k'][:,i])
        if not f.any():continue
        def one(r):
            x={k:v[f,i]for k,v in r.items()if v.ndim==2 and v.shape[1]==22}
            n=r['new'][f].sum()
            den=x['routes'].sum()
            return dict(cpu_s=float(x['cpu'].sum()/n),wire_s=float(x['wire'].sum()/n),
                        local_fraction=float(x['local'].sum()/den),power=float(x['stage_power'].mean()),
                        idle_copies=float(x['none'].mean()),peak_share=float(x['peak'].sum()/den),
                        onset=int((r['end'][f]>10000).sum()))
        results.append(dict(i=i,n=int(f.sum()),a=one(p),b=one(q)))
    return results


if __name__=='__main__':
    stats={}
    for k in ORDER+['178003']:
        stats[k]=extract(k)
        print(k,flush=True)
    pairs=[(k,'178003')for k in ORDER]+[(g+s,'L'+s)for g in 'PGS'for s in '12']
    write(ROOT/'onsets.json',dict(phases={k:phases(v)for k,v in stats.items()},
          pairs={k+'_'+j:contrast(stats[k],stats[j])for k,j in pairs},
          scope='Post hoc descriptive. Equality holds only for that one stage count. '
                'Flows match, states and remaining placements differ. No causal interpretation. '
                'CPU and wire charges include only ordinary dwell. Inventory threshold 10000.'))
