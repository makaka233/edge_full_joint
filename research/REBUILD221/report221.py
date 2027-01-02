"""Inventory runs without dropping completed cases or replacing high latencies."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import shortest_path
from simulation.world221 import generate
from .audit221 import ROOT, records


def summary(v):
    return np.percentile(v,[0,25,50,75,100]).tolist()


def graphs():
    result=[]
    for i in range(403):
        w=generate(2211000+i,20+i%31,8+i//31)
        first=w.n+w.na
        graph=np.zeros((len(w.owners),len(w.owners)))
        a,b=w.edges[:,:2].astype(int).T
        graph[a,b]=1
        assert np.array_equal(graph,graph.T)
        def stats(g):
            d=shortest_path(g,directed=False,unweighted=True)
            assert np.isfinite(d).all()
            return dict(vertices=len(g),links=g.sum()/2,degree=summary(g.sum(1)),diameter=d.max(),
                        independent_cycles=g.sum()/2-len(g)+1,mean_hops=d.sum()/(len(g)*(len(g)-1)))
        count=np.bincount([i for p in w.paths for i in p],minlength=len(w.edges))
        result.append(dict(seed=w.seed,complete=stats(graph),backbone=stats(graph[first:first+w.g,first:first+w.g]),
                           fabric=stats(graph[first:,first:]),route_hops=summary([len(p) for p in w.paths if p]),
                           path_count_on_link=summary(count),shared_directed=int((count>=2).sum())))
    (ROOT/'graphs.json').write_text(json.dumps(result,indent=1))
    for t in ['complete','fabric','backbone']:
        print(t,{k:summary([x[t][k] for x in result]) for k in ('vertices','links','diameter','independent_cycles')})


def inventory(tags):
    out={}
    for tag in tags:
        data,ref=records([tag])
        for name,(rows,paths) in data.items():
            acc=hashlib.sha256()
            for row,path in zip(rows,paths):
                delay=np.load(path.with_suffix('.npy'),mmap_mode='r')
                assert delay.shape==(int(row['q']),)
                mass=0
                for start in range(0,len(delay),500000):
                    c=delay[start:start+500000]
                    assert np.isfinite(c).all() and c.min()>0
                    mass+=c.sum()
                    acc.update(c)
                assert np.isclose(row['delay'],mass,rtol=1e-9,atol=1.e-8)
                assert np.isclose(sum(h[3] for h in row['history'])+row['tail_area'],mass,rtol=1e-9)
                assert np.isclose(row['upload']+row['ingress']+row['compute']+row['inter'],mass,rtol=1.e-9)
                assert np.array_equal(np.asarray(row['history'])[:,1:3],
                                      np.round(np.asarray(row['history'])[:,1:3]))
                acc.update(path.read_bytes())
            total=lambda field:sum(r[field] for r in rows)
            q=int(total('q'))
            out[tag+'/'+name]=dict(n=len(rows),q=q,ms=total('delay')*1000/q,
                wired=(total('ingress')+total('inter'))/total('delay'),sha256=acc.hexdigest(),
                max_tail=max(r['elapsed']-r['physical'] for r in rows),
                time_s=total('wall'),events=int(total('events')),decisions=int(total('decisions')),
                max_residual={k:max(r[k] for r in rows) for k in
                              ('dual_gap','relative_residual','cpu_error','link_error','time_error')},
                stages=total('stages')/q,wire_solves=total('wire_solves')/q,cpu_solves=total('cpu_solves')/q,
                pressure=summary([max(r['cpu_load']) for r in rows]),
                boundary_q=summary([h[1]-h[2] for r in rows for h in r['history']]),
                changes=int(total('changes')),triggers=int(total('triggers')))
        print(tag,len(ref),int(sum(r['q'] for r in ref)),flush=True)
    dest=ROOT/('-'.join(tags)+'_inventory.json')
    dest.write_text(json.dumps(out,indent=2))
    print(len(out),'method/batches',sum(r['q'] for r in out.values()),'completed executions')


def attribution(tags):
    data,ref=records(tags)
    audit=json.loads((ROOT/('-'.join(tags)+'_audit.json')).read_text())
    best=audit['best_observed']
    hs,hp=data[best['H']]
    out={}
    for group in ['O','P','B']:
        rows,paths=data[best[group]]
        pos=neg=count=0
        service=[]
        syst=[]
        for h,r in zip(hs,rows):
            a,b=[np.array(d['by_service']) for d in [r,h]]
            assert np.array_equal(a[:,0],b[:,0])
            x,y=[np.unpackbits(np.frombuffer(bytes.fromhex(d['deployment']),np.uint8)) for d in [r,h]]
            common=float((x&y).sum()/(x|y).sum())
            delta=a[:,1]-b[:,1]
            service.extend(zip(a[:,0],delta))
            syst.append(dict(seed=r['seed'],q=r['q'],n=r['n'],s=r['s'],k=r['k'],jaccard=common,
                             delta_ms=1000*delta.sum()/r['q'],busy=max(r['cpu_load'])))
        count,delta=np.array(service).T
        pos=np.maximum(0,delta)
        assert np.isclose(1000*delta.sum()/count.sum(),audit['contrasts'][group]['ms'])
        out[group]=dict(by_system=syst,overlap=summary([v['jaccard'] for v in syst]),
            systems_won=int(sum(x['delta_ms']>0 for x in syst)),
            mass_won=sum(x['q'] for x in syst if x['delta_ms']>0)/count.sum(),
            mass_service_won=count[delta>0].sum()/count.sum(),
            positive_service_ms=1000*pos.sum()/count.sum(),
            negative_service_ms=1000*np.minimum(0,delta).sum()/count.sum(),
            max_service_fraction=float(pos.max()/pos.sum()) if pos.sum() else None)
        print(group,{k:v for k,v in out[group].items() if k!='by_system'})
    (ROOT/('-'.join(tags)+'_attribution.json')).write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['graphs','inventory','attribution'])
    p.add_argument('tags',nargs='*')
    args=p.parse_args()
    if args.mode=='graphs':graphs()
    else:({'inventory':inventory,'attribution':attribution}[args.mode])(args.tags)
