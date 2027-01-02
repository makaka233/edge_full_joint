"""Independent disk audit. Incomplete inventories never return acceptance."""
import json
from pathlib import Path
import numpy as np
from simulation.env228 import RAW
from training.physical228 import ROOT


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def audit(p,method,z,d,deep):
    q=int(z['q'])
    assert q>0 and q==z['done']==sum(v[0] for v in z['by_service'])
    assert abs(z['area']-z['delay'])<1e-8*z['delay']
    assert abs(sum(v[3] for v in z['history'])+z['tail_area']-z['delay'])<1e-8*z['delay']
    assert z['dual_gap']<=2.e-11 and z['link_error']<=1.e-12 and z['cpu_error']<=1.e-12
    x=np.load(p/(method+'.npy'))
    assert x.shape==(d['k'],d['n']) and np.all(x.sum(1)>0) and np.isin(x,[0,1]).all()
    if z.get('actions'):
        current=x
        assert len(z['actions'])+1==len(z['history'])
        for row,h in zip(z['actions'],z['history']):
            assert h[0]==row['t'] and h[4]==row['pins']
            if 'changed' in row:
                path=p/(method+str(row['step'])+'.npz')
                with np.load(path) as event:
                    assert np.array_equal(event['old'],current)
                    current=event['new']
                    x=x|current
            assert h[1]>=h[2]
        assert sum(row['q'] for row in z['actions'])==z['history'][-2][1]
    file=p/(method+'.bin')
    assert file.stat().st_size==q*RAW.itemsize
    if not deep:return
    zraw=np.memmap(file,dtype=RAW,mode='r')
    uid=np.bincount(zraw['id'].astype(np.int64),minlength=q+1)
    assert len(uid)==q+1 and uid[0]==0 and np.all(uid[1:]==1)
    assert np.allclose(zraw['delay'],sum(zraw[k] for k in ('upload','ingress','inter','compute')),
                       rtol=1e-9,atol=1e-9)
    for key in ('upload','ingress','inter','compute','delay','cross','logical','hop','input'):
        assert np.isclose(zraw[key].sum(),z[key],rtol=1.e-8)
    svc=zraw['svc']
    off=np.array(d['off'])
    for i in range(5):
        at=off[svc]+i
        ok=at<off[svc+1]
        j=(zraw['route']>>(6*i))&63
        assert np.all(x[at[ok],j[ok]]==1)
        if z['whole']:assert np.all(j[ok]==zraw['route'][ok]%64)


def aggregate(rows):
    names='q delay upload ingress compute inter cpu_contention inter_contention ingress_contention stages decisions events cpu_solves wire_solves wall logical cross hop demand input transfers'.split()
    z={k:sum(v[k] for v in rows) for k in names}
    for k in names[1:9]:z[k+'MS']=1000*z[k]/z['q']
    z['wired']=(z['inter']+z['ingress'])/z['delay']
    z['tail']=max(v['max_delay'] for v in rows)
    z['pcts']=np.percentile([v['ms'] for v in rows],[0,10,50,90,100]).tolist()
    z['busiest']=np.max([max(v['cpu_load']) for v in rows]).item()
    z['link']=np.max([max(v['edge_load']) for v in rows]).item()
    return z



def distribution(worlds,rows):
    # Light = model and working set fit in 8 GiB and all assets fit in 64GB,
    # and nominal whole work at 150 units/s fits within 150ms in isolation.
    all_rows=[]
    for w,z in zip(worlds,rows):
        svc=np.asarray(z['by_service'])
        size=np.asarray(w['size'])
        light=(size[:,0]<=8*2**30)&(size[:,1]<=64*10**9)&(np.asarray(w['work'])<=22.5)
        matrix=np.column_stack((np.ones(len(light)),np.diff(w['off']),svc[:,0],svc[:,7],size,
                                svc[:,5],svc[:,1],svc[:,6],svc[:,4]))
        all_rows.append([matrix[light].sum(0),matrix.sum(0)])
    part,total=np.sum(all_rows,axis=0)
    return dict(zip('services stages q reference_work ram disk logical delay cross inter'.split(),
                    np.column_stack((part,total,part/np.maximum(total,1e-12))).tolist()))


def contribution(data,worlds):
    z={}
    for m,rows in data.items():
        if m=='jointsearch':continue
        total=0
        by_kind=np.zeros((20,5))
        for sys,a,b in zip(worlds,rows,data['jointsearch']):
            x=np.asarray(a['by_service'])
            y=np.asarray(b['by_service'])
            assert np.array_equal(x[:,0],y[:,0])
            diff=x[:,1:5]-y[:,1:5]
            assert np.allclose(diff[:,0],diff[:,1:].sum(1),atol=1.e-6)
            total+=a['q']
            by_kind[sys['kind']]+=np.column_stack((x[:,0],diff))
        z[m]=dict(q=total,kind_count_net_cpu_ingress_inter=by_kind.tolist())
    return z


def report(tag,deep=True):
    folder=ROOT/tag
    spec=read(folder/'manifest.json')
    assert spec['raw']
    ids=list(range(spec['seed'],spec['seed']+spec['count']))
    assert sorted(int(p.name) for p in folder.iterdir() if p.is_dir())==ids
    methods=spec['methods']
    data={m:[] for m in methods}
    summary={}
    budgets={}
    worlds=[]
    for i in ids:
        p=folder/str(i)
        assert set(read(p/'complete.json'))==set(methods)
        w=read(p/'system.json')
        assert w['seed']==i and w['revision']==spec['rev']
        worlds.append(w)
        exo=set()
        for m in methods:
            z=read(p/(m+'.json'))
            audit(p,m,z,w,deep)
            exo.add((z['hash_lo'],z['hash_hi'],z['q']))
            data[m].append(z)
            ledger=p/(m+'-budget.json')
            if ledger.exists():
                log=read(ledger)
                trials=log['trials']
                assert len(trials)==spec['trials']
                for n,r in enumerate(trials):
                    assert r['q']==r['done']
                    assert (p/(('joint' if m=='jointsearch' else m)+'-forecast'+str(n)+'.bin')).stat().st_size==r['q']*RAW.itemsize
                budgets.setdefault(m,[]).append([log['cpu'],log['generated'],len(trials),
                    sum(t['q'] for t in trials),sum(t['cpu'] for t in trials),
                    sum(t['wire_solves'] for t in trials)])
        assert len(exo)==1
    if all(m in budgets for m in ('portfolio','jointsearch')):
        for b,c in zip(budgets['portfolio'],budgets['jointsearch']):
            assert b[2:4]==c[2:4]
    for m,rows in data.items():
        a=summary[m]=aggregate(rows)
        print(m,int(a['q']),*(round(a[k+'MS'],3) for k in 'delay upload ingress compute inter'.split()),
              round(100*a['wired'],2),flush=True)
    pairs={}
    if 'jointsearch' in methods:
        for m in methods:
            delta=np.array([b['delay']-h['delay'] for b,h in zip(data[m],data['jointsearch'])])
            pos=delta.clip(0)
            diff=summary[m]['delayMS']-summary['jointsearch']['delayMS']
            pairs[m]=dict(ms=diff,relative=diff/summary[m]['delayMS'],per_system_seconds=delta.tolist(),
                positive=float(pos.sum()),negative=float(delta.sum()-pos.sum()),
                largest_share=float(pos.max()/pos.sum()) if pos.sum() else None,
                winning_request_share=sum(z['q'] for z,d in zip(data[m],delta) if d>0)/summary[m]['q'])
    scope={key:np.percentile([w[key] for w in worlds],[0,25,50,75,100],axis=0).tolist()
           for key in ('fit','partial','no_full','conflict','rho','copies','rps','n','s','k')}
    result=dict(light={m:distribution(worlds,r) for m,r in data.items()},manifest=spec,summary=summary,pairs=pairs,deep=deep,scope=scope,
        budget={m:np.sum(b,axis=0).tolist() for m,b in budgets.items()})
    if 'jointsearch' in methods:
        result['services']=contribution(data,worlds)
        h=summary['jointsearch']
        result['necessary']={'latency':200<=h['delayMS']<=400,'wired':.15<=h['wired']<=.40}
        for m in methods:
            if m in ('jointsearch','summary','jointsearchzero','portfoliozero'):continue
            result['necessary'][m]=pairs[m]['relative']>=.2 if m=='entire' or m.startswith('whole') else (
                    pairs[m]['relative']>=.15 and pairs[m]['ms']>=30)
    out=folder/('audit.json' if deep else 'inventory.json')
    with out.open('x') as f:json.dump(result,f,allow_nan=False)
    return result
