"""All input checks recomputed independently of placement decisions."""
import json
import argparse
import numpy as np
from simulation.system197 import ROOT, FIRST
from simulation.balance197 import ledger
from training.run197 import save, filehash

def read(p):return json.loads(p.read_text())

def check(root,s,key,meta):
    p=root/f'{s}_{key}'
    r=read(p.with_suffix('.json'))
    units=read(p.with_suffix('.run'))
    assert units["status"]==0 and units['source']==meta['sha256']==filehash(root/f'{s}.world')
    frames=[json.loads(t) for t in p.with_suffix('.frames').read_text().splitlines()]
    acts=[json.loads(t) for t in p.with_suffix('.actions').read_text().splitlines()]
    assert len(frames)==meta['frames'] and len(acts)==(len(frames)+23)//24
    arrivals=np.array([x['arrivals'] for x in frames]).reshape(len(frames),8,-1)
    assert np.array_equal(arrivals.sum((0,2)),r["counts"])
    assert sum(r["counts"])==r["N"]==r["complete"]==frames[-1]['count']
    assert np.dot(np.diff(FIRST),r["counts"])==r["stage_calls"]
    assert r['commits']==r['counts'][7] and r['tile_reads']==r['counts'][5]
    assert all(t["count"]-t["done"]==t["active"] for t in frames)
    assert max(t["active"] for t in frames)==r['max_boundary']
    assert max(r[k] for k in ['gap','area_err','work_err','time_err','cpu_balance'])<1.e-7
    assert max(r[k] for k in ['peak_ram_ratio','peak_disk_ratio'])<=1+1.e-8
    assert abs(r["area"]-sum(r["business_area"]))<1.e-8*r['area']
    times=('up','wire','compute','boot','io','admission')
    assert abs(r["area"]-sum(r[k] for k in times))<1.e-8*r['area']
    assert r["area"]+1.e-7>=frames[-1]["area"]
    c=meta['catalogue']
    prev=np.zeros((22,meta['n']),int)
    copies=[];turn=[];opened=[];binding=[]
    for i,t in enumerate(acts):
        x=np.array(t['x'])
        assert x.shape==prev.shape and np.isin(x,[0,1]).all() and x.sum(1).min()>=1
        assert t["frame"]==24*i and t["open"]==(0 if not i else frames[24*i-1]["active"])
        assert t["changes"]==(x!=prev).sum()
        if i:assert np.allclose(np.array(t['demand']),arrivals[(i-1)*24:i*24].sum(0)/7200)
        if key=='hold' and i:assert np.array_equal(prev,x)
        if key=='chain':assert all(np.all(x[a:b]==x[a]) for a,b in zip(FIRST,FIRST[1:]))
        ram=np.array(meta['ram_mib'])-c['mem']@x
        ssd=np.array(meta['disk_mib'])-c['disk']@x
        assert min(ram.min(),ssd.min())>=-1.e-6
        miss=(x==0)
        no_ram=(ram[None,:]<np.array(c['mem'])[:,None])
        no_disk=(ssd[None,:]<np.array(c['disk'])[:,None])
        binding.append([int((miss&m).sum()) for m in [no_ram&~no_disk,no_disk&~no_ram,no_disk&no_ram]])
        copies.append(int(x.sum()))
        if i:turn.append(t['changes']);opened.append(t["open"])
        prev=x
    l=ledger(meta,r['counts'],r['up'])
    lb=l["chain_lower_ms" if key=="chain" else "lower_ms"]
    assert r['ms']+1.e-7>=lb
    return dict(**r,lower_ms=lb,open_switch=opened,diff=turn,copies=copies,blocked_additions=binding,
                stable=r['max_boundary']<=10000 and r['drain']<=900,
                cpu_demand=sum(r['cpu_work'])/sum(r['cpu_supply']),
                input_frames=[t['input_hash'] for t in frames])

def summary(A):
    n=sum(x['N'] for x in A)
    if not n:return {}
    total=lambda k:sum(x[k] for x in A)
    latency=lambda k:1000*total(k)/n
    return dict(n=n,systems=len(A),mean=latency("area"),
        lower=sum(x["lower_ms"]*x['N'] for x in A)/n,
        components={k:latency(k) for k in ('up','wire','compute','io','boot','admission','memwait_in_compute')},
        per_business_ms=(np.sum([x["business_area"] for x in A],0)*1000/np.sum([x["counts"] for x in A],0)).tolist(),
        per_business_count=np.sum([x["counts"] for x in A],0).tolist(),
        peak=max(x["max_boundary"] for x in A),longest=max(x["max"] for x in A),
        worst_p99=max(x['p99'] for x in A),worst_p999=max(x['p999'] for x in A),
        over_one=total('over1s'),delayed=total("delayed"),changes=sum(sum(x['diff']) for x in A),
        installs=total('install'),cache=total('cache'),evicted=total('evicted'),preparation_MB=total('pre_MB'),
        blocked_additions=np.sum([np.sum(x["blocked_additions"],0) for x in A],0).tolist(),
        demand=sum(sum(x['cpu_work']) for x in A)/sum(sum(x['cpu_supply']) for x in A),
        time=total("wall"),stable=sum(x['stable'] for x in A))

def comparison(rows,k,j):
    if len(rows)<1:return None
    a,b,n=np.array([[r[k]['area'],r[j]['area'],r[j]['N']] for r in rows]).T
    assert (n>0).all()
    sel=np.random.default_rng(197795).integers(0,len(n),size=(20000,len(n)))
    diff=1000*(a-b)
    conf=lambda v: np.percentile(v,[2.5,97.5]).tolist()
    return dict(pairs=len(n),win=int((a>b).sum()),gain_ms=diff.sum()/n.sum(),
                relative=1-b.sum()/a.sum(),ci_ms=conf(diff[sel].sum(1)/n[sel].sum(1)),
                ci_rel=conf(1-b[sel].sum(1)/a[sel].sum(1)))
def audit(path,seeds,arms,tag):
    rows=[]
    for s in seeds:
        meta=read(path/f'{s}.meta')
        row={k:check(path,s,k,meta) for k in arms}
        assert len({(r['N'],r['src_hash'],r['up_hash'],r['up'],tuple(r['input_frames'])) for r in row.values()})==1
        rows.append(row)
    reduced=[r for r in rows if all(t["stable"] for t in r.values())]
    out={}
    for label,group in [('all',rows),('common',reduced)]:
        out[label]={k:summary([r[k] for r in group]) for k in arms}
        out[label]['joint_vs']={k:comparison(group,k,'joint') for k in arms if k!='joint'}
    out["pairwise_stable"]={k:comparison([r for r in rows if r[k]['stable'] and r['joint']['stable']],k,'joint') for k in arms if k!='joint'}
    out['per_system']=[{k:{a:v[a] for a in ['seed','N','ms','lower_ms','p95','p99','p999','max','max_boundary','drain','delayed','copies','open_switch','diff','stable','wall','src_hash','up_hash']} for k,v in r.items()} for r in rows]
    out['worst_error']={k:max(v[k] for r in rows for v in r.values()) for k in ('gap','work_err','time_err','area_err','cpu_balance')}
    save(path/(tag+'.json'),out)
    for name in ('all','common'):
        print(name,{k:round(out[name][k].get('mean',0),3) for k in arms})
    print(out['pairwise_stable'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("group",choices=["panel","long","checks","test"])
    opt=p.parse_args()
    root=ROOT/opt.folder
    if opt.group=='checks':
        assert all(v==read(root/'197121_repeat.json')[k] for k,v in read(root/'197121_joint.json').items() if k!='wall')
        audit(root,[197121],['joint','repeat','cold'],'check_report')
    else:
        a=['chain','price','joint','hold']
        if opt.group=='test':audit(root,[197001],a[:3],'test_report')
        elif opt.group=='long':audit(root,[197120],a,'long_report')
        else:audit(root,range(197100,197108),a,'main_report')
