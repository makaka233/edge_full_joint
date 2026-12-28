"""Read-only audit of raw training and evaluation data. Only derived summaries are written."""
import argparse
from pathlib import Path
import hashlib
import itertools
import json
import os

import numpy as np

ROOT=Path('runs/results/REBUILD179')
ORDER='P1 S1 G1 L1 P2 S2 G2 L2 P3 S3'.split()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def lines(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x]


def write(p, v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,p)


def check(q,msg):
    if not q:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_x(x,nodes,stages):
    check(x.shape[-2:]==(22,32) and np.isin(x,[0,1]).all() and x.any(axis=-1).all(),'coverage')
    usage=x.swapaxes(-2,-1)@stages[...,6:8]
    check(np.all(usage<=nodes[...,1:3]),'capacity')


def train_stats(rows):
    s=lambda k:sum(r[k] for r in rows)
    mean=lambda k:s(k)/len(rows)
    n=s('scored')
    a=s('arrivals')
    result={k:s(k)for k in ('scored','extra','full_history','free_decisions','arrivals',
                   'pending_10k','forced','rejected','credit_updates','seconds',
                   'learn','collection')}
    result.update({k:s(k)/a for k in ('request_s','cpu_s','wire_s','access_s','tail_s')})
    result.update({k:mean(k)for k in ('kl','displacement','descent_cosine','baseline_abs',
                                'target_abs','residual_abs','norm','global_norm','attempts')})
    result.update(peak=max(r['pending_peak']for r in rows), batches=len(rows),
        replay=max(r['replay']for r in rows),seconds=s('seconds'), temp=rows[-1]['temperature'],
        mean_k=sum(r['mean_k']*r['scored'] for r in rows)/n,
        conservation_max=max(r['conservation_max']for r in rows),
        warm=sum(bool(r['block']['stream']) for r in rows),
        existing=sum(r['start_metrics']['pending'] for r in rows)*4,
        copies=np.average([r['copies'] for r in rows],axis=0,
                    weights=[r['scored'] for r in rows]).tolist())
    return result


def training(k,verify=False):
    folder=ROOT/k
    last=read(folder/'latest.json')['step']
    meta=read(folder/'run.json')
    result=dict(version=meta['commit'],seed=meta['key']['seed'],step=last,
                checksum=sha(folder/'run.json'),start=meta['start'])
    rows=lines(folder/'updates.jsonl')[:last]
    check(len(rows)==last,k)
    result['all']=train_stats(rows)
    result['groups']=[train_stats(rows[i:i+16]) for i in range(0,last,16)]
    for name,condition in [('cold',lambda q:q['block']['stream']==0),
                            ('stream',lambda q:q['block']['stream']!=0),
                            ('nine',lambda q:q['block']['h']==9)]:
        r=[q for q in rows if condition(q)]
        if r:result[name]=train_stats(r)
    if not verify:
        return result
    check(last==96 and read(folder/'stop.json')['complete'],k)
    for path,expected in meta['key']['source'].items():
        check(sha(path)==expected,'source mismatch '+path)
    check((result['all']['scored'],result['all']['extra'],result['all']['full_history'],
           result['all']['warm'])==(1440,75,1188,80),k)
    fin=0
    placements=[]
    for i,row in enumerate(rows,1):
        block=row['block']
        n=row['scored']
        check(row['step']==i and meta['plan'][i-1]==block and n==4*block['h'],k)
        check(row['replay']<=1e-7 and row['kl']<=row['kl_limit'] and
              row['descent_dot']>=0 and row['fisher_direction_dot']<=0,k)
        check((folder/row['checkpoint']).is_file(),k)
        check(row['credit_updates']==(4 if k[0] in 'PS' else 0),k)
        if row['extra']:
            for file in (f'state_{i:04}.bin',f'state_{i:04}.bin.demand',f'memory_{i:04}.npz'):
                check((folder/file).is_file(),k+' '+file)
        with np.load(folder/row['trace']) as data:
            x=data['action_x']
            check_x(x,data['s_nodes'],data['s_stages'])
            f=data['fingerprint'][:,0].reshape(4,-1)
            check((f==f[:1]).all(),k+' external')
            d=data['y_dwell']
            np.testing.assert_allclose(d.sum(),row['request_s'],rtol=3e-8,atol=1e-4)
            check(data['y_pending'].reshape(4,-1)[:,-1].sum()==0,k+' settle')
            check(data['y_done'].sum()==4 and data['y_done'].reshape(4,-1)[:,-1].all(),k+' done')
            check(np.isfinite(data['action_logp']).all() and np.isfinite(data['action_logz']).all(),k)
            actions=data['action_actions']
            index=0
            for length,mat in zip(data['length'],x):
                path=actions[index:index+length]
                check(path[-1]==704 and np.array_equal(np.bincount(path[:-1],minlength=704),
                                                       mat.ravel()),k+' recorded path')
                index+=length
            check(index==len(actions),k)
            placements.extend(x)
            fin+=n
    result['verified']=fin
    result['unique_matrices']=len(set(t.tobytes()for t in placements))
    result['end_hash']=sha(folder/'step_0096.pt')
    result['end']=read(folder/'stop.json')['time']
    return result


def matched(k,rows):
    a,b=ROOT/('P'+k),ROOT/('S'+k)
    details=[]
    for n in range(1,rows+1):
        p=f'episode_{n:04}.npz'
        with np.load(a/p) as x,np.load(b/p) as y:
            check(np.array_equal(x['fingerprint'][:,0],y['fingerprint'][:,0]),p+' external')
            q,r=x['action_x'],y['action_x']
            h=(q!=r).sum((1,2))
            details.append(dict(step=n,identical=int((h==0).sum()),n=len(q),
             equal_k_by_stage=int((q.sum(2)==r.sum(2)).all(1).sum()),mean_h=float(h.mean()),
             z_rms=float(np.sqrt(np.mean((x['action_z']-y['action_z'])**2)))))
    return dict(details=details,first_changed=next((d['step'] for d in details if d['mean_h']),None),
                equal=sum(d['identical'] for d in details),n=sum(d['n']for d in details))


def compare(rows):
    comparisons={}
    for left,right,count in [('P','S',3),('S','G',2),('P','L',2),('P','178003',3)]:
        pairs=[]
        for n in range(1,count+1):
            a,b=left+str(n),right if right=='178003' else right+str(n)
            if a not in rows or b not in rows: continue
            x,y=rows[a],rows[b]
            delta=(x['total']['mean_s']-y['total']['mean_s'])*1000
            pairs.append(dict(left=a,right=b,delta_ms=delta,per_scene_ms=[
                (u['mean_s']-v['mean_s'])*1000 for u,v in zip(x['cases'],y['cases'])],
                severe_delta=x['total']['pending_10k']-y['total']['pending_10k']))
        if pairs:
            trials=[q['delta_ms'] for q in pairs]
            m=len(trials)
            p=sum(abs(np.dot(v,trials))>=abs(sum(trials))-1e-10
                  for v in itertools.product((-1,1),repeat=m))/(2**m)
            comparisons[left+'-'+right]=dict(pairs=pairs,mean_ms=sum(trials)/m,
                                                   two_sided_sign_flip=p)
    return comparisons


def evaluate(panel,sources):
    references={}
    rows={}
    for k in sources:
        folder=ROOT/(panel+'_'+k)
        summary=read(folder/'summary.json')
        key=read(folder/'run.json')['key']
        check(summary['complete'] and key['source']==k and key['panel']==panel,k)
        for step in key['steps']:
            total=summary['aggregate'][str(step)]
            cases=[]
            switches=[]
            costs=[]
            matrices=[]
            for seed,scenario,n in key['cases']:
                row=read(folder/f'case_{step:04}_{seed}.json')
                check(row['arrived']==row['completed']==row['count']==sum(row['histogram'].values()),k)
                steps=lines(folder/row['log'])
                check(len(steps)==n and steps[-1]['pending']==0,k)
                inputs=[(r['arrived'],r['input_hash'],r['draw']) for r in steps]
                check(references.setdefault(seed,inputs)==inputs,k+' unmatched stream')
                cases.append({a:b for a,b in row.items() if a!='histogram'})
                prev=None
                for t in steps:
                    with np.load(folder/t['trace']) as data:
                        x=data['x']
                        check_x(x,data['nodes'],data['stages'])
                        if prev is not None:switches.append(int((x!=prev).sum()))
                        matrices.append(x)
                        prev=x
                    costs.append(t['boundary_pending'])
            check(total['completed']==total['arrived']==sum(c['arrived']for c in cases),k)
            np.testing.assert_allclose(total['request_s'],sum(total[a]for a in ('cpu_s','wire_s','access_s')),
                                       rtol=3e-8,atol=1e-4)
            check(total['peak']==max(costs) and total['pending_10k']==sum(c>10000 for c in costs),k)
            rows[k if panel in ('main','ood') else k+'_'+str(step)]=dict(
                total=total,cases=cases,unique=len(set(m.tobytes() for m in matrices)),
                mean_changed=float(np.mean(switches)),copies=np.mean(matrices,axis=0).sum(1).tolist(),
                panel_seconds=summary['seconds'])
    return dict(results=rows,paired=compare(rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('live','training','evaluation','all'))
    args=parser.parse_args()
    d={}
    if args.stage!='evaluation':
        for k in ORDER:
            if args.stage=='live' and (not (ROOT/k/'latest.json').is_file() or
                                       not read(ROOT/k/'latest.json')['step']):continue
            a=training(k,args.stage!='live')
            d[k]=a
            print(k,a['step'],[tuple(round(group[i],4) for i in ('request_s','pending_10k','mean_k'))
                               for group in a['groups']],flush=True)
        paired={}
        for n in '123':
            if 'P'+n in d and 'S'+n in d:
                paired[n]=matched(n,min(d['P'+n]['step'],d['S'+n]['step']))
                print('paired',n,paired[n]['first_changed'],paired[n]['equal'],paired[n]['n'])
        write(ROOT/('audit_'+('live' if args.stage=='live' else 'training')+'.json'),dict(runs=d,paired=paired))
    if args.stage in ('all','evaluation'):
        for kind,src in [('main',ORDER+['178003']),('ood','P1 S1 P2 S2 L1 L2'.split()),
                         ('dev','P1 P2 P3'.split()),('sameT','P1 P2 P3'.split())]:
            result=evaluate(kind,src)
            for k,v in result['results'].items():
                r=v['total']
                print(kind,k,round(1000*r['mean_s'],4),r['peak'],r['pending_10k'],flush=True)
            write(ROOT/('audit_'+kind+'.json'),result)


if __name__=='__main__':
    main()
