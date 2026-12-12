"""Recompute factual net values and separately audit offline surrogate calculations."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from .design import STATIC,ARMS,dp,legal,switch_cost,holding_cost

ROOT=Path('runs/results')/Path(__file__).parent.name
def readlines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def decode(code):
    return np.unpackbits(np.frombuffer(bytes.fromhex(code),dtype=np.uint8)).reshape(28,32).astype(bool)


def write(path,rows):
    with path.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def col(rows,k):
    return np.array([r[k] for r in rows])


def summarize(rows):
    n=len(rows)
    arrivals=sum(x['arrived'] for x in rows)
    complete=sum(x['completed'] for x in rows)
    q=np.vstack([x['queues_300s'] for x in rows])
    change=col(rows,'added')+col(rows,'removed')>0
    return dict(gs=n,requests=arrivals,timeouts=arrivals-complete,
        reward=math.fsum(col(rows,'reward_raw')),
        penalized_ms=math.fsum(x['arrived']*x['e2e_penalized_ms'] for x in rows)/arrivals,
        completed_ms=1000*math.fsum(col(rows,'completed_sum_s'))/complete if complete else None,
        holding=math.fsum(col(rows,'holding')),switch=math.fsum(col(rows,'switching')),
        total_fee=math.fsum(x['holding']+x['switching'] for x in rows),
        changes=int(change.sum()),commands=int(sum(x['action']=='REDEPLOY' for x in rows)),
        replicas=float(col(rows,'replicas').mean()),added=int(col(rows,'added').sum()),
        removed=int(col(rows,'removed').sum()),moved=int(col(rows,'moved').sum()),
        worst_reward=float(col(rows,'reward_raw').min()),max_timeout=int(col(rows,'timed_out').max()),
        cpu_jobs=float(q[:,0].mean()),wired_jobs=float(q[:,1].mean()),wireless_jobs=float(q[:,2].mean()),
        cpu_work_peak=float(q[:,3].max()),wired_work_peak=float(q[:,4].max()),
        last_active=rows[-1]['active'],events=rows[-1]['events'],
        max_conservation=max(r['physics']['conservation_error'] for r in rows),
        max_capacity=max(r['physics']['capacity_error'] for r in rows))


def audit(root,seed):
    folder=root/str(seed)
    finish=json.loads((folder/'done.json').read_text())
    identity=json.loads((folder/'identity.json').read_text())
    assert identity['key']==seed+908 and identity['model']==seed
    inputs=readlines(folder/'input.jsonl')
    assert len(inputs)==168 and sum(x['arrivals'] for x in inputs)==finish['requests']
    assert len({(x['sha'],x['arrivals']) for x in finish['tail'].values()})==1
    histories={k:readlines(folder/(k+'.jsonl')) for k in ARMS}
    summaries={}
    for k,rows in histories.items():
        assert len(rows)==168
        tail=finish['tail'][k]
        assert tail['clock']==168*7200+1.50001 and tail['physics']['code']==0
        old=None
        active=0
        events=0
        for i,(u,x) in enumerate(zip(inputs,rows,strict=True)):
            assert x['gs']==u['gs']==i and x['clock']==(i+1)*7200
            assert x['arrived']==u['arrivals']==x['arrivals']==x['timed_out']+x['completed']
            assert u['sha']==x['sha'] and x['active_start']==active and x['events']>events
            active=x['active']
            events=x['events']
            assert x['physics']['code']==0 and max(x['physics']['capacity_error'],x['physics']['conservation_error'])<1e-5
            assert len(x['queues_300s'])==24 and np.isfinite(x['queues_300s']).all()
            mat=decode(x['layout'])
            assert legal(mat) and mat.sum()==x['replicas']
            if i==0:
                old=mat
                assert x['action']=='BOOTSTRAP'
            elif x['action']=='KEEP':
                assert np.array_equal(old,mat)
            else:
                assert x['action']=='REDEPLOY'
            if k in STATIC:
                assert identity['static'][k]==x['layout']
            if k=='learned' and i:
                assert (x['action']=='REDEPLOY')==bool(np.argmax(x['info']['q']))
            if k=='current' and i:
                assert (x['action']=='REDEPLOY')==(x['info']['install']<x['info']['stay'])
            if k in ('learned','current') and x['action']=='REDEPLOY':
                assert x['layout']==x['info']['candidate']
            assert x['added']==(mat&~old).sum() and x['removed']==(old&~mat).sum()
            assert x['holding']==holding_cost(mat) and x['switching']==switch_cost(old,mat)
            ms=1000*(x['completed_sum_s']+x['timed_out']*11.5)/x['arrived']
            assert abs(ms-x['e2e_penalized_ms'])<1e-5
            assert abs(x['reward_raw']+x['e2e_penalized_ms']*.01+x['holding']+x['switching'])<1e-10
            old=mat
        summaries[k]=dict(seed=seed,arm=k,**summarize(rows))
    def matrix(names):
        return np.stack([col(histories[k],'reward_raw') for k in names],axis=1)
    def layouts(names):
        return [decode(identity['static'][k]) for k in names]
    small,mid,big,cpu=layouts(['g8','g12','g16','cpu12'])
    assert np.all(small<=mid) and np.all(mid<=big)
    assert np.all(mid.sum(1)==cpu.sum(1)) and not np.array_equal(mid,cpu)
    fixed=matrix(STATIC)
    size=layouts(STATIC)
    names=[x['info']['reference'] for x in histories['offline']]
    assert len(finish['plans'])==14
    for idx,block in enumerate(finish['plans']):
        a=idx*12
        prev=None if not a else STATIC.index(names[a-1])
        path,v=dp(fixed[a:a+12],size,prev)
        assert block['start']==a and path==block['path'] and abs(v-block['estimate'])<1e-10
        assert [STATIC[j] for j in path]==names[a:a+12]
    discrepancies=[]
    for i,k in enumerate(names):
        z=histories['offline'][i]
        assert z['layout']==identity['static'][k]
        discrepancies.append(z['reward_raw']-histories[k][i]['reward_raw']+z['switching'])
    top=max(STATIC,key=lambda a:summaries[a]['reward'])
    best=histories[top]
    by_period=fixed.argmax(1)
    rates=col(inputs,'expected')/7200.
    daily=[]
    for k,v in summaries.items():
        delta=col(histories[k],'reward_raw')-col(best,'reward_raw')
        v.update(best_static=top,net_vs_best=float(delta.sum()),positive_days=int((delta.reshape(14,12).sum(1)>1e-10).sum()))
    diagnostics=dict(best=top,wall=finish['wall'],model=seed,external=identity['key'],
        rate_range=[float(rates.min()),float(rates.max())],
        regime_changes=int(np.count_nonzero(np.diff(col(inputs,'regime')))),
        hot_region_changes=int(np.count_nonzero(np.diff(col(inputs,'region')))),
        hot_service_changes=int(np.count_nonzero(np.diff(col(inputs,'service')))),
        winner_counts={k:int((by_period==j).sum()) for j,k in enumerate(STATIC)},
        static_free_selection_gain=float(fixed.max(1).sum()-summaries[top]['reward']),
        actual_minus_block_proxy=float(sum(discrepancies)),max_abs_error=float(max(map(abs,discrepancies))),
        proxy={})
    for key,group in [('all',STATIC),('size',['g8','g12','g16']),('position',['cpu12','g12'])]:
        u=matrix(group)
        path,total=dp(u,layouts(group))
        diagnostics['proxy'][key]=dict(proxy_minus_own_best=float(total-u.sum(0).max()),
            proxy_minus_best_static=float(total-summaries[top]['reward']),
            changes=int(np.count_nonzero(np.diff(path))),path=[group[j] for j in path])
    for j in range(14):
        sl=slice(j*12,j*12+12)
        daily.append(dict(seed=seed,day=j+1,expected_rate=rates[sl].mean(),
            winner=STATIC[fixed[sl].sum(0).argmax()],
            **{k:col(histories[k],'reward_raw')[sl].sum() for k in ARMS}))
    switches=[]
    switches_at=[i for i in range(1,len(names)) if names[i]!=names[i-1]]
    for i,stop in zip(switches_at,switches_at[1:]+[168]):
        old,new=names[i-1],names[i]
        run=histories['offline'][i:stop]
        advantage=col(run,'reward_raw')-col(histories[old][i:stop],'reward_raw')
        cumulative=advantage.cumsum()
        hit=np.flatnonzero(cumulative>0)
        switches.append(dict(seed=seed,gs=i,old=old,new=new,held=stop-i,
            fee=run[0]['switching'],net_vs_old_static=cumulative[-1],
            first_positive=int(hit[0]+1) if len(hit) else None,
            added=run[0]['added'],removed=run[0]['removed'],moved=run[0]['moved']))
    return list(summaries.values()),diagnostics,daily,switches


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if not __debug__:
        p.error('Enable assertions')
    results=[audit(args.root,s) for s in (13,14)]
    for batch,details,_,sw in results:
        print({k:v for k,v in details.items() if k!='proxy'},len(sw))
        for row in batch:
            print(row['seed'],row['arm'],*(round(row[k],5) for k in ('reward','net_vs_best','penalized_ms','completed_ms','holding','switch','changes','timeouts','positive_days')))
        for k,v in details['proxy'].items():
            print(k,{kk:vv for kk,vv in v.items() if kk!='path'})
    if args.save:
        for name,i in [('summary',0),('daily',2),('switches',3)]:
            rows=[r for result in results for r in result[i]]
            if rows:
                write(args.root/(name+'.csv'),rows)
        with (args.root/'diagnostics.json').open('x') as f:
            json.dump([r[1] for r in results],f,allow_nan=False,indent=2)
