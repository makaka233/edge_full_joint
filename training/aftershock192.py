"""Fixed-action-law, isolated one-step H7 influence checks. No trainable state is written."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from research.REBUILD192.paired_runs import require
from research.REBUILD192.severe_step import reconstruct
from simulation.catalog192 import provision, draw, key
from simulation.world192 import OUT, STEP
from training.admission192 import frozen, run
from training.persistlogin192 import SOURCE, digest, ARCHIVE, REVISION
from training.run192 import start, write

TAGS=('old','actual','other','matched')
LIMITS=(48,256,512,1000,1536)


def affected(records):
    require(len(records)==6144,'source size')
    levels={u:[] for u in LIMITS}
    for u in range(1,1537):
        rows=records[4*u-4:4*u]
        for j,row in enumerate(rows):
            expected=key('fit',192941,('estate',u,j//2))
            require((row['update'],row['arm'],row['index'],row['steps'],row['seed'])==
                (u,j%2,expected,12,192941),'wrong source')
        if any(r['backlog']>10000 or r['elapsed_physical']>87300 for r in rows):
            levels[next(i for i in LIMITS if u<=i)].append(u)
    require([len(g) for g in levels.values()]==[26,23,6,5,10],'source strata')
    return levels


def replay(u,rows,model):
    args=SimpleNamespace(seed=192941,steps=12)
    episodes=[]
    for row in rows:
        s=provision(draw('fit',row['index']))
        e=run(s,s.exogenous(STEP*12),*model,u,row['arm'],args)
        for k in ('requests','hash','delay','elapsed_physical','total','decisions','backlog'):
            require(row[k]==e.row[k],'physical replay '+k)
        episodes.append(e)
    return reconstruct(u,model[0],episodes)


def laws(template,cases):
    result={}
    for tag in TAGS:
        params=cases[tag]
        if params is not None:
            result[tag]=deepcopy(template)
            vector_to_parameters(params.clone(),result[tag].parameters())
    return result


def divergences(logs,mask):
    kept={}
    active=torch.from_numpy(mask)
    for key,lp in logs.items():
        require(torch.isfinite(lp[active]).all() and torch.isneginf(lp[~active]).all(),'support')
        np.testing.assert_allclose(lp.logsumexp(1).numpy(),0,atol=1.e-10,rtol=0)
        for dest,new in logs.items():
            if key==dest or dest=='old' or key not in ('old','actual'):
                continue
            value=float((lp[active].exp()*(lp[active]-new[active])).sum())
            require(np.isfinite(value) and value>=-1.e-8,'KL')
            kept[key+'_'+dest]=value
    return kept


@torch.no_grad()
def probe(u,index,actors,physics,out):
    s=provision(draw('audit',index))
    external=s.exogenous(12*STEP)
    args=SimpleNamespace(seed=key('audit',index,'eval'),steps=12)
    old=None
    rows={}
    kl=[]
    for tag,actor in actors.items():
        e=run(s,external,actor,*physics,u-1 if tag=='old' else None,0,args)
        if tag=='old':
            for tr in e.traces:
                logs={k:tr.replay(a)[1] for k,a in actors.items()}
                kl.append(divergences(logs,tr.mask))
                np.testing.assert_allclose(logs[tag][np.arange(len(tr.ids)),tr.ids].numpy(),
                                           tr.logp,atol=1.e-7,rtol=0)
            old=e.tape
        for name in ('history','opening','market','indices','rates'):
            np.testing.assert_array_equal(old[name],e.tape[name])
        row=dict(e.row)
        row['sensor_checkpoint']=u-1
        row['changed_cells']=int(np.count_nonzero(old['x']!=e.tape['x']))
        row['changed_matrices']=int((old['x']!=e.tape['x']).any((1,2)).sum())
        row['stable']=row['backlog']<=10000 and row['elapsed_physical']<=87300
        path=out/f'{u}_{index}_{tag}.npz'
        np.savez_compressed(path,**e.tape)
        row['sha']=digest(path)
        rows[tag]=row
        del e
    require(len({(r['requests'],r['hash']) for r in rows.values()})==1 and len(kl)==12,'inputs')
    return dict(index=index,rows=rows,kl=kl)


def check(u,rows,out):
    old,stamp=frozen(SOURCE,u-1)
    diag=replay(u,rows,old)
    actors=laws(old[0],diag)
    results=[probe(u,19600000+2*u+i,actors,old[1:],out) for i in range(2)]
    detail=dict(u=u,old_sha=stamp,stats=diag['stats'],systems=results)
    write(out/f'{u}.json',detail)
    print('verified',u,'arms',len(actors),flush=True)
    return detail


def stats(savings,counts):
    a,n=np.asarray(savings),np.asarray(counts)
    require(a.shape==n.shape and n.min()>0 and np.isfinite(a).all(),'invalid sample')
    point=float(a.sum()/n.sum())
    result=dict(n=len(n),requests=n.sum(),mean=point,better=int((a>0).sum()),worse=int((a<0).sum()))
    if len(n)>1:
        draw=np.random.default_rng(19299820).integers(len(n),size=(10000,len(n)))
        boot=a[draw].sum(1)/n[draw].sum(1)
        deleted=(a.sum()-a)/(n.sum()-n)
        result.update(ci99=np.quantile(boot,[.005,.995]),deleted=[deleted.min(),deleted.max()])
    return result


def summary(records):
    scores={}
    for tag in ('old','other','matched'):
        good=[d for d in records if tag in d['systems'][0]['rows']]
        if not good:
            continue
        points=[]
        for d in good:
            result=[e['rows'] for e in d['systems']]
            points.append((sum(r[tag]['total']-r['actual']['total'] for r in result),
                  sum(r[tag]['requests'] for r in result),all(r[name]['stable']
                  for r in result for name in ('actual',tag))))
        a,n,stable=map(np.asarray,zip(*points,strict=True))
        scores[tag]=dict(all=stats(a,n),both_systems_stable=stats(a[stable],n[stable])
                         if stable.any() else None)
    outcome={}
    for tag in TAGS:
        rows=[s['rows'][tag] for d in records for s in d['systems'] if tag in s['rows']]
        if not rows:
            continue
        outcome[tag]=dict(systems=len(rows),severe=sum(r['backlog']>10000 for r in rows),
              failed=sum(not r['stable'] for r in rows),changed=sum(r['changed_matrices'] for r in rows),
              seconds=sum(r['total'] for r in rows)/sum(r['requests'] for r in rows))
    values={}
    for d in records:
        for s in d['systems']:
            for row in s['kl']:
                for k,v in row.items():
                    values.setdefault(k,[]).append(v)
    return dict(cases=len(records),actual_savings=scores,outcome=outcome,
        prefix_kl={k:dict(n=len(v),mean=np.mean(v),median=np.median(v),p99=np.quantile(v,.99))
                   for k,v in values.items()})

def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source=OUT/SOURCE
    require(all(digest(source/f)==h for f,h in ARCHIVE.items()),'wrong archive')
    meta=json.loads((source/'run.json').read_bytes())
    rows=[json.loads(f) for f in (source/'episodes.jsonl').read_bytes().splitlines()]
    levels=affected(rows)
    out=start(args)
    now=json.loads((out/'run.json').read_bytes())
    require(meta['revision']==REVISION and now['dll']==meta['dll'] and
            all(now['hashes'].get(k)==v for k,v in meta['hashes'].items())
            and now['hashes']['aftershock192.py']==digest(Path(__file__)),'source hash')
    base=Path('research/REBUILD192')
    write(out/'design.json',dict(source=SOURCE,version=REVISION,hashes=ARCHIVE,strata=levels,
        protocol=digest(base/'SEVERE_STEP.md'),reconstruction=digest(base/'severe_step.py'),
        domain='audit',base=19600000,draws=10000,resample=19299820))
    t=time.perf_counter()
    panel=[]
    for end,units in levels.items():
        group=[check(u,rows[4*u-4:4*u],out) for u in units]
        write(out/f'through_{end}.json',summary(group))
        panel+=group
    write(out/'summary.json',dict(seconds=time.perf_counter()-t,**summary(panel)))
    print('complete',len(panel),flush=True)
