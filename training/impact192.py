"""Matched one-update effects on real successor episodes. No optimisation or model output."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from simulation.catalog192 import provision, draw, key
from simulation.world192 import OUT, STEP, World
from training.agent192 import sample
from training.learn192 import rollout, vector, learn_response
from training.management192 import config
from training.run192 import start, write
from training.validate192 import get
from research.REBUILD192.cost_direction import decompose

SOURCE={'h3_duration':(1409,1535),'h5_exposure':(385,511)}
ARGS=SimpleNamespace(seed=192941,steps=12,factor=False)
MODES=('actual','before','other','both')


def worlds(u):
    for pair in range(2):
        ix=key('fit',ARGS.seed,('estate',u,pair))
        s=provision(draw('fit',ix))
        stream=s.exogenous(STEP*ARGS.steps)
        for arm in (0,1):
            yield s,stream,arm


def reproduce(path,u,actor,f,r,case):
    s,tape,arm=case
    e=rollout(s,tape,actor,f,r,u,arm,ARGS)
    file=path/f'e{u:05d}_{s.index}_{arm}.npz'
    with np.load(file,allow_pickle=False) as z:
        if set(z.files)!=set(e.tape):
            raise ValueError('missing evidence')
        for k in e.tape:
            np.testing.assert_array_equal(z[k],e.tape[k],err_msg=f'{file.name}/{k}')
    return e


def without_feedback(response,episodes):
    # Closed-form diagnostic on frozen observations, no parameter gradients.
    r=copy.deepcopy(response)
    for ep in episodes:
        n=ep.row['nodes']
        steps=ep.tape['frames'][:,4].reshape(-1,STEP).max(1)
        for peak,measured,y in zip(steps,ep.tape['measured'],ep.tape['exposure'],strict=True):
            if peak<=10000:
                r.fit(measured,y[:len(measured)]/7200,n)
    r.refresh()
    return r


def geometry(x,y):
    return dict(norm=float(x.norm()),reference=float(y.norm()),
        cosine=float(torch.dot(x,y)/(x.norm()*y.norm()+1.e-30)),distance=float((x-y).norm()))


def parameters(path,u,pool):
    old,fore,resp,_,old_sha=get(path.name,u-1,'base',snapshot=True)
    new,network,table,_,new_sha=get(path.name,u,'base',snapshot=True)
    old=old.net
    new=new.net
    # validate192 reads a ready-to-use table. To reconstruct new normal
    # equations here the original transformation must also be enabled.
    resp.work=table.work=path.name=='h5_exposure'
    source=list(pool.map(lambda w:reproduce(path,u,old,fore,resp,w),worlds(u)))
    score=decompose(old,source)
    diff=vector(old)-vector(new)
    torch.testing.assert_close(diff,.04*score['actual'],rtol=1.e-9,atol=1.e-13)
    control=copy.deepcopy(old)
    vector_to_parameters(vector(old)-.04*score['other'],control.parameters())
    reference=copy.deepcopy(resp)
    learn_response(reference,source,True)
    np.testing.assert_array_equal(reference.table,table.table)
    drop=without_feedback(resp,source)
    effect=dict(update=u,before_sha=old_sha,after_sha=new_sha,score=score['stats'],
        without_gradient=geometry(.04*score['other'],diff),only_severe=geometry(.04*score['severe'],diff),
        all_table_step=float(np.linalg.norm(table.table-resp.table)),
        severe_table_change=float(np.linalg.norm(drop.table-table.table)))
    return effect,dict(actual=(new,network,table),before=(old,network,table),
                       other=(control,network,table),both=(control,network,drop))


@torch.no_grad()
def trial(out,path,u,variants,case):
    s,stream,arm=case
    ref=reproduce(path,u+1,*variants['actual'],case)
    identity=f'{u}_{s.index}_{arm}'
    values={}
    arrays={}
    # Directly recompute the resource features for "both" on the exact
    # physical states reached by the actual policy, with unchanged masks.
    with World(s,STEP*ARGS.steps,tape=stream,management=config(s,100.)) as w:
        for k,tr in enumerate(ref.traces):
            lp,full=tr.replay(variants['actual'][0])
            np.testing.assert_allclose(lp.numpy(),tr.logp,rtol=0,atol=1.e-7)
            valid=torch.from_numpy(tr.mask)
            log=full[valid]
            for name in MODES[1:]:
                actor,_,table=variants[name]
                other=tr
                if name=='both':
                    other=sample(w,actor,table,ref.rate[k],None,fixed=tr.ids)
                    np.testing.assert_array_equal(other.mask,tr.mask)
                    np.testing.assert_array_equal(other.z.numpy(),tr.z.numpy())
                chosen,probs=other.replay(actor)
                if name=='both':
                    np.testing.assert_allclose(chosen.numpy(),other.logp,rtol=0.,atol=1.e-7)
                d=float((log.exp()*(log-probs[valid])).sum())
                if d < -1.e-8 or not np.isfinite(d):
                    raise ArithmeticError('conditional KL')
                arrays.setdefault(name+'_kl',[]).append(d)
                arrays.setdefault(name+'_score_gap',[]).append(float((lp-chosen).sum()))
            w.advance(tr.x)
        np.testing.assert_array_equal(w.out,ref.tape['frames'])
    for name in MODES:
        e=ref if name=='actual' else rollout(s,stream,*variants[name],None,arm,ARGS)
        r=e.row
        if (r['hash'],r['requests'])!=(ref.row['hash'],ref.row['requests']):
            raise ArithmeticError('external')
        diff=(e.tape['x']!=ref.tape['x']).sum((1,2))
        values[name]=dict(**r,differ=diff,kl=arrays.get(name+'_kl',[0.]*ARGS.steps))
        for k,v in e.tape.items():
            arrays[name+'_'+k]=v
    np.savez_compressed(out/(identity+'.npz'),**arrays)
    return values


def summary(rows):
    trials=[e for row in rows for e in row['trials']]
    report={}
    for name in MODES:
        x=[e[name] for e in trials]
        n=sum(a['requests'] for a in x)
        gap=np.array([sum(e['actual']['total']-e[name]['total'] for e in row['trials']) for row in rows])
        j=int(np.abs(gap).argmax())
        left=n-sum(e[name]['requests'] for e in rows[j]['trials'])
        report[name]=dict(requests=n,delay=sum(a['total'] for a in x)/n,
            median=np.median([a['delay'] for a in x]),over=sum(a['backlog']>10000 for a in x),
            kl=np.mean([a['kl'] for a in x]),first_kl=np.mean([a['kl'][0] for a in x]),
            first_changed=sum(int(a['differ'][0]>0) for a in x),
            changed=sum(int((a['differ']>0).sum()) for a in x),bits=np.mean([a['differ'] for a in x]),
            actual_minus_s=gap.sum()/n,wins_for_actual=int((gap<0).sum()),ties=int((gap==0).sum()),
            most_influential=rows[j]['update'],without_it_s=np.delete(gap,j).sum()/left if left else None)
    return dict(physical_batches=len(rows),successor_episodes=len(trials),groups=report)


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--source',choices=SOURCE,required=True)
    cli.add_argument('--workers',type=int,default=2)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path=OUT/args.source
    start_u,finish=SOURCE[args.source]
    from research.REBUILD192.field_audit import source_proof
    proof=source_proof(*[json.loads((OUT/src/'run.json').read_bytes()) for src in ('h5_exposure','h3_duration')])
    with (path/'updates.jsonl').open('rb') as f:
        lines=[f.readline() for _ in range(finish+1)]
    if not all(line.endswith(b'\n') and json.loads(line)['update']==i for i,line in enumerate(lines,1)):
        raise ValueError('need completed successors')
    picks=[i for i in range(start_u,finish+1)
           if any(any(p['severe']) for p in json.loads(lines[i-1])['pair'])]
    out=start(args)
    write(out/'design.json',dict(first=start_u,last=finish,included=picks,proof=proof,
          sha=hashlib.sha256(b''.join(lines)).hexdigest(),
          decomposition=hashlib.sha256((Path(__file__).parents[1]/
                                   'research/REBUILD192/cost_direction.py').read_bytes()).hexdigest()))
    t=time.perf_counter()
    cases=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in picks:
            effect,variants=parameters(path,u,pool)
            effect['trials']=list(pool.map(lambda w:trial(out,path,u,variants,w),worlds(u+1)))
            write(out/f'{u}.json',effect)
            cases.append(effect)
            print(u,len(cases),len(picks),round(time.perf_counter()-t,1),flush=True)
    write(out/'summary.json',dict(seconds=time.perf_counter()-t,**summary(cases)))
