"""Frozen post-training panels. Complete physical settlement, no search or ranking."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from time import monotonic

import numpy as np
import torch

from agents.policy179 import Policy
from training.flow179 import ROOT, World, quantiles
from training.run179 import clock, destination, digest, prev_phys, read, rng, write

PANELS = dict(main=[(i,'base',168) for i in (179911,179912,179913)],
              ood=[(179921,'demand',168),(179922,'resource',168),(179923,'joint',168)],
              dev=[(i,'base',9) for i in (179931,179932,179933)],
              sameT=[(i,'base',9) for i in (179931,179932,179933)])


def checkpoint(source,step):
    if source=='178003':
        if step!=96: raise ValueError('only prespecified reference')
        return ROOT.parent/'REBUILD178'/'F_178003_b'/'step_0096.pt'
    return destination(source)/f'step_{step:04}.pt'


def policy(source,step,uniform=False):
    path=checkpoint(source,step)
    if source=='178003':
        from training.assess178 import _policy
        if digest(path)!='b62bd190f7ae5775da0f0ef7d4be88145601142d73550dfa8db3a12d21b2e465':
            raise ValueError('reference hash mismatch')
        return _policy(path)
    state=torch.load(path,map_location='cpu',weights_only=True)['trial']
    if state['step']!=step: raise ValueError('wrong step')
    a=Policy(simple=state['group']=='L')
    a.load_state_dict(state['net'])
    if uniform:a.temp.fill_(.2)
    return a.eval().requires_grad_(False)


def aggregate(rows):
    counts=Counter()
    for row in rows: counts.update(row['histogram'])
    keys=('arrived','completed','request_s','cpu_s','wire_s','access_s','tail_s',
          'forced','periods','pending_10k','copies','inference_s')
    a={k:sum(row[k] for row in rows) for k in keys}
    if a['arrived']!=a['completed'] or a['completed']!=sum(counts.values()):
        raise RuntimeError('missing requests')
    return dict(**a,**quantiles(counts),mean_s=a['request_s']/a['arrived'],
                mean_k=a['copies']/a['periods'],peak=max(row['peak'] for row in rows),
                active=a['periods']-a['forced'])


def execute(dll,folder,source,step,panel,case):
    seed,scenario,n=case
    tag=f'{step:04}_{seed}'
    finished=folder/f'case_{tag}.json'
    if finished.is_file(): return read(finished)
    actor=policy(source,step,panel=='sameT')
    start=monotonic()
    path=folder/f'trace_{tag}.jsonl'
    rows=[]; prev=None
    with World(dll,seed,n,scenario) as w,path.open('w',encoding='utf8') as log:
        for i in range(n):
            s=w.observe()
            draw=rng(seed,80,i)
            now=monotonic()
            a=actor.draw(s,draw,prev)
            inference=monotonic()-now
            y=w.step(a['x'])
            fp=w.fingerprint()
            d=y['dwell']
            k=int(a['x'].sum())
            tr=f'placement_{tag}_{i:03}.npz'
            np.savez_compressed(folder/tr,x=a['x'],z=a['z'],actions=a['actions'],
                logz=a['logz'],logp=a['logp'],fingerprint=np.asarray(fp,np.uint64),
                dwell=d,od=y['od'],columns=y['columns'],interference=y['interference'],
                boundary_dwell=y['boundary_dwell'],carry=s['carry'],nodes=s['nodes'],
                stages=s['stages'],history=s['history'],valid=s['valid'])
            row=dict(index=i,seed=seed,scenario=scenario,trace=tr,draw=draw,
                input_hash=int(fp[0]),arrived=int(y['arrived']),completed=int(y['completed']),
                pending=int(y['pending']),boundary_pending=int(y['boundary_pending']),
                forced=bool(a.get('forced',a['logp'][-1]==0.)),copies=k,
                stages=a['x'].sum(1).tolist(),request_s=float(y['cost']),
                cpu_s=float(d[:704].sum()),wire_s=float(d[704:2992].sum()),
                access_s=float(d[2992:].sum()),tail_s=float(y['tail']),inference_s=inference,
                duration_s=monotonic()-now)
            log.write(json.dumps(row,allow_nan=False)+'\n')
            log.flush()
            rows.append(row)
            prev=prev_phys(y)
            if (i+1)%24==0:
                print(json.dumps(dict(run=folder.name,seed=seed,period=i+1,
                    mean_s=sum(r['request_s'] for r in rows)/row['arrived'],
                    peak=max(r['boundary_pending'] for r in rows))),flush=True)
        lat=w.latencies()
        metrics=w.metrics()
        if not metrics['done'] or metrics['pending'] or lat['count']!=metrics['arrived']:
            raise RuntimeError('incomplete evaluation')
    totals={k:sum(r[k]for r in rows)for k in ('request_s','cpu_s','wire_s','access_s',
                                               'tail_s','forced','copies','inference_s')}
    np.testing.assert_allclose(totals['request_s'],metrics['delay'],rtol=3e-8,atol=1e-4)
    result=dict(**totals,**lat,source=source,step=step,seed=seed,scenario=scenario,
        periods=n,log=path.name,seconds=monotonic()-start,arrived=metrics['arrived'],
        completed=metrics['completed'],mean_s=totals['request_s']/metrics['arrived'],
        peak=max(r['boundary_pending'] for r in rows),
        pending_10k=sum(r['boundary_pending']>10000 for r in rows))
    write(finished,result)
    return result


def evaluate(args,dll,folder,sha):
    if args.panel not in PANELS or not args.source:raise ValueError('missing evaluation config')
    begin=monotonic()
    key=dict(panel=args.panel,source=args.source,steps=args.steps,dll=digest(dll),
             weights=[digest(checkpoint(args.source,t))for t in args.steps],
             code=digest(__file__),cases=[list(a) for a in PANELS[args.panel]])
    if args.resume:
        if key!=read(folder/'run.json')['key']:raise RuntimeError('incompatible evaluation')
    else:
        folder.mkdir()
        write(folder/'run.json',dict(key=key,commit=sha,start=clock()))
    agg={}
    for step in args.steps:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cases=[pool.submit(execute,dll,folder,args.source,step,args.panel,case)
                   for case in PANELS[args.panel]]
            rows=[f.result()for f in cases]
        agg[str(step)]=aggregate(rows)
        print(json.dumps(dict(source=args.source,step=step,**agg[str(step)])),flush=True)
    write(folder/'summary.json',dict(aggregate=agg,seconds=monotonic()-begin,complete=True,
                                    source=args.source,panel=args.panel))
