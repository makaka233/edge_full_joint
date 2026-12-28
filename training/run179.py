"""REBUILD179. Continuous physical streams with separately settled on-policy scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone
from time import monotonic

import numpy as np
import torch

from training.flow179 import ROOT, World, engine
from training.learn179 import Trial

ORDER = ('P1', 'S1', 'G1', 'L1', 'P2', 'S2', 'G2', 'L2', 'P3', 'S3')
PREVIOUS = ('od', 'boundary_dwell', 'served', 'feedback', 'interference', 'columns', 'bins')
SOURCES = ('agents/policy179.py', 'agents/credit179.py', 'agents/reach178.py',
           'training/flow179.py', 'training/run179.py', 'training/learn179.py',
           'training/deployment.py', 'training/environment.py',
           'simulation/agentd_env.py','simulation/agentd174_env.py',
           'simulation/agentd175_env.py','research/REBUILD179/PROTOCOL.md')


def clock():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(file, obj):
    tmp = file.with_suffix(file.suffix+'.new')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), 'utf8')
    os.replace(tmp, file)


def read(file):
    return json.loads(file.read_text('utf8'))


def destination(name):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*',name) or name.endswith('.') or (
            ROOT/name).resolve().parent != ROOT.resolve():
        raise ValueError('Invalid run identifier')
    return ROOT/name


def rng(*key):
    return int(np.random.SeedSequence([179,*key]).generate_state(1)[0])


def plan(seed, step):
    """Cold,A..E,cold,A..E. Paths consume 3,3,3,3,3,3,3,9 per eight updates."""
    if not 1 <= step <= 96:
        raise ValueError('Out of schedule')
    unit, offset = divmod(step-1, 8)
    stream = unit % 6
    h = 9 if offset == 7 else 3
    if not stream:
        return dict(h=h, stream=0, start=0, limit=h, scene=rng(seed,0,step), carrier=None)
    start = (unit//6)*30 + 3*offset
    return dict(h=h, stream=stream, start=start, limit=60, scene=rng(seed,1,stream),
                carrier=None if start+h==60 else rng(seed,2,step) % 4)


def prev_phys(y):
    return None if y is None else {k:y[k] for k in PREVIOUS}


def verify_accounting(initial, end, history):
    """Delta of area includes outstanding work at the origin, not its already-lived age."""
    total = math.fsum(r['y']['cost'] for r in history)
    new = end['arrived'] - initial['arrived']
    if (end['pending'] != 0 or end['completed']-initial['completed'] != new+initial['pending']
            or not history[-1]['y']['done']):
        raise RuntimeError('Not naturally settled')
    error = max(abs(total-(end['area']-initial['area'])),
                abs(total-(end['delay']-initial['delay']-initial['age'])))
    if error > max(1e-4, total*3e-8, 64*math.ulp(end['delay'])):
        raise ArithmeticError(f'Wrong cohort charge {error} {initial} {end}')
    return new, error


def rollout(net, dll, seed, step, block, live, prev):
    """All scoring environments end at an absolute decision boundary. No winner selection."""
    t0, h, carrier = block['start'], block['h'], block['carrier']
    records = [[] for _ in range(4)]
    start = live.metrics()
    if start['t'] != t0 or (prev is None) != (t0==0):
        raise RuntimeError('Wrong warm boundary')
    child, carry = None,None
    with ExitStack() as guard:
        envs = [guard.enter_context(live.fork(periods=block['limit'] if i==carrier else t0+h))
                for i in range(4)]
        pool = guard.enter_context(ThreadPoolExecutor(max_workers=5))
        for t in range(h):
            tasks = []
            # Determine the carrier independently of all physical outcomes.
            for lane,(e,history) in enumerate(zip(envs,records)):
                s = e.observe()
                before = history[-1]['y'] if t else prev
                draw = rng(seed,3,step,t,lane//2)
                category = rng(seed,4,step,t,0 if lane<2 else lane)
                sign = 1-2*(lane%2)
                a = net.draw(s,draw,before,sign=sign,categorical_seed=category,cache_physical=True)
                if lane==carrier and t==h-1:
                    child = e.fork()
                    e = envs[lane] = guard.enter_context(e.fork(periods=t0+h))
                    extra = pool.submit(child.step,a['x'])
                tasks.append(pool.submit(e.step,a['x']))
                history.append(dict(s=s,prev=before,action=a,seed=draw,category=category,sign=sign))
            for history,e,f in zip(records,envs,tasks):
                y=f.result()
                y.pop('p3',None)
                history[-1].update(y=y,fp=e.fingerprint())
            if len({(int(tr[-1]['fp'][0]),int(tr[-1]['y']['arrived'])) for tr in records})!=1:
                raise RuntimeError('different scored arrivals')
            if t==h-1 and child is not None:
                ordinary=extra.result()
                carry=prev_phys(ordinary)
                scored=records[carrier][-1]['y']
                if ordinary['done'] or ordinary['boundary_pending'] != scored['boundary_pending']:
                    raise RuntimeError('carrier crossed its own terminal boundary')
                for key in ('od','boundary_dwell','served','interference','columns','bins'):
                    np.testing.assert_allclose(ordinary[key],scored[key],rtol=2e-8,atol=1e-5)
                if int(child.fingerprint()[0]) != int(records[carrier][-1]['fp'][0]):
                    raise RuntimeError('different continuation input')
        checks = [verify_accounting(start,e.metrics(),tr) for e,tr in zip(envs,records)]
    return records,child,carry,dict(start_metrics=start,arrivals=sum(a for a,_ in checks),
        conservation_max=max(b for _,b in checks),extra=int(child is not None))


def archive(path, tracks):
    flat = sum(tracks,[])
    data = dict(fingerprint=np.asarray([r['fp'] for r in flat],np.uint64),
        length=np.asarray([len(r['action']['actions']) for r in flat]),
        s_routes=flat[0]['s']['routes'].astype(np.uint8))
    for attr in ('category','seed','sign'):
        data[attr] = np.array([r[attr] for r in flat])
    for kind in ('s','action','y'):
        for key in flat[0][kind]:
            if key in ('routes','p3'): continue
            if kind=='action' and key not in ('x','actions','z','logz','logp','entropy','forced','choices'): continue
            seq=[r[kind][key] for r in flat]
            a = np.concatenate(seq) if kind=='action' and key in (
                'actions','logp','entropy','choices') else np.stack(seq)
            if a.dtype==object: raise TypeError(key)
            data[kind+'_'+key] = a
    if flat[0]['prev'] is not None:
        for k in PREVIOUS: data['initial_'+k]=flat[0]['prev'][k]
    tmp=path.with_suffix('.incomplete')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**data)
    os.replace(tmp,path)
    dwell=data['y_dwell']
    pending=data['y_boundary_pending']
    def sums(i,j):return float(dwell[:,i:j].sum())
    return dict(trace=path.name,scored=len(flat),request_s=float(dwell.sum()),
                cpu_s=sums(0,704),wire_s=sums(704,2992),access_s=sums(2992,3024),
                tail_s=float(data['y_tail'].sum()),pending_peak=int(pending.max()),
                pending_10k=int((pending>10000).sum()),forced=int(data['action_forced'].sum()),
                copies=data['action_x'].sum(2).mean(0).tolist(),
                mean_k=float(data['action_x'].sum((1,2)).mean()),
                full_history=int(data['s_valid'].all(1).sum()))


def read_tracks(path):
    with np.load(path,allow_pickle=False) as ar:
        q={k:ar[k] for k in ar.files}
    h=len(q['length'])//4
    offsets=np.r_[0,np.cumsum(q['length'])]
    out=[[] for _ in range(4)]
    for n in range(4*h):
        row=dict(seed=int(q['seed'][n]),sign=int(q['sign'][n]),category=int(q['category'][n]),
                 fp=q['fingerprint'][n],s=dict(routes=q['s_routes']),y={},action={})
        for name,a in q.items():
            kind,_,k=name.partition('_')
            if kind not in ('s','action','y') or k=='routes': continue
            row[kind][k]=a[offsets[n]:offsets[n+1]] if kind=='action' and k in (
                'actions','logp','entropy','choices') else a[n]
        hist=out[n//h]
        row['prev']=hist[-1]['y'] if hist else (
            {k:q['initial_'+k] for k in PREVIOUS} if 'initial_od' in q else None)
        hist.append(row)
    return out

def open_origin(dll,folder,block,links):
    chain=str(block['stream'])
    if block['start']==0:
        if chain in links: raise RuntimeError('Unexpected live chain')
        return World(dll,block['scene'],block['limit']),None
    link=links[chain]
    world=World.load(dll,folder/link['state'])
    with np.load(folder/link['prev'],allow_pickle=False) as f:
        prev={k:f[k] for k in PREVIOUS}
    return world,prev


def persist(child,prev,folder,streams,block,step):
    links=streams.copy()
    chain=str(block['stream'])
    if child is None:
        links.pop(chain,None)
    else:
        with child:
            path=folder/f'state_{step:04}.bin'
            child.save(path)
            side=folder/f'memory_{step:04}.npz'
            np.savez_compressed(side,**prev)
            links[chain]=dict(state=path.name,prev=side.name)
    return links


def checkpoint(trial,folder,streams,elapsed):
    path=folder/f'step_{trial.step:04d}.pt'
    tmp=path.with_suffix('.new')
    torch.save(dict(trial=trial.state_dict(),streams=streams,elapsed=elapsed,
                    torch_rng=torch.get_rng_state()),tmp)
    os.replace(tmp,path)
    return path.name


def restore(trial,folder,name):
    state=torch.load(folder/name, map_location='cpu',weights_only=False)
    trial.load_state_dict(state['trial'])
    torch.set_rng_state(state['torch_rng'])
    return state['streams']


def logrow(folder,row):
    write(folder/f"row_{row['step']:04}.json",row)
    with (folder/'updates.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')
    # Commit marker last: uncommitted outputs are never used for resume.
    write(folder/'latest.json',row)
    print(json.dumps({k:row[k] for k in ('step','group','block_s','pending_peak','forced',
          'mean_k','replay','kl','temperature','rejected','seconds','elapsed') if k in row}),
          flush=True)


def run_step(trial,dll,folder,streams,seed,group,elapsed,block,sha):
    start=monotonic()
    step=trial.step+1
    w,prev=open_origin(dll,folder,block,streams)
    with w:
        tr,carry,carry_y,measure=rollout(trial.net,dll,seed,step,block,w,prev)
    collect=monotonic()
    streams=persist(carry,carry_y,folder,streams,block,step)
    diag=trial.learn(tr)
    if trial.step!=step or not math.isfinite(diag['replay']) or diag['replay']>1e-7:
        raise RuntimeError('Step or replay check failed')
    if not all(torch.isfinite(p).all() for p in trial.net.parameters()):
        raise ArithmeticError('nonfinite actor')
    learned=monotonic()
    row=archive(folder/f'episode_{step:04}.npz',tr)
    row.update(diag)
    row.update(measure)
    row.update(step=step,group=group,seed=seed,block=block,utc=clock(),version=sha,
        block_s=row['request_s']/row['arrivals'],collection=collect-start,learn=learned-collect)
    row['checkpoint']=checkpoint(trial,folder,streams,elapsed+monotonic()-start)
    row.update(seconds=monotonic()-start,elapsed=elapsed+monotonic()-start)
    logrow(folder,row)
    return streams,row


def same(x,y,where='state'):
    if isinstance(x,dict):
        if x.keys()!=y.keys(): raise AssertionError(where)
        for k in x: same(x[k],y[k],where+'/'+str(k))
    elif isinstance(x,(list,tuple)):
        if len(x)!=len(y):raise AssertionError(where)
        for i,(a,b) in enumerate(zip(x,y)):same(a,b,where+'/'+str(i))
    elif isinstance(x,torch.Tensor):
        torch.testing.assert_close(x,y,rtol=0,atol=0,msg=where)
    elif isinstance(x,np.ndarray):np.testing.assert_array_equal(x,y,err_msg=where)
    elif x!=y: raise AssertionError((where,x,y))


def verify(dll,folder,seed,group,sha):
    import shutil
    a=Trial(seed,group)
    b0=dict(h=3,stream=1,start=0,limit=9,scene=rng(seed,7),carrier=1)
    b1=dict(b0,start=3,carrier=3)
    links,r0=run_step(a,dll,folder,{},seed,group,0.,b0,sha)
    copy=folder/'resume'
    copy.mkdir()
    for name in links['1'].values():
        for path in folder.glob(name+'*'): shutil.copyfile(path,copy/path.name)
    b=Trial(seed,group)
    _,r1=run_step(a,dll,folder,links,seed,group,0.,b1,sha)
    b_links=restore(b,folder,r0['checkpoint'])
    _,r2=run_step(b,dll,copy,b_links,seed,group,0.,b1,sha)
    with np.load(folder/r1['trace']) as ar,np.load(copy/r2['trace']) as br:
        if ar.files!=br.files: raise AssertionError('trace fields')
        for name in ar.files:same(ar[name],br[name],name)
    same(a.state_dict(),b.state_dict())
    # Replay a recorded warm path without access to simulation internals.
    frozen=Trial(seed,group)
    restore(frozen,folder,r0['checkpoint'])
    replay=frozen.estimate(read_tracks(folder/r1['trace']))
    if not torch.isfinite(replay.g).all(): raise ArithmeticError('archive gradient')
    write(folder/'verified.json',dict(first=r0,second=r1,repeat=r2,
         restored_next_update=True,archive_replay=True,verification_only=True))
    print('Physical warm-state and optimizer resume verified',flush=True)


def train(args,dll,folder,sha):
    start=monotonic()
    key=dict(source={p:digest(p) for p in SOURCES},dll=digest(dll),torch=str(torch.__version__),
             seed=args.seed,group=args.group,threads=torch.get_num_threads())
    t=Trial(args.seed,args.group)
    if args.resume:
        meta=read(folder/'run.json')
        if key!=meta['key']:raise RuntimeError('changed version, seed or engine')
        row=read(folder/'latest.json')
        links=restore(t,folder,row['checkpoint'])
        elapsed=row['elapsed']
        if row['step']!=t.step:raise RuntimeError('corrupt checkpoint index')
        with (folder/'updates.jsonl').open('w',encoding='utf8') as f:
            for i in range(1,t.step+1):
                f.write(json.dumps(read(folder/f'row_{i:04}.json'),allow_nan=False)+'\n')
    else:
        folder.mkdir()
        write(folder/'run.json',dict(key=key,commit=sha,start=clock(),units=96,
             parameters=sum(p.numel()for p in t.net.parameters()),
             plan=[plan(args.seed,n)for n in range(1,97)]))
        elapsed=0.
        links={}
        write(folder/'latest.json',dict(step=0,elapsed=0.,checkpoint=checkpoint(t,folder,{},0)))
    while t.step<args.updates and not (folder/'pause').exists():
        if monotonic()-start>=args.seconds:break
        block=plan(args.seed,t.step+1)
        links,row=run_step(t,dll,folder,links,args.seed,args.group,elapsed,block,sha)
        elapsed=row['elapsed']
    if t.step==96:
        if links:raise RuntimeError('unfinished physical streams')
        rows=[json.loads(l)for l in (folder/'updates.jsonl').read_text().splitlines()]
        totals={k:sum(r[k] for r in rows) for k in ('scored','full_history','extra')}
        if totals!=dict(scored=1440,full_history=1188,extra=75):
            raise RuntimeError(totals)
    write(folder/'stop.json',dict(step=t.step,elapsed=elapsed,time=clock(),
          complete=t.step==96,commit=sha))


def main(argv):
    p=argparse.ArgumentParser(prog='python -B -m training.deployment')
    p.add_argument('command',choices=('verify179','train179','evaluate179','study179'))
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,default=179001)
    p.add_argument('--group',choices=list('GSPL'),default='P')
    p.add_argument('--updates',type=int,default=96)
    p.add_argument('--seconds',type=int,default=7200)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--source')
    p.add_argument('--steps',nargs='+',type=int,default=[96])
    p.add_argument('--panel',default='main')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(argv)
    if not (1<=args.updates<=96 and args.seconds>0 and args.workers>0):p.error('invalid budget')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True,parents=True)
    folder=destination(args.run)
    dll=engine()
    sha=revision()
    if args.command=='verify179':
        folder.mkdir()
        return verify(dll,folder,args.seed,args.group,sha)
    if args.command=='evaluate179':
        from training.assess179 import evaluate
        return evaluate(args,dll,folder,sha)
    if args.command=='study179':
        from training.study179 import study
        return study(args,dll,folder,sha)
    return train(args,dll,folder,sha)
