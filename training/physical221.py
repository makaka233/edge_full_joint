"""Run at project root via python -m training.deployment physical221."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import os
import hashlib
import time
import sys

from simulation.build221 import ROOT, LIB, build


def recorded(w,record,seconds,method):
    """Forensic playback only, never generate a new policy from hindsight."""
    import numpy as np
    def decode(bits):
        return np.unpackbits(np.frombuffer(bytes.fromhex(bits),dtype=np.uint8))[:w.k*w.n].reshape(w.k,w.n)
    if (record['physical'],record['seed'],record['method'],record['variant'])!=(
            seconds,w.seed,method,getattr(w,'variant','base')):
        raise ValueError('different run')
    initial=decode(record['deployment'])
    ledger=record['extra'].get('ledger',[])
    if ledger and not np.array_equal(initial,decode(ledger[0]['deployment'])):
        raise ValueError('ledger mismatch')
    def follow(t,i,old,pins,obs):
        return decode(ledger[i]['deployment'])
    if len(ledger)>1 and len(ledger)!=len(record['history']):
        raise ValueError('incomplete replay')
    return initial,follow if len(ledger)>1 else None


def one(task):
    import numpy as np
    from simulation.env221 import simulate, RAW
    from simulation.world221 import generate
    from comparison.placements221 import witness, expand
    a,i=task
    seed=a.seed+i
    n,s=((20+i%31,8+(i//31)%13) if a.grid else (None,None))
    w=generate(seed,n,s)
    base,shares=witness(w)
    prefix=ROOT/f'{a.tag}_{seed}'
    results=[]
    if a.variant!='base':
        from comparison.revision221 import revise
        revise(w,a.variant)
        base,shares=witness(w)
    for name in a.methods.split(','):
        started=time.perf_counter()
        scheduler=a.scheduler
        method=name
        if ':' in name:
            method,code=name.split(':')
            scheduler=int(code)
        mode=method.startswith('O')
        label=method[1:] if mode else method
        x=base
        cb=None
        extra={}
        if a.recorded:
            origin=json.loads((ROOT/f"{a.recorded}_{seed}_{name.replace(':','-')}.json").read_text())
            if origin['scheduler']==0:
                raise ValueError('static shares require the original policy')
            x,cb=recorded(w,origin,a.seconds,name)
            scheduler=origin['scheduler']
            extra={'reproduction_only':a.recorded}
        elif getattr(a,'replay',None):
            # Fixed initial matrices only. Never replay one contender's policy
            # or matrix as another contender, and never pass future scores.
            replay=json.loads((ROOT/f'{a.replay}_{seed}_{method}-8.json').read_text())
            if replay['variant']!=a.variant or replay['seed']!=seed or replay['method']!=method+':8':
                raise ValueError('unpaired replay')
            x=np.unpackbits(np.frombuffer(bytes.fromhex(replay['deployment']),dtype=np.uint8))[:w.k*w.n].reshape(w.k,w.n)
            extra={'source':a.replay,'ledger':replay['extra'].get('ledger',[])}
        elif label=='G':
            scheduler=0
        elif name=='Ocertified':
            from comparison.routing221 import dispatch
            x=expand(w,base,True,'balance')
            shares,cpu,net=dispatch(w,x)
            scheduler=0
            extra={'mean_cpu_bound':max(cpu),'mean_wire_bound':max(net)}
        elif label in ['P','H','search','adaptive','full','jointMove','restart','ensemble']:
            from comparison.joint221 import design
            x,cb,extra=design(w,base,label,mode,a)
        elif label=='supplement':
            x=expand(w,expand(w,x,True),False,'joint')
        elif label!='sparse':
            x=expand(w,x,mode,label)
        elapsed=time.perf_counter()-started
        file=Path(str(prefix)+'_'+name.replace(':','-'))
        tmp=file.with_suffix('.bin')
        res=simulate(w,x,a.seconds,seed=seed+34192717,whole=mode,scheduler=scheduler,
                     share=shares,control=cb,raw=tmp)
        raw=np.memmap(tmp,mode='r',dtype=RAW)
        q=len(raw)
        delay=np.lib.format.open_memmap(file.with_suffix('.npy'),mode='w+',dtype=float,shape=(q,))
        for start in range(0,q,200000):
            chunk=raw[start:start+200000]
            delay[chunk['id']-1]=chunk['delay']
        del chunk
        if not (q==res['q'] and delay.min()>0):
            raise ArithmeticError('request ids')
        if a.recorded:
            original=np.load(ROOT/f"{a.recorded}_{seed}_{name.replace(':','-')}.npy",mmap_mode='r')
            if len(delay)!=len(original) or any(not np.array_equal(delay[i:i+500000],original[i:i+500000])
                                                for i in range(0,q,500000)):
                raise ArithmeticError('different recorded trajectory')
        if a.full:
            np.save(file.with_suffix('.trace.npy'),raw)
        del raw
        tmp.unlink()
        if results:
            last=results[0]
            for field in ('q','hash_lo','hash_hi','demand','upload','input','logical'):
                if not np.isclose(last[field],res[field],rtol=1e-11,atol=0):
                    raise ArithmeticError('exogenous mismatch')
        res.update(method=name,seed=seed,n=w.n,s=w.s,k=w.k,m=w.m,variant=a.variant,
                   physical=a.seconds,call_rate=w.rate,design_s=elapsed,scheduler=scheduler,
                   deployment=np.packbits(x).tobytes().hex(),copies=int(x.sum()),extra=extra,
                   utilization=((x.T@w.size).sum(0)/w.capacity.sum(0)).tolist(),
                   quantile_ms=(1000*np.quantile(delay,[.5,.95,.99,.999])).tolist() if q<12000000 else None,
                   duration=round(time.perf_counter()-started,4))
        file.with_suffix('.json').write_text(json.dumps(res,allow_nan=False))
        results.append(res)
    return {z['method']:round(z['ms'],3) for z in results}


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    p.add_argument('--tag',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--grid',action='store_true')
    p.add_argument('--methods',default='Obalance,supplement')
    p.add_argument('--seconds',type=int,default=10800)
    p.add_argument('--scheduler',type=int,default=4)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--full',action='store_true')
    p.add_argument('--variant',default='base')
    p.add_argument('--budget',type=float,default=.5)
    p.add_argument('--model',default='FitR')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--replay',default=None)
    group.add_argument('--recorded',default=None)
    a=p.parse_args(argv)
    if a.build:build()
    if not all(t.isalnum() for t in [a.tag,a.model,a.replay or 'x',a.recorded or 'x']) or not all(
            x.replace(':','').isalnum() for x in a.methods.split(',')):
        p.error('alphanumeric tags and method names required')
    for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
    start=time.monotonic()
    meta=ROOT/(a.tag+'_protocol.json')
    src=['simulation/'+f for f in ('engine221.cpp','resource221.hpp','world221.py','env221.py')]
    src+=['training/physical221.py']+[str(f) for f in Path('comparison').glob('*221.py')]
    with meta.open('x') as f:
        json.dump(dict(vars(a),runtime=sys.version,files={str(f):hashlib.sha256(Path(f).read_bytes()).hexdigest()
                  for f in src+[LIB]}),f,indent=2)
    errors=[]
    with (ROOT/(a.tag+'_log.txt')).open('x') as log,ProcessPoolExecutor(a.workers) as pool:
        tasks={pool.submit(one,(a,i)):i for i in range(a.count)}
        for num,task in enumerate(as_completed(tasks),1):
            try: row=task.result()
            except Exception as exc:
                row=str(exc)
                errors.append((tasks[task],repr(exc)))
            print(num,tasks[task],round(time.monotonic()-start,2),row,file=log,flush=True)
            if num%25==0 or num==a.count:print(num,row,flush=True)
    if errors:raise RuntimeError(errors[:4])
