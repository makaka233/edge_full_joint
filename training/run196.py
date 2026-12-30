"""Matched physical diagnostics. No training and no reuse of deployment labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess
import time
import numpy as np

from simulation.catalog195 import draw
from simulation.replay196 import replay
from simulation.world195 import World, ROOT, STEP, native
from training.controls196 import control

OUT = ROOT / "runs/results/REBUILD196"
REFERENCE = ROOT / "research/REBUILD196/r1_reference.json"


def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,indent=2)


def evaluate(folder, case):
    s, seed, source, horizon, tag, x, span = case
    name = f"{s['seed']}_{source}_{int(horizon)}_{tag}"
    t = time.perf_counter()
    try:
        with World(s,seed,lookahead=horizon,r1_stream=source=='legacy',round_id='REBUILD196') as w:
            rows = [w.step(x,seconds=900 if span=='frame' else STEP)]
            if span=='frame':
                span=1
            for _ in range(1,span):
                rows.append(w.step())
            rows.append(w.settle())
        final=rows[-1]
        if not np.array_equal(final['ready'],x):
            raise AssertionError('wrong deployment')
        counts=x.sum(1)
        unequal=sum(np.ptp(counts[c])>0 for c in s['chains'])
        arrays={k:np.stack([r.pop(k) for r in rows]) for k in w.layout}
        np.savez_compressed(folder/(name+'.npz'),x=x,**arrays)
        result=dict(system=s['seed'],source=source,stream=seed,lookahead=horizon,tag=tag,
                    replicas=int(x.sum()),unequal=int(unequal),ms=final['area']*1000/final['requests'],
                    elapsed=time.perf_counter()-t,ledger=rows)
        write(folder/(name+'.json'),result)
        print(name,round(result['ms'],4),int(final['requests']),round(result['elapsed'],2),flush=True)
        return result
    except Exception as exc:
        write(folder/(name+'_error.json'),dict(reason=str(exc),elapsed=time.perf_counter()-t,x=x.tolist()))
        print(name,'ERROR',str(exc)[:150],flush=True)
        return None


def scenarios(panel, count, first):
    for i in range(count):
        if panel in ('r1','cross'):
            ref=json.loads(REFERENCE.read_text('utf8'))[i]
            original=replay(ref['seed'],ref['n'])
            if panel=='r1':
                yield original,ref['stream'],'legacy'
            else:
                # First same-size system to first, second to second; no selection by latency.
                key=195010+(i//4)*4+(i+2)%4
                yield original,key+10000000,'modern'
                yield draw(key,ref['n']),ref['stream'],'legacy'
        else:
            seed=first+i
            yield draw(seed,(24,32,40,48)[seed%4]),seed+10000000,'modern'


def cases(args,folder):
    for s,seed,source in scenarios(args.panel,args.systems,args.first):
        write(folder/f"env_{s['seed']}.json",s)
        if args.panel=='moves':
            from training.moves196 import changes
            for label,x,meta in changes(s):
                if label.endswith('_00'):
                    write(folder/f"choice_{s['seed']}_{label}.json",meta)
                yield s,seed,source,False,label,x,'frame'
            continue
        for family in args.families:
            for kind in args.signals:
                x=control(s,family,kind=='rank',flat=kind=='flat')
                for h in args.horizons:
                    yield s,seed,source,bool(h),family+'_'+kind,x,args.steps


def check(data):
    by_key={}
    for row in data:
        k=(row['system'],row['source'])
        stamp=[(l['requests'],l['source_hi'],l['source_lo']) for l in row['ledger']]
        if by_key.setdefault(k,stamp)!=stamp:
            raise AssertionError('unmatched arrival or upload stream')
    out={}
    for key in sorted({(r['tag'],r['lookahead']) for r in data}):
        subset=[r for r in data if (r['tag'],r['lookahead'])==key]
        def total(k):
            return sum(z['ledger'][-1][k] for z in subset)
        n=total('requests')
        out[str(int(key[1]))+'_'+key[0]]=dict(n=int(n),systems=len(subset),
            ms=1000*total('area')/n,cpu=1000*total('cpu')/n,wire=1000*total('wired')/n,
            over_1s=int(total('over_1s')),peak=max(r['ledger'][-1]['peak'] for r in subset),
            copies=sum(z['replicas'] for z in subset)/len(subset),unequal=sum(z['unequal'] for z in subset))
    return out


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--panel',choices=['r1','cross','modern','holdout','moves'],required=True)
    p.add_argument('--first',type=int,default=195010)
    p.add_argument('--systems',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--families',nargs='+',default=['old','r1'])
    p.add_argument('--signals',nargs='+',choices=['rank','true','flat'],default=['rank','true'])
    p.add_argument('--horizons',nargs='+',type=int,choices=[0,1],default=[0,1])
    a=p.parse_args(argv)
    if a.panel=='moves':
        if a.steps!=1:
            p.error('moves is a single 900 s frame with drain')
        a.families=['adjacent','identity']
        a.signals=['physical']
        a.horizons=[0]
    if not a.name.replace('_','').isalnum() or min(a.steps,a.systems,a.workers)<1:
        p.error('bad arguments')
    if a.panel in ('r1','cross') and a.systems>8:
        p.error('eight original reference systems')
    if any(len(lst)!=len(set(lst)) for lst in (a.families,a.signals,a.horizons)):
        p.error('duplicate arm')
    folder=OUT/a.name
    folder.mkdir(parents=True,exist_ok=False)
    lib=native("REBUILD196")
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    write(folder/'manifest.json',dict(commit=sha,args=vars(a),library=Path(lib._name).name))
    then=time.perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        data=list(pool.map(partial(evaluate,folder),cases(a,folder)))
    if None in data:
        raise RuntimeError('incomplete panel, no summary')
    results=check(data)
    write(folder/'summary.json',dict(seconds=time.perf_counter()-then,results=results))
    print(results,flush=True)
