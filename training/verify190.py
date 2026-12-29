"""REBUILD190 physical checks, never a training curve or an actor benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from agents.reach178 import Reach
from simulation.build187 import sha
from training.flow187 import World, digest
from training.flow190 import InfeasibleInventory, Trajectory, physical_library, stream_key


ROOT=Path(__file__).resolve().parents[1]/'runs/results/REBUILD190'


def snapshot(s):
    n=len(s['nodes'])
    e=len(s['links'])
    edges=s['links'][:,:2].astype(int)
    deg=np.bincount(edges[:,0],minlength=n)
    ranks=s['stages'][:,3,None]*s['factor']/s['nodes'][:,0]
    i,j=np.triu_indices(n,1)
    diff=ranks[:,i]-ranks[:,j]
    reversal=(diff.min(0)<0)&(diff.max(0)>0)
    return dict(n=n,physical_links=e//2,action_bits=n*22,degree=sorted(deg.tolist()),
                graph=digest(edges),station_map=digest(s['ingress']),
                ram=float(s['nodes'][:,1].sum()),ssd=float(s['nodes'][:,2].sum()),
                rank=int(np.linalg.matrix_rank(ranks)),sites_with_crossover=int(reversal.sum()),
                site_pairs=len(i),max_hops=int(s['routes'].sum(2).max()))


def inventory(i):
    key=stream_key('physics',i,'environment')
    with World(physical_library(),key,1,mode=20) as w:
        s=w.observe()
        info=snapshot(s)
        feasible=Reach(s['stages'],s['nodes']).allowed(s['previous']).any()
        return dict(stream=i,key=key,feasible=bool(feasible),**info)


def random_matrix(s,rng):
    # Diagnostic draw only. Uniform over legal *next choices*, not matrices.
    x=np.zeros_like(s['previous'],dtype=bool)
    mask=Reach(s['stages'],s['nodes'])
    while True:
        moves=np.flatnonzero(mask.allowed(x))
        stop=int(x.any(1).all())
        if not len(moves)+stop:
            raise AssertionError('no legal continuation')
        j=int(rng.integers(len(moves)+stop))
        if j==len(moves):
            return x
        x.flat[moves[j]]=True


def relocation(s,x,rng):
    # Swap complete node columns in a random walk independent of performance.
    # Preserve each row count; neither arm is a label for the other.
    costs=s['stages'][:,6:]
    available=s['nodes'][:,1:]
    z=x.copy()
    used=z.T@costs
    for _ in range(4*x.shape[1]):
        a,b=rng.choice(x.shape[1],2,replace=False)
        if (used[a]<=available[b]).all() and (used[b]<=available[a]).all():
            z[:,[a,b]]=z[:,[b,a]]
            used[[a,b]]=used[[b,a]]
    np.testing.assert_array_equal(z.sum(1),x.sum(1))
    return z


def exo_digest(s):
    return digest(*(s[name] for name in ('nodes','links','routes','factor','workers','stages',
                                          'contract','valid','history','xy','ingress','nominal')))


def run_pair(spec):
    i,h=spec
    rng=np.random.default_rng(stream_key('physics',i,'action'))
    shift=np.random.default_rng(stream_key('physics',i,'intervention'))
    arms=[]
    try:
        for arm in range(2):
            with Trajectory('physics',i,h) as w:
                s=w.observe()
                if arm==0:
                    a=random_matrix(s,rng)
                    b=relocation(s,a,shift)
                    moves=int(np.count_nonzero(a!=b))
                x=(a,b)[arm]
                records=[]
                parts=np.zeros(3)
                n=x.shape[1]
                for t in range(h):
                    obs=w.observe()
                    if obs['remaining_periods']!=h-t:
                        raise AssertionError('invalid clock')
                    y=w.step(x)
                    d=y['dwell']
                    step=[float(d[:22*n].sum()),float(d[22*n:-32].sum()),float(d[-32:].sum())]
                    parts+=step
                    records.append(dict(step=t,arrival_digest=w.arrived_digest(),external=exo_digest(obs),arrivals=digest(y['windows']),
                                        arrived=int(y['windows'].sum()),area=y['cost'],parts=step,
                                        boundary=y['boundary_pending'],age=y['age'],tail=y['tail'],
                                        supply=digest(y['supply'],y['throttled_s'],y['rate_changes']),
                                        bandwidth=digest(obs['links'][:,2])))
                m,dist=w.census()
                np.testing.assert_allclose(parts.sum(),m['delay'],rtol=3.e-8,atol=1.e-4)
                arms.append(dict(steps=records,arrived=m['arrived'],completed=m['completed'],
                                 pending=m['pending'],delay=m['delay'],seconds=m['delay']/m['arrived'],
                                 parts=(parts/m['arrived']).tolist(),
                                 latencies={k:v for k,v in dist.items() if k!='histogram'},
                                 packed_matrix=np.packbits(x).tobytes().hex()))
    except InfeasibleInventory as exc:
        return dict(stream=i,infeasible=str(exc))
    for left,right in zip(arms[0]['steps'],arms[1]['steps']):
        for field in ['external','arrivals','arrival_digest','arrived','supply','bandwidth']:
            if left[field]!=right[field]:
                raise AssertionError(f'future exposure or action-dependent {field}')
    if arms[0]['parts'][2]!=arms[1]['parts'][2]:
        np.testing.assert_allclose(arms[0]['parts'][2],arms[1]['parts'][2],rtol=1.e-8,atol=1.e-9)
    return dict(stream=i,changed=moves,counts=a.sum(1).tolist(),n=n,arms=arms)


def summarize(rows,pairs):
    ok=[p for p in pairs if 'arms' in p]
    result=dict(scenes=len(rows),feasible=sum(r['feasible'] for r in rows),
                nodes=sorted(set(r['n'] for r in rows)),
                links=sorted(set(r['physical_links'] for r in rows)),
                graphs=len(set(r['graph'] for r in rows)),
                degrees=len(set(tuple(r['degree']) for r in rows)),
                ranks=sorted(set(r['rank'] for r in rows)),
                crossover=sum(r['sites_with_crossover']>0 for r in rows),
                streams_tested=len(pairs),infeasible=[p['stream'] for p in pairs if 'arms' not in p])
    if ok:
        arms=[a for p in ok for a in p['arms']]
        parts=np.array([a['parts'] for a in arms])
        gaps=np.abs(parts[::2]-parts[1::2])
        boundaries=[s['boundary'] for a in arms for s in a['steps']]
        result.update(pairs=len(ok),changed=sum(p['changed']>0 for p in ok),
                      episode_runs=len(arms),deployments=len(boundaries),
                      arrivals=sum(a['arrived'] for a in arms),completed=sum(a['completed'] for a in arms),
                      distinct_requests=sum(a['arrived'] for a in arms[::2]),
                      mean_s=sum(a['delay'] for a in arms)/sum(a['arrived'] for a in arms),
                      peak=max(boundaries),severe_boundaries=sum(b>10000 for b in boundaries),
                      median_abs_delta_ms=(1000*np.median(gaps,0)).tolist(),
                      wire_larger=int((gaps[:,1]>gaps[:,0]).sum()),
                      median_abs_total_ms=float(1000*np.median(abs(parts[::2].sum(1)-parts[1::2].sum(1)))),
                      bandwidth_changes=sum(a['bandwidth']!=b['bandwidth'] for arm in arms
                                            for a,b in zip(arm['steps'],arm['steps'][1:])))
    return result


def write(f,obj):
    text=json.dumps(obj,ensure_ascii=False,allow_nan=False)
    f.write(text+'\n')
    f.flush()


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--draws',type=int,default=128)
    parser.add_argument('--pairs',type=int,default=24)
    parser.add_argument('--periods',type=int,default=3)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args(argv)
    if (not 0<=args.pairs<=args.draws or min(args.draws,args.periods,args.workers)<1
            or not re.fullmatch('[A-Za-z0-9_][A-Za-z0-9_.-]*',args.run)):
        parser.error('invalid run or size')
    began=time.monotonic()
    dll=physical_library()
    out=ROOT/args.run
    out.mkdir(exist_ok=False)
    sha1=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    with (out/'run.json').open('x',encoding='utf8') as f:
        write(f,dict(config=vars(args),source=sha1,dll=dll.name,sha256=sha(dll),
                     domain='physics',stream_indices='zero based, in order'))
    rows,pairs=[],[]
    with (out/'inventory.jsonl').open('x',encoding='utf8') as f:
        for i in range(args.draws):
            row=inventory(i)
            rows.append(row)
            write(f,row)
    print(summarize(rows,[]),flush=True)
    with (out/'pairs.jsonl').open('x',encoding='utf8') as f,ThreadPoolExecutor(args.workers) as pool:
        for p in pool.map(run_pair,((i,args.periods) for i in range(args.pairs))):
            pairs.append(p)
            write(f,p)
            print(p['stream'],[round(a['seconds'],4) for a in p.get('arms',[])],flush=True)
    report=summarize(rows,pairs)
    report['elapsed']=time.monotonic()-began
    with (out/'summary.json').open('x',encoding='utf8') as f:
        write(f,report)
    print(report,flush=True)
