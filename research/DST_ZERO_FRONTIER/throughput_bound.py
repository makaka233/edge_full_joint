"""Lower-bound achievable full-cohort delay with the finite CPU time available on every host."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize

from edge_joint import matched_service as native
from research.DST_PLACEMENT_LEARNING.experiment import full_case
from scripts.prepare_joint_inputs import prepare


def best_routes(world, counts, price, with_work=True):
    """DP all complete chains, including a nonnegative time price per physical CPU-second."""
    cpu = world.stages[:,0,None] / world.nodes[None,:,0]
    step = world.stages[:,1,None,None] * world.path_seconds_per_mbit + cpu[:,None,:]*(1+price)
    duration = 0.
    work = np.zeros_like(price)
    for service, chain in enumerate(world.c.services):
        tail = np.zeros(world.c.n)
        next_node = {}
        for stage in reversed(chain):
            values = step[stage]+tail
            next_node[stage] = values.argmin(1)
            tail = values[np.arange(world.c.n),next_node[stage]]
        demand = counts[:,service]
        duration += demand @ tail
        if with_work:
            for stage in chain:
                demand = np.bincount(next_node[stage],weights=demand,minlength=world.c.n)
                work += demand*cpu[stage]
    return duration, work


def price_cohort(world, counts, seconds, initial=None):
    """Every nonnegative price is a valid dual witness, independent of solver convergence."""
    n = int(counts.sum())
    zeros = np.zeros(world.c.n)
    isolated = best_routes(world,counts,zeros,False)[0]
    best = [isolated,zeros]
    def objective(price):
        duration, work = best_routes(world,counts,price)
        floor = duration-seconds*price.sum()
        if floor > best[0]:
            best[:] = (floor,price.copy())
        return -floor/n,(seconds-work)/n
    minimize(objective,zeros if initial is None else initial,method='L-BFGS-B',jac=True,
             bounds=[(0.,None)]*world.c.n,options=dict(ftol=1e-11,gtol=1e-9,maxiter=95,maxls=15))
    recalculated = best_routes(world,counts,best[1],False)[0]-seconds*best[1].sum()
    if not np.all(best[1]>=0) or abs(best[0]-recalculated)>1e-7:
        raise ValueError('Invalid CPU capacity price witness')
    return dict(requests=n,available_seconds=seconds,price=best[1].tolist(),
                extra_seconds=max(0.,recalculated-isolated-1e-6))


def measure(case_label, reference, certificate, widths):
    prepare()
    with TemporaryDirectory() as folder:
        native.ROOT=Path(folder)
        native.install('multi')
        case=full_case(case_label)
        world=native._world(case,native.read('runs/results/EXP112/protocol.json')['candidate']).w
    old=json.loads(certificate.read_bytes())
    flows=json.loads((reference/'flows.json').read_bytes())
    if not (old['case']==case_label and old['request_identity_sha256']==flows['request_identity_sha256']
            and json.loads((reference/'registration.json').read_bytes())['case']==case):
        raise ValueError('Wrong flow or bound')
    counts=np.zeros((168,world.c.n,len(world.c.services)),dtype=int)
    ref_sum=0.
    digest=hashlib.sha256()
    pack=struct.Struct('<QQIIdI').pack
    with gzip.open(reference/'requests.jsonl.gz','rt',encoding='utf-8') as src:
        for line in src:
            row=json.loads(line)
            i,u,a,s,t,p=(row[k] for k in ('id','user','access','service','arrival','period'))
            digest.update(pack(i,u,a,s,t,p))
            if not (row['on_time'] and 24*(p-1)<=t<24*p and row['score_deadline']==24*p+8):
                raise ValueError('This certificate applies to normally completing requests by their score deadlines')
            counts[p-1,a,s]+=1
            ref_sum+=row['penalized_e2e_seconds']
    if digest.hexdigest()!=old['request_identity_sha256'] or counts.sum()!=old['requests']:
        raise ValueError('Request stream fails identity verification')
    candidates=[]
    episode=price_cohort(world,counts.sum(0),4040)
    for width in widths:
        groups=[]
        for first in range(0,168,width):
            end=min(first+width,168)
            group=episode if width==168 else price_cohort(world,counts[first:end].sum(0),24*(end-first)+8,episode['price'])
            groups.append(dict(start_window=first+1,end_window=end,**group))
        extra=sum(record['extra_seconds'] for record in groups)
        candidates.append(dict(width=width,mean_ms=old['all_nodes_solo_mean_ms']+1000*extra/counts.sum(),groups=groups))
    best=max(candidates,key=lambda x:x['mean_ms'])
    combined=max(old['certified_mean_ms'],best['mean_ms'])
    if ref_sum*1000/counts.sum()<combined-1e-7:
        raise ValueError('Independent feasible control fell below the bound')
    return dict(case=case_label,identity=digest.hexdigest(),requests=int(counts.sum()),
                group_bound_ms=old['certified_mean_ms'],capacity_bound_ms=best['mean_ms'],
                certified_mean_ms=combined,winning_capacity_width=best['width'],candidates=candidates)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',required=True,choices=('A','B','C','H1','H2'))
    for key in ('reference','certificate','output'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--widths',nargs='+',type=int,default=[168,24,8])
    args=p.parse_args()
    if not args.widths or min(args.widths)<1 or max(args.widths)>168:
        p.error('Widths must be between 1 and 168')
    val=measure(args.case,args.reference,args.certificate,args.widths)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(val,indent=2)+'\n',encoding='utf-8')
    print(val['case'],[(g['width'],g['mean_ms']) for g in val['candidates']],flush=True)
