"""Combine aggregate CPU capacity and unavoidable collisions without counting delay twice."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from edge_joint import matched_service as native
from research.DST_PLACEMENT_LEARNING.experiment import full_case
from research.DST_ZERO_FRONTIER.physical_bound import pair_penalties
from scripts.prepare_joint_inputs import prepare


def route_table(world, price):
    """Obtain best and second-best entire paths, then physical intervals on the best path."""
    n = world.c.n
    cpu = world.stages[:,0,None]/world.nodes[None,:,0]
    transfers = world.stages[:,1,None,None]*world.path_seconds_per_mbit
    steps = transfers + (1+price)*cpu[:,None,:]
    table = {}
    for service,chain in enumerate(world.c.services):
        first = np.zeros(n)
        second = np.full(n,np.inf)
        successors = {}
        for k in reversed(chain):
            best_via = steps[k] + first
            other_via = steps[k] + second
            node = best_via.argmin(1)
            cheapest = best_via[np.arange(n),node]
            # A different full path either has a different next host or a different suffix.
            second = np.minimum(np.partition(best_via,1,axis=1)[:,1],other_via[np.arange(n),node])
            first = cheapest
            successors[k] = node
        for access in range(n):
            host, elapsed = access, 0.
            jobs = []
            for k in chain:
                dest = int(successors[k][host])
                elapsed += transfers[k,host,dest]
                work = cpu[k,dest]
                jobs.append((dest,float(elapsed),float(work)))
                elapsed += work
                host = dest
            table[access,service] = (float(first[access]),float(second[access]-first[access]),jobs)
    return table


def combined(case, reference, solo_witness, price_witness):
    prepare()
    with TemporaryDirectory() as temp:
        native.ROOT=Path(temp)
        native.install('multi')
        world=native._world(full_case(case),native.read('runs/results/EXP112/protocol.json')['candidate']).w
    witness=json.loads(price_witness.read_bytes())
    unpriced=route_table(world,np.zeros(world.c.n))
    with np.load(solo_witness) as data:
        solo=data['solo_seconds']
        periods=data['period']
    by_window=[[] for _ in range(168)]
    pack=struct.Struct('<QQIIdI').pack
    identity=hashlib.sha256()
    timings=[]
    with gzip.open(reference/'requests.jsonl.gz','rt',encoding='utf-8') as handle:
        for j,line in enumerate(handle):
            row=json.loads(line)
            i,u,a,s,t,p=(row[key] for key in ('id','user','access','service','arrival','period'))
            identity.update(pack(i,u,a,s,t,p))
            if not (row['on_time'] and periods[j]==p-1 and row['score_deadline']==24*p+8):
                raise ValueError('Wrong registered evaluation')
            # The isolated bound includes the original radio sharing and an
            # unpriced fastest downstream chain. Remove that chain to recover radio time.
            radio=solo[j]-unpriced[a,s][0]
            by_window[p-1].append((a,s,t+radio,radio,j))
            timings.append(row['penalized_e2e_seconds'])
    if identity.hexdigest()!=witness['identity'] or len(timings)!=witness['requests'] or case!=witness['case']:
        raise ValueError('Capacity proof and request ledger differ')
    certificates=[]
    # Use the previously certified best-width groups. Prices now contribute
    # through both the capacity term and their changes to preferred routes.
    winning=next(v for v in witness['candidates'] if v['width']==witness['winning_capacity_width'])
    for scale in (.5,.8,1.):
        groups=[]
        for block in winning['groups']:
            first,end=block['start_window']-1,block['end_window']
            price=scale*np.asarray(block['price'])
            if not np.all(price>=0):raise ValueError('Negative capacity multiplier')
            table=route_table(world,price)
            adjusted=0.
            jobs=defaultdict(list)
            for cohort in by_window[first:end]:
                for access,service,ready,radio,identity_ in cohort:
                    best,gap,stages=table[access,service]
                    adjusted+=radio+best
                    if gap>1e-9:
                        for host,offset,work in stages:
                            start=ready+offset
                            jobs[host].append((start,start+work,gap,identity_))
            pairs=pair_penalties(jobs,len(solo))
            added=sum(v for _,_,v in pairs)
            correction=(24*(end-first)+8)*price.sum()
            claimed=adjusted+added-correction-1e-6
            actual=sum(timings[x[4]] for period in by_window[first:end] for x in period)
            if claimed>actual+1e-7:raise ValueError('Independent physical cohort violates the combined bound')
            groups.append(dict(start=first+1,end=end,pairs=len(pairs),time_sum_lower_seconds=claimed,
                               collision_seconds=added,capacity_charge_seconds=correction))
        certificates.append(dict(scale=scale,mean_ms=1000*sum(g['time_sum_lower_seconds'] for g in groups)/len(solo),
                                 groups=groups))
    return dict(case=case,identity=witness['identity'],requests=len(solo),capacity_block_width=winning['width'],
                capacity_lower_ms=witness['certified_mean_ms'],certificates=certificates,
                certified_mean_ms=max(witness['certified_mean_ms'],max(c['mean_ms'] for c in certificates)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('A','B','C','H1','H2'),required=True)
    for k in ('reference','solo-witness','price-witness','output'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    result=combined(a.case,a.reference,a.solo_witness,a.price_witness)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result['case'],result['certified_mean_ms'],[(c['scale'],c['mean_ms']) for c in result['certificates']],flush=True)
