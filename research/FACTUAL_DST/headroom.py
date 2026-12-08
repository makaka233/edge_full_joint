"""Bound the remaining raw-reward and mean-delay improvement on matched full traces.

The ingress and per-request relaxation follow JOINT_CREDIT_STUDY/floor.py at
417292e. Only the unconditional bound is used here, including censored requests.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from research.DST_ARCHITECTURE_AUDIT.physical_floor import IngressSimulator, GA_MATRIX, decode_matrix
from scripts import exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES


def bound(case_name, frozen, output, *, cases=None):
    seed, index, count = (CASES if cases is None else cases)[case_name]
    if count != 168:
        raise ValueError('This pilot bounds full-length cases only')
    reference = frozen/f'cap10.5_20261113_0_{case_name}'
    with (reference/'windows.csv').open() as src:
        reference_rows = list(csv.DictReader(src))
    if len(reference_rows) != count:
        raise ValueError('Incomplete feasible reference')
    case = exp115_train.make_case(seed,'test',index,h=count)
    env = native._world(case,native.read('runs/results/EXP112/protocol.json')['candidate'])
    world = env.w
    sim = IngressSimulator(world,decode_matrix(GA_MATRIX,(env.K,env.N)),scheduler=None,collect=False)
    solo = solo_delay_bounds(world,np.ones((env.K,env.N),dtype=bool))
    initial_stages = [chain[0] for chain in world.c.services]
    radio = world.stages[initial_stages,1][None,:]/world.nodes[:,3][:,None]
    units = ((env.spec[:,None,:]/env.capacity[None,:,:]).sum(axis=2) *
             env.cost['resource_normalizer']/env.N).min(axis=1).sum()
    boundaries = [0]
    for i, source in enumerate(reference_rows):
        arrivals = world.arrivals(i*24,(i+1)*24,None)
        identity = native.c.r.fp([[int(a.user),int(a.access),int(a.service),round(a.time-i*24,9)] for a in arrivals])
        if identity!=source['external_sha256'] or len(arrivals)!=int(source['requests']):
            raise ValueError('Bound and evaluated policy saw different exogenous arrivals')
        boundaries.append(boundaries[-1]+len(arrivals))
        sim.add_arrivals(arrivals)
        sim.run_until((i+1)*24)
        if i+1<count:
            world.advance()
            world.t=(i+1)*24
    sim.run_until(count*24+env.tail)
    if sim.active_requests:
        raise ValueError('Incomplete radio floor')
    rows = []
    for i, source in enumerate(reference_rows):
        delays=[]
        for req in sim.requests[boundaries[i]:boundaries[i+1]]:
            a=req.arrival
            # The solo DP already includes the first radio service. Replace this
            # with the realized policy-independent ingress wait and service.
            success=req.first_ready-a.time + solo[a.access,a.service]-radio[a.access,a.service]
            deadline=(i+1)*24+env.tail-a.time+env.failure_penalty
            delays.append(min(success,deadline))
        mean=float(np.mean(delays)) if delays else 0.
        fee=units*(env.cost['holding_weight']+(env.cost['switch_weight'] if i==0 else 0.))
        upper=float(-env.cost['delay_weight']*mean-fee)
        observed=float(source['reward_raw'])
        if observed>upper+1e-8 or float(source['e2e_penalized'])+1e-8<mean:
            raise ValueError('Feasible rule violates the optimistic relaxation')
        rows.append(dict(case=case_name,period=i+1,requests=len(delays),latency_floor_ms=1000*mean,
                         raw_reward_ceiling=upper,reference_reward=observed,
                         external_sha256=source['external_sha256']))
    file=output/f'{case_name}.csv'
    with file.open('w',newline='') as dst:
        w=csv.DictWriter(dst,rows[0]);w.writeheader();w.writerows(rows)
    n=sum(r['requests'] for r in rows)
    return dict(case=case_name,requests=n,
                mean_ms_lower=sum(r['latency_floor_ms']*r['requests'] for r in rows)/n,
                reward_upper=float(np.mean([r['raw_reward_ceiling'] for r in rows])),
                adjacent_next_ceiling_below_previous_rule=sum(b['raw_reward_ceiling']+1e-8<a['reference_reward']
                                                              for a,b in zip(rows,rows[1:])))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--frozen',required=True,type=Path)
    cli.add_argument('--output',required=True,type=Path)
    args=cli.parse_args()
    prepare()
    args.output.mkdir(exist_ok=True,parents=True)
    native.ROOT=args.output/'cache'
    native.install('multi')
    result=[bound(c,args.frozen,args.output) for c in ('923','924','A')]
    (args.output/'bounds.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
