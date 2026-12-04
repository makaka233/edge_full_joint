"""Estimate CPU assignment feasibility from archived EXP117 layouts and demand."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from edge_joint import runtime as core


SOURCE=Path('runs/results/EXP117')
OUT=SOURCE.with_name('EXP118')


@lru_cache(maxsize=1024)
def layout_constraints(encoded, capacities):
    nx=len(capacities)
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(encoded),np.uint8)).reshape(-1,nx)
    stage,node=np.nonzero(bits)
    i=np.arange(len(stage));ratio=len(stage)
    objective=np.zeros(ratio+1);objective[-1]=1
    equal=coo_matrix((np.ones(ratio),(stage,i)),shape=(len(bits),ratio+1)).tocsc()
    upper=coo_matrix((np.r_[np.ones(ratio),-np.asarray(capacities)],
        (np.r_[node,np.arange(nx)],np.r_[i,np.full(nx,ratio)])),shape=(nx,ratio+1)).tocsc()
    return objective,equal,upper,bits.sum(1)


def min_utilization(encoded,capacities,demand_work):
    objective,equal,upper,replicas=layout_constraints(encoded,tuple(capacities))
    result=linprog(objective,A_eq=equal,b_eq=demand_work,A_ub=upper,b_ub=np.zeros(len(capacities)),method='highs')
    if not result.success:raise ValueError(result.message)
    return float(result.fun),int(np.sum(replicas==1))


def audit():
    plan=core.read(SOURCE/'protocol.json');evidence={}
    for file in sorted(SOURCE.glob('*/compact/holdout.*.json')):
        record=core.read(file);rows=record['rows']
        env=core.world(record['case'],plan['candidate'])
        capacity=tuple(env.w.nodes[:,0]);work=env.w.stages[:,0];service=env.w.stage_service
        results=[]
        for row in rows:
            offered=np.asarray(row['demand_by_service'])[service]*work
            active,singleton=min_utilization(row['active_matrix'],capacity,offered)
            proposal,_=min_utilization(row['candidate_matrix'],capacity,offered)
            results.append(dict(period=row['period'],active=active,proposal=proposal,singleton=singleton,
                command=row['action'],reward=row['reward_raw'],censored=row['censored'],
                cpu_backlog=row['backlog_out'],global_cpu=float(offered.sum()/sum(capacity))))
        name=f'{file.parts[-3]}.{file.stem}'
        evidence[name]=dict(rows=results,max_active=max(r['active'] for r in results),
            max_proposal=max(r['proposal'] for r in results),max_global=max(r['global_cpu'] for r in results),
            active_overload=sum(r['active']>1 for r in results),proposal_overload=sum(r['proposal']>1 for r in results),
            severe=sum(r['reward']<=-20 for r in results),censor=sum(r['censored'] for r in results))
    core.write(OUT/'cpu_layout_audit.json',evidence)
    for key,value in evidence.items():print(key,{k:v for k,v in value.items() if k!='rows'})


if __name__=='__main__':audit()
