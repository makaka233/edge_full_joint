"""Find the cheapest fixed legal layout retaining an isolated optimal chain for every origin/service."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint, solo_delay_bounds, switch_cost
from edge_joint.adaptive_training import matrix_hex
from research.DST_PLACEMENT_LEARNING.experiment import full_case
from scripts.prepare_joint_inputs import prepare


def ideal_paths(steps, chain, n, tolerance=1e-12):
    remaining = np.zeros(n)
    options = {}
    for stage in reversed(chain):
        cost = steps[stage] + remaining
        remaining = cost.min(1)
        options[stage] = [np.flatnonzero(row <= best+tolerance) for row,best in zip(cost,remaining)]
    def walks(i,site,prefix):
        if i == len(chain):
            yield prefix
            return
        k = chain[i]
        for node in options[k][site]:
            yield from walks(i+1,int(node),(*prefix,(int(k),int(node))))
    return [list(walks(0,a,())) for a in range(n)]


def cheapest(env):
    w=env.w
    shapes=(env.K,env.N)
    cpu=w.stages[:,0,None]/w.nodes[None,:,0]
    steps=w.stages[:,1,None,None]*w.path_seconds_per_mbit+cpu[:,None,:]
    groups=[routes for chain in w.c.services for routes in ideal_paths(steps,chain,env.N)]
    cells=sorted({item for routes in groups for path in routes for item in path})
    loc={item:i for i,item in enumerate(cells)}
    n_options=sum(map(len,groups))
    width=len(cells)+n_options
    ii,jj,v,lower,upper=[],[],[],[],[]
    def constraint(terms,lb,ub):
        row=len(lower)
        for col,coeff in terms:
            ii.append(row);jj.append(col);v.append(coeff)
        lower.append(lb);upper.append(ub)
    option=len(cells)
    for group in groups:
        choices=[]
        for path in group:
            choices.append((option,1))
            for item in path:
                constraint([(option,1),(loc[item],-1)],-np.inf,0)
            option+=1
        constraint(choices,1,1)
    for host in range(env.N):
        for resource in range(2):
            terms=[(idx,env.spec[k,resource]) for (k,h),idx in loc.items() if h==host]
            constraint(terms,-np.inf,env.capacity[host,resource])
    nonzero=coo_matrix((v,(ii,jj)),shape=(len(lower),width)).tocsc()
    coeff=env.cost['resource_normalizer']/env.N * (168*env.cost['holding_weight']+env.cost['switch_weight'])
    prices=np.array([coeff*(env.spec[k]/env.capacity[h]).sum() for k,h in cells]+[0.]*n_options)
    result=milp(prices,integrality=np.r_[np.ones(len(cells)),np.zeros(n_options)],
                bounds=Bounds(0.,1.),constraints=LinearConstraint(nonzero,lower,upper),options=dict(mip_rel_gap=0.))
    if not result.success: raise RuntimeError(result.message)
    layout=np.zeros(shapes,dtype=bool)
    for item,idx in loc.items():layout[item]=result.x[idx]>.5
    if (np.any(layout.T@env.spec>env.capacity+1e-8) or not layout.any(1).all()
            or any(not any(all(layout[item] for item in route) for route in group) for group in groups)):
        raise AssertionError('Missing an ideal chain or a resource violation')
    residual=solo_delay_bounds(w,layout)-solo_delay_bounds(w,np.ones(shapes,dtype=bool))
    exact_fee=168*env.cost['holding_weight']*footprint(env,layout)+switch_cost(env,np.zeros_like(layout),layout)
    if np.abs(residual).max()>1e-11 or abs(result.mip_dual_bound-exact_fee)>1e-7:
        raise AssertionError('Price certificate or solo-optimal route check failed')
    return dict(matrix=matrix_hex(layout),replicas=int(layout.sum()),price=exact_fee,dual_bound=result.mip_dual_bound,
                access_service_pairs=len(groups),complete_route_options=n_options,possible_cells=len(cells),
                max_solo_difference_seconds=float(np.abs(residual).max()),
                max_resource_utilization=float((layout.T@env.spec/env.capacity).max()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('A','B','C','H1','H2'),required=True)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    prepare()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    native.ROOT=args.output.parent/f'input_{args.case}'
    native.install('multi')
    case=full_case(args.case)
    env=native._world(case,native.read('runs/results/EXP112/protocol.json')['candidate'])
    result=dict(case=case,**cheapest(env))
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result['replicas'],result['price'],result['max_solo_difference_seconds'])
