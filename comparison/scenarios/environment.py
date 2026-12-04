"""Comparison-only configuration before original world/demand construction.

No physical stepping, reward, KKT, neural-network or training implementation is
duplicated. Scoped constructor injection supplies the registered configuration
before directed resources/routes and long demand are built.
"""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from edge_joint import runtime as core, matched_service as matched
from edge_d import calibrated_demand
from edge_d.resource_catalog import adapt
from edge_d.user_lifecycle import UserPlan
from edge_d.world import make_world as original_make_world

DEFAULTS=dict(bandwidth=1.,cpu=1.,population=3500,sigma=.43,ram=1.,ssd=1.,alpha=1.,intermediate=1.,amplitude=1.)


def register_points():
    levels=core.read(Path(__file__).with_name('levels.json'));points=[];unique={}
    for axis,spec in levels.items():
        for value in spec['levels']:
            factors={**DEFAULTS,spec['factor']:value}
            # Normalize JSON scalar types so 1 and 1.0 cannot split identical environments.
            factors={k:float(v) for k,v in factors.items()}
            key='baseline' if factors==DEFAULTS else f'{axis}.{str(value).replace(".","p")}'
            identity=core.fp(factors)
            if identity not in unique:unique[identity]=dict(key=key,factors=factors,fingerprint=identity,aliases=[])
            unique[identity]['aliases'].append(dict(axis=axis,value=value))
            points.append(dict(axis=axis,value=value,name=spec['name'],fingerprint=identity))
    return levels,points,list(unique.values())


def inputs(factors):
    spec=core.read(core.FROZEN/'environment.json')
    life=core.read(core.FROZEN/'user_lifecycle.json')
    tables=core.read(core.FROZEN/'resources.json')
    profile=core.read(core.FROZEN/'workload.json')
    profile['internal_payload_bytes']={(a,b):v for a,b,v in profile['internal_payload_bytes']}
    if factors['amplitude']!=1:
        spec['long_demand']['daily_amplitude']=[a*factors['amplitude'] for a in spec['long_demand']['daily_amplitude']]
    assert all(0<=a<1 for a in spec['long_demand']['daily_amplitude'])
    if factors['population']!=3500:
        ratio=factors['population']/3500
        for key in ('initial','minimum','maximum','target_max_step'):life[key]=round(life[key]*ratio)
    life['population_sigma']=factors['sigma']
    assert life['reference_users']==life['summary_scale']==3500
    for node in tables['nodes']:
        node['available_ram']*=factors['ram'];node['available_ssd']*=factors['ssd']
    return spec,life,tables,profile


def transform(c,f):
    """Called AFTER original workload calibration, BEFORE original World construction."""
    if f['bandwidth']!=1:
        for link in c.links:link[2]*=f['bandwidth']
    if f['cpu']!=1:
        for node in c.nodes:node[0]*=f['cpu']
    if f['alpha']!=1:
        for chain in c.services:
            old=[c.stages[k][0] for k in chain];total=sum(old)
            powers=np.asarray(old)**f['alpha'];work=(total*powers/powers.sum()).tolist()
            work[-1]=total-sum(work[:-1])  # compensate only floating summation residual
            # At a rounding tie, changing only the final operand can skip the
            # desired representable sum. Move the preceding operand by one ULP,
            # recompute the residual, and retain the first exact representation.
            anchor=work[-2]
            for direction in (np.inf,-np.inf):
                for steps in range(1,5):
                    if sum(work)==total:break
                    work[-2]=anchor
                    for _ in range(steps):work[-2]=float(np.nextafter(work[-2],direction))
                    work[-1]=total-sum(work[:-1])
                if sum(work)==total:break
            assert sum(work)==total,'Cannot preserve exact original service sum'
            for k,v in zip(chain,work):c.stages[k][0]=v
            assert abs(sum(c.stages[k][0] for k in chain)-total)<1e-12
    if f['intermediate']!=1:
        for chain in c.services:
            for a,b in zip(chain,chain[1:]):
                assert c.stages[a][2]==c.stages[b][1]
                c.stages[a][2]*=f['intermediate'];c.stages[b][1]=c.stages[a][2]


class WorldFactory:
    def __init__(self,root,factors):self.root=Path(root);self.factors=factors

    def __call__(self,case,candidate,diagnostic=None):
        spec,life,tables,profile=inputs(self.factors)
        def build(*args,configure=None,**kwargs):
            def configured(c):
                if configure:configure(c)
                transform(c,self.factors)
            return original_make_world(*args,configure=configured,**kwargs)
        # This interception exists only inside one isolated evaluation process.
        # The production constructor and its demand initialization stay unchanged.
        with patch.object(calibrated_demand,'make_world',build):
            env=calibrated_demand.make_calibrated_world(case['population'],case['scene'],case.get('split','holdout'),
                    spec=spec,candidate=candidate,profile=profile,diagnostic=diagnostic)
        cs=case['lifecycle'];path=self.root/f"plans/{cs['plan_seed']}.json"
        if path.exists():plan=UserPlan.load(path)
        else:
            plan=UserPlan.generate(life,cs['plan_seed'],cs['mode'],env.w.regions);plan.save(path)
        assert plan.config==life and plan.seed==cs['plan_seed'] and plan.mode==cs['mode']
        env=adapt(env,tables,plan,cs['offset'],'multi')
        env.w.__class__=matched.PairedDemand;env.w.traffic_key=case['traffic']
        for _ in range(case.get('demand_offset',0)):env.w.advance()
        assert not hasattr(env.w,'comparison_rate_reference')
        return env


def runtime_identity(env):
    w=env.w
    return dict(nodes=w.nodes.tolist(),stages=w.stages.tolist(),links=env.c.links,
        directed=w.directed,routes=w.routes,path_seconds=w.path_seconds_per_mbit.tolist(),
        services=env.c.services,service_work=env.service_work.tolist(),reference_work=env.reference_work,
        cost=env.cost,tail=env.tail,failure_penalty=env.failure_penalty,
        lifecycle=w.user_plan.config,plan_identity=w.user_plan.identity,
        long_demand=w.long_config,daily_amplitude=w.daily_amplitude,macro_time=w.macro_time,
        demand=w.node_demand().tolist(),center_rng=w.center_rng.bit_generator.state,
        noise_rng=w.noise_rng.bit_generator.state)


def feasibility(env,mono=False):
    """Original binary coverage constraints; witness is NOT a policy action."""
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import lil_matrix
    from comparison.monolithic_service.environment import aggregate
    stages=np.asarray(aggregate(env.c.stages,env.c.services) if mono else env.c.stages)
    specs=stages[:,3:5];capacity=env.capacity;m,n=len(specs),len(capacity)
    a=lil_matrix((m+2*n,m*n))
    for k in range(m):
        a[k,k*n:(k+1)*n]=1
        for node in range(n):
            a[m+node,k*n+node]=specs[k,0];a[m+n+node,k*n+node]=specs[k,1]
    fit=(capacity[None,:,:]+1e-9>=specs[:,None,:])
    solution=milp(np.zeros(m*n),integrality=np.ones(m*n),bounds=Bounds(0,fit.all(2).ravel().astype(float)),
        constraints=LinearConstraint(a.tocsr(),np.r_[np.ones(m),np.full(2*n,-np.inf)],
                                      np.r_[np.ones(m),capacity[:,0],capacity[:,1]]))
    if solution.status not in (0,2):raise RuntimeError('Uncertified feasibility: '+solution.message)
    matrix=None if solution.status==2 else np.rint(solution.x).reshape(m,n).astype(int)
    if matrix is not None:assert matrix.any(1).all() and np.all(matrix.T@specs<=capacity+1e-7)
    ram=fit[:,:,0];ssd=fit[:,:,1]
    return dict(feasible=solution.status==0,status=int(solution.status),message=solution.message,
        organization='complete services' if mono else 'independent stages',
        witness=None if matrix is None else matrix.tolist(),
        ram_only_blocked=np.argwhere(~ram&ssd).tolist(),ssd_only_blocked=np.argwhere(ram&~ssd).tolist(),
        jointly_blocked=np.argwhere(~ram&~ssd).tolist(),constraints='binary; sum_nodes x[k,n]=1 for feasibility witness only; RAM/SSD <= node capacities; no runtime replica quota')
