"""Single-factor runtime adaptations of the frozen EXP114/115 environment.

Callers must use separate processes for independent environments/learners; the
historical experiment adapters contain process-global bindings.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from edge_joint import matched_service as base
from edge_d.user_lifecycle import UserPlan
from edge_d.resource_catalog import adapt
from edge_d._engine.edge_rl.model import World
from edge_d.world import stable_seed

ROOT=Path('runs/results/EXP116')
CONFIG=Path('comparison/scenarios/levels.json')
read,write,sha,fp=base.read,base.write,base.sha,base.c.r.fp

def key(*x):return stable_seed('EXP116-v1',*x)

def case(part='smoke',index=0,slots=8,seed=20261113):
    return dict(id=f'EXP116.{seed}.{part}.{index}',seed=seed,part=part,index=index,slots=slots,
        split='train' if part in ('smoke','train') else 'holdout',training_start=0,
        lifecycle=dict(plan_seed=key(seed,part,index,'plan'),mode='fluctuate',offset=0),
        **{k:key(seed,part,index,k) for k in ('population','scene','decoder','traffic')})

def levels():return read(CONFIG)

def snapshot(e):
    w=e.w
    return dict(nodes=w.nodes.tolist(),stages=w.stages.tolist(),services=e.c.services,
        links=e.c.links,directed=w.directed,routes=w.routes,capacity=e.capacity.tolist(),
        specification=e.spec.tolist(),path_seconds=w.path_seconds_per_mbit.tolist(),
        costs=e.cost,reference_work=e.reference_work,service_work=e.service_work.tolist(),
        user_config=w.user_plan.config,plan_identity=w.user_plan.identity,
        long_config=w.long_config,daily_amplitude=w.daily_amplitude,
        macro_time=w.macro_time,regime=w.regime_id,hot_region=w.hot_region,hot_service=w.hot_service,
        per_user_rate=e.c.user_rate,allocator=e.c.cpu_allocator)

def plan_for(spec,regions,family,level):
    cfg=read('configs/exp112_lifecycle.json');baseline=deepcopy(cfg)
    if family=='S3':cfg.update(initial=int(level),minimum=int(level),maximum=int(level))
    if family=='S4':cfg['population_sigma']=float(level)
    path=ROOT/'plans'/family/str(level)/f"{spec['plan_seed']}.json"
    if path.exists():
        p=UserPlan.load(path);assert p.config==cfg and p.seed==spec['plan_seed'] and p.mode==spec['mode']
        return p
    p=UserPlan.generate(cfg,spec['plan_seed'],spec['mode'],regions)
    if family=='S4' and level!=baseline['population_sigma']:
        # Inverse-CDF choices consume identical draws. Preserve personal service
        # identity explicitly: access-dependent group sampling is NOT our factor.
        original=UserPlan.generate(baseline,spec['plan_seed'],spec['mode'],regions)
        assert len(p.records)==len(original.records)
        records=deepcopy(p.records)
        for a,b in zip(records,original.records,strict=True):
            assert (a['uid'],a['intervals'])==(b['uid'],b['intervals'])
            a['group']=b['group']
        p=UserPlan(records,cfg,spec['plan_seed'],spec['mode'],regions)
    p.save(path);return p

def world(cs,candidate,organization='multi',family='S1',level=1.):
    definition=levels()[family];assert level in definition['levels']
    e=base.old112.original_world(cs,candidate)
    original_routes=deepcopy(e.w.routes)
    tab=deepcopy(read('runs/results/EXP114/resource_tables.json'))
    if family=='S1':
        for link in e.c.links:link[2]*=level
    if family=='S2':
        for node in e.c.nodes:node[0]*=level
    if family=='S5-A':
        for n in tab['nodes']:n['available_ram']*=level
    if family=='S5-B':
        for n in tab['nodes']:n['available_ssd']*=level
    # Apply only to the effective work060 stage workloads, before aggregation.
    if family=='S6' and level!=1:
        for chain in e.c.services:
            old=np.array([e.c.stages[k][0] for k in chain]);new=old**level
            new=new/new.sum()*old.sum();new[-1]=old.sum()-sum(new[:-1])
            for k,v in zip(chain,new):e.c.stages[k][0]=float(v)
    if family=='S7':
        for chain in e.c.services:
            for a,b in zip(chain[:-1],chain[1:]):
                assert e.c.stages[a][2]==e.c.stages[b][1]
                v=e.c.stages[a][2]*level;e.c.stages[a][2]=v;e.c.stages[b][1]=v
    # Rebuild physical caches before any Simulator/resource exists. No demand RNG
    # is drawn by World; transplant physical fields only, preserving demand state.
    physical=World(e.c)
    for k in ('nodes','stages','directed','edge_id','adjacency','routes','path_incidence','hops','path_seconds_per_mbit'):
        setattr(e.w,k,getattr(physical,k))
    assert e.w.routes==original_routes
    p=plan_for(cs['lifecycle'],e.w.regions,family,level)
    e=adapt(e,tab,p,cs['lifecycle']['offset'],organization)
    if family=='S6' and organization=='mono':
        # Canonical original service sums avoid floating-order differences from
        # redistributing stages; the atomic execution must be bitwise invariant.
        for i,total in enumerate(e.service_work):e.c.stages[i][0]=float(total)
        e.w.stages=np.asarray(e.c.stages,float)
    e.w.__class__=base.PairedDemand;e.w.traffic_key=cs['traffic']
    if family=='S8':
        e.w.daily_amplitude*=level
        e.w.long_config=deepcopy(e.w.long_config)
        e.w.long_config['daily_amplitude']=[v*level for v in e.w.long_config['daily_amplitude']]
        assert 0<=e.w.daily_amplitude<1;e.w._reveal_long()
    for _ in range(cs.get('demand_offset',0)):e.w.advance()
    e.scenario_identity=dict(family=family,level=level,organization=organization,case=cs,
        frozen_resources=sha('runs/results/EXP114/resource_tables.json'),
        plan=p.identity,runtime=fp(snapshot(e)))
    return e

def difference(a,b):
    return {k:dict(before=a[k],after=b[k]) for k in a if fp(a[k])!=fp(b[k])}
