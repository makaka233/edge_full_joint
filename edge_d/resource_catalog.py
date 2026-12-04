"""Opt-in resource accounting, EXP114. No changes to physics or RL algorithms.

Persistent allocations describe full, pre-populated retention snapshots for one
replica. Their rates are independent application sizing assumptions, not scaled
24-second simulated arrivals. Disk I/O and data migration are outside the
existing instantaneous-deployment model.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
import numpy as np
from edge_d.user_lifecycle import UserPlan, LifecycleDemandWorld
from comparison.monolithic_service.environment import aggregate

GIB=2**30;MIB=2**20

def product_bytes(spec):
    value=math.prod(spec['factors'].values())
    if 'additional_factors' in spec:value+=math.prod(spec['additional_factors'].values())
    assert math.isfinite(value) and value>=0
    return value

def build_tables(base, config):
    """Use EXP113 CPU rank/physical capacity; replace unsupported disk reserves."""
    q=config['stages'];disk=config['node_storage'];nodes=[];stages=[]
    for old in base['nodes']:
        n=deepcopy(old);rank=n['cpu_rank'];containers=disk['old_container_counts_by_cpu_rank'][rank]
        background=disk['business_snapshots_by_cpu_rank'][rank]
        physical=n['ssd_decimal_gb']*10**9/GIB
        os_gib=disk['os_and_packages_gib']
        images=containers*disk['old_image_gib_each'];logs=containers*disk['log_bytes_each']/GIB
        data=product_bytes(background)/GIB
        management=physical*disk['management_free_fraction']+disk['upgrade_images']*disk['upgrade_image_gib']
        n.update(previous_available_ssd=n['available_ssd'],ssd_os_occupied=os_gib,
            ssd_existing_images=images,ssd_existing_logs=logs,ssd_existing_data=data,
            ssd_management_reserved=management,ssd_physical_gib=physical,background=background,
            old_containers=containers,available_ssd=physical-os_gib-images-logs-data-management,
            # RAM remains the preregistered independent EXP113 device allocation.
            ram_basis='EXP113 per-role OS/background application allocation, not measured RSS')
        assert n['available_ssd']>0
        assert np.isclose(n['available_ram']+n['system_ram']+n['business_ram'],n['ram_gib'])
        nodes.append(n)
    for old in base['stages']:
        r=deepcopy(old);k=r['id'];cache=q['persistent_data'][k]
        assert cache['stage']==k
        model=q['model_parameters'][k]*q['parameter_bytes']/GIB
        idx=0.
        if k==q['vector_index']['stage']:
            v=q['vector_index']
            idx=(v['records']*(v['dimensions']*v['component_bytes']+v['id_bytes'])+
                 v['centroids']*v['dimensions']*v['component_bytes']+(v['centroids']+1)*v['offset_bytes'])/GIB
        r.update(previous_ram=r['ram'],previous_ssd=r['ssd'],
            runtime_ram=q['runtime_mib'][k]*MIB/GIB,workspace_ram=q['workspace_mib'][k]*MIB/GIB,
            model_ram=model,model_reference=q['model_reference'][k],model_parameters=q['model_parameters'][k],
            model_ssd=q['stored_model_versions']*model,image_ssd=q['image_mib'][k]*MIB/GIB,
            index_ram=idx,index_ssd=idx*q['vector_index']['stored_snapshots'],cache_ssd=product_bytes(cache)/GIB,logs_ssd=q['logs_bytes_each']/GIB,
            persistent_spec=cache,cache_bytes=product_bytes(cache))
        r['ram']=sum(r[z] for z in ('runtime_ram','workspace_ram','model_ram','index_ram'))
        r['ssd']=sum(r[z] for z in ('image_ssd','model_ssd','index_ssd','cache_ssd','logs_ssd'))
        for obsolete in ('cache_records','cache_record_bytes'):r.pop(obsolete,None)
        assert r['ram']>0 and r['ssd']>0
        stages.append(r)
    return dict(nodes=nodes,stages=stages,chains=base['chains'],cpu_reference_work=base['cpu_reference_work'],
        cost=base['cost'],original_links=base['original_links'],
        scope='Reproducible engineering assumptions for a capacity-only SSD benchmark; not measured hardware/application performance')

def normalize_config(c):
    """Keep the human-readable JSON compact; attach explicit stage IDs."""
    c=deepcopy(c);q=c['stages']
    assert all(len(q[k])==28 for k in ('runtime_mib','workspace_mib','image_mib','model_parameters','model_reference','persistent_data'))
    return c

def adapt(env,tables,plan,offset=0,organization='multi'):
    """Public environment adapter for future matched training; no learners loaded."""
    assert organization in ('multi','mono')
    cpu=np.asarray(env.c.nodes)[:,0].copy();links=deepcopy(env.c.links)
    work=env.service_work.copy();reference=env.reference_work
    env.w=LifecycleDemandWorld(env.w,plan,offset)
    for r in tables['nodes']:env.c.nodes[r['id']][1:3]=[r['available_ram'],r['available_ssd']]
    for r in tables['stages']:env.c.stages[r['id']][3:5]=[r['ram'],r['ssd']]
    if organization=='mono':
        env.c.stages=aggregate(env.c.stages,env.c.services)
        env.c.services=[[i] for i in range(10)]
    env.w.nodes=np.asarray(env.c.nodes,float);env.w.stages=np.asarray(env.c.stages,float)
    env.w.stage_service=np.empty(env.c.k,int)
    for s,chain in enumerate(env.c.services):env.w.stage_service[chain]=s
    env.K,env.N=env.c.k,env.c.n;env.A=env.K*env.N+3
    env.KEEP,env.BUILD,env.FINISH=env.A-3,env.A-2,env.A-1
    env.spec=env.w.stages[:,3:5];env.capacity=env.w.nodes[:,1:3]
    env.old=np.zeros((env.K,env.N),bool);env.draft=env.old.copy()
    assert np.array_equal(cpu,env.w.nodes[:,0]) and links==env.c.links
    assert np.array_equal(work,env.service_work) and reference==env.reference_work
    assert not hasattr(env.w,'comparison_rate_reference')
    return env


def timing_input(env,sim,candidate,context,period,horizon=168):
    """Same EXP112 pooled statistics; derive slices from K instead of hardcoded 28.

    This is an input adapter only. For K=28, the first 53 features must match
    EXP088/085 exactly. No candidate or future random request is generated here.
    """
    from edge_joint.timing_physics import features,slog
    raw,audit=features(env,sim,env.w.node_demand(),candidate,context,period)
    x=np.asarray(raw);x=np.sign(x)*np.expm1(abs(x))
    end=92+env.K*10;st=x[92:end].reshape(env.K,10)
    nodes=x[end:end+env.N*9].reshape(env.N,9);links=x[end+env.N*9:]
    q4=lambda a:np.quantile(a,[.5,.9,.99,1])
    q3=lambda a:np.array([np.mean(a),np.quantile(a,.9),np.max(a)])
    z=np.r_[x[:12],q4(st[:,4]),q4(st[:,5]),q4(st[:,5]-st[:,4]),
        q3(nodes[:,1]),q3(nodes[:,2]),q3(nodes[:,2]-nodes[:,1]),q3(nodes[:,3]),q3(links),
        q3(st[:,7]-st[:,6]),q3(st[:,8]),st[:,:2].sum(0),st[:,9].max()]
    compact=slog(z).astype(np.float32)
    prior=[r for r in sim.requests if (period-2)*24<=r.arrival.time<(period-1)*24]
    done=[r for r in prior if r.finish is not None and r.finish<=sim.now]
    phase=env.w.macro_time/86400*2*np.pi
    old=np.r_[compact,np.sin(phase),np.cos(phase),slog([len(prior),len(prior)-len(done),sum(r.finish-r.arrival.time for r in done)])].astype(np.float32)
    result=np.r_[old,env.w.user_plan.summary(env.w.plan_period),(horizon+1-period)/(horizon-1)].astype(np.float32)
    assert len(result)==74 and np.isfinite(result).all()
    return result,audit,raw
