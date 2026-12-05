"""Zero-event runtime audits and existing MILP, never performance selection."""
from copy import deepcopy
import numpy as np
import torch
from . import environment as e
from .learning import Learners,SCHEMES,save,load
from edge_joint import matched_service as m
from edge_joint.adaptive_physics import capacity_ok
from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.physics import Request
from edge_d.resource_catalog import timing_input
from comparison.monolithic_service.environment import aggregate

def preflight(p):
    cs=e.case();candidate=p['candidate'];reference=e.world(cs,candidate);snap=e.snapshot(reference);allchecks=[]
    # Actual legacy adapter with a different output root; no historical writes.
    oldroot=m.ROOT;oldarm=m.ARM;m.ROOT=e.ROOT/'legacy_reference';m.ARM='multi'
    try:legacy=m._world(cs,candidate)
    finally:m.ROOT=oldroot;m.ARM=oldarm
    assert e.snapshot(legacy)==snap,'Runtime baseline differs from original EXP115 adapter'
    assert reference.w.arrivals(0,24,None)==legacy.w.arrivals(0,24,None)
    for family,definition in e.levels().items():
        b=e.world(cs,candidate,family=family,level=definition['baseline']);bs=e.snapshot(b)
        if family!='S3':assert bs==snap
        # S3 deliberately fixes population, including at3500: resources restore
        # the baseline; it is not mislabeled the original fluctuating user plan.
        for level in definition['levels']:
            env=e.world(cs,candidate,family=family,level=level);s=e.snapshot(env)
            delta=e.difference(bs,s);assert set(delta)<=set(definition['changed']),(family,level,list(delta))
            assert len(env.w.directed)==104 and env.w.routes==reference.w.routes
            assert env.c.user_rate==20/3500 and env.cost==reference.cost
            pop=env.w.user_plan.counts;regions=np.array([np.bincount(env.w.regions,weights=n,minlength=4) for n in pop])
            assert np.array_equal(pop.sum(1),regions.sum(1))
            if family=='S3':assert np.all(pop.sum(1)==level)
            if family=='S2':assert np.allclose(env.w.nodes[:,0],reference.w.nodes[:,0]*level)
            if family=='S1':assert np.allclose(env.w.path_seconds_per_mbit,reference.w.path_seconds_per_mbit/level)
            if family=='S6':assert np.allclose([sum(env.w.stages[ch,0]) for ch in env.c.services],env.service_work,rtol=0,atol=1e-14)
            if family=='S7':
                for ch in env.c.services:
                    assert env.w.stages[ch[0],1]==reference.w.stages[ch[0],1] and env.w.stages[ch[-1],2]==reference.w.stages[ch[-1],2]
                    assert all(env.w.stages[a,2]==env.w.stages[b,1] for a,b in zip(ch[:-1],ch[1:]))
            mono=e.world(cs,candidate,'mono',family,level)
            assert np.allclose(mono.w.stages,aggregate(env.c.stages,env.c.services),atol=1e-14,rtol=0)
            assert env.w.arrivals(0,24,None)==mono.w.arrivals(0,24,None)
            if family in ('S6','S7'):
                bmono=e.world(cs,candidate,'mono');assert np.allclose(mono.w.stages,bmono.w.stages,atol=1e-14,rtol=0)
            sampled=[];dem=[];amplitudes=[];regimes=[]
            for t in range(168):
                sampled.append(len(env.w.arrivals(t*24,(t+1)*24,None)));dem.append(float(env.w.node_demand().sum()))
                amplitudes.append(env.w.daily_amplitude);regimes.append([env.w.regime_id,env.w.hot_region,env.w.hot_service])
                if t<167:env.w.advance()
            allchecks.append(dict(family=family,level=level,changes=delta,runtime=s,identity=env.scenario_identity,
                active_users=pop[:168].sum(1).tolist(),access_users=pop[:168].tolist(),region_users=regions[:168].tolist(),
                node_population_cv=(pop[:168].std(1)/pop[:168].mean(1)).tolist(),max_node_share=(pop[:168].max(1)/pop[:168].sum(1)).tolist(),
                arrivals_without_physics=sampled,expected_rate=dem,mean_stage_cv=float(np.mean([np.std(env.w.stages[ch,0])/np.mean(env.w.stages[ch,0]) for ch in env.c.services])),
                demand_regimes=regimes,amplitudes=amplitudes,poisson_z=float((sum(sampled)-sum(dem)*24)/np.sqrt(sum(dem)*24))))
    # Non-factor long-demand innovations unchanged across sigma/amplitude levels.
    for f in ('S4','S8'):
        group=[r for r in allchecks if r['family']==f]
        assert all(r['demand_regimes']==group[0]['demand_regimes'] for r in group)
        if f=='S4':assert all(r['active_users']==group[0]['active_users'] for r in group)
    interfaces=[]
    for scheme,definition in SCHEMES.items():
        L=Learners(scheme,20261113);env=e.world(cs,candidate,definition['organization'])
        latent=L.d(env).detach().numpy();x=m.at.decode_placement(L.cfg,env,latent,cs['decoder']).matrix
        assert x.shape==(env.K,32) and x.any(1).all() and capacity_ok(x,env.spec,env.capacity)
        factory=m.MonoSimulator if scheme=='aggregate' else m.c.r.ForkableMeasuredSimulator
        sim=factory(env,x,None,0,0,False,observe_placement=True);sim.verify()
        obs,mask=sim.observation(Request(0,Arrival(0.,1,0,0)))
        assert mask.any() and obs.shape==(32,19 if scheme=='aggregate' else 24)
        assert mask[L.s.scheduler(np.random.default_rng(1),0)(obs,mask)]
        if hasattr(L,'t'):
            dem=env.w.node_demand();inp,_,_=timing_input(env,sim,x,dict(previous=dem,anchor=dem,changed=1,executed=1),2)
            assert len(inp)==74 and L.t.online(torch.tensor(inp)).shape==(2,)
        path=e.ROOT/f'preflight/{scheme}.pt';save(L,path,e.fp(p));R,z=load(path,e.fp(p));assert m.digest(R.state())==m.digest(z['state'])
        assert ('t' in z['state'])==('T' in definition['learn']) and ('s' in z['state'])==('S' in definition['learn'])
        interfaces.append(dict(scheme=scheme,learn=definition['learn'],D_features=list(L.d.features(env).shape),D_output=len(latent),S_features=obs.shape[1],T_present=hasattr(L,'t'),roundtrip=True,counts=L.counts()))
    e.write(e.ROOT/'parameter_audit.json',allchecks)
    e.write(e.ROOT/'preflight.json',dict(passed=True,zero_physical_GS=True,levels=len(allchecks),interfaces=interfaces,baseline_runtime_equal=True,
        fixed3500_is_declared_population_control_not_original_fluctuating_plan=True))

def static(p):
    from scripts.exp113_run import solve
    out=[];cs=e.case()
    for family in ('S5-A','S5-B'):
        for level in e.levels()[family]['levels']:
            for organization in ('multi','mono'):
                env=e.world(cs,p['candidate'],organization,family,level)
                result=solve(env,mode='coverage')
                # Solver timeout with no incumbent is UNKNOWN, never infeasible.
                status='feasible' if result['feasible'] else 'infeasible' if result['status']==2 else 'unknown'
                fit=env.spec[:,None,:]<=env.capacity[None,:,:]+1e-9
                z=dict(family=family,level=level,organization=organization,status=status,solver=result,
                    ram_only_blocked=np.argwhere(~fit[:,:,0]&fit[:,:,1]).tolist(),ssd_only_blocked=np.argwhere(fit[:,:,0]&~fit[:,:,1]).tolist(),
                    both_blocked=np.argwhere(~fit[:,:,0]&~fit[:,:,1]).tolist(),identity=env.scenario_identity)
                if result['feasible']:
                    x=np.array(result['matrix'],bool);assert capacity_ok(x,env.spec,env.capacity)
                    slack=env.capacity-x.T@env.spec;fits=env.spec[:,None,:]<=slack[None,:,:]+1e-9
                    z.update(usage=(x.T@env.spec).tolist(),utilization=(x.T@env.spec/env.capacity).tolist(),
                        per_region_copies=[x[:,env.w.regions==i].sum(1).tolist() for i in range(4)],
                        additional_ram_blocked=np.argwhere(~x&~fits[:,:,0]&fits[:,:,1]).tolist(),
                        additional_ssd_blocked=np.argwhere(~x&fits[:,:,0]&~fits[:,:,1]).tolist(),
                        additional_both_blocked=np.argwhere(~x&~fits[:,:,0]&~fits[:,:,1]).tolist())
                out.append(z);e.write(e.ROOT/'static.json',out)
    return out
