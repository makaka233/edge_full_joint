"""Configuration, instantiated-resource and original-entry equivalence at zero GS."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from edge_joint import matched_service as engine,runtime as core,timing_physics
from edge_joint.adaptive_training import decode_placement
from comparison.readonly_evaluation import load_frozen
from .environment import WorldFactory,DEFAULTS,runtime_identity,feasibility


def demand_trace(world):
    rows=[]
    for period in range(1,169):
        counts=world.user_counts;rates=world.rates(0)
        rows.append(dict(period=period,users=int(counts.sum()),access=counts.tolist(),
            regions=np.bincount(world.regions,weights=counts,minlength=4).astype(int).tolist(),
            node_population_cv=float(np.std(counts)/np.mean(counts)),maximum_share=float(counts.max()/counts.sum()),
            rate=float(rates.sum()),services=world.node_demand().sum(0).tolist(),
            daily_factor=float(world.daily_factor),daily_amplitude=float(world.daily_amplitude),
            macro_time=world.macro_time,hot_region=world.hot_region,hot_service=world.hot_service,
            regime=world.regime_id,innovation=core.digest_state(world.residuals)))
        if period<168:world.advance()
    return rows


def run(root,protocol):
    torch.set_num_threads(1);reports=[];resource_cache={};baseline_traces={}
    for seed in protocol['seeds']:
        L,source=load_frozen(protocol,seed,root/f'zero/original/{seed}')
        learning=core.digest_state(L.state());case=protocol['cases'][str(seed)]
        original=engine.world(case,protocol['candidate']);base=runtime_identity(original)
        base_flow=core.fp([[r.time,r.user,r.access,r.service] for r in original.w.arrivals(0,24,np.random.default_rng(0))])
        baseline_traces[seed]=demand_trace(deepcopy(original.w))
        # Baseline first deployment must match the original isolated evaluator.
        with torch.no_grad():expected=decode_placement(L.cfg,original,L.d(original).numpy(),case['decoder']).matrix
        for point in protocol['environments']:
            folder=root/f"zero/{point['key']}/{seed}";f=point['factors']
            env=WorldFactory(folder,f)(case,protocol['candidate']);actual=runtime_identity(env)
            changes=[key for key in actual if core.fp(actual[key])!=core.fp(base[key])]
            allowed=set()
            if f['bandwidth']!=1:allowed.update(('links','directed','path_seconds'))
            if f['cpu']!=1 or f['ram']!=1 or f['ssd']!=1:allowed.add('nodes')
            if f['alpha']!=1 or f['intermediate']!=1:allowed.add('stages')
            if f['population']!=3500 or f['sigma']!=.43:allowed.update(('lifecycle','plan_identity','demand'))
            if f['amplitude']!=1:allowed.update(('long_demand','daily_amplitude','demand'))
            assert set(changes)<=allowed,(point['key'],changes,allowed)
            assert env.w.routes==original.w.routes and len(env.w.directed)==104
            np.testing.assert_allclose(env.w.path_seconds_per_mbit,original.w.path_seconds_per_mbit/f['bandwidth'],atol=1e-14,rtol=1e-14)
            np.testing.assert_array_equal(env.w.nodes[:,0],original.w.nodes[:,0]*f['cpu'])
            np.testing.assert_array_equal(env.capacity[:,0],original.capacity[:,0]*f['ram'])
            np.testing.assert_array_equal(env.capacity[:,1],original.capacity[:,1]*f['ssd'])
            np.testing.assert_array_equal(env.w.nodes[:,3:],original.w.nodes[:,3:])
            np.testing.assert_array_equal(env.w.stages[:,3:5],original.w.stages[:,3:5])
            np.testing.assert_allclose(env.service_work,original.service_work,rtol=0,atol=1e-12)
            for chain in env.c.services:
                for a,b in zip(chain,chain[1:]):assert env.w.stages[a,2]==env.w.stages[b,1]
                assert env.w.stages[chain[0],1]==original.w.stages[chain[0],1]
                assert env.w.stages[chain[-1],2]==original.w.stages[chain[-1],2]
            if f['alpha']==1:np.testing.assert_array_equal(env.w.stages[:,0],original.w.stages[:,0])
            assert env.c.user_rate==20/3500 and env.w.user_plan.config['summary_scale']==3500
            life=env.w.user_plan
            assert all(int(c.sum())==len(ids) for c,ids in zip(life.counts,life.active))
            assert all(len(life.active[i])==len(life.active[i-1])+life.joins[i]-life.leaves[i] for i in range(1,168))
            if f['sigma']!=.43:
                assert [(r['uid'],r['intervals']) for r in life.records]==[(r['uid'],r['intervals']) for r in original.w.user_plan.records]
            flow=core.fp([[r.time,r.user,r.access,r.service] for r in env.w.arrivals(0,24,np.random.default_rng(0))])
            if f['population']==3500 and f['sigma']==.43 and f['amplitude']==1:assert flow==base_flow
            key=core.digest_state((env.capacity,env.spec))
            if key not in resource_cache:resource_cache[key]=dict(stages=feasibility(env),aggregated=feasibility(env,True))
            feasible=resource_cache[key]
            candidates=None
            if feasible['stages']['feasible']:
                with torch.no_grad():matrix=decode_placement(L.cfg,env,L.d(env).numpy(),case['decoder']).matrix
                assert matrix.shape==(28,32) and matrix.any(1).all() and np.all(matrix.T@env.spec<=env.capacity+1e-8)
                sim=timing_physics.ForkableMeasuredSimulator(env,matrix,None,0,L.s.version,False,observe_placement=True)
                assert [r.capacity for r in sim.cpu]==env.w.nodes[:,0].tolist()
                assert [r.capacity for r in sim.wired]==[float(x[2]) for x in env.w.directed]
                assert sim.now==0 and not sim.requests and sim.events==0
                candidates=core.fp(matrix.astype(int).tolist())
                if f==DEFAULTS:
                    assert not changes and core.fp(actual)==core.fp(base)
                    np.testing.assert_array_equal(matrix,expected)
            trace=demand_trace(deepcopy(env.w))
            if f['amplitude']!=1:
                for row,reference in zip(trace,baseline_traces[seed]):
                    for k in ('users','macro_time','hot_region','hot_service','regime','innovation'):assert row[k]==reference[k]
                    assert np.isclose(row['daily_amplitude'],reference['daily_amplitude']*f['amplitude'],rtol=0,atol=1e-15)
                    assert np.isclose(row['rate']/row['daily_factor'],reference['rate']/reference['daily_factor'],rtol=1e-12)
            core.write(folder/'runtime.json',actual);core.write(folder/'demand_168.json',trace)
            cv=[float(np.std(env.w.stages[c,0])/np.mean(env.w.stages[c,0])) for c in env.c.services]
            reports.append(dict(key=point['key'],seed=seed,factors=f,aliases=point['aliases'],
                baseline_runtime_sha256=core.fp(base),runtime_sha256=core.fp(actual),
                changed=changes,unchanged=[k for k in base if k not in changes],
                differences={k:dict(before=base[k],after=actual[k]) for k in changes},
                first_window_request_identity=flow,plan_identity=life.identity,
                initial_users=life.config['initial'],minimum_users=life.config['minimum'],maximum_users=life.config['maximum'],
                actual_min=min(x['users'] for x in trace),actual_max=max(x['users'] for x in trace),
                per_user_rate=env.c.user_rate,nominal_initial_rate=life.config['initial']*env.c.user_rate,
                stage_cv_mean=float(np.mean(cv)),stage_cv_by_service=cv,
                daily_amplitude=env.w.daily_amplitude,daily_factor_range=[min(x['daily_factor'] for x in trace),max(x['daily_factor'] for x in trace)],
                resource_key=key,feasibility=feasible,first_candidate=candidates,
                resource_instantiation_checked=feasible['stages']['feasible'],physical_gs=0))
            assert core.digest_state(L.state())==learning
            print('zero GS',seed,point['key'],'legal',feasible['stages']['feasible'],feasible['aggregated']['feasible'],flush=True)
    # Every nominal baseline alias was canonically identical; only baseline runs physically.
    baseline=next(p for p in protocol['environments'] if p['key']=='baseline')
    assert len(baseline['aliases'])==9
    result=dict(passed=True,nominal_points=len(protocol['points']),unique_environments=len(protocol['environments']),
        baseline_aliases=baseline['aliases'],physical_gs=0,gradients=0,reports=reports)
    core.write(root/'preflight.json',result);return result
