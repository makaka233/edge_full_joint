"""Opt-in V1 structural and true 7200s physical acceptance, no policy learning.

All four counterfactuals use identical external arrival tapes and the same
fixed load-aware heuristic. Failure and raw arrival-owned reward are preserved.
V1 final downlink/migration preparation remain UNIMPLEMENTED acceptance gates.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from edge_d.world import make_world, LoadAwareHeuristic
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.adaptive_physics import capacity_ok, switch_cost, solo_delay_bounds
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner
from edge_joint.physical_rebuild.macro_reference import arrival_tape_digest

ROOT = Path(__file__).resolve().parents[2]
PERIOD = 7200.
INPUT_BYTES = {0:327712, 3:393248, 6:147488, 9:128032, 12:153632,
               15:256032, 18:524320, 21:1952, 24:196640, 26:393248}
OUTPUT_BYTES = {2:512, 5:512, 8:160, 11:112, 14:224,
                17:112, 20:2336, 23:80, 25:160, 27:64}
SOURCE = ('configs/world.json', 'configs/frozen/EXP114/resource_tables.json')


def sources():
    files = [(ROOT / path).read_bytes() for path in SOURCE]
    return [json.loads(b) for b in files], {
        path:hashlib.sha256(b).hexdigest() for path,b in zip(SOURCE,files)}


def link_type(u, v):
    if u//8 != v//8: return 'cross'
    d = abs(u%8-v%8)
    if d in (1,7): return 'ring'
    if d == 4: return 'shortcut'
    raise AssertionError('Unexpected topology edge: %s,%s' % (u,v))


def configure(c, scaled=True):
    (base, table), _ = sources()
    assert c.services == table['chains'] and c.links == table['original_links']
    scale = 7200./sum(n[0] for n in base['nodes']) if scaled else 1.
    c.users=3500
    c.user_rate=20./3500.
    for i,n in enumerate(c.nodes):
        src=table['nodes'][i]
        assert src['id']==i and abs(n[0]-src['original_cpu'])<1e-9
        n[0]=src['original_cpu']*scale
        n[1]=src['available_ram']
        n[2]=src['available_ssd']
        n[3]=300.0
    for i,s in enumerate(c.stages):
        src=table['stages'][i]
        assert src['id']==i and abs(src['original_cpu']-1.2*base['stages'][i][0])<1e-9
        s[0]=src['original_cpu']*scale  # historical EXP114 CPU is already x1.2
        s[1]=(INPUT_BYTES[i]*8./1e6 if i in INPUT_BYTES else src['input_mbit'])
        s[2]=(OUTPUT_BYTES[i]*8./1e6 if i in OUTPUT_BYTES else src['output_mbit'])
        s[3]=src['ram']; s[4]=src['ssd']
    bandwidth={'ring':500.,'shortcut':300.,'cross':200.}
    for u,v,*other in c.links:
        pass
    for link in c.links:
        link[2]=bandwidth[link_type(*link[:2])]
    for chain in c.services:
        for a,b in zip(chain,chain[1:]):
            assert abs(c.stages[a][2]-c.stages[b][1])<1e-10


def world(seed=20261210, scaled=True):
    env=make_world(seed,0,'holdout',configure=lambda c:configure(c,scaled),
        demand_overrides={'regime_evolution':False, 'seasonal_evolution':False,
                          'global_initial_sd':0.,'region_initial_sd':0.,
                          'service_initial_sd':0.,'global_sd':0.,
                          'region_sd':0.,'service_sd':0.})
    # make_world resets the selected CPU allocator AFTER configure().
    env.c.cpu_allocator='kkt'
    assert env.w.c.cpu_allocator=='kkt'
    return env


def deployment(env, name):
    table=sources()[0][1]
    common={n['id'] for n in table['nodes'] if n['cpu_rank'] in (6,7)}
    if name=='A': region=(0,1)
    elif name=='B': region=(2,3)
    elif name=='PLUS': region=(0,1,2,3)
    else: raise ValueError(name)
    extra={n['id'] for n in table['nodes']
           if n['cpu_rank']==5 and n['region'] in region}
    mat=np.zeros((28,32),dtype=bool)
    mat[:,sorted(common|extra)]=True
    assert capacity_ok(mat,env.spec,env.capacity) and mat.any(axis=1).all()
    assert (mat.sum()==336 if name=='PLUS' else mat.sum()==280)
    assert np.all(mat.any(axis=1))
    return mat


def structural():
    env=world(); ref=world(scaled=False)
    (base,table),digests=sources()
    counts={'ring':0,'shortcut':0,'cross':0}
    for u,v,b,_ in env.c.links:
        kind=link_type(u,v)
        counts[kind]+=1
        assert b=={'ring':500,'shortcut':300,'cross':200}[kind]
    assert counts=={'ring':32,'shortcut':16,'cross':4}
    assert all(x[3]==300 for x in env.c.nodes)
    assert abs(sum(n[0] for n in env.c.nodes)-7200)<1e-7
    assert len(INPUT_BYTES)==len(OUTPUT_BYTES)==10
    assert env.K==28 and env.N==32
    ra=sum(s[3] for s in env.c.stages)
    sd=sum(s[4] for s in env.c.stages)
    assert all(n[2]>sd for n in env.c.nodes)
    fit=sum(n[1]>=ra and n[2]>=sd for n in env.c.nodes)
    assert fit==16
    a,b,p=[deployment(env,x) for x in ('A','B','PLUS')]
    assert np.all(a<=p) and np.all(b<=p) and np.any(a!=b)
    assert np.all(a.sum(1)==b.sum(1))
    maximum=max(abs(env.c.stages[k][0]/env.c.nodes[n][0]-
                    ref.c.stages[k][0]/ref.c.nodes[n][0])
                for k in range(28) for n in range(32))
    assert maximum<1e-12
    assert all(abs(s['original_cpu']-1.2*base['stages'][i][0])<1e-9
               for i,s in enumerate(table['stages']))
    return dict(status='passed',nodes=32,stages=28,links=52,
        link_types=counts,scaled_total_cpu=7200,
        cpu_per_request_time_absolute_error_s=maximum,
        exp114_all28_ram_gib=ra,exp114_all28_ssd_gib=sd,
        hosts_capable_of_all28=fit,layouts={'A':280,'B':280,'PLUS':336},
        source_sha256=digests,
        gates_not_implemented=['final_response_downlink','migration_preparation',
          '2500_to_4500_user_lifecycle','168_period_nominal_load_validation'])


def tape_source(env, rate, duration, scenario, seed):
    """A single absolute-time exogenous Poisson tape, deterministic preselection.

    Stable is fixed population/preferences. Gradual shifts region/service mix
    by a smooth cosine over the entire 4h, with no 2h-boundary state switch.
    This is synthetic physical diagnosis, not empirical arrival measurements.
    """
    rng=np.random.default_rng(seed)
    count=int(rng.poisson(rate*duration))
    times=np.sort(rng.uniform(0.,duration,count))
    base=np.asarray(env.w.user_counts,float);base/=base.sum()
    smooth=(1.-np.cos(np.pi*times/duration))/2.
    if scenario=='gradual':
        reg=np.asarray(env.w.regions)
        factors=1.+smooth[:,None]*(.7*(reg==2)-.35*(reg==0))
        weights=base[None,:]*factors
        weights/=weights.sum(1,keepdims=True)
        access=(rng.random(count)[:,None]>np.cumsum(weights,axis=1)).sum(1)
        access=np.minimum(access,31).astype(int)
    elif scenario=='stable':
        access=rng.choice(32,size=count,p=base)
    else:raise ValueError(scenario)
    pref=np.asarray(env.w.mark,float)[access].copy()
    if scenario=='gradual':
        pref[:,0]*=(1.-.35*smooth)
        pref[:,6]*=(1.+.55*smooth)
        pref/=pref.sum(1,keepdims=True)
    service=(rng.random(count)[:,None]>np.cumsum(pref,axis=1)).sum(1)
    service=np.minimum(service,9).astype(int)
    users=np.empty(count,int)
    for n in range(32):
        loc=np.flatnonzero(access==n)
        if len(loc):users[loc]=rng.choice(env.w.users_by_access[n],size=len(loc))
    nperiods=int(round(duration/PERIOD))
    tapes=[[] for _ in range(nperiods)]
    for t,u,ap,s in zip(times,users,access,service):
        tapes[min(nperiods-1,int(t//PERIOD))].append(Arrival(float(t),int(u),int(ap),int(s)))
    hashes=[arrival_tape_digest(arm) for arm in tapes]
    meta=dict(scenario=scenario,rate_expected_rps=rate,
              rate_realized_rps=count/duration,total_arrivals=count,
              nperiods=nperiods,source_seed=seed,
              complete_declared_synthetic_external_tape=True,
              same_absolute_time_demand_across_arms=True)
    return tapes,hashes,meta


def run_arm(name, tapes, hashes, root, seed):
    # Use original internal work units: CPU and stage work scale equally,
    # preserving service times while P9's absolute conservation tolerance
    # remains unchanged at high traffic counts.
    env=world(seed,scaled=False)
    mat=deployment(env,'A' if name=='A_TO_B' else name)
    sim=StreamingFastPeriodSimulator(env,mat,
       LoadAwareHeuristic().scheduler(np.random.default_rng(seed),0.),
       1,0,False,request_timeout_seconds=1.5,observe_placement=True)
    runner=BoundedMacroRunner(sim,archive_root=root/name/'raw_requests',
       scheduler_identity='V1-frozen-load-aware-heuristic',
       environment_identity='V1-28-stage-7200s-no-learning',
       initial_install_cost=switch_cost(env,np.zeros_like(mat),mat))
    released=[];periods=[];began=time.perf_counter()
    for p,tape in enumerate(tapes):
        action=('BOOTSTRAP' if p==0 else
                'REDEPLOY' if name=='A_TO_B' and p==1 else 'KEEP')
        target=deployment(env,'B') if action=='REDEPLOY' else None
        report=runner.step_macro(tape,action=action,candidate=target,
            tape_complete=True,expected_tape_sha256=hashes[p],
            decision_identity=f'{name}:period{p}',advance_demand=True)
        released.extend(report['released_rewards'])
        periods.append(dict(period=p,action=action,request_count=len(tape),
            tape_sha256=hashes[p],physical_seconds=sim.now,
            active_foreground=sim.active_requests,
            retained_request_objects=report['meta']['retained_request_objects']))
        print(json.dumps(dict(arm=name,period=p,requests=len(tape),
              active=sim.active_requests,physical_seconds=sim.now)),flush=True)
    # Physical terminal settlement of already-arrived, unfinished requests;
    # there is NO fabricated additional macro/GS and no extra window in score.
    if runner.scores.open_periods():
        sim.run_until(sim.now+1.50001)
        runner.scores.sync_physical(sim)
        released+=runner.scores.release_ready(sim.now)
    assert not runner.scores.open_periods()
    ordered=sorted(released,key=lambda q:q['period'])
    assert len(ordered)==len(tapes) and [r['period'] for r in ordered]==list(range(len(tapes)))
    assert all(r['requests']==len(tapes[i]) for i,r in enumerate(ordered))
    assert all(r['score_type']=='FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD' for r in ordered)
    err,cap=sim.verify()
    assert err<1e-6 and cap<1e-8
    req=sum(r['requests'] for r in ordered)
    pen=sum(r['penalized_total_seconds'] for r in ordered)
    completed=sum(r['completed'] for r in ordered)
    timed=sum(r['timed_out'] for r in ordered)
    if completed:
        mean_success=(sum(r['completed_e2e_seconds']*r['completed']
                         for r in ordered if r['completed'])/completed)*1000
    else:mean_success=None
    return dict(arm=name,first_layout_replicas=int(mat.sum()),
       physical_engine_cpu_units="legacy units; external CU scaled consistently to 7200",
       cpu_capacity_external_cu_per_second=7200.,
       cpu_unit_conversion_time_invariant=True,
       nominal_rate_req_s=len([a for tape in tapes for a in tape])/(PERIOD*len(tapes)),
       requests=req,completed=completed,timed_out=timed,
       mean_penalized_e2e_ms=1000*pen/req if req else None,
       mean_completed_e2e_ms=mean_success,
       total_reward_raw=sum(r['reward_raw'] for r in ordered),
       total_holding_cost=sum(r['holding_cost'] for r in ordered),
       total_switch_cost=sum(r['switch_cost'] for r in ordered),
       worst_reward_raw=min(r['reward_raw'] for r in ordered),
       severe_windows=sum(r['reward_raw']<=-20 for r in ordered),
       physical_conservation_error=err,capacity_error=cap,
       maximum_retained_requests=runner.max_retained_requests,
       actual_wall_seconds=time.perf_counter()-began,
       original_reward_windows=ordered,period_execution=periods,
       final_downlink_included=False,migration_preparation_included=False)


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    structure=structural()
    (out/'structural.json').write_text(json.dumps(structure,indent=2)+'\n')
    if args.structural_only:
        print('V1 STRUCTURAL '+json.dumps(structure),flush=True)
        return
    if not (0<args.rate<=20) or args.periods!=2:
        raise ValueError('Validation is preregistered for two full physical macros and <=20 req/s')
    source=world(args.seed)
    tapes, hashes,meta=tape_source(source,args.rate,PERIOD*args.periods,
                               args.scenario,args.seed+41)
    (out/'arrival_identity.json').write_text(json.dumps(dict(meta=meta,tapes=hashes,
          counts=list(map(len,tapes))),indent=2)+'\n')
    runs=[]
    for arm in args.arms:
        try:
            x=run_arm(arm,tapes,hashes,out,args.seed)
            runs.append(x)
            (out/(arm+'.json')).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
        except BaseException as exc:
            (out/(arm+'.FAILED')).write_text(repr(exc)+'\n')
            raise
    by={r['arm']:r for r in runs}
    result=dict(status='physical_run_finished',source=meta,
       structural=structure,period_hashes=hashes,arms=runs,
       same_count_mean_penalized_e2e_B_minus_A_ms=(by['B']['mean_penalized_e2e_ms']-
           by['A']['mean_penalized_e2e_ms'] if 'A' in by and 'B' in by else None),
       extra_replicas_raw_reward_PLUS_minus_A=(by['PLUS']['total_reward_raw']-
           by['A']['total_reward_raw'] if 'A' in by and 'PLUS' in by else None),
       dynamic_raw_reward_A_TO_B_minus_A=(by['A_TO_B']['total_reward_raw']-
           by['A']['total_reward_raw'] if 'A' in by and 'A_TO_B' in by else None),
       not_proven=['168_macro_periods_at_nominal_load','full2500to4500_active_user_lifecycle',
          'physical_final_result_downlink','cold_start_migration_image_transfer',
          'any_learned_D/S/T_convergence'])
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('V1 RESULTS '+json.dumps(dict(scenario=args.scenario,rate=args.rate,
          arms=[dict(arm=x['arm'],reward=x['total_reward_raw'],
            e2e_ms=x['mean_penalized_e2e_ms'],timeout=x['timed_out']) for x in runs]),
          ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--structural-only',action='store_true')
    p.add_argument('--rate',type=float,default=20.)
    p.add_argument('--scenario',choices=['stable','gradual'],default='stable')
    p.add_argument('--periods',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261210)
    p.add_argument('--arms',nargs='+',default=['A','B','PLUS','A_TO_B'],
                   choices=['A','B','PLUS','A_TO_B'])
    run(p.parse_args())


if __name__=='__main__':
    main()