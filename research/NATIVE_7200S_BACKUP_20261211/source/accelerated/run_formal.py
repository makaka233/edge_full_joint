"""EXP112 UserPlan + P7/P8 schedule, exact 7200s native P9 physics.

This is a TRAINING FLOW SEMANTICS port, not new simulator configuration or
RL optimization. Original P7 updates 1x/GS; P8 warmup32, T interval8,
D credit interval8 starting at nonbootstrap GS1. No early fake terminal.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,csv,hashlib,json,os,random,shutil,tempfile,time
try:
    import resource
except ImportError:
    resource=None
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from native_bridge import Runner,NATIVE_LIBRARY_PATH
from formal_userplan import make_plan
from formal_demand import FormalDemand,H
from formal_observation import placement_features,timing_observation,STAGE_SERVICE,WORK
from strict_agents import StrictS,StrictP8,decode_scores_original
from deployment_resources import holding_cost,switch_cost,legal

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='EXP112-P7-P8-native-formal-flow-v4-registered-arrival-law'
SOURCES=['native_exact.cpp','native_api.cpp','scenario.hpp','native_bridge.py',
         'formal_agents.py','formal_demand.py','formal_userplan.py',
         'strict_agents.py','formal_observation.py','run_formal.py','native_paths.py']

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def code_identity():
    out={name:digest(Path(__file__).with_name(name)) for name in SOURCES}
    out[NATIVE_LIBRARY_PATH.name]=digest(NATIVE_LIBRARY_PATH)
    out.update({name:digest(ROOT/name) for name in
        ['configs/exp112_lifecycle.json','configs/exp086_long_demand.json',
         'physical_inputs.json','deployment_resources.py']})
    return out

def original_p6_s_epsilon(p):
    """Original P6/P7 S exploration schedule: 0.25 -> 0.05 in 5040 GS."""
    return max(.05,.25-.20*min(1.,int(p)/5040.))

def create_rows(demand,rng,p,cursor,arrival_mode='source-thinning'):
    if arrival_mode=='source-thinning':
        generated=demand.arrivals(p*H,(p+1)*H,rng)
    elif arrival_mode=='poisson-batched':
        generated=demand.arrivals_batched_exact_law(p*H,(p+1)*H,rng)
    else:raise ValueError('Unknown registered arrival mode')
    return [dict(arrival=r.time,id=cursor+i,user=r.user,access=r.access,service=r.service)
            for i,r in enumerate(generated)]

def save_cp(folder,seed,next_period,steps,mode,runstate,runner,*,keep=2):
    root=folder/f'seed{seed}_checkpoints';root.mkdir(exist_ok=True,parents=True)
    final=root/f'gs{next_period:05d}'
    if final.exists():raise RuntimeError('Refusing to overwrite a committed training checkpoint')
    tmp=Path(tempfile.mkdtemp(prefix='.pending_',dir=root))
    try:
        runner.save_physical(tmp/'physical.bin')
        runstate['next_period']=next_period
        runstate['python_rng']=random.getstate()
        runstate['torch_rng']=torch.get_rng_state()
        runstate['numpy_rng']=np.random.get_state()
        torch.save(runstate,tmp/'learner.pt')
        manifest=dict(schema=SCHEMA,seed=seed,next_period=next_period,total_periods=steps,
             lifecycle_mode=mode,arrival_mode=runstate['arrival_mode'],advance_chunk_seconds=runstate['advance_chunk_seconds'],code_sha256=code_identity(),physical_time=runner.time,
             physical_verify=runner.verify(),
             files={name:digest(tmp/name) for name in ['physical.bin','learner.pt']})
        if manifest['physical_verify']['code']!=0:raise RuntimeError('Physical conservation failure')
        (tmp/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        tmp.rename(final)
        for old in sorted(root.glob('gs[0-9]*'))[:-keep]:shutil.rmtree(old)
        return final
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise

def load_cp(path,seed,steps,mode,arrival_mode,advance_chunk_seconds):
    path=Path(path);manifest=json.loads((path/'manifest.json').read_text())
    if (manifest['schema'],manifest['seed'],manifest['total_periods'],manifest['lifecycle_mode']) != (SCHEMA,seed,steps,mode):
        raise RuntimeError('Checkpoint identity mismatch')
    if manifest.get('arrival_mode')!=arrival_mode:raise RuntimeError('Checkpoint arrival-law identity mismatch')
    if manifest.get('advance_chunk_seconds')!=advance_chunk_seconds:raise RuntimeError('Checkpoint physical-call partition mismatch')
    if manifest['code_sha256']!=code_identity():raise RuntimeError('Code/physical input changed since checkpoint')
    for name,sha in manifest['files'].items():
        if digest(path/name)!=sha:raise RuntimeError('Checkpoint file corrupted: '+name)
    # Only use self-generated, trusted pickled project states.
    state=torch.load(path/'learner.pt',map_location='cpu',weights_only=False)
    runner=Runner('A');runner.restore_physical(path/'physical.bin')
    if abs(runner.time-state['next_period']*H)>1e-8:raise RuntimeError('Physical clock split-brain')
    if runner.verify()['code']!=0:raise RuntimeError('Restored physical state invalid')
    random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'])
    np.random.set_state(state['numpy_rng'])
    return state,runner

def training(seed,steps,out,mode='variable',*,stop_after=None,resume=None,checkpoint_interval=8,traffic_scale=1.0,arrival_mode="source-thinning",advance_chunk_seconds=300):
    torch.set_num_threads(1)
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    if steps<1 or steps>336:raise ValueError('Continuous engineering acceptance supports 1..336 GS')
    if stop_after is not None and not 0<stop_after<=steps:raise ValueError('Bad stop-after GS')
    if (not isinstance(advance_chunk_seconds,int) or advance_chunk_seconds<0
            or (advance_chunk_seconds and 7200%advance_chunk_seconds)):
        raise ValueError('Physical chunk must be zero or a positive integer divisor of 7200')
    start=time.perf_counter()
    if resume:
        st,r=load_cp(resume,seed,steps,mode,arrival_mode,advance_chunk_seconds)
        p0=st['next_period'];s=st['s'];d=st['d'];dem=st['demand']
        rng=np.random.default_rng();rng.bit_generator.state=st['traffic_rng']
        if st['demand'].rate_scale!=traffic_scale:raise RuntimeError('Changed diagnostic traffic scale on resume')
        if st['arrival_mode']!=arrival_mode:raise RuntimeError('Changed arrival law on resume')
        if st['advance_chunk_seconds']!=advance_chunk_seconds:raise RuntimeError('Changed exact advance partition on resume')
        required_horizon=max(182,steps+14)
        if st['demand'].plan.horizon!=required_horizon:raise RuntimeError('Changed continuous UserPlan horizon on resume')
        layout=st['layout'];open_periods=st['open_periods']
        history=st['history'];engine_history=st['engine_history'];cursor=st['cursor']
        initial=st['initial'];initial_s=st['initial_s'];initial_d=st['initial_d']
        previous=st['previous'];anchor=st['anchor'];changed=st['changed'];executed=st['executed']
    else:
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        plan=make_plan(seed,mode,training_steps=steps);dem=FormalDemand(plan,seed,rate_scale=traffic_scale)
        rng=np.random.default_rng(seed+9202)
        s=StrictS(seed);d=StrictP8(seed)
        with torch.no_grad():
            init_mean=d.d(placement_features(np.zeros((28,32),bool),dem))
            initial=decode_scores_original(init_mean.numpy())
        initial_s=deepcopy(s.online.state_dict());initial_d=deepcopy(d.d.state_dict())
        assert legal(initial)
        r=Runner('A');r.set_layout(initial)
        r.set_native_s24(s.online,epsilon=original_p6_s_epsilon(0),seed=seed+711,resource_q_prior=True)
        layout=initial.copy();open_periods={};history=[];engine_history=[];cursor=0;p0=0
        previous=None;anchor=None;changed=executed=1
        np.save(out/f'seed{seed}_initial_layout.npy',initial)
        (out/f'seed{seed}_userplan.json').write_text(json.dumps(dict(identity=plan.identity,
             seed=plan.seed,mode=plan.mode,first=plan.audit(1),
             preview=[plan.audit(i) for i in range(1,min(14,plan.horizon)+1)]),indent=2)+'\n')
    end=steps if stop_after is None else min(steps,stop_after)
    if p0>end or (p0==end and p0!=steps):
        raise ValueError('Resume/stop window empty')
    # A crash after the final physical-GS checkpoint but before the 1.5s
    # deadline tail must still permit safe, lossless finalization on resume.
    for p in range(p0,end):
        if dem.period!=p+1:raise RuntimeError('Demand/physical macro clocks diverged')
        node=dem.node_demand(p*H,(p+1)*H)
        old=layout.copy()
        if p==0:
            candidate=layout.copy();action='BOOTSTRAP'
        else:
            candidate=d.propose(placement_features(layout,dem),p)
            obs=timing_observation(r,layout,candidate,dem,previous,anchor,changed,executed)
            decision=d.decide(obs,p)
            action='REDEPLOY' if decision else 'KEEP'
            d.observe_decision(p,action,obs,candidate,layout)
            if action=='REDEPLOY':
                executed=p+1
                if not np.array_equal(candidate,layout):
                    layout=candidate.copy();r.set_layout(layout)
                    changed=p+1;anchor=node.copy()
        if p==0:anchor=node.copy()
        previous=node.copy()
        open_periods[p]=dict(action=action,old=old,layout=layout.copy())
        r.set_stage_work_rates(node.sum(0)[STAGE_SERVICE]*WORK)
        r.set_training_clock(s.version,p)
        entries=create_rows(dem,rng,p,cursor,arrival_mode);cursor+=len(entries)
        r.arrivals(entries)
        # No representative window: this covers all 7200 seconds exactly.  A
        # segmented advance is physically associative, keeps the SAME C++
        # event queue, and enables bounded-duration progress/diagnostics.
        chunk=advance_chunk_seconds or 7200
        for part_end in range(chunk,7201,chunk):
            at=p*H+part_end
            stamp=time.perf_counter()
            r.advance(at)
            if os.environ.get('PROFILE_NATIVE_CHUNKS')=='1':
                print('PHYSICAL_CHUNK',seed,p,part_end//chunk-1,
                      'wall',round(time.perf_counter()-stamp,4),
                      'active',r.active(),'stats',r.statistics(),flush=True)
        ver=r.verify()
        if ver['code']!=0:raise RuntimeError(f'Physical conservation GS {p}: {ver}')
        sinfo=s.advance_macro(r,p)  # Original P7 exactly 1 update per macro.
        r.set_native_s24(s.online,epsilon=original_p6_s_epsilon(p+1),seed=0,resource_q_prior=True)
        settled=[]
        for j in sorted(open_periods):
            if j>=p:continue
            q=r.macro(j)
            if q is None or q['pending']:continue
            record=open_periods.pop(j)
            score=-(10*q['mean_penalized_s']+holding_cost(record['layout'])+
                    switch_cost(record['old'],record['layout']))
            d.settle(j,record['action'],score)
            history.append(dict(gs=j,reward_raw=score,e2e_penalized_ms=q['mean_penalized_s']*1000,
               arrived=q['arrived'],completed=q['completed'],timed_out=q['timed_out'],
               action=record['action'],replicas=int(record['layout'].sum()),
               reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD'))
            settled.append(j)
        p8=d.finish_period(p)
        # Engineering observability only. These receipts NEVER enter Reward or
        # any agent observation; they are collected after the real GS step.
        metrics=r.statistics();memory=r.memory_receipt()
        rss_max=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) if resource is not None else -1
        engine_history.append(dict(gs=p,arrival_mode=arrival_mode,advance_chunk_seconds=advance_chunk_seconds,physical_s=r.time,arrivals=len(entries),
            active_users=len(dem.plan.active[p]),pending_credits=len(open_periods),
            active_requests=r.active(),S_updates=s.updates,D_updates=d.d_updates,
            T_updates=d.t_updates,heap_size=memory['event_heap_size'],
            ring_capacity=memory['ring_capacity'],
            queued_arrival_records=memory['queued_arrival_records'],
            events=metrics['events'],stale_events=metrics['stale'],rss_max_kib=rss_max,
            conservation_error=ver['conservation_error'],
            capacity_error=ver['capacity_error']))
        if p+1<steps:dem.advance()
        if (p+1)%checkpoint_interval==0 or p+1==end:
            st=dict(s=s,d=d,demand=dem,arrival_mode=arrival_mode,advance_chunk_seconds=advance_chunk_seconds,traffic_rng=rng.bit_generator.state,
                layout=layout,initial=initial,initial_s=initial_s,initial_d=initial_d,
                open_periods=open_periods,history=history,engine_history=engine_history,cursor=cursor,
                previous=previous,anchor=anchor,changed=changed,executed=executed)
            checkpoint=save_cp(out,seed,p+1,steps,mode,st,r)
        print('GS',seed,p,'users',len(dem.plan.active[p]),'requests',len(entries),
              'settled',settled,'S',s.updates,'D',d.d_updates,'T',d.t_updates,
              'KEEP',d.keep_count,'REDEPLOY',d.redeploy_count,
              'pending',len(open_periods),'elapsed_s',round(time.perf_counter()-start,2),flush=True)
    engine_columns=['gs','arrival_mode','advance_chunk_seconds','physical_s','arrivals','active_users','pending_credits',
        'active_requests','S_updates','D_updates','T_updates','heap_size',
        'ring_capacity','queued_arrival_records','events','stale_events',
        'rss_max_kib','conservation_error','capacity_error']
    # Preserve exactly one physical-chronology row for every completed GS.
    # This CSV is operational evidence and intentionally separate from Reward.
    with (out/f'seed{seed}_engineering.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,engine_columns);w.writeheader();w.writerows(engine_history)
    if end<steps:
        result=dict(status='PAUSED',seed=seed,gs=end,checkpoint=str(checkpoint),
                    physical_seconds=r.time,elapsed=time.perf_counter()-start)
        (out/f'seed{seed}_status.json').write_text(json.dumps(result,indent=2)+'\n')
        r.close();return result
    # Add genuine next-period arrivals during last old-request deadline tail.
    dem.advance()
    # The next-period exogenous demand is revealed before admitting tail
    # arrivals, exactly as it would be in a continuing GS. No new policy
    # update is performed during this terminal accounting extension.
    next_demand=dem.node_demand(steps*H,(steps+1)*H)
    r.set_stage_work_rates(next_demand.sum(0)[STAGE_SERVICE]*WORK)
    tail=(dem.arrivals(steps*H,steps*H+1.50001,rng) if arrival_mode=='source-thinning'
          else dem.arrivals_batched_exact_law(steps*H,steps*H+1.50001,rng))
    r.arrivals([dict(arrival=q.time,id=cursor+i,user=q.user,access=q.access,service=q.service)
                for i,q in enumerate(tail)])
    r.advance(steps*H+1.50001)
    for j,record in sorted(open_periods.items()):
        q=r.macro(j)
        if q is None or q['pending']:raise RuntimeError('Unsettled arrival-owned original Reward')
        score=-(10*q['mean_penalized_s']+holding_cost(record['layout'])+
                switch_cost(record['old'],record['layout']))
        d.settle(j,record['action'],score)
        history.append(dict(gs=j,reward_raw=score,e2e_penalized_ms=q['mean_penalized_s']*1000,
            arrived=q['arrived'],completed=q['completed'],timed_out=q['timed_out'],
            action=record['action'],replicas=int(record['layout'].sum()),
            reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD'))
    # This is not a GS update or fake T terminal: simply allow factual last
    # scores to be admitted. A true T horizon terminal exists only at 168 GS.
    d._admit_t(steps-1)
    final_verify=r.verify()
    if final_verify['code']!=0:raise RuntimeError(f'Final deadline-tail physics invalid: {final_verify}')
    final_physical_seconds=r.time
    r.close()
    history.sort(key=lambda x:x['gs'])
    if [e['gs'] for e in history]!=list(range(steps)):raise RuntimeError('Missing/duplicate original GS credit')
    columns=['gs','action','reward_raw','e2e_penalized_ms','arrived','completed','timed_out','replicas','reward_source']
    with (out/f'seed{seed}_raw.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,columns);w.writeheader();w.writerows(history)
    torch.save(dict(early_S=initial_s,late_S=deepcopy(s.online.state_dict()),
         early_D=initial_d,late_D=deepcopy(d.d.state_dict()),
         early_layout=initial,late_layout=layout),out/f'seed{seed}_evaluation.pt')
    np.save(out/f'seed{seed}_final_layout.npy',layout)
    result=dict(status='DONE',seed=seed,gs=steps,traffic_scale=traffic_scale,arrival_mode=arrival_mode,advance_chunk_seconds=advance_chunk_seconds,model='P7/P8_source_timing_native',
        userplan_identity=dem.plan.identity,plan_periods=dem.plan.horizon,
        requests=sum(x['arrived'] for x in history),timeouts=sum(x['timed_out'] for x in history),
        final_physical_seconds=final_physical_seconds,final_physics_verify=final_verify,
        peak_event_heap=max((x['heap_size'] for x in engine_history),default=0),
        peak_active_requests=max((x['active_requests'] for x in engine_history),default=0),
        peak_rss_kib=max((x['rss_max_kib'] for x in engine_history),default=-1),
        S_steps=s.updates,D_steps=d.d_updates,T_steps=d.t_updates,
        D_executions=d.redeploy_count,T_keep=d.keep_count,
        raw_rewards=[x['reward_raw'] for x in history],
        e2e_ms=[x['e2e_penalized_ms'] for x in history],
        runtime_s=time.perf_counter()-start,
        note='Engineering integration only; not convergence or optimized physics')
    (out/f'seed{seed}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[13,14])
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--mode',choices=['variable','stable','grow','decline'],default='variable')
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'trial')
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--checkpoint-every',type=int,default=8)
    parser.add_argument('--advance-chunk-seconds',type=int,default=300,
        help='Exact continuous 7200-second physical execution partition; 0 uses one native call')
    parser.add_argument('--arrival-mode',choices=['source-thinning','poisson-batched'],default='source-thinning',
        help='Source path or registered exactly-in-law constant-rate Poisson acceleration (not same RNG trace)')
    parser.add_argument('--traffic-scale',type=float,default=1.,help='Engineering diagnostics only; 1.0 is the frozen official 20rps configuration')
    args=parser.parse_args()
    if args.resume and len(args.seeds)!=1:parser.error('--resume needs exactly one seed')
    result=[]
    for seed in args.seeds:
        result.append(training(seed,args.steps,args.output,args.mode,
            stop_after=args.stop_after,resume=args.resume,checkpoint_interval=args.checkpoint_every,traffic_scale=args.traffic_scale,
                arrival_mode=args.arrival_mode,advance_chunk_seconds=args.advance_chunk_seconds))
    (args.output/'run_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY',json.dumps([{k:r.get(k) for k in ('seed','gs','status','S_steps','D_steps','T_steps','timeouts')}
                               for r in result]),flush=True)
if __name__=='__main__':main()
