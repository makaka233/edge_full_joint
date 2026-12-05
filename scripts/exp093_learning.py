"""EXP093 stages B/C: reuse EXP081's real optimizers, replay and checkpoint loop.

Only the scoped world/fixed-case callbacks differ. No old register/train is run.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import numpy as np
import torch
from scripts import exp093_run as r
from scripts import exp081_run as old
from edge_joint import adaptive_runner as runner
from edge_joint.adaptive_training import components, episode, model, load_model, PeriodUpdates, update, RolloutControl
from edge_joint.adaptive_storage import publish, random_state, restore_random, RunFiles, run_lock
from scripts.exp090_run import statistics
from scripts.exp055_joint import projection_matches


def case(seed,part,index,slots=8):
    return dict(id=f'{part}.{seed}.{index:03d}',seed=seed,index=index,part=part,slots=slots,
        split='train' if part in ('train','smoke','timing_train') else 'fixed' if part=='fixed' else 'holdout',
        **{k:r.key(part,seed,index,k) for k in ('population','scene','decoder')})


def register():
    contract=r.register();decision=r.read(r.ROOT/'environment_freeze.json')
    if decision['selected'] is None:raise RuntimeError('Calibration has not established the registered physical premises')
    candidate=next(c for c in contract['config']['candidates'] if c['id']==decision['selected'])
    cases=[case(s,part,i,slots) for s in r.SEEDS for part,n,slots in
           [('train',630,8),('fixed',4,8),('final',2,168),('smoke',1,8)] for i in range(n)]
    cases += [case(r.SEEDS[0],'timing_train',i,168) for i in range(4)]+[case(r.SEEDS[0],'timing_test',0,168)]
    cases += [dict(**case(s,'diagnostic',i,36),family=f,candidate=candidate['id']) for s in r.SEEDS for i,f in enumerate(('stable','transient','persistent'))]
    keys=[c[k] for c in cases for k in ('population','scene','decoder')]
    oldkeys={v for c in contract['cases'] for k,v in c.items() if k in ('population','scene','decoder')}
    def prior_keys(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(v,int):oldkeys.add(v)
                prior_keys(v)
        elif isinstance(value,list):
            for v in value:prior_keys(v)
    for p in [r.ROOT.parent/f'EXP{n}/{name}' for n in (86,87,88,89,90,91) for name in ('protocol.json','case_registry.json','research_contract.json')]:
        if p.exists():prior_keys(r.read(p))
    assert len(keys)==len(set(keys)) and not set(keys)&oldkeys
    plan=dict(candidate=candidate,cases=cases,environment_identity=r.fp(contract),
        checkpoints=[0,63,126,252,378,504,630],joint_updates=[630,40320],
        physical=dict(train=10080,smoke=8,fixed=448,final_initial_last=1344,final_24h_keep=672,diagnostic_max=360,
                      T_max=2016,eval_cap=3000,total_active_seconds=43200),
        timing=dict(ds_seed=20261113,endpoint='last',worlds=4,updates_per_world=334,updates_total=1336,
                    lambda_value=1.,lambda_is_fixed_positive=True,gamma=1.,input_dim=54,relative_e2e_tolerance=.01,
                    independent_test_worlds=1,physical_plan=1512,hard_time_seconds=7200),
        ds_quality='Both seeds: independent final last mean reward > initial and task E2E < initial; last task E2E <= .45s; no added censored/dropped/terminal/severe; retain all fixed/best/last evidence',
        source_dependencies=r.dependencies(),implementation={p:r.digest(p) for p in ['scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp093_timing.py','scripts/exp093_pipeline.py', 'research/EXP093/LEARNING_PROTOCOL.md']})
    dest=r.ROOT/'learning_plan.json'
    if dest.exists():
        saved=r.read(dest)
        if saved!=plan:
            before={k:v for k,v in saved.items() if k!='implementation'}
            after={k:v for k,v in plan.items() if k!='implementation'}
            assert before==after,'Frozen scientific protocol/environment changed'
            revisions=r.read(r.ROOT/'engineering_revisions.json')
            assert any(v['original_implementation']==saved['implementation'] and v['executing_implementation']==plan['implementation'] for v in revisions),'Undeclared execution source change'
            # Preserve algorithm/data/cache identity. Execution hashes and exact
            # engineering diff are separately recorded, never represented as old code.
        return saved
    else:r.write(dest,plan)
    return plan


def write_event(stage,run,p,kind,**kw):
    r.ROOT.mkdir(parents=True,exist_ok=True)
    counter_path=r.ROOT/'physical_counts.json'
    counters=r.read(counter_path) if counter_path.exists() else dict(attempted={},completed={},events=0,tail_seconds_attempted=0)
    group='timing' if stage=='timing' or run.startswith('timing.') else stage
    if kind=='start':
        if (r.ROOT/'PAUSE_REQUESTED').exists() and stage!='train':
            raise RuntimeError('Pause requested; incomplete evaluation will be explicitly counted if replayed')
        count=counters['attempted'];total=sum(count.values())
        if total>=10080+8+3000+2016 or (group=='timing' and count.get(group,0)>=2016) or (group in ('evaluation','diagnostic') and sum(count.get(k,0) for k in ('evaluation','diagnostic'))>=3000):
            raise RuntimeError('Registered physical budget exhausted; no automatic expansion')
        count[group]=count.get(group,0)+1
        counters['tail_seconds_attempted']+=kw.get('tail_seconds',0)
    else:
        counters['completed'][group]=counters['completed'].get(group,0)+1;counters['events']+=kw.get('events',0)
    r.write(counter_path,counters)
    record=dict(at=r.now(),stage=stage,run=run,period=p,kind=kind,**kw)
    with (r.ROOT/'physical_attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
    r.write(r.ROOT/'learning_progress.json',record)


def boundary_monitor(stage,run,slots=8):
    holder={};starts={};ticks={}
    def cb(e,sim,p,phase):
        if phase=='start':
            starts[p]=sim.events if sim else 0;ticks[p]=time.perf_counter()
            write_event(stage,run,p,'start',tail_seconds=8 if p==slots else 0)
        else:
            write_event(stage,run,p,'end',events=sim.events-starts[p],seconds=time.perf_counter()-ticks[p],inflight=sim.active_requests)
            holder['sim']=sim
    return cb,holder


def attach_real_completions(rows,sim):
    for row in rows:
        qs=[q for q in sim.requests if row['start']<=q.arrival.time<row['end'] and q.finish is not None]
        row['true_completed']=len(qs);row['true_completed_sum']=sum(q.finish-q.arrival.time for q in qs)
    ledger=[dict(id=q.id,arrival=q.arrival.time,service=q.arrival.service,access=q.arrival.access,finish=q.finish) for q in sim.requests]
    return ledger


def frozen_rollout(plan,c,d,s,g,cfg,policy,run):
    path=r.ROOT/f'evaluation/{run}.json';before=r.hashes(d,s)
    identity=r.fp(dict(plan=r.fp(plan),case=c,weights=before,policy=policy))
    if path.exists():
        data=r.read(path);assert data['identity']==identity;return data
    e=r.world(c,plan['candidate']);bound,holder=boundary_monitor('evaluation',run,c['slots'])
    cycle={'2h':1,'24h':12,'keep':0}[policy]
    def timing(*args):return cycle>0 and (args[4]-1)%cycle==0
    original_rng=random_state();actions=s.actions
    tick=time.perf_counter()
    with torch.no_grad():
        rows=episode(replace(cfg,freeze_ds=True,periods=c['slots']),e,d,s,g,c['scene'],c['split'],0,
            timing_policy=timing,control=RolloutControl(environment_seed=c['population'],sample_d=False,epsilon=0,
                fixed_decoder_key=c['decoder']),boundary=bound,profile=True,simulator_factory=r.ForkableMeasuredSimulator)[0]
    ledger=attach_real_completions(rows,holder['sim']);s.actions=actions;restore_random(original_rng)
    assert before==r.hashes(d,s)
    m=statistics(rows,ledger,holder['sim'].active_requests)
    m['holding_intervals']['actual_changes_per_day']=m['changes']/(c['slots']/12)
    data=dict(identity=identity,case=c,policy=policy,weights=before,rows=rows,ledger=ledger,metrics=m,seconds=time.perf_counter()-tick)
    r.write(path,data);return data


def smoke(plan):
    dest=r.ROOT/'smoke.json'
    if dest.exists():return r.read(dest)
    seed=r.SEEDS[0];cfg=r.settings(seed);c=case(seed,'smoke',0)
    d,s,opt,replay,g,gopt=components(cfg);initial=r.hashes(d,s)
    assert not len(replay) and not opt.state and not s.optimizer.state and s.updates==0
    env=r.world(c,plan['candidate']);up=PeriodUpdates(cfg,s,replay,1);audit={};offset=torch.zeros(8)
    original_s_update=s.update;s_seconds=[0.]
    def timed_s_update(*args,**kwargs):
        start=time.perf_counter()
        try:return original_s_update(*args,**kwargs)
        finally:s_seconds[0]+=time.perf_counter()-start
    s.update=timed_s_update
    cb,holder=boundary_monitor('smoke',c['id']);tick=time.perf_counter()
    rows,credit,transitions=episode(cfg,env,d,s,g,c['scene'],'train',1,
        control=RolloutControl(environment_seed=c['population'],decoder_seed=c['decoder']),period_updates=up,d_audit=audit,
        boundary=cb,profile=True,simulator_factory=r.ForkableMeasuredSimulator)
    update_tick=time.perf_counter()
    changes=update(cfg,d,s,opt,replay,g,gopt,rows,credit,transitions,1,0,period_updates=up,d_audit=audit,d_credit_offset=offset)
    d_seconds=time.perf_counter()-update_tick
    assert changes['d_updates']==1 and changes['s_updates']==64 and changes['d_change']>0 and changes['s_change']>0
    after=r.hashes(d,s);assert initial['D']!=after['D'] and initial['S_online']!=after['S_online']
    # Discarded smoke copies exercise serialization without touching formal states.
    from edge_joint.inventory_joint import replay_snapshot,restore_replay
    state=dict(d=d.state_dict(),s=s.state_dict(),d_optimizer=opt.state_dict(),replay=replay_snapshot(replay),rng=random_state())
    save_tick=time.perf_counter();publish(r.ROOT/'smoke_resume.pt',state);save_seconds=time.perf_counter()-save_tick
    loaded=torch.load(r.ROOT/'smoke_resume.pt',weights_only=True,map_location='cpu')
    dd,ss,oo,rr,_,_=components(cfg);dd.load_state_dict(loaded['d']);ss.load_state_dict(loaded['s']);oo.load_state_dict(loaded['d_optimizer']);restore_replay(rr,loaded['replay']);restore_random(loaded['rng'])
    assert r.hashes(dd,ss)==after and len(rr)==len(replay)
    physical=sum(z['profile']['physical_seconds'] for z in rows)
    seconds=time.perf_counter()-tick
    record=dict(status='complete',seconds=seconds,gs=8,D_updates=1,S_updates=64,T_updates=0,formal=False,
        physics_seconds=physical,D_update_seconds=d_seconds,S_update_seconds=s_seconds[0],other_seconds=max(0,seconds-physical-d_seconds-save_seconds-s_seconds[0]),
        checkpoint_save_seconds=save_seconds,initial=initial,after=after,changes=changes,rows=rows,
        timing_note='S updates occur at physical boundaries; residual includes S optimization, decoder, bookkeeping and verification.')
    r.write(dest,record);return record


@contextmanager
def scoped_recipe(plan,seed):
    """Use original optimizer/checkpoint runner with only registered data callbacks."""
    old_fixed,old_seed,old_episode=runner.fixed,runner.stable_seed,runner.episode
    train_cases={c['scene']:c for c in plan['cases'] if c['seed']==seed and c['part']=='train'}
    fixed_cases=[c for c in plan['cases'] if c['seed']==seed and c['part']=='fixed']
    def seed_fn(*args):
        if len(args)==4 and args[:3]==('EXP019',seed,'train-scene'):return case(seed,'train',args[3]-1)['scene']
        return old_seed(*args)
    def factory(_seed,scene,split):
        if (r.ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at consistent episode boundary; resume_latest preserved')
        return r.world(train_cases[scene],plan['candidate'])
    def fixed(cfg,d,s,g,index,**unused):
        rows=[row for c in fixed_cases for row in frozen_rollout(plan,c,d,s,g,cfg,'2h',f'fixed.{seed}.gs{index*8}.{c["index"]}')['rows']]
        for row in rows:row['episode']=index
        return rows
    def training_episode(cfg,e,d,s,g,scene,split,index,**kwargs):
        c=train_cases[scene];cb,holder=boundary_monitor('train',c['id'])
        output=old_episode(cfg,e,d,s,g,scene,split,index,
            control=RolloutControl(environment_seed=c['population'],decoder_seed=c['decoder']),boundary=cb,**kwargs)
        attach_real_completions(output[0],holder['sim']);return output
    runner.fixed=fixed;runner.stable_seed=seed_fn;runner.episode=training_episode
    try:yield factory
    finally:runner.fixed=old_fixed;runner.stable_seed=old_seed;runner.episode=old_episode


def train_seed(plan,seed):
    torch.set_num_threads(1);cfg=replace(r.settings(seed),eval_every=100000)
    out=RunFiles(r.ROOT/f'seed{seed}',nested=True)
    origin={}
    def initial(state):
        assert state['origin']=={'kind':'random'} and not state['replay']['columns']
        assert not state['d_optimizer']['state'] and not state['s']['optimizer']['state'] and state['s']['updates']==0
        origin.update(D=old.weights_digest(state['d']),S_online=old.weights_digest(state['s_online']),S_target=old.weights_digest(state['s']['target']))
        publish(out/'initial.pt',state);r.write(out/'initial.json',dict(origin='random',hashes=origin,config=asdict(cfg)))
    with run_lock(out),scoped_recipe(plan,seed) as factory:
        for target in plan['checkpoints'][1:]:
            resume=out/'resume_latest.pt'
            if resume.exists() and runner.read_checkpoint(resume)['episode']>=target:continue
            runner.train(cfg,out,target,resume=resume.exists(),world_factory=factory,
                simulator_factory=r.ForkableMeasuredSimulator,environment_id=r.fp(plan),initial_snapshot=initial)
        full=runner.read_checkpoint(out/'resume_latest.pt');last=runner.read_checkpoint(out/'last.pt')
        assert (full['episode'],full['d_updates'],full['s']['updates'])==(630,630,40320)
        assert full['origin']=={'kind':'random'} and projection_matches(last,full)
        origin=r.read(out/'initial.json')['hashes']
        assert origin['D']!=old.weights_digest(last['d']) and origin['S_online']!=old.weights_digest(last['s_online'])
        r.write(out/'proof.json',dict(complete=True,gs=5040,D_updates=630,S_updates=40320,T_updates=0,
            best_gs=runner.read_checkpoint(out/'best.pt')['episode']*8,seconds=full['wall_seconds'],
            files={k:r.digest(out/f'{k}.pt') for k in ('initial','best','last','resume_latest')},plan=r.fp(plan)))


def evaluate_seed(plan,seed):
    cfg=r.settings(seed);checks=[]
    for c in [x for x in plan['cases'] if x['seed']==seed and x['part']=='final']:
        results={}
        for endpoint in ('initial','last'):
            d,s,_,_,g,_=components(cfg)
            saved=runner.read_checkpoint(r.ROOT/f'seed{seed}/{endpoint}.pt');load_model(saved,d,s,g)
            s.target.load_state_dict(saved['s_online'])
            results[endpoint]=frozen_rollout(plan,c,d,s,g,cfg,'2h',f'final.{seed}.{c["index"]}.{endpoint}.2h')
            if endpoint=='last' and c['index']==0:
                for rule in ('24h','keep'):frozen_rollout(plan,c,d,s,g,cfg,rule,f'final.{seed}.{c["index"]}.last.{rule}')
        old.same_flow(results['initial']['rows'],results['last']['rows'])
        checks.append({name:val['metrics'] for name,val in results.items()})
    good=all(b['task_e2e']<a['task_e2e'] and b['reward']>a['reward'] and b['task_e2e']<=.45
             and all(b[k]<=a[k] for k in ('severe','censored','dropped','terminal')) for a,b in [(c['initial'],c['last']) for c in checks])
    r.write(r.ROOT/f'seed{seed}/quality.json',dict(qualified=good,scenes=checks,thresholds='registered learning_plan, no endpoint selection'))


def diagnostic(plan,seed):
    cfg=r.settings(seed);d,s,_,_,g,_=components(cfg)
    saved=runner.read_checkpoint(r.ROOT/f'seed{seed}/last.pt');load_model(saved,d,s,g);s.target.load_state_dict(saved['s_online'])
    for c in [x for x in plan['cases'] if x['seed']==seed and x['part']=='diagnostic']:
        r.calibration_worker(c['id'],registered_case=c,frozen_model=(replace(cfg,freeze_ds=True),d,s,g),formal=True)


def estimate(plan):
    record=smoke(plan);physical_per_gs=record['physics_seconds']/8
    total_per_gs=record['seconds']/8
    # Evaluation estimate is separately timed in one already-budgeted GS0 case.
    seed=r.SEEDS[0];cfg=r.settings(seed);d,s,_,_,g,_=components(cfg)
    c=next(x for x in plan['cases'] if x['seed']==seed and x['part']=='fixed')
    evaluation=frozen_rollout(plan,c,d,s,g,cfg,'2h',f'fixed.{seed}.gs0.{c["index"]}')
    eval_per_gs=evaluation['seconds']/8
    remaining_train=10080;eval_gs=2824-8;T_gs=1512
    nominal=remaining_train*total_per_gs+(eval_gs+T_gs)*eval_per_gs
    # Explicit uncertainty, not a promise based on frozen EXP091 throughput.
    low=nominal;high=nominal*1.5
    result=dict(at=r.now(),smoke=record['seconds'],physical_per_gs=physical_per_gs,joint_per_gs=total_per_gs,
        evaluation_per_gs=eval_per_gs,planned_remaining_gs=dict(train=remaining_train,evaluation=eval_gs,T=T_gs),
        nominal_seconds=low,upper_seconds=high,within_12h=high<43200,
        caveat='Single fresh short world does not rule out later load or host slowdown; hard active-time budget remains authoritative.')
    r.write(r.ROOT/'estimate.json',result);return result


def worker(job,seed):
    plan=register();torch.set_num_threads(1)
    if job=='estimate':estimate(plan)
    elif job=='train':train_seed(plan,seed)
    elif job=='evaluate':evaluate_seed(plan,seed)
    elif job=='diagnostic':diagnostic(plan,seed)
    else:raise ValueError(job)
