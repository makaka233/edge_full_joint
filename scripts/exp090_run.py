"""EXP090: frozen full-world deployment counterfactuals; no gradient updates."""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import ast
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import platform
from time import perf_counter
import traceback
import cloudpickle
import numpy as np
import torch
from scripts import exp088_run as old
from scripts import exp089_run as prior
from scripts.exp027_cases import fork
from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_storage import atomic, run_lock, RunFiles

ROOT=Path('runs/results/EXP090')
REVIEW=Path('research/EXP090/AI_RESEARCH_REVIEW.md')
BASE='73bbe08f088b66f78a48c1373874cbf6a4835eed'
EPS=(0.,.005,.01,.02)
read,write,digest,fp=old.read,old.write,old.digest,old.fp


def execution_hashes():
    dep=prior.dependencies()
    tree=ast.parse(Path(__file__).read_text(encoding='utf8'))
    nodes=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in ('report','plots','manifest')]
    dep['scripts/exp090_run.py::execution']=sha256(''.join(ast.dump(n,include_attributes=False) for n in nodes).encode()).hexdigest()
    return dep


def identity(contract):return fp(contract)


def old_path(c,policy):
    if policy in ('A','B'):return prior.ROOT/f'evaluation/{c["id"]}.{policy}.json'
    return old.ROOT/f'evaluation/{c["id"]}.{policy}.json'


def cohort_statistics(rows):
    """Reusable additive sufficient statistics, known only at each original deadline."""
    out=[]
    for r in rows:
        cs=float(np.sum(r['completed_delays']));ps=float(np.sum(r['penalized_delays']))
        assert len(r['completed_delays'])==r['completed'] and len(r['penalized_delays'])==r['requests']
        assert np.isclose(ps, r['requests']*(r['e2e_penalized'] or 0.),atol=1e-9)
        out.append(dict(period=r['period'],arrivals=r['requests'],completed_by_deadline=r['completed'],
            censored=r['censored'],dropped=r['drops'],completed_delay_sum=cs,penalized_delay_sum=ps,
            score_available_micro_time=r['end']+8,first_regular_action_with_score=r['period']+2,
            finite_tail_only=r['period']==168,holding=r['holding_cost'],switch=r['switch_cost'],
            actual_change=r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix']))
    return out


def holding(rows):
    points=[r['period'] for r in rows if r['action']=='BOOTSTRAP' or r['active_matrix']!=r['old_matrix']]
    left_censored=rows[0]['action']!='BOOTSTRAP'
    if not points:points=[rows[0]['period']]
    intervals=[2*(b-a) for a,b in zip(points,points[1:])]
    commands=[r['period'] for r in rows if r['action'] in ('BOOTSTRAP','REDEPLOY')]
    return dict(left_censored=left_censored,complete_count=len(intervals),complete_hours=intervals,median=float(np.median(intervals)) if intervals else None,
        mean=float(np.mean(intervals)) if intervals else None,maximum=max(intervals) if intervals else None,
        fraction_2h=intervals.count(2)/len(intervals) if intervals else None,
        ge24=sum(h>=24 for h in intervals),ge48=sum(h>=48 for h in intervals),ge72=sum(h>=72 for h in intervals),
        right_censored_hours=2*(rows[-1]['period']+1-points[-1]),actual_changes_per_day=(len(points)-1)/14,
        change_periods=points,command_periods=commands,
        command_intervals_hours=[2*(b-a) for a,b in zip(commands,commands[1:])])


def statistics(rows,ledger=None,terminal=None):
    cs=np.concatenate([r['completed_delays'] for r in rows]);ps=np.concatenate([r['penalized_delays'] for r in rows])
    # Old caches have no late completions in these four worlds. Never invent a final ledger.
    if ledger is None:
        real=cs if sum(r['censored'] for r in rows)==0 else None
    else:real=np.array([r['finish']-r['arrival'] for r in ledger if r['finish'] is not None])
    n=sum(r['requests'] for r in rows);changed=sum(r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix'] for r in rows)
    command=sum(r['action']=='REDEPLOY' for r in rows)
    return dict(requests=n,completed=len(real) if real is not None else None,
        task_e2e=float(np.mean(real)) if real is not None and len(real) else None,
        task_completed_sum=float(np.sum(real)) if real is not None else None,
        scored_completed=len(cs),scored_completed_e2e=float(np.mean(cs)) if len(cs) else None,
        task_penalized=float(np.mean(ps)),penalized_sum=float(np.sum(ps)),
        p95=float(np.quantile(ps,.95)),p99=float(np.quantile(ps,.99)),
        completed_p99=float(np.quantile(real,.99)) if real is not None and len(real) else None,
        period_mean=float(np.mean([r['e2e_completed'] for r in rows if r['completed']])),
        period_mean_penalized=float(np.mean([r['e2e_penalized'] for r in rows])),
        reward=float(np.mean([r['reward_raw'] for r in rows])),reward_sum=sum(r['reward_raw'] for r in rows),
        discounted_reward=sum(.99**i*r['reward_raw'] for i,r in enumerate(rows)),
        holding=sum(r['holding_cost'] for r in rows),initial=sum(r['switch_cost'] for r in rows if r['action']=='BOOTSTRAP'),
        switch=sum(r['switch_cost'] for r in rows if r['action']!='BOOTSTRAP'),
        total=sum(r['holding_cost']+r['switch_cost'] for r in rows),changes=changed,redeploy=command,
        noop=command-changed,keep=sum(r['action']=='KEEP' for r in rows),bootstrap=sum(r['action']=='BOOTSTRAP' for r in rows),
        censored=sum(r['censored'] for r in rows),censor_rate=sum(r['censored'] for r in rows)/n,
        dropped=sum(r['drops'] for r in rows),terminal=terminal if terminal is not None else rows[-1].get('residual_requests'),
        severe=sum(r['reward_raw']<=-20 for r in rows),worst_reward=min(r['reward_raw'] for r in rows),
        worst_period=min(rows,key=lambda r:r['reward_raw'])['period'],
        cpu_peak=max(sum(v['work_pending'] for v in r['cpu']) for r in rows),
        link_peak=max(sum(v['work_pending'] for v in r['wired']) for r in rows),
        cpu_end=sum(v['work_pending'] for v in rows[-1]['cpu']),link_end=sum(v['work_pending'] for v in rows[-1]['wired']),
        boundary_inflight=rows[-1]['backlog_out'],holding_intervals=holding(rows))


def feasibility(m,b):
    if m['task_e2e'] is None or m['terminal'] is None:raise ValueError('Missing interpretable completion/terminal metric')
    safety=m['censor_rate']<=b['censor_rate'] and m['dropped']<=b['dropped'] and m['terminal']<=b['terminal']
    grid={str(e):bool(safety and m['task_e2e']<=(1+e)*b['task_e2e'] and m['task_penalized']<=(1+e)*b['task_penalized']) for e in EPS}
    historical=grid['0.01'] and m['p99']<=1.01*b['p99'] and m['severe']<=b['severe']
    return dict(epsilon=grid,historical_full_1pct=bool(historical),historical_basic=bool(historical and m['changes']<b['changes'] and m['switch']<b['switch'] and m['total']<=b['total']),
        e2e_percent=100*(m['task_e2e']/b['task_e2e']-1),penalized_percent=100*(m['task_penalized']/b['task_penalized']-1),
        p99_percent=100*(m['p99']/b['p99']-1),total_percent=100*(m['total']/b['total']-1),
        budget_residual={str(e):m['task_completed_sum']-(1+e)*b['task_e2e']*m['completed'] for e in EPS},
        penalty_budget_residual={str(e):m['penalized_sum']-(1+e)*b['task_penalized']*m['requests'] for e in EPS})


def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    oldplan=read(old.ROOT/'protocol.json')['plan'];prev=read(prior.ROOT/'protocol.json')['plan']
    for item in prev['inputs']:
        path=Path(item['path'])
        if not path.exists() or digest(path)!=item['sha256']:raise ValueError(f'Original asset missing or altered: {path}')
    cases=[c for c in oldplan['cases'] if c['part']=='validation'];files=set()
    files.update(Path(x['path']) for x in prev['inputs'])
    files.update(prior.ROOT/n for n in ('protocol.json','manifest.json','outcomes.json','completion_audit.json'))
    files.update(old.env86.ROOT/f'window.{name}.json' for name in ('stable','migration','high'))
    for c in cases:
        files.update(old_path(c,p) for p in ('2h','24h','keep','A','B'))
        files.add(prior.ROOT/f'seed{c["seed"]}/A/updates.json')
    for s in old.SEEDS:
        files.update(prior.ROOT/f'seed{s}/{arm}/{name}' for arm in ('A','B') for name in ('last.pt','resume_latest.pt','updates.json'))
    inputs=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)]
    for x in read(prior.ROOT/'manifest.json')['files']:
        p=Path(x['path'])
        if p in files and digest(p)!=x['sha256']:raise ValueError(f'EXP089 source identity differs: {p}')
    e=old.new_world(cases[0]);cost=e.cost
    contract=dict(version=1,base=BASE,epsilon=list(EPS),cases=cases,models=oldplan['models'],inputs=inputs,
        dependencies=execution_hashes(),protocol_sha256=digest(REVIEW.with_name('PROTOCOL.md')),
        software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,cloudpickle=cloudpickle.__version__,threads=1),
        time=dict(macro_seconds=7200,micro_seconds=24,tail=e.tail,failure_penalty=e.failure_penalty,slots=168),
        cost=dict(**cost,holding_rate_per_hour=cost['holding_weight']/2,macro_hours=2,units='normalized RAM/SSD resource proxy, not energy/currency'),
        runtime=dict(nodes=e.w.nodes.tolist(),stages=e.w.stages.tolist(),users=e.c.users,total_cpu=float(e.w.nodes[:,0].sum()),
            total_ram=float(e.capacity[:,0].sum()),total_ssd=float(e.capacity[:,1].sum()),demand=oldplan['environment'],config=oldplan['effective_ds']),
        primary='Undiscounted full-world task means under reliability constraints, then total resource proxy cost',
        historical='Original full 1% rule including P99 retained; EXP089 historical basic remains 2/4',
        selection='p13 plus earliest maximum max(pressure_old) over KEEP pre-action p25..144, retrospective',
        continuation='one R, then KEEP to original GS168; K shares full KEEP replay',
        budget=dict(max_gs=1872,max_tail_seconds=96,gradient_updates=0,new_training_worlds=0,final_test_opened=False))
    path=ROOT/'research_contract.json'
    if path.exists() and read(path)!=contract:raise ValueError('Registered EXP090 contract changed')
    if not path.exists():write(path,contract);write(ROOT/'input_manifest.json',dict(files=inputs,source=old.env86.source()))
    openings=[]
    for c in cases:
        data=read(old_path(c,'keep'));rr=data['rows']
        pressure=max((r for r in rr if 25<=r['period']<=144),key=lambda r:max(r['timing_audit']['pressure_old']))
        for name,r in [('day',rr[12]),('pressure',pressure)]:
            audit=r['timing_audit'];p=r['period']
            assert audit['age']==2*(p-1)
            openings.append(dict(id=f'{c["id"]}.{name}',case=c,name=name,point=p,age_hours=audit['age'],
                max_pressure=max(audit['pressure_old']),pressure_old=audit['pressure_old'],
                pressure_new=audit['pressure_new'],candidate=r['candidate_matrix'],old=r['old_matrix'],
                observation_hash=fp(r['timing_observation']),source=old_path(c,'keep').as_posix(),source_sha256=digest(old_path(c,'keep')),
                model=contract['models'][str(c['seed'])],contract=identity(contract),
                selection_kind='day-age anchor' if name=='day' else 'retrospective maximum observed pressure; not online rule',
                continuation='KEEP',suffix_gs=169-p,local_horizons=[12,24]))
    reg=dict(openings=openings,contract=identity(contract),planned_keep_gs=672,planned_r_gs=sum(o['suffix_gs'] for o in openings),planned_tail_seconds=96)
    path=ROOT/'opening_manifest.json'
    if path.exists() and read(path)!=reg:raise ValueError('Opening registry changed; cannot swap points')
    if not path.exists():write(path,reg)
    write(ROOT/'runtime.json',dict(contract=identity(contract),models={str(s):old.frozen_hashes(old.frozen(s)) for s in old.SEEDS},source=old.env86.source()))
    return contract


def archive(contract):
    out={};intervals={};cohorts={}
    for c in contract['cases']:
        records={p:read(old_path(c,p)) for p in ('2h','24h','keep','A','B')}
        refs={p:statistics(d['rows']) for p,d in records.items()};base=refs['2h'];table={}
        for p,d in records.items():
            if d['weights']!=contract['models'][str(c['seed'])]['tensors']:raise ValueError('D/S identity differs')
            if [r['trace_sha256'] for r in d['rows']]!=[r['trace_sha256'] for r in records['2h']['rows']]:raise ValueError('Cached flows differ')
            m=refs[p];m.update(feasibility(m,base));m['duplicate_of']='2h' if p=='A' else None
            table[p]=m;intervals[f'{c["id"]}/{p}']=m['holding_intervals'];cohorts[f'{c["id"]}/{p}']=cohort_statistics(d['rows'])
            assert np.isclose(m['reward'],d['metrics']['reward']) and np.isclose(m['p99'],d['metrics']['p99'])
        dims=('task_e2e','total','switch','changes')
        dominance={p:[q for q in table if q!=p and all(table[q][k]<=table[p][k] for k in dims) and any(table[q][k]<table[p][k] for k in dims)] for p in table}
        ranking={str(e):sorted([p for p in table if table[p]['epsilon'][str(e)]],key=lambda p:(table[p]['total'],p)) for e in EPS}
        out[c['id']]=dict(policies=table,strict_pareto_dimensions=dims,dominated_by=dominance,feasible_cost_ranking=ranking)
    all_worlds={p:{str(e):all(d['policies'][p]['epsilon'][str(e)] for d in out.values()) for e in EPS} for p in ('2h','24h','keep','A','B')}
    write(ROOT/'existing_frontier.json',dict(worlds=out,all_worlds_feasible=all_worlds,world_count=4,trained_model_count=2,retrospective_optima_not_online=True))
    write(ROOT/'holding_intervals.json',intervals);write(ROOT/'cohort_statistics.json',cohorts)
    windows={}
    for name in ('stable','migration','high'):
        path=old.env86.ROOT/f'window.{name}.json';d=read(path)
        windows[name]=dict(path=path.as_posix(),sha256=digest(path),arrival_prefix_equal=d['arrival_prefix_equal'],
            arms={k:dict(window=v['window'],cycle=v['cycle'],metrics=v['metrics'],seconds=v['seconds'],age8=v.get('age8_diagnostic')) for k,v in d['arms'].items()})
    write(ROOT/'historical_windows.json',dict(data=windows,new_physical_gs=0,
        limitation='Only three registered short segments; 24/48/96s not proof of 7200s equivalence; end+8 deadline gives early arrivals more observation with longer windows; age8 diagnostics retained'))
    print('EXP090 archive: old full-world metrics recomputed, no physics',flush=True)


def coverage(contract):
    output={}
    for seed in old.SEEDS:
        meta=[];pair_openings=[]
        for wi in range(24):
            d=read(old.ROOT/f'seed{seed}/world{wi:02d}.json');pairs={p['period']:p for p in d['pairs']}
            changed=executed=1
            for row in d['rows']:
                p=row['period']
                if p>1:
                    audit=row['timing_audit'];age=2*(p-changed);cmd=2*(p-executed)
                    if age!=audit['age'] or cmd!=audit['execution_age']:raise AssertionError('Age reconstruction mismatch')
                    item=dict(world=wi,main_gs=row['main_gs'],period=p,age=age,command_age=cmd,pair_id=None,kind='factual')
                    meta.append(item)
                    if p in pairs:
                        pair=pairs[p];pair_openings.append(dict(item,pair_id=pair['id'],kind='pair_opening'))
                        for a in pair['arms']:
                            assert a['row']['timing_audit']['age']==age
                            meta.append(dict(item,pair_id=pair['id'],kind='branch',action=a['action']))
                if p==1 or row['active_matrix']!=row['old_matrix']:changed=p
                if row['action'] in ('BOOTSTRAP','REDEPLOY'):executed=p
        saved=prior.load(old.ROOT/f'seed{seed}/resume_latest.pt')['agent']['replay']
        assert len(meta)==4258
        assert all(m['main_gs']==r['collection_step'] and m['pair_id']==r['pair_id'] for m,r in zip(meta,saved))
        logs=read(prior.ROOT/f'seed{seed}/A/updates.json');other=read(prior.ROOT/f'seed{seed}/B/updates.json')
        assert [x['indices'] for x in logs]==[x['indices'] for x in other]
        exposure=np.bincount(np.array([i for u in logs for i in u['indices']]),minlength=len(meta))
        for m,n in zip(meta,exposure):m['draws']=int(n)
        def summarize(items):
            ans={'count':len(items),'worlds':len(set(m['world'] for m in items))}
            for key in ('age','command_age'):
                a=np.array([m[key] for m in items]);draw=np.array([m.get('draws',0) for m in items])
                ans[key]=dict(quantiles=np.quantile(a,[0,.25,.5,.75,.9,.99,1]).tolist(),
                    threshold={str(h):dict(count=int((a>=h).sum()),fraction=float((a>=h).mean()),worlds=len(set(m['world'] for m in items if m[key]>=h)),
                        exposures=int(draw[a>=h].sum()),exposure_fraction=float(draw[a>=h].sum()/max(1,draw.sum()))) for h in (24,48,72)},
                    gt24=dict(count=int((a>24).sum()),worlds=len(set(m['world'] for m in items if m[key]>24)),exposures=int(draw[a>24].sum())),
                    exposure_total=int(draw.sum()))
            return ans
        for po in pair_openings:po['draws']=sum(m['draws'] for m in meta if m['pair_id']==po['pair_id'])
        output[str(seed)]=dict(factual=summarize([m for m in meta if m['kind']=='factual']),branch=summarize([m for m in meta if m['kind']=='branch']),
            pair_openings=summarize(pair_openings),all_replay=summarize(meta),rows=meta,unique_pairs=pair_openings,
            optimizer_updates_added=0,total_draws=int(exposure.sum()),paired_exposure_note='sum of two arm exposures, not two independent states')
        assert exposure.sum()==994*64
    write(ROOT/'replay_coverage.json',output)
    names=[('total_rate','requests/s'),('one_slot_demand_L1','requests/s'),('anchor_demand_L1','requests/s'),('actual_layout_age','GS'),('R_command_age','GS'),
        ('changed_bits','bits'),('added_footprint','normalized resource'),('removed_footprint','normalized resource'),('switch_cost','resource proxy'),
        ('old_holding','resource proxy/GS'),('new_holding','resource proxy/GS'),('active_requests','requests')]
    for stem,qs,unit in [('old_stage_pressure',['p50','p90','p99','max'],'ratio'),('new_stage_pressure',['p50','p90','p99','max'],'ratio'),
        ('stage_pressure_difference',['p50','p90','p99','max'],'ratio'),('old_node_offered',['mean','p90','max'],'ratio'),
        ('new_node_offered',['mean','p90','max'],'ratio'),('node_offered_difference',['mean','p90','max'],'ratio'),
        ('node_CPU_pending_over_capacity',['mean','p90','max'],'seconds'),('wired_pending_over_capacity',['mean','p90','max'],'seconds'),
        ('expected_path_difference',['mean','p90','max'],'seconds/request'),('stage_CPU_pending',['mean','p90','max'],'CU')]:
        names.extend((stem+'_'+q,unit) for q in qs)
    names.extend([('old_replicas','count'),('new_replicas','count'),('max_stage_inflight_work','CU'),('day_sin','unitless'),('day_cos','unitless'),
        ('previous_cohort_arrivals','requests'),('previous_cohort_unfinished','requests'),('previous_cohort_observed_completed_delay_sum','seconds')])
    assert len(names)==53
    write(ROOT/'observation_audit.json',dict(features=[dict(index=i,name=n,units=u,transform='identity' if i in (48,49) else 'sign(x)*log1p(abs(x))') for i,(n,u) in enumerate(names)],
        lost=['4x10 region-service joint rate','4x10 region-service one-step delta','stage identity of each bottleneck','node identity of queue/pressure','full path and competing-task state','12-slot demand/queue history'],
        retained='global one-step and deployment-anchor L1 drift, pressure distribution, queue summaries, both ages, current costs, previous-cohort observable summary',
        limitation='No feature change or classifier; eight retrospective points cannot prove observational insufficiency or learnability'))
    print('EXP090 coverage: 4008 factual / 250 branch / 125 distinct openings per seed; zero updates',flush=True)


def full_fingerprint(e,sim,ctx):
    resource_index={id(r):i for i,r in enumerate(sim.resources)}
    heap=[]
    for t,n,kind,obj in sim.heap:
        if kind=='resource':payload=[resource_index[id(obj[0])],obj[1]]
        else:payload=repr(obj)
        heap.append([t,n,kind,payload])
    return fp(dict(base=old.state_fingerprint(e,sim,ctx),now=sim.now,serial=sim.serial,events=sim.events,heap=heap,
        deployment=old.matrix_hex(sim.deployment),
        resources=[dict(kind=r.kind,capacity=r.capacity,last=r.last,generation=r.generation,submitted=r.submitted,served=r.served,
            jobs=[[k,j.remaining,j.rate,j.stage_id] for k,j in r.jobs.items()]) for r in sim.resources],
        requests=[[r.id,r.arrival.time,r.arrival.user,r.arrival.service,r.arrival.access,r.index,r.source,r.destination,r.ready,
            r.finish,r.stage_credit,r.first_ready,bool(r.pending),r.trace] for r in sim.requests]))


def save_pickle(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic(path,lambda f:cloudpickle.dump(data,f,protocol=5))


def restore_pickle(path,contract):
    with path.open('rb') as f:s=cloudpickle.load(f)
    if s['contract']!=identity(contract):raise ValueError('Physical checkpoint identity differs')
    if s.get('sim') is not None and s['fingerprint']!=full_fingerprint(s['e'],s['sim'],s['ctx']):raise AssertionError('Full-state restore mismatch')
    return s


def snapshot(path,state,contract):
    state['contract']=identity(contract)
    state['fingerprint']=full_fingerprint(state['e'],state['sim'],state['ctx'])
    save_pickle(path,state)


def charge(run,p,contract):
    path=ROOT/'physical_budget.json'
    b=read(path) if path.exists() else dict(attempted_gs=0,attempted_tail_seconds=0,completed_gs=0,completed_events=0,runs={})
    tail=8 if p==168 else 0
    if b['attempted_gs']+1>contract['budget']['max_gs'] or b['attempted_tail_seconds']+tail>96:
        raise RuntimeError('Physical attempt budget exhausted; no automatic extension')
    r=b['runs'].setdefault(run,dict(attempts=[],completed=[],wall_seconds=0.,events=0))
    r['attempts'].append(p);b['attempted_gs']+=1;b['attempted_tail_seconds']+=tail
    b['inflight']=dict(run=run,period=p,at=old.timestamp());write(path,b)


def finish_charge(run,p,seconds,events):
    path=ROOT/'physical_budget.json';b=read(path);r=b['runs'][run]
    r['completed'].append(p);r['wall_seconds']+=seconds;r['events']+=events
    b['completed_gs']+=1;b['completed_events']+=events;b['inflight']=None;write(path,b)


def shadow(e,sim,ctx,rows,prepared):
    joint=np.zeros((4,10));previous=np.zeros((4,10))
    np.add.at(joint,e.w.regions,prepared['demand']);np.add.at(previous,e.w.regions,ctx['previous'])
    counts=Counter(int(r.arrival.time//24)+1 for r in sim.requests)
    return dict(joint_region_service=joint.tolist(),joint_delta=(joint-previous).tolist(),
        history12=[dict(period=r['period'],demand_rate=r['demand_rate'],service=r['demand_by_service'],
            cpu_pending=sum(v['work_pending'] for v in r['cpu']),wired_pending=sum(v['work_pending'] for v in r['wired']),
            arrivals=counts[r['period']],boundary_inflight=r['backlog_out']) for r in rows[-12:]],
        note='Only observed demand and previous physical boundaries; no future labels or hidden residence fields')


def capture_opening(state,prepared,spec,contract):
    e,sim,ctx=state['e'],state['sim'],state['ctx'];p=spec['point']
    if old.matrix_hex(prepared['candidate'])!=spec['candidate'] or fp(prepared['x'])!=spec['observation_hash']:
        raise AssertionError('Opening differs from registered historical state/candidate')
    if old.matrix_hex(sim.deployment)!=spec['old']:raise AssertionError('Opening old matrix mismatch')
    start=full_fingerprint(e,sim,ctx);ce,cs=fork(e,sim);cc=deepcopy(ctx)
    if full_fingerprint(ce,cs,cc)!=start:raise AssertionError('Fork altered complete request/resource state')
    opened=dict(e=ce,sim=cs,ctx=cc,rows=deepcopy(state['rows']),next_period=p,prepared=deepcopy(prepared),
        spec=spec,initial_fingerprint=start,shadow=shadow(e,sim,ctx,state['rows'],prepared),
        old_inflight=[r.id for r in sim.requests if r.finish is None],events_at_opening=sim.events)
    path=ROOT/f'openings/{spec["id"]}.pkl';snapshot(path,opened,contract)
    restored=restore_pickle(path,contract)
    assert restored['fingerprint']==start and full_fingerprint(e,sim,ctx)==start
    write(ROOT/f'openings/{spec["id"]}.json',dict(spec=spec,state_fingerprint=start,checkpoint_sha256=digest(path),
        checkpoint_bytes=path.stat().st_size,shadow=opened['shadow'],old_inflight=opened['old_inflight'],
        first_event_signature=cs.snapshot()['heap'][:1],restored_equal=True,
        resources=dict(old_replicas=sim.deployment.sum(1).tolist(),new_replicas=prepared['candidate'].sum(1).tolist(),
            old_capacity=(sim.deployment@e.w.nodes[:,0]).tolist(),new_capacity=(prepared['candidate']@e.w.nodes[:,0]).tolist(),
            old_footprint=footprint(e,sim.deployment),new_footprint=footprint(e,prepared['candidate']),switch=switch_cost(e,sim.deployment,prepared['candidate']))))


def ledger_and_rescore(state):
    e,sim,rows=state['e'],state['sim'],state['rows'];cohorts=[[] for _ in range(168)];ledger=[]
    for r in sim.requests:
        p=int(r.arrival.time//24)+1
        if not 1<=p<=168:raise AssertionError('Unexpected request outside registered world')
        cohorts[p-1].append(r)
        ledger.append(dict(id=r.id,period=p,arrival=r.arrival.time,user=r.arrival.user,service=r.arrival.service,access=r.arrival.access,
            finish=r.finish,stage_index=r.index,source=r.source,destination=r.destination,ready=r.ready,pending=bool(r.pending),trace=r.trace))
    for i,(row,cohort) in enumerate(zip(rows,cohorts)):
        old.settle(e,row,cohort)
        row['r_train']=-row['holding_cost']-row['switch_cost']-(rows[i-1]['delay_cost']/.99 if i else 0.)-(row['delay_cost'] if i==167 else 0.)
    terminal=sum(r.finish is None for r in sim.requests)
    assert terminal==sim.active_requests
    rows[-1]['residual_requests']=terminal
    return ledger,cohort_statistics(rows)


def compare_keep(rows,reference):
    fields=('trace_sha256','active_matrix','candidate_matrix','requests','completed','censored','drops','reward_raw','holding_cost','switch_cost',
        'e2e_completed','e2e_penalized','p99','cpu','wired','wireless','backlog_out','macro_time','arrival_key','demand_audit')
    for r,oldrow in zip(rows,reference):
        for k in fields:
            if r[k]!=oldrow[k]:raise AssertionError(f'KEEP replay mismatch p{r["period"]}: {k}')


def run_trajectory(contract,c,spec=None):
    run=c['id']+'.KEEP' if spec is None else spec['id']+'.R'
    destination=ROOT/f'physical/{run}.json';cache_id=fp(dict(contract=identity(contract),case=c,opening=spec,action='K' if spec is None else 'R-once',continuation='KEEP',end=168,tail=8))
    if destination.exists():
        data=read(destination)
        if data['identity']!=cache_id:raise ValueError('Physical result identity mismatch')
        return data
    tick=perf_counter();checkpoint=ROOT/f'physical/{run}.resume.pkl';model=old.frozen(c['seed']);weights=old.frozen_hashes(model)
    if checkpoint.exists():state=restore_pickle(checkpoint,contract)
    elif spec is None:state=dict(e=old.new_world(c),sim=None,ctx=old.context(),rows=[],next_period=1,prepared=None)
    else:
        original=ROOT/f'openings/{spec["id"]}.pkl';source=restore_pickle(original,contract)
        e,sim=fork(source['e'],source['sim']);ctx=deepcopy(source['ctx'])
        assert full_fingerprint(e,sim,ctx)==source['initial_fingerprint']
        state=dict(source,e=e,sim=sim,ctx=ctx,rows=deepcopy(source['rows']),prepared=deepcopy(source['prepared']))
        state['source_checkpoint_hash']=digest(original)
    origin=read(old_path(c,'keep'));openings=[s for s in read(ROOT/'opening_manifest.json')['openings'] if s['case']['id']==c['id']]
    start_events=state['sim'].events if state['sim'] is not None else 0
    for p in range(state['next_period'],169):
        e,sim,ctx=state['e'],state['sim'],state['ctx']
        prepared=state.get('prepared')
        if prepared is None:prepared=old.observation(e,sim,ctx,p,c,model)
        if spec is None:
            for opening in openings:
                if p==opening['point']:
                    path=ROOT/f'openings/{opening["id"]}.pkl'
                    if not path.exists():capture_opening(state,prepared,opening,contract)
                    elif restore_pickle(path,contract)['fingerprint']!=full_fingerprint(e,sim,ctx):raise AssertionError('Recovered opening differs')
        action=1 if p==1 or spec is not None and p==spec['point'] else 0
        oldmat=sim.deployment.copy() if sim is not None else np.zeros((28,32),bool)
        charge(run,p,contract);t=perf_counter();events=sim.events if sim is not None else 0
        sim,row,_=old.step(e,sim,ctx,p,c,model,prepared,action,finalize=p==168)
        finish_charge(run,p,perf_counter()-t,sim.events-events)
        row.update(t_action=None if p==1 else action,t_epsilon=0.,q=None,world=c['id'],t_redeploy_probability=None if p==1 else float(action))
        active=sim.deployment
        if row['holding_cost']!=e.cost['holding_weight']/2*footprint(e,active)*2:raise AssertionError('Hourly holding equivalence failed')
        if abs(row['switch_cost']-switch_cost(e,oldmat,active))>1e-12:raise AssertionError('Change cost formula differs')
        if row['trace_sha256']!=origin['rows'][p-1]['trace_sha256']:raise AssertionError('Exogenous requests changed')
        if np.any(active.T@e.spec>e.capacity+1e-8) or not active.any(1).all():raise AssertionError('Illegal active deployment')
        state.update(sim=sim,next_period=p+1,prepared=None);state['rows'].append(row)
        if p==1 or p%8==0 or p==168:
            snapshot(checkpoint,state,contract)
            if p==1:
                state=restore_pickle(checkpoint,contract)
                write(ROOT/'restore_engineering.json',dict(zero_extra_physical_gs=True,first_KEEP_GS1_roundtrip=True,
                    fingerprint=state['fingerprint'],next_heap=state['sim'].snapshot()['heap'][:1],note='Next ordinary step continues restored state and is checked against original KEEP'))
        if p%32==0 or p==168:
            b=read(ROOT/'physical_budget.json');write(ROOT/'status.json',dict(status='running',run=run,period=p,budget=b['attempted_gs'],at=old.timestamp()))
            print(f'EXP090 {run} GS{p}/168; charged GS={b["attempted_gs"]}',flush=True)
    # Re-score ALL requests under original absolute cohort deadlines, including opening-prefix arrivals.
    ledger,cohorts=ledger_and_rescore(state);rows=state['rows'];sim=state['sim'];e=state['e']
    if spec is None:compare_keep(rows,origin['rows'])
    else:
        for row,ref in zip(rows,origin['rows']):
            if row['end']+8 <= (spec['point']-1)*24:
                if row['penalized_delays']!=ref['penalized_delays']:raise AssertionError('Already expired cohort changed retrospectively')
        if digest(ROOT/f'openings/{spec["id"]}.pkl')!=state['source_checkpoint_hash']:raise AssertionError('Branch mutated opening file')
        if any(r['action']!='KEEP' for r in rows[spec['point']:]):raise AssertionError('Unexpected subsequent intervention')
    assert weights==old.frozen_hashes(model)
    m=statistics(rows,ledger,sim.active_requests)
    # Requests may finish after cohort cutoff; preserve that distinction, never erase censored requests.
    result=dict(identity=cache_id,case=c,spec=spec,rows=rows,metrics=m,cohorts=cohorts,
        weights=weights,d_updates=0,s_updates=0,t_updates=0,
        terminal_work={k:sum(r.outstanding() for r in getattr(sim,k)) for k in ('cpu','wired','wireless')},
        final_state_fingerprint=full_fingerprint(e,sim,state['ctx']),
        world_events=sim.events,events_executed_this_invocation=sim.events-start_events,
        seconds_including_snapshot_rescore=perf_counter()-tick,source=old.env86.source(),contract=identity(contract),
        ledger_path=(ROOT/f'ledger/{run}.json').as_posix(),verified_keep_exact=spec is None,
        opening_fingerprint=None if spec is None else state['initial_fingerprint'])
    write(Path(result['ledger_path']),dict(requests=ledger,final_micro_time=sim.now,original_cohort_deadline='24*cohort+8'))
    result['ledger_sha256']=digest(Path(result['ledger_path']))
    write(destination,result)
    write(ROOT/f'compact/{run}.json',{**{k:v for k,v in result.items() if k!='rows'},'rows':[old.small_row(r) for r in rows]})
    print(f'EXP090 finished {run}: {result["seconds_including_snapshot_rescore"]:.2f}s including snapshot/rescore',flush=True)
    return result


def subset(data,start,end):
    rr=data['rows'][start-1:end];ledger=read(Path(data['ledger_path']))['requests']
    admitted=[r for r in ledger if start<=r['period']<=end]
    # These are scored at original deadlines on a continuing full-world trajectory, not a drained prefix.
    mm=statistics(rr,admitted,terminal=sum(r['finish'] is None or r['finish']>end*24 for r in ledger if r['arrival']<end*24))
    mm['terminal_semantics']='all admitted unfinished at normal window end; normal in-flight is not failure'
    mm['cohort_completed_at_original_deadline']=sum(r['completed'] for r in rr)
    mm['observed_endpoint_micro']=end*24
    mm['cohort_deadline_last']=end*24+8
    mm['cohort_last_complete_after_boundary']=sum(r['finish'] is not None and r['finish']>end*24 for r in admitted)
    return mm


def physical(contract):
    registry=read(ROOT/'opening_manifest.json');allresults=[];started=perf_counter()
    # Entire registry is fixed before any R suffix; KEEP capture first for each world.
    for c in contract['cases']:
        keep=run_trajectory(contract,c);base=read(ROOT/'existing_frontier.json')['worlds'][c['id']]['policies']['2h']
        for spec in [o for o in registry['openings'] if o['case']['id']==c['id']]:
            redeploy=run_trajectory(contract,c,spec);p=spec['point'];local={}
            kledger=read(Path(keep['ledger_path']))['requests'];rledger=read(Path(redeploy['ledger_path']))['requests']
            assert [(r['id'],r['arrival'],r['user'],r['service'],r['access']) for r in kledger]==[(r['id'],r['arrival'],r['user'],r['service'],r['access']) for r in rledger]
            for name,end in [('24h',p+11),('48h',p+23),('full_suffix',168)]:
                local[name]={'K':subset(keep,p,end),'R':subset(redeploy,p,end)}
            prefix_ids={r['id'] for r in kledger if r['arrival']<(p-1)*24}
            affected=[dict(id=k['id'],period=k['period'],arrival=k['arrival'],K_finish=k['finish'],R_finish=r['finish'])
                for k,r in zip(kledger,rledger) if k['id'] in prefix_ids and k['finish']!=r['finish']]
            # All prefix cohorts are rescored, including every older in-flight request; no local credit correction.
            prior_delta=sum(r['delay_cost']-k['delay_cost'] for k,r in zip(keep['rows'][:p-1],redeploy['rows'][:p-1]))
            global_metrics={a:dict(data['metrics'],**feasibility(data['metrics'],base)) for a,data in [('K',keep),('R',redeploy)]}
            outcome=dict(opening=spec,global_metrics=global_metrics,local=local,
                old_prefix_delay_cost_difference=prior_delta,prefix_changed_requests=affected,
                delta={k:redeploy['metrics'][k]-keep['metrics'][k] for k in ('task_e2e','task_penalized','p99','reward','holding','initial','switch','total','censored','severe','terminal')},
                shared_K_world=c['id'],conditional_not_policy=True,no_extra_prior_correction=True)
            write(ROOT/f'pairs/{spec["id"]}.json',outcome);allresults.append(outcome)
            completed_files=list((ROOT/'physical').glob('*.json'))
            done_gs=sum(168 if read(f)['spec'] is None else read(f)['spec']['suffix_gs'] for f in completed_files)
            seconds=sum(read(f)['seconds_including_snapshot_rescore'] for f in completed_files)
            remain=(registry['planned_keep_gs']+registry['planned_r_gs']-done_gs)*seconds/max(1,done_gs)
            write(ROOT/'progress.json',dict(pairs=len(allresults),total_pairs=8,complete_gs=done_gs,eta_seconds=[remain*.7,remain*1.7],at=old.timestamp()))
            print(f'EXP090 pairs {len(allresults)}/8; estimated remaining {remain*.7/60:.1f}–{remain*1.7/60:.1f} min',flush=True)
            report('running')
    write(ROOT/'full_world_counterfactuals.json',dict(results=allresults,seconds=perf_counter()-started,independent_worlds=4,openings=8))


def complete(contract):
    result=read(ROOT/'full_world_counterfactuals.json');budget=read(ROOT/'physical_budget.json');reg=read(ROOT/'opening_manifest.json')
    assert len(result['results'])==8 and budget['attempted_gs']<=1872 and budget['attempted_tail_seconds']<=96
    files=list((ROOT/'physical').glob('*.json'));assert len(files)==12
    worlds=[]
    for p in files:
        d=read(p);assert d['d_updates']==d['s_updates']==d['t_updates']==0
        assert d['weights']==contract['models'][str(d['case']['seed'])]['tensors']
        assert len(d['rows'])==168 and sum(r['requests'] for r in d['rows'])==d['metrics']['requests']
        assert sum(c['penalized_delay_sum'] for c in d['cohorts'])==sum(sum(r['penalized_delays']) for r in d['rows']) or np.isclose(sum(c['penalized_delay_sum'] for c in d['cohorts']),d['metrics']['penalized_sum'])
        assert digest(Path(d['ledger_path']))==d['ledger_sha256']
        worlds.append(dict(run=p.stem,seconds=d['seconds_including_snapshot_rescore'],terminal_work=d['terminal_work'],
            requests=d['metrics']['requests'],world_events=d['world_events'],new_gs=168 if d['spec'] is None else d['spec']['suffix_gs']))
    for item in contract['inputs']:
        assert digest(Path(item['path']))==item['sha256'],item['path']
    recoveries=sum(len(r['attempts'])-len(set(r['attempts'])) for r in budget['runs'].values())
    audit=dict(status='complete',at=old.timestamp(),planned=dict(general_max_gs=1872,registered_gs=reg['planned_keep_gs']+reg['planned_r_gs'],tail_seconds=96),
        actual=dict(attempted_gs=budget['attempted_gs'],completed_gs=budget['completed_gs'],tail_seconds=budget['attempted_tail_seconds'],
            events=budget['completed_events'],repeated_or_recovery_gs=recoveries,uncertain_interrupted_gs=budget['attempted_gs']-budget['completed_gs'],
            measured_physical_step_seconds=sum(v['wall_seconds'] for v in budget['runs'].values()),run_seconds_with_io=sum(v['seconds'] for v in worlds)),
        runs=worlds,gradients=dict(D=0,T=0,S=0),new_training_worlds=0,final_stream_opened=False,opening_count=8,independent_worlds=4,
        prior_inputs_unchanged=len(contract['inputs']),source=old.env86.source(),limits='Retrospective four-world diagnostics; no new timing model or statistical generalization')
    write(ROOT/'completion_audit.json',audit);write(ROOT/'status.json',dict(status='complete',finished=old.timestamp()))


def plots():
    from scripts.exp047_report import plt
    if not (ROOT/'existing_frontier.json').exists():return
    out=ROOT/'figures';out.mkdir(exist_ok=True);frontier=read(ROOT/'existing_frontier.json')['worlds']
    pairs=read(ROOT/'full_world_counterfactuals.json')['results'] if (ROOT/'full_world_counterfactuals.json').exists() else []
    fig,axs=plt.subplots(2,2,figsize=(12,9))
    for ax,(world,values) in zip(axs.flat,frontier.items()):
        for p,m in values['policies'].items():
            if p=='A':continue
            ax.scatter(m['task_e2e'],m['total'],marker='*' if p=='B' else 'o',s=80,label='EXP089 B' if p=='B' else p)
            ax.annotate(p,(m['task_e2e'],m['total']),xytext=(5,-11 if p=='B' else 5),textcoords='offset points',fontsize=8)
        for pair in [p for p in pairs if p['opening']['case']['id']==world]:
            m=pair['global_metrics']['R'];ax.scatter(m['task_e2e'],m['total'],marker='x',s=80,color='black')
            ax.annotate('retrospective R@'+str(pair['opening']['point']),(m['task_e2e'],m['total']),fontsize=7)
        ax.set_title(world);ax.set_xlabel('task-weighted completed E2E (s)');ax.set_ylabel('total resource proxy cost');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'frontier.png',dpi=140);plt.close(fig)
    for c in read(ROOT/'research_contract.json')['cases']:
        series={}
        for policy in ('2h','24h','keep','B'):
            source=old_path(c,policy);cache=ROOT/f'compact/existing.{c["id"]}.{policy}.json'
            if source.exists():
                data=read(source)
                write(cache,dict(source=source.as_posix(),source_sha256=digest(source),case=c,policy=policy,
                    rows=[old.small_row(r) for r in data['rows']],metrics=frontier[c['id']]['policies'][policy]))
            series[policy]=read(cache)['rows']
        for pair in [p for p in pairs if p['opening']['case']['id']==c['id']]:
            path=ROOT/f'compact/{pair["opening"]["id"]}.R.json';series['retrospective R@'+str(pair['opening']['point'])]=read(path)['rows']
        fig,axs=plt.subplots(8,1,figsize=(13,18),sharex=True)
        for name,rows in series.items():
            x=[r['period'] for r in rows]
            for ax,key in zip(axs[:4],('reward_raw','e2e_completed','p99','requests')):
                ax.plot(x,[r[key] for r in rows],lw=.65,label=name);ax.set_ylabel(key)
            axs[4].plot(x,[sum(v['work_pending'] for v in r['cpu']) if 'cpu' in r else sum(r['cpu_work']) for r in rows],lw=.7,label=name)
            axs[5].plot(x,[sum(v['work_pending'] for v in r['wired']) if 'wired' in r else sum(r['wired_work']) for r in rows],lw=.7,label=name)
            axs[6].plot(x,np.cumsum([r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix'] for r in rows]),lw=.8,label=name)
            axs[7].plot(x,np.cumsum([r['action']=='REDEPLOY' for r in rows]),lw=.8,label=name)
        axs[0].set_title(c['id']+' (raw; no smoothing; retrospective one-shot interventions are not policies)')
        axs[4].set_ylabel('CPU pending CU');axs[5].set_ylabel('wired pending Mbit');axs[6].set_ylabel('actual changes');axs[7].set_ylabel('R commands');axs[7].set_xlabel('continuous GS (2 macro hours / 24 micro seconds)')
        for ax in axs:ax.legend(fontsize=6,ncol=3)
        fig.tight_layout();fig.savefig(out/f'{c["id"]}.raw.png',dpi=125);plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,5))
        for j,(name,rows) in enumerate(series.items()):
            h=holding(rows);ax.scatter(h['complete_hours'],[j]*len(h['complete_hours']),s=20,marker='o',alpha=.5)
            ax.scatter([h['right_censored_hours']],[j],s=85,marker='>',color='black')
        ax.set_yticks(range(len(series)),list(series));ax.set_xlabel('holding macro hours: circles=completed, black >= right-censored')
        ax.set_title(c['id']+' (KEEP has no completed 336h interval)');fig.tight_layout();fig.savefig(out/f'{c["id"]}.holding.png',dpi=140);plt.close(fig)


def report(status=None):
    REVIEW.parent.mkdir(parents=True,exist_ok=True)
    status=status or (read(ROOT/'status.json')['status'] if (ROOT/'status.json').exists() else 'registered')
    f=read(ROOT/'existing_frontier.json') if (ROOT/'existing_frontier.json').exists() else None
    ps=read(ROOT/'full_world_counterfactuals.json')['results'] if (ROOT/'full_world_counterfactuals.json').exists() else [read(p) for p in sorted((ROOT/'pairs').glob('*.json'))]
    lines=['# EXP090 长期目标对齐与日尺度价值验证',f'状态：{status}。更新时间：{old.timestamp()}。无新T模型，D/T/S更新全部0；只使用四条已见开发世界。']
    if f:
        lines+=['## 先回答研究问题','1. 固定策略在epsilon=[0,0.5%,1%,2%]四列的全世界可行性：',
            '|策略|0|0.5%|1%|2%|','|---|---|---|---|---|']
        for p,es in f['all_worlds_feasible'].items():lines.append('|'+p+'|'+'|'.join(str(es[str(e)]) for e in EPS)+'|')
        lines+=['这是新任务的任务均值/可靠性口径；未把EXP089旧协议2/4改判。P99仍显示，旧13.00的24h P99约+1.2878%仍未过历史门槛。A与2h完全重复，不增加独立样本数。']
    if ps:
        lines.append(f'2–3. 已完成{len(ps)}/8个指定KEEP续行反事实。下表逐epsilon显示一次R能否修复完整世界的K缺口，不能将不同开口拼成一项在线策略。')
        lines+=['|开口|年龄h|ΔE2E ms|Δ总费|K可行0/.5/1/2%|R可行0/.5/1/2%|','|---|---|---|---|---|---|']
        for p in ps:
            k,r=p['global_metrics']['K'],p['global_metrics']['R']
            flags=lambda m:'/'.join(str(int(m['epsilon'][str(e)])) for e in EPS)
            lines.append(f'|{p["opening"]["id"]}@{p["opening"]["point"]}|{p["opening"]["age_hours"]}|{p["delta"]["task_e2e"]*1000:+.6f}|{p["delta"]["total"]:+.6f}|{flags(k)}|{flags(r)}|')
    if len(ps)==8 and f:
        repairs={str(e):sum(not p['global_metrics']['K']['epsilon'][str(e)] and p['global_metrics']['R']['epsilon'][str(e)] for p in ps) for e in EPS}
        cost_opportunity={str(e):sum(p['global_metrics']['R']['epsilon'][str(e)] and p['global_metrics']['R']['total']<f['worlds'][p['opening']['case']['id']]['policies']['24h']['total'] for p in ps) for e in EPS}
        early_only=[p['opening']['id'] for p in ps if p['local']['24h']['R']['task_e2e']<p['local']['24h']['K']['task_e2e'] and p['delta']['task_e2e']>=0]
        if any(repairs.values()) and any(cost_opportunity.values()):
            direction='A（主）：下一轮优先设计任务均值约束下的资源成本目标，并覆盖真实长龄状态；保留当前成熟D/S。E（次）：旧Reward与该目标的排序存在差异。不是再增加旧Replay更新，也没有证据优先更换学习器。'
        elif not any(repairs.values()) and not any(cost_opportunity.values()):
            direction='B（主）：固定日周期已经是强参照，自适应额外价值在本轮条件下尚未证明；先明确问题边界，不人为增加变化或费用。'
        else:
            direction='E（主）：先将任务均值预算和资源目标分开表达；本次互补证据不足以直接选择新学习器。候选的有效期与长龄覆盖作为次要问题保留，不自动重训D。'
        lines += [f'互补证据：每个epsilon下K不合格而R修复的开口数={repairs}；R可行且总费低于固定24h的开口数={cost_opportunity}。这些是8个回顾开口、仅4个世界，不能作泛化成功率。',
            f'24h局部改善但完整14天E2E未改善的点={early_only}；应检查后续需求与布局有效期，不把它们直接判为D无能力。',
            '主后继方向：'+direction,
            '这是目标/数据设计的入口证据，不是T学习成功。0.5%、1%、2%的选择仍需业务含义确认；本轮不选一个刚好通过的SLA、不实施EXP091或联合训练。']
        p99_worse=[dict(opening=p['opening']['id'],delta_ms=1000*p['delta']['p99']) for p in ps if p['delta']['p99']>0]
        lines += [f'收益与代价不能混写：8点中平均完成E2E改善{sum(p["delta"]["task_e2e"]<0 for p in ps)}点、总成本增加{sum(p["delta"]["total"]>0 for p in ps)}点；P99恶化点={p99_worse}。收益均属指定一次干预与KEEP续行，不是已学会的触发策略。',
            'Seed17/00的两次干预虽改善任务均值，仍均未达到1%预算，只在2%列可行；这属于部分修复。Seed13/00在1%下原KEEP已可行且更便宜，因此更低时延并不等于本次更新必要。不能将各世界事后最优开口拼成在线策略。',
            '本轮各K/R完整世界均无截尾、严重槽或最终残留（详见逐点记录），因此没有新增此类失败，也没有检验严重失效前的泛化可靠性。P99退化仍完整保留；新的平均时延口径不抹去旧1%含P99门槛。']
        write(ROOT/'research_decision.json',dict(direction=direction,repair_counts=repairs,feasible_R_below_24h_cost=cost_opportunity,early_benefit_lost_later=early_only,
            evidence='retrospective mechanism diagnosis, not learned policy or generalization',no_new_T=True))
    if (ROOT/'replay_coverage.json').exists():
        cov=read(ROOT/'replay_coverage.json');lines+=['4. 真实Replay长龄覆盖（每种子4008事实/250分支/125独立配对；抽样曝光来自994×64原索引，没有更新）：',
            '|种子/集合|n|年龄最大h|≥24h|≥48h|≥72h|>24h|≥24h抽样曝光/总曝光|','|---|---|---|---|---|---|---|---|']
        for seed,data in cov.items():
            for name in ('factual','branch','pair_openings','all_replay'):
                s=data[name];a=s['age'];t=a['threshold']
                lines.append(f'|{seed}/{name}|{s["count"]}|{a["quantiles"][-1]}|{t["24"]["count"]}|{t["48"]["count"]}|{t["72"]["count"]}|{a["gt24"]["count"]}|{t["24"]["exposures"]}/{a["exposure_total"]}|')
        lines.append('真实布局年龄由实际矩阵历史重建，no-op不重置；命令年龄另存完整分位数/阈值/世界覆盖及曝光，绝不把两臂前状态当两次独立访问。')
        lines.append('两个事实Replay最大实际年龄均110h；本轮压力开口有190/146/270h三个超过这一范围。事实≥24h占比约6.16%/8.46%，实际事实样本抽取占比约4.21%/6.46%。这是覆盖不足的直接证据，不能单凭旧网络在长龄状态的失准认定学习器无效。')
    lines+=['5. 53维有总量、短期/anchor漂移、压力分布、队列摘要、成本和两类年龄，但不保留4×10联合需求及其增量，也不保留瓶颈阶段/节点身份和12槽历史。开口另存这些影子字段，不进入任何策略。8点不足以证明状态不可学或足够。',
        '6. 主后继方向见上述完整结果判断（未完成时暂不预判）；本轮不会自动实施新目标、数据采集或网络。',
        '7. 计划上限1872主GS+96秒尾部；固定八点的实际计划见opening_manifest.json；中断/恢复重复也计入physical_budget.json。最终独立流未打开。']
    if (ROOT/'research_contract.json').exists():
        c=read(ROOT/'research_contract.json');runtime=c['runtime'];reg=read(ROOT/'opening_manifest.json')
        lines += ['## 运行与模型身份',f'实际环境：{len(runtime["nodes"])}节点、{len(runtime["stages"])}阶段、{runtime["users"]}用户；CPU合计{runtime["total_cpu"]:.9f} CU/s，RAM/SSD合计{runtime["total_ram"]}/{runtime["total_ssd"]}。固定开口实际计划{reg["planned_keep_gs"]+reg["planned_r_gs"]}GS，低于通用上限1872；不为补满预算追加实验。',
            f'需求主配置：{runtime["demand"]}；软件：{c["software"]}。所有基线与分支共用原随机流/decoder；不改变环境。']
        for seed,m in c['models'].items():lines.append(f'{seed} D/S整配对：{m["path"]}，文件SHA256={m["sha256"]}，张量哈希={m["tensors"]}。S target沿EXP088推理投影初始化契约与online一致，随后冻结。')
    if (ROOT/'completion_audit.json').exists():lines.append('实际完成审计：\n```json\n'+json.dumps(read(ROOT/'completion_audit.json'),ensure_ascii=False,indent=2)+'\n```')
    if (ROOT/'full_world_counterfactuals.json').exists():
        receipt=ROOT/'completed_run_receipt.json'
        if not receipt.exists() and (ROOT/'completion_audit.json').exists():
            audit=read(ROOT/'completion_audit.json')
            write(receipt,dict(first_completion=audit['at'],physical_phase_seconds=read(ROOT/'full_world_counterfactuals.json')['seconds'],
                actual=audit['actual'],contract=identity(read(ROOT/'research_contract.json')),
                note='First completed physical execution receipt; later cached all/report does not replace this wall-clock measurement'))
        saved=read(receipt) if receipt.exists() else {'physical_phase_seconds':read(ROOT/'full_world_counterfactuals.json')['seconds'],'first_completion':None}
        wall=saved['physical_phase_seconds']
        lines.append(f'首次实际完整物理阶段结束={saved["first_completion"]}，墙钟={wall:.3f}s（{wall/60:.2f}分钟），包含快照、重评分、结果写盘和逐点汇总。completed_run_receipt.json固定保存这次实测，后续all缓存重算或report耗时不能覆盖它。单run计时包含过程checkpoint及重评分，但在最终账本JSON发布之前取值，不能把单run计时之和当完整阶段耗时。物理事件step耗时另列，非7200秒真实时间重演。')
    if (ROOT/'postrun_verification.json').exists():
        lines.append('零新增物理的完成复核：\n```json\n'+json.dumps(read(ROOT/'postrun_verification.json'),ensure_ascii=False,indent=2)+'\n```')
    if (ROOT/'physical_budget.json').exists():
        budget=read(ROOT/'physical_budget.json');contract=read(ROOT/'research_contract.json');counts={}
        for name,run in budget['runs'].items():
            c=next(c for c in contract['cases'] if name.startswith(c['id']+'.'));ref=read(old_path(c,'keep'))['rows']
            counts[name]=dict(completed_new_arrivals=sum(ref[p-1]['requests'] for p in run['completed']),attempt_upper_new_arrivals=sum(ref[p-1]['requests'] for p in run['attempts']))
        lines.append(f'真实新增请求按每次已执行槽计算（不把R继承的共同prefix再次当新到达）：{sum(v["completed_new_arrivals"] for v in counts.values())}；计入尝试/恢复上界={sum(v["attempt_upper_new_arrivals"] for v in counts.values())}。completion_audit各run.requests是用于完整14天评分的账本人数，包含继承prefix，不能相加当新增物理请求。')
        write(ROOT/'physical_arrival_accounting.json',dict(runs=counts,total=sum(v['completed_new_arrivals'] for v in counts.values())))
    lines+=['## 目标与统计合同',
        '资源目标=完整世界holding+初始部署+后续switch。holding_rate_per_hour=原holding_weight/2=0.04，乘归一化footprint与2h等于旧每GS费用；不是能耗/货币，也不乘300。原switch_weight=0.04、removal_ratio=.25，所有容量与计价保持原值。',
        '完成任务均值按真实有限终点完成请求汇总；cohort原截止内完成均值另列。全请求惩罚与P95/P99直接从每个请求原绝对截止评分，不平均各槽P99。期末晚完成不会删除原截尾。分子/分母与可知时间导出cohort_statistics.json；sum(delay_sum−L_budget*N)可用于以后目标，但本轮未训练它。',
        'epsilon四列是本轮事前开发分析网格，不是已确认SLA；基础可行性含完成/惩罚均值、截尾率、dropped、末端残留不增。P99差、原severe定义reward_raw≤−20、积压作为完整诊断；原含P99/severe的1%历史判定并列。主结果未折扣；原Reward/period_mean/gamma=.99折扣回报仍保存，不替换为主任务均值。',
        '持续平均成本需要长期到达权重/时间归一化及真实状态连续性；本轮14天有限终点仅是有界测量，不能据此把DDQN gamma直接改1或宣称平均成本收敛。24s代表窗口不是完整7200s事件等比例仿真。EXP086仅三个24/48/96s短片段及age8诊断，不能推出所有队列/时域等价，本轮只归档未重跑。']
    if f:
        lines+=['## 已有策略完整世界结果','|世界/策略|Reward|任务E2E/惩罚E2E|P99|holding/初始/switch/总费|变化/R/no-op|截尾/drop/terminal/severe|ε可行|旧1%性能/基本|',
            '|---|---|---|---|---|---|---|---|---|']
        for world,d in f['worlds'].items():
            for name,m in d['policies'].items():
                flags='/'.join(str(int(m['epsilon'][str(e)])) for e in EPS)
                lines.append(f'|{world}/{name}|{m["reward"]:.7f}|{m["task_e2e"]:.9f}/{m["task_penalized"]:.9f}|{m["p99"]:.9f}|{m["holding"]:.6f}/{m["initial"]:.6f}/{m["switch"]:.6f}/{m["total"]:.6f}|{m["changes"]}/{m["redeploy"]}/{m["noop"]}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{flags}|{m["historical_full_1pct"]}/{m["historical_basic"]}|')
            lines.append(f'{world}可行后费用排序（不等于严格Pareto支配）：{d["feasible_cost_ranking"]}。严格四维被支配关系：{d["dominated_by"]}。逐世界最优仅为回顾参照，不拼成在线方法。')
        lines += ['目标排序差异（只比较已有策略；所有epsilon均展示）：','|世界|epsilon|可行集最低总费|可行集最高原Reward|排序是否不同|','|---|---|---|---|---|']
        for world,d in f['worlds'].items():
            for e in EPS:
                candidates=[n for n in d['feasible_cost_ranking'][str(e)] if n!='A']
                cost_best=candidates[0];reward_best=max(candidates,key=lambda n:d['policies'][n]['reward'])
                lines.append(f'|{world}|{e}|{cost_best}|{reward_best}|{cost_best!=reward_best}|')
        lines+=['## 保持时间（真实布局变化，非命令）','|世界/策略|完整段数|均值/中位/最长h|2h比例|≥24/48/72h|右删失h|实际变化/宏观日|','|---|---|---|---|---|---|---|']
        for world,d in f['worlds'].items():
            for name,m in d['policies'].items():
                h=m['holding_intervals'];lines.append(f'|{world}/{name}|{h["complete_count"]}|{h["mean"]}/{h["median"]}/{h["maximum"]}|{h["fraction_2h"]}|{h["ge24"]}/{h["ge48"]}/{h["ge72"]}|{h["right_censored_hours"]}|{h["actual_changes_per_day"]:.6f}|')
        lines.append('None表示N/A；全KEEP只有336h右删失，没有一个已完成336h保持周期。R no-op不重置实际年龄；更多副本的holding不隐藏。')
        lines += ['## 原始风险与尾部（不设置新积压门槛）','|世界/策略|P95|CPU/链路峰值|末窗口CPU/链路工作|最差Reward/GS|原period_mean完成/惩罚|γ=.99原Reward和|','|---|---|---|---|---|---|---|']
        for world,d in f['worlds'].items():
            for name,m in d['policies'].items():lines.append(f'|{world}/{name}|{m["p95"]:.9f}|{m["cpu_peak"]:.6f}/{m["link_peak"]:.6f}|{m["cpu_end"]:.6f}/{m["link_end"]:.6f}|{m["worst_reward"]:.8f}/{m["worst_period"]}|{m["period_mean"]:.9f}/{m["period_mean_penalized"]:.9f}|{m["discounted_reward"]:.7f}|')
    for p in ps:
        o=p['opening'];lines+=[f'## {o["id"]}：GS{o["point"]}，年龄{o["age_hours"]}h',
            f'选点={o["selection_kind"]}；当前最大阶段压力={o["max_pressure"]:.9f}。同一开口/唯一候选，首R后KEEP至168。旧prefix时延费用差={p["old_prefix_delay_cost_difference"]:+.9f}；受影响旧请求={len(p["prefix_changed_requests"])}个。完整账本已计入，不再加prior/gamma修正。',
            '|范围/臂|任务E2E|惩罚E2E|P99|总费|截尾/严重槽|CPU末/链路末|边界在途|','|---|---|---|---|---|---|---|---|']
        for horizon,arms in [('完整14天',p['global_metrics']),*p['local'].items()]:
            for a,m in arms.items():lines.append(f'|{horizon}/{a}|{m["task_e2e"]:.9f}|{m["task_penalized"]:.9f}|{m["p99"]:.9f}|{m["total"]:.6f}|{m["censored"]}/{m["severe"]}|{m["cpu_end"]:.6f}/{m["link_end"]:.6f}|{m["boundary_inflight"]}|')
        for arm,m in p['global_metrics'].items():
            lines.append(f'完整世界{arm}：holding={m["holding"]:.9f}、初始={m["initial"]:.9f}、后续switch={m["switch"]:.9f}、总费={m["total"]:.9f}；实际变化/R指令/no-op={m["changes"]}/{m["redeploy"]}/{m["noop"]}；dropped/真实tail后terminal={m["dropped"]}/{m["terminal"]}；原Reward均值={m["reward"]:.9f}、未折扣和={m["reward_sum"]:.9f}、gamma=.99折扣和={m["discounted_reward"]:.9f}。')
        op=ROOT/f'openings/{o["id"]}.json'
        if op.exists():
            v=read(op);r=v['resources'];lines.append(f'开口状态指纹={v["state_fingerprint"]}；恢复指纹相同={v["restored_equal"]}。当前/候选副本={sum(r["old_replicas"])}/{sum(r["new_replicas"])}，归一化footprint={r["old_footprint"]:.9f}/{r["new_footprint"]:.9f}，候选一次switch={r["switch"]:.9f}，最大阶段压力旧/新={max(o["pressure_old"]):.9f}/{max(o["pressure_new"]):.9f}。该压力未扣共享竞争，不作为硬动作规则。')
        changes=[a['R_finish']-a['K_finish'] for a in p['prefix_changed_requests'] if a['R_finish'] is not None and a['K_finish'] is not None]
        lines.append(f'既有在途请求中，两臂最终均完成且完成时刻发生变化的数量={len(changes)}；其总完成时刻差={sum(changes):+.9f}s；这是已有请求的真实物理影响，不再次附加到已含这些请求的完整账本。')
        lines.append('24/48h只取本开口新到cohort，继续正常到达/竞争，不排空；全后缀另列，不以全世界2h阈值强判局部。边界在途不是失败；真实有限尾部残留见全世界terminal。完整prefix会稀释局部影响，一次更新后来失效不等于D无即时修复能力。')
        refs=f['worlds'][o['case']['id']]['policies'] if f else {}
        for name in ('2h','24h','B'):
            if name in refs:
                r=p['global_metrics']['R'];b=refs[name]
                lines.append(f'R完整世界相对{name}：Δ任务E2E={1000*(r["task_e2e"]-b["task_e2e"]):+.6f}ms，Δ惩罚E2E={1000*(r["task_penalized"]-b["task_penalized"]):+.6f}ms，Δ总费={r["total"]-b["total"]:+.6f}，Δ变化={r["changes"]-b["changes"]:+d}。它们有不同历史状态，仅是完整策略参照；同开口K/R才是干预效应。')
    if (ROOT/'historical_windows.json').exists():
        lines += ['## 复用EXP086窗口核验（本轮零重跑）','|片段/窗口s/周期GS|任务E2E|P99|截尾|共同8s年龄诊断|','|---|---|---|---|---|']
        for name,d in read(ROOT/'historical_windows.json')['data'].items():
            for a,v in d['arms'].items():
                m=v['metrics'];lines.append(f'|{name}/{v["window"]}/{v["cycle"]}|{m["e2e"]:.9f}|{m["p99"]:.9f}|{m["censored"]}|{v["age8"]}|')
        lines.append('这些片段零截尾且共同到达前缀一致，但稳定片段K/R方向随窗口改变；迁移与高负载片段也仅支持所测范围。不得推出24s与两小时完整事件演化等价，或把更长观察带来的变化归因于策略。')
    if (ROOT/'observation_audit.json').exists():
        lines+=['## 53维观测语义','|索引|量|单位|变换|','|---|---|---|---|']
        for a in read(ROOT/'observation_audit.json')['features']:lines.append(f'|{a["index"]}|{a["name"]}|{a["units"]}|{a["transform"]}|')
    lines+=['## 原始图与复现',*[f'![{p.stem}](../../runs/results/EXP090/figures/{p.name})' for p in sorted((ROOT/'figures').glob('*.png'))],
        '`python scripts/exp090_run.py --phase all`；同命令按原子checkpoint/已验证缓存恢复，不重新清算物理预算。`--phase report`仅重画图/报告。',
        '证据：research_contract.json、input_manifest.json、opening_manifest.json、existing_frontier.json、holding_intervals.json、replay_coverage.json、observation_audit.json、full_world_counterfactuals.json、completion_audit.json。physical/与ledger/完整本地账本；openings/*.pkl及physical/*.resume.pkl含全队列/RNG；compact/与figures/备份远程。manifest.json记录所有本地产物大小与SHA256。旧资产只读，不ZIP，不合并默认分支。',
        f'源码基准{BASE}；报告生成来源{old.env86.source()}。运行身份绑定完整执行依赖；仅显示修改可重画。']
    body=''
    for i,line in enumerate(lines):
        sep='\n' if i and line.startswith('|') and lines[i-1].startswith('|') else '\n\n'
        body+=(sep if i else '')+line
    REVIEW.write_text(body+'\n',encoding='utf8')


def manifest():
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.name not in ('manifest.json','run.lock') and not p.name.endswith('.tmp')]
    write(ROOT/'manifest.json',dict(files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)]))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','register','archive','coverage','physical','report'],default='all');args=parser.parse_args()
    torch.set_num_threads(1)
    with run_lock(RunFiles(ROOT,nested=True)):
        try:
            if args.phase=='report':plots();report();manifest();return
            contract=register()
            if args.phase in ('all','archive'):archive(contract)
            if args.phase in ('all','coverage'):coverage(contract)
            if args.phase in ('all','physical'):
                if not (ROOT/'existing_frontier.json').exists() or not (ROOT/'replay_coverage.json').exists():raise ValueError('Archive/coverage required before physics')
                physical(contract);complete(contract);plots()
            report();manifest();print(f'EXP090 {args.phase} complete',flush=True)
        except Exception as exc:
            write(ROOT/'status.json',dict(status='error',error=repr(exc),traceback=traceback.format_exc(),at=old.timestamp()))
            report('error; no automatic extra budget');raise


if __name__=='__main__':main()
