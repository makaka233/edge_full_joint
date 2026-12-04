"""Continuous timing rollout and complete physical/learning state recovery."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict,replace
from pathlib import Path
from collections import Counter
from types import FunctionType
import time,json,cloudpickle
import numpy as np
import torch
from edge_joint import runtime as core,timing_physics
from edge_joint.constrained_timing import Transition
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.checkpoint_io import atomic
from edge_d._engine.edge_rl.physics import Simulator
ROOT=Path('runs/results/mainline')
ACTIVE=None
append=core.append
def charge(*args,**kwargs):raise RuntimeError('Physical ledger callback must be installed')
def record_gradient(*args,**kwargs):raise RuntimeError('Gradient ledger callback must be installed')
def scalar(v,sim):
    if v is sim:return ['sim']
    if hasattr(v,'arrival') and hasattr(v,'id'):return ['request',v.id]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if v is None or isinstance(v,(str,int,float,bool)):return v
    if isinstance(v,(tuple,list)):return [scalar(x,sim) for x in v]
    if isinstance(v,np.random.Generator):return v.bit_generator.state
    if hasattr(v,'online') and hasattr(v,'updates'):
        return ['scheduler',core.weights_digest(v.online.state_dict()),v.updates]
    raise TypeError('Unrecognized live callback closure '+str(type(v)))


def physical_fingerprint(e,sim,ctx):
    callbacks=[]
    for i,res in enumerate(sim.resources):
        for k,j in res.jobs.items():
            cb=j.callback;assert isinstance(cb,FunctionType) and cb.__closure__
            args=[scalar(cell.cell_contents,sim) for cell in cb.__closure__]
            # Complete closures must point to this simulator/request graph.
            for cell in cb.__closure__:
                v=cell.cell_contents
                if hasattr(v,'arrival') and hasattr(v,'id'):assert sim.requests[v.id] is v
                if isinstance(v,Simulator):assert v is sim
            callbacks.append([i,k,cb.__code__.co_name,list(cb.__code__.co_freevars),args])
    attrs={k:v for k,v in vars(sim).items() if isinstance(v,(str,int,float,bool,np.ndarray,type(None))) and k!='scheduler'}
    resource_index={id(r):i for i,r in enumerate(sim.resources)}
    heap=[[t,n,kind,[resource_index[id(obj[0])],obj[1]] if kind=='resource' else repr(obj)] for t,n,kind,obj in sim.heap]
    base=dict(now=sim.now,serial=sim.serial,events=sim.events,heap=heap,ctx=ctx,
        macro=e.w.audit_state(),context=e.w.context(),demand=e.w.node_demand(),
        center_rng=e.w.center_rng.bit_generator.state,noise_rng=e.w.noise_rng.bit_generator.state,
        resources=[dict(kind=r.kind,capacity=r.capacity,last=r.last,generation=r.generation,submitted=r.submitted,served=r.served,
            jobs=[[k,j.remaining,j.rate,j.stage_id] for k,j in r.jobs.items()]) for r in sim.resources],
        requests=[[r.id,r.arrival.time,r.arrival.user,r.arrival.service,r.arrival.access,r.index,r.source,r.destination,r.ready,
                   r.finish,r.stage_credit,r.first_ready,r.trace] for r in sim.requests])
    return core.digest_state(dict(base=base,world=core.physical_state(e,sim),
        pending=[(r.id,r.pending) for r in sim.requests if r.pending is not None],callbacks=callbacks,
        scalar_array_attributes=attrs,old=e.old,
        resource_accumulators=[(r.count_integral,r.busy_seconds,r.peak_active,dict(r.count_seconds),r.max_capacity_error) for r in sim.resources]))


def identity(state):
    return dict(physical=physical_fingerprint(state['e'],state['sim'],state['ctx']),
        prepared=core.digest_state({k:v for k,v in (state['prepared'] or {}).items() if k!='decode_seconds'}),
        learning=core.digest_state(state['L'].state()),next_period=state['next_period'])


def save_state(path,state,p):
    state['identity']=core.fp(p);state['rng']=random_state();state['fingerprint']=identity(state)
    atomic(path,lambda f:cloudpickle.dump(state,f,protocol=5))


def load_state(path,p):
    with Path(path).open('rb') as f:s=cloudpickle.load(f)
    assert s['identity']==core.fp(p);restore_random(s['rng']);assert identity(s)==s['fingerprint']
    return s


@contextmanager
def instrumentation():
    original=Simulator.ready
    def ready(sim,request,previous=None):
        stage=int(sim.c.services[request.arrival.service][request.index]);source=request.source
        original(sim,request,previous)
        if ACTIVE is not None:
            node=request.destination;ACTIVE['dispatch'][stage,node]+=1
            if node in (7,12):
                ACTIVE['focal'].append([request.id,stage,node,sim.now,source,
                    sim.cpu[node].outstanding(),len(sim.cpu[node].jobs),np.flatnonzero(sim.deployment[stage]).tolist()])
    Simulator.ready=ready
    try:yield
    finally:Simulator.ready=original


def initial(p,L,case):
    e=core.world(case,p['candidate']);ctx=timing_physics.context()
    model=(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate)
    prepared=timing_physics.observation(e,None,ctx,1,case,model)
    return dict(e=e,sim=None,ctx=ctx,L=L,case=case,prepared=prepared,rows=[],cohorts=[],trans=[],batch_new=0,next_period=1,
                source_DS=core.digest_state(core.ds_state(L)),initial_S_actions=L.s.actions,
                initial_T_hash=core.timing_hash(L.t),initial_T_updates=L.t.updates,seconds=0.)


def settled_result(s,run):
    e,sim=s['e'],s['sim'];final=s['next_period']==169
    rows=s['rows'] if final else s['rows'][:-1]
    end=rows[-1]['end'];ledger=[dict(id=r.id,arrival=r.arrival.time,service=r.arrival.service,access=r.arrival.access,
                finish=r.finish,stage=r.index,destination=r.destination) for r in sim.requests]
    admitted=[r for r in ledger if r['arrival']<end]
    m=core.statistics(rows,admitted,sim.active_requests if final else sum(r['finish'] is None for r in admitted))
    m['completion_rate']=m['completed']/m['requests']
    m['candidate_calls']=len(s['rows']);m['candidate_seconds']=sum(r['candidate_decode_seconds'] for r in s['rows'])
    m['utility_eval1']=-(m['total']-rows[0]['holding_cost']-rows[0]['switch_cost'])/s['L'].t.scales['C0']-m['penalized_sum']/s['L'].t.scales['P0']
    return dict(run=run,case=s['case'],complete_episode=final,scored_periods=[r['period'] for r in rows],
                physical_next_period=s['next_period'],rows=rows,unsettled_last_row=None if final else s['rows'][-1],
                ledger=ledger,metrics=m,seconds=s['seconds'],T_updates=s['L'].t.updates,
                new_T_updates=s['L'].t.updates-s['initial_T_updates'],T_initial=s['initial_T_hash'],T_final=core.timing_hash(s['L'].t),
                raw_components=[asdict(x) for x in s['trans']],
                trace_hash=core.fp([[r[k] for k in ('id','arrival','service','access')] for r in ledger]),
                terminal_semantics='true finite endpoint after8s tail' if final else 'normal-prefix pending; NOT terminal failure')


def publish_result(run,z,p):
    z['protocol']=core.fp(p);core.write(ROOT/f'episodes/{run}.json',z)
    light={k:v for k,v in z.items() if k not in ('ledger','raw_components','rows','unsettled_last_row')}
    drop={'penalized_delays','completed_delays','censored_requests','placement_observation','d_observation','focal_dispatch'}
    light['rows']=[{k:v for k,v in r.items() if k not in drop} for r in z['rows']]
    for a,b in zip(light['rows'],z['rows']):a['penalized_delay_sum']=sum(b['penalized_delays'])
    core.write(ROOT/f'compact/{run}.json',light)


def execute(p,s,run,end,train=False,policy=None,first_action=None,capture=False):
    """Exactly the EXP100 ordinary step and delayed-credit ordering. No GS169."""
    global ACTIVE
    tick=time.perf_counter();L=s['L'];a=L.t;e=s['e'];case=s['case'];ctx=s['ctx']
    model=(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate)
    start_period=s['next_period'];initial_full_ds=core.digest_state(core.ds_state(L));initial_s_actions=L.s.actions;committed=False
    try:
        with instrumentation():
            for period in range(start_period,end+1):
                committed=False
                sim=s['sim'];prepared=s['prepared']
                tail=8 if period==168 else 0;charge(run,period,True,tail)
                obs=None if period==1 else [*prepared['x'],(169-period)/167];eps=a.epsilon() if train else 0.
                action,q,explored=(1,None,False) if period==1 else a.act(obs,eps)
                if period>1 and policy:action=int(policy=='2h' or policy=='24h' and (period-1)%12==0)
                if first_action is not None and period==start_period:action=first_action
                if train and period>1:a.decisions+=1
                ACTIVE=dict(dispatch=Counter(),focal=[]);old_events=sim.events if sim else 0;t=time.perf_counter()
                sim,row,cohort=timing_physics.step(e,sim,ctx,period,case,model,prepared,action,finalize=period==168)
                charge(run,period,False,tail,seconds=time.perf_counter()-t,events=sim.events-old_events,inflight=sim.active_requests)
                row['dispatch_stage_node']=[[k,n,count] for (k,n),count in sorted(ACTIVE['dispatch'].items())]
                row['focal_dispatch']=ACTIVE['focal'];row['node_capacities']=e.w.nodes[:,0].tolist()
                row['stage_work']=e.w.stages[:,0].tolist();row['stage_replicas']=sim.deployment.sum(1).tolist()
                row['stage_offered_work']= (prepared['demand'].sum(0)[e.w.stage_service]*e.w.stages[:,0]).tolist()
                append(ROOT/f'node_dispatch/{run}.jsonl',dict(period=period,choices=row['focal_dispatch']))
                if s['rows']:timing_physics.settle(e,s['rows'][-1],s['cohorts'][-1])
                nxt=timing_physics.observation(e,sim,ctx,period+1,case,model) if period<168 else None
                row.update(t_action=None if period==1 else action,q_centered=q,t_epsilon=eps,t_explored=explored,
                           lambda_collection=a.lam,b0=a.b,T_updates_at_action=a.updates)
                row['legacy_r_train_unused']=row.pop('r_train');s['rows'].append(row);s['cohorts'].append(cohort)
                if period>1:
                    released=[s['rows'][-2]]+([row] if period==168 else [])
                    assert all(sim.now>=v['score_deadline'] for v in released)
                    P=sum(sum(v['penalized_delays']) for v in released);N=sum(v['requests'] for v in released);audit=prepared['audit']
                    tr=Transition(obs,action,[*nxt['x'],(168-period)/167] if nxt else [0.]*len(obs),period==168,period,169-period,
                        row['holding_cost']+row['switch_cost'],P,N,sum(v['delay_cost'] for v in released),case['id'],'factual',
                        audit['deployment_age_seconds']/3600,audit['command_age_seconds']/3600,a.decisions if train else period-1,
                        observation_available_micro=(period-1)*24,credit_available_micro=sim.now)
                    s['trans'].append(tr);row.update(released_P=P,released_N=N,released_cohorts=[v['period'] for v in released],
                                                  credit_available_micro=sim.now,utility_train=a.utilities([tr])[0])
                    if train:a.add([tr]);s['batch_new']+=1;a.factual_clock+=1
                    append(ROOT/f'prefix/{run}.jsonl',dict(period=period,previous_scored=s['rows'][-2],credit=asdict(tr)))
                else:row.update(utility_train=None,released_P=0,released_N=0,released_cohorts=[])
                s.update(sim=sim,prepared=nxt,next_period=period+1)
                if train and period%8==0:
                    count=min(16,2*s['batch_new']) if len(a.replay)>=64 else 0
                    for _ in range(count):
                        if hasattr(a.sampling,'select_version'):a.sampling.select_version(a.replay,s['case']['id'])
                        log=a.update();record_gradient(run,dict(period=period,**log))
                    s['batch_new']=0
                committed=True
                if train and period%8==0:
                    # Complete physical + learning state, not merely a resource summary.
                    save_state(ROOT/f'states/{run}.resume.pkl',s,p)
                matured=row if period==168 else (s['rows'][-2] if period>1 else None)
                if matured is not None and not np.isfinite(matured['reward_raw']):raise FloatingPointError('Nonfinite settled physical score')
    finally:
        ACTIVE=None;s['seconds']+=time.perf_counter()-tick
        if committed and s.get('sim') is not None:
            save_state(ROOT/f'states/{run}.resume.pkl',s,p)
    if end==168:
        rows=s['rows'];ledger=core.attach_real_completions(rows,s['sim'])
        C=sum(v['holding_cost']+v['switch_cost'] for v in rows);P=sum(sum(v['penalized_delays']) for v in rows);c1=rows[0]['holding_cost']+rows[0]['switch_cost']
        assert sorted(j for v in rows for j in v['released_cohorts'])==list(range(1,169))
        if getattr(a,'objective','normalized')=='original_reward':
            expected=(sum(v['reward_raw'] for v in rows)+c1)/a.scales['A0']
        else:
            expected=-(C-c1)/a.scales['C0']-a.lam*P/a.scales['P0']
        assert np.isclose(sum(a.utilities(s['trans'])),expected,atol=1e-9)
    result=settled_result(s,run)
    # S action accounting is restored just as in EXP100; actual schedule is recorded above.
    L.s.actions=initial_s_actions
    assert core.digest_state(core.ds_state(L))==initial_full_ds,'D/S learning state changed'
    publish_result(run,result,p)
    print(core.now().isoformat(),run,'next',s['next_period'],'E2E',result['metrics']['task_e2e'],'severe',result['metrics']['severe'],'T updates',a.updates,flush=True)
    return result
