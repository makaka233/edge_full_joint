"""EXP091: finite task-delay constrained timing; existing D/S and physics frozen."""
from pathlib import Path
import sys
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import ast
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
import platform
import subprocess
from time import perf_counter
from types import SimpleNamespace
import traceback
import cloudpickle
import numpy as np
import torch
from scripts import exp088_run as physics
from scripts import exp090_run as audit90
from scripts.exp027_cases import fork
from edge_joint.adaptive_training import request_metrics
from edge_joint.adaptive_physics import footprint,switch_cost
from edge_joint.adaptive_storage import atomic,publish,run_lock,RunFiles,append
from edge_joint.constrained_timing import Agent,Transition

ROOT=Path('runs/results/EXP091');REVIEW=Path('research/EXP091/AI_RESEARCH_REVIEW.md')
BASE='5174aca20f8b8e8b0a62214a775b4ad92afaca12';SEEDS=(20261113,20261117)
read,write,fp,digest=physics.read,physics.write,physics.fp,physics.digest
stamp=physics.timestamp;wd=physics.wd
DISPLAY=('report','plots','manifest','backup')


def ast_hash(path,exclude):
    tree=ast.parse(Path(path).read_text(encoding='utf8'))
    return sha256(''.join(ast.dump(n,include_attributes=False) for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in exclude).encode()).hexdigest()


def dependencies():
    previous=read(audit90.ROOT/'research_contract.json')['dependencies'];out={}
    omitted={'scripts/exp088_run.py':('report','plot','portable','table'),
        'scripts/exp089_run.py':('report','plots','evaluation_table'),'scripts/exp090_run.py':('report','plots','manifest')}
    for name,value in previous.items():
        path=name.split('::')[0]
        actual=ast_hash(path,omitted[path]) if '::' in name else digest(Path(path))
        if actual!=value:raise ValueError('Historical execution changed: '+name)
        out[name]=actual
    out['edge_joint/constrained_timing.py']=digest(Path('edge_joint/constrained_timing.py'))
    out['scripts/exp091_run.py::execution']=ast_hash(__file__,DISPLAY)
    return out


def case(seed,part,index):
    key=lambda name:physics.env86.stable_seed('EXP091-v1',seed,part,index,name)
    return dict(id=f'{part}.{seed}.{index:02d}',seed=seed,part=part,index=index,slots=168,
        split='train' if part in ('shared_collect','closed_train') else 'holdout' if part=='confirmation' else 'fixed',
        **{k:key(k) for k in ('population','scene','decoder','behavior')})


def behavior_plan(c):
    rng=np.random.default_rng(c['behavior']);i=c['index'];commits=[1];lengths=[];b=1
    while b<=168:
        if i==0:length=1
        elif i==1:length=int(rng.integers(6,19))
        elif i==2:length=int(rng.integers(36,61))
        elif i==3:break
        elif i==4:length=int(rng.integers(108,145) if len(lengths)==1 else rng.integers(6,19))
        else:length=int(rng.integers(6,13) if not lengths else rng.integers(144,157) if len(lengths)==1 else rng.integers(6,19))
        lengths.append(length);b+=length
        if b<=168:commits.append(b)
    return dict(case=c['id'],commit_periods=commits,drawn_lengths_gs=lengths,
        first_outside_commit=b if b>168 else None,right_censored_gs=169-commits[-1],
        actions=[int(p in commits) for p in range(1,169)],behavior_key=c['behavior'])


def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    prev=read(audit90.ROOT/'research_contract.json')
    cases=[case(s,p,i) for s in SEEDS for p,n in [('shared_collect',6),('closed_train',8),('train_calibration',2),('development',1),('confirmation',1)] for i in range(n)]
    oldkeys=set();history=[]
    def keys(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('population','scene','decoder','decoder_key','arrival_key','behavior') and isinstance(v,int):oldkeys.add(v)
                keys(v)
        elif isinstance(x,list):
            for v in x:keys(v)
    for exp in range(86,91):
        folder=Path(f'runs/results/EXP{exp:03d}')
        for name in ('protocol.json','registry.json','research_contract.json','opening_manifest.json'):
            p=folder/name
            if p.exists():keys(read(p));history.append(dict(path=p.as_posix(),sha256=digest(p)))
    # EXP086 training adapters can generate seeds outside its summary protocol.
    for p in Path('runs/results/EXP086').rglob('*.jsonl'):
        with p.open(encoding='utf8') as f:
            for line in f:
                if line.strip():keys(json.loads(line))
    for p in Path('runs/results/EXP086').rglob('*.json'):
        keys(read(p))
    newkeys=[c[k] for c in cases for k in ('population','scene','decoder','behavior')]
    if len(newkeys)!=len(set(newkeys)) or set(newkeys)&oldkeys:raise ValueError('External key collision')
    plans={c['id']:behavior_plan(c) for c in cases if c['part']=='shared_collect'}
    initial={str(s):{k:physics.env86.stable_seed('EXP091-v1',s,k) for k in ('network','sampling','behavior')} for s in SEEDS}
    inputs=[dict(path=m['path'],sha256=digest(Path(m['path'])),bytes=Path(m['path']).stat().st_size) for m in prev['models'].values()]
    for s in SEEDS:
        m=prev['models'][str(s)]
        assert digest(Path(m['path']))==m['sha256'] and physics.frozen_hashes(physics.frozen(s))==m['tensors']
    runtime=deepcopy(prev['runtime']);e=physics.new_world(cases[0])
    assert len(e.w.nodes)==32 and len(e.w.stages)==28 and e.c.users==3500 and e.tail==8 and e.failure_penalty==10
    assert np.array_equal(e.w.nodes,np.array(runtime['nodes'])) and e.cost['holding_weight']==.08
    contract=dict(version='EXP091-v1',base=BASE,cases=cases,initial=initial,models=prev['models'],runtime=runtime,
        environment=read(Path('configs/exp086_long_demand.json')),cost=e.cost,time=dict(H=168,macro=7200,micro=24,tail=8,finite=True),
        settings=dict(observations=54,hidden=[32,16],gamma=1,lr=.0003,batch=64,buffer=20000,huber_beta=1,clip=5,target_every=64,
            shared_updates=2048,closed_updates=1336,updates_per_agent=3384,epsilon=[.2,.05],decay_decisions=1002,
            lambda_initial=1.,lambda_eta=100.,lambda_bounds=[0.,20.],epsilon_budget=.01,epsilon_grid=[0.,.005,.01,.02],
            shared_pair_periods=[13,25,49,85,121,157],closed_pair_periods=[25,73,121],checkpoints=['I','P','M','F']),
        budget=dict(max_physical_gs=19824,without_confirmation=17808,max_tail_seconds=928,tail_without_confirmation=832,
            max_gradient_attempts=13536,max_engineering_updates=8),
        dependencies=dependencies(),inputs=inputs,historical_registry_files=history,old_key_count=len(oldkeys),
        protocol_sha256=digest(REVIEW.with_name('PROTOCOL.md')),behavior_hash=fp(plans),
        software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,cloudpickle=cloudpickle.__version__,threads=1))
    path=ROOT/'research_contract.json'
    if path.exists():
        if read(path)!=contract:raise ValueError('EXP091 immutable contract differs; no silent cache reuse')
    else:
        write(path,contract);write(ROOT/'case_registry.json',dict(cases=cases,old_key_count=len(oldkeys),new_keys=len(newkeys),no_collisions=True,confirmation_requests_generated=False))
        write(ROOT/'behavior_plan.json',plans);write(ROOT/'input_manifest.json',dict(files=inputs,history=history,source=physics.env86.source()))
        write(ROOT/'runtime.json',dict(runtime=runtime,cost=e.cost,holding_rate_per_hour=e.cost['holding_weight']/2,
            network_parameters=sum(p.numel() for p in make_agent(contract,SEEDS[0],'A',dummy_scales()).online.parameters()),source=physics.env86.source()))
    return contract


def dummy_scales():return dict(C0=1.,P0=1.,A0=1.,bA=-.1,mean_cost_C0=.03,mean_P_P0=.07)


def make_agent(contract,seed,arm,scales):
    k=contract['initial'][str(seed)]
    return Agent(k['network'],k['sampling'],k['behavior'],arm,scales)


def policy_id(agent):
    return None if agent is None else dict(online=wd(agent.online.state_dict()),target=wd(agent.target.state_dict()),
        updates=agent.updates,lam=agent.lam,lambda_version=agent.lambda_version,b=agent.b,scales=agent.scales,arm=agent.arm)


def observe(e,sim,ctx,p,c,model):
    assert 1<=p<=168
    d=physics.observation(e,sim,ctx,p,c,model)
    if p>1:
        d['x']=[*d['x'],(169-p)/167]
        assert len(d['x'])==54 and np.isfinite(d['x']).all()
    return d


def save_state(path,state,contract,agent=None):
    state['contract']=fp(contract)
    state['fingerprint']=None if state['sim'] is None else audit90.full_fingerprint(state['e'],state['sim'],state['ctx'])
    state['agent']=deepcopy(agent.state()) if agent else None
    audit90.save_pickle(path,state)


def load_state(path,contract,agent=None):
    with path.open('rb') as f:state=cloudpickle.load(f)
    assert state['contract']==fp(contract)
    if state['sim'] is not None:assert state['fingerprint']==audit90.full_fingerprint(state['e'],state['sim'],state['ctx'])
    if agent and state['agent']:agent.restore(state['agent'])
    return state


def charge(run,p,branch=False):
    path=ROOT/'physical_budget.json';b=read(path) if path.exists() else dict(attempted_gs=0,completed_gs=0,tail_seconds=0,events=0,runs={},inflight=None)
    tail=8 if p==168 and not branch else 0
    opened=(ROOT/'confirmation_decision.json').exists() and read(ROOT/'confirmation_decision.json')['opened']
    gs_cap,tail_cap=(19824,928) if opened else (17808,832)
    if b['attempted_gs']+1>gs_cap or b['tail_seconds']+tail>tail_cap:raise RuntimeError('Registered physical budget exhausted')
    r=b['runs'].setdefault(run,dict(attempts=[],completed=[],events=0,seconds=0.,branch=branch))
    r['attempts'].append(p);b['attempted_gs']+=1;b['tail_seconds']+=tail;b['inflight']=dict(run=run,period=p,at=stamp());write(path,b)


def charged_done(run,p,elapsed,events):
    path=ROOT/'physical_budget.json';b=read(path);r=b['runs'][run]
    r['completed'].append(p);r['events']+=events;r['seconds']+=elapsed;b['completed_gs']+=1;b['events']+=events;b['inflight']=None;write(path,b)


def grad_update(agent,seed,stage,engineering=False):
    path=ROOT/'gradient_budget.json';b=read(path) if path.exists() else dict(formal_attempts=0,engineering_attempts=0)
    key='engineering_attempts' if engineering else 'formal_attempts';limit=8 if engineering else 13536
    if b[key]>=limit:raise RuntimeError('Gradient attempt budget exhausted; no hidden repeated optimization')
    b[key]+=1;write(path,b)
    append(ROOT/'gradient_attempts.jsonl',[dict(seed=seed,arm=agent.arm,logical_update=agent.updates+1,stage=stage,engineering=engineering,at=stamp())])
    return agent.update()


def credit(e,sim,p,row):
    periods=[p-1] if p>1 else []
    if p==168:periods.append(p)
    P=N=legacy=0.;settled=[]
    for i in periods:
        rr=[r for r in sim.requests if (i-1)*24<=r.arrival.time<i*24]
        m=request_metrics(rr,24*i+8,e.failure_penalty);total=float(sum(m['penalized_delays']))
        P+=total;N+=m['requests'];legacy+=e.cost['delay_weight']*(total/m['requests'] if m['requests'] else 0.)
        settled.append(dict(period=i,deadline=24*i+8,P=total,N=m['requests'],completed=m['completed'],censored=m['censored']))
    row['exp088_r_train_unused']=row.pop('r_train')
    row['credit_components']=dict(cost=row['holding_cost']+row['switch_cost'],released_P=P,released_N=int(N),
        released_legacy_delay_cost=legacy,settled=settled,available_micro=sim.now)
    return row['credit_components']


def transition(prepared,action,nxt,row,c,p,source,pair_id,seq,drift,queue):
    v=row['credit_components'];a=prepared['audit']
    return Transition(prepared['x'],action,nxt, p==168 and source=='factual',p,169-p,v['cost'],v['released_P'],v['released_N'],
        v['released_legacy_delay_cost'],c['id'],source,a['age'],a['execution_age'],seq,pair_id,drift,queue,
        physics.matrix_hex(prepared['candidate']),(p-1)*24,v['available_micro'])


def branch_pair(contract,c,run,state,prepared,p,model,seq):
    e,sim,ctx=state['e'],state['sim'],state['ctx'];opening=audit90.full_fingerprint(e,sim,ctx);arms=[]
    drift=float(np.abs(prepared['demand']-ctx['previous']).sum());queue=sum(r.outstanding() for r in sim.cpu)
    for action in (0,1):
        name=f'{run}.p{p}.{action}';path=ROOT/f'pairs/{name}.json'
        identity=fp(dict(contract=fp(contract),run=run,opening=opening,p=p,action=action,candidate=physics.matrix_hex(prepared['candidate'])))
        if path.exists():
            d=read(path);assert d['identity']==identity;arms.append(d);continue
        ce,cs=fork(e,sim);cc=deepcopy(ctx);assert audit90.full_fingerprint(ce,cs,cc)==opening
        events=cs.events;charge(name,p,True);tick=perf_counter()
        cs,row,_=physics.step(ce,cs,cc,p,c,model,prepared,action,finalize=False)
        charged_done(name,p,perf_counter()-tick,cs.events-events);credit(ce,cs,p,row)
        nx=observe(ce,cs,cc,p+1,c,model);t=transition(prepared,action,nx['x'],row,c,p,'branch',f'{run}.p{p}',seq,drift,queue)
        assert not t.terminated and t.next_obs[-1]==(168-p)/167
        d=dict(identity=identity,opening=opening,transition=asdict(t),row=row,next_candidate=physics.matrix_hex(nx['candidate']),
            next_macro=ce.w.audit_state(),end_fingerprint=audit90.full_fingerprint(ce,cs,cc),current_cohort_unsettled=True)
        write(path,d);arms.append(d)
    assert audit90.full_fingerprint(e,sim,ctx)==opening
    assert arms[0]['row']['trace_sha256']==arms[1]['row']['trace_sha256'] and arms[0]['next_macro']==arms[1]['next_macro']
    return [Transition(**d['transition']) for d in arms]


def rescore(state):
    e,sim,rows=state['e'],state['sim'],state['rows'];ledger=[];cohorts=[[] for _ in range(168)]
    for r in sim.requests:
        p=int(r.arrival.time//24)+1;assert 1<=p<=168;cohorts[p-1].append(r)
        ledger.append(dict(id=r.id,period=p,arrival=r.arrival.time,user=r.arrival.user,service=r.arrival.service,access=r.arrival.access,
            finish=r.finish,stage_index=r.index,source=r.source,destination=r.destination,ready=r.ready,pending=bool(r.pending)))
    for row,rs in zip(rows,cohorts):physics.settle(e,row,rs)
    assert sim.now==4040 and sim.active_requests==sum(r.finish is None for r in sim.requests)
    rows[-1]['residual_requests']=sim.active_requests
    for row in rows[1:]:
        v=row['credit_components'];idx=[row['period']-2]+([167] if row['period']==168 else [])
        assert np.isclose(v['released_P'],sum(sum(rows[i]['penalized_delays']) for i in idx),rtol=1e-12)
        assert v['released_N']==sum(rows[i]['requests'] for i in idx)
        assert np.isclose(v['released_legacy_delay_cost'],sum(rows[i]['delay_cost'] for i in idx),rtol=1e-12)
    return ledger


def index_world(path,result):
    dest=ROOT/'world_index.json';index=read(dest) if dest.exists() else {}
    index[path.stem]=dict(case=result['case'],label=result['label'],seconds=result['seconds'],metrics=result['metrics'],
        identity=result['identity'],path=path.as_posix())
    write(dest,index)


def trajectory(contract,c,label,agent=None,training=False,shared=False,rule=None):
    run=f'{c["id"]}.{label}';path=ROOT/f'worlds/{run}.json';ckpt=ROOT/f'states/{run}.pkl'
    ident=fp(dict(contract=fp(contract),case=c,label=label,policy=policy_id(agent),training=training,shared=shared,rule=rule))
    if path.exists():
        result=read(path);assert result['identity']==ident
        if training:
            st=load_state(ckpt,contract,agent);assert st['next_period']==169
        index_world(path,result);return result
    tick=perf_counter();model=physics.frozen(c['seed']);before=physics.frozen_hashes(model)
    if ckpt.exists():
        state=load_state(ckpt,contract,agent);assert state['identity']==ident
    else:
        state=dict(e=physics.new_world(c),sim=None,ctx=physics.context(),rows=[],transitions=[],next_period=1,prepared=None,
            identity=ident,initial_policy=policy_id(agent),seconds_before=0.)
    first=state['next_period'];pair_periods=[13,25,49,85,121,157] if shared else [25,73,121] if training else []
    plan=read(ROOT/'behavior_plan.json').get(c['id']) if shared else None
    for p in range(first,169):
        e,sim,ctx=state['e'],state['sim'],state['ctx'];prepared=state['prepared'] or observe(e,sim,ctx,p,c,model)
        eps=agent.epsilon() if training else 0.;q=None;explore=False
        if p==1:action=1
        elif shared:action=plan['actions'][p-1]
        elif rule is not None:action=int(rule=='2h' or rule=='24h' and (p-1)%12==0 or rule=='p13' and p==13)
        else:action,q,explore=agent.act(prepared['x'],eps)
        seq=c['index']*167+p-1 if shared else (1002+agent.factual_clock+1 if training else p-1)
        drift=0. if p==1 else float(np.abs(prepared['demand']-ctx['previous']).sum())
        queue=0. if sim is None else sum(r.outstanding() for r in sim.cpu)
        branches=branch_pair(contract,c,run,state,prepared,p,model,seq) if p in pair_periods else []
        oldmat=np.zeros((28,32),bool) if sim is None else sim.deployment.copy();events=0 if sim is None else sim.events
        charge(run,p);st=perf_counter();sim,row,_=physics.step(e,sim,ctx,p,c,model,prepared,action,finalize=p==168)
        charged_done(run,p,perf_counter()-st,sim.events-events);credit(e,sim,p,row)
        assert abs(row['holding_cost']-.04*footprint(e,sim.deployment)*2)<1e-12
        assert abs(row['switch_cost']-switch_cost(e,oldmat,sim.deployment))<1e-12
        assert (sim.deployment.T@e.spec<=e.capacity+1e-8).all() and sim.deployment.any(1).all()
        row.update(t_action=None if p==1 else action,t_epsilon=eps,t_explore=explore,centered_q=q,
            restored_Q=None if q is None else [v+(169-p)*agent.b for v in q],lambda_value=None if agent is None else agent.lam,
            lambda_version=None if agent is None else agent.lambda_version,b=None if agent is None else agent.b,
            timing_observation=prepared['x'],source='shared' if shared else 'closed' if training else 'evaluation',world=c['id'])
        state['rows'].append(row);state.update(sim=sim,next_period=p+1)
        nxt=None if p==168 else observe(e,sim,ctx,p+1,c,model);state['prepared']=nxt
        if p>1:
            t=transition(prepared,action,[0.]*54 if p==168 else nxt['x'],row,c,p,'factual',None,seq,drift,queue)
            state['transitions'].extend([asdict(x) for x in [t,*branches]])
            if training:
                agent.add([t,*branches]);agent.decisions+=1;agent.factual_clock+=1
                if agent.factual_clock%8==0:
                    for _ in range(8):grad_update(agent,c['seed'],'closed')
            if agent is not None:row.update(training_utility=agent.utilities([t])[0],centered_utility=agent.utilities([t])[0]-agent.b,
                updates_after=agent.updates)
        if p==1 or p%8==0 or p==168:
            state['seconds_before']+=perf_counter()-tick;tick=perf_counter();save_state(ckpt,state,contract,agent)
            if shared and c['index']==0 and p==1:
                state=load_state(ckpt,contract,agent)
                write(ROOT/f'engineering.restore.{c["seed"]}.json',dict(fingerprint=state['fingerprint'],ordinary_next_step_resumed=True,extra_physical_gs=0))
        if p%32==0:progress(f'{run}: GS{p}/168')
    ledger=rescore(state);rows=state['rows'];metrics=audit90.statistics(rows,ledger,state['sim'].active_requests)
    factual=[Transition(**t) for t in state['transitions'] if t['source']=='factual'];assert len(factual)==167
    assert sum(t.released_N for t in factual)==metrics['requests']
    assert np.isclose(sum(t.released_P for t in factual),metrics['penalized_sum'],rtol=1e-12)
    assert np.isclose(sum(t.cost+t.released_legacy_delay_cost for t in factual),-metrics['reward_sum']-rows[0]['credit_components']['cost'],rtol=1e-12)
    if agent:
        u=sum(agent.utilities(factual));expected=(metrics['reward_sum']+rows[0]['credit_components']['cost'])/agent.scales['A0'] if agent.arm=='A' else -(metrics['total']-rows[0]['credit_components']['cost'])/agent.scales['C0']-agent.lam*metrics['penalized_sum']/agent.scales['P0']
        assert np.isclose(u,expected,rtol=1e-11,atol=1e-11)
    assert before==physics.frozen_hashes(model)==contract['models'][str(c['seed'])]['tensors']
    traces=[r['trace_sha256'] for r in rows];flowpath=ROOT/f'flows/{c["id"]}.json'
    flow=dict(case=c,traces=traces,N=[r['requests'] for r in rows])
    if flowpath.exists():assert read(flowpath)==flow
    else:write(flowpath,flow)
    lp=ROOT/f'ledgers/{run}.json';write(lp,dict(requests=ledger,final_micro=state['sim'].now,deadline='24*p+8',penalty='deadline-arrival+10 when not completed by deadline'))
    result=dict(identity=ident,case=c,label=label,initial_policy=state['initial_policy'],final_policy=policy_id(agent),rows=rows,
        transitions=state['transitions'],metrics=metrics,weights=before,D_updates=0,S_updates=0,
        events=state['sim'].events,terminal_work={k:sum(r.outstanding() for r in getattr(state['sim'],k)) for k in ('cpu','wired','wireless')},
        ledger_path=lp.as_posix(),ledger_sha256=digest(lp),seconds=state['seconds_before']+perf_counter()-tick,source=physics.env86.source())
    # Final checkpoint includes the rescored ledger/last credit and exactly the agent state used by the next world.
    save_state(ckpt,state,contract,agent);write(path,result)
    write(ROOT/f'compact/{run}.json',{**{k:v for k,v in result.items() if k not in ('rows','transitions')},'rows':[physics.small_row(r) for r in rows]})
    index_world(path,result)
    print(f'EXP091 complete {run}: {result["seconds"]:.1f}s R={metrics["reward"]:.6f} E2E={metrics["task_e2e"]} cost={metrics["total"]:.6f}',flush=True)
    progress('completed '+run);return result


def scales_from(results):
    f=[Transition(**t) for r in results for t in r['transitions'] if t['source']=='factual']
    C0=float(np.mean([r['metrics']['total'] for r in results]));P0=float(np.mean([r['metrics']['penalized_sum'] for r in results]))
    A0=float(np.mean([-r['metrics']['reward_sum'] for r in results]))
    assert np.isfinite([C0,P0,A0]).all() and min(C0,P0,A0)>0
    return dict(C0=C0,P0=P0,A0=A0,bA=float(np.mean([-(t.cost+t.released_legacy_delay_cost)/A0 for t in f])),
        mean_cost_C0=float(np.mean([t.cost/C0 for t in f])),mean_P_P0=float(np.mean([t.released_P/P0 for t in f])),factual_count=len(f))


def engineering(contract,first):
    path=ROOT/'engineering.json'
    if path.exists():assert read(path)['contract']==fp(contract);return
    # A genuinely unfinished and a late-finished request retain deadline-age+penalty.
    requests=[SimpleNamespace(id=i,arrival=SimpleNamespace(time=a),finish=f) for i,(a,f) in enumerate([(1.,3.),(5.,None),(6.,40.)])]
    m=request_metrics(requests,32.,10.)
    assert m['completed_delays']==[2.] and m['penalized_delays']==[2.,37.,36.]
    assert m['e2e_completed']==2. and m['e2e_penalized']==25. and m['censored']==2
    target_errors=[]
    for h in (1,2,167):
        u=np.float64(-.39);b=np.float64(-.12);nq=np.float64(.23);q=np.float64(.13);done=h==1
        target_Q=u+(0. if done else nq+(h-1)*b)
        target_q=u-b+(0. if done else nq)
        target_errors.append(abs((q+h*b-target_Q)-(q-target_q)))
    assert max(target_errors)<1e-12
    rewards=np.arange(167,dtype=np.float64)/100-1
    assert abs(sum(rewards+.12)-(sum(rewards)+167*.12))<1e-11
    s=scales_from([first]);A=make_agent(contract,SEEDS[0],'A',s);B=make_agent(contract,SEEDS[0],'B',s)
    assert wd(A.online.state_dict())==wd(B.online.state_dict())
    data=[Transition(**t) for t in first['transitions']];A.add(deepcopy(data));B.add(deepcopy(data))
    a=grad_update(A,SEEDS[0],'engineering',True);b=grad_update(B,SEEDS[0],'engineering',True)
    assert a['indices']==b['indices']
    raw_before=fp(B.state()['replay']);old_u=B.utilities(data);B.lam=2.
    assert raw_before==fp(B.state()['replay'])
    assert np.allclose(np.array(B.utilities(data))-old_u,[-t.released_P/s['P0'] for t in data])
    tmp=ROOT/'engineering.restore.pt';publish(tmp,B.state());copy=make_agent(contract,SEEDS[0],'B',s)
    copy.restore(torch.load(tmp,map_location='cpu',weights_only=True))
    one=grad_update(B,SEEDS[0],'engineering',True);two=grad_update(copy,SEEDS[0],'engineering',True)
    assert one==two and audit90.prior.equal_tree(B.state(),copy.state())
    assert all(t.terminated==(t.period==168 and t.source=='factual') for t in data)
    assert all(t.next_obs[-1]==(0 if t.terminated else (t.h-1)/167) for t in data)
    write(path,dict(contract=fp(contract),passed=True,discarded_optimizer_steps=4,extra_physical_gs=0,
        synthetic_failed_penalty=m,centered_mapping_max_error=max(target_errors),same_initial_tensors=True,
        shared_indices_equal=True,next_update_restore_exact=True,raw_components_relabelled=True,
        first_formal_world=first['case']['id'],finite_credit_verified=True,source=physics.env86.source()))


def collect(contract,first_only=False):
    results={}
    for c in [c for c in contract['cases'] if c['part']=='shared_collect']:
        r=trajectory(contract,c,'shared',shared=True);results[c['id']]=r
        if c['seed']==SEEDS[0] and c['index']==0:engineering(contract,r)
        report()
        if first_only:return
    sealed={}
    for seed in SEEDS:
        rr=[results[c['id']] for c in contract['cases'] if c['part']=='shared_collect' and c['seed']==seed]
        s=scales_from(rr);trans=[t for r in rr for t in r['transitions']]
        assert len(trans)==1074 and sum(t['source']=='factual' for t in trans)==1002
        s.update(shared_worlds=[r['case']['id'] for r in rr],replay_hash=fp(trans))
        sealed[str(seed)]=s;write(ROOT/f'seed{seed}/shared_replay.json',dict(transitions=trans,hash=fp(trans)))
    path=ROOT/'sealed_scales.json'
    if path.exists():assert read(path)==sealed
    else:write(path,sealed)


def checkpoint(contract,seed,label,agent):
    path=ROOT/f'seed{seed}/{agent.arm}/{label}.pt'
    data=dict(contract=fp(contract),online=agent.online.state_dict(),target=agent.target.state_dict(),policy=policy_id(agent),
        seed=seed,label=label,network_seed=contract['initial'][str(seed)]['network'],actual_updates=agent.updates)
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=True)
        assert old['policy']==data['policy'];return
    publish(path,data)


def load_policy(contract,seed,arm,label):
    d=torch.load(ROOT/f'seed{seed}/{arm}/{label}.pt',map_location='cpu',weights_only=True);assert d['contract']==fp(contract)
    a=make_agent(contract,seed,arm,d['policy']['scales']);a.online.load_state_dict(d['online']);a.target.load_state_dict(d['target'])
    a.updates=d['policy']['updates'];a.lam=d['policy']['lam'];a.lambda_version=d['policy']['lambda_version']
    assert policy_id(a)==d['policy'];return a


def save_controller(contract,seed,bundle,agents):
    bundle['contract']=fp(contract);bundle['agents']={k:deepcopy(a.state()) for k,a in agents.items()}
    publish(ROOT/f'seed{seed}/resume_latest.pt',bundle)


def controller(contract,seed):
    bundle=torch.load(ROOT/f'seed{seed}/resume_latest.pt',map_location='cpu',weights_only=True)
    assert bundle['contract']==fp(contract);scales=read(ROOT/'sealed_scales.json')[str(seed)];agents={}
    for arm,s in bundle['agents'].items():
        a=make_agent(contract,seed,arm,scales);a.restore(s);agents[arm]=a
    return bundle,agents


def pretrain(contract):
    scales=read(ROOT/'sealed_scales.json')
    for seed in SEEDS:
        if (ROOT/f'seed{seed}/resume_latest.pt').exists():continue
        data=read(ROOT/f'seed{seed}/shared_replay.json');assert data['hash']==scales[str(seed)]['replay_hash']
        agents={}
        for arm in ('A','B'):
            a=make_agent(contract,seed,arm,scales[str(seed)]);initial=wd(a.online.state_dict())
            write(ROOT/f'seed{seed}/{arm}/initial.json',dict(hash=initial,network_seed=contract['initial'][str(seed)]['network'],
                empty_optimizer=True,initial_empty_replay=True,D_S=contract['models'][str(seed)],parameters=sum(p.numel() for p in a.online.parameters())))
            checkpoint(contract,seed,'I',a);a.add([Transition(**t) for t in data['transitions']])
            path=ROOT/f'seed{seed}/{arm}/pretrain.resume.pt'
            if path.exists():
                st=torch.load(path,map_location='cpu',weights_only=True);assert st['contract']==fp(contract);a.restore(st['agent'])
            tick=perf_counter()
            while a.updates<2048:
                grad_update(a,seed,'shared')
                if a.updates%128==0:publish(path,dict(contract=fp(contract),agent=a.state()))
            checkpoint(contract,seed,'P',a);agents[arm]=a
            write(ROOT/f'seed{seed}/{arm}/pretrain.json',dict(updates=2048,seconds=perf_counter()-tick,initial=initial,
                last=wd(a.online.state_dict()),index_hash=fp([u['indices'] for u in a.logs]),replay_hash=fp(a.state()['replay'])))
            print(f'EXP091 {seed}/{arm} shared updates=2048',flush=True)
        assert [x['indices'] for x in agents['A'].logs]==[x['indices'] for x in agents['B'].logs]
        assert agents['A'].content_hashes==agents['B'].content_hashes
        save_controller(contract,seed,dict(closed_completed={'A':0,'B':0},blocks_applied=0,lambda_history=[]),agents)


def baseline(contract,c,name):return trajectory(contract,c,name,rule=name)


def development(contract,seed,label):
    c=next(c for c in contract['cases'] if c['seed']==seed and c['part']=='development')
    refs={n:baseline(contract,c,n) for n in ('2h','24h','keep','p13')}
    results={};a0=None
    for arm in ('A','B'):
        agent=load_policy(contract,seed,arm,label)
        if label=='I' and arm=='B':
            # Actual q tensors/greedy decisions and physical state contract coincide;
            # objective metadata differs, so this is an explicit alias, not a false cache hit.
            assert wd(agent.online.state_dict())==wd(a0.online.state_dict())
            result=deepcopy(results['A']);result.update(label='B.I',alias_of=f'{c["id"]}.A.I',evaluation_policy=policy_id(agent))
            write(ROOT/f'evaluation/{c["id"]}.B.I.alias.json',dict(alias_of=f'{c["id"]}.A.I',weights_equal=True,policy=policy_id(agent),new_physical_gs=0))
        else:
            result=trajectory(contract,c,f'{arm}.{label}',agent=agent)
        results[arm]=result;a0=agent
    summary=dict(case=c,checkpoint=label,baselines={n:r['metrics'] for n,r in refs.items()},
        arms={a:dict(metrics=r['metrics'],policy=policy_id(load_policy(contract,seed,a,label)),**evaluate_metrics(r['metrics'],refs['2h']['metrics'])) for a,r in results.items()})
    write(ROOT/f'evaluation/{c["id"]}.{label}.json',summary)
    return summary


def evaluate_metrics(m,b):
    f=audit90.feasibility(m,b);h=m['holding_intervals'];long=any(v>=24 for v in h['complete_hours']) or h['right_censored_hours']>=24
    f.update(basic=bool(f['epsilon']['0.01'] and m['changes']<b['changes'] and m['switch']<b['switch'] and m['total']<=b['total']),long_observed=bool(long))
    return f


def calibrate(contract,seed,block,bundle,agents):
    rows=[]
    for c in [c for c in contract['cases'] if c['seed']==seed and c['part']=='train_calibration']:
        ref=baseline(contract,c,'2h');r={a:trajectory(contract,c,f'{a}.block{block+1}',agent=g) for a,g in agents.items()}
        for v in r.values():assert v['metrics']['requests']==ref['metrics']['requests']
        rows.append(dict(case=c,reference=ref['metrics'],arms={a:v['metrics'] for a,v in r.items()},
            residual=r['B']['metrics']['penalized_sum']-1.01*ref['metrics']['penalized_sum']))
    B=agents['B'];g=sum(r['residual'] for r in rows)/(2*B.scales['P0']);proposed=B.lam+100*g;clipped=float(np.clip(proposed,0,20))
    entry=dict(block=block+1,cases=rows,g=g,old_lambda=B.lam,unclipped=proposed,proposed=clipped,
        clipping=clipped!=proposed,applied=block<3,lambda_next=clipped if block<3 else B.lam,
        evaluated_versions={a:policy_id(v) for a,v in agents.items()},updates_before={a:v.updates for a,v in agents.items()},
        later_update_budget=3384-B.updates)
    if block<3:
        agents['A'].block_sync();B.block_sync(clipped)
    bundle['blocks_applied']=block+1;bundle['lambda_history'].append(entry)
    save_controller(contract,seed,bundle,agents)
    histories={}
    for s in SEEDS:
        path=ROOT/f'seed{s}/resume_latest.pt'
        if path.exists():histories[str(s)]=torch.load(path,map_location='cpu',weights_only=True)['lambda_history']
    write(ROOT/'lambda_history.json',histories)
    print(f'EXP091 {seed} block{block+1} g={g:+.6f} lambda={entry["old_lambda"]:.6f} -> {entry["lambda_next"]:.6f} applied={entry["applied"]}',flush=True)


def train(contract):
    for seed in SEEDS:
        development(contract,seed,'I');development(contract,seed,'P')
        bundle,agents=controller(contract,seed)
        worlds=[c for c in contract['cases'] if c['seed']==seed and c['part']=='closed_train']
        for block in range(bundle['blocks_applied'],4):
            for arm in ('A','B'):
                for i in range(2*block,2*block+2):
                    if bundle['closed_completed'][arm]>i:continue
                    assert bundle['closed_completed'][arm]==i
                    trajectory(contract,worlds[i],arm,agent=agents[arm],training=True)
                    bundle['closed_completed'][arm]=i+1;save_controller(contract,seed,bundle,agents)
                if block==1:checkpoint(contract,seed,'M',agents[arm])
                if block==3:checkpoint(contract,seed,'F',agents[arm])
            if block==1:development(contract,seed,'M')
            if block==3:development(contract,seed,'F')
            calibrate(contract,seed,block,bundle,agents);progress(f'{seed} completed block {block+1}');report()
        for arm,a in agents.items():
            assert a.updates==3384 and a.factual_clock==a.decisions==1336 and len(a.replay)==2458
            assert a.regular_syncs==52 and a.boundary_syncs==3 and a.factual_clock%8==0
            publish(ROOT/f'seed{seed}/{arm}/last.pt',dict(contract=fp(contract),agent=a.state(),policy=policy_id(a)))
            write(ROOT/f'seed{seed}/{arm}/updates.json',a.logs)


def evaluate(contract):
    dev={str(s):development(contract,s,'F') for s in SEEDS}
    passed={s:bool(d['arms']['B']['basic'] and d['arms']['B']['long_observed']) for s,d in dev.items()}
    decision=dict(opened=all(passed.values()),per_pair=passed,condition='B F basic at 1% and observed actual holding >=24h in BOTH development cases',
        development=dev,no_checkpoint_selection=True,at=stamp())
    path=ROOT/'confirmation_decision.json'
    if path.exists():
        old=read(path);assert old['opened']==decision['opened'] and old['per_pair']==passed
    else:write(path,decision)
    if not decision['opened']:return
    for c in [c for c in contract['cases'] if c['part']=='confirmation']:
        refs={n:baseline(contract,c,n) for n in ('2h','24h','keep','p13')}
        result={}
        for arm in ('A','B'):
            a=load_policy(contract,c['seed'],arm,'F');r=trajectory(contract,c,arm+'.F',agent=a)
            result[arm]=dict(metrics=r['metrics'],policy=policy_id(a),**evaluate_metrics(r['metrics'],refs['2h']['metrics']))
        write(ROOT/f'evaluation/{c["id"]}.F.json',dict(case=c,arms=result,baselines={n:r['metrics'] for n,r in refs.items()}))


def coverage(contract):
    output={}
    for seed in SEEDS:
        path=ROOT/f'seed{seed}/resume_latest.pt'
        if not path.exists():continue
        bundle,agents=controller(contract,seed)
        for arm,a in agents.items():
            rows=[dict(world=t.world,source=t.source,period=t.period,pair_id=t.pair_id,age=t.age,command_age=t.command_age,
                collection_step=t.collection_step,action=t.action,draws=n,candidate=t.candidate,demand_change=t.demand_change,queue=t.queue)
                for t,n in zip(a.replay.data,a.exposures)]
            groups={}
            for name,sel in [('shared_factual',[r for r in rows if r['source']=='factual' and r['world'].startswith('shared_collect')]),
                ('closed_factual',[r for r in rows if r['source']=='factual' and r['world'].startswith('closed_train')]),
                ('branches',[r for r in rows if r['source']=='branch'])]:
                if not sel:continue
                groups[name]={}
                for k in ('age','command_age'):
                    groups[name][k]=dict(count=len(sel),max=max(r[k] for r in sel),quantiles=np.quantile([r[k] for r in sel],[0,.25,.5,.75,.9,.99,1]).tolist(),
                        exposure=sum(r['draws'] for r in sel),thresholds={str(h):dict(count=sum(r[k]>=h for r in sel),
                        worlds=len({r['world'] for r in sel if r[k]>=h}),exposure=sum(r['draws'] for r in sel if r[k]>=h)) for h in (24,48,72,144,240)})
            output[f'{seed}/{arm}']=dict(groups=groups,rows=rows,replay_hash=fp(a.state()['replay']),
                sampling_hash=fp([r['indices'] for r in a.logs]),unique_pair_openings=len({r['pair_id'] for r in rows if r['pair_id']}))
    write(ROOT/'replay_coverage.json',output);return output


def holding_analysis(rows):
    h=audit90.holding(rows);intervals=h['complete_hours'];right=h['right_censored_hours']
    total=336.;coverage={str(n):sum(v for v in [*intervals,right] if v>=n)/total for n in (24,48,72)}
    chunks={}
    for name,lo,hi in [('first_half',1,84),('second_half',85,168),('last24h',157,168)]:
        rr=[r for r in rows if lo<=r['period']<=hi]
        ages=[r['timing_audit']['age'] for r in rr if r.get('timing_audit')]
        chunks[name]=dict(keep=sum(r['action']=='KEEP' for r in rr),R=sum(r['action']=='REDEPLOY' for r in rr),
            changes=sum(r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix'] for r in rr),
            mean_observed_age=float(np.mean(ages)) if ages else None,max_observed_age=max(ages) if ages else None)
    return dict(**h,time_coverage=coverage,chunks=chunks,
        mostly_short_completed=bool(intervals and np.median(intervals)<=4),right_censored_not_completed=True)


def complete(contract):
    opening=read(ROOT/'confirmation_decision.json')['opened'];b=read(ROOT/'physical_budget.json');g=read(ROOT/'gradient_budget.json')
    audits={};hold={}
    assert b['attempted_gs']<= (19824 if opening else 17808) and b['tail_seconds']<=(928 if opening else 832)
    assert b['attempted_gs']==b['completed_gs'] and b['inflight'] is None
    for seed in SEEDS:
        bundle,agents=controller(contract,seed)
        assert bundle['blocks_applied']==4
        for arm,a in agents.items():
            assert a.updates==3384 and a.regular_syncs==52 and a.boundary_syncs==3
            assert len(a.replay)==2458 and a.decisions==a.factual_clock==1336
            assert len(a.logs)==3384 and sum(a.exposures)==3384*64
            assert a.lambda_version==(3 if arm=='B' else 0)
            assert wd(a.online.state_dict())!=read(ROOT/f'seed{seed}/{arm}/initial.json')['hash']
            audits[f'{seed}/{arm}']=dict(updates=a.updates,regular_target_sync=a.regular_syncs,boundary_target_sync=a.boundary_syncs,
                decisions=a.decisions,replay=len(a.replay),lambda_value=a.lam,b=a.b,lambda_version=a.lambda_version,policy=policy_id(a),
                last_file_sha256=digest(ROOT/f'seed{seed}/{arm}/last.pt'))
        assert [v['indices'] for v in agents['A'].logs[:2048]]==[v['indices'] for v in agents['B'].logs[:2048]]
        assert physics.frozen_hashes(physics.frozen(seed))==contract['models'][str(seed)]['tensors']
    assert g['formal_attempts']<=13536 and g['engineering_attempts']<=8
    for f in contract['inputs']:assert digest(Path(f['path']))==f['sha256']
    assert dependencies()==contract['dependencies']
    files=list((ROOT/'worlds').glob('*.json'))
    for path in files:
        r=read(path);assert r['D_updates']==r['S_updates']==0 and r['weights']==contract['models'][str(r['case']['seed'])]['tensors']
        assert digest(Path(r['ledger_path']))==r['ledger_sha256']
        hold[path.stem]=holding_analysis(r['rows'])
    write(ROOT/'holding_analysis.json',hold);coverage(contract);write(ROOT/'gradient_audit.json',dict(agents=audits,attempts=g,formal_logical_updates=13536,D_updates=0,S_updates=0))
    audit=dict(status='complete',at=stamp(),full_worlds=len(files),single_step_branches=len(list((ROOT/'pairs').glob('*.json'))),
        actual_gs=b['attempted_gs'],tail_seconds=b['tail_seconds'],events=b['events'],formal_T_updates=13536,engineering_T_updates=g['engineering_attempts'],
        D_updates=0,S_updates=0,confirmation_opened=opening,EXP088_final_opened=False,
        expected_full_worlds=114 if opening else 102,expected_unique_gs=19488 if opening else 17472,
        recovery_gs=sum(len(r['attempts'])-len(set(r['attempts'])) for r in b['runs'].values()),source=physics.env86.source())
    assert len(files)==audit['expected_full_worlds'] and len(list((ROOT/'pairs').glob('*.json')))==336
    # Count executed arrivals, excluding inherited fork prefixes and exact aliases.
    new_requests=0
    for run,v in b['runs'].items():
        if v['branch']:
            r=read(ROOT/f'pairs/{run}.json');new_requests+=r['row']['requests']*len(v['attempts'])
        else:
            r=read(ROOT/f'worlds/{run}.json');new_requests+=sum(r['rows'][p-1]['requests'] for p in v['attempts'])
    audit['physical_arrivals_including_recovery']=new_requests
    write(ROOT/'completion_audit.json',audit)
    write(ROOT/'completed_run_receipt.json',dict(audit=audit,physical_step_seconds=sum(r['seconds'] for r in b['runs'].values()),
        finished=stamp(),started=read(ROOT/'run_started.json')['at']))
    write(ROOT/'status.json',dict(status='complete',at=stamp()))


def progress(stage):
    path=ROOT/'physical_budget.json';b=read(path) if path.exists() else dict(completed_gs=0,attempted_gs=0,runs={})
    worlds=list(read(ROOT/'world_index.json').values()) if (ROOT/'world_index.json').exists() else []
    gs=sum(168+12 if r['case']['part']=='shared_collect' else 174 if r['case']['part']=='closed_train' else 168 for r in worlds)
    speed=sum(r['seconds'] for r in worlds)/gs if gs else 1491.778/1620
    left_min=max(0,17472-b['completed_gs']);left_max=max(0,19488-b['completed_gs'])
    now=datetime.now(timezone(timedelta(hours=8)));bounds=[left_min*speed*.8,left_max*speed*1.65+600]
    grad=read(ROOT/'gradient_budget.json') if (ROOT/'gradient_budget.json').exists() else {'formal_attempts':0}
    d=dict(stage=stage,at=stamp(),full_worlds_complete=len(worlds),physical_gs_attempted=b['attempted_gs'],physical_gs_complete=b['completed_gs'],
        formal_gradient_attempts=grad['formal_attempts'],remaining_formal_gradients=13536-grad['formal_attempts'],
        remaining_unique_physical_gs=[left_min,left_max],seconds_per_gs_observed=speed,
        estimated_finish_beijing=[(now+timedelta(seconds=v)).isoformat(timespec='seconds') for v in bounds],
        note='Conditional confirmation and snapshot/optimization/IO variation; not a guaranteed deadline')
    write(ROOT/'progress.json',d);write(ROOT/'status.json',dict(status='running',stage=stage,at=stamp()))
    print(f'EXP091 {stage}; physical={b["completed_gs"]}GS; updates={grad["formal_attempts"]}; ETA Beijing {d["estimated_finish_beijing"]}',flush=True)


def plots():
    from scripts.exp047_report import plt
    out=ROOT/'figures';out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        shared=[]
        for path in sorted((ROOT/'compact').glob(f'shared_collect.{seed}.*.shared.json')):shared.extend(read(path)['rows'])
        if shared:
            fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True)
            for ax,key in zip(axs,('reward_raw','e2e_completed','p99')):
                ax.plot(np.arange(1,len(shared)+1),[r[key] for r in shared],lw=.7);ax.set_ylabel(key)
                for x in range(168,len(shared),168):ax.axvline(x,color='gray',ls=':',lw=.5)
            axs[0].set_title(f'{seed}: shared behavior collection, NOT T learning curve')
            axs[-1].set_xlabel('shared physical GS; dotted = independent world/behavior boundary')
            fig.tight_layout();fig.savefig(out/f'{seed}.shared_raw.png',dpi=130);plt.close(fig)
        for arm in ('A','B'):
            data=[]
            for path in sorted((ROOT/'compact').glob(f'closed_train.{seed}.*.{arm}.json')):data.extend(read(path)['rows'])
            if data:
                fig,axs=plt.subplots(5,1,figsize=(13,12),sharex=True);x=np.arange(1,len(data)+1)
                for ax,key in zip(axs,('reward_raw','e2e_completed','p99','holding_cost','switch_cost')):
                    ax.plot(x,[r[key] for r in data],lw=.7);ax.set_ylabel(key)
                    for v in range(168,len(data),168):ax.axvline(v,color='gray',ls=':',lw=.5)
                axs[0].set_title(f'{seed}/{arm}: raw closed-loop GS; dotted = independent world boundary')
                axs[-1].set_xlabel('closed-loop physical GS (not replay updates)');fig.tight_layout();fig.savefig(out/f'{seed}.{arm}.raw.png',dpi=130);plt.close(fig)
            u=ROOT/f'seed{seed}/{arm}/updates.json'
            if u.exists():
                logs=read(u);fig,axs=plt.subplots(4,1,figsize=(12,10),sharex=True)
                for ax,key in zip(axs,('loss','td_mae','delta_q','lambda_value')):ax.plot([u['update'] for u in logs],[u[key] for u in logs],lw=.7);ax.set_ylabel(key)
                axs[0].set_title(f'{seed}/{arm}: optimizer updates, target changes with lambda; no smoothing');axs[-1].set_xlabel('T optimizer update');fig.tight_layout();fig.savefig(out/f'{seed}.{arm}.learning.png',dpi=130);plt.close(fig)
        dev=[read(ROOT/f'evaluation/development.{seed}.00.{l}.json') for l in ('I','P','M','F') if (ROOT/f'evaluation/development.{seed}.00.{l}.json').exists()]
        if dev:
            fig,axs=plt.subplots(3,1,figsize=(10,9),sharex=True)
            for arm in ('A','B'):
                for ax,key in zip(axs,('task_e2e','total','changes')):
                    ax.plot([d['checkpoint'] for d in dev],[d['arms'][arm]['metrics'][key] for d in dev],marker='o',label=arm);ax.set_ylabel(key)
            for name,m in dev[0]['baselines'].items():
                for ax,key in zip(axs,('task_e2e','total','changes')):ax.axhline(m[key],ls=':',label=name)
            axs[0].set_title(f'{seed}: four actual development measurements; no best selection')
            for ax in axs:ax.legend(ncol=6,fontsize=8)
            fig.tight_layout();fig.savefig(out/f'{seed}.development.png',dpi=130);plt.close(fig)
    if (ROOT/'lambda_history.json').exists():
        fig,axs=plt.subplots(2,1,figsize=(10,7))
        for seed,hist in read(ROOT/'lambda_history.json').items():
            axs[0].plot([h['block'] for h in hist],[h['old_lambda'] for h in hist],marker='o',label=seed)
            axs[1].plot([h['block'] for h in hist],[h['g'] for h in hist],marker='o',label=seed)
        axs[0].set_ylabel('lambda actually evaluated');axs[1].set_ylabel('calibration g');axs[1].set_xlabel('block (fourth proposal NOT applied)')
        for ax in axs:ax.legend()
        fig.tight_layout();fig.savefig(out/'lambda.png',dpi=130);plt.close(fig)
    # Baselines and learned endpoints have distinct marks; never combine retrospective optima.
    for path in (ROOT/'evaluation').glob('*.F.json'):
        d=read(path)
        if 'arms' not in d:continue
        fig,axs=plt.subplots(1,2,figsize=(12,5));series={**d['baselines'],**{a:v['metrics'] for a,v in d['arms'].items()}}
        for i,(name,m) in enumerate(series.items()):
            axs[0].scatter(m['task_e2e'],m['total'],marker='*' if name in ('A','B') else 'o',s=85)
            axs[0].annotate(name,(m['task_e2e'],m['total']),xytext=(4,4),textcoords='offset points')
            h=m['holding_intervals'];axs[1].scatter(h['complete_hours'],[i]*len(h['complete_hours']),s=18,alpha=.4)
            axs[1].scatter([h['right_censored_hours']],[i],color='black',marker='>',s=60)
        axs[0].set_xlabel('task completed E2E (s)');axs[0].set_ylabel('total resource proxy cost')
        axs[1].set_yticks(range(len(series)),list(series));axs[1].set_xlabel('holding hours; > = right-censored')
        fig.suptitle(d['case']['id']+' / uniform last F');fig.tight_layout();fig.savefig(out/f'{d["case"]["id"]}.frontier_holding.png',dpi=130);plt.close(fig)


def report():
    REVIEW.parent.mkdir(parents=True,exist_ok=True)
    status=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {'status':'registered'}
    dev={str(s):read(ROOT/f'evaluation/development.{s}.00.F.json') for s in SEEDS if (ROOT/f'evaluation/development.{s}.00.F.json').exists()}
    lines=['# EXP091 任务平均时延预算下的长期时机学习',f'实际状态：{status}。更新时间：{stamp()}。只有完成的物理结果才进入下表。',
        '## 七个研究问题']
    if len(dev)<2:
        lines.append('1–4. 正式训练/开发评价尚未全部结束；尚不能判断B的独立收益、基本目标、日尺度保持或相对简单方案的额外价值。不能将注册、共享采集或工程验证称为T学习成功。')
    else:
        for seed,d in dev.items():
            B=d['arms']['B'];A=d['arms']['A'];m=B['metrics'];ref=d['baselines']['2h'];h=m['holding_intervals']
            i=read(ROOT/f'evaluation/development.{seed}.00.I.json')['arms']['B']['metrics']
            viable={n:v for n,v in d['baselines'].items() if evaluate_metrics(v,ref)['epsilon']['0.01']}
            simple=min(viable,key=lambda n:viable[n]['total'])
            lines.append(f'1–2. {seed} B F：相对初始化ΔE2E={(m["task_e2e"]-i["task_e2e"])*1000:+.6f}ms、Δ总费={m["total"]-i["total"]:+.6f}；相对A ΔE2E={(m["task_e2e"]-A["metrics"]["task_e2e"])*1000:+.6f}ms、Δ总费={m["total"]-A["metrics"]["total"]:+.6f}。基本目标={B["basic"]}；相对2h总费{B["total_percent"]:+.5f}%，实际变化{m["changes"]}/{ref["changes"]}，后续switch={m["switch"]:.6f}/{ref["switch"]:.6f}。')
            short=bool(h['complete_hours'] and h['median']<=4)
            lines.append(f'3–4. {seed} B保持完整段数/均值/中位/最长={h["complete_count"]}/{h["mean"]}/{h["median"]}/{h["maximum"]}h；右删失={h["right_censored_hours"]}h；≥24h已观察段={B["long_observed"]}。'+('主要完整保持仍2–4h，日尺度目标未达到。' if short else '需结合holding_analysis的时间覆盖与前/后半、末24h分解判断终点效应。')+f' 可行简单方案最低费用参照={simple}，B比它贵{m["total"]-viable[simple]["total"]:+.6f}；逐世界最好方案是回顾参照，非拼接在线算法。')
            if m['keep']==167:lines.append(f'{seed} F为全KEEP；若与KEEP参照相同，只能判定恢复了简单基线，不能称学会状态相关的调整。')
            elif m['redeploy']==167:lines.append(f'{seed} F为全R；物理指标按实报告，不能因参数已更新而称日尺度保持已实现。')
        basic_all=all(d['arms']['B']['basic'] for d in dev.values())
        lines.append(f'开发阶段两个配对均达到基本目标={basic_all}；这不单独证明比可行固定方案更优，也不是统计非劣或普遍泛化证据。')
    if (ROOT/'lambda_history.json').exists():
        for seed,hist in read(ROOT/'lambda_history.json').items():
            lines.append(f'5. {seed} lambda校准：'+str([dict(block=h['block'],g=h['g'],old=h['old_lambda'],next=h['lambda_next'],clipped=h['clipping'],applied=h['applied'],per_case=[r['residual'] for r in h['cases']]) for h in hist]))
    else:lines.append('5. 尚无已完成的lambda校准；不以共享数据或探索行为替代当前确定性策略的校准。')
    lines.append('6. 共享6行为模式与闭环访问分开统计；其覆盖改进尚不证明旧覆盖是失败主因。53维摘要加有限剩余时长仍未被证明Markov充分。旧实验数据未入新Replay。')
    if (ROOT/'confirmation_decision.json').exists():
        d=read(ROOT/'confirmation_decision.json');lines.append(f'7. confirmation开测={d["opened"]}，每配对条件={d["per_pair"]}；条件={d["condition"]}。')
        if not d['opened']:lines.append('本轮保留未用confirmation；下一步首先分析未通过世界的时延预算、成本/保持行为及校准跨世界补偿，不能直接扩训或以loss下降宣布成功。')
        else:lines.append('确认结果见下表；只有新流同方向才有额外有界证据。即使通过也不是统计非劣证明，不自动开始联合训练。')
        finals=[read(p) for p in (ROOT/'evaluation').glob('confirmation.*.F.json')]
        if len(finals)==2:
            lines.append('新confirmation逐配对B基本目标：'+str({f['case']['seed']:f['arms']['B']['basic'] for f in finals})+'。')
            if not all(f['arms']['B']['basic'] for f in finals):lines.append('确认未取得两个配对一致的基本目标证据；保留失败，不晋级联合训练，不扩大预算。')
    else:lines.append('7. confirmation尚未开放；必须等待两个B F开发世界同时满足事前条件。')
    lines+=['## 配置、恒等式与模型身份',
        'H=168、macro=7200s、micro=24s、tail=8s；仅完整世界真正终止，无GS169。p1 BOOTSTRAP不由T控制，p2信用包含cohort1，p168释放167及168。普通批次不清队列。',
        'A: u=−(cost+released_legacy_delay_cost)/A0；B: u=−cost/C0−lambda*released_P/P0。缩放仅由各配对6条共享事实世界确定。sum uA=(完整Reward和+c1)/A0；sum uB=−(总费−c1)/C0−lambda*Ptotal/P0。原Reward和原失败评分不改。',
        'q网络54→32→16 ReLU dueling；Q=q+h*b；gamma=1，target=u−b+(1−done)q_target(s_next,argmax q_online)。终止仍减b，无b/(1−gamma)。lr3e-4，Huber1，clip5，batch64，容量20000，无淘汰，每64更新同步。lambda变后warm start不宣称旧Q已适应新目标。',
        '共享2048更新；闭环1336更新（每8新事实8批，余数跨世界）；每臂3384、常规target52次、块间3次。共享同索引，闭环只同外生身份，不强求动作不同仍同状态。lambda1起、eta100、范围0–20，前3块应用；第4块仅报告。',
        '1%是开发约定非SLA；完整展示0/.5/1/2%。完成均值用真正完成请求作分母，惩罚均值用所有到达作分母；P99从请求级样本计算。原severe是raw Reward≤−20，非独立服务SLA。',
        '有限任务及剩余时长依据 [Pardo等](https://proceedings.mlr.press/v80/pardo18a.html)；约束惩罚调整参考 [Tessler等](https://arxiv.org/abs/1805.11074)。本实现不是论文算法复现，不能套用其收敛保证。']
    for name in ('engineering.json','sealed_scales.json','gradient_audit.json','completion_audit.json','completed_run_receipt.json'):
        p=ROOT/name
        if p.exists():lines.append(f'### {name}\n\n```json\n'+json.dumps(read(p),ensure_ascii=False,indent=2)+'\n```')
    if (ROOT/'world_index.json').exists():
        lines+=['## 共享采集和闭环训练逐世界结果（不同世界不冒充连续学习收益）','|case/臂|原Reward|任务/惩罚E2E|P99|总费|变化/R|截尾/drop/terminal/severe|CPU/有线峰值|','|---|---|---|---|---|---|---|---|']
        for name,r in read(ROOT/'world_index.json').items():
            if r['case']['part'] not in ('shared_collect','closed_train'):continue
            m=r['metrics'];lines.append(f'|{name}|{m["reward"]:.8f}|{m["task_e2e"]:.9f}/{m["task_penalized"]:.9f}|{m["p99"]:.8f}|{m["total"]:.6f}|{m["changes"]}/{m["redeploy"]}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{m["cpu_peak"]:.6f}/{m["link_peak"]:.6f}|')
    lines+=['## 实际评价（所有检查点，不以best代替F）','|case/点/策略|Reward|完成/惩罚E2E|P95/P99|holding/初始/switch/总费|变化/R/no-op|截尾/drop/terminal/severe|ε四列|旧1%|基本|','|---|---|---|---|---|---|---|---|---|---|']
    for p in sorted((ROOT/'evaluation').glob('*.json')):
        d=read(p)
        if 'arms' not in d:continue
        base=d['baselines']['2h'];allmetrics={**d['baselines'],**{a:v['metrics'] for a,v in d['arms'].items()}}
        for name,m in allmetrics.items():
            f=evaluate_metrics(m,base)
            lines.append(f'|{d["case"]["id"]}/{d.get("checkpoint","F")}/{name}|{m["reward"]:.7f}|{m["task_e2e"]:.9f}/{m["task_penalized"]:.9f}|{m["p95"]:.7f}/{m["p99"]:.7f}|{m["holding"]:.6f}/{m["initial"]:.6f}/{m["switch"]:.6f}/{m["total"]:.6f}|{m["changes"]}/{m["redeploy"]}/{m["noop"]}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{list(f["epsilon"].values())}|{f["historical_full_1pct"]}|{f["basic"]}|')
    if (ROOT/'lambda_history.json').exists():
        lines+=['## 两个训练校准case分别报告（不是独立验证）','|seed/block/case/arm|Reward|任务/惩罚E2E|P99|总费|截尾/terminal|惩罚预算差|','|---|---|---|---|---|---|---|']
        for seed,hist in read(ROOT/'lambda_history.json').items():
            for h in hist:
                for r in h['cases']:
                    for arm,m in r['arms'].items():lines.append(f'|{seed}/{h["block"]}/{r["case"]["index"]}/{arm}|{m["reward"]:.6f}|{m["task_e2e"]:.8f}/{m["task_penalized"]:.8f}|{m["p99"]:.8f}|{m["total"]:.6f}|{m["censored"]}/{m["terminal"]}|{m["penalized_sum"]-1.01*r["reference"]["penalized_sum"]:+.6f}|')
    if (ROOT/'replay_coverage.json').exists():
        lines+=['## 真实Replay覆盖与实际抽样曝光','|配对/臂/来源|事实或分支条数|最大实际年龄h|≥24h条数/曝光|≥72h条数/曝光|≥240h条数/曝光|','|---|---|---|---|---|---|']
        for name,d in read(ROOT/'replay_coverage.json').items():
            for source,z in d['groups'].items():
                a=z['age'];t=a['thresholds'];lines.append(f'|{name}/{source}|{a["count"]}|{a["max"]}|{t["24"]["count"]}/{t["24"]["exposure"]}|{t["72"]["count"]}/{t["72"]["exposure"]}|{t["240"]["count"]}/{t["240"]["exposure"]}|')
        lines.append('分支两臂不是两个独立起点；命令年龄、世界覆盖和逐条索引曝光详见replay_coverage.json。共享行为不是在线动作约束。')
    if (ROOT/'holding_analysis.json').exists():
        lines+=['## 末端效应与保持时间覆盖','|case/臂F|≥24/48/72h时间覆盖|前半/后半/末24h R数|前半/后半/末24h平均已观察年龄h|','|---|---|---|---|']
        for name,h in read(ROOT/'holding_analysis.json').items():
            if not name.startswith(('development.','confirmation.')) or not name.endswith(('.A.F','.B.F')):continue
            parts=[h['chunks'][k] for k in ('first_half','second_half','last24h')]
            lines.append(f'|{name}|{list(h["time_coverage"].values())}|{[p["R"] for p in parts]}|{[p["mean_observed_age"] for p in parts]}|')
    if (ROOT/'progress.json').exists():lines.append('进度/估时：'+str(read(ROOT/'progress.json')))
    if (ROOT/'physical_budget.json').exists():
        b=read(ROOT/'physical_budget.json');lines.append(f'实际物理尝试/完成={b["attempted_gs"]}/{b["completed_gs"]}GS，tail={b["tail_seconds"]}s，事件={b["events"]}。含恢复尝试，不是单条连续1652天世界。')
    lines+=['## 原始曲线与复现',*[f'![{p.stem}](../../runs/results/EXP091/figures/{p.name})' for p in sorted((ROOT/'figures').glob('*.png'))],
        '`python scripts/exp091_run.py --phase all` 支持同命令恢复；`--phase report`只重画图/报告。状态、完整checkpoint、账本与Replay在runs/results/EXP091；manifest记录文件哈希。',
        f'源码基准={BASE}；实际来源={physics.env86.source()}。旧资产只读；不ZIP、不合并默认分支、不自动开始EXP092。模型/配置/物理身份不匹配会停止，不通过旧register绕过。']
    text=''
    for i,line in enumerate(lines):text+=('' if not i else '\n' if line.startswith('|') and lines[i-1].startswith('|') else '\n\n')+line
    REVIEW.write_text(text+'\n',encoding='utf8')


def manifest():
    # Runtime byte-range locks are synchronization handles, not immutable evidence.
    paths=[p for p in ROOT.rglob('*') if p.is_file() and p.name!='manifest.json' and p.suffix not in ('.lock','.tmp')]
    write(ROOT/'manifest.json',dict(files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(paths)]))


def backup():
    # Explicit user authorization: only this experiment, never user work or old assets.
    branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    if branch!='exp091-constrained-timing':raise RuntimeError('Backup refused: user changed branch; no automatic switch')
    if dependencies()!=read(ROOT/'research_contract.json')['dependencies']:raise RuntimeError('Backup refused: execution code changed during run')
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],text=True).splitlines()
    allowed=lambda n:n in ('scripts/exp091_run.py','edge_joint/constrained_timing.py') or n.startswith(('research/EXP091/','runs/results/EXP091/'))
    if not all(allowed(n) for n in staged):raise RuntimeError('Backup refused: unrelated user-staged files; no automatic commit')
    files=[Path('scripts/exp091_run.py'),Path('edge_joint/constrained_timing.py'),*REVIEW.parent.glob('*.md')]
    files += [p for p in ROOT.glob('*.json') if p.name not in ('launch.json',)]
    for folder in ('compact','evaluation','flows','pairs'):
        files.extend((ROOT/folder).glob('*.json'))
    files.extend((ROOT/'figures').glob('*.png'))
    for seed in SEEDS:
        for arm in ('A','B'):
            folder=ROOT/f'seed{seed}/{arm}'
            files.extend(folder.glob('*.json'));files.extend(folder/f'{l}.pt' for l in ('I','P','M','F') if (folder/f'{l}.pt').exists())
    files=[p for p in files if p.exists() and p.stat().st_size<10_000_000]
    # Feed paths through stdin: the complete evidence list exceeds Windows'
    # CreateProcess command-line limit. NULs also preserve literal path names.
    paths=b''.join(p.as_posix().encode('utf-8')+b'\0' for p in files)
    subprocess.run(['git','add','-f','--pathspec-from-file=-','--pathspec-file-nul'],input=paths,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet']).returncode
    if changed:subprocess.run(['git','commit','-m','EXP091 archive finite constrained timing execution and evidence'],check=True)
    subprocess.run(['git','push','-u','origin','exp091-constrained-timing'],check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','register','collect','pretrain','train','evaluate','report'],default='all')
    p.add_argument('--first-only',action='store_true',help='Collect the FIRST registered shared world only; not extra smoke physics')
    p.add_argument('--backup',action='store_true',help='Commit/push only EXP091 evidence after completion/error')
    args=p.parse_args();torch.set_num_threads(1)
    with run_lock(RunFiles(ROOT,nested=True)):
        try:
            if args.phase=='report':plots();report();manifest();return
            contract=register()
            if (ROOT/'completion_audit.json').exists():
                assert read(ROOT/'completion_audit.json')['status']=='complete';report();manifest()
                if args.backup:backup()
                return
            if not (ROOT/'run_started.json').exists():write(ROOT/'run_started.json',dict(at=stamp(),source=physics.env86.source()))
            progress('starting '+args.phase)
            if args.phase in ('all','collect'):collect(contract,args.first_only)
            if args.phase in ('all','pretrain'):pretrain(contract)
            if args.phase in ('all','train'):train(contract)
            if args.phase in ('all','evaluate'):evaluate(contract);complete(contract);plots()
            elif args.phase=='register':write(ROOT/'status.json',dict(status='registered; not running',at=stamp()))
            elif args.first_only:write(ROOT/'status.json',dict(status='first registered shared world and engineering complete; remaining work not yet launched',at=stamp()))
            coverage(contract);report();manifest()
            if args.backup:
                try:backup()
                except Exception as be:write(ROOT/'backup_error.json',dict(error=repr(be),experiment_status=read(ROOT/'status.json')))
        except Exception as exc:
            write(ROOT/'status.json',dict(status='blocked/error',error=repr(exc),traceback=traceback.format_exc(),at=stamp()))
            report();manifest()
            if args.backup:
                try:backup()
                except Exception as be:write(ROOT/'backup_error.json',dict(error=repr(be)))
            raise


if __name__=='__main__':main()
