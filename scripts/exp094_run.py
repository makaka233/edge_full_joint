"""EXP094: frozen EXP093 D/S, bounded finite-horizon timing learning."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,os,subprocess,time,traceback
from dataclasses import asdict,replace
from copy import deepcopy
from datetime import datetime,timedelta
import numpy as np
import torch
from scripts.exp027_cases import fork
from scripts import exp093_run as r,exp093_learning as ds,exp088_run as physics
from edge_joint.constrained_timing import Agent,Transition
from edge_joint.adaptive_storage import publish,RunFiles,run_lock
from edge_joint.adaptive_training import components,load_model,episode,RolloutControl,decode_placement,matrix_hex
from scripts.exp090_run import statistics
ROOT=Path('runs/results/EXP094')
SOURCE=Path('runs/results/EXP093')
RESEARCH=Path('research/EXP094')

def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    original=r.read(SOURCE/'learning_plan.json');contract=r.read(SOURCE/'contract.json')['contract']
    assert r.dependencies()==contract['dependencies']
    assert not list((SOURCE/'timing').glob('*.pt')) and not (SOURCE/'timing/outcome.json').exists(), 'Original timing cases may have been used'
    cases=[c for c in original['cases'] if c['part'] in ('timing_train','timing_test')]
    smoke=dict(id='smoke.20261113',seed=20261113,index=0,part='smoke',slots=168,split='train',**{k:r.stable_seed('EXP094-v1','smoke',k) for k in ('population','scene','decoder')})
    assert not set(smoke[k] for k in ('population','scene','decoder')) & {c[k] for c in original['cases'] for k in ('population','scene','decoder')}
    models={}
    for seed in r.SEEDS:
        path=SOURCE/f'seed{seed}/last.pt';proof=r.read(SOURCE/f'seed{seed}/proof.json')
        assert r.digest(path)==proof['files']['last'] and proof['gs']==5040
        models[str(seed)]=dict(path=path.as_posix(),sha256=r.digest(path))
    inputs=[SOURCE/'learning_plan.json',SOURCE/'seed20261113/train.jsonl',SOURCE/'formal_sessions.json',SOURCE/'contract.json']
    inputs += [SOURCE/f'diagnostic/diagnostic.{seed}.001.json' for seed in r.SEEDS]
    plan=dict(candidate=original['candidate'],cases=cases,smoke=smoke,diagnostics=[c for c in original['cases'] if c['part']=='diagnostic' and c['family']=='transient'],models=models,
        source_manifest={p.as_posix():r.digest(p) for p in inputs},dependencies=r.dependencies(),
        implementation={p:r.digest(p) for p in ('scripts/exp094_run.py','research/EXP094/PROTOCOL.md','scripts/exp088_run.py','scripts/exp093_timing.py','scripts/exp093_learning.py')},
        network_keys={k:r.key('T',k) for k in ('network','sampling','behavior')},prior_active_seconds=r.read(SOURCE/'formal_sessions.json')['active_seconds'],physical_limit=2016,gradient_limit=2048,active_limit=7200)
    dest=ROOT/'protocol.json'
    if dest.exists():
        saved=r.read(dest)
        if saved!=plan:
            assert {k:v for k,v in saved.items() if k!='implementation'}=={k:v for k,v in plan.items() if k!='implementation'},'Frozen scientific identity changed'
            repair=r.read(ROOT/'diagnostic_repair.json')
            assert repair['original_implementation']==saved['implementation'] and repair['executing_implementation']==plan['implementation'],'Undeclared source change'
        return saved
    else:r.write(dest,plan)
    return plan

def model(plan,seed=20261113):
    cfg=r.settings(seed);d,s,_,_,g,_=components(cfg)
    saved=r.old.read_checkpoint(plan['models'][str(seed)]['path']);load_model(saved,d,s,g);s.target.load_state_dict(saved['s_online'])
    for net in (d,s.online,s.target,g):net.eval().requires_grad_(False)
    return replace(cfg,freeze_ds=True),d,s,g

def scales():
    path=ROOT/'scales.json'
    if path.exists():return r.read(path)
    n=cost=P=old=0.
    source=SOURCE/'seed20261113/train.jsonl'
    with source.open(encoding='utf8') as f:
        for line in f:
            v=json.loads(line);n+=1;cost+=v['holding_cost']+v['switch_cost'];P+=sum(v['penalized_delays']);old-=v['reward_raw']
    assert n==5040 and min(cost,P,old)>0
    value=dict(C0=cost/n*168,P0=P/n*168,A0=old/n*168,bA=-1/167,mean_cost_C0=1/167,mean_P_P0=1/167,source_sha256=r.digest(source))
    r.write(path,value);return value

def agent(plan):
    return Agent(*(plan['network_keys'][k] for k in ('network','sampling','behavior')),'B',scales())

def budget():
    p=ROOT/'budget.json'
    return r.read(p) if p.exists() else dict(attempted_gs=0,completed_gs=0,events=0,tail_seconds=0,gradients=0,gradient_groups={})

def event(run,p,kind,**kw):
    b=budget()
    if kind=='start':
        if b['attempted_gs']>=2016:raise RuntimeError('Physical hard limit reached')
        b['attempted_gs']+=1;b['tail_seconds']+=kw.get('tail_seconds',0)
    else:b['completed_gs']+=1;b['events']+=kw.get('events',0)
    r.write(ROOT/'budget.json',b)
    row=dict(at=r.now(),run=run,period=p,kind=kind,**kw)
    with (ROOT/'physical_attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    r.write(ROOT/'progress.json',row)

def gradient_start(run):
    b=budget()
    if b['gradients']>=2048:raise RuntimeError('Gradient hard limit reached')
    b['gradients']+=1;b['gradient_groups'][run]=b['gradient_groups'].get(run,0)+1;r.write(ROOT/'budget.json',b)

def state_equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    return a==b

def run_world(plan,c,agent,model,train,run,policy=None):
    dest=ROOT/f'worlds/{run}.json';tick=time.perf_counter();e=r.world(c,plan['candidate'])
    identity=r.fp(dict(plan=r.fp(plan),case=c,T=r.old.weights_digest(agent.online.state_dict()),DS=r.hashes(model[1],model[2]),train=train,policy=policy))
    if dest.exists() and not train:
        cached=r.read(dest);assert cached['identity']==identity;return cached
    before=r.hashes(model[1],model[2]);ctx=physics.context();sim=None;rows=[];trans=[];cohorts=[];prepared=physics.observation(e,sim,ctx,1,c,model)
    for p in range(1,169):
        event(run,p,'start',tail_seconds=8 if p==168 else 0);start=time.perf_counter();old_events=sim.events if sim else 0
        obs=None if p==1 else [*prepared['x'],(169-p)/167]
        if obs is not None:assert len(obs)==54 and np.isfinite(obs).all()
        eps=.2-.15*min(1,agent.decisions/501) if train else 0.
        action,q,explore=(1,None,False) if p==1 else agent.act(obs,eps)
        if p>1 and policy is not None:action=int(policy=='2h' or (policy=='24h' and (p-1)%12==0));q=None;explore=False
        if p>1 and train:agent.decisions+=1
        sim,row,cohort=physics.step(e,sim,ctx,p,c,model,prepared,action,finalize=p==168)
        event(run,p,'end',seconds=time.perf_counter()-start,events=sim.events-old_events,inflight=sim.active_requests)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        nxt=physics.observation(e,sim,ctx,p+1,c,model) if p<168 else None
        row.update(t_action=None if p==1 else action,q_centered=q,t_epsilon=eps,t_explored=explore)
        row['legacy_r_train_unused']=row.pop('r_train')
        rows.append(row);cohorts.append(cohort)
        if p>1:
            released=[rows[-2]]+([row] if p==168 else [])
            P=sum(sum(v['penalized_delays']) for v in released);N=sum(v['requests'] for v in released)
            legacy=sum(e.cost['delay_weight']*(v['e2e_penalized'] or 0) for v in released)
            trans.append(Transition(obs,action,[*nxt['x'],(168-p)/167] if nxt else [0.]*54,p==168,p,169-p,
                row['holding_cost']+row['switch_cost'],P,N,legacy,c['id'],'factual',prepared['audit']['deployment_age_seconds']/3600,
                prepared['audit']['command_age_seconds']/3600,len(trans)+1))
        prepared=nxt
    assert max(z['conservation_error'] for z in rows)<1e-6 and max(z['capacity_error'] for z in rows)<1e-6
    ledger=ds.attach_real_completions(rows,sim);totalC=sum(v['holding_cost']+v['switch_cost'] for v in rows);totalP=sum(sum(v['penalized_delays']) for v in rows)
    u=agent.utilities(trans);c1=rows[0]['holding_cost']+rows[0]['switch_cost']
    assert np.isclose(sum(u),-(totalC-c1)/agent.scales['C0']-agent.lam*totalP/agent.scales['P0'],atol=1e-9)
    assert np.isclose(sum(x-agent.b for x in u),sum(u)-167*agent.b,atol=1e-9)
    assert before==r.hashes(model[1],model[2])
    if train:
        agent.add(trans)
        for _ in range(334):
            gradient_start(run);log=agent.update()
            with (ROOT/'update_attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(run=run,**log),separators=(',',':'))+'\n')
        assert agent.updates<=1336 and agent.lam==1
    assert sum(t.released_N for t in trans)==sum(z['requests'] for z in rows)
    data=dict(identity=identity,case=c,run=run,train=train,rows=rows,ledger=ledger,metrics=statistics(rows,ledger,sim.active_requests),
        candidate_calls=168,candidate_seconds=sum(z['candidate_decode_seconds'] for z in rows),training_utility=u,centered_utility=[x-agent.b for x in u],T_updates=agent.updates,lambda_value=agent.lam,DS_hashes=before,seconds=time.perf_counter()-tick,
        raw_components=[asdict(t) for t in trans],finite_identity_verified=True)
    r.write(dest,data);return data


def save_agent(path,a,plan,worlds):
    publish(path,dict(agent=a.state(),plan=r.fp(plan),worlds=worlds,source=r.old.source()))


def restore_agent(path,a,plan):
    value=torch.load(path,weights_only=False,map_location='cpu')
    assert value['plan']==r.fp(plan),'Checkpoint protocol identity differs'
    a.restore(value['agent']);return value


def smoke(plan):
    if (ROOT/'smoke.json').exists():return
    a=agent(plan);m=model(plan);before=r.old.weights_digest(a.online.state_dict())
    assert len(a.replay)==0 and not a.optimizer.state and a.updates==0
    output=run_world(plan,plan['smoke'],a,m,True,'smoke')
    after=r.old.weights_digest(a.online.state_dict());assert before!=after and a.updates==334 and len(a.replay)==167
    save_agent(ROOT/'smoke_resume.pt',a,plan,1)
    restored=agent(plan);restore_agent(ROOT/'smoke_resume.pt',restored,plan)
    assert state_equal(a.state(),restored.state())
    ra,rb=deepcopy(a.sampling),deepcopy(restored.sampling)
    assert np.array_equal(ra.integers(167,size=64),rb.integers(167,size=64))
    assert sum(t.released_N for t in a.replay.data)==output['metrics']['requests']
    assert sum(t.terminated for t in a.replay.data)==1 and a.replay.data[-1].next_obs==[0.]*54
    for t in a.replay.data:
        assert len(t.obs)==54 and np.isfinite(t.obs).all() and abs(t.obs[-1]-t.h/167)<1e-7
    r.write(ROOT/'smoke.json',dict(complete=True,gs=168,updates=334,transitions=167,seconds=output['seconds'],
        parameter_change=before!=after,initial_hash=before,last_hash=after,DS_frozen=output['DS_hashes'],
        exact_restore=True,next_sampling_indices_equal=True,cohort_identity=True,formal=False))
    # Preserve disposable evidence; the official initialization is independently
    # recreated with the registered seeds and empty learning state.
    fresh=agent(plan);assert fresh.updates==0 and not len(fresh.replay) and not fresh.optimizer.state
    assert r.old.weights_digest(fresh.online.state_dict())==before
    save_agent(ROOT/'initial.pt',fresh,plan,0)
    remaining=672+840+116
    seconds=output['seconds']/168*remaining
    r.write(ROOT/'estimate.json',dict(at=r.now(),smoke_seconds=output['seconds'],seconds_per_gs=output['seconds']/168,
        remaining_physical_gs=remaining,nominal_seconds=seconds,upper_seconds=seconds*1.75,
        caution='One measured world; high backlog and recovery branches may be slower. Actual hard limits govern.'))


def train(plan):
    if (ROOT/'training_proof.json').exists():return
    a=agent(plan);m=model(plan)
    path=ROOT/'resume_latest.pt'
    state=restore_agent(path if path.exists() else ROOT/'initial.pt',a,plan)
    cases=[c for c in plan['cases'] if c['part']=='timing_train']
    for i,c in enumerate(cases[state['worlds']:],state['worlds']):
        if (ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at complete training-world boundary')
        run_world(plan,c,a,m,True,f'train.{i}')
        save_agent(path,a,plan,i+1);save_agent(ROOT/'last.pt',a,plan,i+1)
    assert a.updates==1336 and len(a.replay)==668 and a.decisions==668
    # Repair a missing last projection if interruption followed resume publication.
    save_agent(ROOT/'last.pt',a,plan,4)
    initial=torch.load(ROOT/'initial.pt',weights_only=False,map_location='cpu')
    assert r.old.weights_digest(initial['agent']['online'])!=r.old.weights_digest(a.online.state_dict())
    r.write(ROOT/'training_proof.json',dict(complete=True,main_gs=672,factual_transitions=668,T_updates=1336,D_updates=0,S_updates=0,
        DS_hashes=r.hashes(m[1],m[2]),regular_target_syncs=a.regular_syncs,initial_hash=r.old.weights_digest(initial['agent']['online']),
        last_hash=r.old.weights_digest(a.online.state_dict()),files={n:r.digest(ROOT/f'{n}.pt') for n in ('initial','last','resume_latest')}))


def evaluate(plan):
    if (ROOT/'outcome.json').exists():return
    assert (ROOT/'training_proof.json').exists()
    c=next(c for c in plan['cases'] if c['part']=='timing_test');m=model(plan);results={};reference=None
    for label in ('initial','last','2h','24h','keep'):
        if (ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at evaluation-world boundary')
        a=agent(plan);restore_agent(ROOT/f'{label if label in ("initial","last") else "initial"}.pt',a,plan)
        result=run_world(plan,c,a,m,False,f'test.{label}',None if label in ('initial','last') else label)
        if reference is None:reference=result
        else:
            r.old.same_flow(reference['rows'],result['rows'])
            assert [(v['id'],v['arrival'],v['service'],v['access']) for v in reference['ledger']]==[(v['id'],v['arrival'],v['service'],v['access']) for v in result['ledger']]
        results[label]=result['metrics']
    b,t=results['2h'],results['last']
    checks=dict(completed_e2e=t['task_e2e']<=1.01*b['task_e2e'],penalized_e2e=t['task_penalized']<=1.01*b['task_penalized'],
        **{k:t[k]<=b[k] for k in ('censored','dropped','terminal','severe')},
        fewer_changes=t['changes']<b['changes'],less_switch=t['switch']<b['switch'],no_more_total_cost=t['total']<=b['total'])
    r.write(ROOT/'outcome.json',dict(results=results,checks=checks,passed=all(checks.values()),same_arrivals_verified=True,
        initial_to_last={k:results['last'][k]-results['initial'][k] for k in ('reward','task_e2e','task_penalized','p99','total','switch','changes')},
        evidence='one pre-registered new world; no statistical convergence or broad generalization claim'))


def diagnostic(plan,seed):
    c=next(c for c in plan['diagnostics'] if c['seed']==seed);dest=ROOT/f'recovery.{seed}.json'
    if dest.exists():return
    cfg,d,s,g=model(plan,seed);before=r.hashes(d,s)
    spec=r.read(r.CONFIG);e=r.world(c,plan['candidate'],dict(**spec['calibration'],family='transient'))
    control=RolloutControl(environment_seed=c['population'],sample_d=False,epsilon=0,fixed_decoder_key=c['decoder'])
    def monitor(label):
        holder={};starts={};events={}
        def cb(env,sim,p,phase):
            if phase=='start':
                event(label,p,'start',tail_seconds=8 if p==36 else 0);starts[p]=time.perf_counter();events[p]=sim.events if sim else 0
            else:
                event(label,p,'end',seconds=time.perf_counter()-starts[p],events=sim.events-events[p]);holder['sim']=sim
        return cb,holder
    cb,h=monitor(f'recovery.{seed}.prefix')
    with torch.no_grad():
        prefix=episode(replace(cfg,periods=12),e,d,s,g,c['scene'],'holdout',0,control=control,timing_policy=lambda *a:False,
            boundary=cb,profile=True,finalize=False,simulator_factory=r.ForkableMeasuredSimulator)[0]
        sim=h['sim'];x13=decode_placement(cfg,e,d(e).numpy(),c['decoder']).matrix
        matrices=[None]*14;matrices[12]=x13
        prefix+=episode(replace(cfg,periods=14),e,d,s,g,c['scene'],'holdout',0,control=control,recorded_matrices=matrices,
            continuation=(12,sim),boundary=cb,profile=True,finalize=False,simulator_factory=r.ForkableMeasuredSimulator)[0]
        sim=h['sim'];snapshot=r.physical_state(e,sim);candidate=decode_placement(cfg,e,d(e).numpy(),c['decoder']).matrix
    source=r.read(SOURCE/f'diagnostic/{c["id"]}.json')['arms']['1']['rows']
    # A nonterminal last cohort has arrivals but no matured score yet. Count
    # actual arrived requests for flow comparison only; do not release its
    # delay credit early or change its original absolute deadline.
    flow_prefix=[dict(z,requests=sum(z['start']<=q.arrival.time<z['end'] for q in sim.requests)) for z in prefix]
    r.old.same_flow(flow_prefix,source[:14]);assert [z['active_matrix'] for z in prefix]==[z['active_matrix'] for z in source[:14]]
    arms={}
    for action in (0,1):
        ee,ss=fork(e,sim);assert r.physical_state(ee,ss)==snapshot
        cb,hh=monitor(f'recovery.{seed}.{action}');pressure={}
        def boundary(env,physical,p,phase):
            cb(env,physical,p,phase)
            if phase=='start':
                dem=env.w.node_demand();work=dem.sum(0)[env.w.stage_service]*env.w.stages[:,0]
                pressure[p]=dict(work=work.tolist(),old_capacity=(sim.deployment@env.w.nodes[:,0]).tolist(),candidate_capacity=(candidate@env.w.nodes[:,0]).tolist())
        matrices=[None]*36;matrices[14]=candidate if action else None
        with torch.no_grad():
            suffix=episode(replace(cfg,periods=36),ee,d,s,g,c['scene'],'holdout',0,control=control,recorded_matrices=matrices,
                continuation=(14,ss),boundary=boundary,profile=True,simulator_factory=r.ForkableMeasuredSimulator)[0]
        full,ledger=r.score_full(prefix+suffix,hh['sim'],ee);full[-1]['residual_requests']=hh['sim'].active_requests
        assert max(z['conservation_error'] for z in full)<1e-6 and max(z['capacity_error'] for z in full)<1e-6
        arms[str(action)]=dict(rows=full,ledger=ledger,full=statistics(full,ledger,hh['sim'].active_requests),
            suffix=r.subset(full,ledger,15,36),pressure=pressure)
    r.old.same_flow(arms['0']['rows'],arms['1']['rows']);assert before==r.hashes(d,s) and snapshot==r.physical_state(e,sim)
    r.write(dest,dict(case=c,opening=snapshot,DS_hashes=before,old=matrix_hex(sim.deployment),candidate=matrix_hex(candidate),
        old_replicas=sim.deployment.sum(1).tolist(),candidate_replicas=candidate.sum(1).tolist(),arms=arms,
        source_prefix_verified=True,physical_gs=58,intervention_period=15,not_T_experience=True))


def worker(job,seed):
    plan=register();torch.set_num_threads(1)
    if job=='smoke':smoke(plan)
    elif job=='train':train(plan)
    elif job=='evaluate':evaluate(plan)
    elif job=='diagnostic':diagnostic(plan,seed)
    else:raise ValueError(job)


def sessions():
    path=ROOT/'sessions.json'
    return r.read(path) if path.exists() else dict(active_seconds=0.,jobs=[])


def supervised(job,seed=0):
    plan=register();state=sessions();left=min(7200-state['active_seconds'],43200-plan['prior_active_seconds']-state['active_seconds'])-180
    if left<30:raise RuntimeError('Active-time allowance exhausted')
    if any(x['status']=='running' for x in state['jobs']):raise RuntimeError('Unsettled child entry; resume reconciliation required')
    index=len(state['jobs']);entry=dict(job=job,seed=seed,status='running',at=r.now(),reserved_seconds=left,elapsed_seconds=0.)
    state['jobs'].append(entry);r.write(ROOT/'sessions.json',state)
    log=ROOT/f'logs/{job}.{seed}.log';log.parent.mkdir(exist_ok=True);start=time.perf_counter();reason=None
    print(f'{r.now()} starting {job} seed={seed}; remaining {left:.0f}s; physical {budget()["attempted_gs"]}/2016',flush=True)
    with log.open('ab') as f:
        process=subprocess.Popen([sys.executable,'-u','-B','scripts/exp094_run.py','--phase','worker','--job',job,'--seed',str(seed)],
            stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        state['jobs'][index]['pid']=process.pid;r.write(ROOT/'sessions.json',state)
        stamp=None;changed=start
        while process.poll() is None:
            elapsed=time.perf_counter()-start;p=ROOT/'progress.json';current=p.stat().st_mtime_ns if p.exists() else None
            if current!=stamp:stamp=current;changed=time.perf_counter()
            if elapsed>left-30 or time.perf_counter()-changed>180:
                reason='active time nearly exhausted' if elapsed>left-30 else 'no physical progress for 180s'
                (ROOT/'PAUSE_REQUESTED').write_text(reason,encoding='utf8')
            if elapsed>=left or time.perf_counter()-changed>300:
                process.kill();process.wait();break
            state['jobs'][index]['elapsed_seconds']=elapsed;r.write(ROOT/'sessions.json',state);time.sleep(2)
    elapsed=time.perf_counter()-start;state['active_seconds']+=elapsed
    state['jobs'][index].update(status='complete' if process.returncode==0 else 'failed/stopped',elapsed_seconds=elapsed,end=r.now(),exit_code=process.returncode,reason=reason)
    r.write(ROOT/'sessions.json',state)
    if process.returncode:raise RuntimeError(f'{job} failed/stopped; see {log}; no automatic retry')


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    for path in (ROOT/'worlds').glob('*.json'):
        data=r.read(path);rows=data['rows'];x=[z['period'] for z in rows]
        fig,axes=plt.subplots(5,1,figsize=(11,11),sharex=True)
        for ax,key in zip(axes[:3],('reward_raw','e2e_completed','p99')):
            values=[z['true_completed_sum']/z['true_completed'] if z.get('true_completed') else float('nan') for z in rows] if key=='e2e_completed' else [z[key] for z in rows]
            ax.plot(x,values,lw=.8);ax.set_ylabel(key if key!='e2e_completed' else 'Task E2E (s)')
        axes[3].plot(x[1:],data['training_utility'],lw=.8);axes[3].set_ylabel('T utility (not Reward)')
        axes[4].step(x,[z['action']=='REDEPLOY' for z in rows],where='post');axes[4].set(ylabel='R command',xlabel='Macro slot (2h); physical window24s')
        fig.suptitle(path.stem);fig.tight_layout();fig.savefig(folder/f'{path.stem}.png',dpi=120);plt.close(fig)
    for path in ROOT.glob('recovery.*.json'):
        data=r.read(path);fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
        for a,arm in data['arms'].items():
            rows=arm['rows'];x=[z['period'] for z in rows]
            for ax,field in zip(axes[:2],('reward_raw','e2e_penalized')):ax.plot(x,[z[field] for z in rows],label='K' if a=='0' else 'R');ax.set_ylabel(field)
            axes[2].plot(x,[sum(y['work_pending'] for y in z['cpu']) for z in rows],label=a)
        axes[0].legend();axes[2].set(ylabel='CPU unfinished work',xlabel='Macro slot; p15 intervention');fig.tight_layout();fig.savefig(folder/f'{path.stem}.png',dpi=120);plt.close(fig)


def report(status):
    proof=r.read(ROOT/'training_proof.json') if (ROOT/'training_proof.json').exists() else None
    outcome=r.read(ROOT/'outcome.json') if (ROOT/'outcome.json').exists() else None
    plan=r.read(ROOT/'protocol.json') if (ROOT/'protocol.json').exists() else None
    lines=['# EXP094：冻结新D/S的真实部署时机学习','',f'状态：**{status}**；更新 {r.now()}。',
        f'T正式训练：{"已完成672GS/668事实转移/1336梯度更新" if proof else "尚未完成"}；独立评价：{"已完成五组同流" if outcome else "尚未完成"}。',
        '目标是在任务时延与可靠性保持的条件下减少部署变化和资源代理成本。D一次产生28×32合法布局，S逐请求阶段调度，T选择KEEP/REDEPLOY。',
        'work060、32节点/28阶段/3500用户、Finish-PF、24秒窗口/2小时宏观步/tail8秒均沿EXP093。E2E从已采集输入的到达到最终CPU完成，不含采集与结果下行。',
        'EXP093两seed各5040GS、630D/40320S更新，四长期世界E2E约501.53→398.84ms。D/S独立质量通过；T因持续变化更新后462.74/456.26ms超过450ms而未运行。原失败及门槛不改。EXP094依据真实动作收益开启独立阶段。',
        '', '## 冻结身份、目标与预算',
        f'只读源模型：{plan["models"] if plan else "尚未登记"}。正式T仅Seed13新last；Seed17仅恢复诊断。S target按原冻结评价契约复制online后保持不变；不声称与训练resume target相同。',
        'T采用54维有限时域DDQN、gamma=1、lambda=1，训练效用=-C/C0-P/P0，固定正性能项，不是1%约束的数学保证。C0/P0只读新Seed13训练日志，尺度及SHA见scales.json。',
        '每世界T参数冻结后采集167条事实经验，再334次更新；没有在线物理反事实择优，没有强制动作、最短保持或副本下限。每槽即使KEEP也生成一个候选。',
        f'实际预算：{budget()}；累计活动：{sessions()}。EXP093先前活动秒数：{plan["prior_active_seconds"] if plan else "未核验"}。当前硬限制2016GS/2048梯度/2小时，且计入原12小时。',
        f'正式学习证明：{proof}。烟测使用独立世界，334次副本更新不计正式成果。',
        '', '## 独立测试：统一last，不据测试调参',
        '|策略|完成E2E ms|惩罚E2E ms|完成P99 ms|惩罚P99 ms|截尾/drop/末残留/严重|R/变化/no-op|初始费|持有费|后续switch|总费|',
        '|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|']
    if outcome:
        for name,m in outcome['results'].items():
            lines.append(f'|{name}|{m["task_e2e"]*1000:.3f}|{m["task_penalized"]*1000:.3f}|{m["completed_p99"]*1000:.3f}|{m["p99"]*1000:.3f}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{m["redeploy"]}/{m["changes"]}/{m["noop"]}|{m["initial"]:.6f}|{m["holding"]:.6f}|{m["switch"]:.6f}|{m["total"]:.6f}|')
        lines+=['',f'逐项验收：{outcome["checks"]}；综合通过={outcome["passed"]}。',f'initial→last差值（last-initial）：{outcome["initial_to_last"]}。',
            '可行性不等于学习收益；费用降低而时延或失败超限属于不可行节省。只有一个新的独立世界，不支持统计收敛或广泛泛化。']
        for name,m in outcome['results'].items():
            lines += [f'{name}保持行为：{m["holding_intervals"]}。候选调用168次，BOOT单列；末段是右删失，不能算完成周期。']
        t=outcome['results']['last'];a=outcome['results']['initial']
        comparable=[name for name in ('24h','keep') if outcome['results'][name]['task_e2e']<=1.01*outcome['results']['2h']['task_e2e'] and outcome['results'][name]['task_penalized']<=1.01*outcome['results']['2h']['task_penalized'] and all(outcome['results'][name][k]<=outcome['results']['2h'][k] for k in ('censored','dropped','terminal','severe'))]
        lines += [f'满足同样性能条件的简单基线：{comparable}；其中总费低于T的：{[name for name in comparable if outcome["results"][name]["total"]<t["total"]]}。',
            '下一阶段：'+('此单世界结果仅支持进一步独立确认，尚不足以直接联合长训。' if outcome['passed'] else '本轮T未达到综合目标；先按具体失败项研究，不能以减少部署次数掩盖性能或费用问题，不自动开启联合训练。')]
    else:lines+=['尚无正式测试结果，不能以烟测替代成功结论。']
    lines+=['','## 历史新模型基线与诊断（不作为本轮新测试）']
    for seed in r.SEEDS:
        for rule in ('2h','24h','keep'):
            path=SOURCE/f'evaluation/final.{seed}.0.last.{rule}.json'
            if path.exists():
                m=r.read(path)['metrics'];lines.append(f'EXP093 {seed}/{rule}: E2E={m["task_e2e"]:.6f}s，惩罚={m["task_penalized"]:.6f}s，总费={m["total"]:.6f}，变化={m["changes"]}，截尾={m["censored"]}，严重={m["severe"]}。')
        for family,index in [('stable',0),('transient',1),('persistent',2)]:
            path=SOURCE/f'diagnostic/diagnostic.{seed}.{index:03d}.json'
            if path.exists():
                x=r.read(path);lines.append(f'EXP093 {seed}/{family}: 48h KEEP E2E={x["arms"]["0"]["local48h"]["task_e2e"]:.6f}s，R={x["arms"]["1"]["local48h"]["task_e2e"]:.6f}s。')
    lines+=['Seed17短扰动时p13重部署之后长期KEEP暴露严重风险；不能据此推断T必然失败，也不能让该诊断重新阻止已授权Seed13试验。','', '## p15恢复诊断：同状态一次干预后KEEP']
    for seed in r.SEEDS:
        path=ROOT/f'recovery.{seed}.json'
        if not path.exists():lines.append(f'{seed}：未完成。');continue
        x=r.read(path);a,b=(x['arms'][str(v)]['suffix'] for v in (0,1))
        lines.append(f'{seed}: p15–36 KEEP/R完成E2E={a["task_e2e"]:.6f}/{b["task_e2e"]:.6f}s，惩罚={a["task_penalized"]:.6f}/{b["task_penalized"]:.6f}s，截尾={a["censored"]}/{b["censored"]}，CPU终工作={a["cpu_end"]:.6f}/{b["cpu_end"]:.6f}。第2阶段（index1）副本{x["old_replicas"][1]}→{x["candidate_replicas"][1]}；所有阶段列表：{x["old_replicas"]}→{x["candidate_replicas"]}。')
        for action,arm in x['arms'].items():
            suffix=[z for z in arm['rows'] if z['period']>=15]
            candidate=[z['period'] for i,z in enumerate(suffix) if all(v['censored']==0 for v in suffix[i:])]
            first=min(candidate) if candidate else None
            lines.append(f'{seed}/{"K" if action=="0" else "R"} 首个此后cohort均无截尾的槽：{first}；距p15起点至该槽窗口结束：{(first-14)*24 if first else "N/A"}物理秒/{(first-14)*2 if first else "N/A"}宏观小时。这是回顾性截尾恢复描述，不保证队列已清空。')
            for z in suffix:
                lines.append(f'  p{z["period"]}: penalty={z["e2e_penalized"]:.6f}s，censor={z["censored"]}，CPU={sum(v["work_pending"] for v in z["cpu"]):.6f}，link={sum(v["work_pending"] for v in z["wired"]):.6f}。')
        lines.append('诊断只说明指定旧状态及KEEP续策下当前候选的恢复能力；不进入Replay，不是T提前预测扰动恢复的证据。')
    lines+=['','## 限制、复现与证据',
        'CU仍为合成有效算力，不能等同某款处理器GHz；RAM/SSD为每副本配额抽象，不声称真实独占镜像字节。日内形状固定、相位随机，长期驻留/相关残差沿EXP093。本轮未修改环境或成本。24s代表窗口不等于完整两小时事件重放。',
        '原Reward沿period_mean及原费用；T效用沿任务惩罚分子与资源总费，两者分别作图。已完成任务均值、原截止惩罚均值、末尾残留各自保留。',
        '执行：python scripts/exp094_run.py --phase all；暂停：--phase pause；退出后恢复：--phase all --resume；只重绘报告：--phase report。',
        '模型initial/last/resume_latest本地保存；完整账本worlds/、recovery.*.json；原始components/更新update_attempts.jsonl；预算budget.json、sessions.json；协议protocol.json、尺度scales.json；轻量证据compact/。',
        f'当前源码提交：{r.old.source()["commit"]}。备份凭证backup_receipt.json；源EXP093及用户已有文件不覆盖。']
    for path in sorted((ROOT/'figures').glob('*.png')):lines+=['',f'![{path.stem}](../../../{path.as_posix()})']
    (RESEARCH/'AI_RESEARCH_REVIEW.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def archive():
    compact=ROOT/'compact';compact.mkdir(exist_ok=True);manifest=[]
    for path in list((ROOT/'worlds').glob('*.json'))+list(ROOT.glob('recovery.*.json')):
        data=r.read(path);manifest.append(dict(path=path.as_posix(),bytes=path.stat().st_size,sha256=r.digest(path)))
        groups=list(data['arms'].values()) if 'arms' in data else [data]
        for group in groups:
            group.pop('ledger',None);group.pop('raw_components',None)
            for row in group['rows']:
                for key in ('completed_delays','penalized_delays','d_latent','d_mean'):row.pop(key,None)
        r.write(compact/path.name,data)
    for path in ROOT.glob('*.pt'):manifest.append(dict(path=path.as_posix(),bytes=path.stat().st_size,sha256=r.digest(path)))
    r.write(ROOT/'local_manifest.json',manifest)
    selected=[Path('scripts/exp094_run.py'),*RESEARCH.glob('*.md'),*ROOT.glob('*.json'),*compact.glob('*.json'),*(ROOT/'figures').glob('*.png')]
    if (ROOT/'update_attempts.jsonl').exists():selected.append(ROOT/'update_attempts.jsonl')
    branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip();assert branch=='exp094-timing-learning'
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],text=True).splitlines();assert all('EXP094' in v or 'exp094' in v for v in staged)
    subprocess.run(['git','add','-f','--pathspec-from-file=-','--pathspec-file-nul'],input=b''.join(p.as_posix().encode()+b'\0' for p in selected),check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:subprocess.run(['git','commit','-m','EXP094 archive actual timing learning and physical evidence'],check=True)
    subprocess.run(['git','push','-u','origin',branch],check=True,timeout=90)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin',f'refs/heads/{branch}'],text=True,timeout=30).split()[0];assert remote==sha
    r.write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha,remote=remote))


def reconcile(resume):
    state=sessions()
    for entry in state['jobs']:
        if entry['status']!='running':continue
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
            kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];kernel.CloseHandle.argtypes=[wintypes.HANDLE]
            handle=kernel.OpenProcess(0x1000,False,entry.get('pid',0))
            if handle:
                code=wintypes.DWORD();kernel.GetExitCodeProcess(handle,ctypes.byref(code));kernel.CloseHandle(handle)
                if code.value==259:raise RuntimeError(f'Previous child PID {entry["pid"]} still active; no duplicate launch')
        if not resume:raise RuntimeError('Unsettled prior session requires explicit --resume')
        state['active_seconds']+=entry['reserved_seconds'];entry.update(status='abnormal exit conservatively charged',charged_seconds=entry['reserved_seconds'])
        r.write(ROOT/'sessions.json',state)
    pause=ROOT/'PAUSE_REQUESTED'
    if pause.exists():
        if not resume:raise RuntimeError('Pause marker exists: use --resume after prior process exits')
        pause.unlink()


def completion():
    plan=register();proof=r.read(ROOT/'training_proof.json');outcome=r.read(ROOT/'outcome.json')
    assert proof['T_updates']==1336 and proof['factual_transitions']==668
    for seed in r.SEEDS:
        assert (ROOT/f'recovery.{seed}.json').exists()
        assert r.digest(plan['models'][str(seed)]['path'])==plan['models'][str(seed)]['sha256']
    assert budget()['attempted_gs']<=2016 and budget()['gradients']<=2048
    r.write(ROOT/'completion_audit.json',dict(complete=True,at=r.now(),T_updates=1336,D_updates=0,S_updates=0,
        smoke_updates=334,formal_GS=672,formal_transitions=668,test_GS=840,recovery_GS=116,budget=budget(),
        source_models_unchanged=True,passed=outcome['passed'],no_joint_training=True))


def all_phases(smoke_only=False):
    status='running';start=time.perf_counter();active_before=sessions()['active_seconds']
    try:
        plan=register()
        if not (ROOT/'smoke.json').exists():supervised('smoke')
        if smoke_only:status='smoke complete; official random initial saved, formal training not yet started';return
        estimate=r.read(ROOT/'estimate.json');remaining=min(7200-sessions()['active_seconds'],43200-plan['prior_active_seconds']-sessions()['active_seconds'])
        # Do not reapply a full-run estimate after partial completion.
        remaining_gs=(0 if (ROOT/'training_proof.json').exists() else 672)+(0 if (ROOT/'outcome.json').exists() else 840)+sum(58 for seed in r.SEEDS if not (ROOT/f'recovery.{seed}.json').exists())
        projected=estimate['upper_seconds']*remaining_gs/1628
        if projected>remaining:raise RuntimeError(f'Measured remaining upper estimate {projected:.1f}s exceeds active allowance {remaining:.1f}s')
        r.write(ROOT/'eta.json',dict(at=r.now(),remaining_gs=remaining_gs,nominal_seconds=projected/1.75,upper_seconds=projected,
            earliest=(datetime.fromisoformat(r.now())+timedelta(seconds=projected/1.75)).isoformat(),latest=(datetime.fromisoformat(r.now())+timedelta(seconds=projected)).isoformat()))
        print('MEASURED ETA '+json.dumps(r.read(ROOT/'eta.json')),flush=True)
        if not (ROOT/'training_proof.json').exists():supervised('train')
        if not (ROOT/'outcome.json').exists():supervised('evaluate')
        for seed in r.SEEDS:
            if (ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at stage boundary')
            if not (ROOT/f'recovery.{seed}.json').exists():supervised('diagnostic',seed)
        completion();status='complete: all registered stages executed; scientific success is reported separately'
    except Exception as exc:
        status='incomplete/stopped: '+repr(exc)
        r.write(ROOT/'error.json',dict(at=r.now(),error=repr(exc),traceback=traceback.format_exc()))
        raise
    finally:
        r.write(ROOT/'status.json',dict(at=r.now(),status=status))
        figures();report(status)
        try:archive()
        except Exception as exc:r.write(ROOT/'backup_error.json',dict(at=r.now(),error=repr(exc)))
        state=sessions();state['active_seconds']=max(state['active_seconds'],active_before+time.perf_counter()-start)
        state['includes_parent_overhead']=True;r.write(ROOT/'sessions.json',state)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','register','smoke','worker','pause','report'],default='all')
    parser.add_argument('--job');parser.add_argument('--seed',type=int,default=0);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=='pause':(ROOT/'PAUSE_REQUESTED').write_text('User requested safe world-boundary pause '+r.now(),encoding='utf8');return
    if args.phase=='worker':worker(args.job,args.seed);return
    with run_lock(RunFiles(ROOT,nested=True)):
        if args.phase=='register':register();report('registered; no physics yet')
        elif args.phase=='report':figures();report(r.read(ROOT/'status.json')['status'])
        else:reconcile(args.resume);all_phases(args.phase=='smoke')


if __name__=='__main__':main()

