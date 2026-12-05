"""EXP100: restore EXP093 and train only timing, with bounded execution."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from copy import deepcopy
from contextlib import contextmanager
import hashlib
import json
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp093_run as r, exp093_learning as ds, exp093_timing as old_t, exp088_run as physics
from edge_joint.continuous_timing import ContinuousTiming
from edge_joint.constrained_timing import Transition
from edge_joint.adaptive_storage import publish, run_lock
from scripts.exp090_run import statistics

ROOT=Path('runs/results/EXP100'); DOC=Path('research/EXP100')
SOURCE=Path('runs/results/EXP093'); BASE='95236e9b228aec4b1c388465219bcc61525f2dba'
BRANCH='exp100-exp093-timing-recovery'; DEADLINE='2026-12-01T08:00:00+08:00'
ARMS=('fixed_lambda','adaptive_lambda')
POLICIES=('initial','fixed_lambda','adaptive_lambda','2h','24h','keep')

def now(): return datetime.now(timezone(timedelta(hours=8)))
def key(*xs): return r.stable_seed('EXP100-v1',*xs)
def write(path,value): r.write(path,value)
def read(path): return r.read(path)
def append(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
def remaining(): return max(0.,(datetime.fromisoformat(DEADLINE)-now()).total_seconds())
def elapsed(p):
    session=ROOT/'task_session.json'
    start=read(session)['task_started_at'] if session.exists() else p['started']
    return (now()-datetime.fromisoformat(start)).total_seconds()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def register():
    if (ROOT/'protocol.json').exists():return read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==BASE
    original=read(SOURCE/'learning_plan.json');proofs={};models={}
    for seed in (20261113,20261117):
        folder=SOURCE/f'seed{seed}';proof=read(folder/'proof.json')
        assert proof['complete'] and (proof['gs'],proof['D_updates'],proof['S_updates'])==(5040,630,40320)
        models[str(seed)]={}
        for name in ('initial','best','last','resume_latest'):
            file=folder/f'{name}.pt';h=sha(file);assert h==proof['files'][name]
            models[str(seed)][name]=dict(path=str(file),sha256=h,bytes=file.stat().st_size)
        proofs[str(seed)]=proof
    # Compute units from original TRAINING ONLY. No register/train of old runs.
    C=P=A=0.;n=0;source=SOURCE/'seed20261113/train.jsonl'
    with source.open(encoding='utf8') as f:
        for line in f:
            z=json.loads(line);n+=1;C+=z['holding_cost']+z['switch_cost'];P+=sum(z['penalized_delays']);A-=z['reward_raw']
    assert n==5040 and min(C,P,A)>0
    scales=dict(C0=C/n*168,P0=P/n*168,A0=A/n*168,bA=-1/167,mean_cost_C0=1/167,
                mean_P_P0=1/167,b0=-2/167,source=str(source),source_sha256=sha(source),source_steps=n)
    prior=set()
    def collect(z):
        if isinstance(z,dict):
            for k,v in z.items():
                if k in ('population','scene','decoder','d_noise') and isinstance(v,int):prior.add(v)
                collect(v)
        elif isinstance(z,list):
            for v in z:collect(v)
    for folder in ROOT.parent.glob('EXP*'):
        if folder==ROOT:continue
        for name in ('protocol.json','learning_plan.json','case_registry.json'):
            if (folder/name).exists():collect(read(folder/name))
    cases=[]
    for part,count,split,slots in [('train',8,'train',168),('validation',1,'fixed',168),('test',3,'holdout',168),('smoke',1,'train',168),('ds_smoke',1,'train',8)]:
        for i in range(count):
            c=dict(id=f'{part}.20261113.{i:02d}',part=part,index=i,seed=20261113,slots=slots,split=split,
                   **{k:key(part,i,k) for k in ('population','scene','decoder')})
            for k in ('population','scene','decoder'):assert c[k] not in prior;prior.add(c[k])
            cases.append(c)
    deps=r.dependencies()
    deps.update({str(f).replace('\\','/'):sha(f) for f in Path('edge_s').rglob('*.py')})
    for f in ['scripts/exp100_run.py','scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp093_timing.py','scripts/exp088_run.py','scripts/exp090_run.py']:
        deps[f]=sha(f)
    p=dict(experiment='EXP100',base=BASE,branch=BRANCH,started=now().isoformat(),deadline=DEADLINE,
           candidate=original['candidate'],timing=dict(ds_seed=20261113),cases=cases,scales=scales,models=models,
           source_proofs=proofs,arms=ARMS,policies=POLICIES,horizon=168,gamma=1.,input_dim=54,
           target='-cost/C0-lambda*released_P/P0',b0=scales['b0'],epsilon=dict(start=.2,end=.05,decay_decisions=1002),
           updates=dict(every_environment_steps=8,per_new_transition=2,cap_per_batch=16,warmup=64,batch=64,
                        lr=3e-4,clip=5,buffer=20000,hard_sync=64,formal_per_arm=2546),
           feedback=dict(initial=1.,step=10.,clip_g=.10,lower=1.,upper=10.,budget=1.01,
                         source='exploring adaptive training episode only',apply='before NEXT episode; last proposal not applied'),
           validation_after=[0,4,8],test_episodes=18,planned_physical_steps=8480,physical_limit=8816,
           formal_T_update_limit=5092,engineering_T_update_limit=18,DS_smoke_updates=dict(D=1,S=64),
           planned_full_episodes=50,tail_seconds=408,dependencies=deps,python=sys.version,torch=torch.__version__,threads=1,
           resume='complete episode checkpoint only; incomplete physical attempts retained and charged; no automatic expansion',
           criteria=dict(weighted_completed_e2e_ratio=1.01,weighted_penalized_e2e_ratio=1.01,
                         reliability='each case censor/drop/terminal/severe no higher and completion rate no lower than 2h',
                         economics='aggregate changes/switch strictly lower; total not higher',P99='diagnostic, no added gate'))
    write(ROOT/'protocol.json',p);write(ROOT/'scales.json',scales)
    (ROOT/'models').mkdir(exist_ok=True)
    initial=new_agent(p)
    assert initial.updates==0 and len(initial.replay)==0 and not initial.optimizer.state
    publish(ROOT/'models/initial.pt',dict(identity=identity(p,'initial'),agent=initial.state(),episodes=0,hash=ahash(initial)))
    write(ROOT/'initialization.json',dict(network_seed=key('network'),sampling_seed=key('sampling'),behavior_seed=key('behavior'),
          T_online=ahash(initial),T_target=r.old.weights_digest(initial.target.state_dict()),T_updates=0,replay=0,
          optimizer_states=0,loaded_prior_T=False,arms_start_identical=True))
    write(ROOT/'restoration_audit.json',dict(base=BASE,models=models,proofs=proofs,
          protected_source_diff=subprocess.check_output(['git','diff',BASE,'--','edge_d','edge_s','edge_joint','configs','scripts'],text=True),
          previous_branch='exp099-continuous-joint-learning',preservation_manifest='preservation/manifest.json'))
    return p

def verify(p):
    for f,h in p['dependencies'].items():assert sha(f)==h,'Changed execution dependency '+f
    for models in p['models'].values():
        assert sha(models['last']['path'])==models['last']['sha256']

def new_agent(p):
    return ContinuousTiming(key('network'),key('sampling'),key('behavior'),'B',p['scales'])
def ahash(a):return r.old.weights_digest(a.online.state_dict())
def identity(p,arm):return r.fp(dict(protocol=r.fp(p),arm=arm,b0=p['b0']))
def save(p,arm,a,episodes,name='resume_latest'):
    (ROOT/'models').mkdir(parents=True,exist_ok=True)
    publish(ROOT/f'models/{arm}.{name}.pt',dict(identity=identity(p,arm),agent=a.state(),episodes=episodes,hash=ahash(a)))
def load(p,arm):
    a=new_agent(p);f=ROOT/f'models/{arm}.resume_latest.pt'
    if not f.exists():return a,0
    z=torch.load(f,map_location='cpu',weights_only=False);assert z['identity']==identity(p,arm)
    a.restore(z['agent']);assert ahash(a)==z['hash'];return a,z['episodes']
def case(p,part,i=0):return next(c for c in p['cases'] if c['part']==part and c['index']==i)
def budget():
    f=ROOT/'physical_budget.json'
    return read(f) if f.exists() else dict(attempted=0,completed=0,events=0,tail_seconds_attempted=0,tail_seconds_completed=0,T_formal_updates=0,T_engineering_updates=0)
def charge(p,run,period,start,tail=0,**more):
    b=budget()
    if start:
        assert b['attempted']<p['physical_limit'];b['attempted']+=1;b['tail_seconds_attempted']+=tail
    else:
        b['completed']+=1;b['events']+=more['events'];b['tail_seconds_completed']+=tail
    write(ROOT/'physical_budget.json',b)
    row=dict(at=r.now(),run=run,period=period,start=start,**more)
    append(ROOT/'attempts.jsonl',row);write(ROOT/'worker_progress.json',row)
def gradients(p,a,count,run,period,engineering=False):
    b=budget();field='T_engineering_updates' if engineering else 'T_formal_updates'
    limit=p['engineering_T_update_limit'] if engineering else p['formal_T_update_limit']
    assert b[field]+count<=limit;b[field]+=count;write(ROOT/'physical_budget.json',b)
    for _ in range(count):append(ROOT/'updates'/f'{run}.jsonl',dict(run=run,period=period,**a.update()))

def run_episode(p,c,a,model,train,run,policy=None,stop_after=None):
    dest=ROOT/f'episodes/{run}.json'
    input_id=r.fp(dict(protocol=r.fp(p),case=c,policy=policy,online=ahash(a),lambda_value=a.lam,train=train))
    if dest.exists() and not train and stop_after is None:
        z=read(dest);assert z['identity']==input_id;return z
    tick=time.perf_counter();e=r.world(c,p['candidate']);ctx=physics.context();sim=None;rows=[];cohorts=[];trans=[];batch_new=0
    prepared=physics.observation(e,sim,ctx,1,c,model);before=r.hashes(model[1],model[2]);beforeT=ahash(a);beforeU=a.updates
    beforeS_updates=model[2].updates;beforeS_actions=model[2].actions;lambda_collection=a.lam
    for period in range(1,(stop_after or 168)+1):
        tail=8 if period==168 else 0;charge(p,run,period,True,tail)
        obs=None if period==1 else [*prepared['x'],(169-period)/167]
        eps=a.epsilon() if train else 0.
        action,q,explored=(1,None,False) if period==1 else a.act(obs,eps)
        if period>1 and policy:action=int(policy=='2h' or policy=='24h' and (period-1)%12==0)
        if train and period>1:a.decisions+=1
        start=time.perf_counter();events=sim.events if sim else 0
        sim,row,cohort=physics.step(e,sim,ctx,period,c,model,prepared,action,finalize=period==168)
        charge(p,run,period,False,tail,seconds=time.perf_counter()-start,events=sim.events-events,inflight=sim.active_requests)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        nxt=physics.observation(e,sim,ctx,period+1,c,model) if period<168 else None
        row.update(t_action=None if period==1 else action,q_centered=q,t_epsilon=eps,t_explored=explored,
                   lambda_collection=lambda_collection,b0=a.b,T_updates_at_action=a.updates)
        row['legacy_r_train_unused']=row.pop('r_train');rows.append(row);cohorts.append(cohort)
        if period>1:
            released=[rows[-2]]+([row] if period==168 else [])
            assert all(sim.now>=v['score_deadline'] for v in released)
            P=sum(sum(v['penalized_delays']) for v in released);N=sum(v['requests'] for v in released)
            cost=row['holding_cost']+row['switch_cost'];audit=prepared['audit']
            t=Transition(obs,action,[*nxt['x'],(168-period)/167] if nxt else [0.]*54,period==168,period,169-period,
               cost,P,N,sum(v['delay_cost'] for v in released),c['id'],'factual',audit['deployment_age_seconds']/3600,
               audit['command_age_seconds']/3600,a.decisions if train else period-1,
               observation_available_micro=(period-1)*24,credit_available_micro=sim.now)
            trans.append(t)
            row.update(released_P=P,released_N=N,released_cohorts=[v['period'] for v in released],
                       credit_available_micro=sim.now,utility_train=a.utilities([t])[0])
            if train:a.add([t]);batch_new+=1;a.factual_clock+=1
            append(ROOT/'prefix'/f'{run}.jsonl',dict(period=period,previous_scored=rows[-2],credit=asdict(t)))
        else:row.update(utility_train=None,released_P=0,released_N=0,released_cohorts=[])
        prepared=nxt
        if train and period%8==0:
            count=min(16,2*batch_new) if len(a.replay)>=64 else 0
            gradients(p,a,count,run,period,engineering=stop_after is not None);batch_new=0
            assert sim.now==period*24+(8 if period==168 else 0)
    assert before==r.hashes(model[1],model[2]) and model[2].updates==beforeS_updates
    model[2].actions=beforeS_actions
    if stop_after:
        return dict(run=run,steps=stop_after,seconds=time.perf_counter()-tick,updates=a.updates-beforeU,
                    initial_hash=beforeT,final_hash=ahash(a),DS_hashes=before,tail_seconds=0,inflight=sim.active_requests,
                    next_observation=[*prepared['x'],(168-stop_after)/167],terminated=False)
    ledger=ds.attach_real_completions(rows,sim);m=statistics(rows,ledger,sim.active_requests)
    C=m['total'];P=sum(sum(v['penalized_delays']) for v in rows);c1=rows[0]['holding_cost']+rows[0]['switch_cost']
    us=a.utilities(trans);expected=-(C-c1)/a.scales['C0']-lambda_collection*P/a.scales['P0']
    assert np.isclose(sum(us),expected,atol=1e-9,rtol=1e-9)
    assert sorted(i for z in rows for i in z['released_cohorts'])==list(range(1,169))
    assert sum(t.released_N for t in trans)==m['requests'] and np.isclose(sum(t.released_P for t in trans),P)
    for row in rows:
        row.update(penalized_delay_sum=sum(row['penalized_delays']),requests_arrived=row['requests'])
    m.update(utility_collection=expected,utility_eval1=-(C-c1)/a.scales['C0']-P/a.scales['P0'],
             candidate_calls=168,candidate_seconds=sum(z['candidate_decode_seconds'] for z in rows),completion_rate=m['completed']/m['requests'])
    if not train:assert ahash(a)==beforeT and a.updates==beforeU
    result=dict(identity=input_id,case=c,run=run,train=train,policy=policy,rows=rows,ledger=ledger,metrics=m,
                raw_components=[asdict(t) for t in trans],T_initial=beforeT,T_final=ahash(a),T_updates_before=beforeU,T_updates=a.updates,
                lambda_collection=lambda_collection,DS_hashes=before,seconds=time.perf_counter()-tick,
                trace_hash=r.fp([[v[k] for k in ('id','arrival','service','access')] for v in ledger]),
                credit_error=sum(us)-expected,source_protocol=r.fp(p))
    write(dest,result)
    compact={k:v for k,v in result.items() if k not in ('ledger','raw_components','rows')}
    fields=('period','gs','action','t_action','q_centered','t_epsilon','t_explored','lambda_collection','b0',
       'T_updates_at_action','reward_raw','reward_net','requests','completed','censored','drops','true_completed','true_completed_sum',
       'e2e_completed','e2e_penalized','p95','p99','holding_cost','switch_cost','released_P','released_N','released_cohorts',
       'utility_train','credit_available_micro','score_deadline','candidate_decode_seconds','candidate_matrix','active_matrix',
       'old_matrix','timing_observation','backlog_in','backlog_out','events','changed_bits','conservation_error','capacity_error',
       'penalized_delay_sum','requests_arrived')
    compact['rows']=[{k:z.get(k) for k in fields} for z in rows]
    for out,z in zip(compact['rows'],rows):
        audit=z.get('timing_audit') or {}
        out['timing_summary']={k:audit.get(k) for k in ('pressure_old','pressure_new','deployment_age_seconds','command_age_seconds')}
    write(ROOT/f'compact/{run}.json',compact)
    print(r.now(),run,'Reward',m['reward'],'E2E',m['task_e2e'],'K/R',m['keep'],m['redeploy'],'seconds',result['seconds'],flush=True)
    return result

def feedback(p,i):
    path=ROOT/f'feedback/{i}.json'
    if path.exists():return read(path)
    ref=read(ROOT/f'episodes/train.{i:02d}.2h.json');a=read(ROOT/f'episodes/train.{i:02d}.adaptive_lambda.json')
    fixed=read(ROOT/f'episodes/train.{i:02d}.fixed_lambda.json')
    assert a['trace_hash']==fixed['trace_hash']==ref['trace_hash']
    assert a['metrics']['requests']==ref['metrics']['requests'] and ref['metrics']['penalized_sum']>0
    g=a['metrics']['penalized_sum']/ref['metrics']['penalized_sum']-1.01;step=float(np.clip(g,-.1,.1))
    new=float(np.clip(a['lambda_collection']+10*step,1,10))
    z=dict(index=i,g_raw=g,g_clipped=step,lambda_used=a['lambda_collection'],lambda_next_proposed=new,
           apply_next_episode=i<7,applied_to_this_episode=False,metrics_adaptive=a['metrics'],metrics_reference=ref['metrics'])
    if i==0:
        assert fixed['T_final']==a['T_final']
        assert [(v['t_action'],v['active_matrix'],v['reward_raw']) for v in fixed['rows']]==[(v['t_action'],v['active_matrix'],v['reward_raw']) for v in a['rows']]
        z['first_arm_trajectories_identical']=True
    write(path,z);return z

def smoke(p):
    if (ROOT/'smoke.json').exists():return
    # Use original EXP093 smoke verbatim, redirecting only its output and case.
    original_root,original_case,original_event=r.ROOT,ds.case,ds.write_event
    def smoke_event(stage,run,period,kind,**kw):
        original_event(stage,run,period,kind,**kw)
        more={k:v for k,v in kw.items() if k!='tail_seconds'}
        charge(p,'ds_smoke',period,kind=='start',8 if period==8 else 0,**more)
    try:
        r.ROOT=ROOT/'ds_smoke';r.ROOT.mkdir(parents=True,exist_ok=True)
        ds.case=lambda *args,**kw:case(p,'ds_smoke')
        ds.write_event=smoke_event
        z=ds.smoke(dict(candidate=p['candidate']))
    finally:r.ROOT=original_root;ds.case=original_case;ds.write_event=original_event
    if not (ROOT/'ds_smoke_charged.json').exists():
        write(ROOT/'ds_smoke_charged.json',dict(D_updates=z['D_updates'],S_updates=z['S_updates'],seconds=z['seconds']))
    a=new_agent(p);model=old_t.ds_model(p)
    prefix=ROOT/'prefix/timing_smoke.jsonl'
    attempt_lines=[json.loads(x) for x in (ROOT/'attempts.jsonl').read_text().splitlines()]
    complete=[z for z in attempt_lines if z['run']=='timing_smoke' and not z['start']]
    if len(complete)==72 and prefix.exists():
        # The first smoke finished physics but its in-memory restore assertion failed.
        # Reconstruct the SAME 71 transitions; charge repeated gradients, no new GS.
        records=[json.loads(x) for x in prefix.read_text(encoding='utf8').splitlines()]
        transitions=[Transition(**x['credit']) for x in records]
        assert len(transitions)==71 and transitions[-1].period==72
        a.add(transitions);a.decisions=a.factual_clock=71
        gradients(p,a,16,'smoke_state_reconstruction',72,engineering=True)
        t=dict(run='timing_smoke',steps=72,updates=16,initial_hash=ahash(new_agent(p)),final_hash=ahash(a),
               DS_hashes=r.hashes(model[1],model[2]),tail_seconds=0,inflight=complete[-1]['inflight'],
               next_observation=transitions[-1].next_obs,terminated=False,
               seconds=sum(v['seconds'] for v in complete),timing_scope='completed physical function calls only',
               reconstructed_from_recorded_transitions=True,physical_repeated=False)
    else:t=run_episode(p,case(p,'smoke'),a,model,True,'timing_smoke',stop_after=72)
    assert t['updates']==16 and t['initial_hash']!=t['final_hash']
    checkpoint=ROOT/'models/smoke_restore_discarded.pt'
    publish(checkpoint,a.state())
    b=new_agent(p);b.restore(torch.load(checkpoint,map_location='cpu',weights_only=False))
    for clone in (a,b):gradients(p,clone,1,'smoke_restore',72,engineering=True)
    assert ahash(a)==ahash(b) and a.sampling.bit_generator.state==b.sampling.bit_generator.state
    # Fixed coordinate and causal finite-return checks, including terminal.
    u=np.array([-.2,-.3,-.4]);qnext=np.array([.1,.2,.0]);h=np.array([3,2,1]);done=np.array([False,False,True]);b0=p['b0']
    y=u-b0+(~done)*qnext
    mapped=u+(~done)*(qnext+(h-1)*b0)-h*b0
    assert np.allclose(y,mapped) and np.isclose(sum(u-b0),sum(u)-3*b0)
    write(ROOT/'smoke.json',dict(DS={k:v for k,v in z.items() if k!='rows'},T=t,restored_next_update_identical=True,
          finite_mapping_verified=True,formal_models_not_initialized_from_smoke=True,engineering_T_updates=budget()['T_engineering_updates']))

def worker(p,job):
    verify(p)
    if job=='smoke':smoke(p);return
    part,idx,label,*more=job.split(':');i=int(idx);model=old_t.ds_model(p)
    if part=='train' and label in ARMS:
        a,n=load(p,label)
        if n>i:return
        assert n==i
        if i:
            fb=feedback(p,i-1);lam=1. if label=='fixed_lambda' else fb['lambda_next_proposed'];a.block_sync(lam)
        z=run_episode(p,case(p,'train',i),a,model,True,f'train.{i:02d}.{label}')
        save(p,label,a,i+1);save(p,label,a,i+1,'last')
        expected=208+i*334;assert a.updates==expected and len(a.replay)==(i+1)*167
        if i+1 in (4,8):save(p,label,a,i+1,f'checkpoint{i+1}')
        return
    a=new_agent(p)
    if label in ARMS:
        a,n=load(p,label)
        if part=='validation':
            wanted=int(more[0])
            if n!=wanted:
                state=torch.load(ROOT/f'models/{label}.checkpoint{wanted}.pt',map_location='cpu',weights_only=False)
                assert state['identity']==identity(p,label) and state['episodes']==wanted
                a.restore(state['agent'])
        elif part=='test':assert n==8
    suffix='.'+more[0] if more else ''
    z=run_episode(p,case(p,part,i),a,model,False,f'{part}.{i:02d}.{label}{suffix}',policy=label if label in ('2h','24h','keep') else None)

def report(p):
    from scripts.exp100_report import generate
    generate(p)

def backup():
    files=[Path('scripts/exp100_run.py'),Path('scripts/exp100_report.py'),Path('edge_joint/continuous_timing.py')]
    files+=list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for sub in ('compact','feedback','updates','figures','logs'):
        files+=list((ROOT/sub).glob('*'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True,timeout=60)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','EXP100 restore EXP093 baseline and archive actual timing experiment'],check=True,timeout=60)
    sha_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=90)
    write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha_commit))

def run(p):
    with run_lock(ROOT):
        verify(p);status='running'
        def execute(job):
            if (ROOT/'PAUSE_REQUESTED').exists():raise InterruptedError('User pause requested')
            if remaining()<300:raise TimeoutError('Deadline report reserve')
            log=ROOT/'logs'/f'{job.replace(":",".")}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf8') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',job],stdout=f,stderr=subprocess.STDOUT)
                print(r.now(),job,'PID',child.pid,flush=True);tick=time.perf_counter()
                while child.poll() is None:
                    write(ROOT/'progress.json',dict(at=r.now(),status='running',job=job,pid=child.pid,
                          elapsed_seconds=elapsed(p),remaining_seconds=remaining()))
                    if remaining()<180:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
                        raise TimeoutError('Own child stopped at hard deadline reserve')
                    time.sleep(3)
                append(ROOT/'jobs.jsonl',dict(at=r.now(),job=job,seconds=time.perf_counter()-tick,exit_code=child.returncode))
                if child.returncode:raise RuntimeError('Failed '+job+'; see '+str(log))
        try:
            execute('smoke')
            for label in ('initial','2h','24h','keep'):execute(f'validation:0:{label}')
            for i in range(8):
                records=[read(f) for f in (ROOT/'compact').glob('*.json')]
                times=[z['seconds'] for z in records];per=max([180.]+times)
                jobs_left=(8-i)*3+(4 if i<4 else 2)+18
                estimated=jobs_left*per*1.25+600
                write(ROOT/'eta.json',dict(at=r.now(),jobs_remaining=jobs_left,seconds_low=jobs_left*np.median(times or [180.]),
                      seconds_high=estimated,finish_low=(now()+timedelta(seconds=jobs_left*float(np.median(times or [180.])))).isoformat(),
                      finish_high=(now()+timedelta(seconds=estimated)).isoformat(),deadline=DEADLINE))
                if estimated>remaining():raise TimeoutError('Conservative remaining full plan exceeds authorized deadline; no plan reduction')
                execute(f'train:{i}:2h')
                for label in ARMS:execute(f'train:{i}:{label}')
                feedback(p,i)
                if i+1 in (4,8):
                    for label in ARMS:execute(f'validation:0:{label}:{i+1}')
                    report(p)
            for i in range(3):
                for label in POLICIES:execute(f'test:{i}:{label}')
            status='complete'
        except Exception:
            status='incomplete';write(ROOT/'error.json',dict(at=r.now(),trace=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        finally:
            write(ROOT/'progress.json',dict(at=r.now(),status=status,pid=None,job=None,
                  elapsed_seconds=elapsed(p),remaining_seconds=remaining()))
            write(ROOT/'final_receipt.json',dict(at=r.now(),status=status,elapsed_seconds=elapsed(p),budget=budget()))
            report(p)
            try:backup()
            except Exception as exc:write(ROOT/'backup_error.json',dict(at=r.now(),error=str(exc)))

def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','register','job','report','pause','backup'],default='all');ap.add_argument('--job')
    args=ap.parse_args();p=register()
    if args.phase=='all':run(p)
    elif args.phase=='job':worker(p,args.job)
    elif args.phase=='report':report(p)
    elif args.phase=='backup':backup()
    elif args.phase=='pause':write(ROOT/'PAUSE_REQUESTED',dict(at=r.now()))
if __name__=='__main__':main()
