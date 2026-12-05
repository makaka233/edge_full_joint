"""EXP104: original EXP093 terminated D/S episodes, then original EXP100 T learning."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timedelta
import json
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp093_run as r, exp093_learning as ds, exp100_run as timing, exp102_run as old
from edge_joint import adaptive_training as at, joint_timing as joint
from edge_joint.adaptive_storage import publish, run_lock, random_state, restore_random
from scripts.exp090_run import statistics

ROOT=Path('runs/results/EXP104'); DOC=Path('research/EXP104'); BRANCH='exp104-alternating-learning'
SOURCE=Path('runs/results/EXP102'); SEED=20261113
read,write,sha,now=timing.read,timing.write,timing.sha,timing.now
digest=old.digest_state


def key(*v): return r.stable_seed('EXP104-v1', *v)


def make_case(part,index,slots):
    return dict(id=f'EXP104.{part}.{index}',seed=SEED,part=part,index=index,slots=slots,split='train',
                **{k:key(part,index,k) for k in ('population','scene','decoder')})


def budget():
    f=ROOT/'physical_budget.json'
    return read(f) if f.exists() else dict(attempted=0,completed=0,events=0,tail_attempted=0,tail_completed=0,
        D=0,baseline=0,S=0,T=0,engineering_D=0,engineering_baseline=0,engineering_S=0,engineering_T=0)


def append(path,z): timing.append(path,z)


def charge(p,name,period,start,tail=0,**more):
    b=budget()
    if start:
        assert b['attempted']<p['budget']['hard_gs'],'EXP104 physical budget exhausted'
        if (ROOT/'PAUSE_REQUESTED').exists(): raise RuntimeError('Pause requested; incomplete attempt retained')
    field='attempted' if start else 'completed';b[field]+=1
    b['tail_attempted' if start else 'tail_completed']+=tail
    if not start:b['events']+=more['events']
    write(ROOT/'physical_budget.json',b)
    z=dict(at=now().isoformat(),run=name,period=period,start=start,tail=tail,**more)
    append(ROOT/'attempts.jsonl',z);write(ROOT/'worker_progress.json',z)


def record_grad(name,counts,engineering=False):
    b=budget();prefix='engineering_' if engineering else ''
    for k,n in counts.items():b[prefix+k]+=n
    write(ROOT/'physical_budget.json',b)
    append(ROOT/'gradient_attempts.jsonl',dict(run=name,engineering=engineering,counts=counts,at=now().isoformat()))


def register():
    path=ROOT/'protocol.json'
    if path.exists():return read(path)
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True);(ROOT/'models').mkdir(exist_ok=True)
    source_p=read(SOURCE/'protocol.json')
    src=torch.load(SOURCE/'models/initial.pt',map_location='cpu',weights_only=False)
    assert src['identity']==r.fp(source_p) and src['state']['hashes']==source_p['initial_hashes']
    for f,z in source_p['inputs'].items():assert sha(f)==z['sha256'],f
    cases=[make_case('A_train',i,8) for i in range(21)]+[make_case('smoke',0,8),make_case('B_train',0,168)]
    evaluation=dict(next(c for c in source_p['cases'] if c['part']=='evaluation'))
    prior_keys=set()
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(x,int):prior_keys.add(x)
                visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for exp in range(93,104):
        for fn in ('protocol.json','learning_plan.json','case_registry.json'):
            f=Path(f'runs/results/EXP{exp}')/fn
            if f.exists():visit(read(f))
    keys=[c[k] for c in cases for k in ('population','scene','decoder')]
    assert len(keys)==len(set(keys)) and not set(keys)&prior_keys
    inputs={f:dict(z) for f,z in source_p['inputs'].items()}
    for f in [SOURCE/'protocol.json',SOURCE/'models/initial.pt',SOURCE/'compact/eval.0.initial.2h.json',
              SOURCE/'compact/eval.0.initial.T.json',SOURCE/'compact/eval.1.A.2h.json',
              Path('runs/results/EXP103/compact/eval.D_only.json')]:
        if f.exists():inputs[str(f)]=dict(sha256=sha(f),bytes=f.stat().st_size)
    dependencies=r.dependencies()
    for f in ('scripts/exp104_run.py','scripts/exp104_report.py','scripts/exp093_learning.py','scripts/exp093_run.py',
              'scripts/exp100_run.py','scripts/exp088_run.py','scripts/exp090_run.py','scripts/exp102_run.py'):
        dependencies[f]=sha(f)
    p=dict(experiment='EXP104',branch=BRANCH,base='7d3388a7c08702ec90968dedd3f8b331197d7bfc',
        started=now().isoformat(),seed=SEED,candidate=source_p['candidate'],scales=source_p['scales'],
        initial_hashes=source_p['initial_hashes'],initial_counts=source_p['initial_counts'],
        source_identity=r.fp(source_p),inputs=inputs,dependencies=dependencies,cases=cases,evaluation=evaluation,
        settings=asdict(r.settings(SEED)),
        budget=dict(smoke=8,A_train=168,A_eval=168,B_train=168,B_eval2h=168,B_evalT=168,
                    planned_gs=848,hard_gs=900,planned_tail_seconds=208,formal_D=21,formal_baseline=21,formal_S=1344,formal_T=334,
                    engineering_D=1,engineering_baseline=1,engineering_S=64,engineering_T=0),
        A_gate=dict(task_means_ratio=1.01,reward_relative_tolerance=.01,reliability='no increase censor/drop/terminal/severe or reduction completion rate',
                    p99='report only; no new threshold'),
        B_gate=dict(task_means_ratio=1.01,reliability='same as A',cost='changes and subsequent switch strictly lower; total not higher than latest DS fixed2h'),
        A='EXP093 original adaptive_training.episode+PeriodUpdates+update, 21 independent true-terminal 8-step episodes; original credit_targets; no external bootstrap',
        B='EXP100 run_episode and ContinuousTiming; frozen latest D/S, lambda1, unchanged training-only scales, gamma1, h54, update every8, same Replay/Adam/target',
        S_clock='A continues EXP093 DS episode/collection clock; B and evaluation do not age or write frozen S replay',
        T_replay='retain complete EXP100 legal training Replay and optimizer; no evaluation added; old/latest DS experience provenance disclosed',
        no_future_training='from-scratch entry implemented only after both stages positive; no large training executed in this round',
        resume='atomic full states at every true 8-step A episode and complete 168-step B episode; unfinished attempts charged; no automatic replay')
    write(path,p)
    publish(ROOT/'models/initial.pt',dict(identity=r.fp(p),stage='initial',A_done=0,B_done=False,state=src['state']))
    L=joint.Learners(SEED,p['scales']);L.restore(src['state'])
    assert digest(L.state())==digest(src['state'])
    write(ROOT/'restoration_audit.json',dict(full_state_identical=True,source_sha256=sha(SOURCE/'models/initial.pt'),
        hashes=L.hashes(),counts=L.counts(),optimizer_states={k:len(v.state) for k,v in [('D',L.dopt),('baseline',L.gopt),('S',L.s.optimizer),('T',L.t.optimizer)]}))
    return p


def verify(p):
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    for f,z in p['inputs'].items():assert sha(f)==z['sha256'],f


def load(p,name):
    z=torch.load(ROOT/f'models/{name}.pt',weights_only=False,map_location='cpu')
    assert z['identity']==r.fp(p)
    L=joint.Learners(SEED,p['scales']);L.restore(z['state'])
    assert digest(L.state())==digest(z['state'])
    return L,z


def save(p,L,name,**extra):
    publish(ROOT/f'models/{name}.pt',dict(identity=r.fp(p),state=L.state(),**extra))


def publish_result(p,name,z):
    z['protocol']=r.fp(p);write(ROOT/f'episodes/{name}.json',z)
    light={k:v for k,v in z.items() if k not in ('rows','ledger','raw_components')}
    drop={'completed_delays','penalized_delays','censored_requests','placement_observation','d_observation','cpu','wired','wireless'}
    light['rows']=[{k:v for k,v in row.items() if k not in drop} for row in z['rows']]
    for a,b in zip(light['rows'],z['rows']):a['penalized_delay_sum']=sum(b['penalized_delays'])
    write(ROOT/f'compact/{name}.json',light)


def train_ds_episode(p,L,c,name,engineering=False):
    cfg=L.cfg;assert cfg.periods==8 and cfg.s_update_timing=='period'
    before=L.counts();hashes=L.hashes();tstate=digest(L.t.state());index=L.d_updates+1
    e=r.world(c,p['candidate']);holder={};starts={};tick=time.perf_counter()
    assert (e.K,e.N)==(28,32) and e.cost['delay_weight']==10
    def boundary(env,sim,period,phase):
        if phase=='start':
            starts[period]=(time.perf_counter(),sim.events if sim else 0)
            charge(p,name,period,True,8 if period==8 else 0)
        else:
            holder['sim']=sim
            if period<8:charge(p,name,period,False,0,events=sim.events-starts[period][1],seconds=time.perf_counter()-starts[period][0])
    up=at.PeriodUpdates(cfg,L.s,L.sreplay,index);audit={}
    rows,credit,trans=at.episode(cfg,e,L.d,L.s,L.gate,c['scene'],'train',index,
        control=at.RolloutControl(environment_seed=c['population'],decoder_seed=c['decoder']),
        period_updates=up,d_audit=audit,boundary=boundary,profile=True,simulator_factory=r.ForkableMeasuredSimulator)
    sim=holder['sim'];assert sim.now==200 and len(rows)==8
    charge(p,name,8,False,8,events=sim.events-starts[8][1],seconds=time.perf_counter()-starts[8][0])
    # Record real stage optimizer calls before the Actor update; preserve failed attempt accounting.
    record_grad(name,dict(S=L.s.updates-before['S']),engineering)
    changes=at.update(cfg,L.d,L.s,L.dopt,L.sreplay,L.gate,L.gopt,rows,credit,trans,index,L.d_updates,
                      period_updates=up,d_audit=audit,d_credit_offset=L.offset)
    L.d_updates+=1;L.value_updates+=1;L.steps=index*8;L.episodes+=1
    record_grad(name,dict(D=1,baseline=1),engineering)
    assert L.s.updates-before['S']==64 and digest(L.t.state())==tstate
    assert all(L.hashes()[k]!=hashes[k] for k in ('D','baseline','S_online'))
    ledger=ds.attach_real_completions(rows,sim);m=statistics(rows,ledger,sim.active_requests)
    m['completion_rate']=m['completed']/m['requests'];m['holding_intervals']['actual_changes_per_day']=m['changes']/(8/12)
    z=dict(case=c,rows=rows,ledger=ledger,metrics=m,changes=changes,counts=L.counts(),before=hashes,after=L.hashes(),
        true_terminal=True,bootstrap_used=False,credit_targets=at.credit_targets(rows,cfg.gamma).tolist(),
        T_frozen=True,seconds=time.perf_counter()-tick,updates=dict(D=1,baseline=1,S=64,T=0))
    publish_result(p,name,z);append(ROOT/'updates/A.jsonl',dict(run=name,**changes))
    print(now().isoformat(),name,'Reward',m['reward'],'E2E',m['task_e2e'],'seconds',z['seconds'],flush=True)
    return z


@contextmanager
def timing_io(p):
    previous=(timing.ROOT,timing.charge,timing.gradients)
    timing.ROOT=ROOT;timing.charge=charge
    def gradients(plan,a,count,name,period,engineering=False):
        for _ in range(count):
            log=a.update();record_grad(name,dict(T=1),engineering)
            append(ROOT/f'updates/{name}.jsonl',dict(period=period,**log))
    timing.gradients=gradients
    try:yield
    finally:timing.ROOT,timing.charge,timing.gradients=previous


def ds_state(L):
    s=L.state()
    return {k:v for k,v in s.items() if k not in ('t','rng','hashes')}


def long_episode(p,L,c,name,train=False,policy=None):
    before=digest(L.state());frozen=digest(ds_state(L));rng=random_state();u=L.t.updates
    model=(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate)
    with timing_io(p):z=timing.run_episode(p,c,L.t,model,train,name,policy=policy)
    restore_random(rng)
    assert digest(ds_state(L))==frozen,'Frozen DS full state changed'
    if not train:assert digest(L.state())==before,'Evaluation changed learning state'
    else:assert L.t.updates-u==334 and timing.ahash(L.t)!=z['T_initial']
    z['full_DS_frozen']=True;z['full_evaluation_state_preserved']=not train
    write(ROOT/f'episodes/{name}.json',z)
    light=read(ROOT/f'compact/{name}.json');light.update(full_DS_frozen=True,full_evaluation_state_preserved=not train)
    write(ROOT/f'compact/{name}.json',light)
    return z


def case(p,part,index=0):return next(c for c in p['cases'] if c['part']==part and c['index']==index)


def worker(p,name):
    verify(p)
    if name=='smoke':
        if (ROOT/'smoke.json').exists():return
        L,_=load(p,'initial');z=train_ds_episode(p,L,case(p,'smoke'),'smoke',True)
        save(p,L,'smoke_discarded',stage='smoke')
        restored,_=load(p,'smoke_discarded');assert digest(restored.state())==digest(L.state())
        write(ROOT/'smoke.json',dict(complete=True,steps=8,restore_identical=True,seconds=z['seconds'],updates=z['updates']));return
    if name=='A_train':
        L,checkpoint=load(p,'A.last' if (ROOT/'models/A.last.pt').exists() else 'initial')
        for i in range(checkpoint.get('A_done',0),21):
            z=train_ds_episode(p,L,case(p,'A_train',i),f'A.train.{i:02d}')
            save(p,L,'A.last',stage='A',A_done=i+1,B_done=False,result=z)
        return
    if name=='B_train':
        if (ROOT/'models/B.last.pt').exists():load(p,'B.last');return
        assert read(ROOT/'stage_A_decision.json')['passed']
        L,_=load(p,'A.last');z=long_episode(p,L,case(p,'B_train'),'B.train',True)
        save(p,L,'B.last',stage='B',A_done=21,B_done=True,result=z);return
    stage,policy=name.split('.')
    dest=ROOT/f'episodes/{name}.json'
    if dest.exists():return
    L,_=load(p,'A.last' if stage=='A_eval' else 'B.last')
    z=long_episode(p,L,p['evaluation'],name,False,policy='2h' if policy=='2h' else None)
    ref=read(SOURCE/'compact/eval.0.initial.2h.json')
    assert z['trace_hash']==ref['trace_hash'] and z['metrics']['requests']==ref['metrics']['requests']
    if name=='B_eval.2h':
        a=read(ROOT/'episodes/A_eval.2h.json')
        assert z['ledger']==a['ledger'] and [r['active_matrix'] for r in z['rows']]==[r['active_matrix'] for r in a['rows']]
        assert z['metrics']['reward_sum']==a['metrics']['reward_sum']
        write(ROOT/'stage_B_fixed2h_identity.json',dict(full_request_ledger_identical=True,layouts_identical=True,Reward_identical=True))


def decision_A(p):
    ref=read(SOURCE/'compact/eval.0.initial.2h.json')['metrics'];m=read(ROOT/'compact/A_eval.2h.json')['metrics']
    checks={k:m[k]<=1.01*ref[k] for k in ('task_e2e','task_penalized')}
    checks['reward']=m['reward_sum']>=ref['reward_sum']-.01*abs(ref['reward_sum'])
    checks['reliability']=all(m[k]<=ref[k] for k in ('censored','dropped','terminal','severe')) and m['completion_rate']>=ref['completion_rate']
    z=dict(passed=all(checks.values()),checks=checks,at=now().isoformat(),reference=ref,observed=m)
    write(ROOT/'stage_A_decision.json',z);return z['passed']


def report(p):
    from scripts.exp104_report import generate
    generate(p)


def run(p):
    with run_lock(ROOT):
        def execute(name):
            log=ROOT/f'logs/{name}.log';log.parent.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
            with log.open('a',encoding='utf8') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',name],stdout=f,stderr=subprocess.STDOUT)
                write(ROOT/'progress.json',dict(status='running',job=name,pid=child.pid,at=now().isoformat()))
                print(now().isoformat(),name,'PID',child.pid,flush=True);child.wait()
            append(ROOT/'jobs.jsonl',dict(job=name,seconds=time.perf_counter()-tick,exit_code=child.returncode))
            if child.returncode:raise RuntimeError('Failed '+name+'; no automatic retry')
            report(p)
            if (ROOT/'smoke.json').exists():
                rate=read(ROOT/'smoke.json')['seconds']/8
                if name=='A_train':rate=sum(read(f)['seconds'] for f in (ROOT/'compact').glob('A.train.*.json'))/168
                left=max(0,848-budget()['completed'])
                eta=dict(at=now().isoformat(),remaining_planned_gs=left,observed_seconds_per_gs=rate,
                         low=(now()+timedelta(seconds=left*rate*.8+30)).isoformat(),high=(now()+timedelta(seconds=left*rate*1.8+120)).isoformat())
                write(ROOT/'eta.json',eta);print('Beijing ETA',eta['low'],eta['high'],flush=True)
        try:
            for name in ('smoke','A_train','A_eval.2h'):execute(name)
            if decision_A(p):
                for name in ('B_train','B_eval.2h','B_eval.T'):execute(name)
                status='completed_A_and_B'
            else:status='completed_stopped_after_A'
        except Exception:
            status='incomplete';write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=now().isoformat()))
        write(ROOT/'progress.json',dict(status=status,pid=None,at=now().isoformat()))
        write(ROOT/'completion_receipt.json',dict(status=status,at=now().isoformat(),budget=budget(),
            elapsed_since_registration=(now()-datetime.fromisoformat(p['started'])).total_seconds(),
            large_training_started=False))
        report(p)


def backup():
    files=[Path('scripts/exp104_run.py'),Path('scripts/exp104_report.py')]
    files+=list(Path('scripts').glob('exp104_staged.py'))+list(DOC.glob('*.md'))
    files+=list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for folder in ('compact','updates','figures','logs'):files+=list((ROOT/folder).glob('*'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','EXP104 restore validated D/S episodes and alternate timing learning'],check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=180)
    write(ROOT/'backup_receipt.json',dict(commit=commit,status='pushed',at=now().isoformat()))


def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser();ap.add_argument('--phase',default='all',choices=['all','register','worker','report','backup']);ap.add_argument('--job')
    a=ap.parse_args();p=register()
    if a.phase=='all':run(p)
    elif a.phase=='worker':worker(p,a.job)
    elif a.phase=='report':report(p)
    elif a.phase=='backup':backup()


if __name__=='__main__':main()
