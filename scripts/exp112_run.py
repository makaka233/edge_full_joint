"""EXP112 dynamic user lifecycle; formal training starts ONLY via explicit train/resume."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time,subprocess,traceback,os
from datetime import timedelta
from copy import deepcopy
import numpy as np
import torch
from scripts import exp112_engine as e
from edge_joint.adaptive_storage import run_lock,random_state,restore_random
c=e.c;ROOT=e.ROOT;DOC=Path('research/EXP112');SEEDS=(20261113,20261117)

def make_case(seed,part,i,slots=168):
    modes=('stable','grow','decline','fluctuate')
    mode=modes[i%4] if part in ('test','reference','DS','altDS') else 'fluctuate'
    offset=e.key(seed,part,i,'offset')%160 if slots==8 else 0
    return dict(id=f'EXP112.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=slots,
        split='train' if part in ('DS','T','altDS','altT','smokeDS','smokeT') else 'fixed' if part=='validation' else 'holdout',
        lifecycle=dict(plan_seed=e.key(seed,part,i,'plan'),mode=mode,offset=offset),
        **{k:e.key(seed,part,i,k) for k in ('population','scene','decoder')})

def register():
    f=ROOT/'protocol.json'
    if f.exists():return c.read(f)
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    cases=[]
    for seed in SEEDS:
        for part,n,h in [('DS',630,8),('T',8,168),('altDS',42,8),('altT',2,168),('validation',1,168),('test',4,168),('reference',4,168)]:
            cases.extend(make_case(seed,part,i,h) for i in range(n))
    cases.extend([make_case(SEEDS[0],'smokeDS',0,8),make_case(SEEDS[0],'smokeT',0)])
    keys=[x[k] for x in cases for k in ('population','scene','decoder')]+[x['lifecycle']['plan_seed'] for x in cases]
    assert len(set(keys))==len(keys)
    prior=set();prior_files={}
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','decoder_key','plan_seed') and isinstance(x,int):prior.add(x)
                visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for name in ('protocol.json','learning_plan.json','case_registry.json'):
        for path in ROOT.parent.glob('EXP*/'+name):
            if path.parent==ROOT:continue
            visit(c.read(path));prior_files[str(path)]=c.sha(path)
    assert not set(keys)&prior,'Random key collision; no silent reselection'
    inputs={}
    for seed in SEEDS:
        path=Path(f'runs/results/EXP107/seed{seed}/models/last.pt')
        assert path.exists(),f'Missing frozen reference: {path}'
        h=c.sha(path);manifest=c.read('runs/results/EXP107/local_manifest.json')
        assert h==manifest[str(path)]['sha256']
        inputs[str(path)]=dict(sha256=h,purpose='frozen reference ONLY, never initialization')
    inputs['runs/results/EXP107/protocol.json']=dict(sha256=c.sha('runs/results/EXP107/protocol.json'),purpose='frozen checkpoint identity')
    deps=c.r.dependencies()
    for path in ['scripts/exp112_run.py','scripts/exp112_engine.py','scripts/exp112_checks.py','scripts/exp112_report.py',
                 'edge_d/user_lifecycle.py','edge_joint/lifecycle_learning.py','edge_joint/lifecycle_recovery.py','scripts/exp112_figures.py','configs/exp112_lifecycle.json',
                 'scripts/exp107_engine.py','edge_joint/versioned_timing.py','scripts/exp105_common.py',
                 'scripts/exp106_physics.py','scripts/exp104_run.py','scripts/exp100_run.py','scripts/exp088_run.py']:
        deps[path]=c.sha(path)
    p=dict(experiment='EXP112',base_commit='44e7ce18b9c914e74e7875c7988f491401fceba7',branch='exp112-dynamic-user-lifecycle',
        seeds=list(SEEDS),candidate=c.read('runs/results/EXP104/protocol.json')['candidate'],cases=cases,
        lifecycle=c.read('configs/exp112_lifecycle.json'),dependencies=deps,inputs=inputs,prior_registry_hashes=prior_files,
        sampling_mode='current_version',DS_execution_identity=c.r.fp(deps),
        D_input='28x32x(19+20), same Gaussian92 and legal decoder; original small value baseline unchanged',
        T_input='old53 + plan20 + remaining_h =74',S_input='unchanged',
        plan_summary='global+4 regions, offsets0/1/3/6, divided by fixed3500; registered plans only',
        physical_limit=26000,planned_all_gs=25640,planned_formal_gs=24192,
        planned_training_per_seed=7056,planned_evaluation_per_seed=5040,
        engineering_gs=104,reference_gs=1344,retry_allowance=360,
        DS_validation=[0,315,630],T_validation=[0,4,8],
        expected_updates_per_seed=dict(D=672,baseline=672,S=43008,T=3214),
        phases=dict(DS=630*8,T=8*168,altDS=2*168,altT=2*168),
        rewards='original D period_mean gamma.99; S original stage DDQN gamma.99; T -C/C0-P/P0 gamma1 lambda1',
        scales='each seed own5040 DS.base training GS only; freeze168-times mean cost and total penalty per GS',
        safety='nonfinite or conservation/identity error; 3 consecutive Reward<=-20 OR >=10 and >=1% censored, AND growing backlog; same rule during evaluation; no ordinary1% gate',
        acceptance='per seed and scenario completed/penalty <=1.01 finalDS2h, reliability no worse, changes/switch strictly less, total no greater; main last only',
        selection='best validation original Reward, ties later; never substitute for last',
        recovery='DS atomic8-step boundary; T complete physical+pending+model at8-step and requested pause; uncommitted attempts remain charged; no automatic retries',
        authority='engineering/smoke/frozen references now; formal two-seed train/resume ONLY on user local launch',
        planned_tail_seconds=8*(2*(672+10+10+20)+8+1),
        registered=c.now().isoformat(),threads=1,python=sys.version,torch=torch.__version__)
    c.write(f,p)
    from scripts.exp112_report import protocol_doc
    protocol_doc(p);return p

def references(p):
    if (ROOT/'reference_complete.json').exists():
        assert c.read(ROOT/'reference_complete.json')['complete'];return
    root=ROOT/'references';eng=e.Engine(root,p)
    for seed in SEEDS:
        src=Path(f'runs/results/EXP107/seed{seed}/models/last.pt')
        assert c.sha(src)==p['inputs'][str(src)]['sha256']
        z=torch.load(src,map_location='cpu',weights_only=False)
        assert z['identity']==c.r.fp(c.read('runs/results/EXP107/protocol.json'))
        L=e.original_random(seed,z['state']['t']['meta']['scales']);L.restore(z['state'])
        assert c.digest(L.state())==c.digest(z['state'])
        for i in range(4):
            name=f'seed{seed}.{i}'
            if eng.cached(name):continue
            # Reference failure is retained as evidence, not a gate on new random models.
            try:eng.long_episode(L,case(p,seed,'reference',i),name)
            except e.SafetyStop as ex:
                c.write(root/f'{name}.safety.json',dict(error=str(ex),complete=bool(eng.cached(name))))
                if not eng.cached(name):raise
    c.write(ROOT/'reference_complete.json',dict(complete=True,gs=1344,at=c.now().isoformat()))

def run(p,resume=False):
    verify(p);prepared=c.read(ROOT/'preparation.json');assert prepared['complete'],'Complete preparation first'
    assert prepared['protocol']==c.r.fp(p),'Preparation identity mismatch'
    if (ROOT/'stopped.json').exists():
        from scripts.exp112_eval_repair import authorized_resume
        from scripts.exp112_checkpoint_repair import authorized_resume as checkpoint_resume
        from scripts.exp112_training_resume import authorized_resume as training_resume
        assert resume and (c.read(ROOT/'stopped.json')['status']=='paused' or authorized_resume(p) or checkpoint_resume(p) or training_resume(p)), 'No automatic retry after errors or safety stop'
    if resume:(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
    with run_lock(ROOT):
        tick=time.perf_counter();status='incomplete';(ROOT/'logs').mkdir(exist_ok=True)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        c.write(ROOT/'formal_started.json',dict(at=c.now().isoformat(),pid=os.getpid(),user_launch=True,commit=commit,protocol=c.r.fp(p)))
        q=c.read(ROOT/'smoke/result.json');remaining=max(0,p['planned_all_gs']-e.Engine(ROOT/'accounting',p).budget()['completed'])
        rate=(q['DS_seconds']/8*10752+q['T_seconds']/72*13440)/24192
        eta=dict(low=(c.now()+timedelta(seconds=remaining*rate*.8)).isoformat(),high=(c.now()+timedelta(seconds=remaining*rate*1.8)).isoformat(),remaining_gs=remaining)
        c.write(ROOT/'startup_eta.json',eta);print('Beijing estimated completion:',eta['low'],'to',eta['high'],flush=True)
        c.write(ROOT/'progress.json',dict(status='running',phase='restoring_checkpoint',budget=e.Engine(ROOT/'accounting',p).budget(),at=c.now().isoformat()))
        try:
            for seed in SEEDS:
                if (ROOT/f'seed{seed}/completion.json').exists():continue
                with (ROOT/f'logs/seed{seed}.log').open('a',encoding='utf8') as log:
                    child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'process.json',dict(supervisor=os.getpid(),worker=child.pid,seed=seed,at=c.now().isoformat()))
                    print(c.now().isoformat(),'formal seed',seed,'PID',child.pid,flush=True)
                    code=child.wait()
                if code:raise RuntimeError('Worker stopped; no automatic retry')
            status='completed'
        except Exception:
            status=c.read(ROOT/'stopped.json').get('status','error') if (ROOT/'stopped.json').exists() else 'error'
            c.write(ROOT/'supervisor_error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()))
        e.physical.append(ROOT/'sessions.jsonl',dict(kind='formal',seconds=time.perf_counter()-tick,status=status,at=c.now().isoformat()))
        c.write(ROOT/'completion_receipt.json',dict(status=status,budget=e.Engine(ROOT/'accounting',p).budget(),at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,budget=e.Engine(ROOT/'accounting',p).budget(),at=c.now().isoformat()))
        from scripts.exp112_report import report,backup
        report(p);backup(p)
        if status!='completed':raise RuntimeError('Formal run '+status)

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser()
    ap.add_argument('--phase',default='prepare',choices=['prepare','smoke','train','resume','pause','worker','report','backup','references','repair-evaluation','repair-checkpoint','authorize-training-resume'])
    ap.add_argument('--seed',type=int,choices=SEEDS);a=ap.parse_args()
    if a.phase=='pause':c.write(ROOT/'PAUSE_REQUESTED',dict(at=c.now().isoformat()));print('Safe pause requested');return
    p=register();verify(p)
    from scripts.exp112_report import report,backup
    if a.phase=='authorize-training-resume':
        from scripts.exp112_training_resume import authorize
        with run_lock(ROOT):authorize(p)
        print('Authorized 16-step safety window; complete period71 snapshot verified. Use --phase resume.')
    elif a.phase=='repair-checkpoint':
        from scripts.exp112_checkpoint_repair import recover
        with run_lock(ROOT):recover(p)
        print('Checkpoint audit and zero-GS recovery complete. Use --phase resume.')
    elif a.phase=='repair-evaluation':
        from scripts.exp112_eval_repair import recover
        with run_lock(ROOT):recover(p)
        print('Audited evaluation committed without physical steps or gradients. Use --phase resume.')
    elif a.phase=='prepare':
        from scripts.exp112_checks import checks
        tick=time.perf_counter()
        with run_lock(ROOT):c.write(ROOT/'zero_checks.json',dict(**checks(p),seconds=time.perf_counter()-tick))
        report(p);print('Zero-GS checks complete. Next --phase smoke. No formal training started.')
    elif a.phase=='smoke':
        if (ROOT/'preparation.json').exists() and c.read(ROOT/'preparation.json').get('protocol')==c.r.fp(p):
            print('Preparation already verified; no duplicate physical run.');return
        from scripts.exp112_checks import physical_checks
        tick=time.perf_counter();status='incomplete'
        try:
            with run_lock(ROOT):
                assert c.read(ROOT/'zero_checks.json')['passed'];smoke(p);physical_checks(p);references(p)
                c.write(ROOT/'preparation.json',dict(complete=True,formal_started=False,at=c.now().isoformat(),protocol=c.r.fp(p)))
                status='complete'
        finally:
            e.physical.append(ROOT/'sessions.jsonl',dict(kind='engineering',seconds=time.perf_counter()-tick,status=status,at=c.now().isoformat()))
            report(p)
    elif a.phase in ('train','resume'):run(p,a.phase=='resume')
    elif a.phase=='worker':
        try:train_seed(p,a.seed)
        except Exception as ex:
            status='paused' if isinstance(ex,e.Paused) else 'safety_stop' if isinstance(ex,e.SafetyStop) else 'error'
            c.write(ROOT/'stopped.json',dict(status=status,seed=a.seed,error=str(ex),trace=traceback.format_exc(),at=c.now().isoformat()));raise
    elif a.phase=='references':
        with run_lock(ROOT):references(p)
        report(p)
    else:
        report(p)
        if a.phase=='backup':backup(p)



def case(p,seed,part,i=0):return next(x for x in p['cases'] if x['seed']==seed and x['part']==part and x['index']==i)

def verify(p):
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()==p['branch'],'Run from the registered branch'
    from scripts.exp112_eval_repair import verify_revision
    from scripts.exp112_checkpoint_repair import verify_revision as verify_checkpoint_revision
    if (ROOT/'training_safety_revision/revision.json').exists():
        from scripts.exp112_training_resume import verify_revision as verify_training_revision
        overrides=verify_training_revision(p)
    else:overrides=verify_checkpoint_revision(p) if (ROOT/'checkpoint_repair/revision.json').exists() else verify_revision(p)
    for f,h in p['dependencies'].items():assert c.sha(f)==overrides.get(f,h),'Execution code changed: '+f
    for f,z in p['inputs'].items():assert c.sha(f)==z['sha256'],'Source changed: '+f

def smoke(p):
    root=ROOT/'smoke';eng=e.Engine(root,p)
    if (root/'result.json').exists():return c.read(root/'result.json')
    assert not (root/'started.json').exists(),'Incomplete smoke exists: no automatic repetition'
    c.write(root/'started.json',dict(at=c.now().isoformat(),protocol=c.r.fp(p)))
    tick=time.perf_counter();L=e.random_learners(SEEDS[0]);initial=L.hashes();eng.save(L,'initial')
    a=eng.ds_episode(L,case(p,SEEDS[0],'smokeDS'),'DS.base.000',True)
    c.seal_scales(L,c.scales_from_training(root));eng.save(L,'after_DS')
    restored,_=eng.load('after_DS');assert c.digest(restored.state())==c.digest(L.state())
    b=eng.long_episode(restored,case(p,SEEDS[0],'smokeT'),'T.partial',True,stop_after=72,engineering=True)
    L=eng.resumed_learners;assert b['new_T_updates']==16 and not b['complete_episode'] and b['physical_next_period']==73
    eng.save(L,'discarded');again,_=eng.load('discarded');assert c.digest(again.state())==c.digest(L.state())
    rng=random_state();s=e.physical.load_state(root/'states/current.pkl',p)
    assert e.physical.identity(s)==s['fingerprint'] and s['next_period']==73
    s['L'].s.actions=s['initial_S_actions'];restore_random(rng)
    assert c.digest(s['L'].state())==c.digest(L.state()),'Complete physics resume learning state differs'
    x=deepcopy(L.t.sampling);y=deepcopy(again.t.sampling)
    assert np.array_equal(x.integers(len(L.t.replay),size=64),y.integers(len(again.t.replay),size=64))
    other=e.random_learners(SEEDS[1]);assert all(other.hashes()[k]!=initial[k] for k in ('D','S_online','T'))
    rebuilt=e.random_learners(SEEDS[0]);assert rebuilt.hashes()==initial
    result=dict(complete=True,physical_gs=80,counts=L.counts(),new_gradients=dict(D=1,baseline=1,S=64,T=16),
        discarded=True,from_random=True,initial_hashes=initial,final_hashes=L.hashes(),
        DS_seconds=a['seconds'],T_seconds=b['seconds'],wall_seconds=time.perf_counter()-tick,
        models_optimizer_replay_rng_roundtrip=True,full_physics_fingerprint_roundtrip=True,next_batch_exact=True,
        T_prefix_not_terminal=True,actual_T_unique_experiences=len(L.t.replay),formal_started=False)
    c.write(root/'result.json',result);return result

def train_seed(p,seed):
    root=ROOT/f'seed{seed}';eng=e.Engine(root,p);tick=time.perf_counter();start=eng.budget()['completed']
    if (root/'completion.json').exists():return
    if (root/'models/last.pt').exists():L,meta=eng.load('last')
    else:
        L=e.random_learners(seed);meta=dict(done=[],origin='random');eng.save(L,'initial',**meta);eng.save(L,'last',**meta)
        c.write(root/'initialization.json',dict(hashes=L.hashes(),counts=L.counts(),optimizer_states=0,trained_checkpoint_loaded=False))
    done=set(meta['done']);best=meta.get('best');dsbest=meta.get('DS_best')
    def commit(name):
        done.add(name);eng.save(L,'last',done=sorted(done),origin='random',best=best,DS_best=dsbest)
        b=eng.budget();rate=(time.perf_counter()-tick)/max(1,b['completed']-start);left=max(0,p['planned_all_gs']-b['completed'])
        eta=dict(seconds_per_gs=rate,remaining_gs=left,low=(c.now()+timedelta(seconds=left*rate*.8+120)).isoformat(),
                 high=(c.now()+timedelta(seconds=left*rate*1.8+600)).isoformat())
        c.write(ROOT/'progress.json',dict(status='running',seed=seed,last_committed=name,counts=L.counts(),budget=b,eta=eta,at=c.now().isoformat()))
        c.write(root/'transaction.json',dict(job=name,committed=True,at=c.now().isoformat()))
        if name.startswith(('val.','T.','test.','reference.')) or L.d_updates%21==0:print(c.now().isoformat(),seed,name,'Beijing ETA',eta['low'],eta['high'],flush=True)
    pending=root/'models/pending.pt'
    if pending.exists():
        P,pm=eng.load('pending');name=pm['job']
        if name not in done:
            assert pm['result_sha256']==c.sha(root/f'episodes/{name}.json')
            L=P;commit(name)
    def begin(name,train=False):
        previous=c.read(root/'transaction.json') if (root/'transaction.json').exists() else {}
        if train and previous.get('job')==name and not previous.get('committed'):
            current=root/'states/current.json'
            assert name.startswith('T.') and current.exists() and c.read(current)['job']==name,'Incomplete short episode: preserve attempt; no silent retry'
        c.write(root/'transaction.json',dict(job=name,committed=False,at=c.now().isoformat()))
    def train(name,cs,ds):
        nonlocal L
        if name in done:return
        assert not eng.cached(name),'Complete result lacks committed learning state'
        begin(name,True)
        if ds:eng.ds_episode(L,cs,name)
        else:eng.long_episode(L,cs,name,True);L=eng.resumed_learners
        commit(name)
    def validate(name,policy='2h',safe=None):
        nonlocal best,dsbest
        if name in done:return
        begin(name);z=eng.long_episode(L,case(p,seed,'validation'),name,False,policy);score=z['metrics']['reward_sum']
        record=dict(run=name,reward=score)
        if policy is None and (best is None or score>=best['reward']):best=record;eng.save(L,'best',validation=record)
        if policy=='2h' and (dsbest is None or score>=dsbest['reward']):dsbest=record;eng.save(L,'DS.best',validation=record)
        commit(name)
        if safe:
            checks=e.validation_stop(z['metrics'],safe);c.write(root/f'safety.{name}.json',checks)
            if any(checks.values()):raise e.SafetyStop('Fixed evaluation safety stop '+name)
    validate('val.DS.0')
    for i in range(630):
        train(f'DS.base.{i:03d}',case(p,seed,'DS',i),True)
        if i+1 in p['DS_validation']:validate(f'val.DS.{i+1}')
    initial=c.read(root/'episodes/val.DS.0.json')['metrics'];ref=c.read(root/'episodes/val.DS.630.json')['metrics']
    admitted=ref['reward_sum']>initial['reward_sum'] and all(ref[k]<initial[k] for k in ('task_e2e','task_penalized')) and all(ref[k]<=initial[k] for k in ('censored','dropped','terminal','severe'))
    c.write(root/'DS_admission.json',dict(passed=admitted,initial=initial,final=ref))
    # Learning quality is reported; ordinary lack of improvement is not a new stop gate.
    if 'scales' not in done:
        scales=c.scales_from_training(root);assert scales['source_steps']==5040
        c.seal_scales(L,scales);c.write(root/'sealed_scales.json',scales);commit('scales')
    validate('val.T.0',None) # Random T initialization is an observation, not an extra quality gate.
    for i in range(8):
        train(f'T.base.{i}',case(p,seed,'T',i),False)
        if i+1 in (4,8):validate(f'val.T.{i+1}',None,ref)
    for cycle in range(2):
        for i in range(21):train(f'DS.alt.{cycle}.{i:02d}',case(p,seed,'altDS',cycle*21+i),True)
        validate(f'val.altDS.{cycle}','2h',ref)
        train(f'T.alt.{cycle}',case(p,seed,'altT',cycle),False)
        validate(f'val.altT.{cycle}',None,ref)
    for i in range(4):
        for label,policy in [('initial',None),('last',None),('2h','2h'),('24h','24h'),('keep','keep')]:
            name=f'test.{i}.{label}'
            if name in done:continue
            begin(name);rng=random_state();evaluated=L
            try:
                if label=='initial':evaluated,_=eng.load('initial');c.seal_scales(evaluated,L.t.scales)
                eng.long_episode(evaluated,case(p,seed,'test',i),name,False,policy)
            finally:restore_random(rng)
            commit(name)
        hashes=[c.read(root/f'episodes/test.{i}.{k}.json')['user_trace_hash'] for k in ('initial','last','2h','24h','keep')]
        assert len(set(hashes))==1,'Test external streams differ'
    assert {k:L.counts()[k] for k in p['expected_updates_per_seed']}==p['expected_updates_per_seed']
    c.write(root/'completion.json',dict(complete=True,counts=L.counts(),training_gs=7056,best=best,DS_best=dsbest,protocol=c.r.fp(p)))

if __name__=='__main__':main()
