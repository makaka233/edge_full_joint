"""Matched independent training. No historical checkpoints used for initialization."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,subprocess,os,time,json,traceback
from copy import deepcopy
from datetime import timedelta
import torch
from edge_joint import matched_service as e
from edge_joint.adaptive_storage import run_lock,random_state,restore_random
ROOT=e.ROOT;DOC=Path('research/EXP115');SEEDS=(20261113,20261117);ARMS=('multi','mono');c=e.c

def make_case(seed,part,i,h=168,gs=0):
    mode=('stable','grow','decline','fluctuate')[i%4] if part in ('DS','altDS','test') else 'fluctuate'
    return dict(id=f'EXP115.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=h,training_start=gs,
        split='train' if part in ('DS','T','altDS','altT','smokeDS','smokeT') else 'fixed' if part=='validation' else 'holdout',
        lifecycle=dict(plan_seed=e.key(seed,part,i,'plan'),mode=mode,offset=e.key(seed,part,i,'offset')%160 if h==8 else 0),
        **{k:e.key(seed,part,i,k) for k in ('population','scene','decoder','traffic')})

def register():
    if (ROOT/'protocol.json').exists():return e.read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    base=e.read('runs/results/EXP114/protocol.json')
    for f,h in base['dependencies'].items():assert e.sha(f)==h,f
    assert e.sha('runs/results/EXP114/resource_tables.json')==base['tables_sha']
    assert subprocess.check_output(['git','merge-base','--is-ancestor','4dfa0f09ba6f3ae36051d461569cc5615d089cd6','HEAD']).strip()==b''
    train={};cases=[]
    for seed in SEEDS:
        multi=[];gs=0
        for part,n,h in [('DS',630,8),('T',8,168),('altDS0',21,8),('altT0',1,168),('altDS1',21,8),('altT1',1,168)]:
            for j in range(n):
                family='altDS' if part.startswith('altDS') else 'altT' if part.startswith('altT') else part
                i=j+(int(part[-1])*21 if family=='altDS' else int(part[-1]) if family=='altT' else 0)
                cs=make_case(seed,family,i,h,gs);cases.append(cs)
                label=f'DS.base.{i:03d}' if family=='DS' else f'T.base.{i}' if family=='T' else f'DS.alt.{i:02d}' if family=='altDS' else f'T.alt.{i}'
                multi.append(dict(name=label,ds=h==8,case=cs));gs+=h
        assert gs==7056
        mono=[]
        for job in multi:
            for offset in range(0,job['case']['slots'],8):
                cs=deepcopy(job['case']);cs.update(slots=8,demand_offset=offset,training_start=cs['training_start']+offset)
                mono.append(dict(name=f'DS.base.{len(mono):03d}',ds=True,case=cs))
        assert len(mono)==882
        train[str(seed)]=dict(multi=multi,mono=mono)
        cases.extend(make_case(seed,'test',i) for i in range(4));cases.append(make_case(seed,'validation',0))
    cases.extend([make_case(SEEDS[0],'smokeDS',0,8),make_case(SEEDS[0],'smokeT',0),make_case(SEEDS[0],'smokeEval',0,8)])
    keys=[cs[k] for cs in cases for k in ('population','scene','decoder','traffic')]+[cs['lifecycle']['plan_seed'] for cs in cases]
    assert len(keys)==len(set(keys))
    prior=set()
    def visit(z):
        if isinstance(z,dict):
            for k,v in z.items():
                if k in ('population','scene','decoder','traffic','plan_seed') and isinstance(v,int):prior.add(v)
                visit(v)
        elif isinstance(z,list):
            for v in z:visit(v)
    for q in ROOT.parent.glob('EXP*/protocol.json'):
        if q.parent!=ROOT:visit(e.read(q))
    assert not set(keys)&prior,'Random key collision: no silent seed reselection'
    deps=dict(base['dependencies'])
    for f in ('edge_joint/matched_service.py','scripts/exp115_train.py','scripts/exp115_checks.py','scripts/exp115_report.py',
              'scripts/exp112_engine.py','scripts/exp112_checkpoint_io.py','scripts/exp112_training_safety.py','scripts/exp107_engine.py',
              'scripts/exp106_physics.py','scripts/exp105_common.py','scripts/exp104_run.py','scripts/exp100_run.py','scripts/exp088_run.py',
              'edge_s/agent.py','configs/exp112_lifecycle.json'):
        deps[f]=e.sha(f)
    p=dict(experiment='EXP115',registered=e.now().isoformat(),branch='exp115-matched-service-training',base_commit='4dfa0f09ba6f3ae36051d461569cc5615d089cd6',
        candidate=e.read('runs/results/EXP112/protocol.json')['candidate'],seeds=list(SEEDS),arms=list(ARMS),cases=cases,training=train,
        dependencies=deps,resource_table_sha=base['tables_sha'],resource_config_sha=e.sha('configs/exp114_resources.json'),
        DS_execution_identity=c.r.fp(deps),sampling_mode='current_version',physical_limit=46400,planned_all_gs=45808,
        planned_training_gs=28224,planned_validation_gs=5376,planned_test_gs=12096,engineering_gs=112,
        planned_training_per_arm_seed=7056,expected_updates=dict(multi=dict(D=672,baseline=672,S=43008,T=3214),mono=dict(D=882,baseline=882,S=56448)),
        paired_training='Same registered parent plans, demand evolution and per-plan-period arrival keys; mono resets queues each8, multi T is continuous168. No physical-state equality claim.',
        validation=dict(multi=['DS.0','init.T','DS.315','DS.630','T.0','T.4','T.8','altDS.0','altT.0','altDS.1','altT.1'],mono=[0,315,630,672,882]),
        tests=dict(multi=['initial','mid','last','best','2h'],mono=['initial','mid','last','best'],mid='5040 training GS /630 D updates for both; last7056GS; all four168GS scenarios'),
        best='maximum fixed validation original Reward under each system own inference; ties later; independent of all test data',
        rewards='Original EXP112 D gamma.99 period_mean; original S stage reward/gamma.99; multi T normalized C/P lambda1 gamma1; mono has no T',
        safety='EXP112 sixteen consecutive settled severe/large censor with growing backlog in T training; engineering nonfinite/conservation/identity errors stop. Finite evaluation failure is retained.',
        recovery='Atomic completed8-step DS checkpoint; full physical+pending+learning T snapshot; reject uncommitted attempts; never automatic physical retry',
        no_search=True,threads=1,python=sys.version,torch=torch.__version__)
    assert p['planned_training_gs']+p['planned_validation_gs']+p['planned_test_gs']+112==45808
    e.write(ROOT/'protocol.json',p);return p

def verify(p):
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()==p['branch']
    revision=ROOT/'parallel_revision/revision.json'
    amended={}
    if revision.exists():
        rev=e.read(revision);assert rev['original_protocol_sha256']==e.sha(ROOT/'protocol.json')
        assert set(rev['changed_sources'])=={'edge_joint/matched_service.py','scripts/exp115_train.py','scripts/exp115_report.py'}
        for f,record in rev['changed_sources'].items():
            assert record['before']==p['dependencies'][f]==e.sha(ROOT/'parallel_revision/before'/f)
            amended[f]=record['after']
        for f,h in rev['added_sources'].items():assert e.sha(f)==h,f
        for f,h in rev.get('execution_artifacts',{}).items():assert e.sha(f)==h,f
    for f,h in p['dependencies'].items():assert e.sha(f)==amended.get(f,h),'Execution identity changed: '+f
    assert e.sha('runs/results/EXP114/resource_tables.json')==p['resource_table_sha']

def getcase(p,seed,part,i=0):return next(cs for cs in p['cases'] if cs['seed']==seed and cs['part']==part and cs['index']==i)

def worker(p,seed,arm):
    verify(p);e.install(arm,seed);root=ROOT/arm/f'seed{seed}';eng=e.Engine(root,p)
    if e.WORKER_ROOT is not None:
        from scripts.exp115_parallel import worker_lock
        worker_lock(root)
    if (root/'completion.json').exists():return
    if (root/'models/last.pt').exists():L,meta=eng.load('last')
    else:
        L=e.Learners(seed);meta=dict(done=[],best=None,training_gs=0)
        eng.save(L,'last',**meta)
        e.write(root/'initialization.json',dict(hashes=L.hashes(),counts=L.counts(),no_trained_checkpoint_loaded=True,optimizer_states=0,arm=arm))
    done=set(meta['done']);best=meta.get('best');trained=meta.get('training_gs',0);tick=time.perf_counter();start=eng.budget()['completed']
    def commit(name):
        done.add(name);eng.save(L,'last',done=sorted(done),best=best,training_gs=trained)
        e.write(root/'transaction.json',dict(job=name,committed=True,at=e.now().isoformat()))
        b=eng.budget();rate=(time.perf_counter()-tick)/max(1,b['completed']-start)
        from scripts.exp115_parallel import worker_limit
        left=max(0,(worker_limit(p,arm,seed) if e.WORKER_ROOT is not None else p['planned_all_gs'])-b['completed'])
        eta=dict(seconds_per_gs=rate,remaining_gs=left,low=(e.now()+timedelta(seconds=left*rate*.8+60)).isoformat(),high=(e.now()+timedelta(seconds=left*rate*1.5+300)).isoformat())
        e.write((root if e.WORKER_ROOT is not None else ROOT)/'progress.json',dict(status='running',arm=arm,seed=seed,last_committed=name,training_gs=trained,counts=L.counts(),budget=b,eta=eta,last_checkpoint=str(root/'models/last.pt'),at=e.now().isoformat()))
        if not name.startswith('DS.') or L.d_updates%21==0:print(e.now().isoformat(),arm,seed,name,L.counts(),'Beijing ETA',eta,flush=True)
    pending=root/'models/pending.pt'
    if pending.exists():
        P,pm=eng.load('pending');name=pm['job']
        if name not in done:
            assert pm['result_sha256']==e.sha(root/f'episodes/{name}.json');L=P
            job=next(j for j in p['training'][str(seed)][arm] if j['name']==name)
            trained=job['case']['training_start']+job['case']['slots'];commit(name)
    def begin(name,training=False):
        prev=e.read(root/'transaction.json') if (root/'transaction.json').exists() else {}
        if prev.get('job')==name and not prev.get('committed'):
            active=root/'states/current.json'
            untouched=prev.get('budget_at_start')==eng.budget()
            assert untouched or (not training and eng.cached(name)) or (name.startswith('T.') and active.exists() and e.read(active)['job']==name),'Uncommitted attempt: audit required; no automatic repetition'
        e.write(root/'transaction.json',dict(job=name,committed=False,budget_at_start=eng.budget(),at=e.now().isoformat()))
    def evaluate(name,cs,policy=None,model=None,select=False):
        nonlocal best
        if name in done:return
        if (ROOT/'PAUSE_REQUESTED').exists():raise e.old112.Paused('Safe evaluation boundary')
        begin(name);rng=random_state()
        try:
            evaluated=model or L;z=eng.evaluate(evaluated,cs,name,policy)
            light=e.read(root/f'compact/{name}.json');light['training_gs']=trained;light['evaluation_counts']=evaluated.counts();e.write(root/f'compact/{name}.json',light)
            if select:
                score=z['metrics']['reward_sum']
                if best is None or score>=best['reward']:
                    best=dict(run=name,reward=score,training_gs=trained,counts=L.counts());eng.save(L,'best',validation=best)
        finally:restore_random(rng)
        commit(name)
    def tests(label,model=None,policy=None):
        for i in range(4):evaluate(f'test.{i}.{label}',getcase(p,seed,'test',i),policy,model)
    val=getcase(p,seed,'validation')
    evaluate('val.DS.0',val,'2h',select=arm=='mono')
    if arm=='multi':evaluate('val.init.T',val,select=True)
    tests('initial')
    for j,job in enumerate(p['training'][str(seed)][arm]):
        name=job['name'];cs=job['case']
        if name not in done:
            assert not eng.cached(name),'Missing committed learning state'
            begin(name,True)
            if job['ds']:eng.ds_episode(L,cs,name)
            else:eng.long_episode(L,cs,name,True);L=eng.resumed_learners
            trained=cs['training_start']+cs['slots'];commit(name)
        if arm=='mono':
            if j+1 in (315,630,672,882):evaluate(f'val.DS.{j+1}',val,'2h',select=True)
            if j+1==630:tests('mid')
        else:
            if name in ('DS.base.314','DS.base.629'):evaluate(f'val.DS.{int(name.split(".")[-1])+1}',val,'2h')
            if name=='DS.base.629':
                if 'scales' not in done:
                    scales=c.scales_from_training(root);assert scales['source_steps']==5040;c.seal_scales(L,scales);e.write(root/'sealed_scales.json',scales);commit('scales')
                evaluate('val.T.0',val,select=True);tests('mid')
            if name in ('T.base.3','T.base.7'):evaluate('val.T.'+str(int(name[-1])+1),val,select=True)
            if name in ('DS.alt.20','DS.alt.41'):evaluate('val.altDS.'+str(0 if name.endswith('20') else 1),val,'2h')
            if name.startswith('T.alt.'):evaluate('val.altT.'+name[-1],val,select=True)
    tests('last')
    rng=random_state();B,_=eng.load('best');restore_random(rng);tests('best',B)
    if arm=='multi':tests('2h',policy='2h')
    assert trained==7056 and all(L.counts()[k]==v for k,v in p['expected_updates'][arm].items())
    for i in range(4):
        zz=[e.read(root/f'compact/test.{i}.{x}.json') for x in p['tests'][arm]]
        assert len({z['user_trace_hash'] for z in zz})==1
    e.write(root/'completion.json',dict(complete=True,training_gs=trained,counts=L.counts(),best=best,protocol=c.r.fp(p),at=e.now().isoformat()))

def run(p,arms,resume=False):
    verify(p);assert e.read(ROOT/'preparation.json')['complete']
    if (ROOT/'stopped.json').exists():assert resume and e.read(ROOT/'stopped.json')['status']=='paused','Engineering failures require explicit audited recovery'
    if resume:(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
    with run_lock(ROOT):
        tick=time.perf_counter();status='running';(ROOT/'logs').mkdir(exist_ok=True)
        q=e.read(ROOT/'smoke/result.json');rate=q['seconds']/112;b=e.Engine(ROOT/'accounting',p).budget();left=p['planned_all_gs']-b['completed']
        eta=dict(low=(e.now()+timedelta(seconds=left*rate*.7)).isoformat(),high=(e.now()+timedelta(seconds=left*rate*1.6)).isoformat(),measured_seconds_per_gs=rate)
        e.write(ROOT/'formal_started.json',dict(at=e.now().isoformat(),pid=os.getpid(),protocol=c.r.fp(p),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),eta=eta))
        print('Formal training started, Beijing',e.now().isoformat(),'ETA',eta,'planned GS',p['planned_all_gs'],flush=True)
        try:
            for seed in SEEDS:
                for arm in arms:
                    if (ROOT/arm/f'seed{seed}/completion.json').exists():continue
                    with (ROOT/f'logs/{arm}.{seed}.log').open('a',encoding='utf8') as log:
                        proc=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--arm',arm,'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
                        e.write(ROOT/'process.json',dict(supervisor=os.getpid(),worker=proc.pid,arm=arm,seed=seed,at=e.now().isoformat()))
                        code=proc.wait()
                    if code:raise RuntimeError('Worker stopped; no automatic retry')
            status='completed' if all((ROOT/a/f'seed{s}/completion.json').exists() for a in ARMS for s in SEEDS) else 'partial'
        except Exception:
            status=e.read(ROOT/'stopped.json')['status'] if (ROOT/'stopped.json').exists() else 'error'
            e.write(ROOT/'supervisor_error.json',dict(trace=traceback.format_exc(),at=e.now().isoformat()))
        e.old112.physical.append(ROOT/'sessions.jsonl',dict(seconds=time.perf_counter()-tick,status=status,at=e.now().isoformat()))
        e.write(ROOT/'completion_receipt.json',dict(status=status,budget=e.Engine(ROOT/'accounting',p).budget(),at=e.now().isoformat()))
        from scripts.exp115_report import report,backup
        report(p);backup(p)
        if status not in ('completed','partial'):raise RuntimeError(status)

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',required=True,choices=['prepare','preflight','smoke','train','resume','pause','worker','report','backup'])
    ap.add_argument('--arm',choices=['both',*ARMS],default='both');ap.add_argument('--seed',type=int,choices=SEEDS);a=ap.parse_args()
    if a.phase=='pause':
        e.write(ROOT/'PAUSE_REQUESTED',dict(at=e.now().isoformat()))
        if (ROOT/'parallel_revision/revision.json').exists():
            for seed in SEEDS:
                for arm in ARMS:e.write(ROOT/arm/f'seed{seed}/PAUSE_REQUESTED',dict(at=e.now().isoformat()))
        return
    p=register();verify(p)
    if a.phase=='prepare':
        from scripts.exp115_report import protocol_doc
        protocol_doc(p);print('Registered EXP115, no physical work.')
    elif a.phase=='preflight':
        from scripts.exp115_checks import preflight
        preflight(p)
    elif a.phase=='smoke':
        from scripts.exp115_checks import smoke
        with run_lock(ROOT):smoke(p)
    elif a.phase in ('train','resume'):
        if (ROOT/'parallel_revision/revision.json').exists():
            from scripts.exp115_parallel import run_parallel
            run_parallel(p,ARMS if a.arm=='both' else (a.arm,),a.phase=='resume')
        else:run(p,ARMS if a.arm=='both' else (a.arm,),a.phase=='resume')
    elif a.phase=='worker':
        try:worker(p,a.seed,a.arm)
        except Exception as ex:
            e.write((e.WORKER_ROOT or ROOT)/'stopped.json',dict(status='paused' if isinstance(ex,e.old112.Paused) else 'error',arm=a.arm,seed=a.seed,error=str(ex),trace=traceback.format_exc(),at=e.now().isoformat()));raise
    else:
        from scripts.exp115_report import report,backup
        report(p)
        if a.phase=='backup':backup(p)
if __name__=='__main__':main()
