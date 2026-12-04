"""Matched staged training and fixed evaluation, extracted from EXP115."""
from copy import deepcopy
from pathlib import Path
from datetime import timedelta
import time,sys,subprocess
import torch
from edge_joint import matched_service as e,runtime as core
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.runtime_io import file_lock
ROOT=e.ROOT
SEEDS=(20261113,20261117)
ARMS=('multi','mono')

def set_root(root):
    global ROOT
    ROOT=Path(root);e.ROOT=ROOT

def source_identity():
    repo=Path(__file__).resolve().parents[1]
    paths=[p for d in ('edge_d','edge_joint','edge_s') for p in (repo/d).rglob('*.py')]
    paths += [repo/'comparison/monolithic_service/environment.py']
    paths += list((repo/'configs/frozen').glob('*.json'))+[repo/'configs/world.json',repo/'configs/experiment.json']
    return {p.relative_to(repo).as_posix():core.sha(p) for p in sorted(paths)}

def allocation(p,arm):
    return p['planned_training_per_arm_seed']+168*(len(p['validation'][arm])+4*len(p['tests'][arm]))
def make_case(seed,part,i,h=168,gs=0):
    mode=('stable','grow','decline','fluctuate')[i%4] if part in ('DS','altDS','test') else 'fluctuate'
    return dict(id=f'EXP115.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=h,training_start=gs,
        split='train' if part in ('DS','T','altDS','altT','smokeDS','smokeT') else 'fixed' if part=='validation' else 'holdout',
        lifecycle=dict(plan_seed=e.key(seed,part,i,'plan'),mode=mode,offset=e.key(seed,part,i,'offset')%160 if h==8 else 0),
        **{k:e.key(seed,part,i,k) for k in ('population','scene','decoder','traffic')})
def register():
    if (ROOT/'protocol.json').exists():return e.read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True)
    base=dict(tables_sha=core.sha(core.FROZEN/'resources.json'))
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
    deps=source_identity()
    p=dict(experiment='mainline',registered=e.now().isoformat(),branch='independent-mainline',base_commit='4dfa0f09ba6f3ae36051d461569cc5615d089cd6',
        candidate=core.read(core.FROZEN/'identity.json')['base']['candidate'],seeds=list(SEEDS),arms=list(ARMS),cases=cases,training=train,
        dependencies=deps,resource_table_sha=base['tables_sha'],resource_config_sha=core.sha(core.FROZEN/'resources.json'),
        DS_execution_identity=core.fp(deps),sampling_mode='current_version',physical_limit=46400,planned_all_gs=45808,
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
    assert p['dependencies']==source_identity(),'Runtime/config identity changed; use an audited migration, not silent resume'
    identity=core.read(core.FROZEN/'identity.json')
    for name,record in identity.items():
        if name!='base':assert core.sha(core.FROZEN/name)==record['sha256'],name
def getcase(p,seed,part,i=0):return next(cs for cs in p['cases'] if cs['seed']==seed and cs['part']==part and cs['index']==i)
def worker(p,seed,arm):
    verify(p);e.install(arm,seed);root=ROOT/arm/f'seed{seed}';eng=e.Engine(root,p)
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
        left=max(0,(allocation(p,arm) if e.WORKER_ROOT is not None else p['planned_all_gs'])-b['completed'])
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
        if (ROOT/'PAUSE_REQUESTED').exists():raise e.service_engine.Paused('Safe evaluation boundary')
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
                    scales=core.scales_from_training(root);assert scales['source_steps']==5040;core.seal_scales(L,scales);e.write(root/'sealed_scales.json',scales);commit('scales')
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
    e.write(root/'completion.json',dict(complete=True,training_gs=trained,counts=L.counts(),best=best,protocol=core.fp(p),at=e.now().isoformat()))
