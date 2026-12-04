"""Matched staged training and fixed evaluation, extracted from EXP115."""
from copy import deepcopy
from pathlib import Path
from datetime import timedelta
import os,time,sys,subprocess
import torch
from edge_joint import matched_service as e,runtime as core
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.runtime_io import file_lock
ROOT=e.ROOT
SEEDS=(20261113,20261117)
ARMS=('multi','mono')
FORMAL_SEED=20261205
FORMAL_STUDY='EXP118'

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
    scenarios=p.get('test_scenarios',range(4))
    return p['planned_training_per_arm_seed']+168*(len(p['validation'][arm])+len(scenarios)*len(p['tests'][arm]))
def make_case(seed,part,i,h=168,gs=0):
    mode=('stable','grow','decline','fluctuate')[i%4] if part in ('DS','altDS','test') else 'fluctuate'
    return dict(id=f'EXP115.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=h,training_start=gs,
        split='train' if part in ('DS','T','altDS','altT','smokeDS','smokeT') else 'fixed' if part=='validation' else 'holdout',
        lifecycle=dict(plan_seed=e.key(seed,part,i,'plan'),mode=mode,offset=e.key(seed,part,i,'offset')%160 if h==8 else 0),
        **{k:e.key(seed,part,i,k) for k in ('population','scene','decoder','traffic')})


def multi_training(seed,case_factory=make_case):
    jobs=[];gs=0
    for part,n,h in [('DS',630,8),('T',8,168),('altDS0',21,8),('altT0',1,168),('altDS1',21,8),('altT1',1,168)]:
        for j in range(n):
            family='altDS' if part.startswith('altDS') else 'altT' if part.startswith('altT') else part
            i=j+(int(part[-1])*21 if family=='altDS' else int(part[-1]) if family=='altT' else 0)
            case=case_factory(seed,family,i,h,gs)
            label=f'DS.base.{i:03d}' if family=='DS' else f'T.base.{i}' if family=='T' else f'DS.alt.{i:02d}' if family=='altDS' else f'T.alt.{i}'
            jobs.append(dict(name=label,ds=h==8,case=case));gs+=h
    assert gs==7056
    return jobs


def register():
    if (ROOT/'protocol.json').exists():return e.read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True)
    base=dict(tables_sha=core.sha(core.FROZEN/'resources.json'))
    train={};cases=[]
    for seed in SEEDS:
        multi=multi_training(seed);cases.extend(job['case'] for job in multi)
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


def formal_plan():
    if ROOT.resolve()!=(Path(__file__).resolve().parents[1]/'runs/results'/FORMAL_STUDY/'formal').resolve():
        raise ValueError('Set the formal study output root before registration')
    path=ROOT/'protocol.json'
    if path.exists():
        plan=core.read(path);verify(plan)
        assert plan['experiment']==FORMAL_STUDY and plan['seeds']==[FORMAL_SEED] and plan['timing_prior']=='pressure'
        return plan
    status=subprocess.check_output(['git','status','--porcelain','--untracked-files=all','--','edge_d','edge_joint','edge_s',
                                    'comparison/monolithic_service/environment.py','configs'],text=True)
    if status.strip():raise ValueError('Commit the runtime and configuration before recording the formal source commit')

    def case_factory(seed,part,index,horizon=168,gs=0):
        case=make_case(core.stable_seed(FORMAL_STUDY,'formal',seed,part),part,index,horizon,gs)
        case.update(id=f'{FORMAL_STUDY}.formal.{seed}.{part}.{index}',seed=seed)
        return case

    jobs=multi_training(FORMAL_SEED,case_factory)
    cases=[job['case'] for job in jobs]+[case_factory(FORMAL_SEED,part,0) for part in ('validation','test')]
    keys=[case[k] for case in cases for k in ('population','scene','decoder','traffic')]+[case['lifecycle']['plan_seed'] for case in cases]
    assert len(keys)==len(set(keys)) and len({case['id'] for case in cases})==len(cases)
    deps=source_identity()
    validation=['init.T','T.0','T.8','altT.1'];tests=['initial','mid','last','best']
    plan=dict(experiment=FORMAL_STUDY,registered=e.now().isoformat(),arms=['multi'],seeds=[FORMAL_SEED],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        frozen_base=core.read(core.FROZEN/'identity.json')['base']['exp114'],
        candidate=core.read(core.FROZEN/'identity.json')['base']['candidate'],dependencies=deps,DS_execution_identity=core.fp(deps),
        cases=cases,training={str(FORMAL_SEED):{'multi':jobs}},timing_prior='pressure',sampling_mode='current_version',
        validation={'multi':validation},tests={'multi':tests},test_scenarios=[0],
        evaluation_names=[f'val.{name}' for name in validation]+[f'test.0.{name}' for name in tests],
        planned_training_per_arm_seed=7056,planned_training_gs=7056,planned_validation_gs=672,planned_test_gs=672,
        planned_all_gs=8400,physical_limit=8400,expected_updates={'multi':dict(D=672,baseline=672,S=43008,T=3214)},
        initialization='Seeded random learners with empty optimizers and replay',
        best='Highest frozen validation original Reward, latest on ties. Test is held out.',
        recovery='Same phase boundary, model, replay, RNG and physical snapshot checks as the original worker.',
        threads=1,python=sys.version,torch=torch.__version__)
    assert allocation(plan,'multi')==plan['physical_limit']
    verify(plan);core.write(path,plan);return plan


def formal_worker(plan,resume=False):
    import traceback
    assert ROOT.resolve()==(Path(__file__).resolve().parents[1]/'runs/results'/FORMAL_STUDY/'formal').resolve()
    assert plan==core.read(ROOT/'protocol.json') and plan['seeds']==[FORMAL_SEED]
    torch.set_num_threads(1)
    root=ROOT/'multi'/f'seed{FORMAL_SEED}'
    with file_lock(root/'worker.lock'):
        if (root/'completion.json').exists():return
        if resume:
            (ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
            (root/'PAUSE_REQUESTED').unlink(missing_ok=True)
        core.append(root/'workers.jsonl',dict(at=core.now().isoformat(),seed=FORMAL_SEED,pid=os.getpid(),resume=resume,
                                             protocol=core.fp(plan),source_commit=plan['source_commit']))
        try:worker(plan,FORMAL_SEED,'multi')
        except e.service_engine.Paused as error:
            core.write(root/'paused.json',dict(at=core.now().isoformat(),message=str(error),protocol=core.fp(plan)))
        except Exception as error:
            core.write(root/'stopped.json',dict(at=core.now().isoformat(),error=str(error),trace=traceback.format_exc(),protocol=core.fp(plan)))
            raise


def worker(p,seed,arm):
    verify(p);e.install(arm,seed);root=ROOT/arm/f'seed{seed}';eng=e.Engine(root,p)
    if (root/'completion.json').exists():return
    if (root/'models/last.pt').exists():L,meta=eng.load('last')
    else:
        opts={'timing_prior':p['timing_prior']} if 'timing_prior' in p else {}
        L=e.Learners(seed,**opts);meta=dict(done=[],best=None,training_gs=0)
        eng.save(L,'last',**meta)
        initialized=dict(hashes=L.hashes(),counts=L.counts(),no_trained_checkpoint_loaded=True,optimizer_states=0,arm=arm)
        if 'source_commit' in p:initialized.update(seed=seed,source_commit=p['source_commit'],**opts)
        e.write(root/'initialization.json',initialized)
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
        if (ROOT/'PAUSE_REQUESTED').exists() or (root/'PAUSE_REQUESTED').exists():
            raise e.service_engine.Paused('Safe staged job boundary')
        prev=e.read(root/'transaction.json') if (root/'transaction.json').exists() else {}
        if prev.get('job')==name and not prev.get('committed'):
            active=root/'states/current.json'
            untouched=prev.get('budget_at_start')==eng.budget()
            assert untouched or (not training and eng.cached(name)) or (name.startswith('T.') and active.exists() and e.read(active)['job']==name),'Uncommitted attempt: audit required; no automatic repetition'
        e.write(root/'transaction.json',dict(job=name,committed=False,budget_at_start=eng.budget(),at=e.now().isoformat()))
    def evaluate(name,cs,policy=None,model=None,select=False):
        nonlocal best
        if name in done or ('evaluation_names' in p and name not in p['evaluation_names']):return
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
        if label in p['tests'][arm]:
            for i in p.get('test_scenarios',range(4)):evaluate(f'test.{i}.{label}',getcase(p,seed,'test',i),policy,model)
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
    for i in p.get('test_scenarios',range(4)):
        zz=[e.read(root/f'compact/test.{i}.{x}.json') for x in p['tests'][arm]]
        assert len({z['user_trace_hash'] for z in zz})==1
    complete=dict(complete=True,training_gs=trained,counts=L.counts(),best=best,protocol=core.fp(p),at=e.now().isoformat())
    if 'source_commit' in p:
        budget=eng.budget();assert budget['attempted']==budget['completed']==allocation(p,arm)
        assert set(p['evaluation_names']).issubset(done)
        complete.update(seed=seed,budget=budget,source_commit=p['source_commit'],model_sha256=core.sha(root/'models/last.pt'))
    e.write(root/'completion.json',complete)
    if 'source_commit' in p:
        e.write(root/'progress.json',dict(status='complete',at=e.now().isoformat(),training_gs=trained,
                                          counts=L.counts(),budget=complete['budget'],last_checkpoint=str(root/'models/last.pt')))


BOUNDED_ID='EXP117'
BOUNDED_SEEDS=(20261205,20261206)
BOUNDED_OBJECTIVES={'control':'normalized','aligned':'original_reward','smoke':'original_reward'}
PRESSURE_STUDY='EXP118'
PRESSURE_SEED=20261205
PRESSURE_SMOKE_SEED=20261204


def bounded_case(seed,part,index,study=BOUNDED_ID):
    case=make_case(core.stable_seed(study,seed,part),part,index,8 if part=='DS' else 168)
    case.update(id=f'{study}.{seed}.{part}.{index}',seed=seed)
    return case


def bounded_plan(root):
    path=root/'protocol.json'
    if path.exists():
        plan=core.read(path);verify(plan);return plan
    assert (root/'protected_before.json').is_file(),'Missing protection manifest'
    deps=source_identity();study=root.name
    pressure=study==PRESSURE_STUDY
    seeds=(PRESSURE_SEED,) if pressure else BOUNDED_SEEDS
    cases={str(seed):dict(ds=[bounded_case(seed,'DS',i,study) for i in range(4 if seed in seeds else 1)],
                          timing=bounded_case(seed,'T',0,study),validation=bounded_case(seed,'validation',1,study),
                          holdout=bounded_case(seed,'test',0,study)) for seed in (*seeds,PRESSURE_SMOKE_SEED)}
    all_cases=[c for entry in cases.values() for c in [*entry['ds'],entry['timing'],entry['validation'],entry['holdout']]]
    keys=[c[k] for c in all_cases for k in ('population','scene','decoder','traffic')]+[c['lifecycle']['plan_seed'] for c in all_cases]
    assert len(keys)==len(set(keys))
    objectives=dict.fromkeys(('control','aligned','smoke'),'normalized') if pressure else BOUNDED_OBJECTIVES
    limits={'control':416,'aligned':416,'smoke':88} if pressure else {'control':752,'aligned':416,'smoke':88}
    plan=dict(experiment=study,registered=core.now().isoformat(),cases=cases,objectives=objectives,
              physical_limit=max(limits.values()),limits=limits,
              candidate=core.read(core.FROZEN/'identity.json')['base']['candidate'],dependencies=deps,
              DS_execution_identity=core.fp(deps),protection_sha=core.sha(root/'protected_before.json'),
              source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    verify(plan);core.write(path,plan);return plan


def bounded_check(root,plan):
    from edge_d._engine.edge_rl.model import Arrival
    from edge_d._engine.edge_rl.physics import Request
    from edge_joint.adaptive_physics import capacity_ok
    e.install('multi')
    seed=BOUNDED_SEEDS[0];case=plan['cases'][str(seed)]['ds'][0]
    control=e.Learners(seed)
    pressure=plan['experiment']==PRESSURE_STUDY
    learner=e.Learners(seed,timing_objective=plan['objectives']['aligned'],timing_prior='pressure' if pressure else 'none')
    assert control.hashes()==learner.hashes() and not learner.t.replay.data
    env=e.world(case,plan['candidate'])
    with torch.no_grad():latent=learner.d(env).numpy()
    matrix=e.at.decode_placement(learner.cfg,env,latent,case['decoder']).matrix
    assert latent.shape==(92,) and matrix.shape==(28,32) and matrix.any(1).all() and capacity_ok(matrix,env.spec,env.capacity)
    sim=e.ForkableMeasuredSimulator(env,matrix,None,0,0,False,observe_placement=True)
    obs,mask=sim.observation(Request(0,Arrival(0.,1,0,0)))
    assert obs.shape==(32,24) and mask[learner.s.act(obs,mask,learner.srng)]
    from edge_joint import timing_physics
    ctx=timing_physics.context();ctx.update(previous=env.w.node_demand(),anchor=env.w.node_demand())
    t_obs=timing_physics.observation(env,sim,ctx,1,case,(learner.cfg,learner.d,learner.s,learner.gate))['x']+[1.]
    assert len(t_obs)==74 and torch.isfinite(learner.t.online(torch.tensor(t_obs))).all()
    sim.verify()
    engine=e.Engine(root/'zero',plan);engine.save(learner,'initial')
    restored,_=engine.load('initial');assert core.digest(restored.state())==core.digest(learner.state())
    core.write(root/'zero_gs.json',dict(passed=True,physical_gs=0,hashes=learner.hashes(),protocol=core.fp(plan),D=92,S=24,T=74))


def bounded_worker(root,plan,lane,seed,resume=False):
    if lane=='smoke':seed=PRESSURE_SMOKE_SEED
    if str(seed) not in plan['cases']:
        raise ValueError('Unknown bounded seed')
    if lane!='smoke' and seed not in BOUNDED_SEEDS:
        raise ValueError('Use a registered bounded training seed')
    assert core.read(root/'zero_gs.json')['protocol']==core.fp(plan)
    if lane!='smoke':assert core.read(root/'smoke.20261204'/'completion.json')['complete']
    work=root/f'{lane}.{seed}'
    set_root(work);e.install('multi');eng=e.Engine(work,dict(plan,physical_limit=plan['limits'][lane]))
    eng.seed=seed
    pressure=plan['experiment']==PRESSURE_STUDY
    case=plan['cases'][str(seed)];clock=time.perf_counter()
    pause=work/'PAUSE_REQUESTED';smoke=lane=='smoke'
    with file_lock(work/'worker.lock'):
        if (work/'completion.json').exists():return
        if resume:pause.unlink(missing_ok=True)
        checkpoint=work/'models/last.pt'
        if checkpoint.exists():
            L,meta=eng.load('last');done=meta['done'];best=meta['best'];trained=meta['training_gs']
        else:
            L=e.Learners(seed,timing_objective=plan['objectives'][lane],timing_prior='pressure' if pressure and lane!='control' else 'none');done=[];trained=0;best=None
            eng.save(L,'last',done=done,best=best,training_gs=trained)
            core.write(work/'initialization.json',dict(hashes=L.hashes(),counts=L.counts(),seed=seed,objective=L.t.objective,
                                                       source_commit=plan['source_commit'],prior=L.t.prior,pretrained=False))
        txn=work/'transaction.json'

        def commit(name):
            done.append(name);eng.save(L,'last',done=done,best=best,training_gs=trained)
            core.write(txn,dict(job=name,committed=True))
            core.write(work/'progress.json',dict(job=name,training_gs=trained,counts=L.counts(),budget=eng.budget(),
                       seconds_this_session=time.perf_counter()-clock,at=core.now().isoformat()))

        def begin(name,allow_physical_resume=False):
            if pause.exists():raise e.service_engine.Paused('Complete job boundary saved')
            if txn.exists():
                prev=core.read(txn)
                if not prev['committed'] and prev['job'] not in done:
                    assert prev['job']==name
                    active=work/'states/current.json'
                    assert eng.budget()==prev['budget_at_start'] or eng.cached(name) or (
                        allow_physical_resume and active.exists() and core.read(active)['job']==name
                    ),'Incomplete physical work requires audit before replay'
                    return
            core.write(txn,dict(job=name,committed=False,budget_at_start=eng.budget()))

        def evaluate(name,key,limit=168):
            nonlocal best
            if name in done:return
            begin(name)
            z=eng.cached(name)
            if not z:
                compact=work/f'compact/{name}.json'
                if limit<168 and compact.exists():
                    prior=core.read(work/f'episodes/{name}.json')
                    if prior.get('full_DS_state_frozen'):z=prior
            if not z:z=eng.frozen_evaluation(L,case[key],name,None,stop_after=limit)
            light=core.read(work/f'compact/{name}.json');light.update(training_gs=trained,evaluation_split=key)
            core.write(work/f'compact/{name}.json',light)
            if key=='validation' and (best is None or z['metrics']['reward_sum']>best['reward']):
                best=dict(training_gs=trained,reward=z['metrics']['reward_sum'],evaluation=name)
                eng.save(L,'best',validation=best)
            commit(name)

        def milestone():
            evaluate(f'validation.{trained:03d}','validation',16)
            if (lane=='control' and not pressure) or trained==200:evaluate(f'holdout.{trained:03d}','holdout')

        try:
            if not smoke and 'validation.000' not in done:milestone()
            elif lane=='control' and not pressure and not trained and 'holdout.000' not in done:milestone()
            for i,ds in enumerate(case['ds']):
                name=f'DS.base.{i:03d}'
                if name in done:continue
                begin(name)
                if eng.cached(name):
                    L,recovery=eng.load('pending')
                    assert recovery['job']==name and recovery['result_sha256']==core.sha(work/f'episodes/{name}.json')
                else:eng.ds_episode(L,ds,name,engineering=smoke)
                trained+=8;commit(name)
            if 'scales' not in done:
                core.seal_scales(L,core.scales_from_training(work));commit('scales')
            if not smoke and trained==32:milestone()
            if 'T.bounded' not in done:
                begin('T.bounded',allow_physical_resume=True)
                if not smoke and eng.cached('T.bounded'):
                    L,recovery=eng.load('pending')
                    assert recovery['job']=='T.bounded' and recovery['result_sha256']==core.sha(work/'episodes/T.bounded.json')
                else:
                    z=eng.long_episode(L,case['timing'],'T.bounded',True,stop_after=80 if smoke else None,engineering=smoke)
                    L=eng.resumed_learners
                    assert any(r['T_updates_at_action']>0 for r in z['rows'])
                trained+=80 if smoke else 168;commit('T.bounded')
            if not smoke:milestone()
            counts=L.counts();expected=(1,64,32) if smoke else (4,256,208)
            assert tuple(counts[k] for k in ('D','S','T'))==expected
            initial=core.read(work/'initialization.json')['hashes']
            assert all(L.hashes()[k]!=initial[k] for k in ('D','S_online','S_target','T'))
            assert eng.budget()['attempted']==eng.budget()['completed']==plan['limits'][lane]
            core.write(work/'completion.json',dict(complete=True,training_gs=trained,counts=counts,budget=eng.budget(),best=best,
                       source_commit=plan['source_commit'],model_sha256=core.sha(checkpoint),at=core.now().isoformat()))
        except e.service_engine.Paused as exc:
            core.write(work/'paused.json',dict(at=core.now().isoformat(),message=str(exc),budget=eng.budget()))
        except Exception as exc:
            import traceback
            core.write(work/'stopped.json',dict(at=core.now().isoformat(),message=str(exc),budget=eng.budget(),trace=traceback.format_exc()))
            raise


def pressure_development(root,plan):
    """Same frozen EXP117 weights and trace, changing only the total-Q prior."""
    source=root.with_name(BOUNDED_ID)/f'control.{PRESSURE_SEED}'
    checkpoint=source/'models/last.pt'
    previous=core.read(source/'completion.json')
    assert core.sha(checkpoint)==previous['model_sha256']
    record=core.read(source/'compact/holdout.200.json')
    work=root/'development';set_root(work);e.install('multi')
    engine=e.Engine(work,dict(plan,physical_limit=168));engine.seed=PRESSURE_SEED
    result=work/'paired.json'
    with file_lock(work/'worker.lock'):
        if result.exists():return core.read(result)
        assert engine.budget()['attempted']==0,'Audit the prior development attempt before repeating physics'
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        state=payload['state'];assert not state['t'].get('prior')
        shadow=e.Learners.from_state(payload['seed'],dict(state,t=dict(state['t'],prior='pressure')))
        assert shadow.hashes()==record['model_hashes']
        trial=engine.evaluate(shadow,record['case'],'pressure')
        assert trial['user_trace_hash']==record['user_trace_hash']
        assert engine.budget()['attempted']==engine.budget()['completed']==168
        pair=dict(control=record['metrics'],pressure=trial['metrics'],source_sha256=previous['model_sha256'],
                  request_identity=trial['user_trace_hash'],seconds=trial['seconds'],physical_gs=168)
        core.write(result,pair);return pair


def pressure_admission(root,plan):
    """Recompute the preregistered gate from raw job receipts before formal use."""
    dev=core.read(root/'development/paired.json')
    smoke=core.read(root/f'smoke.{PRESSURE_SMOKE_SEED}'/'completion.json')
    assert smoke['complete'] and smoke['source_commit']==plan['source_commit']
    control,prior=dev['control'],dev['pressure']
    development=(prior['reward_sum']>control['reward_sum'] and prior['task_e2e']<control['task_e2e']
                 and all(prior[k]<=control[k] for k in ('censored','terminal')))
    scores={}
    for lane in ('control','aligned'):
        path=root/f'{lane}.{PRESSURE_SEED}'
        done=core.read(path/'completion.json')
        assert done['complete'] and done['source_commit']==plan['source_commit'] and done['training_gs']==200
        scores[lane]=core.read(path/'compact/holdout.200.json')
    assert scores['control']['user_trace_hash']==scores['aligned']['user_trace_hash']
    control,prior=(scores[lane]['metrics'] for lane in ('control','aligned'))
    # Report the exact thresholds separately so that unfavorable tradeoffs are visible.
    holdout=dict(reward=prior['reward_sum']>=control['reward_sum'],cost=prior['total']<=1.10*control['total'],
                 **{k:prior[k]<=control[k] for k in ('task_e2e','task_penalized','censored','dropped','terminal','severe')})
    result=dict(passed=development and all(holdout.values()),development=development,holdout_checks=holdout,
                control=control,pressure=prior,request_identity=scores['control']['user_trace_hash'],
                experiment=PRESSURE_STUDY,protocol=core.fp(plan),at=core.now().isoformat())
    core.write(root/'admission.json',result);return result
