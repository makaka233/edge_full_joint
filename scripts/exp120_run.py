"""Isolated EXP120 registration, safe job boundaries and bounded supervisor."""
from pathlib import Path
from shutil import copyfile
from datetime import timedelta
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from edge_joint import checkpoint_io, experiment, matched_service as service, runtime as core
from edge_joint.placement_training import HoldingLearner
from edge_joint.runtime_io import file_lock


ID='EXP120'
BASE='94b0d5d59d678d979b159c92eb7bbbc98387bc16'
BRANCH='research/exp120-deployment-credit'
ARMS=('A0','A1','A2')
SEEDS=(20261211,20261212)
TEST_SEEDS=(20261221,20261222)
SOURCE=Path('runs/results/EXP115/multi/seed20261113/models/last.pt')
MAX_GS=4464
WORKERS=4


def identity():
    result=experiment.source_identity()
    for path in ('scripts/exp120_run.py','scripts/exp120_probe.py','scripts/exp120_report.py'):
        result[path]=core.sha(path)
    return result


def make_case(seed,part,index,slots=168,start=0):
    token=core.stable_seed(ID,seed,part,index)
    case=experiment.make_case(token,part,index,slots,start)
    case.update(seed=seed,id=f'{ID}.{seed}.{part}.{index}')
    case['lifecycle']['offset']=0
    return case


def holds(arm,case):
    rng=np.random.default_rng(core.stable_seed(ID,case['id'],'external-hold-length'))
    remaining=case['slots'];lengths=[]
    while remaining:
        length=min(remaining, int(rng.choice((1,4,12))) if arm=='A2' else {'A0':1,'A1':4,'evaluation':12}[arm])
        lengths.append(length);remaining-=length
    return lengths


def seed_keys(value):
    if isinstance(value,dict):
        if all(k in value for k in ('population','scene','traffic','decoder','lifecycle')):
            yield value
        else:
            for item in value.values():yield from seed_keys(item)
    elif isinstance(value,list):
        for item in value:yield from seed_keys(item)


def case_keys(case):
    return [case[key] for key in ('population','scene','traffic','decoder')]+[case['lifecycle']['plan_seed']]


def verify_history(cases):
    ids={*SEEDS,*TEST_SEEDS}
    keys=[key for case in cases for key in case_keys(case)]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate registered random keys')
    previous=set();seen_seeds=set()
    for name in ('EXP115','EXP117','EXP118'):
        protocol=core.read(Path('runs/results')/name/'protocol.json')
        previous.update(k for case in seed_keys(protocol.get('cases',[])) for k in case_keys(case))
        seen_seeds.update(s for s in protocol.get('seeds',[]) if isinstance(s,int))
        seen_seeds.update(case['seed'] for case in seed_keys(protocol.get('cases',[])))
    if ids&seen_seeds or previous&set(keys):raise ValueError('A study seed or random key reuses prior study support')
    pattern='|'.join(map(str,sorted(ids)))
    found=subprocess.run(['git','grep','-n','-E',pattern,BASE,'--','research','configs','scripts'],capture_output=True,text=True)
    if found.returncode!=1:raise ValueError('Prior seed declaration found or Git verification failed: '+found.stdout[:400])
    return dict(seeds=list(sorted(ids)),prior_protocol_keys=len(previous),new_unique_keys=len(keys),
                prior_seed_namespace_clear=True,identity_rule='same per-period traffic key across arms; raw request trace checked at runtime')


def register(root):
    target=root/'protocol.json'
    if target.is_file():
        plan=core.read(target);verify(plan);return plan
    manifest=core.read(root/'protected_before.json')
    recorded=manifest['files'][SOURCE.as_posix()]['sha256']
    source_sha=core.sha(SOURCE)
    assert source_sha==recorded==core.read(Path('runs/results/EXP117/historical_diagnostics.json'))[0]['model_sha256']
    jobs={};unique={};probes=[]

    def task(name,phase,case,arm,checkpoint_gs,relative,stop=None):
        unique[case['id']]=case
        return dict(name=name,phase=phase,case=case,arm=arm,seed=case['seed'],checkpoint_gs=checkpoint_gs,
                    relative=relative,lengths=holds(arm if phase in ('train','smoke') else 'evaluation',case),
                    stop_after=stop,gs=stop or case['slots'])

    for seed,test_seed in zip(SEEDS,TEST_SEEDS,strict=True):
        smoke=make_case(seed,'smokeDS',0,16)
        training=[make_case(seed,'DS',i,168,i*168) for i in range(2)]
        training[1]['lifecycle']['mode']='fluctuate'
        validation=make_case(seed,'validation',0)
        final={key:make_case(test_seed,'test',i) for i,key in enumerate(('normal','hotspot'))}
        final['hotspot']['lifecycle']['mode']='stable'
        bcase=make_case(test_seed,'test',2)
        unique[bcase['id']]=bcase
        name=f'initial.{seed}';relative=f'initial/{seed}'
        jobs[name]=dict(seed=seed,arm='shared',relative=relative,tasks=[task('validation.000','validation',validation,'shared',0,relative,9)])
        for arm in ARMS:
            name=f'{arm}.{seed}';relative=f'lanes/{name}'
            smoke_rel=f'smoke/{name}'
            jobs[f'smoke.{name}']=dict(seed=seed,arm=arm,relative=smoke_rel,tasks=[task('smoke.016','smoke',smoke,arm,16,smoke_rel)])
            tasks=[]
            for i,case in enumerate(training,1):
                gs=i*168
                tasks.extend([task(f'train.{gs:03d}','train',case,arm,gs,relative),
                              task(f'validation.{gs:03d}','validation',validation,arm,gs,relative,9)])
            for key,case in final.items():tasks.append(task(f'test.{key}','holdout',case,arm,336,relative))
            jobs[name]=dict(seed=seed,arm=arm,relative=relative,tasks=tasks)
            probes.append(dict(name=name,case=bcase,opening=4 if seed==SEEDS[0] else 12,
                latent_seed=core.stable_seed(ID,bcase['id'],'paired-latent'),checkpoint=(root/relative/'models/gs336.pt').relative_to(Path.cwd()).as_posix(),
                scheduler_checkpoint=SOURCE.as_posix(),scheduler_sha256=source_sha,train_seed=seed,arm=arm,checkpoint_gs=336))
    expected=[f"{j['relative']}/compact/{t['name']}.json" for j in jobs.values() for t in j['tasks']]
    expected.extend(f"probes/{p['name']}/result.json" for p in probes)
    costs={phase:sum(t['gs'] for j in jobs.values() for t in j['tasks'] if t['phase']==phase)
           for phase in ('smoke','train','validation','holdout')}
    costs['B']=sum(p['opening']-1+26 for p in probes)
    assert costs==dict(smoke=96,train=2016,validation=126,holdout=2016,B=198) and sum(costs.values())<=MAX_GS
    plan=dict(experiment=ID,base=BASE,registered=core.now().isoformat(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_checkpoint=SOURCE.as_posix(),source_sha256=source_sha,source_s_seed=20261113,dependencies=identity(),
        protection_sha256=core.sha(root/'protected_before.json'),candidate=core.read(core.FROZEN/'identity.json')['base']['candidate'],
        seed_audit=verify_history(unique.values()),train_seeds=list(SEEDS),test_seeds=list(TEST_SEEDS),
        holdout_pairs=dict(zip(map(str,SEEDS),TEST_SEEDS,strict=True)),jobs=jobs,probes=probes,expected_outputs=expected,
        budgets=costs,physical_limit=MAX_GS,planned_gs=sum(costs.values()),parallelism=WORKERS,automatic_retry=False,
        evaluation_rule='Identical deterministic D mean with 12-GS holds. Test uses GS336; fixed prefixes select best independent of test.',
        intended_objective='Discounted original Reward via exact release reindexing; one Monte Carlo actor update per full world.')
    verify(plan);core.write(target,plan);return plan


def verify(plan):
    deps=identity()
    if plan['dependencies']!=deps:raise ValueError('EXP120 source or frozen config changed after registration')
    legacy={k:v for k,v in deps.items() if k.startswith(('edge_', 'comparison/','configs/'))}
    experiment.verify(dict(dependencies=legacy))


def make_learner(seed,plan):
    return HoldingLearner(seed,Path(plan['source_checkpoint']),plan['source_sha256'])


def setup(root):
    torch.set_num_threads(1)
    experiment.set_root(root);service.install('multi')
    checkpoint_io.LOG=root/'checkpoint_io.jsonl'


def check(root,plan):
    from edge_d._engine.edge_rl.model import Arrival
    from edge_d._engine.edge_rl.physics import Request
    from edge_joint import adaptive_training as at
    from edge_joint.timing_physics import ForkableMeasuredSimulator

    setup(root/'zero')
    cases=[plan['jobs'][f'A0.{seed}']['tasks'][-1]['case'] for seed in SEEDS]
    hotspot={}
    for case in cases:
        env=core.world(case,plan['candidate']);trace=[]
        for _ in range(case['slots']):
            trace.append(env.w.hot_region);env.w.advance()
        count=sum(a!=b for a,b in zip(trace,trace[1:]))
        assert count>0,'The registered hotspot world must actually change region'
        hotspot[case['id']]=dict(regional_changes=count,trace=trace)
    case=plan['jobs'][f'A0.{SEEDS[0]}']['tasks'][0]['case'];env=core.world(case,plan['candidate'])
    L=make_learner(SEEDS[0],plan)
    latent=L.d(env).detach().numpy();matrix=at.decode_placement(L.cfg,env,latent,case['decoder']).matrix
    assert latent.shape==(92,) and matrix.shape==(28,32) and matrix.any(1).all()
    sim=ForkableMeasuredSimulator(env,matrix,None,0,L.s.version,False)
    obs,mask=sim.observation(Request(0,Arrival(0.,1,0,0)))
    assert obs.shape==(32,24) and mask.any() and L.counts()['D']==L.counts()['S']==L.counts()['T']==0
    sim.verify()
    core.write(root/'zero_gs.json',dict(passed=True,physical_gs=0,D_input='EXP112 structured lifecycle pairs',
        D_action=92,S_input=24,T_present=False,source_sha256=plan['source_sha256'],model_hashes=L.hashes(),
        hotspot_cases=hotspot,protocol=core.fp(plan)))


def save(path,L,plan,job):
    payload=dict(learner=L.state(),training_gs=L.training_gs,seed=L.seed,arm=job['arm'],
                 protocol=core.fp(plan),source_commit=plan['source_commit'])
    checkpoint_io.publish(path,payload)
    core.write(path.parents[1]/f'checkpoint.{L.training_gs:03d}.json',dict(sha256=core.sha(path),counts=L.counts(),
               training_gs=L.training_gs,path=path.relative_to(Path.cwd()).as_posix() if path.is_absolute() else path.as_posix(),
               model_hashes=L.hashes(),source_commit=plan['source_commit']))


def load(path,L,plan,arm):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if (state['protocol'],state['seed'],state['arm'])!=(core.fp(plan),L.seed,arm):raise ValueError('Model identity mismatch')
    L.restore(state['learner'])


def worker(root,plan,name):
    job=plan['jobs'][name];work=root/job['relative'];work.mkdir(parents=True,exist_ok=True)
    setup(work)
    with file_lock(work/'worker.lock'):
        if (work/'completion.json').is_file():return 0
        try:
            return execute_job(root,plan,name,job,work)
        except Exception as exc:
            core.write(work/'stopped.json',dict(error=repr(exc),traceback=traceback.format_exc(),at=core.now().isoformat()))
            raise


def execute_job(root,plan,name,job,work):
    L=make_learner(job['seed'],plan)
    engine=service.Engine(work,dict(plan,physical_limit=sum(t['gs'] for t in job['tasks'])))
    engine.seed=job['seed'];model=work/'models';compact=work/'compact'
    initial=model/'gs000.pt'
    if not initial.exists():save(initial,L,plan,job)
    else:load(initial,L,plan,job['arm'])
    initial_hashes=L.hashes();deadline=work/'transaction.json'
    for task in job['tasks']:
        if (root/'PAUSE_REQUESTED').exists():return 75
        label=task['name'];gs=task['checkpoint_gs'];receipt=compact/f'{label}.json'
        trained=task['phase'] in ('train','smoke'); prior=gs-task['gs'] if trained else gs
        destination=model/f'gs{gs:03d}.pt';started=engine.budget()['attempted']
        if receipt.exists():
            if trained:
                if not destination.is_file():raise RuntimeError('Learning receipt without its model requires audited recovery')
                load(destination,L,plan,job['arm'])
            continue
        if deadline.exists():
            prev=core.read(deadline)
            if prev['job']==label and prev['attempted_before']!=started:
                raise RuntimeError('Incomplete physical attempt requires manual audit before any repetition')
        if L.training_gs!=prior:load(model/f'gs{prior:03d}.pt',L,plan,job['arm'])
        core.write(deadline,dict(job=label,attempted_before=started,at=core.now().isoformat()))

        def charge(period,start,tail,**extra):
            engine.charge(engine.plan,label,period,start,tail,**extra)
            if period==1 and not start and task['phase']=='train' and not (work/'training_started.json').exists():
                core.write(work/'training_started.json',dict(job=label,period=1,first_physical_step_completed=True,
                    model_sha256=core.sha(initial),seed=job['seed'],arm=job['arm'],pid=os.getpid(),at=core.now().isoformat()))

        z=L.rollout(task['case'],plan['candidate'],task['lengths'],train=trained,charge=charge,stop_after=task['stop_after'])
        assert z['physical_gs']==task['gs'] and engine.budget()['attempted']==started+task['gs']
        z.update(run=label,phase=task['phase'],seed=job['seed'],evaluation_seed=task['case']['seed'],arm=job['arm'],
                 training_gs=L.training_gs,checkpoint_gs=gs,protocol=core.fp(plan),source_commit=plan['source_commit'])
        raw=work/'episodes'/f'{label}.json';core.write(raw,z)
        if trained:
            engine.gradients(label,dict(D=1,baseline=1),task['phase']=='smoke')
            save(destination,L,plan,job)
        details={'ledger','rows'};step_details={'cpu','wired','wireless','completed_delays','penalized_delays','censored_requests','arriving_users'}
        view={k:v for k,v in z.items() if k not in details}
        view['rows']=[{k:v for k,v in row.items() if k not in step_details} for row in z['rows']]
        core.write(receipt,view)
        core.write(work/'progress.json',dict(job=label,counts=L.counts(),budget=engine.budget(),at=core.now().isoformat()))
    budget=engine.budget();assert budget['completed']==budget['attempted']==sum(t['gs'] for t in job['tasks'])
    if name in (f'{arm}.{s}' for arm in ARMS for s in SEEDS):
        paths=[root/f"initial/{job['seed']}/compact/validation.000.json",compact/'validation.168.json',compact/'validation.336.json']
        scores=[(core.read(path)['metrics']['reward_sum'],gs) for path,gs in zip(paths,(0,168,336),strict=True)]
        best=max(scores)[1];copyfile(model/f'gs{best:03d}.pt',model/'best.pt');copyfile(model/'gs336.pt',model/'last.pt')
        models={k:core.sha(model/f'{k}.pt') for k in ('last','best')}
    else:best=None;models={}
    core.write(work/'completion.json',dict(complete=True,arm=job['arm'],seed=job['seed'],counts=L.counts(),
        initialization=initial_hashes,budget=budget,models=models,best_validation_gs=best,at=core.now().isoformat()))
    return 0


def batch_status(root,status,**info):
    record=dict(status=status,at=core.now().isoformat(),pid=os.getpid(),**info)
    core.write(root/'batch.json',record);core.append(root/'batch_history.jsonl',record)


def group(root,plan,names):
    """Join each wave before proceeding. Active children can finish safe boundaries."""
    logs=root/'logs';logs.mkdir(exist_ok=True)
    for i in range(0,len(names),WORKERS):
        if (root/'PAUSE_REQUESTED').exists():return False
        children=[]
        for name in names[i:i+WORKERS]:
            cmd=[sys.executable,'-B','-u','-m','edge_joint','--study',ID,'--phase','worker','--output',str(root),'--job',name]
            with (logs/f'{name}.log').open('a',encoding='utf8') as out:
                child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
            children.append((name,child))
            core.append(root/'workers.jsonl',dict(job=name,pid=child.pid,at=core.now().isoformat()))
        statuses={name:child.wait() for name,child in children}
        errors={name:code for name,code in statuses.items() if code not in (0,75)}
        if errors:raise RuntimeError(f'Worker failed; original attempts retained: {errors}')
        if 75 in statuses.values():return False
    return True


def smoke(root,plan):
    receipt=root/'smoke_passed.json'
    if receipt.exists():
        if core.read(receipt)['protocol']!=core.fp(plan):raise ValueError('Stale smoke receipt')
        return
    if core.read(root/'zero_gs.json')['protocol']!=core.fp(plan):raise ValueError('Run registered zero-GS check first')
    names=[f'smoke.{a}.{s}' for s in SEEDS for a in ARMS];started=time.perf_counter()
    if not group(root,plan,names):return
    out={};before_by_seed={};flows={}
    for name in names:
        job=plan['jobs'][name];work=root/job['relative']
        z=core.read(work/'compact/smoke.016.json');m=core.read(work/'completion.json');seed=job['seed']
        assert z['physical_gs']==16 and z['tail_seconds']==8 and m['counts']['D']==1 and m['counts']['S']==m['counts']['T']==0
        assert z['before']['D']!=z['after']['D'] and z['before']['S_online']==z['after']['S_online']
        assert z['counts']['d_samples']==len(z['holding_lengths']) and sum(z['holding_lengths'])==16
        assert before_by_seed.setdefault(seed,z['before'])==z['before']
        assert flows.setdefault(seed,z['request_identity'])==z['request_identity']
        out[name]=dict(seconds=z['seconds'],counts=m['counts'],changes=z['changes'],reward=z['metrics']['reward_sum'])
    seconds=time.perf_counter()-started
    rates=[entry['seconds']/16 for entry in out.values()]
    core.write(receipt,dict(passed=True,physical_gs=96,seconds=seconds,physical_seconds_per_gs=list(map(float,rates)),
        protocol=core.fp(plan),jobs=out,at=core.now().isoformat()))


def protect(root):
    path=root/'protected_before.json';records=core.read(path)['files'];changes={}
    for name,record in records.items():
        file=Path(name)
        if not file.is_file():changes[name]='missing'
        elif core.sha(file)!=record['sha256']:changes[name]='changed'
    result=dict(verified=not changes,checked=len(records),bytes=sum(v['bytes'] for v in records.values()),
                differences=changes,before_sha256=core.sha(path),at=core.now().isoformat())
    core.write(root/'protection_after.json',result)
    if changes:raise RuntimeError(f'Protected artifacts differ: {changes}')


def validate_pairs(root,plan):
    for seed in SEEDS:
        jobs=[plan['jobs'][f'{a}.{seed}'] for a in ARMS]
        completions=[core.read(root/j['relative']/'completion.json') for j in jobs]
        assert all(x['counts']['D']==2 and x['counts']['S']==x['counts']['T']==0 for x in completions)
        assert completions[0]['initialization']==completions[1]['initialization']==completions[2]['initialization']
        for task in jobs[0]['tasks']:
            records=[core.read(root/j['relative']/'compact'/f"{task['name']}.json") for j in jobs]
            assert len({z['physical_request_identity'] for z in records})==1
            assert all(z['updates']['S']==z['updates']['T']==0 for z in records)
    assert all((root/name).is_file() for name in plan['expected_outputs'])


def publish(root,plan):
    """Publish the designated handoff and compact artifacts on the research branch only."""
    def git(*args):return subprocess.check_output(['git',*args],text=True,stderr=subprocess.STDOUT).strip()
    if git('branch','--show-current')!=BRANCH or git('rev-parse','HEAD')!=plan['source_commit']:
        raise RuntimeError('Git branch or source head moved during the experiment; results preserved locally')
    if git('diff','--cached','--name-only'):raise RuntimeError('An existing Git index is staged; results preserved locally')
    files=[Path('research/EXP120/AI_RESEARCH_REVIEW.md')]
    files.extend(root/name for name in ('protocol.json','zero_gs.json','smoke_passed.json','protection_after.json','batch.json'))
    files.extend(p for p in root.glob('*.png') if p.is_file())
    files.extend(p for p in root.glob('*.json') if p.is_file() and p.name in ('lightweight_evidence.json','report_receipt.json','paired_differences.json','summary.json'))
    paths=[str(p.relative_to(Path.cwd())) if p.is_absolute() else str(p) for p in files]
    git('add','-f','--',*paths)
    git('commit','-m','EXP120: publish continuous holding training and paired validation results','--',*paths)
    commit=git('rev-parse','HEAD');git('push','origin',f'HEAD:refs/heads/{BRANCH}')
    core.write(root/'publication.json',dict(published=True,commit=commit,branch=BRANCH,source_commit=plan['source_commit'],at=core.now().isoformat()))


def run_batch(root,plan,*,resume=False,publish_results=False):
    from scripts.exp120_report import report

    proof=core.read(root/'smoke_passed.json')
    if not proof['passed'] or proof['protocol']!=core.fp(plan):raise ValueError('Run and pass EXP120 smoke before starting training')
    if resume:(root/'PAUSE_REQUESTED').unlink(missing_ok=True)
    seconds=proof['seconds']*max(0,plan['planned_gs']-proof['physical_gs'])/proof['physical_gs']
    now=core.now();eta=dict(low=(now+timedelta(seconds=seconds*.85)).isoformat(),high=(now+timedelta(seconds=seconds*2.5)).isoformat(),
                            basis='Measured 96 GS smoke throughput; training can vary with overload and I/O.')
    batch_status(root,'running',stage='initial',eta=eta,protocol=core.fp(plan),source_commit=plan['source_commit'])
    try:
        stages=(('initial',[f'initial.{s}' for s in SEEDS]),
                ('training_and_registered_evaluation',[f'{a}.{s}' for s in SEEDS for a in ARMS]),
                ('paired_sample_vs_mean',[f"probe.{p['name']}" for p in plan['probes']]))
        for stage,names in stages:
            batch_status(root,'running',stage=stage,eta=eta,protocol=core.fp(plan),source_commit=plan['source_commit'])
            if not group(root,plan,names):batch_status(root,'paused',stage=stage);return
        validate_pairs(root,plan)
        protect(root)
        batch_status(root,'complete',stage='report',physical_gs=plan['planned_gs'],source_commit=plan['source_commit'])
        report(root,Path('research/EXP120/AI_RESEARCH_REVIEW.md'))
    except Exception as exc:
        batch_status(root,'failed',error=repr(exc))
        protect(root)
        report(root,Path('research/EXP120/AI_RESEARCH_REVIEW.md'))
        raise
    if publish_results:
        try:publish(root,plan)
        except Exception as exc:
            core.write(root/'publication.json',dict(published=False,error=repr(exc),at=core.now().isoformat()))
            raise


def dispatch(root,args):
    if args.phase=='pause':
        core.write(root/'PAUSE_REQUESTED',dict(at=core.now().isoformat()));return 0
    with file_lock(root/'plan.lock'):
        plan=register(root)
    if args.phase=='prepare':return 0
    if args.phase=='worker':
        if args.job and args.job.startswith('probe.'):
            from scripts.exp120_probe import run_probe
            if (root/'PAUSE_REQUESTED').exists():return 75
            probe=next(x for x in plan['probes'] if x['name']==args.job.removeprefix('probe.'))
            run_probe(root,plan,probe);return 0
        return worker(root,plan,args.job)
    if args.phase=='report':
        from scripts.exp120_report import report
        report(root,Path('research/EXP120/AI_RESEARCH_REVIEW.md'));return 0
    with file_lock(root/'supervisor.lock'):
        if args.phase=='check':check(root,plan)
        elif args.phase=='smoke':smoke(root,plan)
        elif args.phase in ('train','resume'):run_batch(root,plan,resume=args.phase=='resume',publish_results=args.publish)
        else:raise ValueError('EXP120 evaluation is included once in the registered training batch')
    return 0
