"""Explicit bounded train/evaluate/resume jobs, isolated from EXP115 training.

This API is usable by the next registered experiment; EXP116 CLI still enforces
its own640-GS cap. It does not authorize any multi-scenario long training.
"""
from pathlib import Path
from . import environment as e
from .learning import Learners,Runner,load,save,m,SCHEMES,calibrate_timing_smoke,require_timing_scales

def frozen_exp115(path,scheme,protocol):
    assert scheme in ('adaptive','aggregate')
    path=Path(path);assert path.as_posix() in protocol['protected_models']
    assert e.sha(path)==protocol['protected_models'][path.as_posix()]
    import torch
    z=torch.load(path,map_location='cpu',weights_only=False)
    p=e.read('runs/results/EXP115/protocol.json');assert z['identity']==e.fp(p)
    arm=SCHEMES[scheme]['organization'];assert z['arm']==arm
    L=m.Learners(z['seed'],z['state'].get('t',{}).get('meta',{}).get('scales'),arm=arm)
    L.restore(z['state']);assert m.digest(L.state())==m.digest(z['state'])
    if hasattr(L,'t'):
        scales=require_timing_scales(L)
        if scales['source_steps']!=5040 or scales!=e.read(path.parent.parent/'sealed_scales.json'):
            raise ValueError('EXP115 checkpoint C0/P0 differs from its seed-specific formal calibration seal')
    L.scheme=scheme;return L

def execute(protocol,manifest,resume=False):
    plan=e.read(manifest)
    assert plan['mode'] in ('fixed_model_generalization','independent_training')
    assert plan['scheme'] in SCHEMES and plan['scenario'] in e.levels()
    assert plan['level'] in e.levels()[plan['scenario']]['levels']
    assert all(j['kind'] in ('DS','T','evaluation') for j in plan['jobs'])
    root=(e.ROOT/'jobs'/plan['id']).resolve();assert root.is_relative_to((e.ROOT/'jobs').resolve())
    root.mkdir(parents=True,exist_ok=True);registration=root/'registration.json'
    if registration.exists():assert e.read(registration)==plan
    else:e.write(registration,plan)
    assert sum(j['case']['slots'] for j in plan['jobs'])<=640,'Long training needs next-round registration and authorization'
    runner=Runner(protocol,root);last=root/'models/last.pt'
    if last.exists():
        L,meta=load(last,runner.identity);done=meta.get('done',[])
    else:
        if plan['mode']=='fixed_model_generalization':
            assert all(j['kind']=='evaluation' for j in plan['jobs'])
            if plan.get('exp115_checkpoint'):
                L=frozen_exp115(plan['exp115_checkpoint'],plan['scheme'],protocol)
            else:L,_=load(Path(plan['checkpoint']),runner.identity)
        else:
            assert not plan.get('checkpoint') and not plan.get('exp115_checkpoint'),'Independent training starts randomly'
            L=Learners(plan['scheme'],plan['seed'])
        done=[]
    assert L.scheme==plan['scheme']
    transaction=root/'transaction.json';state=e.read(transaction) if transaction.exists() else {}
    pause=e.ROOT/'PAUSE_REQUESTED'
    if resume and pause.exists():
        e.write(root/'pause_history.json',e.read(pause));pause.unlink()
    for job in plan['jobs']:
        name=job['name']
        if name in done:continue
        kind=job['kind'];train=kind!='evaluation'
        assert plan['mode']=='independent_training' or not train
        long=L.scheme=='static' or kind=='T' or (not train and hasattr(L,'t'))
        pending=state.get('name')==name and not state.get('committed')
        # Never silently repeat a lost physical prefix. Only actual full queue
        # snapshots can be resumed; an interrupted8-step DS episode needs audit.
        if pending:assert resume and long and (root/f'states/{name}.pkl').exists()
        if kind=='T':
            if not hasattr(L,'t'):
                raise ValueError('T job requires a scheme with a timing learner')
            source=job.get('calibration_job')
            if L.t.scales.get('unsealed') and source is not None:
                if source not in done or not any(j['name']==source and j['kind']=='DS' for j in plan['jobs']):
                    raise ValueError('T calibration_job must name a completed DS job in this manifest')
                calibrate_timing_smoke(L,root/f'episodes/{source}.json',runner.identity)
            require_timing_scales(L)
        e.write(transaction,dict(name=name,committed=False,attempted=e.read(e.ROOT/'budget.json')['attempted']))
        if not train:
            z=runner.evaluate(L,job['case'],name,plan['scenario'],plan['level'],resume=pending)
            L=runner.resumed
            if z.get('paused'):return
        elif long:
            z=runner.continuous(L,job['case'],name,family=plan['scenario'],level=plan['level'],resume=pending)
            L=runner.resumed
            if z.get('paused'):return
        else:z=runner.ds(L,job['case'],name,train,plan['scenario'],plan['level'])
        done.append(name);save(L,last,runner.identity,done=done)
        e.write(transaction,dict(name=name,committed=True))
        if job.get('fixed_validation'):
            score=z['metrics']['reward_sum'];best=root/'best_receipt.json'
            if not best.exists() or score>=e.read(best)['score']:
                save(L,root/'models/best.pt',runner.identity,validation=name)
                e.write(best,dict(score=score,validation=name))
    e.write(root/'completion.json',dict(done=done,counts=L.counts(),mode=plan['mode'],at=m.now().isoformat()))


COADAPT_ROOT = Path('runs/results/EXP116_COADAPT')
COADAPT_BRANCH = 'research/exp116-coadapt'
HISTORICAL_ROOT = Path('runs/results/EXP115/multi/seed20261113')
HISTORICAL_LAST = HISTORICAL_ROOT/'models/last.pt'
HISTORICAL_SHA = '657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad'


def coadapt_audit():
    import math
    import subprocess
    import numpy as np
    from edge_joint import adaptive_training as at
    from edge_joint.versioned_timing import VersionedTransition
    from .learning import PlannedTiming, SReplay

    p = e.read('runs/results/EXP115/protocol.json')
    saved_path = HISTORICAL_ROOT/'states/current.pkl'
    saved = m.old112.physical.load_state(saved_path,p)
    actor,world,sim = saved['L'],saved['e'],saved['sim']
    assert saved['next_period']==169 and sim.now==4040
    scale = e.read(HISTORICAL_ROOT/'sealed_scales.json')
    assert actor.t.scales == scale
    before = e.fp(sim.snapshot())
    env_layout = world.old.copy()
    world.old = sim.deployment.copy()
    import torch
    with torch.no_grad():
        mean = actor.d(world).numpy()
    key = saved['case']['decoder']
    draw = mean + actor.cfg.sigma*np.random.default_rng(key).normal(size=mean.shape)
    a,b = (at.decode_placement(actor.cfg,world,z,key).matrix for z in (mean,draw))
    world.old = env_layout
    assert e.fp(sim.snapshot()) == before
    native = e.read(HISTORICAL_ROOT/'episodes/DS.base.000.json')
    rows = native['rows']
    assert len(rows)==8 and native['true_terminal'] and not native['bootstrap_used']
    targets = at.credit_targets(rows,actor.cfg.gamma)
    assert all(math.isclose(float(x),r['d_credit']['discounted_return'],abs_tol=1e-5) for x,r in zip(targets,rows,strict=True))
    assert native['updates']['D']==1 and native['updates']['S']==64
    assert all(r['s_boundary']['optimizer_steps']==8 for r in rows)
    long = e.read(HISTORICAL_ROOT/'episodes/T.base.0.json')
    steps = long['rows']
    raw = long['raw_components']
    decisions = {}
    for tr,r in zip(raw,steps[1:],strict=True):
        j=r['period']; keep=tr['action']==0
        assert tr['period']==j and tr['terminated']==(j==168)
        assert r['active_matrix']==(r['old_matrix'] if keep else r['candidate_matrix'])
        released = [steps[j-2]] + ([r] if j==168 else [])
        assert all(q['score_deadline']<=tr['credit_available_micro'] for q in released)
        assert r['released_cohorts']==[q['period'] for q in released]
        assert math.isclose(tr['released_P'],sum(sum(q['penalized_delays']) for q in released),abs_tol=1e-8)
        assert math.isclose(tr['cost'],r['holding_cost']+r['switch_cost'],abs_tol=1e-10)
        if j < 168:
            assert tr['next_obs']==raw[j-1]['obs']
        label='KEEP' if keep else 'REDEPLOY'
        if label not in decisions and r['candidate_matrix']!=r['old_matrix']:
            decisions[label]=dict(period=j,active=r['active_matrix'],candidate=r['candidate_matrix'],
                                  cost=tr['cost'],released_P=tr['released_P'],D_policy_gradient_samples=0)
    assert set(decisions)=={'KEEP','REDEPLOY'}
    assert all(r['s_updates_at_decision']==steps[0]['s_updates_at_decision'] for r in steps)
    assert math.isclose(sum(r['reward_raw'] for r in steps),
                        -sum(r['delay_cost']+r['holding_cost']+r['switch_cost'] for r in steps),abs_tol=1e-8)
    t = PlannedTiming(101,102,103,'B',scale,sampling_mode='current_version')
    desc = actor.t.versions[raw[0]['ds_version']]
    v = t.bind(desc)
    assert v==raw[0]['ds_version']
    t.add([VersionedTransition(**tr) for tr in raw[:71]])
    timing_update = t.update()
    assert set(timing_update['sampled_versions'])=={v}
    scheduler=actor.s
    update=at.PeriodUpdates(actor.cfg,scheduler,SReplay(actor.sreplay.capacity,actor.sreplay.max_age),19001)
    clock=max(tr.collection_step for tr in actor.sreplay.data)
    stored=[tr for tr in actor.sreplay.data if tr.collection_step<=clock-7]
    assert len(stored)>=actor.cfg.s_batch
    # Use exact saved stage samples, including next-state masks, to exercise native DDQN.
    update.replay.add(stored)
    per_gs=[]
    for k in range(clock-7,clock+1):
        per_gs.append(update.advance([],k)['optimizer_steps'])
    assert per_gs==[8]*8
    fresh = t.bind(dict(desc,S_online=actor.hashes()['S_online']))
    assert fresh!=v and not t.eligible() and len(t.replay)==71
    out=dict(physical_GS=0,source=subprocess.check_output(['git','rev-parse',COADAPT_BRANCH],text=True).strip(),
             historical_checkpoint=e.sha(saved_path), before_snapshot=before,
             native_credit=targets.tolist(), native_S_per_GS=per_gs, D_native_updates_recorded=1,
             decisions=decisions,old_t_version=v,actual_sampled_T_grad=timing_update['gradient'],
             new_t_version=fresh,old_samples_after_refresh=len(t.replay),eligible_after_refresh=0,
             deterministic_vs_sample_changed_bits=int(np.count_nonzero(a!=b)),
             controlled_T_transitions=167, separate_terminal_windows=[8,168])
    e.write(COADAPT_ROOT/'zero.json',out)
    print('Verified real saved state, two executed actions, and versioned learning; 0 GS.',flush=True)


def register_coadapt():
    import subprocess
    original=e.read('runs/results/EXP115/protocol.json')
    source=subprocess.check_output(['git','rev-parse',COADAPT_BRANCH],text=True).strip()
    subprocess.run(['git','diff','--exit-code',source,'--','configs','edge_d','edge_joint','edge_s','comparison','scripts'],check=True)
    check=e.read(COADAPT_ROOT/'zero.json')
    assert check['physical_GS']==0 and check['source']==source
    assert not (COADAPT_ROOT/'protocol.json').exists()
    assert e.sha(HISTORICAL_LAST)==HISTORICAL_SHA
    specs={'warm':e.case('train',116901,8), 'T':e.case('train',116902,168),
           'native':e.case('train',116903,8), 'sync':e.case('train',116904,168),
           'eval':e.case('verification',116905,8)}
    p=dict(experiment='EXP116_COADAPT',source=source,registered=m.now().isoformat(), init_seed=20261113,
        candidate=original['candidate'],execution_identity=original['DS_execution_identity'],cases=specs,
        physical_limit=242,pieces={'native_warm':8,'T':168,'native_candidate':8,'native_control':8,'sync_prefix':2,
                                   'independent_evaluations':24,'fixed_D_evaluations':24},
        scale_source=e.sha(HISTORICAL_ROOT/'sealed_scales.json'),zero_source=e.sha(COADAPT_ROOT/'zero.json'),
        protected_models={HISTORICAL_LAST.as_posix():HISTORICAL_SHA},
        inputs={p:e.sha(p) for p in ('runs/results/EXP115/protocol.json','runs/results/EXP114/resource_tables.json',
                                     'research/EXP116_COADAPT/PROTOCOL.md')})
    assert sum(p['pieces'].values())==p['physical_limit']
    e.write(COADAPT_ROOT/'protocol.json',p)
    print('Registered',source,p['physical_limit'],'GS',flush=True)


def run_coadapt():
    import gzip
    import json
    import subprocess
    from copy import deepcopy
    from functools import partial
    from unittest.mock import patch
    from edge_joint.adaptive_storage import run_lock
    from scripts.exp112_training_safety import persistent_failure
    from .learning import CoadaptScheduling, SReplay, scheduling_sample, publish, timing

    p=e.read(COADAPT_ROOT/'protocol.json')
    subprocess.run(['git','diff','--exit-code',p['source'],'--','configs','edge_d','edge_joint','edge_s','comparison','scripts'],check=True)
    assert all(e.sha(path)==digest for path,digest in p['inputs'].items())
    assert e.sha(COADAPT_ROOT/'zero.json')==p['zero_source']
    scale=e.read(HISTORICAL_ROOT/'sealed_scales.json')
    assert e.sha(HISTORICAL_ROOT/'sealed_scales.json')==p['scale_source'] and e.sha(HISTORICAL_LAST)==HISTORICAL_SHA
    seed=p['init_seed']; cases=p['cases']; root=COADAPT_ROOT
    report={}

    def new():
        learner=m.Learners(seed,scale,arm='multi')
        learner.scheme='adaptive'
        return learner

    def record(name, learner, exercise):
        """Observe real samples/gradients without replacing the original S update."""
        dest=root/f'{name}.S.jsonl.gz'
        with gzip.open(dest,'xt',encoding='utf8') as log:
            def emit(kind,data):
                log.write(json.dumps(dict(kind=kind,**data),separators=(',',':'),allow_nan=False)+'\n')
            original=learner.s.update
            def update(batch,*args,**kwargs):
                status=original(batch,*args,**kwargs)
                emit('S_optimizer',dict(update=learner.s.updates,values=status,
                                        samples=[scheduling_sample(t) for t in batch]))
                return status
            with patch.object(learner.s,'update',update):
                return exercise(emit)

    def native(name,learner,case):
        runner=Runner(p,root/name)
        class NativeEngine(m.Engine):
            def charge(self,plan,run,period,start,tail=0,**extra):
                runner.charge(run,period,start,tail=tail,**extra)
        def exercise(emit):
            with (patch.object(m,'ROOT',root), patch.object(m,'WORKER_ROOT',None), patch.object(m,'ARM','multi'),
                  patch.object(m,'world',e.world),
                  patch.object(m.old112,'ROOT',root), patch.object(m.c.legacy,'ROOT',root),
                  patch.object(m.io,'LOG',root/'io_events.jsonl')):
                engine=NativeEngine(root/name,p)
                return engine.ds_episode(learner,case,name,engineering=True)
        z=record(name,learner,exercise)
        assert z['true_terminal'] and not z['bootstrap_used'] and len(z['rows'])==8
        assert z['updates']=={'D':1,'baseline':1,'S':64,'T':0}
        assert all(r['s_boundary']['optimizer_steps']==8 for r in z['rows'])
        report[name]={k:z[k] for k in ('metrics','updates','before','after','external_step_hashes')}
        return z

    def guard(rows):
        reason=persistent_failure(rows)
        if reason:
            raise RuntimeError('Original EXP115 safety stop: '+reason)

    def t_episode(name,learner,case,replay,clock,stop=None):
        actor=deepcopy(learner)
        before=actor.hashes()
        s_before=learner.s.updates; t_before=actor.t.updates; d_before=learner.d_updates
        runner=Runner(p,root/name)
        original=timing.step
        def exercise(emit):
            side=CoadaptScheduling(learner,replay,clock,case['index'],emit)
            with patch.object(timing,'step',partial(side.observe_step,original)):
                result=runner.continuous(actor,case,name,stop_after=stop,
                                          checkpoint_extra=side.checkpoint,settled_guard=guard)
            return result,side
        z,side=record(name,learner,exercise)
        assert learner.d_updates==d_before and actor.hashes()['D']==learner.hashes()['D']==before['D']
        assert actor.hashes()['S_online']==before['S_online'] and learner.hashes()['S_online']!=before['S_online']
        assert learner.s.updates-s_before==8*(stop or 168)
        samples=[t for t in actor.t.replay.data if t.world==case['id']]
        assert len(samples)==(stop or 168)-1 and all(t.ds_version==actor.t.current_version for t in samples)
        assert all(x.next_obs==y.obs for x,y in zip(samples,samples[1:]))
        assert any(t.terminated for t in samples)==(stop is None)
        assert len(actor.t.eligible())==len(samples), 'Stale D/S versions must be ineligible'
        assert actor.t.updates-t_before==(208 if stop is None else 0)
        report[name]=dict(start=before,working_S_after=learner.hashes()['S_online'],version=actor.t.current_version,
                          S_updates=learner.s.updates-s_before,T_updates=actor.t.updates-t_before,D_updates=0,
                          stage_experiences=side.recorded,new_replay=len(samples),all_replay=len(actor.t.replay),
                          complete=z.get('complete_episode',False),metrics=z.get('metrics'),
                          timing=z.get('timing_decisions'),version_contract=actor.t.versions[actor.t.current_version],
                          raw_T_first=asdict(samples[0]))
        learner.t=actor.t
        return side

    def evaluation(name,learner,fixed=False):
        runner=Runner(p,root/name)
        z=runner.ds(learner,cases['eval'],name,train=False) if fixed else runner.evaluate(learner,cases['eval'],name)
        report[name]={k:z[k] for k in ('metrics','before','after','external_step_hashes')}
        assert z['before']==z['after'] and not any(z['updates'].values())

    from dataclasses import asdict
    with run_lock(root):
        assert not (root/'budget.json').exists(),'Physical attempt already exists; no automatic replay'
        e.write(root/'budget.json',dict(attempted=0,completed=0))
        learner=new()
        assert not len(learner.sreplay) and not len(learner.t.replay)
        assert all(not o.state for o in (learner.dopt,learner.gopt,learner.s.optimizer,learner.t.optimizer))
        report['random_initialization']=learner.hashes()
        native('warm',learner,cases['warm'])
        control=deepcopy(learner)
        replay=SReplay(learner.sreplay.capacity,learner.sreplay.max_age)
        side=t_episode('timing',learner,cases['T'],replay,0)
        control.t=deepcopy(learner.t)   # The S gradients never enter acting D/S or T.
        assert control.hashes()['S_online']==report['timing']['start']['S_online']
        a=native('native_control',control,cases['native'])
        b=native('native_candidate',learner,cases['native'])
        assert a['external_step_hashes']==b['external_step_hashes'] and a['before']['D']==b['before']['D']
        report['feedback']=dict(native_D_same_at_open=a['before']['D']==b['before']['D'],
            native_S_differs_at_open=a['before']['S_online']!=b['before']['S_online'],
            D_credit_changed=any(x['d_credit']['discounted_return']!=y['d_credit']['discounted_return']
                                 for x,y in zip(a['rows'],b['rows'],strict=True)),
            D_weights_differ=a['after']['D']!=b['after']['D'])
        for label,L in [('candidate',learner),('control',control)]:
            publish(root/f'{label}.checkpoint.pt',dict(source=p['source'],state=L.state()))
        probe=deepcopy(learner)
        t_episode('sync',probe,cases['sync'],replay,side.clock,stop=2)
        assert report['sync']['version']!=report['timing']['version']
        assert report['sync']['start']['D']==b['after']['D'] and report['sync']['start']['S_online']==b['after']['S_online']
        assert report['sync']['raw_T_first']['credit_available_micro']==48
        baseline=frozen_exp115(HISTORICAL_LAST,'adaptive',p)
        for label,L in [('formal',baseline),('control',control),('candidate',learner)]:
            evaluation('eval.'+label,L)
            standalone=deepcopy(L)
            standalone.s=deepcopy(control.s)
            evaluation('D_only.'+label,standalone,fixed=True)
        assert len({tuple(report[k]['external_step_hashes']) for k in report if k.startswith(('eval.','D_only.'))})==1
        assert len({report[k]['before']['S_online'] for k in report if k.startswith('D_only.')})==1
        budget=e.read(root/'budget.json')
        assert budget==dict(attempted=p['physical_limit'],completed=p['physical_limit'])
        assert e.sha(HISTORICAL_LAST)==HISTORICAL_SHA
        e.write(root/'summary.json',dict(source=p['source'],budget=budget,results=report))


VERIFY_ROOT = Path('runs/results/EXP116_COADAPT_VERIFY')
VERIFY_BRANCH = 'research/exp116-coadapt-verify'


def register_coadapt_verify():
    import subprocess

    source=subprocess.check_output(['git','rev-parse',VERIFY_BRANCH],text=True).strip()
    old=e.read(COADAPT_ROOT/'protocol.json')
    jobs={'warm':dict(kind='native',case=old['cases']['warm'])}
    for i in (1,2):
        case_t=old['cases']['T'] if i==1 else e.case('train',116910,168)
        case_ds=old['cases']['native'] if i==1 else e.case('train',116911,8)
        for arm in ('timing','native'):
            origin='warm' if i==1 else f'ds.{arm}.{i-1}'
            prior_aux=None if i==1 else (f't.{arm}.{i-1}' if arm=='timing' else f'donor.{i-1}')
            jobs[f't.{arm}.{i}']=dict(kind='timing',case=case_t,origin=origin,train_s=arm=='timing',
                                     prior_aux=prior_aux if arm=='timing' else None)
            jobs[f'ds.{arm}.{i}']=dict(kind='native',case=case_ds,origin=f't.{arm}.{i}',
                                      donor=f'donor.{i}' if arm=='native' else None)
        jobs[f'donor.{i}']=dict(kind='donor',case=case_t,origin='warm' if i==1 else f'ds.native.{i-1}',
                                prior_aux=None if i==1 else f'donor.{i-1}')
    held=e.case('verification',116912,168)
    for arm in ('timing','native'):
        jobs[f'eval.{arm}']=dict(kind='evaluation',case=held,origin=f'ds.{arm}.2')
        jobs[f'fixed.{arm}']=dict(kind='evaluation',case=held,origin=f'ds.{arm}.2',fixed_s='ds.native.2')
    jobs['fixed.warm']=dict(kind='evaluation',case=held,origin='warm',fixed_s='ds.native.2',requires='ds.timing.2')
    assert sum(job['case']['slots'] for job in jobs.values())==1888
    subprocess.run(['git','diff','--exit-code',source,'--','configs','edge_d','edge_joint','edge_s','comparison','scripts'],check=True)
    VERIFY_ROOT.mkdir(parents=True,exist_ok=True)
    assert not (VERIFY_ROOT/'protocol.json').exists()
    paths=('research/EXP116_COADAPT_VERIFY/PROTOCOL.md','runs/results/EXP115/protocol.json',
           'runs/results/EXP114/resource_tables.json',(HISTORICAL_ROOT/'sealed_scales.json').as_posix(),
           (COADAPT_ROOT/'ledger.audit.json').as_posix())
    e.write(VERIFY_ROOT/'protocol.json',dict(source=source,init_seed=old['init_seed'],candidate=old['candidate'],
        execution_identity=old['execution_identity'],jobs=jobs,physical_limit=1888,
        registered=m.now().isoformat(),dependencies={path:e.sha(path) for path in paths}))
    print('Registered',source,1888,'GS',flush=True)


def recover_coadapt_verify():
    import subprocess

    plan=e.read(VERIFY_ROOT/'protocol.json')
    execution=e.read(VERIFY_ROOT/'execution.json')
    failed={'ds.native.1','ds.timing.1'}
    assert set(execution['failed'])==failed
    attempts={name:e.read(VERIFY_ROOT/name/'budget.json') for name in failed}
    assert all(b==dict(attempted=1,completed=1) for b in attempts.values())
    assert all('Object of type int64 is not JSON serializable' in
               (VERIFY_ROOT/name/'console.log').read_text(encoding='utf-8') for name in failed)
    source=subprocess.check_output(['git','rev-parse',VERIFY_BRANCH],text=True).strip()
    assert source!=plan['source']
    subprocess.run(['git','diff','--exit-code',source,'--','configs','edge_d','edge_joint','edge_s','comparison','scripts'],check=True)
    amend=VERIFY_ROOT/'protocol.recovery.json'
    assert not amend.exists()
    preserved={name:plan['source'] for name in execution['completed']}
    plan.update(source=source,preserved_sources=preserved,rerun={name:name+'.r2' for name in sorted(failed)},
                failed_attempts=attempts,total_attempt_limit=1890,recovery_registered=m.now().isoformat())
    path='research/EXP116_COADAPT_VERIFY/RECOVERY.md'
    plan['dependencies'][path]=e.sha(path)
    e.write(amend,plan)
    print('Registered engineering recovery; 1888 scheduled GS plus two preserved failed attempts.',flush=True)


def run_coadapt_verify(name, *, evaluation_plan=None):
    import gzip
    import json
    import subprocess
    from copy import deepcopy
    from dataclasses import replace
    from functools import partial
    from unittest.mock import patch

    import torch
    from edge_joint.adaptive_storage import run_lock
    from scripts.exp112_training_safety import persistent_failure
    from .learning import CoadaptScheduling, SReplay, at, publish, replay_snapshot, restore_replay, timing

    recovery=VERIFY_ROOT/'protocol.recovery.json'
    plan=e.read(evaluation_plan or (recovery if recovery.exists() else VERIFY_ROOT/'protocol.json'))
    subprocess.run(['git','diff','--exit-code',plan['source'],'--','configs','edge_d','edge_joint','edge_s','comparison','scripts'],check=True)
    assert all(e.sha(f)==sha for f,sha in plan['dependencies'].items())
    job=plan['jobs'][name]; case=job['case']; kind=job['kind']
    if evaluation_plan is not None:
        assert kind=='evaluation' and case['slots']==168
    def location(label):return VERIFY_ROOT/plan.get('rerun',{}).get(label,label)

    root=e.ROOT=location(name)
    p=dict(plan,physical_limit=case['slots'])

    def prior(label):
        other=location(label)
        assert (other/'receipt.json').is_file(), f'Incomplete prerequisite: {label}'
        saved=torch.load(other/'learner.pt',map_location='cpu',weights_only=False)
        assert saved['source']==plan.get('preserved_sources',{}).get(label,plan['source']) and saved['name']==label
        return saved

    def learner(label=None):
        result=m.Learners(plan['init_seed'],e.read(HISTORICAL_ROOT/'sealed_scales.json'),arm='multi')
        result.scheme='adaptive'
        if label:
            result.restore(prior(label)['state'])
        else:
            assert not len(result.sreplay) and not len(result.t.replay)
        return result

    def guard(rows):
        reason=persistent_failure(rows)
        if reason:
            raise RuntimeError('Original EXP115 safety stop: '+reason)

    def flow(rows):
        return [[[a[0],a[1],a[2],a[3]-r['start']] for a in r['arriving_users']] for r in rows]

    def prior_replay(L):
        replay=SReplay(L.sreplay.capacity,L.sreplay.max_age)
        if job.get('prior_aux'):
            saved=prior(job['prior_aux'])['aux']
            restore_replay(replay,saved['replay'])
            return replay,saved['clock']
        return replay,0

    with run_lock(root):
        if (root/'receipt.json').exists():return
        assert not (root/'budget.json').exists(),'Physical attempts already recorded; audit before recovery'
        L=learner(job.get('origin'))
        if job.get('requires'):prior(job['requires'])
        if job.get('donor'):
            # This independently trained S has not affected the current T actor.
            donor=prior(job['donor'])['state']
            assert donor['hashes']['D']==L.hashes()['D']
            L.s.load_state_dict(donor['s'])
        if job.get('fixed_s'):
            L.s.load_state_dict(prior(job['fixed_s'])['state']['s'])
        base=L.counts(); before=L.hashes()
        runner=Runner(p,root)
        e.write(root/'budget.json',dict(attempted=0,completed=0))
        extra={}; aux=None
        with gzip.open(root/'S.samples.jsonl.gz','xt',encoding='utf8') as log:
            def emit(kind,data):
                log.write(json.dumps(dict(kind=kind,**data),separators=(',',':'),allow_nan=False)+'\n')
            original_update=L.s.update
            def update(batch,*args,**kwargs):
                assert len(batch)==L.cfg.s_batch
                status=original_update(batch,*args,**kwargs)
                emit('gradient',dict(index=L.s.updates,grad=status,sample_count=len(batch),
                    sources=[(int(t.collection_step),int(t.request_id),int(t.stage_index),int(t.version)) for t in batch]))
                return status
            if kind=='native':
                class NativeEngine(m.Engine):
                    def charge(self,plan,run,period,start,tail=0,**kwargs):
                        runner.charge(run,period,start,tail=tail,**kwargs)
                with (patch.object(m,'ROOT',root),patch.object(m,'WORKER_ROOT',None),patch.object(m,'ARM','multi'),
                      patch.object(m,'world',e.world),patch.object(m.old112,'ROOT',root),
                      patch.object(m.c.legacy,'ROOT',root),patch.object(m.io,'LOG',root/'io_events.jsonl'),
                      patch.object(L.s,'update',update)):
                    z=NativeEngine(root,p).ds_episode(L,case,name,engineering=True)
                assert z['true_terminal'] and not z['bootstrap_used']
                assert [r['s_boundary']['optimizer_steps'] for r in z['rows']]==[8]*8
            elif kind=='timing':
                actor=deepcopy(L)
                assert actor.hashes()==before
                if job['train_s']:
                    replay,clock=prior_replay(L)
                    side=CoadaptScheduling(L,replay,clock,case['index'],emit)
                    with (patch.object(timing,'step',partial(side.observe_step,timing.step)),
                          patch.object(L.s,'update',update)):
                        z=runner.continuous(actor,case,name,checkpoint_extra=side.checkpoint,settled_guard=guard)
                    aux=dict(replay=replay_snapshot(replay),clock=side.clock)
                    assert [r['coadapt_S']['optimizer_steps'] for r in z['rows']]==[8]*168
                    extra['admitted_transitions']=side.recorded
                else:
                    z=runner.continuous(actor,case,name,settled_guard=guard)
                assert z['complete_episode'] and actor.hashes()['D']==before['D'] and actor.hashes()['S_online']==before['S_online']
                L.t=actor.t
                samples=[L.t.replay.data[i] for i in L.t.eligible()]
                assert len(samples)==167 and all(t.world==case['id'] for t in samples)
                assert all(x.next_obs==y.obs and not x.terminated for x,y in zip(samples,samples[1:])) and samples[-1].terminated
                updates=[json.loads(line) for line in (root/f'updates/{name}.jsonl').read_text(encoding='utf-8').splitlines()]
                assert len(updates)==208 and all(set(x['sampled_versions'])=={L.t.current_version} for x in updates)
                extra.update(version=L.t.current_version,first_T_update=updates[0]['period'],eligible=len(samples),
                             all_replay=len(L.t.replay),timing=z['timing_decisions'],T_initial=before['T'],
                             greedy_KEEP=sum(r['q_centered'][0]>=r['q_centered'][1] for r in z['rows'][1:]))
            elif kind=='donor':
                actor=deepcopy(L)
                replay,clock=prior_replay(L)
                rows=[]
                cfg=replace(actor.cfg,periods=8,macro_mode='redeploy')
                decode=at.decode_placement

                class CountPeriods(at.PeriodUpdates):
                    def advance(self,transitions,gs):
                        emit('experience',dict(gs=gs,count=len(transitions)-self.cursor))
                        return super().advance(transitions,gs)

                up=CountPeriods(cfg,L.s,replay,case['index'])
                def decode_at_fixed_key(cfg,world,latent,key,**kw):
                    return decode(cfg,world,latent,case['decoder'],**kw)

                with patch.object(at,'decode_placement',decode_at_fixed_key),patch.object(L.s,'update',update):
                    for offset in range(0,168,8):
                        world=e.world(dict(case,demand_offset=offset),p['candidate'])
                        up.cursor=0
                        physical=[]
                        def boundary(env,sim,period,phase):
                            if phase=='end':physical.append(sim)
                            if phase=='start' or period<8:
                                runner.charge(name,offset+period,phase=='start',tail=8 if period==8 else 0)
                        r,_,_=at.episode(cfg,world,actor.d,actor.s,actor.gate,case['scene'],case['split'],(clock+offset)//8+1,
                            control=at.RolloutControl(environment_seed=case['population'],sample_d=False,epsilon=0.),
                            period_updates=up,boundary=boundary,simulator_factory=m.c.r.ForkableMeasuredSimulator,profile=True)
                        assert physical[-1].now==200 and [x['s_boundary']['optimizer_steps'] for x in r]==[8]*8
                        runner.charge(name,offset+8,False,tail=8)
                        rows.extend(dict(x,parent_period=offset+x['period']) for x in r)
                        with gzip.open(root/f'donor.{offset//8+1:02d}.json.gz','wt',encoding='utf-8') as file:
                            json.dump(r,file,allow_nan=False,separators=(',',':'))
                assert L.hashes()['D']==before['D'] and L.hashes()['T']==before['T']
                aux=dict(replay=replay_snapshot(replay),clock=clock+168)
                extra['admitted_transitions']=sum(r['s_boundary']['completed_transitions'] for r in rows)
                z=dict(rows=rows,metrics=None)
            else:
                z=runner.ds(L,case,name,train=False) if job.get('fixed_s') else runner.evaluate(L,case,name)
                assert z['before']==z['after'] and not any(z['updates'].values())

        updates={k:L.counts()[k]-base[k] for k in ('D','baseline','S','T')}
        expected={'native':(1,1,64,0),'timing':(0,0,1344 if job.get('train_s') else 0,208),
                  'donor':(0,0,1344,0),'evaluation':(0,0,0,0)}
        assert tuple(updates.values())==expected[kind],updates
        budget=e.read(root/'budget.json')
        assert budget==dict(attempted=case['slots'],completed=case['slots']),budget
        with gzip.open(root/'requests.json.gz','wt',encoding='utf8') as file:
            json.dump(flow(z['rows']),file,separators=(',',':'))
        if kind!='evaluation':
            publish(root/'learner.pt',dict(source=p['source'],name=name,state=L.state(),aux=aux))
        e.write(root/'receipt.json',dict(name=name,source=p['source'],kind=kind,budget=budget,before=before,after=L.hashes(),
                                        updates=updates,metrics=z['metrics'],**extra))
        print(name,'completed',updates,flush=True)
