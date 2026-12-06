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


JOINT_ROOT = Path('runs/results/EXP116_JOINT/r2')
JOINT_BRANCH = 'research/exp116-joint-credit'
HISTORICAL_CHECKPOINT = 'runs/results/EXP115/multi/seed20261113/models/last.pt'
HISTORICAL_HASH = '657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad'


def register_joint():
    import math
    import subprocess
    from .learning import placement_credit, settled_utility

    assert not (JOINT_ROOT/'protocol.json').exists(), 'Joint study is already registered'
    # Check both cutoffs and the previous-cohort release at a real tail.
    rows = [dict(period=k, holding_cost=1., switch_cost=0., delay_cost=float(k)) for k in range(1, 10)]
    utilities = [settled_utility(rows[:k], k == 9)[0] for k in range(1, 10)]
    assert sum(utilities) == -54. and placement_credit(utilities, 'A')[0] == (8, -36.)
    assert placement_credit(utilities, 'B')[0] == (9, -54.)
    original = e.read('runs/results/EXP115/protocol.json')
    hist_case = next(c for c in original['cases'] if c['id'] == 'EXP115.20261113.test.2')
    train = e.case('train', 116001, 168)
    test = e.case('verification', 116002, 168)
    reserve = e.case('train', 116003, 168)
    short = dict(test, slots=8, id=test['id']+'.prefix8')
    seeds = {name: e.key('EXP116_JOINT', name) for name in ('S_exploration', 'S_replay', 'T_exploration', 'T_replay', 'D_sampling', 'D_diagnostic')}
    jobs = {}
    for policy in ('2h', 'adaptive'):
        jobs['p0.'+policy] = dict(case=hist_case, stage='P0', policy=policy)
    for seed in (20261113, 20261117):
        jobs[f'initial.{seed}'] = dict(case=test, stage='P2', seed=seed, policy='adaptive')
        for arm in ('A', 'B'):
            name = f'train.{seed}.{arm}'
            jobs[name] = dict(case=train, stage='P1' if (seed,arm)==(20261113,'A') else 'P2', seed=seed, arm=arm)
            for policy in ('adaptive', '2h'):
                jobs[f'test.{seed}.{arm}.{policy}'] = dict(case=test, stage='P2', seed=seed, policy=policy, learned=name)
            for kind in ('mean', 'sample'):
                jobs[f'diagnostic.{seed}.{arm}.{kind}'] = dict(case=short, stage='P3', seed=seed, policy='adaptive',
                                                               learned=name, sample=kind=='sample')
    paths = ['comparison/scenarios/'+f for f in ('jobs.py','learning.py','environment.py','report.py','levels.json')]
    paths += ['scripts/exp116_compare.py', 'research/EXP116_JOINT/PROTOCOL.md',
              'runs/results/EXP115/protocol.json','runs/results/EXP114/resource_tables.json']
    source = subprocess.check_output(['git','rev-parse',JOINT_BRANCH],text=True).strip()
    # Existing checkout can carry archived files. The executable scope must equal the sealed branch.
    subprocess.run(['git','diff','--exit-code',source,'--','configs','edge_d','edge_s','edge_joint','comparison','scripts'],
                   check=True,capture_output=True)
    protocol_doc = 'research/EXP116_JOINT/PROTOCOL.md'
    assert subprocess.check_output(['git','show',f'{source}:{protocol_doc}']) == Path(protocol_doc).read_bytes()
    plan = dict(experiment='EXP116_JOINT', source=source, registered_at=m.now().isoformat(),
        candidate=original['candidate'], entropy=seeds, reserve_train=reserve, jobs=jobs,
        dependencies={f:e.sha(f) for f in paths}, protected_models={HISTORICAL_CHECKPOINT:HISTORICAL_HASH},
        physical_limit=sum(job['case']['slots'] for job in jobs.values()), previous_failed_GS=2,
        objective=dict(gamma=1., system='-10*period_mean_penalized_e2e-holding-switching', A='available through next 8-GS boundary', B='available through true episode end'),
        formal_training_authorized=False)
    assert plan['physical_limit'] == 2752
    assert e.sha(HISTORICAL_CHECKPOINT) == HISTORICAL_HASH
    for case in (hist_case, train, test):
        world = e.world(case, plan['candidate'])
        assert (world.N, len(world.c.links), len(world.c.services), world.K)==(32,52,10,28)
        assert math.isclose(sum(world.w.nodes[:,0]),366.9185126748571)
        assert world.c.cpu_allocator=='finish_pf' and world.tail==8
        assert tuple(world.w.user_plan.config['forecast_offsets']) == (0,1,3,6)
        assert all(world.cost[k] == value for k,value in dict(delay_weight=10.,holding_weight=.08,switch_weight=.04,removal_ratio=.25).items())
    e.write(JOINT_ROOT/'protocol.json',plan)
    print('Registered',plan['source'],plan['physical_limit'],flush=True)


def joint_job(name):
    import gzip
    import json
    import math
    import time
    import torch
    from .learning import JointLearners, joint_rollout, publish
    from edge_joint.adaptive_storage import run_lock

    plan = e.read(JOINT_ROOT/'protocol.json')
    assert all(e.sha(path) == digest for path,digest in plan['dependencies'].items()), 'Sealed sources changed'
    identity = e.fp(plan)
    job = plan['jobs'][name]
    stage = job['stage']
    root = JOINT_ROOT/'jobs'
    root.mkdir(exist_ok=True)

    def completed(job_name):
        return (root/f'{job_name}.receipt.json').exists()

    if stage != 'P0':
        assert all(completed('p0.'+policy) for policy in ('2h','adaptive')), 'Complete P0 first'
    if stage in ('P2','P3'):
        assert completed('train.20261113.A'), 'Complete P1 first'
    if job.get('learned'):
        assert completed(job['learned'])
    work = root/name
    work.mkdir(exist_ok=True)
    with run_lock(work):
        if completed(name):
            return
        attempts = root/f'{name}.attempts.jsonl'
        assert not attempts.exists(), 'An attempted physical prefix requires separate review'
        tick = time.perf_counter()
        seeds = dict(plan['entropy'])
        if stage == 'P0':
            L = frozen_exp115(HISTORICAL_CHECKPOINT,'adaptive',plan)
        else:
            L = JointLearners(job['seed'],seeds['T_exploration'],seeds['T_replay'])
            assert not len(L.sreplay) and not len(L.t.replay) and all(not optimizer.state for optimizer in (L.dopt,L.s.optimizer,L.t.optimizer))
            if job.get('learned'):
                ck = torch.load(root/f"{job['learned']}.pt", map_location='cpu',weights_only=False)
                assert ck['identity']==identity and ck['job']==job['learned']
                L.restore(ck['state'])
        case = job['case']
        world = e.world(case, plan['candidate'])
        if job.get('sample'):
            seeds['D_sampling'] = seeds['D_diagnostic']
        with attempts.open('x',encoding='utf-8',buffering=1) as progress, gzip.open(root/f'{name}.decisions.jsonl.gz','wt',encoding='utf-8') as tape:
            def step(phase, period, data):
                progress.write(json.dumps(dict(phase=phase,period=period,data=data))+'\n')
                if phase=='end' and period%8==0:
                    print(name,period,'/',case['slots'],f'{time.perf_counter()-tick:.1f}s',flush=True)

            def record(kind, period, data):
                tape.write(json.dumps(dict(kind=kind,period=period,data=data),separators=(',',':'),allow_nan=False)+'\n')

            result = joint_rollout(L,world,case,arm=job.get('arm'),policy=job.get('policy','adaptive'),
                sample=bool(job.get('arm') or job.get('sample')),seeds=seeds,period_output=step,dispatch_output=record)
        result.update(source=plan['source'],identity=identity,job=name,elapsed=time.perf_counter()-tick)
        metrics = result['metrics']
        if stage=='P0':
            suffix = '2h' if job['policy']=='2h' else 'last'
            old = e.read(f'runs/results/EXP115/multi/seed20261113/compact/test.2.{suffix}.json')
            checks = ['task_e2e','task_penalized','p99','total','holding','switch','changes','censored','terminal','reward_sum']
            assert result['before']==old['model_hashes']
            assert result['external_step_hashes']==old['external_step_hashes']
            assert [r['active_matrix'] for r in result['rows']]==[r['active_matrix'] for r in old['rows']]
            assert all(math.isclose(metrics[k],old['metrics'][k],abs_tol=1e-10) for k in checks)
            result['historical_match'] = checks
        if job.get('arm'):
            assert result['updates']['D']==1 and all(result['updates'][k]>0 for k in ('S','T'))
            assert result['counts']['S']==L.cfg.s_updates_per_gs*168 and result['counts']['T_replay']==167
            publish(root/f'{name}.pt',dict(identity=identity,job=name,state=L.state()))
        with gzip.open(root/f'{name}.episode.json.gz','wt',encoding='utf8') as file:
            json.dump(result,file,separators=(',',':'),allow_nan=False)
        e.write(root/f'{name}.receipt.json',{k:v for k,v in result.items() if k not in ('ledger','rows','D_credit')})
        print(name,'completed',metrics['task_e2e'],metrics['censored'],metrics['reward_sum'],flush=True)
