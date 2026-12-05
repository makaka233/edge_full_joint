"""EXP124 preregistration, history protection and serial bounded launcher."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import hashlib,json,subprocess,sys,time
from pathlib import Path

ROOT=Path('runs/results/EXP124');DOC=Path('research/EXP124')
SEEDS=(20320111,20320112)
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
def case(seed,part,index=0):
    from edge_d.world import stable_seed
    k=lambda field:stable_seed('EXP124-v1',seed,part,index,field)
    return dict(id=f'EXP124.{seed}.{part}.{index}',seed=seed,part=part,index=index,slots=168,
        training_start=index*168,split='train' if part in ('train','smoke') else 'fixed' if part=='validation' else 'holdout',
        population=k('population'),scene=k('scene'),decoder=k('decoder'),traffic=k('traffic'),
        lifecycle=dict(plan_seed=k('plan'),mode='stable',offset=0))
def register():
    assert not (ROOT/'protocol.json').exists(),'Protocol already exists: do not overwrite'
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    seeds=list(SEEDS)+[20320211,20320212,20320311,20320312]
    paths=list(Path('runs/results').rglob('*protocol*.json'))
    paths=[p for p in paths if 'EXP124' not in p.parts]
    hits=[str(p) for p in paths if any(str(s) in p.read_text(encoding='utf8') for s in seeds)]
    assert not hits,hits
    jobs={};caps={}
    for i,seed in enumerate(SEEDS):
        for arm in ('A','B','C'):
            name=f'train.{arm}.{seed}'
            jobs[name]=dict(mode='train',arm=arm,seed=seed,steps=336,cases=[case(seed,'train',j) for j in range(2)])
            caps[name]=336
            for gs in (0,168,336):
                name=f'eval.val.{arm}.{seed}.gs{gs}'
                jobs[name]=dict(mode='eval',arm=arm,seed=seed,steps=25,case=case(20320211+i,'validation'),
                    checkpoint=f'models/{arm}.{seed}.gs{gs}.pt',scored_steps=24,checkpoint_gs=gs,select_best=True)
                caps[name]=25
            name=f'eval.test.{arm}.{seed}.gs336'
            jobs[name]=dict(mode='eval',arm=arm,seed=seed,steps=168,case=case(20320311+i,'test'),
                checkpoint=f'models/{arm}.{seed}.gs336.pt',scored_steps=168,checkpoint_gs=336)
            caps[name]=168
    for arm in ('A','B','C'):
        name=f'smoke.{arm}.{SEEDS[0]}'
        jobs[name]=dict(mode='smoke',arm=arm,seed=SEEDS[0],steps=16,cases=[case(SEEDS[0],'smoke')])
        caps[name]=16
    # Frozen diagnostics are preregistered; they never select the deployed policy.
    for i,seed in enumerate(SEEDS):
        for inference in ('mean','sample'):
            name=f'diag.inference.{inference}.{seed}'
            jobs[name]=dict(mode='eval',arm='C',seed=seed,steps=13,case=case(20320311+i,'test'),
                checkpoint=f'models/C.{seed}.gs336.pt',scored_steps=12,checkpoint_gs=336,sample_D=inference=='sample')
            caps[name]=13
    source=f'eval.test.C.{SEEDS[0]}.gs336'
    for period in (9,85,129):
        for label,action in (('keep',0),('redeploy',1)):
            name=f'diag.T.p{period}.{label}'
            jobs[name]=dict(mode='diagnostic',kind='T',arm='C',seed=SEEDS[0],steps=5,scored_steps=4,
                snapshot=f'diagnostic_snapshots/{source}.p{period}.pt',action=action,
                checkpoint=f'models/C.{SEEDS[0]}.gs336.pt')
            caps[name]=5
    for variant in ('learned','alternative'):
        name=f'diag.S.{variant}'
        jobs[name]=dict(mode='diagnostic',kind='S',arm='C',seed=SEEDS[0],steps=2,scored_steps=1,
            snapshot=f'diagnostic_snapshots/{source}.p9.pt',variant=variant,
            checkpoint=f'models/C.{SEEDS[0]}.gs336.pt',alternative_checkpoint=f'models/B.{SEEDS[0]}.gs336.pt')
        caps[name]=2
    p=dict(experiment='EXP124',registered_at=now(),baseline='d2f6cbbd4ab0b5c76926d367660ff846935b577a',
        diagnostic='4295cb816fa14b62cf8e069e44567c98393e86fe',hard_cap_gs=3800,planned_gs=sum(caps.values()),
        reserved_unallocated_failure_gs=3800-sum(caps.values()),automatic_retry=False,
        jobs=jobs,job_caps=caps,candidate=read('runs/results/EXP115/protocol.json')['candidate'],
        algorithm=dict(gamma=.99,macro_block=8,critic_lr=.001,critic_clip=5.,critic_tau=.01,hidden=24,
            A='original92 D + new unified T + original local-stage DDQN S',
            B='relational 28x32 Gaussian score Actor + exact legal MILP + same T + original S',
            C='same new D/T + masked global-event system-reward Actor-Critic S',
            D='sigma .5 independent scores; exact sampled Gaussian log probability; all candidates including KEEP',
            T='candidate-independent V and Q_KEEP, candidate-related Q_REDEPLOY; one shared critic optimizer; fresh actual action returns only',
            S='A/B unchanged DDQN; C ordered global events, delayed exact discounted rho release, fixed score-sum normalizer4096, no PPO',
            credit='rho_t=-C_t-delay_(t-1)/gamma; true168 terminal adds -delay_t; exact discounted original return',
            candidate_independent_baseline=True,macro_replay_reuse=False),
        evaluation=dict(validation='24 scored ordinary windows +1 ordinary settlement, zero tail',
            heldout='168GS+original8s, final336 checkpoint only, never selects best',
            best='highest fixed-validation mean original Reward; ties earliest checkpoint',
            inference='Official D mean MILP/legacy decode; T Q argmax; S greedy. Separate registered sampled-D diagnostic cannot select inference',
            diagnostics='C final checkpoints: same-state T at periods9/85/129; first C/B S disagreement period9; same-flow mean/sample12 scored GS',
            improvement_gate='report both seeds and paired differences; no automatic budget escalation'),
        seed_audit=dict(protocol_files_checked=len(paths),hits=hits,seeds=seeds,
            namespace='EXP124-v1; shared exogenous keys across A/B/C; never alter after results'))
    assert p['planned_gs']==3608
    write(ROOT/'protocol.json',p);write(DOC/'protocol.json',p)
    existing=read('runs/results/EXP123/protected_before.json')['files']
    names=set(existing)
    names.update(subprocess.check_output(['git','ls-files'],text=True).splitlines())
    names.update(p.as_posix() for p in Path('runs/results/EXP123').rglob('*') if p.is_file() and 'tmp' not in p.parts)
    names={n for n in names if Path(n).is_file() and not n.startswith(('research/EXP124/','runs/results/EXP124/'))}
    def entry(n):return n,dict(bytes=Path(n).stat().st_size,sha256=sha(n))
    with ThreadPoolExecutor(max_workers=4) as pool:files=dict(pool.map(entry,sorted(names)))
    write(ROOT/'protected_before.json',dict(at=now(),files=files))
    write(ROOT/'identity.json',dict(at=now(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],text=True),protected_count=len(files),
        protected_bytes=sum(v['bytes'] for v in files.values()),protocol_sha256=sha(ROOT/'protocol.json')))
    print('Registered',p['planned_gs'],'GS; protected',len(files),'files',flush=True)
def protect():
    before=read(ROOT/'protected_before.json');changed=[]
    def check(item):
        n,v=item;return n if not Path(n).is_file() or Path(n).stat().st_size!=v['bytes'] or sha(n)!=v['sha256'] else None
    with ThreadPoolExecutor(max_workers=4) as pool:changed=[x for x in pool.map(check,before['files'].items()) if x]
    write(ROOT/'protection_after.json',dict(at=now(),count=len(before['files']),passed=not changed,changed=changed))
    assert not changed,changed
    print('Protection passed',len(before['files']),flush=True)
def launch(stage):
    p=read(ROOT/'protocol.json');commands=[]
    if stage=='smoke':commands=[(k,None) for k,j in p['jobs'].items() if j['mode']=='smoke']
    elif stage=='main':
        assert read(ROOT/'smoke_gate.json')['passed'],'Smoke gate must pass before main'
        for until in (0,168,336):
            for seed in SEEDS:
                for arm in ('A','B','C'):
                    commands.extend([(f'train.{arm}.{seed}',until),(f'eval.val.{arm}.{seed}.gs{until}',None)])
        commands.extend((k,None) for k in p['jobs'] if k.startswith('eval.test.'))
        commands.extend((k,None) for k in p['jobs'] if k.startswith('diag.'))
    (ROOT/'launcher_logs').mkdir(exist_ok=True)
    for job,until in commands:
        if (ROOT/'PAUSE_REQUESTED').exists():raise SystemExit(75)
        if until is not None:
            spec=p['jobs'][job];f=ROOT/'models'/f"{spec['arm']}.{spec['seed']}.gs{until}.pt"
            if f.exists():
                meta=read(f.with_suffix('.json'));assert meta['gs']==until and meta['sha256']==sha(f)
                print(now(),job,'verified checkpoint, skip',until,flush=True);continue
        module='scripts.exp124_diagnostics' if p['jobs'][job]['mode']=='diagnostic' else 'scripts.exp124_train'
        cmd=[sys.executable,'-B','-m',module,'--job',job]
        if until is not None:cmd+=['--until',str(until)]
        tag=job+(f'.until{until}' if until is not None else '')
        tick=time.time();print(now(),tag,flush=True)
        with (ROOT/'launcher_logs'/f'{tag}.stdout.log').open('ab') as out,(ROOT/'launcher_logs'/f'{tag}.stderr.log').open('ab') as err:
            r=subprocess.run(cmd,stdout=out,stderr=err)
        write(ROOT/'launcher.json',dict(at=now(),stage=stage,job=job,until=until,exit_code=r.returncode,seconds=time.time()-tick))
        if r.returncode:raise SystemExit(r.returncode)
    write(ROOT/f'{stage}_launcher_complete.json',dict(at=now(),complete=True,commands=len(commands)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','protect','smoke','main','pause','resume']);a=p.parse_args()
    if a.mode=='register':register()
    elif a.mode=='protect':protect()
    elif a.mode=='pause':write(ROOT/'PAUSE_REQUESTED',dict(at=now()))
    else:
        if a.mode=='resume':(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
        launch('main' if a.mode=='resume' else a.mode)
