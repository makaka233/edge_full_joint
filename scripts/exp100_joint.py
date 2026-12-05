"""EXP100 supplemental joint learning, finite experiment with no wall-clock cap."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
from copy import deepcopy
import argparse
import hashlib
import json
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp093_run as r
from edge_joint import joint_timing as joint
from edge_joint.adaptive_storage import publish,run_lock

ROOT=Path('runs/results/EXP100_JOINT');DOC=Path('research/EXP100_JOINT')
BRANCH='exp100-joint-from-scratch';SEEDS=(20261113,20261117)
CHECKPOINTS=(0,5,10,15,20,25,30)
POLICIES=('initial','last','2h','24h','keep','EXP093_2h')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
write=r.write
def append(p,z):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def now():return datetime.now(timezone(timedelta(hours=8)))
def fingerprint(p):return r.fp(p)
def folder(seed):
    f=ROOT/f'seed{seed}';f.mkdir(parents=True,exist_ok=True);return f


def register():
    if (ROOT/'protocol.json').exists():return read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    original=read('runs/results/EXP100/protocol.json')
    historical=set()
    def visit(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k in ('population','scene','decoder','d_noise') and isinstance(v,int):historical.add(v)
                visit(v)
        elif isinstance(obj,list):
            for v in obj:visit(v)
    for parent in ROOT.parent.glob('EXP*'):
        for name in ('protocol.json','learning_plan.json','case_registry.json'):
            if (parent/name).exists():visit(read(parent/name))
    cases=[]
    for seed in SEEDS:
        for part,n,split in [('train',30,'train'),('validation',1,'fixed'),('test',3,'holdout'),('smoke',1,'train')]:
            for i in range(n):
                c=dict(id=f'{part}.{seed}.{i:02d}',seed=seed,index=i,part=part,split=split,slots=168,
                       **{k:joint.key(seed,part,i,k) for k in ('population','scene','decoder')})
                for k in ('population','scene','decoder'):assert c[k] not in historical;historical.add(c[k])
                cases.append(c)
    deps=r.dependencies()
    deps.update({str(f).replace('\\','/'):sha(f) for f in Path('edge_s').rglob('*.py')})
    for name in ('scripts/exp100_joint.py','scripts/exp100_joint_report.py','scripts/exp093_run.py','scripts/exp093_learning.py',
                 'scripts/exp088_run.py','scripts/exp090_run.py','scripts/exp084_run.py','scripts/exp085_run.py'):
        deps[name]=sha(name)
    p=dict(experiment='EXP100_JOINT',base='2c1470134b53b6dd8eafd19ff9208a8e0fd4e0cb',branch=BRANCH,
       started=now().isoformat(),wall_clock_limit=None,user_authorization='No wall-clock budget; stop assistant monitoring after startup',
       seeds=list(SEEDS),episodes_per_seed=30,horizon=168,batch_steps=8,cases=cases,
       validation_checkpoints=list(CHECKPOINTS),test_policies=list(POLICIES),candidate=original['candidate'],scales=original['scales'],
       config={str(s):asdict(r.settings(s)) for s in SEEDS},lambda_value=1.,T_gamma=1.,D_gamma=.99,
       objectives=dict(D='original EXP093 reward -10*period_penalty_mean-cost, causal discounted shift with baseline bootstrap',
                       S='unchanged original stage reward',T='-cost/C0-released_P/P0, fixed b0, gamma=1 finite horizon'),
       D_credit='existing actor/value head/EMA offset; 8-step return plus existing Gate value at next pre-candidate state',
       T_pending='final batch transition waits for actual next candidate AFTER D update; no second candidate draw',
       initialization='all trainable D/S/T/baseline parameters random; empty optimizers/replay; no trained weights imported',
       prior='EXP093 S analytic resource prior and original deterministic decoder retained; baseline hidden layer frozen as original',
       sampling='unique Gaussian D sample per step including KEEP; fixed decoder field; S original epsilon; T original EXP100 epsilon',
       planned=dict(train_steps=10080,validation_steps=2352,test_steps=6048,smoke_steps=72,total_steps=18552,
                    full_episodes=110,tail_seconds=880,D_updates_per_seed=630,S_updates_max_per_seed=40320,
                    T_updates_per_seed=9836,T_factual_per_seed=5010),
       resume='atomic complete-episode state; failed attempts preserved, no automatic retry or auto-extension',
       selection='best by fixed validation utility(lambda=1), ties later; main independent test always last',
       criteria=original['criteria'],reference_models=original['models'],dependencies=deps,
       python=sys.version,torch=torch.__version__,threads=1)
    write(ROOT/'protocol.json',p)
    for seed in SEEDS:
        L=joint.Learners(seed,p['scales'])
        sizes={name:dict(total=sum(x.numel() for x in mod.parameters()),trainable=sum(x.numel() for x in mod.parameters() if x.requires_grad))
               for name,mod in [('D',L.d),('S',L.s.online),('T',L.t.online),('existing_baseline',L.gate)]}
        save(p,L,'last');write(folder(seed)/'initialization.json',dict(hashes=L.hashes(),counts=L.counts(),parameters=sizes,
            network_seed=joint.key(seed,'network'),source='random',trained_checkpoint_loaded=False))
    return p


def verify(p):
    for path,digest in p['dependencies'].items():assert sha(path)==digest,'Execution dependency changed: '+path
    assert sha(p['scales']['source'])==p['scales']['source_sha256']


def save(p,L,name):
    path=folder(L.seed)/f'{name}.pt'
    publish(path,dict(identity=fingerprint(p),seed=L.seed,state=L.state()))


def load(p,seed,name='last'):
    L=joint.Learners(seed,p['scales'])
    if name=='initial':
        assert L.hashes()==read(folder(seed)/'initialization.json')['hashes'];return L
    z=torch.load(folder(seed)/f'{name}.pt',map_location='cpu',weights_only=False)
    assert z['identity']==fingerprint(p) and z['seed']==seed
    L.restore(z['state']);return L


def getcase(p,seed,part,index=0):return next(c for c in p['cases'] if c['seed']==seed and c['part']==part and c['index']==index)


def counts():
    path=ROOT/'physical_budget.json'
    return read(path) if path.exists() else dict(attempted=0,completed=0,events=0,tail_attempted=0,tail_completed=0,
         formal_D=0,formal_baseline=0,formal_S=0,formal_T=0,engineering_D=0,engineering_S=0,engineering_T=0)


def emitter(run,engineering=False):
    def emit(kind,z):
        if kind.startswith('physical_'):
            b=counts();start=kind=='physical_start';b['attempted' if start else 'completed']+=1
            b['tail_attempted' if start else 'tail_completed']+=z['tail']
            if not start:b['events']+=z['events']
            write(ROOT/'physical_budget.json',b)
            event=dict(at=now().isoformat(),run=run,kind=kind,**z)
            append(ROOT/'physical_attempts.jsonl',event);write(ROOT/'worker_progress.json',event)
        elif kind=='step':append(ROOT/'prefix'/f'{run}.jsonl',z)
        elif kind=='T_update':append(ROOT/'updates'/f'{run}.T.jsonl',z)
        elif kind=='update':
            append(ROOT/'updates'/f'{run}.jsonl',z)
            b=counts();prefix='engineering_' if engineering else 'formal_'
            for k,v in [('D',z.get('D_updates',1)),('S',z['S_updates']),('T',z['T_updates'])]:b[prefix+k]+=v
            if not engineering:b['formal_baseline']+=z.get('baseline_updates',1)
            write(ROOT/'physical_budget.json',b)
    return emit


def publish_result(p,run,z):
    z['protocol']=fingerprint(p);z['run']=run
    write(ROOT/'episodes'/f'{run}.json',z)
    omitted={'ledger','T_components','rows'}
    light={k:v for k,v in z.items() if k not in omitted}
    drop={'completed_delays','penalized_delays','censored_requests','cpu','wired','wireless','placement_observation'}
    light['rows']=[{k:v for k,v in row.items() if k not in drop} for row in z['rows']]
    for out,row in zip(light['rows'],z['rows']):
        out.update(penalized_delay_sum=sum(row['penalized_delays']))
    write(ROOT/'compact'/f'{run}.json',light)
    print(now().isoformat(),run,'counts',z['counts'],'E2E',z['metrics']['task_e2e'],'seconds',z['seconds'],flush=True)


def arithmetic(p):
    reward=[-.2,-.5,-.4];v=.7;g=.99
    a=joint.bootstrap_returns(reward,g,v).double().numpy()
    expected=[sum(g**(j-i)*reward[j] for j in range(i,3))+g**(3-i)*v for i in range(3)]
    assert np.allclose(a,expected,rtol=1e-6,atol=1e-7)
    costs=np.array([.2,.3,.4]);delays=np.array([2.,5.,1.])
    original=-costs-delays;causal=np.array([-costs[0],-costs[1]-delays[0]/g,-costs[2]-delays[1]/g-delays[2]])
    assert np.isclose(sum(g**i*x for i,x in enumerate(original)),sum(g**i*x for i,x in enumerate(causal)))
    assert np.isclose((100*.8+900*.4)/1000,.44)
    write(ROOT/'arithmetic_checks.json',dict(bootstrap=True,terminal_zero=True,D_discounted_credit_identity=True,
          weighted_mean=.44,T_gamma=1.,D_gamma=.99,physical_steps=0))


def smoke(p):
    path=ROOT/'smoke.json'
    if path.exists():assert read(path)['passed'];return
    arithmetic(p);L=load(p,SEEDS[0],'initial')
    z=joint.run_episode(p,getcase(p,SEEDS[0],'smoke'),L,True,'T',emitter('smoke',True),stop_after=72)
    assert z['counts']['D']==9 and z['counts']['S']>0 and z['counts']['T']==16
    assert all(z['before'][k]!=z['after'][k] for k in ('D','S_online','T'))
    f=ROOT/'smoke_discarded.pt';publish(f,dict(state=L.state()))
    restored=joint.Learners(SEEDS[0],p['scales']);restored.restore(torch.load(f,map_location='cpu',weights_only=False)['state'])
    assert restored.hashes()==L.hashes() and restored.counts()==L.counts()
    # Exercise resume next sampling without executing extra gradient or physics.
    for rng_a,rng_b in [(L.srng,restored.srng),(L.drng,restored.drng),(L.t.sampling,restored.t.sampling),(L.t.behavior,restored.t.behavior)]:
        assert np.array_equal(deepcopy(rng_a).random(12),deepcopy(rng_b).random(12))
    assert all(load(p,s).steps==0 for s in SEEDS)
    write(path,dict(passed=True,result=z,real_serialization=True,discarded=True,formal_initial_untouched=True))


def worker(p,job):
    verify(p)
    if job=='smoke':smoke(p);return
    part,seed_,index_,label=job.split(':');seed=int(seed_);index=int(index_)
    run=f'{part}.{seed}.{index:02d}.{label}'
    if part=='train':
        L=load(p,seed)
        if L.episodes>index:return
        assert L.episodes==index
        z=joint.run_episode(p,getcase(p,seed,'train',index),L,True,'T',emitter(run))
        assert L.steps==168*(index+1) and L.d_updates==21*(index+1) and len(L.t.replay)==167*(index+1)
        assert L.t.updates==208+332*index
        publish_result(p,run,z);save(p,L,'last')
        return
    dest=ROOT/'episodes'/f'{run}.json'
    if dest.exists():
        z=read(dest);assert z['protocol']==fingerprint(p) and z['complete'];return
    L=load(p,seed,'initial' if label=='initial' else 'last')
    actual_policy='T' if label in ('initial','last') else label
    if label=='EXP093_2h':
        spec=p['reference_models'][str(seed)]['last'];assert sha(spec['path'])==spec['sha256']
        old=torch.load(spec['path'],map_location='cpu',weights_only=False)
        L.d.load_state_dict(old['d']);L.s.online.load_state_dict(old['s_online']);L.s.target.load_state_dict(old['s_online'])
        actual_policy='2h'
    if part=='validation' and label=='last':assert L.episodes==index
    if part=='test' and label!='initial':assert L.episodes==30
    c=getcase(p,seed,part,0 if part=='validation' else index)
    z=joint.run_episode(p,c,L,False,actual_policy,emitter(run))
    publish_result(p,run,z)
    if part=='validation':
        bestfile=folder(seed)/'best.json';best=read(bestfile) if bestfile.exists() else None
        if best is None or z['metrics']['utility']>=best['utility']:
            save(p,L,'best');write(bestfile,dict(episode=L.episodes,utility=z['metrics']['utility'],run=run,hashes=L.hashes()))


def report(p):
    from scripts.exp100_joint_report import generate
    generate(p)


def backup():
    files=[Path(n) for n in ('edge_joint/adaptive_training.py','edge_joint/joint_timing.py','scripts/exp100_joint.py','scripts/exp100_joint_report.py')]
    files+=list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for sub in ('compact','figures','logs','updates'):
        files+=list((ROOT/sub).glob('*'))
    for seed in SEEDS:files+=list(folder(seed).glob('*.json'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True,timeout=120)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','EXP100 supplemental joint learning from random initialization'],check=True,timeout=120)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=180)
    write(ROOT/'backup_receipt.json',dict(at=now().isoformat(),commit=commit))


def run(p):
    with run_lock(ROOT):
        verify(p);status='running'
        try:
            smoke(p)
            jobs=[]
            for seed in SEEDS:
                jobs.append(f'validation:{seed}:0:initial')
                for i in range(30):
                    jobs.append(f'train:{seed}:{i}:T')
                    if i+1 in CHECKPOINTS:jobs.append(f'validation:{seed}:{i+1}:last')
                for i in range(3):
                    for label in POLICIES:jobs.append(f'test:{seed}:{i}:{label}')
            for j,job in enumerate(jobs):
                if (ROOT/'PAUSE_REQUESTED').exists():raise InterruptedError('User pause at complete episode boundary')
                log=ROOT/'logs'/f'{job.replace(":",".")}.log';log.parent.mkdir(parents=True,exist_ok=True)
                tick=time.perf_counter()
                with log.open('a',encoding='utf8') as f:
                    child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',job],stdout=f,stderr=subprocess.STDOUT)
                    write(ROOT/'progress.json',dict(status='running',at=now().isoformat(),job=job,pid=child.pid,
                        sequence=j,total_jobs=len(jobs),wall_clock_limit=None))
                    print(now().isoformat(),'START',job,'PID',child.pid,flush=True)
                    child.wait() # No model-side monitoring; the process simply runs its fixed queue.
                append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-tick,exit_code=child.returncode))
                if child.returncode:raise RuntimeError('Failed '+job+'; see '+str(log))
                completed=[read(f) for f in (ROOT/'compact').glob('*.json')]
                times=[z['seconds'] for z in completed]
                if times:
                    lo=(len(jobs)-j-1)*float(np.median(times));hi=(len(jobs)-j-1)*max(times)*1.3
                    write(ROOT/'eta.json',dict(at=now().isoformat(),finish_low=(now()+timedelta(seconds=lo)).isoformat(),
                          finish_high=(now()+timedelta(seconds=hi)).isoformat(),not_deadline=True))
                if job.startswith('validation'):report(p)
            status='complete'
        except Exception:
            status='incomplete';write(ROOT/'error.json',dict(at=now().isoformat(),trace=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        finally:
            write(ROOT/'progress.json',dict(status=status,at=now().isoformat(),job=None,pid=None,wall_clock_limit=None))
            write(ROOT/'final_receipt.json',dict(status=status,at=now().isoformat(),physical=counts(),
                  elapsed_seconds=(now()-datetime.fromisoformat(p['started'])).total_seconds()))
            report(p)
            try:backup()
            except Exception as ex:write(ROOT/'backup_error.json',dict(at=now().isoformat(),error=str(ex)))


def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('register','check','smoke','all','job','report','backup','pause'),default='all');ap.add_argument('--job')
    args=ap.parse_args();p=register()
    if args.phase=='all':run(p)
    elif args.phase=='check':verify(p);arithmetic(p)
    elif args.phase=='smoke':verify(p);smoke(p)
    elif args.phase=='job':worker(p,args.job)
    elif args.phase=='report':report(p)
    elif args.phase=='backup':backup()
    elif args.phase=='pause':write(ROOT/'PAUSE_REQUESTED',dict(at=now().isoformat()))
if __name__=='__main__':main()
