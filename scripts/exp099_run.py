"""Continuous D/S/T learning using the existing small macro value baseline."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time,subprocess,traceback
from dataclasses import asdict
from datetime import datetime,timedelta
import numpy as np
import torch
from scripts import exp098_run as base
from scripts.exp098_run import r
from edge_joint.adaptive_storage import run_lock
ROOT=Path('runs/results/EXP099');DOC=Path('research/EXP099')
SEEDS=[20261113,20261117];CHECKS=[0,5,10,15,20,25,30]
POLICIES=['initial','last','last_2h','last_24h','last_keep']
START='2026-12-01T00:02:51+08:00';DEADLINE='2026-12-01T08:00:00+08:00'
BRANCH='exp099-continuous-joint-learning'
def now():return datetime.now().astimezone()
def remaining():return max(0,(datetime.fromisoformat(DEADLINE)-now()).total_seconds())
def setup(seed):
    base.ROOT=ROOT/f'seed{seed}';base.DOC=DOC
    base.ROOT.mkdir(parents=True,exist_ok=True)
def register():
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    if (ROOT/'protocol.json').exists():return r.read(ROOT/'protocol.json')
    old=r.read('runs/results/EXP098_request_weighted/protocol.json')
    ref=r.read('runs/results/EXP098_request_weighted/reference_request_count.json')
    assert all(r.digest(f)==h for f,h in ref['source_hashes'].items()),'Demand distribution changed'
    prior=set()
    def keys(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('population','scene','decoder','d_noise') and isinstance(v,int):prior.add(v)
                keys(v)
        elif isinstance(x,list):
            for v in x:keys(v)
    for n in range(81,99):
        for directory in [f'EXP{n}',f'EXP{n}_request_weighted']:
            for filename in ('protocol.json','learning_plan.json'):
                f=ROOT.parent/directory/filename
                if f.exists():keys(r.read(f))
    cases=[]
    for s in SEEDS:
        for part,count,split in [('train',30,'train'),('validation',1,'fixed'),('test',3,'holdout'),('smoke',1,'train')]:
            for i in range(count):
                c=dict(id=f'{part}.{s}.{i:02d}',part=part,index=i,seed=s,slots=168,split=split,
                    **{k:r.stable_seed('EXP099-v1',s,part,i,k) for k in ('population','scene','decoder','d_noise')})
                for k in ('population','scene','decoder','d_noise'):
                    assert c[k] not in prior;prior.add(c[k])
                cases.append(c)
    sources={b:subprocess.check_output(['git','rev-parse','origin/'+b],text=True).strip() for b in
        ['exp081-exp061-five-seed-long','exp088-timing-ddqn','exp093-recalibrated-joint-learning','exp094-timing-learning','exp097-joint-persistent-deployment','exp098-request-weighted-reward']}
    deps=r.dependencies()
    deps.update({str(f).replace('\\','/'):r.digest(f) for f in Path('edge_s').rglob('*.py')})
    for f in ['scripts/exp099_run.py','scripts/exp098_run.py','scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py']:
        deps[f]=r.digest(f)
    p=dict(experiment='EXP099',sources=sources,cases=cases,seeds=SEEDS,checkpoints=CHECKS,policies=POLICIES,
        candidate=old['candidate'],reward_mode='request_sum',N_ref=ref['N_ref'],reference_sha=r.digest('runs/results/EXP098_request_weighted/reference_request_count.json'),
        value_baseline='existing_macro',value_hidden_trainable=True,credit_offset_rate=1/16,
        configurations={str(s):asdict(base.cfg(s)) for s in SEEDS},
        D_optimizer=dict(lr=3e-4,sigma=.5,clip=5),D_value_optimizer=dict(lr=.001,loss='Huber',clip=5),
        T_optimizer=dict(lr=3e-4,batch=64,capacity=20000,clip=5,target_hard_updates=64),
        S_optimizer=dict(lr=3e-4,batch=128,capacity=25000,max_age=128,gamma=.99,tau=.01,clip=10),
        timing_updates_per_batch=2,exploration_steps=2520,gamma=1.,horizon=168,rollout=8,
        selection_metric='reward_train_sum',physical_limit=9144,
        gradient_limits=dict(D=681,V=681,S=43584,T=1360),
        planned_per_seed=dict(train_steps=5040,smoke_steps=72,validation_steps=1176,test_steps=2520),
        started=START,deadline=DEADLINE,budget_authorization='User explicitly replaced prior limits with 2026-12-01 08:00 Beijing deadline',
        previous_project_seconds=old['prior_active_seconds']+r.read('runs/results/EXP098_request_weighted/final_receipt.json')['measured_revision_seconds']+60,
        dependencies=deps,python=sys.version,torch=torch.__version__,threads=1,
        resume='complete episode only; incomplete attempts retained and charged, rollback to saved optimizer/replay/RNG',
        second_seed_rule='Start only after first seed tests, if conservative full-run estimate plus 600s fits remaining deadline')
    r.write(ROOT/'protocol.json',p);return p
def seedplan(p,seed):
    q=dict(p,cases=[c for c in p['cases'] if c['seed']==seed],main_seed=seed,
        T_seed=r.stable_seed('EXP099-v1',seed,'T'),V_seed=r.stable_seed('EXP019',seed,'macro-initial'),S_sampling=r.stable_seed('EXP099-v1',seed,'S_sampling'))
    return q
def prepare(p,seed):
    setup(seed);q=seedplan(p,seed);root=base.ROOT
    if (root/'initialization.json').exists():return q
    a=base.Learner(q);b=base.Learner(q)
    assert a.hashes()==b.hashes() and a.v_inputs==12
    assert sum(x.numel() for x in a.v.parameters())==449
    assert all(x.requires_grad for x in a.v.parameters()) and not any(x.requires_grad for x in a.g.policy.parameters())
    assert torch.equal(base.returns_n([-1,-2],3),torch.tensor([0.,1.]))
    assert torch.equal(base.returns_n([-1,-2],0),torch.tensor([-3.,-2.]))
    assert (100*.8+900*.4)/1000==.44
    costs=[.2,.3,.4];P=[80.,360.,5.];credits=[-.2,-.3-10*80/q['N_ref'],-.4-10*365/q['N_ref']]
    assert np.isclose(sum(credits),-sum(costs)-10*sum(P)/q['N_ref'])
    a.save(q)
    r.write(root/'protocol.json',q);r.write(root/'execution_manifest.json',dict(source=p['sources']['exp098-request-weighted-reward'],dependencies=p['dependencies']))
    r.write(root/'initialization.json',dict(hashes=a.hashes(),counts=a.counts(),steps=a.steps,
        optimizer_states=[len(x.state) for x in (a.dopt,a.vopt,a.s.optimizer,a.t.optimizer)],
        parameters=dict(D=sum(x.numel() for x in a.d.parameters()),D_value=sum(x.numel() for x in a.v.parameters()),S=sum(x.numel() for x in a.s.online.parameters()),T=sum(x.numel() for x in a.t.online.parameters())),
        D_value_inputs=12,learned_weights_imported=False,arithmetic_checks=True))
    return q
def job(p,seed,name):
    q=prepare(p,seed)
    for f,h in p['dependencies'].items():assert r.digest(f)==h,'Execution code changed: '+f
    if name=='smoke':
        if (base.ROOT/'smoke.json').exists():return
        a=base.Learner(q);c=next(x for x in q['cases'] if x['part']=='smoke')
        z=base.episode_run(q,c,a,'smoke',train=True,stop_after=72)
        assert all(z['initial_hashes'][k]!=z['final_hashes'][k] for k in ('D','S_online','V','T'))
        assert z['tail_seconds']==0 and z['physical_time']==72*24 and z['pending_T']
        tmp=a.state();b=base.Learner(q);b.restore(tmp)
        assert a.hashes()==b.hashes() and a.counts()==b.counts()
        assert a.t.sampling.bit_generator.state==b.t.sampling.bit_generator.state
        z['discarded']=True;r.write(base.ROOT/'smoke.json',z);return
    base.job(q,name)
def account(**kw):
    f=ROOT/'progress.json';z=r.read(f) if f.exists() else {}
    z.update(at=r.now(),elapsed_seconds=(now()-datetime.fromisoformat(START)).total_seconds(),remaining_seconds=remaining(),deadline=DEADLINE,**kw);r.write(f,z)
def build_report(p):
    from scripts.exp099_report import report
    report(p)
def backup():
    files=[Path(f) for f in ('scripts/exp099_run.py','scripts/exp099_report.py','scripts/exp098_run.py','edge_joint/scratch_joint.py')]
    files+=list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))
    for root in ROOT.glob('seed*'):
        files+=list(root.glob('*.json'))+list(root.glob('*.jsonl'))+list((root/'compact').glob('*.json'))+list((root/'logs').glob('*.log'))
    files+=list((ROOT/'figures').glob('*'))
    subprocess.run(['git','add','-f','--',*[str(x) for x in files if x.is_file()]],check=True,timeout=45)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','EXP099 continuous joint training: protocol, actual results and report'],check=True,timeout=60)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=90)
    r.write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha))
def run(p):
    with run_lock(ROOT):
        for f,h in p['dependencies'].items():assert r.digest(f)==h,'Execution code changed: '+f
        started=now();state='running'
        def execute(seed,name):
            if remaining()<300:raise TimeoutError('Deadline reserve reached')
            root=ROOT/f'seed{seed}';log=root/'logs'/f'{name.replace(":",".")}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf8') as stream:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--seed',str(seed),'--job',name],stdout=stream,stderr=subprocess.STDOUT)
                print(r.now(),seed,name,'PID',child.pid,flush=True);tick=time.perf_counter()
                while child.poll() is None:
                    account(status='running',seed=seed,job=name,pid=child.pid,log=str(log))
                    if remaining()<240:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
                        raise TimeoutError('Stopped own child before hard deadline; incomplete attempt retained')
                    time.sleep(3)
                base.append(ROOT/'jobs.jsonl',dict(at=r.now(),seed=seed,job=name,seconds=time.perf_counter()-tick,exit_code=child.returncode))
                if child.returncode:raise RuntimeError(f'{name} failed; see {log}')
        try:
            for si,seed in enumerate(SEEDS):
                root=ROOT/f'seed{seed}'
                if si and not (root/'initialization.json').exists():
                    first_seconds=sum(x['seconds'] for x in [json.loads(s) for s in (ROOT/'jobs.jsonl').read_text().splitlines()] if x['seed']==SEEDS[0])
                    if remaining()<1.35*first_seconds+600:
                        r.write(ROOT/'second_seed_deferred.json',dict(at=r.now(),needed=1.35*first_seconds+600,remaining=remaining()));break
                q=prepare(p,seed)
                if not (root/'smoke.json').exists():execute(seed,'smoke')
                a=base.load(q);n=a.episodes;del a
                if n==0:execute(seed,'validation:0')
                if not (root/'training_stop.json').exists():
                    for i in range(n,30):
                        records=[r.read(f) for f in (root/'compact').glob('*.json')]
                        tt=max([180.]+[x['seconds'] for x in records if x['train']][-3:])
                        et=max([150.]+[x['seconds'] for x in records if not x['train']])
                        if remaining()<1.35*(tt+16*et)+600:
                            r.write(root/'training_stop.json',dict(episodes=i,reason='reserve complete independent tests before deadline'));break
                        execute(seed,f'train:{i}')
                        if i+1 in CHECKS:execute(seed,f'validation:{i+1}');build_report(p)
                        needed=(30-i-1)*tt+(sum(k>i+1 for k in CHECKS)+15)*et
                        r.write(ROOT/'eta.json',dict(at=r.now(),seed=seed,estimate_seconds=needed,
                            finish_low=(now()+timedelta(seconds=needed)).isoformat(),finish_high=(now()+timedelta(seconds=min(1.35*needed+600,remaining()))).isoformat()))
                    else:r.write(root/'training_stop.json',dict(episodes=30,reason='planned training completed'))
                a=base.load(q);n=a.episodes;del a
                if not (root/f'compact/validation.{n:02d}.json').exists():execute(seed,f'validation:{n}')
                for i in range(3):
                    for policy in POLICIES:
                        execute(seed,f'test:{i}:{policy}')
                build_report(p)
            state='registered_work_finished_or_budget_branch'
        except Exception:
            state='incomplete';r.write(ROOT/'error.json',dict(at=r.now(),trace=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        finally:
            account(status=state,pid=None,job=None);build_report(p)
            try:backup()
            except Exception as exc:r.write(ROOT/'backup_error.json',dict(at=r.now(),error=str(exc)))
            account(status=state,pid=None,job=None);build_report(p)
def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','register','prepare','job','report','backup'],default='all');ap.add_argument('--seed',type=int,default=SEEDS[0],choices=SEEDS);ap.add_argument('--job');a=ap.parse_args();p=register()
    if a.phase=='all':run(p)
    elif a.phase=='prepare':prepare(p,a.seed)
    elif a.phase=='job':job(p,a.seed,a.job)
    elif a.phase=='report':build_report(p)
    elif a.phase=='backup':backup()
if __name__=='__main__':main()
