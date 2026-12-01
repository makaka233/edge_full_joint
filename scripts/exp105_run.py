"""Bounded completion of two alternating cycles; EXP104 history remains read-only."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from datetime import datetime,timedelta
import subprocess
import time
import traceback
import torch
from scripts import exp105_common as c
from edge_joint.adaptive_storage import run_lock,publish

ROOT=Path('runs/results/EXP105');DOC=Path('research/EXP105');BRANCH='exp105-complete-alternating-learning';SEED=20261113
OLD=Path('runs/results/EXP104')


def key(*v):return c.r.stable_seed('EXP105-v1',*v)


def make_case(part,i,slots=168):
    return dict(id=f'EXP105.{part}.{i}',seed=SEED,part=part,index=i,slots=slots,
        split='holdout' if part=='test' else 'train',**{k:key(part,i,k) for k in ('population','scene','decoder')})


def register():
    dest=ROOT/'protocol.json'
    if dest.exists():return c.read(dest)
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'models').mkdir(exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    old=c.read(OLD/'protocol.json');a=torch.load(OLD/'models/A.last.pt',map_location='cpu',weights_only=False)
    mature_p=c.read('runs/results/EXP102/protocol.json');mature=torch.load('runs/results/EXP102/models/initial.pt',map_location='cpu',weights_only=False)
    assert a['identity']==c.r.fp(old) and a['A_done']==21 and mature['identity']==c.r.fp(mature_p)
    assert c.read(OLD/'stage_A_decision.json')['passed'] is False
    cases=[make_case('T_train',i) for i in range(2)]+[make_case('DS_train',i,8) for i in range(21)]
    cases += [make_case('test',0),make_case('entry_smokeDS',0,8),make_case('entry_smokeT',0)]
    keys=[z[k] for z in cases for k in ('population','scene','decoder')];assert len(keys)==len(set(keys))
    prior=set()
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(x,int):prior.add(x)
                visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for exp in range(93,105):
        for name in ('protocol.json','learning_plan.json'):
            f=Path(f'runs/results/EXP{exp}')/name
            if f.exists():visit(c.read(f))
    assert not set(keys)&prior
    inputs=dict(old['inputs'])
    for f in [OLD/'protocol.json',OLD/'models/A.last.pt',OLD/'stage_A_decision.json',OLD/'episodes/A_eval.2h.json']:
        inputs[str(f)]=dict(sha256=c.sha(f),bytes=f.stat().st_size)
    for f,z in inputs.items():assert c.sha(f)==z['sha256'],f
    deps=c.r.dependencies()
    for f in ('scripts/exp105_run.py','scripts/exp105_common.py','scripts/exp105_staged.py','scripts/exp105_report.py',
              'scripts/exp104_run.py','scripts/exp100_run.py','scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py'):
        deps[f]=c.sha(f)
    p=dict(experiment='EXP105',seed=SEED,branch=BRANCH,base='96b9ae523df4875da729225879f05036af591563',started=c.now().isoformat(),
        candidate=old['candidate'],scales=old['scales'],cases=cases,validation=old['evaluation'],inputs=inputs,dependencies=deps,
        physical_limit=2200,planned_gs=2096,training_gs=504,fixed_evaluation_gs=504,fresh_evaluation_gs=1008,smoke_gs=80,
        planned_tail_seconds=264,formal_updates=dict(D=21,baseline=21,S=1344,T=668),engineering_updates=dict(D=1,baseline=1,S=64,T=16),
        order=['entry_smoke','T1','val.T1','DS2','val.DS2','T2','val.T2','six_fresh_evaluations'],
        evaluation_matrix=['mature.2h','mature.T','start.2h','start.T','last.2h','last.T'],
        safety=dict(reference='EXP104 A fixed2h on same fixed evaluation case; +10% on either task mean only stops training, not final tolerance',
                    severe='at least one reward_raw<=-20 settled slot',large_failure='at least10 and >=1% cohort or episode censor/drop/terminal',
                    nonfinite='stop',ordinary_fluctuation='no1% intermediate gate; no monotonically improving requirement'),
        acceptance='fresh last autonomous vs same final DS fixed2h: both task means <=1.01, reliability no worse, changes/switch strictly less,total no higher',
        restore='all network/target/optimizer/replay/random states retained between phases; full true-episode boundaries only; unfinished attempts never silently repeated',
        limitations='one fresh case, one mature training seed; prior validation is seen; no inference of convergence or synchronous online joint updates',
        long_training_authorized=False)
    c.write(dest,p)
    for name,z in [('start',a),('mature',mature)]:
        publish(ROOT/f'models/{name}.pt',dict(identity=c.r.fp(p),seed=SEED,state=z['state'],source_identity=z['identity']))
    engine=c.Engine(ROOT,p);L,z=engine.load('start');same=c.digest(L.state())==c.digest(a['state']);M,m=engine.load('mature')
    c.write(ROOT/'restoration_audit.json',dict(start_hashes=L.hashes(),start_counts=L.counts(),mature_hashes=M.hashes(),
        source_A_sha256=c.sha(OLD/'models/A.last.pt'),start_full_state_identical=same,
        source_protocol_identity_checked=True,EXP104_failure_unchanged=True))
    return p


def verify(p):
    for f,h in p['dependencies'].items():assert c.sha(f)==h,f
    for f,z in p['inputs'].items():assert c.sha(f)==z['sha256'],f


def case(p,part,i=0):return next(z for z in p['cases'] if z['part']==part and z['index']==i)


def worker(p,name):
    verify(p);e=c.Engine(ROOT,p)
    if name=='entry_smoke':
        from scripts.exp105_staged import smoke
        smoke(p,ROOT);return
    if name in ('T1','T2'):
        out='T1' if name=='T1' else 'last'
        if (ROOT/f'models/{out}.pt').exists():e.load(out);return
        if e.cached('train.'+name):raise RuntimeError('Uncommitted training result; no silent gradient/physical replay')
        L,_=e.load('start' if name=='T1' else 'DS2')
        z=e.long_episode(L,case(p,'T_train',0 if name=='T1' else 1),'train.'+name,True)
        assert z['new_T_updates']==334
        e.save(L,out,stage=name,complete=True,result=z)
        check=c.safety_metrics(z['metrics']);c.write(ROOT/f'safety.{name}.json',check)
        if check['stop']:raise c.SafetyStop('Training safety condition '+name)
        return
    if name=='DS2':
        L,state=e.load('DS2' if (ROOT/'models/DS2.pt').exists() else 'T1')
        for i in range(state.get('DS_done',0),21):
            label=f'train.DS2.{i:02d}'
            if e.cached(label):raise RuntimeError('Uncommitted DS episode; retain attempt rather than repeat')
            z=e.ds_episode(L,case(p,'DS_train',i),label)
            e.save(L,'DS2',stage='DS2',DS_done=i+1,result=z)
            check=c.safety_metrics(z['metrics'])
            if check['stop']:
                c.write(ROOT/'safety.DS2.json',dict(run=label,**check));raise c.SafetyStop('DS training safety stop')
        return
    if name.startswith('val.'):
        stage=name.split('.')[1];L,_=e.load('last' if stage=='T2' else stage)
        z=e.long_episode(L,p['validation'],name,False,'2h' if stage=='DS2' else None)
        ref=c.read(OLD/'episodes/A_eval.2h.json')
        assert z['trace_hash']==ref['trace_hash'] and z['metrics']['requests']==ref['metrics']['requests']
        check=c.safety_metrics(z['metrics'],ref['metrics']);c.write(ROOT/f'safety.{name}.json',check)
        if check['stop']:raise c.SafetyStop('Fixed validation >10% or reliability safety stop '+name)
        if stage!='DS2':
            best=ROOT/'best.json'
            if not best.exists() or z['metrics']['reward_sum']>=c.read(best)['reward_sum']:
                e.save(L,'best',selected_validation=name);c.write(best,dict(run=name,reward_sum=z['metrics']['reward_sum']))
        return
    if name.startswith('test.'):
        _,model,policy=name.split('.');L,_=e.load(model)
        z=e.long_episode(L,case(p,'test'),name,False,'2h' if policy=='2h' else None)
        first=ROOT/'episodes/test.mature.2h.json'
        if first.exists():
            ref=c.read(first);q=lambda x:[[r[k] for k in ('id','arrival','service','access')] for r in x['ledger']]
            assert q(z)==q(ref),'Fresh evaluation request stream mismatch'
        return
    raise ValueError(name)


def report(p):
    from scripts.exp105_report import generate
    generate(p)


def run(p):
    e=c.Engine(ROOT,p)
    jobs=['entry_smoke','T1','val.T1','DS2','val.DS2','T2','val.T2']+['test.'+x for x in p['evaluation_matrix']]
    with run_lock(ROOT):
        try:
            for job in jobs:
                path=ROOT/f'logs/{job}.log';tick=time.perf_counter()
                with path.open('a',encoding='utf8') as log:
                    child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',job],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'progress.json',dict(status='running',job=job,pid=child.pid,at=c.now().isoformat()))
                    print(c.now().isoformat(),job,'PID',child.pid,flush=True);child.wait()
                e.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-tick,exit_code=child.returncode))
                if child.returncode:raise RuntimeError('Worker stopped '+job+'; no automatic retry')
                report(p)
                seconds=[]
                for f in (ROOT/'compact').glob('*.json'):
                    z=c.read(f);seconds.append(z['seconds']/len(z['rows']))
                if seconds:
                    remaining=max(0,p['planned_gs']-e.budget()['completed']);rate=sum(seconds)/len(seconds)
                    eta=dict(at=c.now().isoformat(),remaining_planned_gs=remaining,observed_seconds_per_gs=rate,
                        low=(c.now()+timedelta(seconds=remaining*rate*.85+60)).isoformat(),high=(c.now()+timedelta(seconds=remaining*rate*1.7+180)).isoformat())
                    c.write(ROOT/'eta.json',eta);print('Beijing ETA',eta['low'],eta['high'],flush=True)
            status='completed'
        except Exception:
            status='stopped_or_incomplete';c.write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,pid=None,at=c.now().isoformat()))
        c.write(ROOT/'completion_receipt.json',dict(status=status,budget=e.budget(),at=c.now().isoformat(),elapsed_seconds=(c.now()-datetime.fromisoformat(p['started'])).total_seconds(),from_zero_long_training_executed=False))
        report(p)


def backup():
    files=list(Path('scripts').glob('exp105_*.py'))+list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for folder in ('compact','updates','figures','logs'):files+=list((ROOT/folder).glob('*'))
    smoke=ROOT/'entry_smoke'
    files+=list(smoke.glob('*.json'))+list((smoke/'compact').glob('*.json'))+list((smoke/'updates').glob('*.jsonl'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','EXP105 complete bounded alternating learning and staged from-zero entry'],check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=180)
    c.write(ROOT/'backup_receipt.json',dict(commit=commit,pushed=True,at=c.now().isoformat()))


def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',default='all',choices=['all','register','worker','report','backup']);ap.add_argument('--job');a=ap.parse_args();p=register()
    if a.phase=='all':run(p)
    elif a.phase=='worker':worker(p,a.job)
    elif a.phase=='report':report(p)
    elif a.phase=='backup':backup()


if __name__=='__main__':main()
