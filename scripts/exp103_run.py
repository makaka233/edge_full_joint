"""EXP103 single-module continuation, exact EXP102 initial state and cases."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,subprocess,time,traceback
from datetime import timedelta
import numpy as np
import torch
from scripts import exp102_run as previous,exp100_joint as base,exp093_run as r
from edge_joint import joint_timing as joint
from edge_joint.adaptive_storage import publish,run_lock,random_state,restore_random

ROOT=Path('runs/results/EXP103');DOC=Path('research/EXP103');BRANCH='exp103-mature-update-isolation'
OLD=Path('runs/results/EXP102');read,write,sha,now=base.read,base.write,base.sha,base.now
base.ROOT=ROOT
digest=previous.digest_state

def register():
    if (ROOT/'protocol.json').exists():return read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True);(ROOT/'models').mkdir(exist_ok=True)
    old=read(OLD/'protocol.json');src=torch.load(OLD/'models/initial.pt',map_location='cpu',weights_only=False)
    assert src['identity']==r.fp(old) and src['state']['hashes']==old['initial_hashes']
    files=[OLD/'protocol.json',OLD/'models/initial.pt',OLD/'compact/eval.0.initial.2h.json',OLD/'compact/eval.1.A.2h.json',OLD/'compact/train.1.A.2h.json']
    files += [Path(f) for f in old['inputs']]
    for f,z in old['inputs'].items():assert sha(f)==z['sha256']
    deps=r.dependencies()
    for f in ('scripts/exp103_run.py','scripts/exp103_report.py','scripts/exp102_run.py','scripts/exp100_joint.py','scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py'):deps[f]=sha(f)
    p=dict(experiment='EXP103',base='22211bf2cb844797f4f5dee610e998564f21e5bb',branch=BRANCH,started=now().isoformat(),
      source_protocol=r.fp(old),initial_counts=old['initial_counts'],initial_hashes=old['initial_hashes'],
      candidate=old['candidate'],scales=old['scales'],cases=[c for c in old['cases'] if c['index']==0],
      inputs={str(f):dict(sha256=sha(f),bytes=f.stat().st_size) for f in files},dependencies=deps,
      arms=dict(D_only='learn D and existing baseline; freeze S online/target/optimizer/update count',S_only='learn S; freeze D/baseline/optimizers/EMA/update counts'),
      train=True,T='fixed2h, no T learning; same Gaussian draws and S epsilon as EXP102-A',
      budgets=dict(stage1=680,training=336,evaluation=336,smoke=8,conditional_repair=336,total_planned_if_repair=1016,hard_limit=1050,tail_stage1=32),
      thresholds=dict(degradation='either task mean >1.01*initial or reliability worsens; also report raw differences and P99',
       repair='only after module attribution plus concrete code/data mechanism evidence; one signed repair_registration before any repair physics; no automatic hyperparameter search'),
      reuse='EXP102 initial and A evaluation/trajectory reused exactly, no physical repeats',
      stopping='after stage1 report module attribution; do not auto-run repair on performance threshold alone',
      randomness='exact restored EXP102 initial drng/srng/global/T states; all EXTERNAL case keys unchanged',
      resume='atomic complete-episode state+result; unfinished attempts charged; no automatic retry')
    write(ROOT/'protocol.json',p)
    write(ROOT/'restore_audit.json',dict(verified=True,source_file=sha(OLD/'models/initial.pt'),counts=src['state']['steps'],hashes=src['state']['hashes'],old_protocol_verified=True))
    return p

def verify(p):
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    for f,z in p['inputs'].items():assert sha(f)==z['sha256'],f
def load(p,arm,initial=False):
    f=ROOT/f'models/{arm}.last.pt'
    if initial or not f.exists():
        z=torch.load(OLD/'models/initial.pt',map_location='cpu',weights_only=False);assert z['identity']==p['source_protocol']
    else:
        z=torch.load(f,map_location='cpu',weights_only=False);assert z['identity'] in (r.fp(p),p.get('predecessor_identity')) and z['arm']==arm
    L=joint.Learners(20261113,p['scales']);L.restore(z['state']);return L
def frozen(L,arm):
    if arm=='D_only':return digest(dict(s=L.s.state_dict(),T={k:L.t.state()[k] for k in ('online','target','optimizer','replay','sampling')}))
    return digest(dict(d=L.d.state_dict(),opt=L.dopt.state_dict(),gate=L.gate.state_dict(),gopt=L.gopt.state_dict(),offset=L.offset,
                       D=L.d_updates,V=L.value_updates,T={k:L.t.state()[k] for k in ('online','target','optimizer','replay','sampling')}))
def case(p,part):return next(c for c in p['cases'] if c['part']==part)
def emit(p,name,engineering=False):
    fn=base.emitter(name,engineering)
    def f(kind,z):
        if kind=='physical_start':assert base.counts()['attempted']<p['budgets']['stage1'],'EXP103 stage1 physical budget'
        fn(kind,z)
    return f
def job(p,name):
    verify(p)
    if name=='smoke':
        if (ROOT/'smoke.json').exists():return
        L=load(p,'S_only',True);before=frozen(L,'S_only');counts=L.counts()
        z=joint.run_episode(p,case(p,'smoke'),L,True,'2h',emit(p,name,True),stop_after=8,learn_t=False,freeze_t_replay=True,learn_d=False,learn_s=True)
        assert frozen(L,'S_only')==before
        delta={k:L.counts()[k]-counts[k] for k in ('D','baseline','S','T')};assert delta==dict(D=0,baseline=0,S=64,T=0)
        publish(ROOT/'models/smoke_discarded.pt',dict(identity=r.fp(p),state=L.state()))
        other=joint.Learners(20261113,p['scales']);other.restore(torch.load(ROOT/'models/smoke_discarded.pt',weights_only=False)['state'])
        assert digest(other.state())==digest(L.state())
        write(ROOT/'smoke.json',dict(result=z,updates=delta,frozen_verified=True,restore_verified=True));return
    phase,arm=name.split('.');f=ROOT/f'episodes/{name}.json';checkpoint=ROOT/f'models/{arm}.last.pt'
    if phase=='train' and checkpoint.exists():
        z=torch.load(checkpoint,map_location='cpu',weights_only=False);assert z['identity'] in (r.fp(p),p.get('predecessor_identity'))
        if not f.exists():base.publish_result(p,name,z['result'])
        return
    if f.exists():assert read(f)['protocol'] in (r.fp(p),p.get('predecessor_identity'));return
    L=load(p,arm,initial=phase=='train');assert L.episodes==(0 if phase=='train' else 1)
    before=frozen(L,arm);counts=L.counts();state_hash=digest(L.state());evaluation_rng=random_state();evaluation_actions=L.s.actions
    z=joint.run_episode(p,case(p,'train' if phase=='train' else 'evaluation'),L,phase=='train','2h',emit(p,name),
        learn_t=False,freeze_t_replay=True,learn_d=arm=='D_only',learn_s=arm=='S_only',audit_candidate_gradients=phase=='train' and arm=='D_only')
    assert frozen(L,arm)==before
    delta={k:L.counts()[k]-counts[k] for k in ('D','baseline','S','T')};z['new_updates']=delta;z['frozen_state_verified']=True
    if phase=='train':
        assert delta==dict(D=21 if arm=='D_only' else 0,baseline=21 if arm=='D_only' else 0,S=1344 if arm=='S_only' else 0,T=0)
        old=read(OLD/'compact/train.1.A.2h.json');assert z['trace_hash']==old['trace_hash']
        # First batch starts at exactly the same state; only its parameter-update mask differs.
        for a,b in zip(z['rows'][:8],old['rows'][:8]):
            for k in ('trace_sha256','active_matrix','d_latent'):assert a[k]==b[k],k
        key='D' if arm=='D_only' else 'S_online'
        assert z['updates'][0]['after'][key]==old['updates'][0]['after'][key]
        z['first_batch_matches_EXP102_A']=True
        publish(checkpoint,dict(identity=r.fp(p),arm=arm,state=L.state(),result=z))
    else:
        # S.actions counts inference calls even at epsilon=0; isolate this evaluation-only counter.
        L.s.actions=evaluation_actions;restore_random(evaluation_rng)
        assert digest(L.state())==state_hash
        assert z['trace_hash']==read(OLD/'compact/eval.0.initial.2h.json')['trace_hash']
    base.publish_result(p,name,z)

def report(p):
    from scripts.exp103_report import generate
    generate(p)
def backup():
    files=[Path(f) for f in ('scripts/exp103_run.py','scripts/exp103_report.py','edge_joint/joint_timing.py','scripts/exp100_joint.py')]
    files+=list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for folder in ('compact','updates','figures','logs'):files+=list((ROOT/folder).glob('*'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        z=subprocess.run(['git','commit','-m','EXP103 isolate mature D and S parameter updates'])
        if z.returncode and subprocess.run(['git','diff','--cached','--quiet']).returncode:raise RuntimeError('Commit failed')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=180)
    write(ROOT/'backup_receipt.json',dict(commit=commit,status='pushed',at=now().isoformat()))
def run(p):
    with run_lock(ROOT):
        status='running'
        try:
            jobs=['smoke','train.D_only','eval.D_only','train.S_only','eval.S_only']
            for i,name in enumerate(jobs):
                f=ROOT/f'logs/{name}.log';f.parent.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
                with f.open('a',encoding='utf8') as log:
                    child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',name],stdout=log,stderr=subprocess.STDOUT)
                    write(ROOT/'progress.json',dict(status='running',job=name,pid=child.pid,at=now().isoformat()))
                    print(now().isoformat(),name,child.pid,flush=True);child.wait()
                base.append(ROOT/'jobs.jsonl',dict(job=name,seconds=time.perf_counter()-tick,exit_code=child.returncode))
                if child.returncode:raise RuntimeError('Failed '+name)
                report(p)
                timings=[read(f)['seconds'] for f in (ROOT/'compact').glob('*.json')]
                if timings:write(ROOT/'eta.json',dict(at=now().isoformat(),low=(now()+timedelta(seconds=(4-i)*min(timings))).isoformat(),high=(now()+timedelta(seconds=(4-i)*max(timings)*1.4)).isoformat()))
            status='stage1_complete'
        except Exception:status='incomplete';write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=now().isoformat()))
        finally:
            write(ROOT/'progress.json',dict(status=status,at=now().isoformat(),pid=None))
            write(ROOT/'stage1_receipt.json',dict(status=status,budget=base.counts(),at=now().isoformat(),elapsed_seconds=(now()-__import__('datetime').datetime.fromisoformat(p['started'])).total_seconds()))
            report(p)
            try:backup()
            except Exception as exc:write(ROOT/'backup_error.json',dict(error=str(exc)))
def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',default='all',choices=['all','register','job','report','backup']);ap.add_argument('--job');args=ap.parse_args();p=register()
    if args.phase=='all':run(p)
    elif args.phase=='job':job(p,args.job)
    elif args.phase=='report':report(p)
    elif args.phase=='backup':backup()
if __name__=='__main__':main()
