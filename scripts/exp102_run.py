"""EXP102: bounded mature D/S/T continuation; no new optimizer or reward."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time,subprocess,traceback,hashlib
from datetime import timedelta
from dataclasses import asdict
import numpy as np
import torch
from scripts import exp100_joint as base,exp100_run as timing_source,exp093_run as r
from edge_joint import joint_timing as joint
from edge_joint.inventory_joint import restore_replay
from edge_joint.adaptive_storage import publish,restore_random,run_lock

ROOT=Path('runs/results/EXP102');DOC=Path('research/EXP102');BRANCH='exp102-mature-joint-validation';SEED=20261113
DS=Path('runs/results/EXP093/seed20261113/resume_latest.pt')
TS=Path('runs/results/EXP100/models/fixed_lambda.last.pt')
read,write,sha,now=base.read,base.write,base.sha,base.now
base.ROOT=ROOT
def key(*v):return r.stable_seed('EXP102-v1',*v)
def digest_state(x):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,torch.Tensor):h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):add(k);add(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(str(len(v)).encode())
            for z in v:add(z)
        else:h.update(repr(v).encode())
    add(x);return h.hexdigest()

def source(p):
    d=torch.load(DS,map_location='cpu',weights_only=False);t=torch.load(TS,map_location='cpu',weights_only=False)
    old=read('runs/results/EXP100/protocol.json');assert t['identity']==timing_source.identity(old,'fixed_lambda')
    L=joint.Learners(SEED,p['scales'])
    cfg=asdict(L.cfg)
    # EXP093 suppressed its generic runner's evaluation cadence; EXP102 has an explicit matrix.
    differences={k:(v,d['config'].get(k)) for k,v in cfg.items() if d['config'].get(k)!=v}
    assert set(differences)<= {'eval_every'},differences
    L.d.load_state_dict(d['d']);L.s.load_state_dict(d['s']);L.s.actions=d['s_actions']
    L.dopt.load_state_dict(d['d_optimizer']);L.gate.load_state_dict(d['gate']);L.gopt.load_state_dict(d['gate_optimizer'])
    restore_replay(L.sreplay,d['replay']);L.offset=torch.tensor(d['d_credit_offset'],dtype=torch.float32)
    L.t.restore(t['agent']);assert timing_source.ahash(L.t)==t['hash'] and L.t.lam==1 and L.t.arm=='B'
    assert all(len(o.state)>0 for o in (L.dopt,L.gopt,L.s.optimizer,L.t.optimizer))
    L.steps=d['episode']*d['config']['periods'];L.episodes=0;L.d_updates=d['d_updates'];L.value_updates=d['d_updates']
    # Original global RNG and T RNG restored; new stage's independent D/replay streams explicitly registered.
    L.drng=np.random.default_rng(key('D_sampling'));L.srng=np.random.default_rng(key('S_sampling'));restore_random(d['rng'])
    for a,b in [(L.dopt.state_dict(),d['d_optimizer']),(L.gopt.state_dict(),d['gate_optimizer']),
                (L.s.state_dict(),d['s']),(L.t.state(),t['agent'])]:assert digest_state(a)==digest_state(b)
    return L

def register():
    if (ROOT/'protocol.json').exists():return read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True);(ROOT/'models').mkdir(exist_ok=True)
    old=read('runs/results/EXP100/protocol.json');proof=read('runs/results/EXP093/seed20261113/proof.json')
    assert sha(DS)==proof['files']['resume_latest']
    manifest=read('runs/results/EXP100/local_manifest.json');assert sha(TS)==manifest[str(TS)]['sha256']
    inputs={str(f):dict(sha256=sha(f),bytes=f.stat().st_size) for f in (DS,TS,Path('runs/results/EXP100/protocol.json'),Path('runs/results/EXP093/seed20261113/proof.json'))}
    used=set()
    def visit(v):
        if isinstance(v,dict):
            for k,z in v.items():
                if k in ('population','scene','decoder') and isinstance(z,int):used.add(z)
                visit(z)
        elif isinstance(v,list):
            for z in v:visit(z)
    for f in ROOT.parent.glob('EXP*/protocol.json'):visit(read(f))
    for f in ROOT.parent.glob('EXP*/learning_plan.json'):visit(read(f))
    cases=[]
    for part,n,split in [('train',2,'train'),('evaluation',1,'holdout'),('smoke',1,'train')]:
        for i in range(n):
            c=dict(id=f'EXP102.{part}.{i}',seed=SEED,part=part,index=i,split=split,slots=168,
                   **{k:key(part,i,k) for k in ('population','scene','decoder')})
            for k in ('population','scene','decoder'):assert c[k] not in used;used.add(c[k])
            cases.append(c)
    deps=r.dependencies()
    for f in ('scripts/exp102_run.py','scripts/exp102_report.py','scripts/exp100_joint.py','scripts/exp100_run.py','scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py'):deps[f]=sha(f)
    p=dict(experiment='EXP102',base='73f1de507ac4c3d4f8dd1d7930b678ae38585332',started=now().isoformat(),branch=BRANCH,
      candidate=old['candidate'],scales=old['scales'],inputs=inputs,dependencies=deps,cases=cases,
      arms=dict(A='D/S update; fixed2h; T frozen',B='D/S update; mature T frozen',C='D/S/T update'),
      updates=dict(batch_steps=8,D_per_episode=21,S_per_episode=1344,T_C_per_episode=332),
      budgets=dict(first_stage=1688,first_limit=1704,total_planned_if_extended=3032,hard_limit=3100,smoke=8,tail_first=80,tail_extended=144),
      restore='complete DS resume and complete T last; no target/optimizer/baseline reset; DS global clock5040 continues; experiment episodes start0',
      randomness=dict(D_sampling=key('D_sampling'),S_sampling=key('S_sampling'),global_and_T='restored source states; identical across arms'),
      exploration='S=.05 after historical5040 steps; T=.05 after historical1336 decisions; same B/C; evaluation0',
      evaluation='one new common holdout case, initial2h/T, post A2h/B2h/BT/C2h/CT; reused at second checkpoint, not a fresh confirmatory test',
      stopping=dict(reliability='any post-evaluation censor/drop/terminal/severe above matching initial or completion rate lower => no expansion',
        stable='both task means <=1.01*matched initial; no reliability degradation',
        expand='all five post evaluations stable AND CT changes/switch below initial2h and total<=initial2h AND CT both means<=1.01*initial2h',
        collapse='any evaluation >1.10*matching initial mean: explicit collapse; no expansion; still complete planned stage1 comparisons'),
      no_reward_algorithm_physics_changes=True,gradient_audit='preclip additive D loss gradients grouped BOOT/KEEP/REDEPLOY; read-only',
      resume='complete episode transactions only; failed attempts charged; no automatic retry; no full staged training authorized',
      python=sys.version,torch=torch.__version__,threads=1)
    L=source(p);p['initial_counts']=L.counts();p['initial_hashes']=L.hashes()
    write(ROOT/'protocol.json',p);publish(ROOT/'models/initial.pt',dict(identity=r.fp(p),arm='initial',state=L.state()))
    restored=joint.Learners(SEED,p['scales']);restored.restore(L.state());assert digest_state(restored.state())==digest_state(L.state())
    # Reproduce saved real EXP100 observation Q under the source model, zero physics.
    errors=[];actions=[]
    for f in Path('runs/results/EXP100/compact').glob('*fixed_lambda*.json'):
        z=read(f)
        if z.get('train') or z.get('T_final')!=p['initial_hashes']['T']:continue
        rows=z.get('rows',[])
        for row in rows:
            obs=row.get('timing_observation');q=row.get('q_centered')
            if obs is None or q is None:continue
            if len(obs)==53:obs=obs+[(169-row['period'])/167]
            with torch.no_grad():actual=L.t.online(torch.tensor(obs,dtype=torch.float32)).numpy()
            errors.append(float(np.max(np.abs(actual-np.array(q)))))
            actions.append(int(actual.argmax())==row['t_action'])
        if errors:break
    assert len(errors)==167 and max(errors)<=1e-6 and all(actions),'Source checkpoint Q reproduction failed'
    # Exact restored tensors/optimizer/RNG remain the primary identity check; rows must be final checkpoint.
    write(ROOT/'restore_audit.json',dict(passed=True,counts=L.counts(),hashes=L.hashes(),
      DS_file=sha(DS),T_file=sha(TS),full_state_roundtrip=True,optimizer_states={k:len(v.state) for k,v in [('D',L.dopt),('baseline',L.gopt),('S',L.s.optimizer),('T',L.t.optimizer)]},
      Q_rows=len(errors),Q_max_error=max(errors) if errors else None,Q_actions_match=all(actions) if actions else None,
      source_target_preserved=True,old_experiment_episodes=630,new_episodes=0))
    return p

def verify(p):
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    for f,z in p['inputs'].items():assert sha(f)==z['sha256'],f
def load(p,arm):
    f=ROOT/f'models/{arm}.last.pt'
    if not f.exists():f=ROOT/'models/initial.pt'
    z=torch.load(f,map_location='cpu',weights_only=False);assert z['identity']==r.fp(p) and z['arm'] in (arm,'initial')
    L=joint.Learners(SEED,p['scales']);L.restore(z['state']);return L
def case(p,part,i=0):return next(c for c in p['cases'] if c['part']==part and c['index']==i)
def emitter(p,name,engineering=False):
    fn=base.emitter(name,engineering)
    def emit(k,z):
        if k=='physical_start':
            limit=p['budgets']['hard_limit'] if (ROOT/'extension_decision.json').exists() and read(ROOT/'extension_decision.json')['extend'] else p['budgets']['first_limit']
            assert base.counts()['attempted']<limit,'Physical attempt budget exhausted'
        fn(k,z)
    return emit
def job(p,name):
    verify(p)
    if name=='smoke':
        if (ROOT/'smoke.json').exists():return
        L=load(p,'initial');before=L.counts();z=joint.run_episode(p,case(p,'smoke'),L,True,'T',emitter(p,name,True),stop_after=8,audit_candidate_gradients=True)
        z['new_updates']={k:L.counts()[k]-before[k] for k in ('D','S','T')}
        assert z['new_updates']==dict(D=1,S=64,T=12)
        for u in z['updates']:assert np.isclose(u['D']['d_gradient'],u['D']['candidate_gradient_audit']['total_unclipped_norm'],rtol=1e-5,atol=1e-5)
        publish(ROOT/'models/smoke_discarded.pt',dict(identity=r.fp(p),arm='discarded',state=L.state()))
        other=joint.Learners(SEED,p['scales']);other.restore(torch.load(ROOT/'models/smoke_discarded.pt',weights_only=False)['state'])
        assert digest_state(other.state())==digest_state(L.state())
        z['restore_verified']=True;write(ROOT/'smoke.json',z);return
    phase,ep,arm,policy=name.split('.');ep=int(ep)
    f=ROOT/f'episodes/{name}.json';commit=ROOT/f'models/{arm}.last.pt'
    if phase=='train' and commit.exists():
        saved=torch.load(commit,map_location='cpu',weights_only=False)
        if saved['state']['episodes']>=ep:
            if not f.exists():base.publish_result(p,name,saved['episode_result'])
            return
    if phase!='train' and f.exists():assert read(f)['protocol']==r.fp(p);return
    L=load(p,arm);assert L.episodes==(ep-1 if phase=='train' else ep)
    before=L.counts();frozen=digest_state(L.t.state())
    z=joint.run_episode(p,case(p,'train',ep-1) if phase=='train' else case(p,'evaluation'),L,phase=='train',policy,
         emitter(p,name),learn_t=arm=='C',freeze_t_replay=arm!='C',audit_candidate_gradients=phase=='train')
    z['new_updates']={k:L.counts()[k]-before[k] for k in ('D','S','T')}
    if phase=='train':
        assert z['new_updates']==dict(D=21,S=1344,T=332 if arm=='C' else 0)
        if arm!='C':
            init=torch.load(ROOT/'models/initial.pt',map_location='cpu',weights_only=False)['state']['t']
            ts=L.t.state()
            for field in ('online','target','optimizer','replay','sampling'):assert digest_state(ts[field])==digest_state(init[field])
        publish(commit,dict(identity=r.fp(p),arm=arm,state=L.state(),episode_result=z))
    else:assert digest_state(L.t.state())==frozen
    base.publish_result(p,name,z)

def decision(p,ep):
    initial={k:read(ROOT/f'compact/eval.0.initial.{k}.json')['metrics'] for k in ('2h','T')}
    results={};stable=True
    for arm,policy in [('A','2h'),('B','2h'),('B','T'),('C','2h'),('C','T')]:
        z=read(ROOT/f'compact/eval.{ep}.{arm}.{policy}.json');m=z['metrics'];ref=initial[policy]
        reliable=all(m[k]<=ref[k] for k in ('censored','dropped','terminal','severe')) and m['completion_rate']>=ref['completion_rate'] and m['severe']==0 and ref['severe']==0
        delay=all(m[k]<=1.01*ref[k] for k in ('task_e2e','task_penalized'))
        results[arm+'.'+policy]=dict(stable=reliable and delay,reliable=reliable,delay_pass=delay,
          E2E_delta_pct=100*(m['task_e2e']/ref['task_e2e']-1),collapse=any(m[k]>1.10*ref[k] for k in ('task_e2e','task_penalized')))
        stable &= reliable and delay
    ct=read(ROOT/f'compact/eval.{ep}.C.T.json')['metrics'];ref=initial['2h']
    goal=all(ct[k]<=1.01*ref[k] for k in ('task_e2e','task_penalized')) and all(ct[k]<=ref[k] for k in ('censored','dropped','terminal','severe')) and ct['completion_rate']>=ref['completion_rate'] and ct['changes']<ref['changes'] and ct['switch']<ref['switch'] and ct['total']<=ref['total']
    return dict(episode=ep,groups=results,all_stable=bool(stable),C_goal=bool(goal),extend=bool(stable and goal and ep==1),
                reason='registered stability and deployment benefit gate; no alternate reward/seed search')

def report(p):
    from scripts.exp102_report import generate
    generate(p)
def backup():
    files=[Path(x) for x in ('scripts/exp102_run.py','scripts/exp102_report.py','edge_joint/joint_timing.py','edge_joint/adaptive_training.py')]
    files+=list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for folder in ('compact','updates','figures','logs'):files+=list((ROOT/folder).glob('*'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        result=subprocess.run(['git','commit','-m','EXP102 mature D/S/T controlled continuation'])
        if result.returncode and subprocess.run(['git','diff','--cached','--quiet']).returncode:raise RuntimeError('Commit failed with changes still staged')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=180)
    write(ROOT/'backup_receipt.json',dict(commit=commit,at=now().isoformat(),status='pushed'))

def run(p):
    with run_lock(ROOT):
        status='running'
        def execute(name):
            if (ROOT/'PAUSE_REQUESTED').exists():raise InterruptedError('Pause at complete episode boundary')
            f=ROOT/f'logs/{name}.log';f.parent.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
            with f.open('a',encoding='utf8') as log:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',name],stdout=log,stderr=subprocess.STDOUT)
                write(ROOT/'progress.json',dict(status='running',job=name,pid=child.pid,at=now().isoformat()))
                print(now().isoformat(),name,child.pid,flush=True);child.wait()
            base.append(ROOT/'jobs.jsonl',dict(job=name,seconds=time.perf_counter()-tick,exit_code=child.returncode))
            if child.returncode:raise RuntimeError('Failed '+name)
            report(p)
            times=[read(f)['seconds'] for f in (ROOT/'compact').glob('*.json')]
            if times:
                remaining=max(0,1688-base.counts()['completed'])/168
                write(ROOT/'eta.json',dict(at=now().isoformat(),stage1_low=(now()+timedelta(seconds=remaining*np.median(times))).isoformat(),stage1_high=(now()+timedelta(seconds=remaining*max(times)*1.5)).isoformat(),optional_extension_max_steps=1344))
        try:
            execute('smoke')
            for policy in ('2h','T'):execute('eval.0.initial.'+policy)
            for ep in (1,2):
                if ep==2 and not read(ROOT/'extension_decision.json')['extend']:break
                for a in 'ABC':execute(f'train.{ep}.{a}.'+('2h' if a=='A' else 'T'))
                for a,policy in [('A','2h'),('B','2h'),('B','T'),('C','2h'),('C','T')]:execute(f'eval.{ep}.{a}.{policy}')
                d=decision(p,ep);write(ROOT/('extension_decision.json' if ep==1 else 'final_decision.json'),d)
            status='complete'
        except Exception:status='incomplete';write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=now().isoformat()))
        finally:
            write(ROOT/'progress.json',dict(status=status,pid=None,at=now().isoformat()))
            write(ROOT/'final_receipt.json',dict(status=status,at=now().isoformat(),budget=base.counts(),elapsed_seconds=(now()-__import__('datetime').datetime.fromisoformat(p['started'])).total_seconds()))
            report(p)
            try:backup()
            except Exception as exc:write(ROOT/'backup_error.json',dict(error=str(exc),at=now().isoformat()))

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',default='all',choices=['all','register','job','report','backup','pause']);ap.add_argument('--job');a=ap.parse_args();p=register()
    if a.phase=='all':run(p)
    elif a.phase=='job':job(p,a.job)
    elif a.phase=='report':report(p)
    elif a.phase=='backup':backup()
    elif a.phase=='pause':write(ROOT/'PAUSE_REQUESTED',dict(at=now().isoformat()))
if __name__=='__main__':main()
