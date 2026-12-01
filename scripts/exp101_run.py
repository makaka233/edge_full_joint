"""EXP101: bounded causal diagnostics and two-arm short training, no reward search."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from copy import deepcopy
from datetime import timedelta
import argparse,json,subprocess,time,traceback
import numpy as np
import torch
from scripts import exp100_joint as base
from scripts import exp093_run as r
from edge_joint import joint_timing as joint
from edge_joint.adaptive_storage import publish,run_lock

ROOT=Path('runs/results/EXP101');DOC=Path('research/EXP101');BRANCH='exp101-joint-failure-audit'
SOURCE=Path('runs/results/EXP100_JOINT');SEEDS=(20261113,20261117)
read,write,sha,now=base.read,base.write,base.sha,base.now
base.ROOT=ROOT
def key(*v):return r.stable_seed('EXP101-v1',*v)
def modelpath(seed,arm):
    f=ROOT/'models';f.mkdir(parents=True,exist_ok=True);return f/f'{seed}.{arm}.last.pt'
def fresh(seed,p):return joint.Learners(seed,p['scales'])
def save(L,arm,p):publish(modelpath(L.seed,arm),dict(identity=r.fp(p),arm=arm,state=L.state()))
def load(seed,arm,p):
    L=fresh(seed,p);f=modelpath(seed,arm)
    if f.exists():
        z=torch.load(f,map_location='cpu',weights_only=False);assert z['identity']==r.fp(p) and z['arm']==arm;L.restore(z['state'])
    return L
def case(p,seed,part,i=0):return next(c for c in p['cases'] if c['seed']==seed and c['part']==part and c['index']==i)


def register():
    if (ROOT/'protocol.json').exists():return read(ROOT/'protocol.json')
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    old=read(SOURCE/'protocol.json');cases=[];used=set()
    def visit(z):
        if isinstance(z,dict):
            for k,v in z.items():
                if k in ('population','scene','decoder') and isinstance(v,int):used.add(v)
                visit(v)
        elif isinstance(z,list):
            for v in z:visit(v)
    for root in ROOT.parent.glob('EXP*'):
        for name in ('protocol.json','learning_plan.json','case_registry.json'):
            if (root/name).exists():visit(read(root/name))
    for seed in SEEDS:
        for part,n,split in [('cross',2,'holdout'),('train',3,'train'),('validation',1,'fixed'),('smoke',1,'train')]:
            for i in range(n):
                c=dict(id=f'{part}.{seed}.{i}',seed=seed,index=i,part=part,split=split,slots=168,**{k:key(seed,part,i,k) for k in ('population','scene','decoder')})
                for k in ('population','scene','decoder'):assert c[k] not in used;used.add(c[k])
                cases.append(c)
    inputs={}
    for seed in SEEDS:
        for f in [SOURCE/f'seed{seed}/last.pt',SOURCE/f'seed{seed}/initialization.json',
                  Path(f'runs/results/EXP093/seed{seed}/last.pt'),Path(f'runs/results/EXP093/seed{seed}/proof.json'),
                  Path(f'runs/results/EXP093/seed{seed}/fixed_summary.json'),Path(f'runs/results/EXP094/recovery.{seed}.json')]:
            inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        proof=read(f'runs/results/EXP093/seed{seed}/proof.json');assert sha(f'runs/results/EXP093/seed{seed}/last.pt')==proof['files']['last']
    deps=r.dependencies()
    for f in ['scripts/exp101_run.py','scripts/exp101_report.py','scripts/exp100_joint.py','scripts/exp093_learning.py','scripts/exp093_run.py','scripts/exp088_run.py','scripts/exp090_run.py']:
        deps[f]=sha(f)
    p=dict(experiment='EXP101',base='2b77cb8b361b5ab1ae871b87039690def26f019f',branch=BRANCH,started=now().isoformat(),
      wall_clock_limit=None,authorization='current no-wall-clock limit; finite registered diagnosis only; no sustained assistant monitoring',
      cases=cases,seeds=list(SEEDS),candidate=old['candidate'],scales=old['scales'],config=old['config'],inputs=inputs,dependencies=deps,
      cross=dict(A=['mature','mature'],B=['joint','mature'],C=['mature','joint'],D=['joint','joint']),
      controlled=dict(A='same random D/S, forced fixed2h, T not updated',B='same random D/S/T, learned T',episodes=3,steps_per_arm=504),
      fixed_checkpoints=[0,168,504],evaluation='initial 2h and T; after1/3 episodes A-2h,B-2h,B-T; common same-flow validation',
      budgets=dict(cross=2688,training=2016,evaluation=2688,smoke=16,total_planned=7408,extra_attempt_limit=168,physical_limit=7576,
                   formal_D=252,formal_S_max=16128,formal_T=1744,tail_seconds=352),
      paired='reuse both EXP094 p15 K/R recovery branches, same opening/candidate, KEEP continuation to p36; zero new paired physics',
      no_reward_modification=True,no_large_training=True,no_test_model_selection=True)
    write(ROOT/'protocol.json',p)
    for seed in SEEDS:
        a=fresh(seed,p);b=fresh(seed,p);assert a.hashes()==b.hashes()
        save(a,'A',p);save(b,'B',p)
        write(ROOT/f'initial.{seed}.json',dict(hashes=a.hashes(),counts=a.counts(),same_AB=True,trained_weights_loaded=False))
    return p


def verify(p):
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    for f,z in p['inputs'].items():assert sha(f)==z['sha256'],f


def audit(p):
    output={};scale=p['scales'];pair=[]
    for seed in SEEDS:
        fixed=read(f'runs/results/EXP093/seed{seed}/fixed_summary.json')
        summaries=[];rows=[];future=[];qvalues=[];exposure=[]
        L=fresh(seed,p);state=torch.load(SOURCE/f'seed{seed}/last.pt',map_location='cpu',weights_only=False)['state'];L.restore(state)
        for f in sorted((SOURCE/'compact').glob(f'train.{seed}.*.T.json')):
            z=read(f);rr=z['rows'];rows.extend(rr);summaries.append(dict(episode=z['case']['index']+1,metrics=z['metrics'],counts=z['counts']))
            for u in z['updates']:
                b=u['period'];observed=sum(.99**j*x['D_reward_causal'] for j,x in enumerate(rr[b:]))
                future.append(dict(episode=z['case']['index']+1,period=b,bootstrap=u['bootstrap'],observed_continuation=observed,
                    error=u['bootstrap']-observed,terminal=b==168,advantage_mae=u['D'].get('d_actor_advantage_mae'),
                    baseline_mae=u['D'].get('d_value_mae'),KEEP_candidates=u['KEEP_candidates']))
            for row in rr[1:]:
                q=row['q_centered'];qvalues.append(dict(episode=z['case']['index']+1,period=row['period'],step=row['actual_global_step'],
                  q_keep=q[0],q_R=q[1],delta=q[1]-q[0],action=row['t_action'],epsilon=row['t_epsilon'],explored=row['t_explored'],
                  D_version=row['updates_at_action']['D'],S_version=row['updates_at_action']['S'],T_version=row['updates_at_action']['T']))
        rowmap={x['actual_global_step']:x for x in rows}
        for i,t in enumerate(L.t.replay.data):
            # collection_step counts T decisions; never use it as environment-step clock.
            episode=i//167;gs=episode*168+t.period;row=rowmap[gs]
            with torch.no_grad():q=L.t.online(torch.tensor(t.obs,dtype=torch.float32)).tolist()
            assert row['t_action']==t.action and row['timing_observation']==t.obs
            exposure.append(dict(index=i,episode=episode+1,period=t.period,global_step=gs,collection_step=t.collection_step,
              age=t.age,action=t.action,exposures=L.t.exposures[i],D_version=row['updates_at_action']['D'],S_version=row['updates_at_action']['S'],
              D_version_age=L.d_updates-row['updates_at_action']['D'],Q_last_keep=q[0],Q_last_R=q[1],delta_last=q[1]-q[0],
              cost=t.cost,released_P=t.released_P,released_N=t.released_N))
        recovery=read(f'runs/results/EXP094/recovery.{seed}.json');arms={}
        flows=[[(v['id'],v['arrival'],v['service'],v['access']) for v in a['ledger']] for a in recovery['arms'].values()]
        assert flows[0]==flows[1]
        for action,z in recovery['arms'].items():
            rr=z['rows'];sub=[v for v in rr if v['period']>=14]
            # p14 old cohort may be affected by p15; p<14 already past deadline.
            cost=sum(v['holding_cost']+v['switch_cost'] for v in rr if v['period']>=15)
            P=sum(sum(v['penalized_delays']) for v in sub)
            legacy=sum(.99**(v['period']-15)*(v['reward_raw']+v['holding_cost']+v['switch_cost']) for v in sub)
            legacy-=sum(.99**(v['period']-15)*(v['holding_cost']+v['switch_cost']) for v in rr if v['period']>=15)
            arms[action]=dict(D_discounted=legacy,T_utility=-cost/scale['C0']-P/scale['P0'],cost=cost,P=P)
        pair.append(dict(seed=seed,opening=recovery['opening'],candidate=recovery['candidate'],source_prefix_verified=recovery['source_prefix_verified'],
          arms=arms,delta_D=arms['1']['D_discounted']-arms['0']['D_discounted'],delta_T=arms['1']['T_utility']-arms['0']['T_utility'],
          opposite_ordering=(arms['1']['D_discounted']-arms['0']['D_discounted'])*(arms['1']['T_utility']-arms['0']['T_utility'])<0,
          limitation='two observed old p15 openings; not optimal Q; horizon36 differs from training168; old p14 credit counted once'))
        output[str(seed)]=dict(original_fixed=fixed,joint_train=summaries,bootstrap=future,Q=qvalues,replay=exposure,
            current_hashes=L.hashes(),replay_size=len(exposure),replay_version_field=False,version_reconstruction='row updates_at_action + episode/period',
            mean_D_penalty_coefficient=float(np.mean([10/x['requests'] for x in rows if x['requests']])),T_cost_equivalent_P_coefficient=scale['C0']/scale['P0'])
    write(ROOT/'historical_audit.json',output);write(ROOT/'same_state_objective_orders.json',pair)
    write(ROOT/'code_audit.json',dict(facts=[
      'D: original period-mean reward, gamma .99; causal prior-cohort delay/.99, terminal correction, 8-step bootstrap',
      'D: existing 12->32 fixed random hidden, trainable33-param value head, actor advantage subtracts persistent EMA per batch position',
      'S: stage negative elapsed time / latency_ref, masked Double DQN gamma .99, analytic resource prior; local signal not identical system objective',
      'T: cost/C0 + lambda*released_P/P0, gamma1, fixed b0, finite h, lambda1; all 5010 transitions retained per seed',
      'T replay contains no D/S version directly; complete old logs reconstruct versions; no age removal within20000 capacity',
      'EXP093:630 independent8-step finite episodes; joint:30 continuous168-step episodes,20 nonterminal batch bootstraps per episode',
      'S originally updates every physical step; joint collects then updates64 times per8step; exploration512 steps unchanged',
      'different targets and horizons confirmed; incompatibility causing failure NOT established by algebra alone'],
      missing=['No full historical in-episode simulator snapshots; cannot fork old p123 or reconstruct queue from compact.',
               'Observed future return comes from later changing D/S/T, not a true frozen-policy V target.'],
      sources=['edge_joint/joint_timing.py','edge_joint/adaptive_training.py','edge_joint/constrained_timing.py','edge_d/_engine/edge_rl/agents.py','edge_d/_engine/edge_rl/physics.py']))


def emit(run,engineering=False):
    fn=base.emitter(run,engineering)
    def callback(kind,z):
        if kind=='physical_start':assert base.counts()['attempted']<read(ROOT/'protocol.json')['budgets']['physical_limit']
        fn(kind,z)
    return callback


def worker(p,job):
    verify(p)
    if job=='audit':audit(p);return
    if job=='smoke':
        if (ROOT/'smoke.json').exists():return
        output={}
        for arm in ('A','B'):
            L=fresh(SEEDS[0],p);z=joint.run_episode(p,case(p,SEEDS[0],'smoke'),L,True,'2h' if arm=='A' else 'T',emit('smoke.'+arm,True),stop_after=8,learn_t=arm=='B')
            assert z['counts']['D']==1 and z['counts']['S']==64 and z['counts']['T']==0
            output[arm]=z
        write(ROOT/'smoke.json',dict(passed=True,arms=output,formal_initials_unchanged=True));return
    part,seed_,i_,arm=job.split(':');seed=int(seed_);i=int(i_);name=job.replace(':','.')
    dest=ROOT/'episodes'/f'{name}.json'
    if part!='train' and dest.exists():assert read(dest)['protocol']==r.fp(p);return
    if part=='cross':
        L=fresh(seed,p);old=torch.load(f'runs/results/EXP093/seed{seed}/last.pt',map_location='cpu',weights_only=False)
        new=torch.load(SOURCE/f'seed{seed}/last.pt',map_location='cpu',weights_only=False)['state']
        dsrc,ssrc=p['cross'][arm];L.d.load_state_dict(old['d'] if dsrc=='mature' else new['d'])
        if ssrc=='mature':L.s.online.load_state_dict(old['s_online']);L.s.target.load_state_dict(old['s_online'])
        else:L.s.load_state_dict(new['s'])
        z=joint.run_episode(p,case(p,seed,'cross',i),L,False,'2h',emit(name))
    elif part=='train':
        L=load(seed,arm,p)
        if L.episodes>i:return
        assert L.episodes==i
        z=joint.run_episode(p,case(p,seed,'train',i),L,True,'2h' if arm=='A' else 'T',emit(name),learn_t=arm=='B')
        assert L.d_updates==21*(i+1) and L.steps==168*(i+1)
        assert L.t.updates==(0 if arm=='A' else 208+332*i)
        base.publish_result(p,name,z);save(L,arm,p);return
    else:
        source,policy=arm.split('_');L=fresh(seed,p) if source=='initial' else load(seed,source,p)
        assert L.episodes==i
        z=joint.run_episode(p,case(p,seed,'validation'),L,False,'T' if policy=='T' else '2h',emit(name))
    base.publish_result(p,name,z)


def report(p):
    from scripts.exp101_report import generate
    generate(p)
def backup():
    files=[Path(x) for x in ('scripts/exp101_run.py','scripts/exp101_report.py','edge_joint/joint_timing.py')]
    files+=list(DOC.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for sub in ('compact','updates','logs','figures'):files+=list((ROOT/sub).glob('*'))
    subprocess.run(['git','add','-f','--',*[str(f) for f in files if f.is_file()]],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:subprocess.run(['git','commit','-m','EXP101 controlled joint-learning failure audit'],check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','push','-u','origin',BRANCH],check=True,timeout=180);write(ROOT/'backup_receipt.json',dict(commit=commit,at=now().isoformat()))
def run(p):
    with run_lock(ROOT):
        status='running'
        jobs=['audit','smoke']+[f'cross:{s}:{i}:{a}' for s in SEEDS for i in range(2) for a in 'ABCD']
        for s in SEEDS:
            jobs += [f'validation:{s}:0:initial_{a}' for a in ('2h','T')]
            for i in range(3):
                jobs += [f'train:{s}:{i}:{a}' for a in 'AB']
                if i+1 in (1,3):jobs += [f'validation:{s}:{i+1}:{a}' for a in ('A_2h','B_2h','B_T')]
        try:
            for idx,job in enumerate(jobs):
                if (ROOT/'PAUSE_REQUESTED').exists():raise InterruptedError('User pause requested')
                f=ROOT/'logs'/f'{job.replace(":",".")}.log';f.parent.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
                with f.open('a',encoding='utf8') as stream:
                    child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',job],stdout=stream,stderr=subprocess.STDOUT)
                    write(ROOT/'progress.json',dict(status='running',job=job,pid=child.pid,at=now().isoformat(),jobs_remaining=len(jobs)-idx))
                    print(now().isoformat(),job,child.pid,flush=True);child.wait()
                base.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-tick,exit_code=child.returncode))
                if child.returncode:raise RuntimeError('Failed '+job)
                if job.startswith('cross') or job.startswith('validation'):report(p)
                times=[read(x)['seconds'] for x in (ROOT/'compact').glob('*.json')]
                if times:write(ROOT/'eta.json',dict(at=now().isoformat(),finish_low=(now()+timedelta(seconds=(len(jobs)-idx-1)*float(np.median(times)))).isoformat(),finish_high=(now()+timedelta(seconds=(len(jobs)-idx-1)*max(times)*1.4)).isoformat()))
            status='complete'
        except Exception:
            status='incomplete';write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=now().isoformat()))
        finally:
            write(ROOT/'progress.json',dict(status=status,pid=None,job=None,at=now().isoformat()))
            write(ROOT/'final_receipt.json',dict(status=status,budget=base.counts(),at=now().isoformat(),elapsed_seconds=(now()-__import__('datetime').datetime.fromisoformat(p['started'])).total_seconds()))
            report(p)
            try:backup()
            except Exception as e:write(ROOT/'backup_error.json',dict(error=str(e)))
def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',default='all',choices=['all','register','job','report','backup','pause']);ap.add_argument('--job');a=ap.parse_args();p=register()
    if a.phase=='all':run(p)
    elif a.phase=='job':worker(p,a.job)
    elif a.phase=='report':report(p)
    elif a.phase=='backup':backup()
    elif a.phase=='pause':write(ROOT/'PAUSE_REQUESTED',dict(at=now().isoformat()))
if __name__=='__main__':main()
