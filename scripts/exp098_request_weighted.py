"""EXP098 reward revision. Separate identity/output; fresh parameters, no old replay."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,subprocess,time,traceback
from datetime import datetime,timedelta
from types import SimpleNamespace
import numpy as np
import torch
from scripts import exp098_run as base
from scripts.exp098_run import r
from edge_joint.adaptive_storage import run_lock
from edge_joint.request_reward import request_reward,released_reward
from edge_joint.scratch_joint import returns_n
from edge_joint.adaptive_training import request_metrics,decode_placement
from edge_joint.adaptive_physics import switch_cost

ROOT=Path('runs/results/EXP098_request_weighted');DOC=Path('research/EXP098')
START='2026-11-30T21:32:11+08:00'
def setup():base.ROOT=ROOT;base.DOC=DOC
def used():return max(0,(datetime.now().astimezone()-datetime.fromisoformat(START)).total_seconds())

def register():
    setup();ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'protocol.json').exists():return r.read(ROOT/'protocol.json')
    old=r.read('runs/results/EXP098/protocol.json');stopped=r.read('runs/results/EXP098/sessions.json')
    assert stopped['status']=='stopped_by_user'
    cases=[dict(id=f'{part}.{i:02d}',part=part,index=i,seed=20261113,slots=168,split=split,
        **{k:r.stable_seed('EXP098-request-weighted-v1',part,i,k) for k in ('population','scene','decoder','d_noise')})
        for part,n,split in [('train',32,'train'),('validation',1,'fixed'),('test',3,'holdout')] for i in range(n)]
    prior_keys=set()
    def scan(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','d_noise') and isinstance(x,int):prior_keys.add(x)
                scan(x)
        elif isinstance(v,list):
            for x in v:scan(x)
    for n in range(93,99):
        for name in ('protocol.json','learning_plan.json'):
            p=Path(f'runs/results/EXP{n}/{name}')
            if p.exists():scan(r.read(p))
    keys=[c[k] for c in cases for k in ('population','scene','decoder','d_noise')]
    assert len(set(keys))==len(keys) and not set(keys)&prior_keys
    # Rule sealed in REQUEST_WEIGHTED_PROTOCOL.md before looking at any performance.
    r.write(ROOT/'reference_rule.json',dict(cases=cases,rule='mean conditional expected arrivals over 32 registered train episodes x 168 steps; no arrivals sampled',at=r.now()))
    counts=[];nominal=[];details=[];tick=time.perf_counter()
    for c in [c for c in cases if c['part']=='train']:
        e=r.world(c,old['candidate']);nominal.append(e.w.c.users*e.w.c.user_rate)
        values=[]
        for p in range(168):
            expected=float(e.w.expected_counts(p*24,(p+1)*24).sum());values.append(expected)
            assert np.isclose(expected,24*e.w.rates(0).sum())
            if p<167:e.w.advance()
        counts.extend(values);details.append(dict(case=c['id'],expected_counts=values))
    nref=float(np.mean(counts));assert nref>0 and np.isfinite(nref)
    reference=dict(N_ref=nref,units='requests per 24-second environment step',nominal_rate_requests_per_second=nominal[0],
        nominal_step_requests=24*nominal[0],conditional_expected_count_range=[min(counts),max(counts)],
        number_training_steps=len(counts),macro_only_seconds=time.perf_counter()-tick,physical_steps=0,
        details=details,source_hashes={f:r.digest(f) for f in ['configs/exp093_environment.json','configs/experiment.json','edge_d/calibrated_demand.py','edge_d/long_demand.py','edge_d/_engine/dynamic.py','comparison/monolithic_service/environment.py']})
    r.write(ROOT/'reference_request_count.json',reference)
    plan=dict(old);plan.update(baseline=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),cases=cases,
        revision='request-weighted-v1',reward_mode='request_sum',N_ref=nref,selection_metric='reward_train_sum',
        prior_active_seconds=old['prior_active_seconds']+stopped['active_seconds'],
        revision_active_limit=3600-stopped['active_seconds'],old_experiment_seconds=stopped['active_seconds'],
        implementation_started=START,reference_manifest=r.digest(ROOT/'reference_request_count.json'),
        short_trial=True,tests_deferred=True,additional_validation='one terminal short-trial checkpoint; diagnostic only')
    r.write(ROOT/'protocol.json',plan)
    r.write(ROOT/'old_experiment_manifest.json',dict(status='partial stopped original objective',
        files={str(p):dict(bytes=p.stat().st_size,sha256=r.digest(p)) for p in [Path('runs/results/EXP098/last.pt'),Path('runs/results/EXP098/best.pt'),Path('runs/results/EXP098/updates.jsonl'),Path('runs/results/EXP098/STOPPED_BY_USER.json')]}))
    return plan

def checks(plan):
    setup()
    if (ROOT/'checks.json').exists():return
    base.audit(plan)
    P=100*.8+900*.4;assert P==440 and P/1000==.44
    nref=plan['N_ref'];costs=[.2,.3,.4];pvals=[80.,360.,5.]
    rewards=[request_reward(P,C,nref) for P,C in zip(pvals,costs)]
    credit=[-.2,request_reward(80,.3,nref),request_reward(365,.4,nref)]
    assert np.isclose(sum(rewards),sum(credit))
    early=SimpleNamespace(id=1,arrival=SimpleNamespace(time=23.),finish=None)
    late=SimpleNamespace(id=2,arrival=SimpleNamespace(time=23.),finish=34.)
    row=dict(period=1,score_deadline=32.,**request_metrics([early],32,10))
    blocked=False
    try:released_reward(.2,[row],nref,24.)
    except ValueError:blocked=True
    assert blocked
    early.finish=25.;row.update(request_metrics([early,late],32,10))
    assert row['completed']==1 and row['censored']==1 and np.isclose(sum(row['penalized_delays']),21.)
    released= released_reward(.2,[row],nref,48.)[0]
    assert np.isclose(released,request_reward(21.,.2,nref)) and late.finish==34.
    a=base.Learner(plan);before=a.hashes();e=r.world(plan['cases'][0],plan['candidate']);e.old=np.zeros((28,32),bool)
    state=base.state_before(e,None,dict(previous=None),1,a.d)
    mean=a.d.mean_from_features(state['f']);z=mean.detach()+torch.tensor(np.random.default_rng(123).normal(0,.5,92),dtype=torch.float32)
    candidate=decode_placement(a.cfg,e,z.numpy(),plan['cases'][0]['decoder']).matrix
    assert candidate.any(1).all() and np.all(candidate.T@e.spec<=e.capacity+1e-8)
    noop=switch_cost(e,candidate,candidate);changed=switch_cost(e,np.zeros_like(candidate),candidate)
    assert noop==0 and changed>=0
    assert np.isclose(request_reward(P,1.+changed,nref)-request_reward(P,1.,nref),-changed)
    # Discarded optimizer copies: actual gradient propagation using the revised numerator.
    xs=torch.stack([state['x']]*8);new_reward=request_reward(80.,.2,nref)
    with torch.no_grad():targets=returns_n([new_reward]*8,float(a.v(state['x'])));adv=targets-a.v(xs)
    lp=torch.distributions.Normal(mean,.5).log_prob(z).sum();loss=-(lp*adv.detach()).mean()
    a.dopt.zero_grad();loss.backward();dg=torch.nn.utils.clip_grad_norm_(a.d.parameters(),5.);a.dopt.step()
    vl=((a.v(xs)-targets.detach())**2).mean();a.vopt.zero_grad();vl.backward();vg=torch.nn.utils.clip_grad_norm_(a.v.parameters(),5.);a.vopt.step()
    for i in range(64):a.t.add([0.]*54,i%2,new_reward,[0.]*54,True,i)
    tlog=a.t.update();assert np.isclose(tlog['target_mean'],new_reward,atol=1e-5)
    assert all(a.hashes()[k]!=before[k] for k in ('D','V','T'))
    assert a.hashes()['S_online']==before['S_online']
    r.write(ROOT/'checks.json',dict(at=r.now(),A=dict(P=P,N=1000,mean=.44),B=dict(rewards=rewards,credits=credit,sum=sum(rewards)),
        C=dict(future_blocked=blocked,penalized_sum=21,completed=1,censored=1,late_finish_retained=34),
        D=dict(reward=new_reward,actor_grad=float(dg),value_grad=float(vg),targets=targets.tolist(),T=tlog,changed_parameters=['D','V','T'],engineering_optimizer_steps=3,discarded=True),
        E=dict(noop_fee=noop,changed_fee=changed,action_override=False),physical_steps=0))
    manifest=r.read(ROOT/'execution_manifest.json');manifest['dependencies'][__file__.replace('\\','/') if not Path(__file__).is_absolute() else 'scripts/exp098_request_weighted.py']=r.digest(__file__)
    r.write(ROOT/'execution_manifest.json',manifest)

def report(plan):
    from scripts.exp098_request_report import report as build
    build(plan)

def backup():
    files=[Path('scripts/exp098_run.py'),Path(__file__),Path('scripts/exp098_request_report.py'),Path('edge_joint/request_reward.py'),Path('edge_joint/scratch_joint.py'),
        DOC/'REQUEST_WEIGHTED_PROTOCOL.md',DOC/'AI_RESEARCH_REVIEW_REQUEST_WEIGHTED.md',*ROOT.glob('*.json'),*ROOT.glob('*.jsonl')]
    for sub in ('compact','figures'):files+=list((ROOT/sub).glob('*'))
    def git(*a):return subprocess.run(['git',*a],check=True,capture_output=True,text=True,timeout=45)
    git('add','-f',*[str(p) for p in files if p.exists()]);git('commit','-m','EXP098 revise request-weighted reward and archive bounded fresh training')
    sha=git('rev-parse','HEAD').stdout.strip();git('push','-u','origin','exp098-request-weighted-reward')
    r.write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha))

def all_phases(plan):
    setup()
    with run_lock(ROOT):
        status='running';limit=plan['revision_active_limit']
        def accounting(**kw):
            r.write(ROOT/'sessions.json',dict(status=status,active_seconds=used(),old_active_seconds=plan['old_experiment_seconds'],at=r.now(),**kw))
        def run(name):
            remaining=limit-used()-150
            if remaining<30:raise RuntimeError('Short trial budget exhausted')
            log=ROOT/f'logs/{name.replace(":",".")}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf8') as out:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',name],stdout=out,stderr=subprocess.STDOUT)
                print(r.now(),name,'PID',child.pid,'remaining_seconds',round(remaining),flush=True)
                end=time.perf_counter()+remaining
                while child.poll() is None:
                    accounting(job=name,pid=child.pid)
                    if time.perf_counter()>end:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True);raise TimeoutError(name)
                    time.sleep(2)
                if child.returncode:raise RuntimeError(f'Failed {name}; inspect {log}')
        try:
            checks(plan);a=base.load(plan);n=a.episodes;del a
            if n==0:run('validation:0')
            if not (ROOT/'training_stop.json').exists():
                for i in range(n,32):
                    files=list((ROOT/'compact').glob('*.json'));vals=[r.read(f) for f in files]
                    train_secs=[v['seconds'] for v in vals if v['train']];eval_secs=[v['seconds'] for v in vals if not v['train']]
                    t_est=max([450.]+train_secs[-2:]);e_est=max([120.]+eval_secs)
                    remaining=limit-used();need=t_est*1.25+e_est*1.25+240
                    if remaining<need:
                        r.write(ROOT/'training_stop.json',dict(at=r.now(),completed_episodes=i,reason='confirmed one-hour cumulative short trial',remaining=remaining,next_episode_and_evaluation_need=need));break
                    run(f'train:{i}')
                    if i+1 in base.CHECKS:run(f'validation:{i+1}')
                    r.write(ROOT/'estimate.json',dict(at=r.now(),remaining_seconds=max(0,limit-used()),
                        latest_finish=(datetime.fromisoformat(START)+timedelta(seconds=limit)).isoformat(),train_seconds=t_est,evaluation_seconds=e_est))
                else:r.write(ROOT/'training_stop.json',dict(completed_episodes=32,reason='full planned training completed'))
            a=base.load(plan);n=a.episodes;del a
            if not (ROOT/f'compact/validation.{n:02d}.json').exists():run(f'validation:{n}')
            status='short_trial_complete_full_plan_incomplete'
        except Exception:
            status='incomplete';r.write(ROOT/'error.json',dict(at=r.now(),trace=traceback.format_exc()));print(traceback.format_exc(),flush=True)
        finally:
            accounting();report(plan)
            try:backup()
            except Exception as e:r.write(ROOT/'backup_error.json',dict(at=r.now(),error=str(e)))
            accounting();report(plan)

def main():
    torch.set_num_threads(1);p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','register','check','job','report','backup'],default='all');p.add_argument('--job');args=p.parse_args()
    plan=register()
    if args.phase=='all':all_phases(plan)
    elif args.phase=='check':checks(plan)
    elif args.phase=='job':base.job(plan,args.job)
    elif args.phase=='report':report(plan)
    elif args.phase=='backup':backup()

if __name__=='__main__':main()
