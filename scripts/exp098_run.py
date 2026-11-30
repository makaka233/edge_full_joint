"""EXP098: random initialization, continuous 8-step joint updates, bounded execution."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,os,subprocess,time,traceback,platform
from copy import deepcopy
from dataclasses import asdict,replace
from datetime import datetime,timedelta
import numpy as np
import torch
from scripts import exp093_run as r,exp088_run as physics
from scripts.exp093_learning import attach_real_completions
from scripts.exp090_run import statistics
from edge_joint.adaptive_training import components,macro_state
from edge_joint.joint_collection import proposal,advance
from edge_joint.scratch_joint import Timing,Value,MacroValue,StageSink,returns_n
from edge_joint.request_reward import request_reward,released_reward
from edge_joint.adaptive_storage import publish,random_state,restore_random,run_lock
from edge_d._engine.edge_rl.replay import SReplay

ROOT=Path('runs/results/EXP098');DOC=Path('research/EXP098');H=168
CHECKS=[0,4,8,12,16,20,24,32]
POLICIES=['initial','last','last_2h','last_24h','original_2h']
START='2026-11-30T20:41:22+08:00'
REFERENCE=Path('runs/results/EXP093/seed20261113/resume_latest.pt')
REFERENCE_SHA='f76517797c38f060ed2c629aec72ffce2c5f7a5d4806103bef9ed50a5e178930'

def key(*a):return r.stable_seed('EXP098-v1',*a)
def append(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
def cfg(seed=20261113):return replace(r.settings(seed),periods=H,gamma=1.,freeze_ds=True,d_lr=3e-4)
def fingerprint(d,s,v,t):
    return dict(**r.hashes(d,s),V=r.old.weights_digest(v.state_dict()),T=r.old.weights_digest(t.online.state_dict()),T_target=r.old.weights_digest(t.target.state_dict()))

def elapsed(plan):
    session=ROOT/'sessions.json'
    if session.exists():
        z=r.read(session)
        if z.get('active_anchor'):
            return z['active_seconds']+max(0,(datetime.now().astimezone()-datetime.fromisoformat(z['active_anchor'])).total_seconds())
        return z['active_seconds']
    return max(0,(datetime.now().astimezone()-datetime.fromisoformat(START)).total_seconds())

def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'protocol.json').exists():return r.read(ROOT/'protocol.json')
    prior=r.read('runs/results/EXP097/protocol.json')['prior_active_seconds']+r.read('runs/results/EXP097/final_receipt.json')['active_seconds']
    cases=[dict(id=f'{part}.{i:02d}',part=part,index=i,seed=20261113,slots=H,split=split,
                **{n:key(part,i,n) for n in ('population','scene','decoder','d_noise')})
           for part,num,split in [('train',32,'train'),('validation',1,'fixed'),('test',3,'holdout')] for i in range(num)]
    prior_keys=set()
    def keys(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','d_noise') and isinstance(x,int):prior_keys.add(x)
                keys(x)
        elif isinstance(v,list):
            for x in v:keys(x)
    for n in range(93,98):
        for name in ('protocol.json','learning_plan.json','contract.json'):
            p=Path(f'runs/results/EXP{n}/{name}')
            if p.exists():keys(r.read(p))
    new=[c[n] for c in cases for n in ('population','scene','decoder','d_noise')]
    assert len(set(new))==len(new) and not set(new)&prior_keys
    plan=dict(baseline='5ef9463da195eac2b97fef7fcaf3bcee43364b51',cases=cases,checkpoints=CHECKS,
        candidate=r.read('runs/results/EXP093/learning_plan.json')['candidate'],configuration=asdict(cfg()),
        main_seed=20261113,T_seed=key('T'),V_seed=key('V'),S_sampling=key('S_sampling'),
        horizon=H,rollout=8,gamma=1.,delay_weight=10.,physical_limit=9576,planned_physical=9240,
        gradient_limits=dict(D=672,V=672,S=43008,T=10688),policies=POLICIES,
        prior_active_seconds=prior,total_time_limit=43200,implementation_started=START,
        reference=dict(path=str(REFERENCE),sha256=REFERENCE_SHA),
        checkpoint_contract='complete episode boundary only; replay/optimizers/RNG rolled back together on retry',
        python=sys.version,torch=torch.__version__,threads=1)
    r.write(ROOT/'protocol.json',plan)
    r.write(ROOT/'sessions.json',dict(active_seconds=elapsed(plan),active_anchor=r.now(),status='implementation',at=r.now()))
    return plan

class Learner:
    def __init__(self,plan):
        self.cfg=cfg(plan.get('main_seed',20261113));self.d,self.s,_,_,self.g,_=components(self.cfg)
        self.d.requires_grad_(True);self.s.online.requires_grad_(True)
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=3e-4)
        # Determine the full, uncompressed feature size without advancing physics.
        e=r.world(plan['cases'][0],plan['candidate']);e.old=np.zeros((e.K,e.N),bool)
        f=self.d.features(e);self.v_inputs=f.numel()+12
        if plan.get('value_baseline')=='existing_macro':
            self.v_inputs=12;self.v=MacroValue(self.g);self.d.value_input_macro=True
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(plan['V_seed']);self.v=Value(self.v_inputs)
        self.d_credit_offset=torch.zeros(8)
        self.vopt=torch.optim.Adam(self.v.parameters(),lr=1e-3)
        self.t=Timing(plan['T_seed']);self.sreplay=SReplay(25000,128)
        self.srng=np.random.default_rng(plan['S_sampling'])
        self.steps=self.episodes=self.D_updates=self.V_updates=0
        self.best_reward=None;self.best_episode=None
        assert all(p.requires_grad for p in self.v.parameters())
        assert self.s.updates==0 and self.t.updates==0 and len(self.sreplay)==len(self.t.replay)==0
        assert not self.dopt.state and not self.vopt.state and not self.t.optimizer.state and not self.s.optimizer.state
    def model(self):return self.cfg,self.d,self.s,self.g
    def counts(self):return dict(D=self.D_updates,V=self.V_updates,S=self.s.updates,T=self.t.updates)
    def hashes(self):return fingerprint(self.d,self.s,self.v,self.t)
    def state(self):
        return dict(d=self.d.state_dict(),s=self.s.state_dict(),gate=self.g.state_dict(),v=self.v.state_dict(),
            dopt=self.dopt.state_dict(),vopt=self.vopt.state_dict(),T=self.t.state(),sreplay=self.sreplay,
            srng=self.srng.bit_generator.state,s_actions=self.s.actions,rng=random_state(),d_credit_offset=self.d_credit_offset,
            meta={n:getattr(self,n) for n in ('steps','episodes','D_updates','V_updates','best_reward','best_episode','v_inputs')})
    def restore(self,z):
        for n in ('d','s','v','dopt','vopt'):getattr(self,n).load_state_dict(z[n])
        self.g.load_state_dict(z['gate']);self.t.restore(z['T']);self.sreplay=z['sreplay']
        self.srng.bit_generator.state=z['srng'];self.s.actions=z['s_actions']
        self.d_credit_offset=z.get('d_credit_offset',torch.zeros(8))
        for n,v in z['meta'].items():setattr(self,n,v)
        restore_random(z['rng'])
    def save(self,plan,name='last'):
        publish(ROOT/f'{name}.pt',dict(protocol=r.fp(plan),state=self.state(),hashes=self.hashes()))

def load(plan,initial=False):
    a=Learner(plan)
    if not initial and (ROOT/'last.pt').exists():
        z=torch.load(ROOT/'last.pt',map_location='cpu',weights_only=False);assert z['protocol']==r.fp(plan)
        a.restore(z['state']);assert a.hashes()==z['hashes']
    return a

def budget():
    p=ROOT/'physical_budget.json'
    return r.read(p) if p.exists() else dict(attempted=0,completed=0,events=0,tail_seconds=0,gradient_attempts=dict(D=0,V=0,S=0,T=0))
def physical(plan,run,p,start,**kw):
    b=budget()
    if start:
        assert b['attempted']<plan['physical_limit'],'Physical limit'
        b['attempted']+=1;b['tail_seconds']+=8 if p==H else 0
    else:b['completed']+=1;b['events']+=kw['events']
    r.write(ROOT/'physical_budget.json',b)
    z=dict(at=r.now(),run=run,period=p,start=start,**kw)
    append(ROOT/'attempts.jsonl',z);r.write(ROOT/'progress.json',z)
def reserve_gradients(plan,amounts):
    b=budget()
    for n,x in amounts.items():
        assert b['gradient_attempts'][n]+x<=plan['gradient_limits'][n],f'Gradient limit {n}'
        b['gradient_attempts'][n]+=x
    r.write(ROOT/'physical_budget.json',b)

@torch.no_grad()
def state_before(e,sim,ctx,p,d):
    e.w.t=(p-1)*24
    if sim is not None:e.old=sim.deployment.copy();sim.refresh_pressure()
    demand=e.w.node_demand();f=d.features(e).detach().clone()
    macro=macro_state(e,sim,demand,ctx['previous'],p-1,H)
    x=macro.clone() if getattr(d,'value_input_macro',False) else torch.cat((f.flatten(),macro))
    assert torch.isfinite(x).all()
    assert np.isclose(float(macro[-1]),(p-1)/H)
    return dict(f=f,x=x,macro=macro,macro_time=e.w.macro_time)

def update_batch(a,samples,next_state,sink,t_budget,plan,run,p):
    terminal=p==H
    t_budget=min(t_budget,plan.get('timing_updates_per_batch',t_budget))
    with torch.no_grad():
        bootstrap=0. if terminal else float(a.v(next_state['x']))
        targets=returns_n([s['reward'] for s in samples],bootstrap)
        xs=torch.stack([s['state']['x'] for s in samples]);old_values=a.v(xs);adv=(targets-old_values).detach()
    reserve_gradients(plan,dict(D=1,V=1,S=sink.budget,T=t_budget))
    logs=[]
    for s in samples:
        mean=a.d.mean_from_features(s['state']['f'])
        assert torch.allclose(mean.detach(),s['mean'],atol=1e-6,rtol=1e-5)
        logs.append(torch.distributions.Normal(mean,.5).log_prob(s['z']).sum())
    actor_adv=adv-a.d_credit_offset[:len(samples)] if plan.get('value_baseline')=='existing_macro' else adv
    loss=-(torch.stack(logs)*actor_adv).mean()
    a.dopt.zero_grad();loss.backward();dg=torch.nn.utils.clip_grad_norm_(a.d.parameters(),5.,error_if_nonfinite=True);a.dopt.step();a.D_updates+=1
    vl=torch.nn.functional.smooth_l1_loss(a.v(xs),targets.detach()) if plan.get('value_baseline')=='existing_macro' else ((a.v(xs)-targets.detach())**2).mean()
    a.vopt.zero_grad();vl.backward();vg=torch.nn.utils.clip_grad_norm_(a.v.parameters(),5.,error_if_nonfinite=True);a.vopt.step();a.V_updates+=1
    append(ROOT/'updates.jsonl',dict(run=run,period=p,role='D/V',D_update=a.D_updates,V_update=a.V_updates,
        actor_loss=float(loss.detach()),value_loss=float(vl.detach()),actor_grad=float(dg),value_grad=float(vg),
        bootstrap=bootstrap,terminal=terminal,advantages=adv.tolist(),targets=targets.tolist(),old_values=old_values.tolist(),
        actor_advantages=actor_adv.tolist(),baseline_offset=a.d_credit_offset.tolist(),
        sample_periods=[s['p'] for s in samples],sample_actions=[s['action'] for s in samples]))
    if plan.get('value_baseline')=='existing_macro':a.d_credit_offset[:len(samples)].lerp_(adv,1/16)
    append(ROOT/'reward_updates.jsonl',dict(run=run,period=p,N_ref=plan.get('N_ref'),
        rewards=[s['reward'] for s in samples],bootstrap=bootstrap,targets=targets.tolist(),
        D_update=a.D_updates,V_update=a.V_updates))
    for _ in range(sink.budget):
        z=a.s.update(a.sreplay.sample(128,a.steps,a.srng))
        append(ROOT/'updates.jsonl',dict(run=run,period=p,role='S',update=a.s.updates,**z))
    if sink.budget:a.s.version+=1
    for _ in range(t_budget):append(ROOT/'updates.jsonl',dict(run=run,period=p,role='T',**a.t.update()))
    sink.budget=0

def episode_run(plan,c,a,run,train=False,policy=None,stop_after=None):
    evaluation_rng=random_state() if not train else None
    dest=ROOT/f'episodes/{run}.json'
    identity=r.fp(dict(plan=r.fp(plan),case=c,weights=a.hashes(),train=train,policy=policy,steps=a.steps))
    if dest.exists() and not train:
        out=r.read(dest);assert out['identity']==identity;return out
    start=time.perf_counter();before=a.hashes();e=r.world(c,plan['candidate'])
    assert e.cost['delay_weight']==10 and e.tail==8 and e.failure_penalty==10
    ctx=physics.context();sim=None;rows=[];cohorts=[];samples=[];credits=[];pending=None;t_budget=0
    sink=StageSink(a.sreplay,a.steps) if train else None
    state=state_before(e,sim,ctx,1,a.d)
    steps0=a.steps;counts0=a.counts();actions0=a.s.actions
    for p in range(1,min(H,stop_after or H)+1):
        prepared=proposal(e,sim,ctx,p,c,a.model(),training=train,noise_seed=r.stable_seed(c['d_noise'],p),
            features=physics.features,compact48=physics.compact48,slog=physics.slog,saved_features=state['f'])
        assert e.w.macro_time==state['macro_time']
        obs=None if p==1 else [*prepared['x'],(169-p)/167]
        if pending is not None:
            t_budget+=a.t.add(*pending[:3],obs,False,pending[3]);pending=None
        rate=min(1,a.steps/plan.get('exploration_steps',2688)) if train else 1
        epsT=.5-.45*rate if train else 0.;epsS=.25-.20*rate if train else 0.
        act,q,explored=(1,None,False) if p==1 else a.t.act(obs,epsT)
        if p>1 and policy:act=int(policy=='2h' or policy=='24h' and (p-1)%12==0)
        previous=ctx['previous'];physical(plan,run,p,True);tick=time.perf_counter();old_events=sim.events if sim else 0
        sim,row,cohort=advance(e,sim,ctx,p,c,a.model(),prepared,act,training=train,sink=sink,
            factory=r.ForkableMeasuredSimulator,settle=physics.settle,scheduler_epsilon=epsS,
            macro_context=dict(previous=previous,horizon=H))
        physical(plan,run,p,False,seconds=time.perf_counter()-tick,events=sim.events-old_events,inflight=sim.active_requests)
        assert np.isclose(row['macro_state'][-1],(p-1)/H)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        cost=row['holding_cost']+row['switch_cost']
        if plan.get('reward_mode')=='request_sum':
            released=([rows[-1]] if rows else [])+([row] if p==H else [])
            credit,release_P,release_N=released_reward(cost,released,plan['N_ref'],sim.now)
            row.update(reward_train=credit,reward_release_time=sim.now,N_ref=plan['N_ref'],
                released_penalized_sum=release_P,released_requests=release_N,
                released_cohorts=[v['period'] for v in released],
                original_deadlines=[v['score_deadline'] for v in released])
        else:
            credit=-cost-(10*(rows[-1]['e2e_penalized'] or 0) if rows else 0)
            if p==H:credit-=10*(row['e2e_penalized'] or 0)
        credits.append(credit)
        row.update(t_action=None if p==1 else act,q_values=q,t_epsilon=epsT,s_epsilon=epsS,explored=explored,
                   training_reward=credit,training_step=steps0+p if train else a.steps,updates=a.counts(),
                   candidate_calls=1,macro_state_input=state['macro'].tolist())
        rows.append(row);cohorts.append(cohort)
        if train:
            a.steps+=1
            if p>1:
                a.t.decisions+=1
                if p==H:t_budget+=a.t.add(obs,act,credit,[0.]*54,True,a.steps)
                else:pending=(obs,act,credit,a.steps)
            samples.append(dict(state=state,z=prepared['z'],mean=prepared['mean'],reward=credit,p=p,action=row['action']))
        nxt=state_before(e,sim,ctx,p+1,a.d) if p<H else None
        if train and p%8==0:
            update_batch(a,samples,nxt,sink,t_budget,plan,run,p);samples=[];t_budget=0
        state=nxt
    if stop_after is not None and stop_after<H:
        assert stop_after%8==0 and train and pending is not None
        return dict(run=run,partial_smoke=True,steps=stop_after,seconds=time.perf_counter()-start,
            initial_hashes=before,final_hashes=a.hashes(),updates=a.counts(),
            next_macro_state=state['macro'].tolist(),pending_T=True,inflight=sim.active_requests,
            physical_time=sim.now,rows=rows,tail_seconds=0)
    target_return=sum(z['reward_raw'] for z in rows)
    if plan.get('reward_mode')=='request_sum':
        target_return=request_reward(sum(sum(z['penalized_delays']) for z in rows),
            sum(z['holding_cost']+z['switch_cost'] for z in rows),plan['N_ref'])
        assert sorted(k for z in rows for k in z['released_cohorts'])==list(range(1,H+1))
    assert pending is None and np.isclose(sum(credits),target_return,atol=1e-7,rtol=1e-10)
    assert max(z['conservation_error'] for z in rows)<1e-6 and max(z['capacity_error'] for z in rows)<1e-6
    ledger=attach_real_completions(rows,sim);metrics=statistics(rows,ledger,sim.active_requests)
    if plan.get('reward_mode')=='request_sum':
        for z in rows:
            z.update(requests_arrived=z['requests'],penalized_delay_sum=float(sum(z['penalized_delays'])),
                completed_delay_sum=z['true_completed_sum'],completed_count=z['true_completed'],
                reward_raw_original=z['reward_raw'],reward_cohort=request_reward(sum(z['penalized_delays']),z['holding_cost']+z['switch_cost'],plan['N_ref']))
        metrics.update(reward_train_sum=sum(credits),reward_raw_original_sum=metrics['reward_sum'],
            N_ref=plan['N_ref'],reward_delay_component=-10*metrics['penalized_sum']/plan['N_ref'],
            reward_cost_component=-metrics['total'])
    metrics['completion_rate']=metrics['completed']/metrics['requests']
    metrics['candidate_calls']=H;metrics['candidate_seconds']=sum(z['candidate_decode_seconds'] for z in rows)
    if not train:
        assert a.hashes()==before and a.counts()==counts0
        a.s.actions=actions0
        restore_random(evaluation_rng)
    else:
        assert a.D_updates-counts0['D']==21 and a.V_updates-counts0['V']==21
        assert sink.closed+sink.excluded==sim.decisions
    out=dict(identity=identity,case=c,episode=c['index']+1,run=run,train=train,policy=policy,
        rows=rows,metrics=metrics,ledger=ledger,seconds=time.perf_counter()-start,initial_hashes=before,final_hashes=a.hashes(),
        training_steps=a.steps,updates_before=counts0,updates_after=a.counts(),credit_sum=sum(credits),
        replay=dict(S=len(a.sreplay),T=len(a.t.replay)),S_excluded=sink.excluded if train else 0,
        trace_hash=r.fp([[z[k] for k in ('id','arrival','service','access')] for z in ledger]))
    r.write(dest,out)
    compact={k:v for k,v in out.items() if k not in ('rows','ledger')}
    compact['rows']=[{k:v for k,v in z.items() if k not in ('completed_delays','penalized_delays','censored_requests')} for z in rows]
    r.write(ROOT/f'compact/{run}.json',compact)
    print(r.now(),run,'G_original=',metrics['reward_sum'],'G_train=',metrics.get('reward_train_sum',metrics['reward_sum']),
          'E2E=',metrics['task_e2e'],'seconds=',out['seconds'],flush=True)
    return out

def audit(plan):
    a=Learner(plan);b=Learner(plan);assert a.hashes()==b.hashes()
    assert torch.equal(returns_n([-1,-2],3),torch.tensor([0.,1.]))
    assert torch.equal(returns_n([-1,-2],0),torch.tensor([-3.,-2.]))
    costs=np.array([1.,2.,3.]);delays=np.array([4.,5.,6.])
    causal=np.array([-1.,-2.-4.,-3.-5.-6.]);assert causal.sum()==(-costs-delays).sum()
    assert a.s.resource_q_prior and a.s.updates==0 and a.s.actions==0
    assert all(torch.equal(x,y) for x,y in zip(a.t.online.state_dict().values(),a.t.target.state_dict().values()))
    assert all(torch.equal(x,y) for x,y in zip(a.s.online.state_dict().values(),a.s.target.state_dict().values()))
    r.write(ROOT/'initialization.json',dict(hashes=a.hashes(),counts=a.counts(),steps=0,optimizer_states=[len(x.state) for x in (a.dopt,a.vopt,a.s.optimizer,a.t.optimizer)],
        V_inputs=a.v_inputs,D_features=a.v_inputs-12,V_parameters=sum(p.numel() for p in a.v.parameters()),S_resource_prior=a.s.resource_q_prior,
        model_imports=0,arithmetic_checks=True,parameters={n:sum(p.numel() for p in m.parameters()) for n,m in [('D',a.d),('V',a.v),('S',a.s.online),('T',a.t.online)]}))
    if not (ROOT/'last.pt').exists():a.save(plan)
    r.write(ROOT/'execution_manifest.json',dict(dependencies={**r.dependencies(),**{f:r.digest(f) for f in ('scripts/exp098_run.py','scripts/exp098_report.py','scripts/exp093_run.py','scripts/exp088_run.py','scripts/exp090_run.py')}},
        source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))

def job(plan,name):
    manifest=r.read(ROOT/'execution_manifest.json')
    for f,h in manifest['dependencies'].items():
        if f!='scripts/exp098_report.py':assert r.digest(f)==h,'Execution dependency changed: '+f
    kind,i,*rest=name.split(':');i=int(i)
    if kind=='train':
        a=load(plan)
        if a.episodes>i:return
        assert a.episodes==i
        c=next(c for c in plan['cases'] if c['part']=='train' and c['index']==i)
        episode_run(plan,c,a,f'train.{i:02d}',True)
        a.episodes+=1;a.save(plan)
        restored=load(plan);assert restored.hashes()==a.hashes() and restored.counts()==a.counts()
        del restored
        return
    a=load(plan);mark=a.episodes
    if kind=='validation':
        assert mark==i
        c=next(c for c in plan['cases'] if c['part']=='validation')
        z=episode_run(plan,c,a,f'validation.{i:02d}')
        selected_reward=z['metrics'][plan.get('selection_metric','reward_sum')]
        if a.best_reward is None or selected_reward>=a.best_reward:
            a.best_reward=selected_reward;a.best_episode=i;a.save(plan,'best');a.save(plan)
        return
    assert kind=='test';policy=rest[0]
    c=next(c for c in plan['cases'] if c['part']=='test' and c['index']==i)
    if policy=='initial':a=load(plan,True)
    if policy=='original_2h':
        if not REFERENCE.exists() or r.digest(REFERENCE)!=REFERENCE_SHA:
            r.write(ROOT/f'missing_reference.{i}.json',dict(path=str(REFERENCE),expected=REFERENCE_SHA));return
        z=torch.load(REFERENCE,map_location='cpu',weights_only=False);a.d.load_state_dict(z['d']);a.s.load_state_dict(z['s']);a.s.actions=z['s_actions']
    fixed='keep' if policy=='last_keep' else '24h' if policy=='last_24h' else '2h' if policy in ('last_2h','original_2h') else None
    episode_run(plan,c,a,f'test.{i}.{policy}',policy=fixed)

def supervise(plan):
    with run_lock(ROOT):
        path=ROOT/'sessions.json';session=r.read(path)
        if session.get('active_anchor'):
            session['active_seconds']=elapsed(plan);session['active_anchor']=None
        if session.get('status')=='complete':return
        if session.get('status')=='implementation':
            session['active_seconds']=max(session['active_seconds'],(datetime.now().astimezone()-datetime.fromisoformat(START)).total_seconds())
        scope=r.read(ROOT/'scope_revision.json') if (ROOT/'scope_revision.json').exists() else {}
        base=session['active_seconds'];tick=time.perf_counter();limit=min(43200-plan['prior_active_seconds'],scope.get('active_limit',43200))
        def account(status=None):
            session['active_seconds']=base+time.perf_counter()-tick;session['active_anchor']=r.now();session['at']=r.now()
            if status:session['status']=status
            r.write(path,session)
        def run(name):
            account('running');left=limit-session['active_seconds']-240
            if left<30:raise RuntimeError('Activity budget exhausted before next complete episode')
            log=ROOT/f'logs/{name.replace(":",".")}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf8') as stream:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','job','--job',name],stdout=stream,stderr=subprocess.STDOUT)
                session['running']=dict(job=name,pid=child.pid,log=str(log));account()
                print(r.now(),name,'PID',child.pid,'remaining',round(left),'sec',flush=True)
                deadline=time.perf_counter()+left
                while child.poll() is None:
                    if time.perf_counter()>deadline:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True);raise TimeoutError(name)
                    time.sleep(2);account()
                rec=session.pop('running');rec['exit_code']=child.returncode;session.setdefault('jobs',[]).append(rec);account()
                if child.returncode:raise RuntimeError('Child failed: '+name+'; see '+str(log))
        try:
            if not (ROOT/'physical_budget.json').exists():audit(plan)
            a=load(plan);n=a.episodes;del a
            if n in CHECKS:run(f'validation:{n}')
            if not (ROOT/'training_stop.json').exists():
                for i in range(n,32):
                    account();left=limit-session['active_seconds']
                    files=list((ROOT/'compact').glob('*.json'))
                    times=[r.read(f)['seconds'] for f in files]
                    train_times=[r.read(f)['seconds'] for f in files if f.name.startswith('train.')]
                    eval_times=[r.read(f)['seconds'] for f in files if not f.name.startswith('train.')]
                    eval_est=max([180.]+eval_times);train_est=max([240.]+train_times[-4:])
                    reserve=(0 if scope.get('defer_tests') else 15*eval_est*1.25)+240
                    next_cost=train_est*1.25+(eval_est*1.25 if i+1 in CHECKS else 0)
                    if left<reserve+next_cost:
                        r.write(ROOT/'training_stop.json',dict(reason='time budget only',completed_episodes=i,remaining=left,reserve=reserve,next_cost=next_cost,at=r.now()));break
                    run(f'train:{i}')
                    if i+1 in CHECKS:run(f'validation:{i+1}')
                    account()
                    remain_train=(31-i)*train_est;remain_eval=(sum(v>i+1 for v in CHECKS)+15)*eval_est
                    eta=(remain_train+remain_eval)*1.25+300
                    estimate=dict(at=r.now(),completed_episodes=i+1,remaining_seconds_upper=min(eta,limit-session['active_seconds']),
                        beijing_finish_upper=(datetime.now().astimezone()+timedelta(seconds=min(eta,limit-session['active_seconds']))).isoformat(),
                        evaluation_reserve_seconds=reserve,method='measured episode durations with 25% margin')
                    r.write(ROOT/'estimate.json',estimate);print(json.dumps(estimate),flush=True)
                else:r.write(ROOT/'training_stop.json',dict(reason='32 episodes complete',completed_episodes=32,at=r.now()))
            if not scope.get('defer_tests'):
                for i in range(3):
                    for policy in POLICIES:run(f'test:{i}:{policy}')
            account('preliminary_complete' if scope.get('defer_tests') else 'evaluation_complete')
        except Exception:
            session['error']=traceback.format_exc();account('incomplete');print(session['error'],flush=True)
        finally:
            account();session['active_anchor']=None;r.write(path,session)
            from scripts.exp098_report import report
            report(plan)
            account();session['active_anchor']=None
            if session['status']=='evaluation_complete':session['status']='complete'
            r.write(path,session);report(plan)
            try:backup()
            except Exception as exc:r.write(ROOT/'backup_error.json',dict(error=str(exc),at=r.now()))
            session['active_seconds']=base+time.perf_counter()-tick;session['at']=r.now();r.write(path,session)
            report(plan)

def backup():
    files=[Path(__file__),Path('scripts/exp098_report.py'),Path('edge_joint/scratch_joint.py'),Path('edge_joint/joint_collection.py'),Path('edge_joint/adaptive_training.py'),*DOC.glob('*.md'),*ROOT.glob('*.json')]
    for sub in ('compact','figures'):files+=list((ROOT/sub).glob('*'))
    files+=[ROOT/'updates.jsonl',ROOT/'attempts.jsonl']
    def git(*args):return subprocess.run(['git',*args],check=True,capture_output=True,text=True,timeout=70)
    git('add','-f',*[str(p) for p in files if p.exists()]);git('commit','-m','EXP098 archive from-scratch joint actor-critic and DDQN training')
    sha=git('rev-parse','HEAD').stdout.strip();git('push','origin','exp098-joint-from-scratch')
    r.write(ROOT/'backup_receipt.json',dict(commit=sha,branch='exp098-joint-from-scratch',at=r.now()))

def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','resume','register','audit','job','report','backup'],default='all');parser.add_argument('--job')
    args=parser.parse_args();plan=register()
    if args.phase in ('all','resume'):supervise(plan)
    elif args.phase=='audit':audit(plan)
    elif args.phase=='job':job(plan,args.job)
    elif args.phase=='report':
        from scripts.exp098_report import report
        report(plan)
    elif args.phase=='backup':backup()

if __name__=='__main__':main()
