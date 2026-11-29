"""Conditional EXP093 bounded episodic timing feasibility trial, not convergence."""
from dataclasses import asdict, replace
import json
import time
import numpy as np
import torch
from scripts import exp093_run as r, exp093_learning as ds, exp088_run as physics
from edge_joint.constrained_timing import Agent, Transition
from edge_joint.adaptive_storage import publish
from edge_joint.adaptive_training import components,load_model,request_metrics
from scripts.exp090_run import statistics


def ds_model(plan):
    seed=plan['timing']['ds_seed'];cfg=r.settings(seed);d,s,_,_,g,_=components(cfg)
    m=r.old.read_checkpoint(r.ROOT/f'seed{seed}/last.pt');assert m['episode']==630
    load_model(m,d,s,g);s.target.load_state_dict(m['s_online'])
    for net in (d,s.online,s.target,g):net.eval().requires_grad_(False)
    return replace(cfg,freeze_ds=True),d,s,g


def scales(plan):
    path=r.ROOT/'timing/scales.json'
    if path.exists():return r.read(path)
    # Training data ONLY; no final test/baseline utility is used online.
    p=r.ROOT/f'seed{plan["timing"]["ds_seed"]}/train.jsonl'
    n=cost=P=oldcost=0.
    with p.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);n+=1;cost+=row['holding_cost']+row['switch_cost'];P+=sum(row['penalized_delays']);oldcost-=row['reward_raw']
    assert n==5040 and min(cost,P,oldcost)>0
    v=dict(C0=cost/n*168,P0=P/n*168,A0=oldcost/n*168,bA=-1/167,
           mean_cost_C0=1/167,mean_P_P0=1/167,source_sha256=r.digest(p),source='EXP093 D/S Seed13 training only')
    r.write(path,v);return v


def new_agent(plan):
    return Agent(r.key('T','network'),r.key('T','sampling'),r.key('T','behavior'),'B',scales(plan))


def run_world(plan,c,agent,model,train,run):
    dest=r.ROOT/f'timing/{run}.json';tick=time.perf_counter();e=r.world(c,plan['candidate'])
    identity=r.fp(dict(plan=r.fp(plan),case=c,T=r.old.weights_digest(agent.online.state_dict()),DS=r.hashes(model[1],model[2]),train=train))
    if dest.exists() and not train:
        cached=r.read(dest);assert cached['identity']==identity;return cached
    before=r.hashes(model[1],model[2]);ctx=physics.context();sim=None;rows=[];trans=[];cohorts=[];prepared=physics.observation(e,sim,ctx,1,c,model)
    for p in range(1,169):
        ds.write_event('timing',run,p,'start',tail_seconds=8 if p==168 else 0);start=time.perf_counter();old_events=sim.events if sim else 0
        obs=None if p==1 else [*prepared['x'],(169-p)/167]
        eps=.2-.15*min(1,agent.decisions/501) if train else 0.
        action,q,explore=(1,None,False) if p==1 else agent.act(obs,eps)
        if p>1 and train:agent.decisions+=1
        sim,row,cohort=physics.step(e,sim,ctx,p,c,model,prepared,action,finalize=p==168)
        ds.write_event('timing',run,p,'end',seconds=time.perf_counter()-start,events=sim.events-old_events,inflight=sim.active_requests)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        nxt=physics.observation(e,sim,ctx,p+1,c,model) if p<168 else None
        row.update(t_action=None if p==1 else action,q_centered=q,t_epsilon=eps,t_explored=explore)
        row['legacy_r_train_unused']=row.pop('r_train')
        rows.append(row);cohorts.append(cohort)
        if p>1:
            released=[rows[-2]]+([row] if p==168 else [])
            P=sum(sum(v['penalized_delays']) for v in released);N=sum(v['requests'] for v in released)
            legacy=sum(e.cost['delay_weight']*(v['e2e_penalized'] or 0) for v in released)
            trans.append(Transition(obs,action,[*nxt['x'],(168-p)/167] if nxt else [0.]*54,p==168,p,169-p,
                row['holding_cost']+row['switch_cost'],P,N,legacy,c['id'],'factual',prepared['audit']['deployment_age_seconds']/3600,
                prepared['audit']['command_age_seconds']/3600,len(trans)+1))
        prepared=nxt
    ledger=ds.attach_real_completions(rows,sim);totalC=sum(v['holding_cost']+v['switch_cost'] for v in rows);totalP=sum(sum(v['penalized_delays']) for v in rows)
    u=agent.utilities(trans);c1=rows[0]['holding_cost']+rows[0]['switch_cost']
    assert np.isclose(sum(u),-(totalC-c1)/agent.scales['C0']-agent.lam*totalP/agent.scales['P0'],atol=1e-9)
    assert np.isclose(sum(x-agent.b for x in u),sum(u)-167*agent.b,atol=1e-9)
    assert before==r.hashes(model[1],model[2])
    if train:
        agent.add(trans)
        for _ in range(334):
            log=agent.update()
            with (r.ROOT/'timing/update_attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(run=run,**log),separators=(',',':'))+'\n')
        assert agent.updates<=1336 and agent.lam==1
    data=dict(identity=identity,case=c,run=run,train=train,rows=rows,ledger=ledger,metrics=statistics(rows,ledger,sim.active_requests),
        T_updates=agent.updates,lambda_value=agent.lam,DS_hashes=before,seconds=time.perf_counter()-tick,
        raw_components=[asdict(t) for t in trans],finite_identity_verified=True)
    r.write(dest,data);return data


def worker():
    plan=ds.register();torch.set_num_threads(1)
    assert all(r.read(r.ROOT/f'seed{s}/quality.json')['qualified'] for s in r.SEEDS)
    model=ds_model(plan);agent=new_agent(plan);folder=r.ROOT/'timing';folder.mkdir(exist_ok=True)
    if not (folder/'initial.pt').exists():publish(folder/'initial.pt',agent.state())
    start=0
    if (folder/'resume_latest.pt').exists():
        state=torch.load(folder/'resume_latest.pt',weights_only=False,map_location='cpu');agent.restore(state['agent']);start=state['worlds']
    train_cases=[c for c in plan['cases'] if c['part']=='timing_train']
    for i,c in enumerate(train_cases[start:],start):
        if (r.ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Timing paused at complete-world boundary')
        run_world(plan,c,agent,model,True,c['id'])
        publish(folder/'resume_latest.pt',dict(agent=agent.state(),worlds=i+1,plan=r.fp(plan)))
        publish(folder/'last.pt',agent.state())
    assert agent.updates==1336
    c=next(x for x in plan['cases'] if x['part']=='timing_test')
    results={}
    for label in ('initial','last'):
        a=new_agent(plan);a.restore(torch.load(folder/f'{label}.pt',weights_only=False,map_location='cpu'))
        results[label]=run_world(plan,c,a,model,False,f'test.{label}')['metrics']
    cfg,d,s,g=model
    for rule in ('2h','24h','keep'):
        results[rule]=ds.frozen_rollout(plan,c,d,s,g,cfg,rule,f'timing.test.{rule}')['metrics']
    b=results['2h'];t=results['last']
    feasible=t['task_e2e']<=1.01*b['task_e2e'] and t['task_penalized']<=1.01*b['task_penalized'] and all(t[k]<=b[k] for k in ('censored','dropped','terminal','severe'))
    economic=t['changes']<b['changes'] and t['switch']<b['switch'] and t['total']<=b['total']
    r.write(folder/'outcome.json',dict(results=results,feasible=feasible,economic=economic,passed=feasible and economic,
        T_updates=agent.updates,D_updates=0,S_updates=0,limited_evidence='one fresh test world, fixed lambda=1; no claim of constrained convergence'))
