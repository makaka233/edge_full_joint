"""EXP096: two continuation arms, fixed centered coordinates, bounded physics."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,subprocess,time,traceback
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,timedelta
import numpy as np
import torch
from scripts import exp094_run as old,exp095_run as review
from scripts.exp094_run import r,ds,physics,statistics,Agent,Transition,publish,RunFiles,run_lock
ROOT=Path('runs/results/EXP096');DOC=Path('research/EXP096');ARMS=['fixed_lambda','adaptive_lambda']
B0=-0.011976047904191618

class FixedCenterAgent(Agent):
    @property
    def b(self):
        assert self.arm=='B'
        return B0

def imported():
    p=r.read(old.ROOT/'protocol.json');a=FixedCenterAgent(*(p['network_keys'][k] for k in ('network','sampling','behavior')),'B',r.read(old.ROOT/'scales.json'))
    old.restore_agent(old.ROOT/'last.pt',a,p)
    assert a.arm=='B' and a.lam==1 and a.updates==1336 and len(a.replay)==668
    assert a.b==-a.scales['mean_cost_C0']-a.scales['mean_P_P0']
    return a

def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    for f,h in review.FILES.items():assert r.digest(Path(f))==h
    source=r.read(old.ROOT/'protocol.json');assert r.dependencies()==source['dependencies']
    assert r.digest(old.SOURCE/'seed20261113/train.jsonl')==r.read(old.ROOT/'scales.json')['source_sha256']
    cases=[dict(id=f'{part}.{i:02d}',part=part,index=i,seed=20261113,slots=168,split=split,
        **{k:r.stable_seed('EXP096-v1',part,i,k) for k in ('population','scene','decoder')})
        for part,n,split in [('train',8,'train'),('validation',1,'fixed'),('test',3,'holdout')] for i in range(n)]
    used=r.read(old.SOURCE/'learning_plan.json')['cases']+source['cases']+source['diagnostics']+[source['smoke']]+r.read(review.ROOT/'protocol.json')['cases']
    previous={c[k] for c in used for k in ('population','scene','decoder')};keys=[c[k] for c in cases for k in ('population','scene','decoder')]
    assert len(keys)==len(set(keys)) and not set(keys)&previous
    deps=dict(r.dependencies())
    for f in ('scripts/exp096_run.py','scripts/exp095_run.py','scripts/exp094_run.py','scripts/exp093_run.py','scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py','edge_joint/constrained_timing.py','research/EXP096/PROTOCOL.md'):deps[f]=r.digest(Path(f))
    p=dict(baseline='6a1089810684af0549ae241ac6e7d4267610efa4',models=review.FILES,T_online=review.THASH,cases=cases,dependencies=deps,
        source_protocol=r.fp(source),source_scales=r.read(old.ROOT/'scales.json'),candidate=source['candidate'],b0=B0,
        arms=ARMS,gamma=1,lambda_initial=1,lambda_step=10,lambda_clip=[1,10],g_clip=[-.1,.1],updates_per_world=334,
        old_replay=668,old_updates=1336,hard_gs=7896,hard_updates=5344,active_limit=10800,
        prior_active_seconds=source['prior_active_seconds']+r.read(old.ROOT/'sessions.json')['active_seconds']+r.read(review.ROOT/'final_receipt.json')['active_seconds'],
        source_inputs={str(f):r.digest(f) for f in [old.ROOT/'protocol.json',old.ROOT/'scales.json',old.ROOT/'training_proof.json',review.ROOT/'outcome.json',review.ROOT/'completion_audit.json']})
    dest=ROOT/'protocol.json'
    if dest.exists():assert r.read(dest)==p,'Execution/scientific identity differs'
    else:r.write(dest,p)
    return p

def save(a,plan,arm,worlds,current=None,path=None):
    path=path or ROOT/f'{arm}/resume_latest.pt';path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,dict(agent=a.state(),protocol=r.fp(plan),arm=arm,b0=B0,worlds=worlds,current=current))

def load(plan,arm):
    path=ROOT/f'{arm}/resume_latest.pt';a=imported()
    if path.exists():
        v=torch.load(path,map_location='cpu',weights_only=False)
        assert v['protocol']==r.fp(plan) and v['arm']==arm and v['b0']==B0
        a.restore(v['agent']);return a,v
    save(a,plan,arm,0);return a,dict(worlds=0,current=None)

def feedback(lam,P,ref):
    assert ref>0
    g=P/ref-1.01;step=float(np.clip(g,-.1,.1));proposed=lam+10*step
    return dict(g=g,g_step=step,before=lam,after=float(np.clip(proposed,1,10)),clipped=not 1<=proposed<=10)

def audit(plan):
    a=imported();p=r.read(old.ROOT/'protocol.json');legacy=old.agent(p);old.restore_agent(old.ROOT/'last.pt',legacy,p)
    assert old.state_equal(a.state(),legacy.state())
    rows=r.read(old.ROOT/'compact/test.last.json')['rows'];error=0
    for z in rows[1:]:
        act,q,_=a.act([*z['timing_observation'],(169-z['period'])/167],0)
        error=max(error,float(np.max(np.abs(np.asarray(q)-z['q_centered']))))
        assert act==z['t_action'] and np.allclose(q,z['q_centered'],atol=1e-6,rtol=1e-5)
    batch=a.replay.data[:64];assert a.utilities(batch)==legacy.utilities(batch) and a.b==legacy.b
    # Target, terminal mapping and lambda changes: arithmetic only, zero optimizer steps.
    for lam in [1.,2.,10.]:
        a.lam=lam;assert a.b==B0
        for done,h in [(False,4),(True,1)]:
            u=-.2-lam*.03;qn=np.float64(.7);Qn=qn+(h-1)*B0
            assert np.isclose(u-B0+(not done)*qn,u+(not done)*Qn-h*B0,atol=1e-14)
    assert feedback(1,1.20,1)['after']==2 and feedback(1,.8,1)['after']==1
    a=imported();tmp=ROOT/'audit_restore.pt';save(a,plan,ARMS[0],0,path=tmp)
    b=imported();b.restore(torch.load(tmp,map_location='cpu',weights_only=False)['agent']);assert old.state_equal(a.state(),b.state())
    rng=deepcopy(a.sampling);rng2=deepcopy(b.sampling);assert np.array_equal(rng.integers(668,size=64),rng2.integers(668,size=64))
    raw=r.read(old.ROOT/'worlds/test.last.json');ts=[Transition(**t) for t in raw['raw_components']];c1=raw['rows'][0]['holding_cost']+raw['rows'][0]['switch_cost']
    assert sum(t.released_N for t in ts)==raw['metrics']['requests']
    assert np.isclose(sum(a.utilities(ts)),-(raw['metrics']['total']-c1)/a.scales['C0']-raw['metrics']['penalized_sum']/a.scales['P0'])
    m=old.model(p);assert r.hashes(m[1],m[2])==r.read(old.ROOT/'training_proof.json')['DS_hashes']
    for arm in ARMS:
        if not (ROOT/f'{arm}/resume_latest.pt').exists():save(a,plan,arm,0)
    r.write(ROOT/'zero_audit.json',dict(at=r.now(),q_max_error=error,checkpoint_exact=True,lambda1_target_equivalent=True,
        fixed_b_terminal_identity=True,credit_identity=True,exact_restore=True,next_indices_equal=True,optimizer_steps=0,DS_hashes=r.hashes(m[1],m[2]),
        python=sys.version,torch=torch.__version__,threads=torch.get_num_threads(),source_git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))

def budget():
    p=ROOT/'budget.json'
    return r.read(p) if p.exists() else dict(attempted_gs=0,completed_gs=0,events=0,tail_seconds=0,gradient_attempts=0,gradients_by_arm={a:0 for a in ARMS},D_updates=0,S_updates=0)

def event(run,p,kind,**kw):
    b=budget()
    if kind=='start':
        assert b['attempted_gs']<7896;b['attempted_gs']+=1;b['tail_seconds']+=8 if p==168 else 0
    else:b['completed_gs']+=1;b['events']+=kw['events']
    r.write(ROOT/'budget.json',b);z=dict(at=r.now(),run=run,period=p,kind=kind,**kw)
    with (ROOT/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(z)+'\n')
    r.write(ROOT/'progress.json',z)

def collect(plan,c,a,run,policy=None,train=False):
    dest=ROOT/f'worlds/{run}.json';identity=r.fp(dict(protocol=r.fp(plan),case=c,run=run,policy=policy,train=train,
        online=r.old.weights_digest(a.online.state_dict()),lambda_value=a.lam,decisions=a.decisions,behavior=a.behavior.bit_generator.state))
    if dest.exists():
        v=r.read(dest);assert v['identity']==identity
        if train:a.behavior.bit_generator.state=v['behavior_after'];a.decisions=v['decisions_after']
        return v
    m=old.model(r.read(old.ROOT/'protocol.json'));before=r.hashes(m[1],m[2]);start=time.perf_counter();a_state=deepcopy(a.state())
    e=r.world(c,plan['candidate']);ctx=physics.context();sim=None;rows=[];cohorts=[];trans=[]
    prepared=physics.observation(e,sim,ctx,1,c,m)
    for p in range(1,169):
        event(run,p,'start');tick=time.perf_counter();ne=sim.events if sim else 0
        obs=None if p==1 else [*prepared['x'],(169-p)/167]
        eps=.20-.15*min(1,(a.decisions-668)/1002) if train else 0.
        action,q,explore=(1,None,False) if p==1 else a.act(obs,eps)
        if p>1 and policy:action=int(policy=='2h' or (policy=='24h' and (p-1)%12==0));q=None;explore=False
        if train and p>1:a.decisions+=1
        sim,z,cohort=physics.step(e,sim,ctx,p,c,m,prepared,action,finalize=p==168)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        nxt=physics.observation(e,sim,ctx,p+1,c,m) if p<168 else None
        z.update(t_action=None if p==1 else action,q_centered=q,epsilon_new=eps,explored=explore,lambda_collection=a.lam)
        z['legacy_r_train_unused']=z.pop('r_train');rows.append(z);cohorts.append(cohort)
        if p>1:
            rel=[rows[-2]]+([z] if p==168 else []);audit=prepared['audit']
            trans.append(Transition(obs,action,[*nxt['x'],(168-p)/167] if nxt else [0.]*54,p==168,p,169-p,
                z['holding_cost']+z['switch_cost'],sum(sum(v['penalized_delays']) for v in rel),sum(v['requests'] for v in rel),
                sum(e.cost['delay_weight']*(v['e2e_penalized'] or 0) for v in rel),c['id'],'EXP096_factual',
                audit['deployment_age_seconds']/3600,audit['command_age_seconds']/3600,a.decisions if train else p-1))
        prepared=nxt;event(run,p,'end',seconds=time.perf_counter()-tick,events=sim.events-ne,inflight=sim.active_requests)
    assert max(z['conservation_error'] for z in rows)<1e-6 and max(z['capacity_error'] for z in rows)<1e-6
    ledger=ds.attach_real_completions(rows,sim);metrics=statistics(rows,ledger,sim.active_requests);c1=rows[0]['holding_cost']+rows[0]['switch_cost']
    assert sum(t.released_N for t in trans)==metrics['requests']==len(ledger)
    assert np.isclose(sum(a.utilities(trans)),-(metrics['total']-c1)/a.scales['C0']-a.lam*metrics['penalized_sum']/a.scales['P0'])
    assert before==r.hashes(m[1],m[2])
    after=a.state();allowed=('behavior',) if train else ()
    for k in a_state:
        if k in allowed:continue
        if k=='meta' and train:
            assert {k:v for k,v in after[k].items() if k!='decisions'}=={k:v for k,v in a_state[k].items() if k!='decisions'}
        else:assert old.state_equal(a_state[k],after[k])
    metrics.update(completion_rate=metrics['completed']/metrics['requests'],utility_cost=-(metrics['total']-c1)/a.scales['C0'],utility_delay=-metrics['penalized_sum']/a.scales['P0'])
    metrics['utility']=metrics['utility_cost']+metrics['utility_delay']
    risk=[]
    for z in rows[1:]:
        aud=z['timing_audit'];po=max(aud['pressure_old']);pn=max(aud['pressure_new'])
        risk.append(dict(period=z['period'],risk=po>1 and pn<1,pressure_old=po,pressure_new=pn,action=z['t_action'],
            cpu=sum(v['work_pending'] for v in z['cpu']),censored=z['censored'],completed_e2e=z['true_completed_sum']/z['true_completed'] if z['true_completed'] else None))
    v=dict(identity=identity,case=c,run=run,rows=rows,ledger=ledger,metrics=metrics,raw_components=[asdict(t) for t in trans],
        risk=risk,seconds=time.perf_counter()-start,DS_hashes=before,T_hash=r.old.weights_digest(a.online.state_dict()),
        trace_hash=r.fp([[v[k] for k in ('id','arrival','service','access')] for v in ledger]),
        behavior_after=a.behavior.bit_generator.state,decisions_after=a.decisions,lambda_collection=a.lam,
        utility_collection=sum(a.utilities(trans)),candidate_calls=168,candidate_seconds=sum(z['candidate_decode_seconds'] for z in rows))
    r.write(dest,v)
    compact={k:x for k,x in v.items() if k not in ('rows','ledger','raw_components')}
    compact['rows']=[{k:x for k,x in z.items() if k not in ('requests_detail','completed_delays','penalized_delays','request_ids')} for z in rows]
    r.write(ROOT/f'compact/{run}.json',compact);return v

def same_flow(a,b):
    assert a['trace_hash']==b['trace_hash'] and a['metrics']['requests']==b['metrics']['requests']
    r.old.same_flow(a['rows'],b['rows']);assert a['rows'][0]['active_matrix']==b['rows'][0]['active_matrix']

def train(plan,index,arm):
    a,state=load(plan,arm)
    if state['worlds']>index:
        save(a,plan,arm,state['worlds'],state['current'],path=ROOT/f'{arm}/last.pt');return
    assert state['worlds']==index
    c=next(c for c in plan['cases'] if c['part']=='train' and c['index']==index)
    ref=r.read(ROOT/f'worlds/train.{index:02d}.2h.json');run=f'train.{index:02d}.{arm}'
    if state['current'] is None:
        v=collect(plan,c,a,run,train=True);same_flow(v,ref)
        if arm=='adaptive_lambda' and index==0:
            other=r.read(ROOT/'worlds/train.00.fixed_lambda.json');same_flow(v,other)
            for x,y in zip(v['rows'],other['rows']):
                for k in ('active_matrix','t_action','reward_raw'):assert x[k]==y[k],k
            r.write(ROOT/'first_world_equivalence.json',dict(exact_actions_layouts_rewards=True,same_flow=True))
        f=feedback(a.lam,v['metrics']['penalized_sum'],ref['metrics']['penalized_sum'])
        if arm=='fixed_lambda':f['after']=1.;f['applied_feedback']=False
        else:f['applied_feedback']=True
        a.add([Transition(**z) for z in v['raw_components']]);a.block_sync(f['after'])
        current=dict(index=index,steps=0,feedback=f,replay_start=668+167*index,collection_lambda=v['lambda_collection'])
        save(a,plan,arm,index,current)
    else:current=state['current'];assert current['index']==index
    tick=time.perf_counter()
    for j in range(current['steps'],334):
        b=budget();assert b['gradient_attempts']<5344,'Gradient hard cap'
        b['gradient_attempts']+=1;b['gradients_by_arm'][arm]+=1;r.write(ROOT/'budget.json',b)
        a.online.train().requires_grad_(True);log=a.update()
        with (ROOT/f'{arm}.updates.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(world=index,**log))+'\n')
        current['steps']=j+1
        if (j+1)%16==0 or j==333:save(a,plan,arm,index,current)
    assert a.updates==1336+334*(index+1) and len(a.replay)==668+167*(index+1)
    f=dict(**current['feedback'],world=index,arm=arm,collection_lambda=current['collection_lambda'],learning_lambda=a.lam,
           updates=334,update_seconds=time.perf_counter()-tick,cumulative_updates=a.updates,new_updates=a.updates-1336,
           b0=a.b,metrics=r.read(ROOT/f'worlds/{run}.json')['metrics'])
    r.write(ROOT/f'feedback/{arm}.{index}.json',f)
    save(a,plan,arm,index+1);save(a,plan,arm,index+1,path=ROOT/f'{arm}/last.pt')

def evaluate(plan,part,index,policy,mark=''):
    c=next(c for c in plan['cases'] if c['part']==part and c['index']==index)
    a,state=load(plan,policy) if policy in ARMS else (imported(),None)
    run=f'{part}.{index:02d}.{policy}'+(f'.{mark}' if mark else '')
    v=collect(plan,c,a,run,policy=policy if policy in ('2h','24h') else None)
    if part=='validation' and policy in ARMS:
        ref=r.read(ROOT/'worlds/validation.00.2h.json');same_flow(v,ref)
        m,b=v['metrics'],ref['metrics'];comp=review.compare(m,b)
        reliable=all(comp['checks'][k] for k in ('completion_rate','censored','dropped','terminal','severe'))
        feasible=comp['checks']['completed_1pct'] and comp['checks']['penalized_1pct']
        violation=max(0,m['task_e2e']/b['task_e2e']-1.01,m['task_penalized']/b['task_penalized']-1.01)
        rank=[not reliable,not feasible,m['total'] if feasible else violation,-state['worlds']]
        file=ROOT/f'{policy}/best.json';oldbest=r.read(file) if file.exists() else None
        if oldbest is None or rank<oldbest['rank']:
            save(a,plan,policy,state['worlds'],path=ROOT/f'{policy}/best.pt')
            r.write(file,dict(rank=rank,worlds=state['worlds'],infeasible=not(reliable and feasible),validation_run=run,tested=False))

def worker(plan,job):
    parts=job.split(':')
    if parts[0]=='train':train(plan,int(parts[1]),parts[2])
    else:evaluate(plan,parts[0],int(parts[1]),parts[2],parts[3] if len(parts)>3 else '')

def results(plan):
    worlds={};groups={};validation={}
    for f in (ROOT/'worlds').glob('validation*.json'):
        z=r.read(f);validation[z['run']]=dict(metrics=z['metrics'],lambda_value=z['lambda_collection'],T_hash=z['T_hash'])
    policies=['before',*ARMS,'2h','24h']
    for i in range(3):
        if not all((ROOT/f'worlds/test.{i:02d}.{p}.json').exists() for p in policies):continue
        g={p:r.read(ROOT/f'worlds/test.{i:02d}.{p}.json') for p in policies}
        for v in g.values():same_flow(v,g['2h'])
        groups[i]=g;worlds[str(i)]={p:v['metrics'] for p,v in g.items()}
    pooled={p:review.pool([g[p] for g in groups.values()]) for p in policies} if groups else {}
    checks={};comparisons={}
    if len(groups)==3:
        for arm in ARMS:
            c=review.compare(pooled[arm],pooled['2h']);check={k:c['checks'][k] for k in ('completed_1pct','penalized_1pct','fewer_changes','less_switch','total_nonincrease')}
            check['world_reliability']=all(all(review.compare(g[arm]['metrics'],g['2h']['metrics'])['checks'][k] for k in ('completion_rate','censored','dropped','terminal','severe')) for g in groups.values())
            checks[arm]=dict(checks=check,passed=all(check.values()))
        comparisons={p:{b:review.compare(pooled[p],pooled[b]) for b in ['before','2h','24h']} for p in ARMS}
        comparisons['adaptive_vs_fixed']=review.compare(pooled[ARMS[1]],pooled[ARMS[0]])
    states={};risk={}
    for arm in ARMS:
        a,s=load(plan,arm);states[arm]=dict(worlds=s['worlds'],current=s['current'],lambda_value=a.lam,b0=a.b,new_decisions=a.decisions-668,
            old_replay=668,new_replay=len(a.replay)-668,new_updates=a.updates-1336,total_updates=a.updates,
            new_regular_syncs=a.regular_syncs-20,new_boundary_syncs=a.boundary_syncs,
            T_hash=r.old.weights_digest(a.online.state_dict()),changed=r.old.weights_digest(a.online.state_dict())!=review.THASH)
        entries=[];exposure_start=668
        for i in range(s['worlds']):
            v=r.read(ROOT/f'worlds/train.{i:02d}.{arm}.json')
            for z in v['risk']:
                if z['risk']:entries.append(dict(world=i,**z,draws=a.exposures[exposure_start+z['period']-2]))
            exposure_start+=167
        historical_draws=sum(imported().exposures)
        risk[arm]=dict(states=len(entries),KEEP=sum(x['action']==0 for x in entries),R=sum(x['action']==1 for x in entries),
            draws=sum(x['draws'] for x in entries),entries=entries,old_draws=sum(a.exposures[:668])-historical_draws,
            new_draws=sum(a.exposures[668:]),historical_draws_excluded=historical_draws)
    branch=r.read(ROOT/'budget_branch.json') if (ROOT/'budget_branch.json').exists() else None
    complete=len(groups)==3 and branch is not None and all(s['worlds']==branch['worlds'] and s['current'] is None for s in states.values())
    out=dict(execution_complete=complete,branch=branch,worlds=worlds,pooled=pooled,comparisons=comparisons,checks=checks,states=states,validation=validation,risk=risk)
    r.write(ROOT/'outcome.json',out);return out

def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=ROOT/'figures';dest.mkdir(exist_ok=True)
    fig,axs=plt.subplots(3,1,figsize=(13,10))
    for arm in ARMS:
        x=[];rew=[];lat=[];feedbacks=[]
        for i in range(out['states'][arm]['worlds']):
            v=r.read(ROOT/f'compact/train.{i:02d}.{arm}.json')
            for z in v['rows']:x.append(i*168+z['period']);rew.append(z['reward_raw']);lat.append(1000*z['true_completed_sum']/z['true_completed'] if z['true_completed'] else np.nan)
            feedbacks.append(r.read(ROOT/f'feedback/{arm}.{i}.json'))
        axs[0].plot(x,rew,label=arm,lw=.7);axs[1].plot(x,lat,label=arm,lw=.7)
        axs[2].plot(range(1,len(feedbacks)+1),[v['after'] for v in feedbacks],'-o',label=arm+' lambda')
        axs[2].plot(range(1,len(feedbacks)+1),[v['g'] for v in feedbacks],'--',label=arm+' raw g')
        for ax in axs[:2]:
            for w in range(1,out['states'][arm]['worlds']):ax.axvline(w*168,color='gray',alpha=.2)
    axs[0].set_ylabel('Raw Reward');axs[1].set_ylabel('Completed cohort E2E ms');axs[1].set_xlabel('New physical GS / world boundaries (2h macro, 24s micro)')
    axs[2].set_xlabel('Completed training world (lambda applied BEFORE 334 updates)')
    for ax in axs:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Different training worlds: not a convergence proof');fig.tight_layout();fig.savefig(dest/'training.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    before=out['validation'].get('validation.00.before')
    for arm in ARMS:
        pts=[(0,before)] if before else []
        pts += [(n,out['validation'][f'validation.00.{arm}.{n}']) for n in (4,8) if f'validation.00.{arm}.{n}' in out['validation']]
        for ax,key in zip(axs,['task_e2e','total','censored']):ax.plot([p[0] for p in pts],[p[1]['metrics'][key] for p in pts],'-o',label=arm);ax.set_title(key);ax.legend()
    fig.suptitle('Same validation world, sparse actual checkpoints');fig.tight_layout();fig.savefig(dest/'validation.png',dpi=140);plt.close(fig)
    for i in out['worlds']:
        fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True)
        for policy in ['before',*ARMS,'2h','24h']:
            v=r.read(ROOT/f'compact/test.{int(i):02d}.{policy}.json');rows=v['rows'];x=[z['period'] for z in rows]
            axs[0].plot(x,[z['reward_raw'] for z in rows],label=policy,lw=.7)
            axs[1].plot(x,[z['true_completed_sum']/z['true_completed']*1000 if z['true_completed'] else np.nan for z in rows],label=policy,lw=.7)
            axs[2].plot(x,np.cumsum([z['action']!='BOOTSTRAP' and z['old_matrix']!=z['active_matrix'] for z in rows]),label=policy)
        axs[0].set_ylabel('Raw Reward');axs[1].set_ylabel('Completed cohort E2E ms');axs[2].set_ylabel('Actual changes');axs[2].set_xlabel('Macro period: 2h / 24s physical window')
        for ax in axs:ax.legend(fontsize=7);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(dest/f'test{i}.png',dpi=140);plt.close(fig)

def report(plan):
    out=results(plan);figures(out);b=budget();session=r.read(ROOT/'sessions.json')
    lines=['# EXP096 部署时机续训与训练约束反馈','',f"执行状态：{'已完成预登记分支及三fresh世界测试' if out['execution_complete'] else '未完成，详见下述缺项与运行回执'}。本轮D/S新增更新0；两条T臂为续训，不是随机重训。",'']
    if out['branch']:lines.append(f"执行 {out['branch']['worlds']}-world last 分支。若为4世界，明确未完成原8世界训练，但保留了完整三世界五臂测试。分支只依据耗时：{out['branch']['reason']}。")
    lines+=['','## 最终目标验收与推进判断','']
    if out['checks']:
        for arm,v in out['checks'].items():
            c=out['comparisons'][arm]['2h'];before=out['comparisons'][arm]['before'];z=out['pooled'][arm]
            lines.append(f"{arm}：最终目标{'通过' if v['passed'] else '未通过'}。相对2h完成时延 {c['e2e_percent']:+.6f}%，惩罚 {c['penalty_percent']:+.6f}%；相对before完成时延 {before['e2e_delta_ms']:+.6f} ms；实际变化{z['changes']}，后续switch {z['switch']:.9f}，总费用 {z['total']:.9f}。")
        useful=[]
        for arm in ARMS:
            z=out['pooled'][arm];base=out['pooled']['before'];two=out['pooled']['2h']
            safe=all(all(w[arm][k]<=w['before'][k] for k in ('censored','dropped','terminal','severe')) for w in out['worlds'].values())
            if z['task_e2e']<base['task_e2e'] and z['task_penalized']<base['task_penalized'] and safe and z['changes']<two['changes'] and z['switch']<two['switch'] and z['total']<=two['total']:useful.append(arm)
        lines += ['',('研究推进：存在相对before的真实时延改善，未新增严重风险且保留相对2h的部署及费用节省，可据逐世界边界认真进入有预算联合训练。候选臂：'+', '.join(useful) if useful else
            '研究推进：当前尚无同时具备实际时延改善、可靠性与有意义节省的充分证据。优先检查T单步信用与D候选持有时域的协同边界，不自动再扫描λ；以下普通续训对照和风险覆盖用于区分缺经验与目标错位。'),
            '最小联合衔接（仅建议，不执行）：继承证据更好的同配对D/S与T last，先登记2个短预算连续训练世界和2个新评价世界，交替有界D/S/T更新；统一请求级时延、可靠性和资源费用，比较冻结对照与联合端点。正式预算须另行登记，不能把本轮世界再称未见测试。若两臂相当或fixed更好，优先简单fixed方案。','']
    lines+=['## 物理设置与模型身份','','最终目标是合法部署D、逐请求逐阶段调度S、真实资源竞争与时机T共同学习。此轮冻结D/S隔离T证据，非最终联合模型。work060保持32节点、28阶段、3500用户、Finish-PF及既有链路资源分配；24秒代表2宏观小时，168槽末仅8秒tail，非完整7200秒事件仿真。400ms是目标量级，不新增绝对门槛。',
        f"源D/S SHA256：{review.FILES['runs/results/EXP093/seed20261113/last.pt']}；源T：{review.FILES['runs/results/EXP094/last.pt']}。两臂原内部arm=B，保留Adam/target/Replay/RNG。固定b0={B0}；λ改变只通过原始components改变训练效用，固定Q坐标不变。",'']
    for arm,s in out['states'].items():lines.append(f"{arm}：完成{s['worlds']}世界，历史经验668，新经验{s['new_replay']}；历史更新1336，新更新{s['new_updates']}，累计{s['total_updates']}；新常规target同步{s['new_regular_syncs']}，边界同步{s['new_boundary_syncs']}；末λ={s['lambda_value']:.9f}；参数变化={s['changed']}。")
    lines+=['','## 三fresh世界和总体（真实分子/分母）','','|世界|策略|到达/完成|完成/惩罚E2E ms|完成P99/惩罚P95/P99 ms|censor/drop/terminal/severe|变化/R/no-op/KEEP|initial/holding/switch/total|U_eval(λ=1)|','|---|---|---|---|---|---|---|---|---:|']
    for i,w in [*out['worlds'].items(),('pooled',out['pooled'])]:
        for p,z in w.items():
            lines.append(f"|{i}|{p}|{z['requests']}/{z['completed']}|{1000*z['task_e2e']:.6f}/{1000*z['task_penalized']:.6f}|{1000*z['completed_p99']:.6f}/{1000*z['p95']:.6f}/{1000*z['p99']:.6f}|{z['censored']}/{z['dropped']}/{z['terminal']}/{z['severe']}|{z['changes']}/{z['redeploy']}/{z['noop']}/{z['keep']}|{z['initial']:.8f}/{z['holding']:.8f}/{z['switch']:.8f}/{z['total']:.8f}|{z['utility']:.9f}|")
    for arm in ARMS:
        if out['worlds']:
            comps=[review.compare(w[arm],w['2h']) for w in out['worlds'].values()]
            passed=sum(c['checks']['completed_1pct'] and c['checks']['penalized_1pct'] for c in comps)
            lines+=['',f"{arm}逐世界1%通过{passed}/{len(comps)}，最差完成退化{max(c['e2e_percent'] for c in comps):+.6f}%。逐世界时延不是新增硬门槛；可靠性仍逐世界核验。"]
    if out['comparisons']:
        c=out['comparisons']['adaptive_vs_fixed'];lines+=['',f"adaptive对fixed：完成均值{c['e2e_delta_ms']:+.6f}ms，总费{c['differences']['total']['absolute']:+.9f}，switch{c['differences']['switch']['absolute']:+.9f}。新机制不预设获胜。"]
    lines+=['','## 同一验证世界学习证据','','|检查点|完成/惩罚ms|总费|censor/drop/terminal/severe|实际变化|λ|','|---|---|---:|---|---:|---:|']
    for name,v in sorted(out['validation'].items()):
        z=v['metrics'];lines.append(f"|{name}|{1000*z['task_e2e']:.6f}/{1000*z['task_penalized']:.6f}|{z['total']:.9f}|{z['censored']}/{z['dropped']}/{z['terminal']}/{z['severe']}|{z['changes']}|{v['lambda_value']:.8f}|")
    lines+=['','## 训练反馈与实际轨迹','','|臂/世界|采集λ→更新λ|原g/clip(g)|触边|完成/惩罚ms|总费|censor/severe|','|---|---|---|---|---|---:|---|']
    for f in sorted((ROOT/'feedback').glob('*.json')):
        v=r.read(f);m=v['metrics'];lines.append(f"|{v['arm']}/{v['world']}|{v['collection_lambda']:.8f}→{v['learning_lambda']:.8f}|{v['g']:.8f}/{v['g_step']:.8f}|{v['clipped']}|{1000*m['task_e2e']:.6f}/{1000*m['task_penalized']:.6f}|{m['total']:.9f}|{m['censored']}/{m['severe']}|")
    lines+=['','λ反馈来自带探索训练，不是最终贪心约束证明；不同λ的效用不连成学习改善结论。所有更新按原始cost/released_P重算；固定评价U_eval只做统计，不修改checkpointλ。','', '## 风险覆盖、保持与失败边界','']
    for arm,z in out['risk'].items():
        lines.append(f"{arm}：旧压力>1且候选压力<1共{z['states']}状态，KEEP/R={z['KEEP']}/{z['R']}，累计抽样曝光{z['draws']}；本轮梯度对历史/新增Replay的曝光{z['old_draws']}/{z['new_draws']}（已扣除继承曝光{z['historical_draws_excluded']}，明细见updates.jsonl）。标签不等于最优动作，未改变采样。")
        excerpts=[]
        for item in z['entries'][:3]:
            v=r.read(ROOT/f'compact/train.{item["world"]:02d}.{arm}.json');excerpts.append(dict(opening=item,neighbours=[x for x in v['risk'] if abs(x['period']-item['period'])<=2]))
        r.write(ROOT/f'risk.{arm}.json',dict(**z,registered_first_three_excerpts=excerpts))
        if not z['states']:lines.append('自然轨迹未覆盖该标签，不能据此称风险学习已验证；不追加特制世界。')
    for i,w in out['worlds'].items():
        for p,z in w.items():
            h=z['holding_intervals'];lines.append(f"世界{i}/{p}：完成率{z['completion_rate']:.9f}，完整保持段{h['complete_hours']}h，中位/均值/最长{h['median']}/{h['mean']}/{h['maximum']}h，≥24h段{h['ge24']}，末段右删失{h['right_censored_hours']}h；最差Reward {z['worst_reward']:.6f}（p{z['worst_period']}），CPU/链路峰值{z['cpu_peak']:.6f}/{z['link_peak']:.6f}。")
    lines+=['','评分截止截尾与tail前真实晚完成可以同时存在；censor/drop/terminal不相加。severe仍是Reward≤−20槽数，不是SLA。P95/P99不增设门槛。部署次数下降不等于总资源费用同比下降。每槽仍调用D，推理开销不含在资源代理总费中。','',
        '## 预算、复现与归档','',f"物理尝试/完成：{b['attempted_gs']}/{b['completed_gs']}GS；事件{b['events']}；tail已发起{b['tail_seconds']}秒。T新增梯度执行尝试{b['gradient_attempts']}；D/S=0。活动时间快照{session['active_seconds']:.3f}秒，最终回执final_receipt.json记录收尾后值。失败和中断见failure.json及sessions.json，无文件表示无记录失败。", 
        '源码与科学依赖protocol.json；每世界完整账本worlds/，可复算compact/；权重只存本机各臂last/best/resume_latest，best.json标明可行性且不额外测试。原始梯度日志含采样索引、Q/还原Q、loss、梯度和λ。三fresh世界仍只是同一D/S训练配对上的需求重复，不能宣称统计收敛或普遍泛化。',
        '命令：`C:\\tool\\python\\python.exe scripts/exp096_run.py --phase all`；同命令恢复；`--phase report`只生成报告。分支exp096-timing-constraint-training；提交见backup_receipt.json。新代码/协议/compact/图/报告推送，不上传模型，不ZIP。不自动启动联合训练。','']
    for f in sorted((ROOT/'figures').glob('*.png')):lines.append(f"![{f.stem}](../../{f.as_posix()})")
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines),encoding='utf8')
    r.write(ROOT/'manifest.json',{str(p):dict(bytes=p.stat().st_size,sha256=r.digest(p)) for folder in ('worlds','fixed_lambda','adaptive_lambda') for p in (ROOT/folder).glob('*') if p.is_file()})
    r.write(ROOT/'completion_audit.json',dict(at=r.now(),execution_complete=out['execution_complete'],branch=out['branch'],checks=out['checks'],
        states=out['states'],physical=b,source_models_unchanged=all(r.digest(Path(f))==h for f,h in review.FILES.items()),active_seconds=session['active_seconds']))

def backup():
    files=[Path(__file__),*DOC.glob('*.md'),*ROOT.glob('*.json'),*ROOT.glob('*.jsonl')]
    for sub in ('compact','feedback','figures'):files+=list((ROOT/sub).glob('*'))
    files=[str(p) for p in files if p.is_file()]
    def git(*args):return subprocess.run(['git',*args],capture_output=True,text=True,check=True,timeout=90)
    try:
        git('add','-f','--',*files);git('commit','-m','EXP096 archive timing continuation training and independent evaluation')
        sha=git('rev-parse','HEAD').stdout.strip();git('push','-u','origin','exp096-timing-constraint-training')
        r.write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha,pushed=True))
    except Exception as e:r.write(ROOT/'backup_receipt.json',dict(at=r.now(),pushed=False,error=str(e)))

def all_phases():
    ROOT.mkdir(parents=True,exist_ok=True)
    with run_lock(RunFiles(ROOT,nested=True)):
        start=time.perf_counter();path=ROOT/'sessions.json';s=r.read(path) if path.exists() else dict(active_seconds=0,jobs=[],status='preparing')
        if s.get('running'):
            # Do not restart while an orphan project worker may still be advancing physics.
            pid=s['running']['pid']
            import ctypes
            handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
            if handle:
                code=ctypes.c_ulong();ctypes.windll.kernel32.GetExitCodeProcess(handle,ctypes.byref(code));ctypes.windll.kernel32.CloseHandle(handle)
                if code.value==259:raise RuntimeError(f'Owned worker PID {pid} still running; no duplicate launch')
            s['active_seconds']+=s['running']['reservation'];s['jobs'].append(dict(**s.pop('running'),status='interrupted_conservative_charge'))
        base=s['active_seconds']
        def account():s.update(active_seconds=base+time.perf_counter()-start,at=r.now());r.write(path,s)
        plan=register();limit=min(10800,43200-plan['prior_active_seconds'])
        def launch(job):
            done=ROOT/f'jobs/{job.replace(":",".")}.json'
            if done.exists():assert r.read(done)['protocol']==r.fp(plan);return
            account();remaining=limit-s['active_seconds']-300
            if remaining<240:raise RuntimeError('Insufficient activity budget at complete boundary')
            if (ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at completed job boundary')
            cmd=[sys.executable,__file__,'--phase','worker','--job',job];log=ROOT/f'{job.replace(":",".")}.log'
            with log.open('a',encoding='utf8') as f:
                child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));tick=time.perf_counter()
                s['running']=dict(job=job,pid=child.pid,reservation=remaining);s['status']='running';account();print(f'{r.now()} {job} PID={child.pid} budget_remaining={remaining:.0f}s',flush=True)
                while child.poll() is None:
                    if time.perf_counter()-tick>=remaining:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True);child.wait();break
                    time.sleep(2);account()
                record=s.pop('running');record.update(seconds=time.perf_counter()-tick,exit_code=child.returncode);s['jobs'].append(record);account()
                if child.returncode!=0:raise RuntimeError(f'Job failed {job}; see {log}')
                r.write(done,dict(protocol=r.fp(plan),**record))
        try:
            audit(plan);account()
            for pol in ('before','2h'):launch(f'validation:0:{pol}')
            for i in range(8):
                if i==4:
                    branchfile=ROOT/'budget_branch.json'
                    if branchfile.exists():branch=r.read(branchfile)
                    else:
                        complete=[r.read(p) for p in (ROOT/'compact').glob('*.json')];rate=sum(v['seconds'] for v in complete)/(168*len(complete))
                        updates=[r.read(p)['update_seconds'] for p in (ROOT/'feedback').glob('*.json')];update_mean=float(np.mean(updates))
                        account();remaining=limit-s['active_seconds'];need8=1.25*(29*168*rate+8*update_mean)+300
                        need4=1.25*(15*168*rate)+300
                        if remaining<need4:raise RuntimeError('Even four-world test branch cannot fit remaining budget')
                        branch=dict(worlds=8 if remaining>=need8 else 4,reason='time-only registered estimate',seconds_per_gs=rate,
                            remaining_seconds=remaining,estimate_8_remaining=need8,estimate_4_remaining=need4,at=r.now())
                        r.write(branchfile,branch)
                    if branch['worlds']==4:break
                launch(f'train_reference:{i}:2h')
                for arm in ARMS:launch(f'train:{i}:{arm}')
                if i in (3,7):
                    for arm in ARMS:launch(f'validation:0:{arm}:{i+1}')
                # ETA from actual physical worlds plus measured update/checkpoint overhead.
                complete=[r.read(p) for p in (ROOT/'compact').glob('*.json')];rate=sum(v['seconds'] for v in complete)/(168*len(complete))
                count=45-len(complete);estimate=1.25*(count*168*rate)+300;account()
                r.write(ROOT/'estimate.json',dict(at=r.now(),completed_worlds=len(complete),seconds_per_gs=rate,remaining_upper_seconds=estimate,
                    beijing_finish=(datetime.now().astimezone()+timedelta(seconds=estimate)).isoformat(),branch_decision_after_world4=True))
            for i in range(3):
                for pol in ['before',*ARMS,'2h','24h']:launch(f'test:{i}:{pol}')
            s['status']='evaluation_complete';account();report(plan);account();s['status']='complete';account()
            report(plan);account()
            if limit-s['active_seconds']>180:backup()
        except BaseException as e:
            s['status']='stopped';s['error']=str(e);account();r.write(ROOT/'failure.json',dict(at=r.now(),error=str(e),traceback=traceback.format_exc()))
            report(plan);raise
        finally:
            account();r.write(ROOT/'final_receipt.json',dict(at=r.now(),status=s['status'],active_seconds=s['active_seconds'],budget=budget()))

def main():
    torch.set_num_threads(1);p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','audit','worker','report'],default='all');p.add_argument('--job');args=p.parse_args()
    if args.phase=='all':all_phases()
    elif args.phase=='audit':audit(register())
    elif args.phase=='report':report(r.read(ROOT/'protocol.json'))
    else:
        plan=register()
        if args.job.startswith('train_reference:'):
            i=int(args.job.split(':')[1]);c=next(c for c in plan['cases'] if c['part']=='train' and c['index']==i)
            collect(plan,c,imported(),f'train.{i:02d}.2h',policy='2h')
        else:worker(plan,args.job)

if __name__=='__main__':main()
