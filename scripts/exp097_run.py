"""EXP097: bounded, fixed-within-world D/S/T joint learning."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,os,pickle,subprocess,time,traceback
from copy import deepcopy
from dataclasses import asdict,replace
from datetime import datetime,timedelta
import numpy as np
import torch
from scripts import exp096_run as prev,exp095_run as review,exp094_run as old
from scripts.exp094_run import r,ds,physics,statistics,publish,RunFiles,run_lock,Transition
from edge_joint.adaptive_training import components
from edge_joint.joint_collection import proposal,advance
from edge_d._engine.edge_rl.replay import SReplay
from edge_joint.adaptive_storage import random_state,restore_random

ROOT=Path('runs/results/EXP097');DOC=Path('research/EXP097');ARMS=['t_only','joint'];LAMBDA=1.806951360332051
DS_PATH=old.SOURCE/'seed20261113/resume_latest.pt';DS_SHA='f76517797c38f060ed2c629aec72ffce2c5f7a5d4806103bef9ed50a5e178930'
T_PATH=prev.ROOT/'adaptive_lambda/last.pt';T_HASH='9c91379f48b22e5bbdd3c7717478404a413fa0189c593b848026522c5118c2fe'
POLICIES=['before','t_only','joint','2h_original_DS','2h_joint_DS','24h_original_DS','24h_joint_DS']

def fresh_t():
    a=prev.imported();v=torch.load(T_PATH,map_location='cpu',weights_only=False)
    assert v['protocol']==r.fp(r.read(prev.ROOT/'protocol.json')) and v['arm']=='adaptive_lambda' and v['worlds']==8 and v['current'] is None
    a.restore(v['agent']);assert a.arm=='B' and a.updates==4008 and len(a.replay)==2004 and a.lam==LAMBDA
    assert r.old.weights_digest(a.online.state_dict())==T_HASH
    return a

def source_bundle():
    v=torch.load(DS_PATH,map_location='cpu',weights_only=False);last=torch.load(old.SOURCE/'seed20261113/last.pt',map_location='cpu',weights_only=False)
    assert old.state_equal(v['d'],last['d']) and old.state_equal(v['s']['online'],last['s_online'])
    cfg=r.settings(20261113);d,s,_,_,g,_=components(cfg);d.load_state_dict(v['d']);s.load_state_dict(v['s']);s.actions=v['s_actions'];g.load_state_dict(v['gate'])
    t=fresh_t();opt=torch.optim.Adam(d.parameters(),lr=3e-4)
    return dict(d=d.state_dict(),s=s.state_dict(),s_actions=s.actions,gate=g.state_dict(),dopt=opt.state_dict(),T=t.state(),
        B=((169-np.arange(1,169))*(-(1+LAMBDA)/167)).tolist(),worlds=0,ds_worlds=[],D_new=0,S_new=0,T_new=0,
        work=None,T_history=[],source_rng=v['rng'],historical_S_replay=dict(path=str(DS_PATH),size=len(next(iter(v['replay']['columns'].values())))),
        source_D_updates=v['d_updates'],source_S_updates=s.updates,source_T_updates=4008,source_decisions=t.decisions)

def models(bundle):
    cfg=r.settings(20261113);d,s,_,_,g,_=components(cfg);d.load_state_dict(bundle['d']);s.load_state_dict(bundle['s']);s.actions=bundle['s_actions'];g.load_state_dict(bundle['gate'])
    for net in (d,s.online,s.target,g):net.eval()
    a=prev.imported();a.restore(bundle['T']);opt=torch.optim.Adam(d.parameters(),lr=3e-4);opt.load_state_dict(bundle['dopt'])
    return (replace(cfg,freeze_ds=True),d,s,g),a,opt

def sync_bundle(b,m,a,opt):
    b.update(d=m[1].state_dict(),s=m[2].state_dict(),s_actions=m[2].actions,gate=m[3].state_dict(),T=a.state(),dopt=opt.state_dict())

def save(plan,arm,b,name='resume_latest'):
    path=ROOT/f'{arm}/{name}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,dict(protocol=r.fp(plan),arm=arm,bundle=b))

def load(plan,arm):
    v=torch.load(ROOT/f'{arm}/resume_latest.pt',map_location='cpu',weights_only=False)
    assert v['protocol']==r.fp(plan) and v['arm']==arm;return v['bundle']

def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    assert r.digest(DS_PATH)==DS_SHA
    assert r.digest(old.SOURCE/'seed20261113/last.pt')==review.FILES[(old.SOURCE/'seed20261113/last.pt').as_posix()]
    cases=[dict(id=f'{part}.{i}',part=part,index=i,seed=20261113,slots=168,split=split,
        **{k:r.stable_seed('EXP097-v1',part,i,k) for k in ('population','scene','decoder','d_noise','sampling')})
        for part,n,split in [('train',4,'train'),('validation',1,'fixed'),('test',3,'holdout')] for i in range(n)]
    oldcases=r.read(old.SOURCE/'learning_plan.json')['cases']
    p94=r.read(old.ROOT/'protocol.json');oldcases+=p94['cases']+p94['diagnostics']+[p94['smoke']]
    oldcases+=r.read(review.ROOT/'protocol.json')['cases']+r.read(prev.ROOT/'protocol.json')['cases']
    keys=[v[k] for v in cases for k in ('population','scene','decoder','d_noise','sampling')]
    assert len(keys)==len(set(keys)) and not set(keys)&{c[k] for c in oldcases for k in ('population','scene','decoder')}
    deps=r.dependencies()
    for f in ('edge_joint/joint_collection.py','scripts/exp097_run.py','scripts/exp097_report.py','scripts/exp096_run.py','scripts/exp095_run.py','scripts/exp094_run.py','scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py','research/EXP097/PROTOCOL.md','research/EXP097/TASK.md'):deps[f]=r.digest(Path(f))
    prior=r.read(prev.ROOT/'protocol.json')['prior_active_seconds']+r.read(prev.ROOT/'final_receipt.json')['active_seconds']
    p=dict(baseline='aa7fbbf6e5fc2f6280f3fbd0c8ee614016f2ccdf',cases=cases,dependencies=deps,source_DS=dict(path=str(DS_PATH),sha256=DS_SHA),
        source_T=dict(path=str(T_PATH),sha256=r.digest(T_PATH),online=T_HASH),source_behavior=review.FILES['runs/results/EXP093/seed20261113/last.pt'],
        candidate=r.read(prev.ROOT/'protocol.json')['candidate'],scales=r.read(old.ROOT/'scales.json'),lambda_value=LAMBDA,b0=prev.B0,
        source_protocol=r.fp(r.read(prev.ROOT/'protocol.json')),T_rng_contract='exact source independent behavior/sampling streams, continued independently per arm',
        active_limit=10800,prior_active_seconds=prior,physical_limit=6552,gradient_attempt_limit=6771,policies=POLICIES,
        physical_semantics='original episode; explicit fixed-weight external collection only; no legacy gate credit')
    dest=ROOT/'protocol.json'
    if dest.exists():assert r.read(dest)==p,'Scientific/source identity changed'
    else:r.write(dest,p)
    return p

class StreamSink:
    def __init__(self,run,offset):
        self.gs_offset=offset;root=ROOT/f'shards/{run}';root.mkdir(parents=True,exist_ok=True)
        self.path=root/f'attempt{len(list(root.glob("attempt*")))}';self.path.mkdir();self.seen=set();self.records=[];self.total=0
    def prefix(self,sim,gs,excluded):
        records=sim.transitions
        for t in records:
            key=(t.request_id,t.stage_index)
            assert key not in self.seen;self.seen.add(key)
            if excluded and sim.dispatch_tags is not None:
                t.version,t.collection_step,t.window_index=sim.dispatch_tags.pop(key)
            assert t.collection_step<=gs and t.mask[t.action] and np.isfinite(t.obs).all() and np.isfinite(t.reward)
        file=self.path/f'{gs-self.gs_offset:03d}{".excluded" if excluded else ""}.pkl'
        with file.with_suffix('.tmp').open('wb') as f:pickle.dump(records,f,protocol=5)
        os.replace(file.with_suffix('.tmp'),file)
        self.records.append(dict(path=str(file),sha256=r.digest(file),bytes=file.stat().st_size,count=len(records),gs=gs,excluded=excluded))
        self.total+=len(records);sim.transitions=[]
        assert self.total+len(sim.dispatch_tags)==sim.decisions
        if excluded:assert self.total==sim.decisions

def budget():
    p=ROOT/'budget.json'
    return r.read(p) if p.exists() else dict(attempted_gs=0,completed_gs=0,events=0,tail_seconds=0,gradient_attempts=0,roles={'D':0,'S':0,'T':0})

def physical(run,p,start,**kw):
    b=budget()
    if start:assert b['attempted_gs']<6552;b['attempted_gs']+=1;b['tail_seconds']+=8 if p==168 else 0
    else:b['completed_gs']+=1;b['events']+=kw['events']
    r.write(ROOT/'budget.json',b);z=dict(run=run,period=p,start=start,at=r.now(),**kw)
    with (ROOT/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(z)+'\n')
    r.write(ROOT/'progress.json',z)

def grad(role):
    b=budget();assert b['gradient_attempts']<6771;b['gradient_attempts']+=1;b['roles'][role]+=1;r.write(ROOT/'budget.json',b)

def collect(plan,c,b,run,train=False,policy=None):
    m,a,opt=models(b);cfg,d,s,g=m
    identity=r.fp(dict(plan=r.fp(plan),case=c,run=run,DS=r.hashes(d,s),T=r.old.weights_digest(a.online.state_dict()),
        train=train,policy=policy,B=b['B'],versions=[b['worlds'],s.version],behavior=a.behavior.bit_generator.state))
    dest=ROOT/f'worlds/{run}.json'
    if dest.exists():v=r.read(dest);assert v['identity']==identity;return v
    tick=time.perf_counter();before=r.hashes(d,s);beforeT=deepcopy(a.state());s_actions=s.actions
    e=r.world(c,plan['candidate']);ctx=physics.context();sim=None;rows=[];cohorts=[];trans=[];Drows=[]
    sink=StreamSink(run,5040+b['worlds']*168) if train else None
    def propose(p):return proposal(e,sim,ctx,p,c,m,training=train,noise_seed=r.stable_seed(c['d_noise'],p),features=physics.features,compact48=physics.compact48,slog=physics.slog)
    prepared=propose(1);deployment_id=0
    for p in range(1,169):
        physical(run,p,True);st=time.perf_counter();ne=sim.events if sim else 0
        obs=None if p==1 else [*prepared['x'],(169-p)/167]
        eps=.2-.15*min(1,(a.decisions-b['source_decisions'])/501) if train else 0.
        act,q,explore=(1,None,False) if p==1 else a.act(obs,eps)
        if p>1 and policy:act=int(policy=='2h' or (policy=='24h' and (p-1)%12==0));q=None;explore=False
        if train and p>1:a.decisions+=1
        sim,z,cohort=advance(e,sim,ctx,p,c,m,prepared,act,training=train,sink=sink,factory=r.ForkableMeasuredSimulator,settle=physics.settle)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        changed=z['active_matrix']!=z['old_matrix']
        if changed:deployment_id+=1
        z.update(t_action=None if p==1 else act,q_centered=q,epsilon_T=eps,explored=explore,deployment_id=deployment_id,
                 D_version=b['D_new'],S_version=s.version,T_version=a.updates,noise_key=r.stable_seed(c['d_noise'],p),sigma=.5 if train else 0.)
        if train:Drows.append(dict(f=prepared['f'],z=prepared['z'],mean=prepared['mean'],log_prob=prepared['log_prob'],period=p,action=z['action'],candidate=z['candidate_matrix']))
        rows.append(z);cohorts.append(cohort);nxt=propose(p+1) if p<168 else None
        if p>1:
            rel=[rows[-2]]+([z] if p==168 else [])
            trans.append(Transition(obs,act,[*nxt['x'],(168-p)/167] if nxt else [0.]*54,p==168,p,169-p,
                z['holding_cost']+z['switch_cost'],sum(sum(v['penalized_delays']) for v in rel),sum(v['requests'] for v in rel),
                sum(e.cost['delay_weight']*(v['e2e_penalized'] or 0) for v in rel),c['id'],'EXP097_factual',
                prepared['audit']['deployment_age_seconds']/3600,prepared['audit']['command_age_seconds']/3600,a.decisions))
        prepared=nxt;physical(run,p,False,seconds=time.perf_counter()-st,events=sim.events-ne,inflight=sim.active_requests)
    ledger=ds.attach_real_completions(rows,sim);metrics=statistics(rows,ledger,sim.active_requests)
    assert before==r.hashes(d,s) and a.updates==beforeT['meta']['updates']
    assert old.state_equal(a.online.state_dict(),beforeT['online']) and old.state_equal(a.optimizer.state_dict(),beforeT['optimizer'])
    if not train:assert old.state_equal(a.state(),beforeT)
    assert max(z['conservation_error'] for z in rows)<1e-6 and max(z['capacity_error'] for z in rows)<1e-6
    c1=rows[0]['holding_cost']+rows[0]['switch_cost'];C=metrics['total'];P=metrics['penalized_sum'];sc=a.scales
    ud=[-(rows[0]['holding_cost']+rows[0]['switch_cost'])/sc['C0']]+a.utilities(trans)
    assert np.isclose(sum(ud),-C/sc['C0']-LAMBDA*P/sc['P0']) and sum(t.released_N for t in trans)==metrics['requests']
    metrics.update(completion_rate=metrics['completed']/metrics['requests'],utility_cost=-(C-c1)/sc['C0'],utility_delay=-P/sc['P0'],
        utility=-(C-c1)/sc['C0']-P/sc['P0'],utility_all=-C/sc['C0']-P/sc['P0'])
    v=dict(identity=identity,case=c,run=run,train=train,rows=rows,ledger=ledger,metrics=metrics,T_transitions=[asdict(t) for t in trans],D_utilities=ud,
        behavior_after=a.behavior.bit_generator.state,decisions_after=a.decisions,s_actions_after=s.actions,s_decisions=sim.decisions,
        DS_hashes=before,T_hash=r.old.weights_digest(a.online.state_dict()),seconds=time.perf_counter()-tick,
        candidate_calls=168,candidate_seconds=sum(z['candidate_decode_seconds'] for z in rows),
        trace_hash=r.fp([[x[k] for k in ('id','arrival','service','access')] for x in ledger]),S_shards=sink.records if sink else [],
        collected_S=sink.total if sink else 0,source_B=b['B'])
    if train:
        path=ROOT/f'D_samples/{run}.pt';path.parent.mkdir(parents=True,exist_ok=True);publish(path,Drows)
        v['D_samples']=dict(path=str(path),sha256=r.digest(path));assert sink.total==sim.decisions
    r.write(dest,v)
    compact={k:x for k,x in v.items() if k not in ('rows','ledger','T_transitions')}
    compact['rows']=[{k:x for k,x in z.items() if k not in ('completed_delays','penalized_delays','censored_requests')} for z in rows]
    r.write(ROOT/f'compact/{run}.json',compact);return v

def same_flow(a,b,same_ds=True):
    assert a['trace_hash']==b['trace_hash'] and a['metrics']['requests']==b['metrics']['requests']
    r.old.same_flow(a['rows'],b['rows'])
    if same_ds:assert a['rows'][0]['active_matrix']==b['rows'][0]['active_matrix']

def T_block(plan,arm,i):
    b=load(plan,arm)
    if b['worlds']>i:save(plan,arm,b,'last');return
    assert b['worlds']==i
    c=next(c for c in plan['cases'] if c['part']=='train' and c['index']==i);run=f'train.{i}.{arm}'
    if b['work'] is None:
        v=collect(plan,c,b,run,True)
        if arm=='joint':
            other=r.read(ROOT/f'worlds/train.{i}.t_only.json');same_flow(v,other,same_ds=i==0)
            if i==0:
                for x,y in zip(v['rows'],other['rows']):
                    for k in ('candidate_matrix','t_action','active_matrix','reward_raw'):assert x[k]==y[k],k
                assert v['collected_S']==other['collected_S']
                r.write(ROOT/'first_world_equivalence.json',dict(exact_candidates_actions_layouts_rewards=True,S_count_equal=True,same_flow=True))
        m,a,opt=models(b);b['s_actions']=v['s_actions_after'];m[2].actions=b['s_actions'];a.behavior.bit_generator.state=v['behavior_after'];a.decisions=v['decisions_after']
        b['T_history'].append(dict(world=i-1,replay_count=len(a.replay),exposures=a.exposures,content_hashes=a.content_hashes))
        a.replay=SReplay(20000,10**12);a.content_hashes=[];a.exposures=[]
        a.add([Transition(**x) for x in v['T_transitions']]);a.block_sync();b['work']=dict(kind='T',world=i,steps=0,log_bytes=0)
        sync_bundle(b,m,a,opt);save(plan,arm,b)
    m,a,opt=models(b);assert b['work']['kind']=='T' and b['work']['world']==i
    logpath=ROOT/f'{arm}/T.{i}.jsonl'
    if logpath.exists():
        with logpath.open('r+b') as f:f.truncate(b['work']['log_bytes'])
    tick=time.perf_counter()
    for j in range(b['work']['steps'],334):
        grad('T');log=a.update();b['T_new']+=1;b['work']['steps']=j+1
        with logpath.open('ab') as f:f.write((json.dumps(log)+'\n').encode());b['work']['log_bytes']=f.tell()
        if (j+1)%16==0 or j==333:sync_bundle(b,m,a,opt);save(plan,arm,b)
    assert len(a.replay)==167 and a.updates==4008+334*(i+1)
    b['worlds']=i+1;b['work']=None;sync_bundle(b,m,a,opt);save(plan,arm,b);save(plan,arm,b,'last')
    r.write(ROOT/f'updates/T.{i}.{arm}.json',dict(new_updates=334,total=a.updates,active_replay=167,seconds=time.perf_counter()-tick,
        online=r.old.weights_digest(a.online.state_dict()),lambda_value=a.lam,b0=a.b))

def read_shard(info):
    path=Path(info['path']);assert r.digest(path)==info['sha256']
    with path.open('rb') as f:return pickle.load(f)

def DS_block(plan,i):
    b=load(plan,'joint')
    if i in b['ds_worlds']:save(plan,'joint',b,'last');return
    assert b['worlds']==i+1
    v=r.read(ROOT/f'worlds/train.{i}.joint.json');m,a,opt=models(b);cfg,d,s,g=m
    if b['work'] is None:
        assert v['DS_hashes']==r.hashes(d,s) and v['source_B']==b['B']
        samples=torch.load(v['D_samples']['path'],map_location='cpu',weights_only=False)
        assert r.digest(Path(v['D_samples']['path']))==v['D_samples']['sha256']
        returns=np.cumsum(v['D_utilities'][::-1])[::-1].copy();oldB=np.array(b['B']);logs=[]
        for sample in samples:
            mean=d.mean_from_features(sample['f']);lp=torch.distributions.Normal(mean,.5).log_prob(sample['z']).sum()
            assert np.allclose(mean.detach().numpy(),sample['mean'].numpy(),atol=1e-6,rtol=1e-5)
            assert np.isclose(float(lp.detach()),sample['log_prob'],atol=1e-5)
            logs.append(lp)
        loss=-(torch.stack(logs)*torch.tensor(returns-oldB,dtype=torch.float32)).mean()
        before=r.old.weights_digest(d.state_dict());grad('D');opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(d.parameters(),5.,error_if_nonfinite=True)
        assert float(norm)>0;opt.step();after=r.old.weights_digest(d.state_dict());assert before!=after
        b['B']=(oldB+(returns-oldB)/16).tolist();b['D_new']+=1;b['work']=dict(kind='S',world=i,next_prefix=0,budget=0,rng=np.random.default_rng(plan['cases'][i]['sampling']).bit_generator.state,log_bytes=0)
        # Plan cases list starts with all four train cases, matching i.
        sync_bundle(b,m,a,opt);save(plan,'joint',b)
        r.write(ROOT/f'updates/D.{i}.json',dict(loss=float(loss.detach()),grad=float(norm),before=before,after=after,
            returns=returns.tolist(),baseline_old=oldB.tolist(),baseline_new=b['B'],all_candidates=168,
            action_counts={name:sum(z['action']==name for z in samples) for name in ('BOOTSTRAP','KEEP','REDEPLOY')},EMA_updates=1))
    else:assert b['work']['kind']=='S' and b['work']['world']==i
    m,a,opt=models(b);cfg,d,s,g=m;replay=SReplay(25000,128);infos=[z for z in v['S_shards'] if not z['excluded']]
    assert len(infos)==168
    # Deterministically rebuild ring/pruning from immutable shards, not large checkpoint copies.
    for info in infos[:b['work']['next_prefix']]:replay.add(read_shard(info));replay.prune(info['gs'])
    rng=np.random.default_rng();rng.bit_generator.state=b['work']['rng'];tick=time.perf_counter()
    logpath=ROOT/f'joint/S.{i}.jsonl'
    if logpath.exists():
        with logpath.open('r+b') as f:f.truncate(b['work']['log_bytes'])
    for j in range(b['work']['next_prefix'],168):
        info=infos[j];fresh=read_shard(info);replay.add(fresh);replay.prune(info['gs']);b['work']['budget']+=8
        used=b['work']['budget'] if len(replay)>=128 else 0;b['work']['budget']-=used;metrics=[]
        for _ in range(used):
            grad('S');log=s.update(replay.sample(128,info['gs'],rng));metrics.append(log);b['S_new']+=1
        if used:s.version+=1
        rec=dict(prefix=j+1,gs=info['gs'],fresh=len(fresh),cross_period=sum(t.collection_step<info['gs'] for t in fresh),
            used=used,deferred=b['work']['budget'],replay=len(replay),version=s.version,updates=s.updates,metrics=metrics)
        with logpath.open('ab') as f:f.write((json.dumps(rec)+'\n').encode());b['work']['log_bytes']=f.tell()
        b['work'].update(next_prefix=j+1,rng=rng.bit_generator.state);sync_bundle(b,m,a,opt);save(plan,'joint',b)
    b['ds_worlds'].append(i);b['work']=None;sync_bundle(b,m,a,opt);save(plan,'joint',b);save(plan,'joint',b,'last')
    assert s.updates==40320+b['S_new']
    r.write(ROOT/f'updates/S.{i}.json',dict(new_updates=sum(json.loads(z)['used'] for z in logpath.read_text().splitlines()),
        total_updates=s.updates,seconds=time.perf_counter()-tick,closed=sum(z['count'] for z in infos),excluded=sum(z['count'] for z in v['S_shards'] if z['excluded']),
        source_target=r.old.weights_digest(b['s']['target']),online=r.old.weights_digest(b['s']['online']),prefixes=168,replay_capacity=25000,max_age=128))

def initial(plan):
    v=torch.load(ROOT/'before.pt',map_location='cpu',weights_only=False);assert v['protocol']==r.fp(plan);return v['bundle']

def evaluate(plan,part,i,policy,mark=''):
    joint=policy in ('joint','2h_joint_DS','24h_joint_DS')
    b=load(plan,'joint') if joint else load(plan,'t_only') if policy=='t_only' else initial(plan)
    c=next(c for c in plan['cases'] if c['part']==part and c['index']==i)
    run=f'{part}.{i}.{policy}'+(f'.{mark}' if mark else '')
    v=collect(plan,c,b,run,policy='2h' if policy.startswith('2h') else '24h' if policy.startswith('24h') else None)
    if part=='validation' and policy in ARMS:
        ref=r.read(ROOT/'worlds/validation.0.2h_original_DS.json');same_flow(v,ref,same_ds=policy=='t_only')
        c=review.compare(v['metrics'],ref['metrics']);safe=all(c['checks'][k] for k in ('completion_rate','censored','dropped','terminal','severe'))
        feasible=c['checks']['completed_1pct'] and c['checks']['penalized_1pct'];violation=max(0,c['e2e_percent']/100-.01,c['penalty_percent']/100-.01)
        rank=[not safe,not feasible,v['metrics']['total'] if feasible else violation,-b['worlds']];dest=ROOT/f'{policy}/best.json'
        if not dest.exists() or rank<r.read(dest)['rank']:
            save(plan,policy,b,'best');r.write(dest,dict(rank=rank,worlds=b['worlds'],infeasible=not(safe and feasible),tested=False,DS=v['DS_hashes'],T=v['T_hash']))

def audit(plan):
    b=source_bundle();m,a,opt=models(b);assert a.b==prev.B0 and a.lam==LAMBDA and not opt.state
    assert r.hashes(m[1],m[2])['D']=='115eca86eeae6335e4a7f0872e74a8f8e53ecd0ed99c0b4c7c222ca5f4a3ff44'
    assert r.hashes(m[1],m[2])['S_online']=='dda4e3690ed5b694eabef33b310d58b47b958410aebca30028afe1ebeeb16b71'
    # A real saved transition checks initial S greedy inference and valid masks.
    source=torch.load(DS_PATH,map_location='cpu',weights_only=False);cols=source['replay']['columns']
    x=cols['obs'][0].numpy();mask=cols['mask'][0].numpy();oldmodel=old.model(r.read(old.ROOT/'protocol.json'))
    assert m[2].scheduler(np.random.default_rng(1),0)(x,mask)==oldmodel[2].scheduler(np.random.default_rng(1),0)(x,mask)
    assert 'collection_step' in cols and 'version' in cols and 'request_id' in cols
    c=plan['cases'][0];e=r.world(c,plan['candidate']);f=m[1].features(e);mean=m[1].mean_from_features(f);z=mean.detach()+.5*torch.ones_like(mean)
    lp=torch.distributions.Normal(mean,.5).log_prob(z).sum();re=torch.distributions.Normal(m[1].mean_from_features(f.clone()),.5).log_prob(z.clone()).sum();assert torch.equal(lp,re)
    P=np.arange(168,dtype=float)+1;cost=np.ones(168)*.3;released=np.r_[0,P[:-2],P[-2]+P[-1]]
    u=-cost/a.scales['C0']-LAMBDA*released/a.scales['P0']
    assert np.isclose(u.sum(),-cost.sum()/a.scales['C0']-LAMBDA*P.sum()/a.scales['P0'])
    assert np.isclose(u[1:].sum(),-(cost.sum()-cost[0])/a.scales['C0']-LAMBDA*P.sum()/a.scales['P0'])
    before=np.array(b['B']);G=np.cumsum(u[::-1])[::-1];after=before+(G-before)/16;assert a.b==prev.B0 and not np.array_equal(before,after)
    for arm in ARMS:
        if not (ROOT/f'{arm}/resume_latest.pt').exists():save(plan,arm,b)
        restored=load(plan,arm)
        if restored['worlds']==0 and restored['work'] is None:assert old.state_equal(b,restored)
    if not (ROOT/'before.pt').exists():publish(ROOT/'before.pt',dict(protocol=r.fp(plan),bundle=b))
    r.write(ROOT/'zero_audit.json',dict(at=r.now(),DS=r.hashes(m[1],m[2]),T=T_HASH,source_S_target_is_online=r.hashes(m[1],m[2])['S_target']==r.hashes(m[1],m[2])['S_online'],
        source_S_updates=m[2].updates,source_S_actions=b['s_actions'],source_replay=b['historical_S_replay'],T_history=len(a.replay),
        Gaussian_recompute=True,bootstrap_credit=True,baseline_old_first=True,restore_exact=True,optimizer_steps=0,
        source_sha=dict(DS=DS_SHA,T=r.digest(T_PATH)),runtime=dict(python=sys.version,torch=torch.__version__,threads=torch.get_num_threads())))

def report(plan):
    from scripts.exp097_report import build
    build(plan)

def backup():
    files=[Path(__file__),Path('scripts/exp097_report.py'),Path('edge_joint/adaptive_training.py'),Path('edge_joint/joint_collection.py'),*DOC.glob('*.md'),*ROOT.glob('*.json'),*ROOT.glob('*.jsonl')]
    for sub in ('compact','updates','figures'):files+=list((ROOT/sub).glob('*'))
    files=[str(p) for p in files if p.is_file()]
    def git(*args):return subprocess.run(['git',*args],check=True,text=True,capture_output=True,timeout=90)
    try:
        git('add','-f','--',*files);git('commit','-m','EXP097 archive bounded joint learning and seven-policy independent evaluation')
        sha=git('rev-parse','HEAD').stdout.strip();git('push','-u','origin','exp097-joint-persistent-deployment');r.write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha,pushed=True))
    except Exception as e:r.write(ROOT/'backup_receipt.json',dict(at=r.now(),pushed=False,error=str(e)))

def all_phases():
    with run_lock(RunFiles(ROOT,nested=True)):
        start=time.perf_counter();path=ROOT/'sessions.json';s=r.read(path)
        if s.get('running'):
            import ctypes
            pid=s['running']['pid'];handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
            if handle:
                code=ctypes.c_ulong();ctypes.windll.kernel32.GetExitCodeProcess(handle,ctypes.byref(code));ctypes.windll.kernel32.CloseHandle(handle)
                if code.value==259:raise RuntimeError(f'Worker {pid} still active; no duplicate run')
            s['active_seconds']+=s['running']['reservation'];s['jobs'].append(dict(**s.pop('running'),status='interrupted_conservative_charge'))
        base=s['active_seconds']
        def account():s.update(active_seconds=base+time.perf_counter()-start,at=r.now());r.write(path,s)
        plan=register();limit=min(10800,43200-plan['prior_active_seconds'])
        def launch(job):
            done=ROOT/f'jobs/{job.replace(":",".")}.json'
            if done.exists():assert r.read(done)['protocol']==r.fp(plan);return
            account();remaining=limit-s['active_seconds']-600
            if remaining<180:raise RuntimeError('Insufficient time; stopped at recoverable boundary')
            if (ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at job boundary')
            if job.split(':')[0] in ('train','validation','test') and budget()['attempted_gs']+168>6552:raise RuntimeError('Physical budget insufficient')
            log=ROOT/f'{job.replace(":",".")}.log'
            with log.open('a',encoding='utf8') as f:
                child=subprocess.Popen([sys.executable,__file__,'--phase','worker','--job',job],stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));tick=time.perf_counter()
                s['running']=dict(job=job,pid=child.pid,reservation=remaining);s['status']='running';account();print(f'{r.now()} {job} PID={child.pid} remaining={remaining:.0f}s',flush=True)
                while child.poll() is None:
                    if time.perf_counter()-tick>=remaining:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True);child.wait();break
                    time.sleep(2);account()
                rec=s.pop('running');rec.update(seconds=time.perf_counter()-tick,exit_code=child.returncode);s['jobs'].append(rec);account()
                if child.returncode!=0:raise RuntimeError(f'Failed {job}; see {log}')
                r.write(done,dict(protocol=r.fp(plan),**rec))
        try:
            audit(plan);account()
            for p in ('before','2h_original_DS'):launch(f'validation:0:{p}')
            for i in range(4):
                if i==2:
                    dest=ROOT/'budget_branch.json'
                    if dest.exists():branch=r.read(dest)
                    else:
                        physical_jobs=[j['seconds'] for j in s['jobs'] if j['job'].split(':')[0] in ('train','validation')]
                        rate=sum(physical_jobs)/(168*len(physical_jobs));dssec=sum(j['seconds'] for j in s['jobs'] if j['job'].startswith('ds:'))
                        account();remain=limit-s['active_seconds'];need4=1.25*(28*168*rate+2*dssec)+600;need2=1.25*(21*168*rate)+600
                        if remain<need2:raise RuntimeError('Remaining time cannot support complete two-world test branch')
                        branch=dict(worlds=4 if remain>=need4 else 2,reason='time-only estimate',seconds_per_gs=rate,DS_block_seconds=dssec,remaining=remain,need4=need4,need2=need2,at=r.now())
                        r.write(dest,branch)
                    if branch['worlds']==2:break
                    launch('ds:1')
                for arm in ARMS:launch(f'train:{i}:{arm}')
                if i in (0,2):launch(f'ds:{i}')
                if i in (1,3):
                    for p in ('t_only','joint','2h_joint_DS'):launch(f'validation:0:{p}:{i+1}')
                if i==0:
                    rate=sum(j['seconds'] for j in s['jobs'] if j['job'].startswith(('validation:','train:')))/(4*168)
                    dssec=sum(j['seconds'] for j in s['jobs'] if j['job'].startswith('ds:'))
                    eta=1.25*(33*168*rate+2*dssec)+600
                    r.write(ROOT/'estimate.json',dict(at=r.now(),physics_and_T_seconds_per_gs=rate,DS_block_seconds=dssec,upper_remaining_seconds=eta,
                        beijing_estimate=(datetime.now().astimezone()+timedelta(seconds=eta)).isoformat(),hard_remaining=limit-s['active_seconds']))
            for i in range(3):
                for p in POLICIES:launch(f'test:{i}:{p}')
            s['status']='evaluation_complete';account();report(plan);account();s['status']='complete';account()
            r.write(ROOT/'final_receipt.json',dict(at=r.now(),status=s['status'],active_seconds=s['active_seconds'],budget=budget()))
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
        plan=register();v=args.job.split(':')
        if v[0]=='train':T_block(plan,v[2],int(v[1]))
        elif v[0]=='ds':DS_block(plan,int(v[1]))
        else:evaluate(plan,v[0],int(v[1]),v[2],v[3] if len(v)>3 else '')

if __name__=='__main__':main()
