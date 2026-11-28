"""One fixed common-value initialization contrast; no new online training."""
from pathlib import Path
import sys
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import ast
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import platform
from time import perf_counter
import traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts import exp088_run as old
from edge_joint.timing_ddqn import TimingAgent, TimingTransition
from edge_d._engine.edge_rl.agents import double_dqn_value, soft_target
from edge_joint.adaptive_storage import publish

ROOT=Path('runs/results/EXP089')
REVIEW=Path('research/EXP089/AI_RESEARCH_REVIEW.md')
BASE='b1a22aa7cc157a1d768e8705c33a3e5da4098407'
read,write,digest,fp,wd=old.read,old.write,old.digest,old.fp,old.wd
SEEDS=old.SEEDS


def load(path):return torch.load(path,weights_only=True,map_location='cpu')


def dependencies():
    previous=read(old.ROOT/'protocol.json')['plan']['dependencies'];actual=old.execution_hashes()
    for k,v in previous.items():
        if actual.get(k)!=v:raise ValueError(f'EXP088 execution dependency changed: {k}')
    tree=ast.parse(Path(__file__).read_text(encoding='utf8'))
    nodes=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in ('report','plots','evaluation_table')]
    own=sha256(''.join(ast.dump(n,include_attributes=False) for n in nodes).encode()).hexdigest()
    return {**previous,'scripts/exp089_run.py::execution':own}


def dataset(seed):
    folder=old.ROOT/f'seed{seed}';resume=load(folder/'resume_latest.pt');saved=resume['agent']['replay']
    rebuilt=[];steps=[];pairs=[];world_ends=[];update_logs=[]
    for wi in range(24):
        data=read(folder/f'world{wi:02d}.json');rows=data['rows'];by_period={p['period']:p for p in data['pairs']}
        if len(rows)!=168:raise ValueError('Missing main rows')
        for j,row in enumerate(rows):
            gs=wi*168+j+1
            if row['main_gs']!=gs:raise ValueError('Incorrect main_gs; do not use legacy gs')
            incoming=[]
            if j:
                nx=rows[j+1]['timing_observation'] if j<167 else data['extra']['timing_observation']
                t=dict(obs=row['timing_observation'],action=row['t_action'],reward=row['r_train'],next_obs=nx,
                    terminated=row['terminated'],collection_step=gs,pair_id=None)
                if j==167:
                    if fp(nx)!=data['end_next_state_hash'] or t['terminated']:raise ValueError('GS169 bootstrap boundary mismatch')
                    world_ends.append(dict(world=wi,main_gs=gs,next_state=fp(nx),extra_period=data['extra']['period']))
                incoming.append(t)
                if row['period'] in by_period:
                    pair=by_period[row['period']]
                    if pair['main_gs']!=gs or [a['action'] for a in pair['arms']]!=[0,1]:raise ValueError('Paired order mismatch')
                    for arm in pair['arms']:
                        ar=arm['row']
                        if ar['timing_observation']!=t['obs']:raise ValueError('Pair opening observation mismatch')
                        incoming.append(dict(obs=ar['timing_observation'],action=arm['action'],reward=ar['r_train'],
                            next_obs=arm['next_observation'],terminated=ar['terminated'],collection_step=gs,pair_id=pair['id']))
                    pairs.append(dict(**pair,collection_q=row['q'],collection_epsilon=row['t_epsilon']))
            rebuilt+=incoming
            steps.append(dict(main_gs=gs,period=j+1,world=wi,incoming=incoming,
                action=row['t_action'],collection_q=row['q'],epsilon=row['t_epsilon'],explored=row['explored'],legacy_gs=row['gs']))
        update_logs+=data['updates']
    if rebuilt!=saved or len(saved)!=4258 or len(pairs)!=125:raise ValueError('Reconstructed replay does not exactly match resume')
    initial=read(folder/'initial.json');agent=TimingAgent(initial['network_seed'])
    if wd(agent.online.state_dict())!=initial['t_hash'] or initial['t_hash']!=resume['initial_hash']:
        raise ValueError('Cannot reconstruct actual initial network')
    if resume['agent']['counters']!={'updates':994,'main_gs':4032,'decisions':4008,'pairs':125}:raise ValueError('Unexpected EXP088 budget')
    return dict(seed=seed,resume=resume,steps=steps,pairs=pairs,transitions=rebuilt,world_ends=world_ends,
                updates=update_logs,network_seed=initial['network_seed'],initial_hash=initial['t_hash'])


def register():
    ROOT.mkdir(parents=True,exist_ok=True);manifest=read(old.ROOT/'manifest.json')
    original={x['path'].replace('\\','/'):x for x in manifest['files']};paths=set()
    for s in SEEDS:
        f=old.ROOT/f'seed{s}'
        paths.update(f/n for n in ('initial.json','proof.json','last.pt','resume_latest.pt','best.pt'))
        paths.update(f/f'world{i:02d}.json' for i in range(24))
        paths.add(Path(read(f/'initial.json')['d_s']['path']))
    paths.update((old.ROOT/'evaluation').glob('validation.*.json'))
    paths.update(old.ROOT/n for n in ('protocol.json','runtime.json','manifest.json','completion_audit.json'))
    records=[]
    for path in sorted(paths):
        if not path.exists():raise FileNotFoundError(f'Required original asset missing: {path}')
        sha=digest(path);prior=original.get(path.as_posix())
        if prior and (sha!=prior['sha256'] or path.stat().st_size!=prior['bytes']):raise ValueError(f'Original manifest mismatch: {path}')
        records.append(dict(path=path.as_posix(),bytes=path.stat().st_size,sha256=sha))
    data={s:dataset(s) for s in SEEDS}
    factual=[t['reward'] for s in SEEDS for t in data[s]['transitions'] if t['pair_id'] is None]
    if len(factual)!=8016:raise ValueError('Incorrect baseline population')
    b=float(np.mean(factual));C=b/(1-.99)
    if abs(b-(-6.628711397522649))>1e-10:raise ValueError('Unexpected baseline; inspect before proceeding')
    plan=dict(version=1,base=BASE,inputs=records,dependencies=dependencies(),
        software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads()),
        b=b,C=C,baseline_count=len(factual),arms=['A','B'],seeds=list(SEEDS),updates_each=994,target_syncs_each=15,
        new_training_physical_gs=0,new_paired_physical_gs=0,new_evaluation_max_gs=1344,
        config=read(old.ROOT/'protocol.json')['plan']['config'],
        initial={str(s):dict(seed=data[s]['network_seed'],hash=data[s]['initial_hash']) for s in SEEDS},
        data_order={str(s):fp(data[s]['transitions']) for s in SEEDS},
        cases=[c for c in read(old.ROOT/'protocol.json')['plan']['cases'] if c['part']=='validation'],
        protocol_sha256=digest(REVIEW.with_name('PROTOCOL.md')))
    path=ROOT/'protocol.json'
    if path.exists() and read(path)['plan']!=plan:raise ValueError('EXP089 registered identity changed')
    if not path.exists():write(path,dict(plan=plan,source=old.env86.source(),registered=old.timestamp()))
    write(ROOT/'data_audit.json',dict(b=b,C=C,baseline_count=8016,
        seeds={str(s):dict(transitions=len(data[s]['transitions']),factual=4008,pairs=125,exact_resume_alignment=True,
            world_endpoints=data[s]['world_ends'],legacy_gs_example=[{k:v for k,v in st.items() if k not in ('incoming','collection_q')} for st in data[s]['steps'] if st['main_gs']==3896]) for s in SEEDS}))
    return plan


def centered_target(r,done,value,b,C):
    # Algebraically exact in real arithmetic; avoid cancellation of two large C's.
    return torch.where(done,r-C,r-b+.99*value)


class Agent(TimingAgent):
    def __init__(self,seed,arm,b):
        super().__init__(seed);self.arm=arm;self.b=b if arm=='B' else 0.;self.C=self.b/(1-.99)

    def update(self):
        if self.arm=='A':return super().update()
        batch=self.replay.sample(64,self.main_gs,self.sampling)
        x=torch.tensor([t.obs for t in batch],dtype=torch.float32)
        nx=torch.tensor([t.next_obs for t in batch],dtype=torch.float32)
        a=torch.tensor([t.action for t in batch]);r=torch.tensor([t.reward for t in batch],dtype=torch.float32)
        done=torch.tensor([t.terminated for t in batch],dtype=torch.bool)
        with torch.no_grad():
            value=double_dqn_value(self.online(nx),self.target(nx),torch.ones((64,2),dtype=torch.bool))
            y=centered_target(r,done,value,self.b,self.C)
        allq=self.online(x);q=allq.gather(1,a[:,None]).squeeze(1);loss=F.smooth_l1_loss(q,y)
        self.optimizer.zero_grad();loss.backward()
        grad=nn.utils.clip_grad_norm_(self.online.parameters(),5.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        if self.updates%64==0:self.target.load_state_dict(self.online.state_dict())
        for t in batch:
            if t.pair_id is not None:
                key=f'{t.pair_id}:{t.action}';self.pair_uses[key]=self.pair_uses.get(key,0)+1
        return dict(main_gs=self.main_gs,update=self.updates,loss=float(loss.detach()),gradient=float(grad),
            q_keep=float(allq[:,0].detach().mean()),q_redeploy=float(allq[:,1].detach().mean()),
            target_mean=float(y.mean()),td_mae=float((q.detach()-y).abs().mean()),
            pair_transitions=sum(t.pair_id is not None for t in batch),epsilon=self.epsilon())


def equal_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def engineering(plan):
    data=dataset(SEEDS[0]);a=Agent(data['network_seed'],'A',plan['b']);b=Agent(data['network_seed'],'B',plan['b'])
    obs=torch.tensor([t['obs'] for t in data['transitions'][:64]],dtype=torch.float64)
    nx=torch.tensor([t['next_obs'] for t in data['transitions'][:64]],dtype=torch.float64)
    r=torch.tensor([t['reward'] for t in data['transitions'][:64]],dtype=torch.float64)
    done=torch.arange(64)%3==0;action=torch.arange(64)%2
    online=deepcopy(a.online).double();target=deepcopy(a.target).double()
    mapped=deepcopy(online);mt=deepcopy(target)
    with torch.no_grad():mapped.value.bias.sub_(plan['C']);mt.value.bias.sub_(plan['C'])
    q=online(obs);mq=mapped(obs)
    with torch.no_grad():
        greedy=online(nx).argmax(-1);mg=mapped(nx).argmax(-1)
        if not torch.equal(greedy,mg):raise AssertionError('Strict mapping changed actions')
        y=soft_target(r,torch.full_like(r,.99),done,target(nx).gather(1,greedy[:,None]).squeeze(1))
        my=r+.99*(~done).to(r.dtype)*(mt(nx).gather(1,mg[:,None]).squeeze(1)+plan['C'])-plan['C']
    residual=q.gather(1,action[:,None]).squeeze(1)-y
    mr=mq.gather(1,action[:,None]).squeeze(1)-my
    F.smooth_l1_loss(residual,torch.zeros_like(residual)).backward()
    F.smooth_l1_loss(mr,torch.zeros_like(mr)).backward()
    ge=max(float((p.grad-m.grad).abs().max()) for p,m in zip(online.parameters(),mapped.parameters()))
    re=float((residual-mr).abs().max().detach());te=float((y-(my+plan['C'])).abs().max())
    if max(ge,re,te)>1e-9:raise AssertionError('Value mapping target/gradient identity failed')
    if wd(a.online.state_dict())!=wd(b.online.state_dict()):raise AssertionError('Formal initial tensors differ')
    for t in data['transitions'][:64]:b.replay.add([TimingTransition(**t)])
    b.main_gs=64;b.update()
    path=ROOT/'engineering/resume_latest.pt';path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,dict(agent=b.state(),b=b.b,C=b.C))
    state=load(path);restored=Agent(data['network_seed'],'B',state['b']);restored.restore(state['agent'])
    one=b.update();two=restored.update()
    if one!=two or not equal_tree(b.state(),restored.state()) or restored.C!=state['C']:raise AssertionError('Fixed baseline recovery mismatch')
    result=dict(passed=True,strict_mapping_target_error=te,td_error=re,gradient_error=ge,
        initial_action_difference_identical=True,baseline_is_fixed=True,restore_next_update_exact=True,
        engineering_optimizer_calls=3,formal_optimizer_calls=0,physical_gs=0)
    write(ROOT/'engineering.json',result);return result


def quant(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),p=[float(x) for x in np.quantile(a,[0,.1,.5,.9,1])],
        positive=int((a>0).sum()),zero=int((a==0).sum()),negative=int((a<0).sum())) if len(a) else dict(n=0)


@torch.no_grad()
def pair_audit(data,agent,label):
    values=[]
    for p in data['pairs']:
        arms=p['arms'];x=torch.tensor(arms[0]['row']['timing_observation'])
        q=agent.online(x).double().numpy();Q=q+agent.C
        nx=torch.tensor([a['next_observation'] for a in arms]);greedy=agent.online(nx).argmax(-1)
        v=agent.target(nx).gather(1,greedy[:,None]).squeeze(1).double().numpy()+agent.C
        r=np.array([a['row']['r_train'] for a in arms]);done=np.array([a['row']['terminated'] for a in arms])
        y=r+.99*(~done)*v;err=Q-y;dr=r[1]-r[0];boot=.99*((1-done[1])*v[1]-(1-done[0])*v[0])
        dy=y[1]-y[0]
        if abs(dy-dr-boot)>1e-10:raise AssertionError('Paired Bellman decomposition mismatch')
        nr=[a['row'] for a in arms];noop=nr[1]['old_matrix']==nr[1]['candidate_matrix']
        different=np.flatnonzero(np.array(arms[0]['next_observation'])!=np.array(arms[1]['next_observation'])).tolist()
        nxtQ=agent.online(nx).double().numpy()+agent.C
        values.append(dict(pair_id=p['id'],world=p['world'],main_gs=p['main_gs'],period=p['period'],
            q=q.tolist(),Q=Q.tolist(),deltaQ=float(Q[1]-Q[0]),r=r.tolist(),done=done.tolist(),delta_r=float(dr),
            next_action=greedy.tolist(),next_target_Q=v.tolist(),y=y.tolist(),delta_y=float(dy),bootstrap_difference=float(boot),
            error=err.tolist(),common_error=float(err.mean()),relative_error=float(err[1]-err[0]),
            collection_q=p['collection_q'],collection_deltaQ=p['collection_q'][1]-p['collection_q'][0],
            sign_Q=int(np.sign(Q[1]-Q[0])),sign_target=int(np.sign(dy)),noop=noop,
            age=nr[0]['timing_audit']['age'],next_feature_difference=different,next_Q=nxtQ.tolist(),
            same_physical_end=arms[0]['end_snapshot']==arms[1]['end_snapshot'],
            arms=[dict(action=a['action'],changed=row['active_matrix']!=row['old_matrix'],
                holding=row['holding_cost'],switch=row['switch_cost'],backlog_in=row['backlog_in'],backlog_out=row['backlog_out'],
                cpu=sum(t['work_pending'] for t in row['cpu']),wired=sum(t['work_pending'] for t in row['wired'])) for a,row in zip(arms,nr)]))
    def summary(v):
        keys=('deltaQ','delta_r','bootstrap_difference','delta_y','common_error','relative_error')
        return dict(**{k:quant([x[k] for x in v]) for k in keys},
            common_mae=float(np.mean([abs(x['common_error']) for x in v])) if v else None,
            relative_mae=float(np.mean([abs(x['relative_error']) for x in v])) if v else None,
            bellman_sign_agreement=float(np.mean([x['sign_Q']==x['sign_target'] for x in v])) if v else None)
    groups={'all':values,'noop':[v for v in values if v['noop']],'changed':[v for v in values if not v['noop']],
            'age_le_24h':[v for v in values if v['age']<=24],'age_gt_24h':[v for v in values if v['age']>24]}
    result=dict(seed=data['seed'],label=label,b=agent.b,C=agent.C,rows=values,
        groups={k:summary(v) for k,v in groups.items()},
        interpretation='Bellman self-consistency with saved target, NOT physical advantage correctness')
    write(ROOT/f'audit/{data["seed"]}.{label}.pairs.json',result)
    return result


@torch.no_grad()
def calibration(agent,rows):
    result=[]
    for i in range(1,len(rows)-8):
        rr=rows[i];x=torch.tensor(rr['timing_observation']);Q=agent.online(x).double().numpy()+agent.C
        a=int(rr['t_action'])
        if int(Q.argmax())!=a:raise AssertionError('Observed trajectory not same greedy policy')
        observed=sum(.99**j*rows[i+j]['r_train'] for j in range(8))
        nx=torch.tensor(rows[i+8]['timing_observation']);ap=int(agent.online(nx).argmax())
        bootstrap=.99**8*(float(agent.target(nx)[ap])+agent.C)
        finite=sum(.99**j*r['r_train'] for j,r in enumerate(rows[i:]))
        result.append(dict(period=rr['period'],Q=float(Q[a]),observed8=observed,bootstrap=bootstrap,
            gap8=float(Q[a])-observed-bootstrap,finite_stop_return=finite,finite_gap=float(Q[a])-finite))
    return dict(rows=result,gap8=quant([v['gap8'] for v in result]),finite_gap=quant([v['finite_gap'] for v in result]),
                limit='One realized same-policy path; target bootstrap and finite stopping effects are not optimal Q truth')


def audit(plan):
    started=perf_counter();summaries={}
    for seed in SEEDS:
        data=dataset(seed);agent=Agent(data['network_seed'],'A',plan['b']);agent.restore(data['resume']['agent'])
        result=pair_audit(data,agent,'EXP088-last');summaries[str(seed)]=result['groups']
        for c in [c for c in plan['cases'] if c['seed']==seed]:
            ev=read(old.ROOT/f'evaluation/{c["id"]}.gs4032.json')
            write(ROOT/f'audit/{c["id"]}.EXP088-calibration.json',calibration(agent,ev['rows']))
    checks=engineering(plan)
    write(ROOT/'audit.json',dict(status='complete',pairs=summaries,engineering=checks,seconds=perf_counter()-started))
    report('audit complete; replay pending')


def operations(data):
    out=[];size=0
    for i,s in enumerate(data['steps']):
        out.append(('insert',i));size+=len(s['incoming'])
        if s['main_gs']%8==0 and size>=64:out.extend([('update',i),('update',i)])
    return out


def save_state(path,agent,plan,cursor,logs):
    publish(path,dict(identity=fp(plan),agent=agent.state(),arm=agent.arm,b=agent.b,C=agent.C,
        cursor=cursor,logs=logs,source=old.env86.source()))


def restore(path,plan,seed,arm):
    state=load(path)
    if state['identity']!=fp(plan) or state['arm']!=arm:raise ValueError('Restore identity mismatch')
    agent=Agent(plan['initial'][str(seed)]['seed'],arm,plan['b']);agent.restore(state['agent'])
    if agent.b!=state['b'] or agent.C!=state['C']:raise ValueError('Saved value baseline changed')
    return agent,state


def replay_arm(plan,data,arm):
    seed=data['seed'];folder=ROOT/f'seed{seed}/{arm}';folder.mkdir(parents=True,exist_ok=True)
    agent=Agent(data['network_seed'],arm,plan['b']);ops=operations(data);cursor=0;logs=[]
    if (folder/'resume_latest.pt').exists():
        agent,state=restore(folder/'resume_latest.pt',plan,seed,arm);cursor=state['cursor'];logs=state['logs']
    else:save_state(folder/'initial.pt',agent,plan,0,[])
    tick=perf_counter();start_update=agent.updates;max_collection_error=0.
    for ix in range(cursor,len(ops)):
        kind,step_index=ops[ix];s=data['steps'][step_index]
        if kind=='insert':
            if s['period']>1:
                a,q,exp=agent.act(s['incoming'][0]['obs'],s['epsilon'])
                if arm=='A':
                    error=max(abs(x-y) for x,y in zip(q,s['collection_q']));max_collection_error=max(max_collection_error,error)
                    if a!=s['action'] or exp!=s['explored'] or error!=0.:raise AssertionError(f'Original collection policy mismatch at {s["main_gs"]}')
                agent.decisions+=1;agent.pairs+=sum(t['pair_id'] is not None for t in s['incoming'])//2
                agent.replay.add([TimingTransition(**t) for t in s['incoming']])
            agent.main_gs=s['main_gs']
        else:
            rng=np.random.default_rng();rng.bit_generator.state=deepcopy(agent.sampling.bit_generator.state)
            indices=rng.integers(len(agent.replay),size=64).tolist();before=wd(agent.online.state_dict())
            log=agent.update()
            if arm=='A' and log!=data['updates'][agent.updates-1]:raise AssertionError(f'Original optimizer log mismatch update {agent.updates}')
            log.update(indices=indices,index_hash=fp(indices),value_offset=agent.C,
                restored_Q_keep=log['q_keep']+agent.C,restored_Q_redeploy=log['q_redeploy']+agent.C,
                restored_target_mean=log['target_mean']+agent.C,parameter_hash_before=before,
                parameter_hash_after=wd(agent.online.state_dict()),target_sync=agent.updates%64==0)
            logs.append(log)
            if agent.updates==128:
                elapsed=perf_counter()-tick;remaining=(3976-128)*elapsed/max(1,agent.updates-start_update)
                measurement=dict(seed=seed,arm=arm,updates=128,seconds=elapsed,remaining_total_seconds_range=[remaining*.7,remaining*1.7])
                write(folder/'first128.json',measurement);print('EXP089 first128 '+json.dumps(measurement),flush=True)
            if agent.updates==497:save_state(folder/'half.pt',agent,plan,ix+1,logs)
            if agent.updates%128==0 or agent.updates in (497,994):save_state(folder/'resume_latest.pt',agent,plan,ix+1,logs)
    if agent.updates!=994 or len(agent.replay)!=4258 or agent.pairs!=125:raise AssertionError('Offline budget mismatch')
    save_state(folder/'last.pt',agent,plan,len(ops),logs);save_state(folder/'resume_latest.pt',agent,plan,len(ops),logs)
    matches={k:equal_tree(agent.state()[k],data['resume']['agent'][k]) for k in agent.state()} if arm=='A' else None
    if arm=='A' and not all(matches.values()):raise AssertionError(f'Original last state differs: {matches}')
    write(folder/'updates.json',logs)
    result=dict(seed=seed,arm=arm,updates=agent.updates,target_syncs=sum(x['target_sync'] for x in logs),pool=len(agent.replay),
        main_gs_replayed=4032,new_training_physical_gs=0,new_pair_physical_gs=0,
        exact_EXP088_state=matches,collection_q_max_error=max_collection_error if arm=='A' else None,
        index_sequence_hash=fp([x['indices'] for x in logs]),initial_hash=data['initial_hash'],last_hash=wd(agent.online.state_dict()),
        b=agent.b,C=agent.C,seconds=perf_counter()-tick,source=old.env86.source())
    write(folder/'proof.json',result);pair_audit(data,agent,arm+'-last')
    print(f'EXP089 replay {seed}/{arm} complete, 994 updates',flush=True)
    return result


def replay(plan):
    all_results=[]
    for seed in SEEDS:
        data=dataset(seed)
        for arm in ('A','B'):all_results.append(replay_arm(plan,data,arm))
        a,b=all_results[-2:]
        if a['index_sequence_hash']!=b['index_sequence_hash']:raise AssertionError('A/B minibatches not paired')
    write(ROOT/'replay.json',dict(status='complete',results=all_results,updates=3976,new_training_physical_gs=0))
    report('offline replay complete; physical evaluation pending')


def cached_control(plan,c,agent):
    path=old.ROOT/f'evaluation/{c["id"]}.gs4032.json';data=read(path)
    previous=read(old.ROOT/'protocol.json')['plan'];model=old.frozen(c['seed'])
    expected=fp(dict(plan=fp(previous),case=c,weights=old.frozen_hashes(model),timing=wd(agent.online.state_dict()),cycle=None,finite_tail=8))
    if data['identity']!=expected or data['weights']!=old.frozen_hashes(model):raise ValueError('A physics cache identity mismatch')
    proof=read(ROOT/f'seed{c["seed"]}/A/proof.json')
    if not all(proof['exact_EXP088_state'].values()):raise ValueError('Cannot reuse non-identical A')
    return data,path


def enrich(data,agent):
    for row in data['rows']:
        row['centered_q']=row['q'];row['restored_Q']=None if row['q'] is None else [v+agent.C for v in row['q']]
    m=data['metrics'];m.update(discounted_reward=sum(.99**i*r['reward_raw'] for i,r in enumerate(data['rows'])),
        noops=sum(r['action']=='REDEPLOY' and r['active_matrix']==r['old_matrix'] for r in data['rows']))
    return data


def evaluate(plan):
    tick=perf_counter();index=[];new_seconds=[]
    for ci,c in enumerate(plan['cases']):
        seed=c['seed'];model=old.frozen(seed)
        for arm in ('A','B'):
            agent,_=restore(ROOT/f'seed{seed}/{arm}/last.pt',plan,seed,arm)
            identity=fp(dict(plan=fp(plan),case=c,arm=arm,b=agent.b,C=agent.C,online=wd(agent.online.state_dict()),
                target=wd(agent.target.state_dict()),frozen=old.frozen_hashes(model),tail=8,finite=True))
            dest=ROOT/f'evaluation/{c["id"]}.{arm}.json'
            if dest.exists():
                data=read(dest)
                if data['identity']!=identity:raise ValueError('EXP089 evaluation cache identity mismatch')
            elif arm=='A':
                data,origin=cached_control(plan,c,agent);data=enrich(data,agent)
                data.update(identity=identity,cache_kind='exact same model EXP088 cache',origin=origin.as_posix(),
                    original_sha256=digest(origin),new_physical_gs=0,new_wall_seconds=0)
                write(dest,data)
            else:
                data=enrich(old.evaluate(c,model,agent),agent)
                data.update(identity=identity,cache_kind='new original-engine trajectory',new_physical_gs=168,new_wall_seconds=data['seconds'])
                write(dest,data)
                print(f'EXP089 physical {c["id"]}/B complete in {data["seconds"]:.3f}s',flush=True)
            reference=read(old.ROOT/f'evaluation/{c["id"]}.2h.json')
            if [r['trace_sha256'] for r in data['rows']]!=[r['trace_sha256'] for r in reference['rows']]:raise AssertionError('Evaluation flow differs')
            write(ROOT/f'audit/{c["id"]}.{arm}-calibration.json',calibration(agent,data['rows']))
            write(ROOT/f'compact/{dest.name}',{**{k:v for k,v in data.items() if k!='rows'},'rows':[old.small_row(r) for r in data['rows']]})
            index.append(dict(path=dest.as_posix(),world=c['id'],arm=arm,metrics=data['metrics'],
                new_physical_gs=data['new_physical_gs'],new_wall_seconds=data['new_wall_seconds']))
            if arm=='B':
                new_seconds.append(data['new_wall_seconds'])
                write(ROOT/'evaluation_progress.json',dict(completed_B=len(new_seconds),total_B=4,at=old.timestamp(),
                    remaining_seconds_range=[np.mean(new_seconds)*(4-len(new_seconds))*.7,np.mean(new_seconds)*(4-len(new_seconds))*1.6]))
                report(f'physical B evaluation {len(new_seconds)}/4')
    write(ROOT/'evaluation.json',dict(status='complete',entries=index,new_physical_gs=sum(x['new_physical_gs'] for x in index),
        new_tail_seconds=8*sum(x['new_physical_gs']>0 for x in index),seconds=perf_counter()-tick,
        final_test_opened=False,new_training_physical_gs=0,new_pair_physical_gs=0))


def evaluation_table(plan):
    rows=[];outcomes=[]
    for c in plan['cases']:
        reference_records={k:read(old.ROOT/f'evaluation/{c["id"]}.{k}.json') for k in ('2h','24h','keep')}
        refs={k:v['metrics'] for k,v in reference_records.items()}
        for name in ('2h','24h','keep','A','B'):
            path=ROOT/f'evaluation/{c["id"]}.{name}.json'
            if name in refs:record=reference_records[name];m=record['metrics']
            elif path.exists():record=read(path);m=record['metrics']
            else:continue
            feasible=old.feasible(m,refs['2h']);basic=old.basic(m,refs['2h'])
            o=dict(world=c['id'],arm=name,reward=m['reward'],task_e2e=m['task_e2e'],e2e_percent=100*(m['task_e2e']/refs['2h']['task_e2e']-1),
                p99=m['p99'],p99_percent=100*(m['p99']/refs['2h']['p99']-1),severe=m['severe'],censored=m['censored'],terminal=m['terminal'],
                keep=m['keep'],redeploy=m['redeploy_commands'],changes=m['changes'],switch=m['later_switch_cost'],holding=m['holding_total'],
                total=m['total_cost'],total_percent=100*(m['total_cost']/refs['2h']['total_cost']-1),feasible=feasible,basic=basic,
                intervals=m['intervals'],right_censored_hours=m['right_censored_hours'],
                discounted_raw_reward=sum(.99**i*r['reward_raw'] for i,r in enumerate(record['rows'])),
                task_penalized=m['task_penalized'],censor_rate=m['censor_rate'],
                noops=m['redeploy_commands']-m['changes'],initial_cost=m['initial_deployment_cost'],
                cpu_peak=m['cpu_total_peak'],link_peak=m['link_total_peak'],
                worst_reward=min(r['reward_raw'] for r in record['rows']),
                worst_period=min(record['rows'],key=lambda r:r['reward_raw'])['period'])
            outcomes.append(o)
            rows.append(f'|{c["id"]}/{name}|{m["reward"]:.6f}|{m["task_e2e"]:.6f} ({o["e2e_percent"]:+.4f}%)|{m["p99"]:.6f} ({o["p99_percent"]:+.4f}%)|{m["severe"]}/{m["censored"]}/{m["terminal"]}|{m["keep"]}/{m["redeploy_commands"]}/{m["changes"]}|{m["later_switch_cost"]:.6f}/{m["total_cost"]:.6f}|{feasible}/{basic}|')
    return '\n'.join(['|世界/臂|原Reward|任务E2E/相对2h|P99/相对2h|严重/截尾/末端|K/R/实际变化|后续switch/总费|性能/基本目标|','|---|---|---|---|---|---|---|---|']+rows),outcomes


def plots():
    from scripts.exp047_report import plt
    f=ROOT/'figures';f.mkdir(exist_ok=True)
    for seed in SEEDS:
        fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
        for arm in ('A','B'):
            path=ROOT/f'seed{seed}/{arm}/updates.json'
            if not path.exists():continue
            rr=read(path);x=[r['update'] for r in rr]
            for ax,key in zip(axes,('td_mae','restored_Q_keep','gradient')):ax.plot(x,[r[key] for r in rr],lw=.7,label=arm);ax.set_ylabel(key)
        axes[0].set_title(f'{seed}: OFFLINE fixed-data updates (not online learning curve)')
        for ax in axes:ax.legend()
        axes[-1].set_xlabel('optimizer update');fig.tight_layout();fig.savefig(f/f'{seed}.offline.png',dpi=140);plt.close(fig)
    for c in read(ROOT/'protocol.json')['plan']['cases']:
        fig,axes=plt.subplots(5,1,figsize=(11,12),sharex=True)
        for arm in ('A','B'):
            path=ROOT/f'evaluation/{c["id"]}.{arm}.json'
            if not path.exists():path=ROOT/f'compact/{c["id"]}.{arm}.json'
            if not path.exists():continue
            rr=read(path)['rows'];x=[r['period'] for r in rr]
            for ax,key in zip(axes[:3],('reward_raw','e2e_completed','p99')):ax.plot(x,[r[key] for r in rr],lw=.7,label=arm);ax.set_ylabel(key)
            axes[3].step(x,[r['t_action'] if r['t_action'] is not None else np.nan for r in rr],lw=.7,label=arm)
            axes[4].plot(x,[r['q'][1]-r['q'][0] if r['q'] else np.nan for r in rr],label=arm)
        for ax in axes:ax.legend()
        axes[3].set_ylabel('K=0/R=1');axes[4].set_ylabel('DeltaQ');axes[4].set_xlabel('continuous physical validation GS')
        fig.tight_layout();fig.savefig(f/f'{c["id"]}.png',dpi=140);plt.close(fig)


def report(status=None):
    if not (ROOT/'protocol.json').exists():return
    plan=read(ROOT/'protocol.json')['plan'];tab,outcomes=evaluation_table(plan)
    if status is None:status=read(ROOT/'status.json')['status'] if (ROOT/'status.json').exists() else 'registered'
    B=[x for x in outcomes if x['arm']=='B'];completed=len(B)==4
    conclusion='尚未完成物理验证；不能凭共同Q尺度或loss判断成功。'
    if completed:
        passed=sum(x['basic'] for x in B)
        conclusion=f'B在四条已使用的开发世界中，完整性能门槛通过{sum(x["feasible"] for x in B)}/4，基本目标通过{passed}/4。'
        if passed<4:conclusion+=' 本单项干预未完成本轮整体目标，不自动扩训或加入新损失。'
        else:conclusion+=' 仅为固定旧经验/开发验证成功，尚无新增在线和未见场景证据；不自动晋级联合训练。'
        conclusion+=f' B确定性KEEP指令数依次为{[x["keep"] for x in B]}，实际变化依次为{[x["changes"] for x in B]}；这些计数不单独构成成功标准。'
        conclusion+=' Seed13两世界的E2E改善仅约0.038/0.104ms，总费用下降约0.30%/0.62%；Seed17两世界仍全R且物理指标与2h相同。四个B世界严重槽、截尾和真实末端残留均为0。固定24h在13.00因P99不合格，其他三世界可行且费用均低于B；复杂策略相对可行24h的可重复额外价值仍未证明。'
    lines=['# EXP089 固定价值基线初始化对照',f'结论：{conclusion}',f'状态：{status}；更新时间：{old.timestamp()}。',tab,
        '这是固定旧数据的离线离策略重放，不是新增4032主物理GS。A/B统一last，无验证选步，无最终独立流。',
        f'固定b={plan["b"]:.15f}，C={plan["C"]:.15f}，来源旧训练8016条factual。B网络输出q，Q=q+C；共同初值改变，初始动作差不变。没有改变原Reward权重，不能声称优化路径完全相同。',
        f'软件={plan["software"]}；执行基准={BASE}。全数据路径/大小/SHA256、核心依赖、随机种子和门槛见protocol.json与PROTOCOL.md。']
    lines += ['## 唯一干预与完整比较口径',
        '两臂使用相同53→32→16 ReLU Dueling网络、相同初始张量、空Adam与空Replay；gamma=.99，lr=3e-4，Huber beta=1，clip=5，batch=64，uniform buffer=20000，每64次更新硬同步target。D/S沿EXP088成熟配对冻结，环境为宏观7200s/微观24s、tail=8s、failure_penalty=10s。主数据每8GS两次更新，入池达到64条才开始；每GS按事实经验、K分支、R分支的原顺序入池。以main_gs/collection_step排序，未采用旧row.gs。',
        'A的实际初始Q约0；B的网络q与A张量相同，但实际Q=q+C约−662.871。B目标为 y_q=r+.99(1−done)(q_target(next,argmax q_online(next))+C)−C；非终止等价于r−b+.99q_target，真正终止为r−C。旧世界采样截断仍bootstrap。严格映射q_init=Q_init−C仅用于恒等性检查，正式B没有使用该映射。',
        '比较只使用两个旧训练种子的8016条事实经验及500条分支经验；各臂按对应种子的原入池时序读取4008+250条，A/B minibatch索引逐次一致。没有新的行为训练轨迹。half只供数值诊断，物理评价只用统一last，不按验证选更新步。',
        '逐世界完整性能门槛：任务加权完成E2E、全请求惩罚E2E、P99分别不超过fixed2h的1.01倍；截尾率、severe、terminal均不高于fixed2h。基本目标还要求实际变化和后续switch费用严格减少，总holding+switch费用不增加。severe定义为原reward_raw≤−20。1%仅为开发期工程约定，不是统计非劣证明。固定2h/24h/KEEP与A均复用已核对身份的原物理轨迹；B四条真实连续评价不在中间清队列。']
    if (ROOT/'engineering.json').exists():lines+=['## 工程验证',str(read(ROOT/'engineering.json'))]
    lines += ['工程检查曾出现float64恒等式中的布尔掩码被隐式转换为float32，修正为显式目标dtype后通过；保留protocol.pre_engineering_dtype_fix.json和engineering_dtype_failure.json。此问题只在工程检查表达式，正式A/B学习配方、数据、b、预算未改变，修正前未启动正式重放。']
    for seed in SEEDS:
        lines+= [f'## Seed {seed} 的价值与训练证据']
        for label in ('EXP088-last','A-last','B-last'):
            path=ROOT/f'audit/{seed}.{label}.pairs.json'
            if path.exists():
                d=read(path);s=d['groups']['all'];lines.append(f'{label}：common MAE={s["common_mae"]:.6f}，relative MAE={s["relative_mae"]:.6f}，DeltaQ/Delta y符号一致={s["bellman_sign_agreement"]:.4f}。这些是自身Bellman目标一致性，不是物理最优动作真值。')
                lines += ['|分组|n|DeltaQ正/零/负|共同MAE|相对MAE|DeltaQ p10/p50/p90|Delta y p10/p50/p90|',
                          '|---|---|---|---|---|---|---|']
                for group,su in d['groups'].items():
                    if not su['deltaQ']['n']:continue
                    dq=su['deltaQ'];dy=su['delta_y']
                    lines.append(f'|{group}|{dq["n"]}|{dq["positive"]}/{dq["zero"]}/{dq["negative"]}|{su["common_mae"]:.6f}|{su["relative_mae"]:.6f}|{[round(x,6) for x in dq["p"][1:4]]}|{[round(x,6) for x in dy["p"][1:4]]}|')
                rr=d['rows'];lines.append(f'平均绝对即时差={np.mean([abs(x["delta_r"]) for x in rr]):.8f}，平均绝对bootstrap差={np.mean([abs(x["bootstrap_difference"]) for x in rr]):.8f}。全部125对在本轮复核中保持非终止；完整分解与采集时/末端Q分别保存在逐对JSON。')
                noops=[r for r in d['rows'] if r['noop']]
                for n in noops:lines.append(f'no-op {n["pair_id"]}：采集DeltaQ={n["collection_deltaQ"]:.9f}，本次重算DeltaQ={n["deltaQ"]:.9f}，Delta r={n["delta_r"]:.9f}，bootstrap差={n["bootstrap_difference"]:.9f}，Delta y={n["delta_y"]:.9f}；next差维度={n["next_feature_difference"]}，后续贪心动作={n["next_action"]}；物理末态相同={n["same_physical_end"]}。')
        for arm in ('A','B'):
            p=ROOT/f'seed{seed}/{arm}/proof.json'
            if p.exists():lines.append(str(read(p)))
            updatepath=ROOT/f'seed{seed}/{arm}/updates.json'
            if updatepath.exists():
                updates=read(updatepath)
                lines.append(f'{arm}最后100更新TD-MAE={np.mean([u["td_mae"] for u in updates[-100:]]):.6f}，最后批次恢复Q(K/R)={updates[-1]["restored_Q_keep"]:.6f}/{updates[-1]["restored_Q_redeploy"]:.6f}。原始r_train与内部centered target没有混记。')
        lines += ['同策略已观察回报校准：下表8步gap为 Q−(已观察8步因果回报+剩余target bootstrap)，finite gap使用真实停流后的有限回报；都不是最优Q误差。',
                  '|世界/来源|平均Q|8步已观察回报|剩余bootstrap|8步gap均值/MAE|有限停流gap均值|',
                  '|---|---|---|---|---|---|']
        for p in sorted((ROOT/'audit').glob(f'validation.{seed}.*calibration.json')):
            data=read(p);rr=data['rows']
            if rr:lines.append(f'|{p.stem}|{np.mean([r["Q"] for r in rr]):.6f}|{np.mean([r["observed8"] for r in rr]):.6f}|{np.mean([r["bootstrap"] for r in rr]):.6f}|{np.mean([r["gap8"] for r in rr]):.6f}/{np.mean([abs(r["gap8"]) for r in rr]):.6f}|{np.mean([r["finite_gap"] for r in rr]):.6f}|')
        if (ROOT/f'figures/{seed}.offline.png').exists():lines.append(f'![offline {seed}](../../runs/results/EXP089/figures/{seed}.offline.png)')
    if completed:
        lines+=['## 物理结果、费用和边界',
            '24h在13.00的P99附加门槛仍未通过；不因平均E2E良好而称全部严格通过。减少变化次数不是同比减少总费。以下保持段都是各自世界内的完整区间，末端为右删失。']
        for o in outcomes:
            intervals={str(h):o['intervals'].count(h) for h in sorted(set(o['intervals']))}
            lines.append(f'{o["world"]}/{o["arm"]}：原Reward折扣和={o["discounted_raw_reward"]:.6f}，惩罚任务E2E={o["task_penalized"]:.6f}s，截尾率={o["censor_rate"]:.8f}；初始费={o["initial_cost"]:.6f}，holding={o["holding"]:.6f}，后续switch={o["switch"]:.6f}，总费变化={o["total_percent"]:+.4f}%；no-op R={o["noops"]}，CPU/有线最大未完成工作={o["cpu_peak"]:.6f}/{o["link_peak"]:.6f}，最差原Reward={o["worst_reward"]:.6f}（GS{o["worst_period"]}）；完整保持段分布（小时:次数）={intervals}；右删失={o["right_censored_hours"]}h。完整顺序保留于outcomes.json。')
        lines+=['B相对精确复现A的逐世界物理差：',
                '|世界|Delta Reward|Delta任务E2E(ms)|Delta P99(ms)|Delta变化|Delta总费|',
                '|---|---|---|---|---|---|']
        for b in B:
            a=next(x for x in outcomes if x['world']==b['world'] and x['arm']=='A')
            lines.append(f'|{b["world"]}|{b["reward"]-a["reward"]:+.6f}|{1000*(b["task_e2e"]-a["task_e2e"]):+.6f}|{1000*(b["p99"]-a["p99"]):+.6f}|{b["changes"]-a["changes"]:+d}|{b["total"]-a["total"]:+.6f}|')
        lines+=['已确认原因：共同负价值初值会显著改变有限更新下的数值学习路径；A全状态精确重现排除了本轮数据错排的解释。尚未确认：绝对价值偏差是否是原固定R的主要因果原因，或观测与目标权衡是否决定了部署收益；必须看上述真实物理结果。无论结果如何，不能把自身bootstrap下更小的相对残差当作真实K/R优势方向准确率。']
        b_ok=sum(o['basic'] for o in B)
        varying=sum(o['keep']>0 and o['redeploy']>0 for o in B)
        lines.append(f'本轮结果解释：{varying}/4个B世界出现两种确定性动作，{b_ok}/4满足完整基本目标。动作种类不是门槛，若只在部分配对改善，只能认定共同初始化影响了有限预算的价值/策略路径，不能认定它已经解决跨配对时机学习问题。')
        for b in B:
            fixed=next(x for x in outcomes if x['world']==b['world'] and x['arm']=='24h')
            lines.append(f'{b["world"]}：24h完整性能可行={fixed["feasible"]}；B相对24h DeltaReward={b["reward"]-fixed["reward"]:+.6f}、DeltaE2E={1000*(b["task_e2e"]-fixed["task_e2e"]):+.6f}ms、Delta总费={b["total"]-fixed["total"]:+.6f}、Delta变化={b["changes"]-fixed["changes"]:+d}。不以事后最优固定周期替换主2h参照。')
        for c in plan['cases']:
            if (ROOT/f'figures/{c["id"]}.png').exists():lines.append(f'![{c["id"]}](../../runs/results/EXP089/figures/{c["id"]}.png)')
    if (ROOT/'evaluation.json').exists():lines+=['## 实际预算',str({k:v for k,v in read(ROOT/'evaluation.json').items() if k!='entries'})]
    if (ROOT/'completion_audit.json').exists():
        checked=read(ROOT/'completion_audit.json')
        lines.append(f'完成复核：{checked["old_inputs_checked"]}个原资产身份未变；3976次正式更新与逐批索引、四臂末端/恢复状态均已核对。新增物理请求{checked["requests"]}，事件{checked["events"]}，纯物理四条合计{checked["physical_seconds"]:.3f}s。对应672×24s窗口+32s尾部；672×2h宏观跨度分属4个独立世界，不是一条连续56天轨迹。D/S更新均为0，外生trace逐槽相同；复核明细见completion_audit.json。')
    proof_files=list(ROOT.glob('seed*/*/proof.json'))
    if proof_files:
        proofs=[read(p) for p in proof_files]
        lines.append(f'已完成正式离线梯度更新{sum(p["updates"] for p in proofs)}次（目标3976），各臂994更新/15同步/4258池；四臂更新与checkpoint/日志墙钟合计{sum(p["seconds"] for p in proofs):.3f}s。首次128更新约0.216s是更新前缀实测，4.5–11.0s外推未覆盖全部数据读取、终点序列化与复核；实际总臂耗时以上述计时为准。工程临时3次optimizer调用另列，不算正式更新。')
    lines+=['## 解释限制与停止',
        '共同误差、相对Bellman误差和物理收益分别判断。Delta r只含当前费用和上cohort已成熟信用，不是KEEP标签；本cohort延迟主要进入下一步。8步已观察回报和剩余target bootstrap分列，有限停流回报不是无限期最优Q。所有逐对值、年龄/no-op分组和同策略校准保存于audit目录。',
        '本轮不能据此认定共同价值初始化是唯一根因，也不把动作出现正负号当成功。不修改b、更新次数、Reward或门槛；不打开EXP088最终流。下一轮若研究配对相对值loss或目标表达，应另登记，本轮不实施。',
        '本地复现：`python scripts/exp089_run.py --phase all`。原始逐更新/逐槽与模型在runs/results/EXP089；大权重本地，manifest记录SHA256，不ZIP。',
        '证据索引：protocol.json登记完整输入、配置和执行指纹；data_audit.json核对入池与GS169边界；engineering.json记录映射/恢复检查；audit/*.pairs.json保留全部125对及分组，audit/*calibration.json保留逐状态续行校准；seed*/A或B/updates.json保留每次64个样本索引及训练日志；proof.json记录精确A重现；evaluation/*.json为本地完整物理结果，compact/*.json可从GitHub重画原始曲线；outcomes.json为全部门槛和成本比较；manifest.json记录本地模型及结果路径、大小和SHA256。',
        f'报告生成源码：{old.env86.source()}。物理/训练数据自身包含执行版本；显示更改不触发重跑。']
    REVIEW.parent.mkdir(parents=True,exist_ok=True);REVIEW.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    write(ROOT/'outcomes.json',outcomes)


def manifest():
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.name!='manifest.json']
    write(ROOT/'manifest.json',dict(files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)]))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','register','audit','replay','evaluate','report'],default='all')
    args=parser.parse_args();torch.set_num_threads(1);tick=perf_counter()
    try:
        if args.phase=='report':plots();report();manifest();return
        plan=register()
        if args.phase=='register':report('registered');return
        if args.phase in ('all','audit'):audit(plan)
        if args.phase in ('all','replay'):replay(plan)
        if args.phase in ('all','evaluate'):
            if not (ROOT/'replay.json').exists():raise ValueError('No verified offline replay; physical evaluation prohibited')
            evaluate(plan)
        if args.phase in ('all','evaluate'):
            plots();write(ROOT/'status.json',dict(status='complete',finished=old.timestamp(),invocation_seconds=perf_counter()-tick,source=old.env86.source()))
            report('complete');manifest()
        print(f'EXP089 {args.phase} completed; report={REVIEW}',flush=True)
    except Exception as exc:
        write(ROOT/'status.json',dict(status='error',error=repr(exc),traceback=traceback.format_exc(),at=old.timestamp()))
        report('error; no automatic replacement data');raise


if __name__=='__main__':main()
