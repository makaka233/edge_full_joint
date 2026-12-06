import gzip
import json
from collections import Counter
from math import fsum, isclose
from pathlib import Path
import sys

import matplotlib
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from comparison.scenarios.learning import JointLearners

torch.set_num_threads(1)


root = Path('runs/results/EXP116_JOINT/r2')
jobs = root/'jobs'
plan = json.loads((root/'protocol.json').read_bytes())
proof = {}
comparisons = {}
series = {}


def close(a, b, rel=1e-10, abs_=1e-8):
    assert isclose(a,b,rel_tol=rel,abs_tol=abs_), (a,b)


def episode(name):
    with gzip.open(jobs/f'{name}.episode.json.gz','rt',encoding='utf8') as file:
        return json.load(file)


def arrival(ledger):
    return [(r['id'],r['user'],r['arrival'],r['access'],r['service']) for r in ledger]


for path in sorted(jobs.glob('*.episode.json.gz')):
    name=path.name.removesuffix('.episode.json.gz')
    if not (jobs/f'{name}.receipt.json').exists():
        continue
    registered=plan['jobs'][name]
    z=episode(name)
    rows=z['rows']
    ledger=z['ledger']
    costs=[r['holding_cost']+r['switch_cost'] for r in rows]
    loss=[10*fsum(r['penalized_delays'])/r['requests'] if r['requests'] else 0 for r in rows]
    score=0
    for i,r in enumerate(rows):
        k=i+1
        assert r['period']==k and r['score_deadline']==24*k+8
        close(r['reward_raw'],-costs[i]-loss[i])
        expected=[] if i==0 else [i]
        if k==len(rows):
            expected.append(k)
        assert r['released_cohorts']==expected
        close(r['available_utility'],-costs[i]-sum(loss[j-1] for j in expected))
        assert all(24*j+8<=24*k+(8 if k==len(rows) else 0) for j in expected)
        score+=r['available_utility']
        if i:
            assert r['old_matrix']==rows[i-1]['active_matrix']
            assert r['backlog_in']==rows[i-1]['backlog_out']
        if r['action']=='KEEP':
            assert r['old_matrix']==r['active_matrix'] and r['switch_cost']==0
        else:
            assert r['candidate_matrix']==r['active_matrix']
    close(score,fsum(r['reward_raw'] for r in rows))
    metric=z['metrics']
    completed=[r['finish']-r['arrival'] for r in ledger if r['finish'] is not None]
    assert len(completed)==metric['completed'] and len(ledger)==metric['requests']
    close(fsum(completed)/len(completed),metric['task_e2e'])
    close(fsum(fsum(r['penalized_delays']) for r in rows)/len(ledger),metric['task_penalized'])
    close(fsum(costs),metric['total'])
    assert z['final_micro']==len(rows)*24+8
    assert sum(r['finish'] is None for r in ledger)==metric['terminal']
    assert sum(r['finish'] is None or r['finish']>(int(r['arrival']//24)+1)*24+8 for r in ledger)==metric['censored']
    counts=Counter()
    dispatch={}
    transitions=set()
    s_current=[]
    k_current=None
    with gzip.open(jobs/f'{name}.decisions.jsonl.gz','rt',encoding='utf8') as file:
        for line in file:
            event=json.loads(line)
            k=event['period']
            kind,payload=event['kind'],event['data']
            if kind=='S_transitions':
                assert not s_current
                k_current=k
                s_current=payload
            elif kind=='S_dispatch':
                for rid,stage,t,legal,action,version in payload:
                    assert (rid,stage) not in dispatch and action in legal
                    dispatch[rid,stage]=(action,version,k)
            elif kind=='updates':
                for uid in payload['T']:
                    assert max(uid['experience_periods'])<=k
                counts['T']+=len(payload['T'])
                if registered.get('arm'):
                    assert k_current==k
                    for rid,stage,action,version,origin,reward,terminal in s_current:
                        assert dispatch[rid,stage]==(action,version,origin) and (rid,stage) not in transitions
                        if origin<k:
                            counts['S_cross_window']+=1
                        transitions.add((rid,stage))
                    for uid in payload['S']:
                        assert all(origin<=k and (rid,stage) in transitions for origin,version,rid,stage in uid['experience'])
                    counts['S']+=len(payload['S'])
                    s_current=[]
    assert len(dispatch)==z['S_dispatches'] and len(transitions)==z['S_transitions']
    assert counts['T']==z['updates']['T'] and counts['S']==z['updates']['S']
    if registered.get('arm'):
        samples=z['D_credit']['samples']
        assert len(samples)==168 and len(dispatch)==len(transitions)
        for i,sample in enumerate(samples):
            k=i+1
            target_end=min(8*((k-1)//8+1),len(rows)) if registered['arm']=='A' else len(rows)
            assert sample['period']==k and sample['through']==target_end
            close(sample['target'],fsum(r['available_utility'] for r in rows[i:target_end]))
        delays=[[] for _ in rows]
        for q in ledger:
            if q['finish'] is not None:
                delays[int(q['arrival']//24)].append(q['finish'] - q['arrival'])
        series[name]={
            'reward': [r['reward_raw'] for r in rows], 'penalized_ms': [1000*r['e2e_penalized'] for r in rows],
            'completed_ms': [1000*fsum(d)/len(d) if d else None for d in delays],
            'backlog': [r['backlog_out'] for r in rows],
        }
    proof[name]=dict(periods=len(rows),settled_cohorts=len(rows),scope_matches=True,dispatches=len(dispatch),
        S_cross_window=counts['S_cross_window'],credit=z['updates'],request_metrics_verified=True,
        T_commands=dict(Counter(str(r['t_action']) for r in rows)),max_backlog=max(r['backlog_out'] for r in rows))

for seed in (20261113,20261117):
    a,b=(f'train.{seed}.{arm}' for arm in ('A','B'))
    if a in proof and b in proof:
        x,y=episode(a),episode(b)
        assert x['before']==y['before'] and arrival(x['ledger'])==arrival(y['ledger'])
        assert all(all(p[k]==q[k] for k in ('active_matrix','t_action','d_sample','reward_raw','available_utility'))
                   for p,q in zip(x['rows'],y['rows'],strict=True))
        assert all(x['after'][k]==y['after'][k] for k in ('T','T_target','S_online','S_target'))
        assert x['D_credit']['samples'][0]['through']!=y['D_credit']['samples'][0]['through']
        entropy=plan['entropy']
        initial=JointLearners(seed,entropy['T_exploration'],entropy['T_replay'])
        assert initial.hashes()==x['before']
        baseline=initial.d.state_dict()
        deltas=[]
        for label in (a,b):
            ck=torch.load(jobs/f'{label}.pt',map_location='cpu',weights_only=False)
            deltas.append(torch.cat([(ck['state']['d'][k]-p).reshape(-1) for k,p in baseline.items()]))
            del ck
        a_delta,b_delta=deltas
        comparisons[str(seed)]=dict(identical_training_outcomes=True,only_D_weights_or_baseline_differ=True,
            first_A=x['D_credit']['samples'][0],first_B=y['D_credit']['samples'][0],
            D_parameter_digest_differs=x['after']['D']!=y['after']['D'],
            D_step_norm_A=float(a_delta.norm()),D_step_norm_B=float(b_delta.norm()),
            D_steps_cosine=float(torch.nn.functional.cosine_similarity(a_delta,b_delta,dim=0)),
            D_gradient_A=x['D_credit']['D_gradient'],D_gradient_B=y['D_credit']['D_gradient'])
    available=[name for name in proof if name==f'initial.{seed}' or name.startswith(f'test.{seed}.')]
    if available:
        reference=arrival(episode(available[0])['ledger'])
        assert all(arrival(episode(name)['ledger'])==reference for name in available[1:])
    for arm in ('A','B'):
        mean,sample=(f'diagnostic.{seed}.{arm}.{mode}' for mode in ('mean','sample'))
        if mean in proof and sample in proof:
            assert arrival(episode(mean)['ledger'])==arrival(episode(sample)['ledger'])

if all(f'initial.{seed}' in proof for seed in (20261113,20261117)):
    assert arrival(episode('initial.20261113')['ledger'])==arrival(episode('initial.20261117')['ledger'])

(root/'ledger.audit.json').write_text(json.dumps(dict(source=plan['source'],proof=proof,comparisons=comparisons),indent=2),encoding='utf8')
(root/'raw_series.json').write_text(json.dumps(dict(source=plan['source'],series=series),indent=2),encoding='utf8')
matplotlib.use('Agg')
import matplotlib.pyplot as plt

for seed in (20261113,20261117):
    names=[f'train.{seed}.{arm}' for arm in ('A','B') if f'train.{seed}.{arm}' in series]
    if not names:
        continue
    fig, axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for name in names:
        arm=name[-1]
        linestyle='-' if arm=='A' else '--'
        data=series[name]
        for ax,fields in zip(axes,(('reward',),('completed_ms','penalized_ms'),('backlog',))):
            for field in fields:
                ax.plot(range(1,169),data[field],label=f'{arm} {field}',linestyle=linestyle,linewidth=.85)
    for ax,label in zip(axes,('Raw Reward','E2E (ms)','Boundary backlog')):
        ax.set_ylabel(label)
        ax.legend(loc='upper left',fontsize=8)
    axes[-1].set_xlabel('Physical GS')
    fig.suptitle(f'{seed} sampled training rollout, all observed periods')
    fig.tight_layout()
    out=root/'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out/f'raw.{seed}.png',dpi=140)
    plt.close(fig)
print('Audited episodes:',len(proof),'matched training pairs:',len(comparisons))
