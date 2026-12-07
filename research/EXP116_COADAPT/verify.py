"""Independently reconcile the published bounded coadaptation run, without GS."""
from collections import Counter
import gzip
import json
from math import fsum, isclose
from pathlib import Path
import sys

import cloudpickle
import numpy as np
import torch


ROOT = Path('runs/results/EXP116_COADAPT')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def read(path):
    return json.loads(path.read_bytes())


def episode(name):
    return read(ROOT/name/'episodes'/f'{name}.json')


def check_metrics(z):
    ledger = z['ledger']
    rows = z['rows']
    metrics = z['metrics']
    completed = [r['finish']-r['arrival'] for r in ledger if r['finish'] is not None]
    penalty = [delay for r in rows for delay in r['penalized_delays']]
    assert len(completed)==metrics['completed'] and len(ledger)==metrics['requests']==len(penalty)
    assert isclose(fsum(completed)/len(completed),metrics['task_e2e'])
    assert isclose(fsum(penalty)/len(penalty),metrics['task_penalized'])
    assert isclose(float(np.quantile(penalty,.99)),metrics['p99'])
    assert isclose(fsum(r['reward_raw'] for r in rows),metrics['reward_sum'])
    assert isclose(fsum(r['holding_cost']+r['switch_cost'] for r in rows),metrics['total'])
    assert sum(r['finish'] is None for r in ledger)==metrics['terminal']
    assert sum(r['finish'] is None or r['finish']>(int(r['arrival']//24)+1)*24+8 for r in ledger)==metrics['censored']
    return [(r['id'],r['user'],r['arrival'],r['access'],r['service']) for r in ledger]


def check_s_tapes():
    seen = set()
    layout_by_clock = {}
    results = {}
    for name,expected in (('timing',168),('sync',2)):
        counts=Counter()
        updates=Counter()
        clock=None
        with gzip.open(ROOT/f'{name}.S.jsonl.gz','rt',encoding='utf8') as tape:
            for line in tape:
                entry=json.loads(line)
                if entry['kind']=='S_experience':
                    clock=entry['clock']
                    layout_by_clock[clock]=entry['layout']
                    for origin,request,stage,version,action,reward,*_ in entry['samples']:
                        identity=(origin,request,stage,version,action,reward)
                        assert identity not in seen
                        seen.add(identity)
                        assert origin<=clock and version==entry['behavior_version'] and reward<=0
                        counts['transitions']+=1
                        counts['cross_window']+=origin<clock
                        counts['across_different_layouts']+=layout_by_clock[origin]!=entry['layout']
                else:
                    assert entry['kind']=='S_optimizer' and clock is not None
                    updates[clock]+=1
                    for origin,request,stage,version,action,reward,*_ in entry['samples']:
                        assert origin<=clock and (origin,request,stage,version,action,reward) in seen
        assert len(updates)==expected and set(updates.values())=={8}
        results[name]=dict(counts,steps_with_8_S_updates=expected)
    return results


def main():
    from comparison.scenarios.learning import SReplay, m, replay_snapshot, restore_replay

    torch.set_num_threads(1)
    summary=read(ROOT/'summary.json')
    assert summary['budget']=={'attempted':242,'completed':242}
    results=summary['results']
    expected=results['timing']['version']
    timing=episode('timing')
    rows=timing['rows']
    assert len(rows)==168 and rows[-1]['score_deadline']==4040
    assert [i for r in rows for i in r.get('released_cohorts',[])]==list(range(1,169))
    assert all('d_credit' not in r for r in rows)
    assert all(y['old_matrix']==x['active_matrix'] and y['backlog_in']==x['backlog_out'] for x,y in zip(rows,rows[1:]))
    for r in rows[1:]:
        assert r['active_matrix']==r['candidate_matrix' if r['t_action'] else 'old_matrix']
    scales=timing['timing_scales']
    cost=fsum(r['holding_cost']+r['switch_cost'] for r in rows[1:])
    assert isclose(fsum(r['utility_train'] for r in rows[1:]),-cost/scales['C0']-timing['metrics']['penalized_sum']/scales['P0'])
    t_grad=[json.loads(line) for line in (ROOT/'timing/updates/timing.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(t_grad)==208 and all(set(r['sampled_versions'])=={expected} and r['period'] in range(72,169,8) for r in t_grad)
    assert results['eval.control']['before']['T']==results['eval.candidate']['before']['T']
    with (ROOT/'sync/states/sync.pkl').open('rb') as file:
        checkpoint=cloudpickle.load(file)
    actor=checkpoint['L']
    assert checkpoint['next']==3 and checkpoint['sim'].now==48
    assert checkpoint['coadapt']['clock']==170
    assert len(actor.t.replay)==168 and len(actor.t.eligible())==1
    transition=actor.t.replay.data[actor.t.eligible()[0]]
    assert not transition.terminated and transition.next_obs==[*checkpoint['prepared']['x'],166/167]
    assert checkpoint['rows'][-1].get('score_deadline') is None
    side=checkpoint['coadapt']
    replay=SReplay(actor.sreplay.capacity,actor.sreplay.max_age)
    restore_replay(replay,side['replay'])
    assert m.digest(replay_snapshot(replay))==m.digest(side['replay'])
    sampler=np.random.default_rng()
    sampler.bit_generator.state=side['rng']
    assert sampler.bit_generator.state==side['rng']
    del replay
    candidate=torch.load(ROOT/'candidate.checkpoint.pt',map_location='cpu',weights_only=False)
    learner=m.Learners(actor.seed,actor.t.scales,arm='multi')
    learner.restore(candidate['state'])
    assert candidate['source']==summary['source'] and learner.hashes()==results['eval.candidate']['before']
    assert m.digest(learner.state())==m.digest(candidate['state'])
    native={}
    for name in ('warm','native_control','native_candidate'):
        trial=episode(name)
        assert trial['true_terminal'] and not trial['bootstrap_used']
        assert trial['updates']==dict(D=1,baseline=1,S=64,T=0)
        assert all(r['s_boundary']['optimizer_steps']==8 and 'd_credit' in r for r in trial['rows'])
        native[name]=(trial['rows'],check_metrics(trial))
    a,requests_a=native['native_control']
    b,requests_b=native['native_candidate']
    assert requests_a==requests_b
    assert all(x['d_latent']==y['d_latent'] and x['active_matrix']==y['active_matrix']
               for x,y in zip(a,b,strict=True))
    credit_pairs=[[x['d_credit']['discounted_return'],y['d_credit']['discounted_return']]
                  for x,y in zip(a,b,strict=True)]
    assert all(x!=y for x,y in credit_pairs)
    check_metrics(timing)
    requests=[]
    for name in (n for n in results if n.startswith(('eval.','D_only.'))):
        requests.append(check_metrics(episode(name)))
    assert len(requests)==6 and all(r==requests[0] for r in requests[1:])
    assert len({results[n]['before']['S_target'] for n in results if n.startswith('D_only.')})==1
    proof=dict(source=summary['source'],S=check_s_tapes(),T_updates=len(t_grad),T_refresh=actor.t.current_version,
               candidate_state_and_T_S_replay_roundtrip=True,
               sync_retained_old_samples=167,sync_eligible=1,paired_requests=len(requests[0]),
               greedy_T_commands=dict(Counter(int(np.argmax(r['q_centered'])) for r in rows[1:])),
               max_timing_backlog=max(r['backlog_out'] for r in rows),
               native_D_same_samples_and_layouts=True,native_D_credit_pairs=credit_pairs)
    (ROOT/'ledger.audit.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':
    main()
