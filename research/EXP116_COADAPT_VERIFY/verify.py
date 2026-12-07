"""Audit equal budgets, actual version refreshes, and held-out results at zero GS."""
import gzip
import json
from math import fsum, isclose
from pathlib import Path
import sys

import numpy as np


ROOT = Path('runs/results/EXP116_COADAPT_VERIFY')
RERUN = {}


def location(name):
    return ROOT/RERUN.get(name,name)


def read(path):
    return json.loads(path.read_bytes())


def episode(name):
    return read(location(name)/'episodes'/f'{name}.json')


def same_requests(names):
    reference=None
    max_error=0.
    for name in names:
        with gzip.open(location(name)/'requests.json.gz','rt',encoding='utf-8') as file:
            stream=json.load(file)
        if reference is None:
            reference=stream
        for ref,actual in zip(reference,stream,strict=True):
            for a,b in zip(ref,actual,strict=True):
                assert a[:3]==b[:3],name
                max_error=max(max_error,abs(a[3]-b[3]))
    assert max_error<1e-9, (names,max_error)
    return dict(requests=sum(map(len,reference)),maximum_relative_time_error_seconds=max_error)


def gradient_samples(name):
    total=0
    with gzip.open(location(name)/'S.samples.jsonl.gz','rt',encoding='utf-8') as file:
        for event in map(json.loads,file):
            if event['kind']=='gradient':
                assert event['sample_count']==len(event['sources'])==128
                total+=128
    return total


def evaluate(name):
    z=episode(name)
    rows=z['rows']; ledger=z['ledger']; metrics=z['metrics']
    assert len(rows)==168 and rows[-1]['score_deadline']==4040 and z['before']==z['after']
    completed=[q['finish']-q['arrival'] for q in ledger if q['finish'] is not None]
    penalty=[p for row in rows for p in row['penalized_delays']]
    assert len(completed)==metrics['completed'] and len(penalty)==len(ledger)==metrics['requests']
    assert isclose(metrics['task_e2e'],fsum(completed)/len(completed))
    assert isclose(metrics['task_penalized'],fsum(penalty)/len(penalty))
    assert isclose(metrics['p99'],float(np.quantile(penalty,.99)))
    for row in rows:
        raw=-10*fsum(row['penalized_delays'])/max(1,row['requests'])-row['holding_cost']-row['switch_cost']
        assert isclose(row['reward_raw'],raw,abs_tol=1e-10)
    assert isclose(metrics['reward_sum'],fsum(r['reward_raw'] for r in rows))
    assert isclose(metrics['holding'],fsum(r['holding_cost'] for r in rows))
    assert isclose(metrics['switch'],fsum(r['switch_cost'] for r in rows[1:]))
    assert isclose(metrics['initial'],rows[0]['switch_cost'])
    assert isclose(metrics['total'],fsum(r['holding_cost']+r['switch_cost'] for r in rows))
    assert metrics['changes']==sum(r['active_matrix']!=r['old_matrix'] for r in rows[1:])
    assert metrics['terminal']==sum(q['finish'] is None for q in ledger)
    assert metrics['censored']==sum(q['finish'] is None or q['finish']>(int(q['arrival']//24)+1)*24+8 for q in ledger)
    if 'eval.' in name:
        assert z['timing_decisions']==dict(calls=167,KEEP=metrics['keep'],REDEPLOY=metrics['redeploy'],matrix_changes=metrics['changes'])
        assert not rows[0]['t_called'] and all(r['t_called'] for r in rows[1:])
    return metrics


def check_refresh(p, receipts, budgets):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    import cloudpickle
    import torch
    from comparison.scenarios import environment as env
    from comparison.scenarios.learning import at, freeze_config, m, timing

    torch.set_num_threads(1)
    def restore(name):
        z=torch.load(location(name)/'learner.pt',map_location='cpu',weights_only=False)
        learner=m.Learners(p['init_seed'],z['state']['t']['meta']['scales'],arm='multi')
        learner.scheme='adaptive'
        learner.restore(z['state'])
        return learner,z.get('aux')

    old,_=restore('warm')
    results={}
    arrivals=None
    for arm in ('native','timing'):
        name=f't.{arm}.2'; case=p['jobs'][name]['case']
        if name not in budgets:
            continue
        current,_=restore(f'ds.{arm}.1')
        with (location(name)/'states'/f'{name}.pkl').open('rb') as file:
            prefix=cloudpickle.load(file)
        rows=prefix['rows']; actor=prefix['L']; replay=actor.t.replay.data
        actual=[row['arriving_users'] for row in rows]
        if arrivals is None:
            arrivals=actual
        else:
            assert arrivals==actual
        assert prefix['case']==case and prefix['initial_hashes']==current.hashes()
        previous=receipts[f't.{arm}.1']
        assert current.hashes()==receipts[f'ds.{arm}.1']['after'] and current.hashes()['T']==previous['after']['T']
        assert all(current.hashes()[k]!=previous['before'][k] for k in ('D','S_online'))
        assert actor.hashes()['D']==current.hashes()['D'] and actor.hashes()['S_online']==current.hashes()['S_online']
        eligible=[replay[i] for i in actor.t.eligible()]
        assert len(replay)-len(eligible)==167 and actor.t.current_version!=previous['version']
        assert all(t.ds_version==actor.t.current_version and t.world==case['id'] and not t.terminated for t in eligible)
        assert all(x.next_obs==y.obs for x,y in zip(eligible,eligible[1:]))
        env.ROOT=location(name)
        world=env.world(case,p['candidate'])
        matrices=[timing.observation(world,None,timing.context(),1,case,(freeze_config(L,freeze_ds=True),L.d,L.s,L.gate))['candidate']
                  for L in (old,current)]
        assert at.matrix_hex(matrices[1])==rows[0]['candidate_matrix']
        updates=location(name)/'updates'/f'{name}.jsonl'
        settled=[r for r in rows if 'reward_raw' in r]
        commands=[r['t_action'] for r in rows[1:]]
        results[arm]=dict(executed_GS=budgets[name]['completed'],checkpoint_GS=prefix['next']-1,
            eligible_at_checkpoint=len(eligible),previous_version_excluded=len(replay)-len(eligible),
            T_updates=len(updates.read_text(encoding='utf-8').splitlines()) if updates.exists() else 0,
            opening_candidate_changed_bits=int(np.count_nonzero(matrices[0]!=matrices[1])),
            actual_active_matrix_changes=sum(r['active_matrix']!=r['old_matrix'] for r in rows[1:]),
            KEEP=commands.count(0),REDEPLOY=commands.count(1),checkpoint_settled_GS=len(settled),
            settled_reward=fsum(r['reward_raw'] for r in settled),settled_censored=sum(r['censored'] for r in settled),
            last_backlog=rows[-1]['backlog_out'],peak_backlog=max(r['backlog_out'] for r in rows),
            external_requests_at_checkpoint=sum(map(len,actual)))
        if arm=='timing':
            columns=prefix['coadapt']['replay']['columns']
            candidates=np.flatnonzero(columns['collection_step'].numpy()>168)
            indices=candidates[np.linspace(0,len(candidates)-1,256,dtype=int)]
            old_pick,new_pick=(L.s.scheduler(np.random.default_rng(0),0.) for L in (old,current))
            changed=0
            for i in indices:
                obs=columns['obs'][i].numpy();mask=columns['mask'][i].numpy()
                action=new_pick(obs,mask)
                assert action==int(columns['action'][i])
                changed+=old_pick(obs,mask)!=action
            results[arm].update(S_logged_states=len(indices),S_action_changed_on_same_mask=int(changed),
                                S_updates=gradient_samples(name)//128)
        del prefix, rows, actor, replay, eligible
    return results


def main():
    recovery=ROOT/'protocol.recovery.json'
    p=read(recovery if recovery.exists() else ROOT/'protocol.json')
    RERUN.update(p.get('rerun',{}))
    receipts={name:read(location(name)/'receipt.json') for name in p['jobs'] if (location(name)/'receipt.json').exists()}
    budgets={name:read(location(name)/'budget.json') for name in p['jobs'] if (location(name)/'budget.json').exists()}
    failed=p.get('failed_attempts',{})
    audit=dict(source=p['source'],complete=len(receipts)==len(p['jobs']),
               attempted=sum(x['attempted'] for x in (*budgets.values(),*failed.values())),
               completed=sum(x['completed'] for x in budgets.values()),failed_attempts=failed,
               missing=sorted(set(p['jobs'])-set(receipts)),receipts=receipts,cycles={})
    audit['fully_completed_tasks_GS']=sum(x['budget']['completed'] for x in receipts.values())
    audit['stopped_prefix_GS']=sum(budgets[name]['completed'] for name in budgets if name not in receipts)
    for name,receipt in receipts.items():
        assert receipt['source']==p.get('preserved_sources',{}).get(name,p['source'])
    if all(name in receipts for name in ('t.native.1','t.timing.1')):
        one,two=(episode(name) for name in ('t.native.1','t.timing.1'))
        assert one['metrics']==two['metrics'] and one['ledger']==two['ledger']
        assert all(all(a[k]==b[k] for k in ('t_action','active_matrix','candidate_matrix'))
                   for a,b in zip(one['rows'],two['rows'],strict=True))
        del one,two
    for i in (1,2):
        t,n,d=(f't.timing.{i}',f't.native.{i}',f'donor.{i}')
        if not all(x in receipts for x in (t,n,d)):
            continue
        tb,nb,db=(receipts[x] for x in (t,n,d))
        assert gradient_samples(t)==gradient_samples(d)==1344*128
        assert nb['before']==db['before']
        assert tb['updates']=={'D':0,'baseline':0,'S':1344,'T':208}
        assert nb['updates']=={'D':0,'baseline':0,'S':0,'T':208}
        assert db['updates']=={'D':0,'baseline':0,'S':1344,'T':0}
        for result in (tb,nb):
            assert result['first_T_update']==72 and result['eligible']==167 and result['all_replay']==167*i
        for arm,original in [('timing',tb),('native',nb)]:
            if i==2:
                prev=receipts[f't.{arm}.1']; ds=receipts[f'ds.{arm}.1']
                assert original['version']!=prev['version']
                assert original['before']==ds['after'] and original['before']['T']==prev['after']['T']
                assert all(original['before'][k]!=prev['before'][k] for k in ('D','S_online'))
        audit['cycles'][str(i)]=dict(timing_source=tb['admitted_transitions'],native_source=db['admitted_transitions'],
                                    optimization_samples_per_arm=1344*128,**same_requests([t,n,d]))
        ds=[f'ds.{arm}.{i}' for arm in ('timing','native')]
        if all(x in receipts for x in ds):
            assert all(receipts[x]['updates']=={'D':1,'baseline':1,'S':64,'T':0} for x in ds)
            assert same_requests(ds)['requests']>0
    if all(f't.{arm}.2' in budgets and (location(f't.{arm}.2')/'progress.json').exists() for arm in ('native','timing')):
        audit['same_state_refresh_checks']=check_refresh(p,receipts,budgets)
    holdout=ROOT/'protocol.holdout.json'
    if holdout.exists():
        plan=read(holdout); names=list(plan['jobs'])
        holdout_receipts={name:read(location(name)/'receipt.json') for name in names if (location(name)/'receipt.json').exists()}
        holdout_budgets=[read(location(name)/'budget.json') for name in names if (location(name)/'budget.json').exists()]
        audit.update(holdout_source=plan['source'],holdout_complete=len(holdout_receipts)==len(names),
                     holdout_attempted=sum(b['attempted'] for b in holdout_budgets),
                     holdout_completed=sum(b['completed'] for b in holdout_budgets),holdout_training_cycles=plan['training_cycles'])
        audit['total_attempted']=audit['attempted']+audit['holdout_attempted']
    elif audit['complete']:
        assert audit['completed']==p['physical_limit'] and audit['attempted']==p.get('total_attempt_limit',p['physical_limit'])
        names=[name for name in p['jobs'] if p['jobs'][name]['kind']=='evaluation']
        holdout_receipts={n:receipts[n] for n in names}
    else:
        names=[];holdout_receipts={}
    if names and len(holdout_receipts)==len(names):
        audit['evaluation_flow']=same_requests(names)
        audit['evaluations']={name:evaluate(name) for name in names}
        assert all(result['budget']==dict(attempted=168,completed=168) and not any(result['updates'].values())
                   for result in holdout_receipts.values())
        if holdout.exists():
            assert audit['holdout_attempted']==audit['holdout_completed']==plan['physical_limit']
            assert all(result['source']==plan['source'] for result in holdout_receipts.values())
        fixed=[holdout_receipts[name]['before'] for name in names if 'fixed.' in name]
        assert len({m['S_online'] for m in fixed})==len({m['S_target'] for m in fixed})==1
        matrices={name.rsplit('.',1)[-1]:[r['active_matrix'] for r in read(location(name)/'compact'/f'{name}.json')['rows']]
                  for name in names if 'fixed.' in name}
        audit['fixed_S_candidate_layout_difference']={arm:sum(a!=b for a,b in zip(matrices['timing'],matrices[arm],strict=True))
                                                     for arm in ('native','warm')}
        fixed_metrics={name.rsplit('.',1)[-1]:audit['evaluations'][name] for name in names if 'fixed.' in name}
        a,b,w=(fixed_metrics[arm] for arm in ('timing','native','warm'))
        def improved(candidate,reference):
            return (candidate['reward_sum']>reference['reward_sum']
                    and all(candidate[k]<reference[k] for k in ('task_e2e','task_penalized'))
                    and all(candidate[k]<=reference[k] for k in ('censored','terminal')))
        audit['supports_D_improvement_over_equal_budget']=improved(a,b)
        audit['supports_D_improvement_over_shared_warm']=improved(a,w)
    (ROOT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print({k:v for k,v in audit.items() if k not in ('receipts','evaluations')},flush=True)


if __name__=='__main__':
    main()
