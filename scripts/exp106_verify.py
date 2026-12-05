"""Zero-physics final checks against raw request ledgers and full learning states."""
from pathlib import Path
import sys
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts import exp106_physics as x
c=x.c;ROOT=x.ROOT


def verify_results():
    torch.set_num_threads(1);p=c.read(ROOT/'protocol.json');result={}
    for name in ('original','repair','test.original','test.repair','test.2h'):
        path=ROOT/f'episodes/{name}.json'
        if not path.exists():continue
        z=c.read(path)
        if not z['complete_episode']:continue
        cohorts=[[] for _ in range(168)]
        assert [r['id'] for r in z['ledger']]==list(range(len(z['ledger'])))
        for r in z['ledger']:cohorts[min(167,int(r['arrival']//24))].append(r)
        penalties=[];censored=0
        for row,cohort in zip(z['rows'],cohorts):
            deadline=row['end']+8
            ps=[r['finish']-r['arrival'] if r['finish'] is not None and r['finish']<=deadline else deadline-r['arrival']+10 for r in cohort]
            count=sum(r['finish'] is None or r['finish']>deadline for r in cohort)
            assert row['requests']==len(cohort) and row['censored']==count
            assert np.allclose(ps,row['penalized_delays'],atol=1e-11,rtol=1e-12)
            penalties+=ps;censored+=count
        true=[r['finish']-r['arrival'] for r in z['ledger'] if r['finish'] is not None]
        m=z['metrics'];assert len(true)==m['completed'] and len(penalties)==m['requests']
        assert np.isclose(np.mean(true),m['task_e2e']) and np.isclose(np.mean(penalties),m['task_penalized'])
        assert np.isclose(np.quantile(penalties,.99),m['p99']) and np.isclose(np.quantile(true,.99),m['completed_p99'])
        tr=z['raw_components'];assert len(tr)==167 and sum(t['released_N'] for t in tr)==len(penalties)
        assert [t['terminated'] for t in tr]==[False]*166+[True]
        assert np.isclose(sum(t['released_P'] for t in tr),sum(penalties))
        for t in tr:
            released=[t['period']-1]+([168] if t['period']==168 else [])
            assert t['credit_available_micro']>=max(24*i+8 for i in released)
        cost=sum(r['holding_cost']+r['switch_cost'] for r in z['rows']);c1=z['rows'][0]['holding_cost']+z['rows'][0]['switch_cost']
        utility=sum(-t['cost']/p['scales']['C0']-t['released_P']/p['scales']['P0'] for t in tr)
        expected=-(cost-c1)/p['scales']['C0']-sum(penalties)/p['scales']['P0']
        assert np.isclose(utility,expected,atol=1e-10)
        result[name]=dict(ledger_sha256=c.sha(path),requests=len(penalties),true_completed=len(true),censored=censored,
            late_completed=sum(r['finish'] is not None and r['finish']>24*(min(167,int(r['arrival']//24))+1)+8 for r in z['ledger']),
            cost=cost,P=sum(penalties),true_delay_sum=sum(true),credit_error=utility-expected,
            request_absolute_deadline_rescoring=True,P99_from_samples=True,done_only_final=True,
            stream=[r['trace_sha256'] for r in z['rows']])
    initial=torch.load(ROOT/'models/initial.pt',weights_only=False,map_location='cpu')
    learners={}
    for name in ('original','repair'):
        f=ROOT/f'models/{name}.last.pt'
        if not f.exists():continue
        z=torch.load(f,weights_only=False,map_location='cpu');assert z['identity']==c.r.fp(p)
        ds={k:c.digest(v)==c.digest(z['state'][k]) for k,v in initial['state'].items() if k not in ('t','rng','hashes')}
        assert all(ds.values())
        assert z['state']['t']['replay'][:1503]==initial['state']['t']['replay']
        delta=z['state']['t']['meta']['updates']-initial['state']['t']['meta']['updates'];assert delta==334
        assert len(z['state']['t']['replay'])==1670
        learners[name]=dict(full_DS_state_unchanged=ds,T_new_updates=delta,T_total_updates=z['state']['t']['meta']['updates'],
            historical_replay=1503,new_replay=167,source_replay_unchanged=True,model_sha256=c.sha(f),hashes=z['state']['hashes'])
    if 'original' in result and 'repair' in result:assert result['original']['stream']==result['repair']['stream']
    if all('test.'+n in result for n in ('original','repair','2h')):
        assert result['test.original']['stream']==result['test.repair']['stream']==result['test.2h']['stream']
    audit=dict(episodes=result,models=learners,new_physical_steps=0,new_gradients=0,passed=True)
    c.write(ROOT/'final_verification.json',audit);return audit


if __name__=='__main__':
    z=verify_results();print('verified episodes',list(z['episodes']),'models',list(z['models']))
