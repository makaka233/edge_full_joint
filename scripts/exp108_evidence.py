"""Read-only, zero-GS recomputation and portable evidence for EXP108."""
import json
from pathlib import Path
import numpy as np
from scripts import exp108_run as e


def collect(p, results):
    audit = {'round': 'EXP108', 'at': e.c.now().isoformat(), 'trajectories': {}, 'same_flow': {}}
    destination = e.ROOT/'published_compact'
    destination.mkdir(exist_ok=True)
    keys = ('period','start','end','score_deadline','credit_available_micro','released_cohorts',
            'requests','true_completed','true_completed_sum','reward_raw','e2e_penalized',
            'censored','backlog_in','backlog_out','holding_cost','switch_cost','action','t_action',
            'q_centered','timing_observation','demand_rate','demand_by_service','hot_service',
            'trace_sha256','old_matrix','active_matrix','candidate_matrix','stage_replicas',
            'stage_offered_work','dispatch_stage_node','candidate_decode_seconds',
            'conservation_error','capacity_error','released_P','released_N')
    for name,z in results.items():
        rows=z['rows']; ledger=z['ledger']; m=z['metrics']
        if not z['complete_episode']:
            ledger=[r for r in ledger if r['arrival']<rows[-1]['end']]
        completed=[q['finish']-q['arrival'] for q in ledger if q['finish'] is not None]
        penalty=[x for r in rows for x in r['penalized_delays']]
        assert len(ledger)==m['requests']==len(penalty)
        assert len(completed)==m['completed']
        for actual, expected in ((sum(completed),m['task_completed_sum']),
                                 (sum(penalty),m['penalized_sum']),
                                 (np.quantile(penalty,.99),m['p99']),
                                 (np.quantile(completed,.99),m['completed_p99']),
                                 (sum(r['reward_raw'] for r in rows),m['reward_sum']),
                                 (sum(r['holding_cost']+r['switch_cost'] for r in rows),m['total'])):
            assert np.isclose(actual,expected,atol=1e-8,rtol=1e-10),(name,actual,expected)
        assert z['new_T_updates']==0 and z['T_initial']==z['T_final']
        assert max(abs(r['conservation_error']) for r in rows)<1e-7
        assert max(abs(r['capacity_error']) for r in rows)<1e-7
        if z['complete_episode']:
            assert len(rows)==168 and z['full_DS_state_frozen']
        slim=[]
        for row in rows:
            out={k:row[k] for k in keys if k in row}
            out['penalized_delay_sum']=sum(row['penalized_delays'])
            out['cpu_work_by_node']=[x['work_pending'] for x in row['cpu']]
            out['cpu_work_total']=sum(out['cpu_work_by_node'])
            out['link_work_total']=sum(x['work_pending'] for x in row['wired'])
            out['actual_change']=row['action']!='BOOTSTRAP' and row['active_matrix']!=row['old_matrix']
            slim.append(out)
        e.c.write(destination/f'{name}.json', dict(case=z['case'],metrics=m,trace_hash=z['trace_hash'],
            complete_episode=z['complete_episode'],T_initial=z['T_initial'],T_final=z['T_final'],
            new_T_updates=z['new_T_updates'],rows=slim))
        audit['trajectories'][name]=dict(request_n=len(ledger),completed_n=len(completed),
            penalized_sum=sum(penalty),completed_sum=sum(completed),p99_request_level=True,
            zero_T_updates=True,DS_state_frozen=z.get('full_DS_state_frozen','paired execute assertion'),
            resource_conservation=True,trace=z['trace_hash'])
    for scene in ('failure','diagnostic'):
        names=[n for n in results if n.startswith(scene+'.')]
        hashes={results[n]['trace_hash'] for n in names}
        assert len(hashes)==1
        audit['same_flow'][scene]=dict(arms=names,request_hash=next(iter(hashes)),
            fields=['id','arrival','service','access'],passed=True)
    # Request-level scoring for the pre-registered intervention, including late finishes.
    for arm in ('K','R'):
        name='pair.'+arm
        if name not in results:continue
        z=results[name]; rows=[r for r in z['rows'] if 19<=r['period']<=26]
        cohort=[q for q in z['ledger'] if 432<=q['arrival']<624]
        penalties=[]
        for q in cohort:
            deadline=24*(int(q['arrival']//24)+1)+8
            penalties.append(q['finish']-q['arrival'] if q['finish'] is not None and q['finish']<=deadline
                             else deadline-q['arrival']+10)
        assert np.isclose(sum(penalties),sum(sum(r['penalized_delays']) for r in rows))
        audit['trajectories'][name]['intervention_credit_recomputed_from_requests']=True
    e.verify(p)
    audit['source_files_and_scientific_dependencies_unchanged']=True
    e.c.write(e.ROOT/'statistics_audit.json',audit)
    files={}
    for directory in ('episodes','compact','prefix','states'):
        for file in sorted((e.ROOT/directory).glob('*')):
            if file.is_file():files[str(file)]=dict(bytes=file.stat().st_size,sha256=e.c.sha(file))
    e.c.write(e.ROOT/'local_manifest.json',dict(files=files,models='Read-only EXP107 sources in protocol.json; no new trained model.',
        portable_evidence='published_compact retains every scored period, no smoothing or omission; full request ledgers remain local.'))
    return audit
