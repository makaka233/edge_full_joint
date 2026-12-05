"""Read-only 16-GS ABC engineering gate; never starts or extends training."""
from __future__ import annotations
import gzip
import json

import numpy as np
import torch

from scripts.exp124_run import ROOT,read,write,now,SEEDS


def lines(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_system_credit(job,z,raw,checkpoint):
    publications=lines(ROOT/'credit_publications'/f'{job}.jsonl')
    cohorts=lines(ROOT/'credit_audit'/f'{job}.jsonl')
    transitions=lines(ROOT/'stage_experience'/f'{job}.jsonl.gz')
    decisions=lines(ROOT/'stage_decisions'/f'{job}.jsonl.gz')
    updates=lines(ROOT/'s_updates'/f'{job}.jsonl')
    assert len(publications)==16 and len({p['id'] for p in publications})==16
    assert [p['macro_index'] for p in publications]==list(range(16))
    for record,row in zip(publications,raw):
        assert record['rho']==row['rho'] and record['time']==row['end']
        assert np.isclose(.99**(record['time']/24)*record['released'],.99**record['macro_index']*row['rho'],rtol=1e-10,atol=1e-10)
    assert len(cohorts)==15 and [c['period'] for c in cohorts]==list(range(1,16))
    settled={row['period']:row for row in z['partial_world']['rows']}
    for c in cohorts:
        row=settled[c['period']]
        assert c['denominator_known'] and c['observed_at']>=c['deadline']
        assert c['requests']==row['requests'] and c['censored']==row['censored']
        assert np.isclose(c['total_penalized_delay'],sum(row['penalized_delays']),rtol=1e-8,atol=1e-8)
        assert np.isclose(c['delay_cost'],row['delay_cost'],rtol=1e-8,atol=1e-8)
    assert transitions and any(t['request']!=t['next_request'] for t in transitions)
    assert all(t['next_time']>=t['time'] and not t['terminal'] for t in transitions)
    assert all(np.isclose(t['discount'],.99**((t['next_time']-t['time'])/24),rtol=1e-12) for t in transitions)
    assert all(np.isclose(transitions[i]['next_time'],transitions[i+1]['time']) and
        transitions[i]['next_request']==transitions[i+1]['request'] and
        transitions[i]['next_stage']==transitions[i+1]['stage'] for i in range(len(transitions)-1))
    assert len(decisions)==z['counts']['S_actions']
    assert any(tuple(d['versions'])==(1,1,1) for d in decisions),'Updated D/S/T versions were not used by actual later actions'
    assert all(d['executed_action'] in d['legal'] and d['probability']>0 for d in decisions)
    assert updates and len(updates)==z['counts']['S']
    assert all(u['samples']>0 and u['grad_norm']>0 and u['critic_grad_norm']>0 and
        u['parameter_delta']>0 and u['critic_parameter_delta']>0 and u['reward_nonzero']>0 for u in updates)
    state=checkpoint['state']['s'];pending=state['pending']
    live=0. if pending is None else .99**(pending.time/24)*pending.reward
    assigned=state['prefix_discounted']+state['discounted_assigned']+live
    published=sum(p['discounted'] for p in publications)
    assert np.isclose(assigned,published,rtol=1e-8,atol=1e-8)
    assert np.isclose(state['discounted_releases'],published,rtol=1e-8,atol=1e-8)
    assert state['update_due'],'GS16 learning boundary must remain pending until a real successor event'
    return dict(actual_global_events=len(decisions),actual_global_transitions=len(transitions),
        cross_request_successors=sum(t['request']!=t['next_request'] for t in transitions),
        publications=len(publications),settled_cohorts=len(cohorts),credit_error=assigned-published,
        real_actions_with_all_updated_versions=sum(tuple(d['versions'])==(1,1,1) for d in decisions),
        S_updates=updates,final_deferred_update_preserved=state['update_due'])


def main():
    protocol=read(ROOT/'protocol.json');seed=SEEDS[0]
    evidence=[];initial={};identities={}
    for arm in ('A','B','C'):
        job=f'smoke.{arm}.{seed}';assert protocol['jobs'][job]['steps']==16
        z=read(ROOT/'jobs'/job/'summary.json');counts=z['counts']
        updates=lines(ROOT/'updates'/f'{job}.jsonl')
        raw=[x['row'] for x in lines(ROOT/'raw_steps'/f'{job}.jsonl')]
        restore=read(ROOT/'recovery'/f'{job}.roundtrip.json')
        init=read(ROOT/'initialization'/f'{job}.json')
        checkpoint=torch.load(ROOT/'models'/f'smoke.{arm}.{seed}.gs16.pt',map_location='cpu',weights_only=False)
        assert z['complete'] and counts['gs']==16 and counts['D_candidates']==16
        assert counts['D']==counts['T']==2 and counts['T_decisions']==15
        assert counts['S']==128 if arm!='C' else counts['S']>=1
        assert counts['value_fitted_samples']==16 and len(updates)==2 and sum(u['samples'] for u in updates)==16
        assert [u['distinct_gs'] for u in updates]==[list(range(1,9)),list(range(9,17))]
        assert len(raw)==16 and [r['period'] for r in raw]==list(range(1,17))
        assert all(u['D_grad_norm']>0 and u['D_parameter_delta']>0 and u['anchor_mean_delta']>0 and
            u['anchor_Q_delta']>0 and u['value']['gradnorm']>0 and u['value']['parameter_delta']>0 and
            u['behavior_logp_error']<1e-4 for u in updates)
        assert raw[8]['D_version']==raw[8]['T_version']==1
        assert all(row['conservation_error']<1e-6 and row['capacity_error']<1e-6 for row in raw)
        assert all(not row['true_terminal'] for row in raw)
        assert restore['physical_fingerprint'] and restore['learning_optimizer_replay_rng_exact'] and restore['gs']==8
        assert z['partial_world']['unscored_periods']==[16]
        assert z['partial_world']['observed_until']==384.,'16GS smoke must not receive a terminal tail'
        assert checkpoint['gs']==16 and checkpoint['state']['hashes']==z['hashes']
        assert init['from_random'] and not init['loaded_mature_checkpoint']
        assert init['D_optimizer_states']==init['S_optimizer_states']==0
        for key in ('D','S','S_target','value'):assert init['hashes'][key]!=z['hashes'][key]
        rejected=sum(u['rejected_candidates'] for u in updates)
        assert sum(c['action']==0 and not c['bootstrap'] for u in updates for c in u['credits'])==rejected
        assert rejected>0,'Smoke did not exercise rejected-candidate factual credit'
        unique_candidates=len({row['D_candidate_matrix'] for row in raw})
        if arm!='A':assert unique_candidates>1 and all(row['D_action_dim']==896 for row in raw)
        else:assert all(row['D_action_dim']==92 for row in raw)
        active_changes=sum(row['active_matrix']!=row['old_matrix'] for row in raw[1:])
        accepted_after_update=sum(row['t_action']==1 and row['D_version']>=1 for row in raw)
        system=None
        if arm=='C':system=check_system_credit(job,z,raw,checkpoint)
        else:
            assert raw[8]['S_version']==8
            stages=lines(ROOT/'stage_decisions'/f'{job}.jsonl.gz')
            assert any(q['S_version']>=8 and q['D_version']==1 and q['T_version']==1 for q in stages)
            sb=[row['S_update'] for row in z['partial_world']['rows']]
            assert all(q['grad_norm'] is not None and q['grad_norm']>0 for q in sb)
        initial[arm]=init['hashes'];identities[arm]=z['partial_world']['request_trace']
        evidence.append(dict(job=job,counts=counts,restore=restore,system_credit=system,
            unique_decoded_candidates=unique_candidates,unique_effective_layouts=len({row['active_matrix'] for row in raw}),
            actual_changes=active_changes,candidates_accepted_after_update=accepted_after_update,
            updated_candidate_used_at_GS9=raw[8]['D_version'],rejected_candidates_in_actual_credit=rejected,
            updated_effective_deployment_observed=accepted_after_update>0,
            update_evidence=[{k:u[k] for k in ('gs','D_grad_norm','D_parameter_delta','anchor_mean_delta','anchor_Q_delta','value')} for u in updates]))
    assert initial['A']['S']==initial['B']['S']
    assert initial['B']['D']==initial['C']['D']
    assert initial['A']['value']==initial['B']['value']==initial['C']['value']
    assert identities['A']==identities['B']==identities['C'],'A/B/C external requests or identities differ'
    z=dict(at=now(),passed=True,physical_GS=48,new_GS_by_gate=0,exact_paired_request_identity=True,
        identical_initial_AB_S=True,identical_initial_BC_D=True,identical_initial_ABC_value=True,evidence=evidence,
        meaning='Engineering closure and actual feedback only; does not establish independent decision quality or improvement')
    write(ROOT/'smoke_gate.json',z)
    print('Smoke passed: ABC16, D/T2 each, A/B S128, C actual global-event updates; exact restore, conservation and paired requests.')
    return z


if __name__=='__main__':main()
