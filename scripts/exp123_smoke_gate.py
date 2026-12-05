"""Read-only physical smoke gate: no training and no new GS."""
from scripts.exp123_run import ROOT,read,write,now

def main():
    evidence=[];initial=[];identities=[]
    for arm in ('J0','J1'):
        job=f'smoke.{arm}.20310111';z=read(ROOT/'jobs'/job/'summary.json');counts=z['counts']
        u=[__import__('json').loads(line) for line in (ROOT/'updates'/f'{job}.jsonl').read_text().splitlines()]
        raw=[__import__('json').loads(line)['row'] for line in (ROOT/'raw_steps'/f'{job}.jsonl').read_text().splitlines()]
        restore=read(ROOT/'recovery'/f'{job}.roundtrip.json');init=read(ROOT/'initialization'/f'{job}.json')
        assert z['complete'] and counts['gs']==16 and counts['D_candidates']==16
        assert counts['D']==counts['T']==2 and counts['S']==128 and counts['T_decisions']==15
        assert counts['value_fitted_samples']==16 and sum(v['samples'] for v in u)==16
        assert all(v['D_grad_norm']>0 and v['D_parameter_delta']>0 and v['anchor_mean_delta']>0 and v['anchor_Q_delta']>0
            and v['value']['gradnorm']>0 and v['value']['parameter_delta']>0 for v in u)
        assert sum(v['rejected_candidates'] for v in u)>0
        assert raw[8]['D_version']==raw[8]['T_version']==1 and raw[8]['S_version']==8
        assert all(r['conservation_error']<1e-6 and r['capacity_error']<1e-6 for r in raw)
        assert all(not r['true_terminal'] for r in raw)
        assert restore['physical_fingerprint'] and restore['learning_optimizer_replay_rng_exact']
        assert z['partial_world']['unscored_periods']==[16]
        for k in ('D','S','value'):assert init['hashes'][k]!=z['hashes'][k]
        initial.append(init['hashes']);identities.append(z['partial_world']['request_trace'])
        evidence.append(dict(job=job,counts=counts,restore=restore,
            used_after_update=dict(D_version=raw[8]['D_version'],T_version=raw[8]['T_version'],S_version=raw[8]['S_version']),
            rejected_candidates_learned=sum(v['rejected_candidates'] for v in u),
            updates=[{k:v[k] for k in ('gs','D_grad_norm','D_parameter_delta','anchor_mean_delta','anchor_Q_delta','value')} for v in u]))
    assert initial[0]['D']==initial[1]['D'] and initial[0]['S']==initial[1]['S']
    assert identities[0]==identities[1]
    write(ROOT/'smoke_gate.json',dict(at=now(),passed=True,physical_GS=32,new_GS_by_gate=0,
        exact_paired_request_identity=True,identical_initial_D_S=True,evidence=evidence,
        meaning='Engineering closure only, not positive independent learning evidence'))
    print('Smoke passed: both continuous16GS arms, D/T2 S128 each; rejected candidates retained, updates used, exact restore.')
if __name__=='__main__':main()
