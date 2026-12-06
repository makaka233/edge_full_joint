"""Read EXP115 evidence or smoke-test the EXP116 corrections from the repo root."""
import argparse
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
import subprocess
import sys


RESULTS = Path('runs/results/EXP116_CALIBRATION')
HISTORICAL = Path('runs/results/EXP115')
SEEDS = (20261113, 20261117)
ORIGINAL = '5dabc081f7ed7a7a67bce2bf984e6b87430451fc'
CHECKPOINTS = {
    20261113: '657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad',
    20261117: '07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3',
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


def head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def request_keys(episode):
    return [tuple(row[k] for k in ('id', 'arrival', 'service', 'access', 'user')) for row in episode['ledger']]


def metrics(episode):
    rows = episode['rows']
    ledger = episode['ledger']
    finished = [r['finish'] - r['arrival'] for r in ledger if r['finish'] is not None]
    assert all(r['score_deadline']==r['end']+8 for r in rows)
    assert len(ledger) == sum(r['requests'] for r in rows)
    penalty = fsum(p for r in rows for p in r['penalized_delays'])
    initial = rows[0]['switch_cost']
    switch = fsum(r['switch_cost'] for r in rows[1:])
    holding = fsum(r['holding_cost'] for r in rows)
    calculated = dict(
        requests=len(ledger), completed=len(finished), task_e2e=fsum(finished)/len(finished),
        task_penalized=penalty/len(ledger), penalized_sum=penalty, completion_rate=len(finished)/len(ledger),
        censored=sum(r['censored'] for r in rows), dropped=sum(r['drops'] for r in rows),
        terminal=sum(r['finish'] is None for r in ledger), boundary_inflight=rows[-1]['backlog_out'],
        changes=sum(r['active_matrix'] != r['old_matrix'] for r in rows[1:]),
        redeploy=sum(r['action'] == 'REDEPLOY' for r in rows[1:]),
        keep=sum(r['action'] == 'KEEP' for r in rows[1:]),
        holding=holding, initial=initial, switch=switch, total=holding+initial+switch,
        reward_sum=fsum(r['reward_raw'] for r in rows),
    )
    for field, value in calculated.items():
        assert isclose(value, episode['metrics'][field], rel_tol=1e-9, abs_tol=1e-12), field
    return calculated


def audit():
    from comparison.scenarios.jobs import frozen_exp115
    from edge_joint import matched_service as m
    import torch

    torch.set_num_threads(1)
    protocol = read(HISTORICAL/'protocol.json')
    evidence = dict(source_commit=head(), original_exp116=ORIGINAL, seeds={}, comparisons=[])
    for seed in SEEDS:
        multi = HISTORICAL/f'multi/seed{seed}'
        checkpoint = multi/'models/last.pt'
        seed_info = evidence['seeds'][seed] = dict(
            scales=read(multi/'sealed_scales.json'), training_examples={}, initialization={}, tests=[],
            checkpoint_available=checkpoint.is_file(),
        )
        if checkpoint.is_file():
            assert sha(checkpoint)==CHECKPOINTS[seed]
            model = frozen_exp115(checkpoint, 'adaptive', {'protected_models': {checkpoint.as_posix(): CHECKPOINTS[seed]}})
            assert model.hashes()==read(multi/'compact/test.0.last.json')['model_hashes']
            seed_info['restored_model_hashes']=model.hashes()
            seed_info['checkpoint_sha256']=CHECKPOINTS[seed]
            del model
        scale = seed_info['scales']
        assert scale['source_steps']==5040 and len(scale['source_hashes'])==630
        seed_info['relative_penalty_weight']=scale['C0']/scale['P0']
        seed_info['training_examples']={j['name']:j['case'] for j in protocol['training'][str(seed)]['multi']
                                        if j['name'] in ('DS.base.000','T.base.0')}
        for arm in ('multi', 'mono'):
            a = HISTORICAL/f'{arm}/seed{seed}'
            seed_info['initialization'][arm] = read(a/'compact/test.0.initial.json')['model_hashes']
        seed_info['network_keys']={k:m.key(seed,k) for k in ('D','T','T_sampling','T_behavior','D_sampling','S_sampling')}
        for scene in range(4):
            reference = None
            pair = dict(seed=seed, scene=scene, evaluations={})
            for arm in protocol['arms']:
                for suffix in protocol['tests'][arm]:
                    path = HISTORICAL/f'{arm}/seed{seed}/episodes/test.{scene}.{suffix}.json'
                    episode = read(path)
                    keys = request_keys(episode)
                    case = episode['case']
                    assert case==next(c for c in protocol['cases'] if c['id']==f'EXP115.{seed}.test.{scene}')
                    assert len(episode['rows']) == len(episode['external_step_hashes']) == 168
                    identity = (case, keys, episode['external_step_hashes'], episode['user_trace_hash'])
                    if reference is None:
                        reference = identity
                        seed_info['tests'].append(case)
                        pair['mode']=case['lifecycle']['mode']
                        pair['user_trace_hash']=episode['user_trace_hash']
                        pair['external_step_hashes']=episode['external_step_hashes']
                    assert identity == reference, path
                    assert not episode['train']
                    model_hashes = episode['model_hashes']
                    pair['evaluations'][f'{arm}.{suffix}'] = dict(path=path.as_posix(), metrics=metrics(episode),
                        model_hashes=model_hashes, initial_layout=episode['rows'][0]['active_matrix'])
            fixed, adaptive = (pair['evaluations'][f'multi.{suffix}'] for suffix in ('2h','last'))
            assert fixed['model_hashes']==adaptive['model_hashes'] and fixed['initial_layout']==adaptive['initial_layout']
            pair['adaptive_minus_fixed']={k:adaptive['metrics'][k]-v for k,v in fixed['metrics'].items()}
            evidence['comparisons'].append(pair)

    path=HISTORICAL/'multi/seed20261113/episodes/T.base.0.json'
    training=read(path)
    assert training['train'] and training['full_DS_state_frozen'] and training['new_T_updates'] > 0
    assert training['rows'][73]['action']=='REDEPLOY' and training['rows'][92]['action']=='REDEPLOY'
    kept=training['rows'][74:92]
    assert {r['action'] for r in kept}=={'KEEP'} and {r['t_action'] for r in kept}=={0}
    assert {r['active_matrix'] for r in kept}=={training['rows'][73]['active_matrix']}
    assert all(r['candidate_matrix']!=r['active_matrix'] and r['switch_cost']==0 for r in kept)
    fields=('period','candidate_matrix','active_matrix','deployment_age_seconds','t_action','q_centered','t_explored',
        'dispatch_stage_node','focal_dispatch','backlog_in','backlog_out','s_decisions','s_updates_at_decision',
        'requests','completed','censored','drops','holding_cost','switch_cost','released_cohorts','released_P',
        'utility_train','T_updates_at_action')
    trace=[{k:r[k] for k in fields} | {'penalized_delay_sum':fsum(r['penalized_delays'])} for r in kept]
    updates_path=path.parent.parent/'updates/T.base.0.jsonl'
    gradient_steps=[json.loads(line)['period'] for line in updates_path.read_text(encoding='utf-8').splitlines()]
    evidence['keep_training_trace']=dict(path=path.as_posix(), sha256=sha(path), rows=trace,
        T_gradient_periods=[p for p in gradient_steps if 75<=p<=92],
        new_T_updates=training['new_T_updates'], full_DS_state_frozen=training['full_DS_state_frozen'])
    evidence['relative_penalty_weight_difference_pct']=100*(evidence['seeds'][20261117]['relative_penalty_weight'] /
                                                           evidence['seeds'][20261113]['relative_penalty_weight']-1)
    pair=next(p for p in evidence['comparisons'] if p['seed']==20261113 and p['scene']==2)
    for suffix, expected in [('2h',(167,359.762,14.041,0)), ('last',(8,355.802,14.101,0))]:
        actual=pair['evaluations'][f'multi.{suffix}']['metrics']
        assert (actual['changes'],round(actual['task_e2e']*1000,3),round(actual['total'],3),actual['censored'])==expected
    write(RESULTS/'historical.audit.json',evidence)


def smoke(run_id):
    from comparison.scenarios import environment as env
    from comparison.scenarios.jobs import execute
    from comparison.scenarios.learning import Runner, calibrate_timing_smoke, load, m, save
    from unittest.mock import patch
    import torch

    torch.set_num_threads(1)
    env.ROOT=RESULTS/f'smoke.{run_id}'
    env.ROOT.mkdir(parents=True)
    write(env.ROOT/'budget.json',dict(attempted=0, completed=0))
    old=read(HISTORICAL/'protocol.json')
    protocol=dict(candidate=old['candidate'],execution_identity=old['DS_execution_identity'],physical_limit=26,
                  source_commit=head(),original_exp116=ORIGINAL)
    write(env.ROOT/'protocol.json',protocol)
    def plan(name,scheme,jobs,checkpoint=None):
        path=env.ROOT/f'{name}.manifest.json'
        task=dict(id=name,scheme=scheme,mode='independent_training',seed=SEEDS[0],scenario='S1',level=1.,jobs=jobs)
        if checkpoint is not None:
            task.update(mode='fixed_model_generalization',checkpoint=checkpoint.as_posix())
        write(path,task)
        return path

    t_job=dict(name='T.rejected',kind='T',case=env.case('train',2,168))
    try:
        execute(protocol,plan('unsealed','deterministic',[t_job]))
    except ValueError as error:
        assert 'requires sealed C0/P0' in str(error)
        rejection=str(error)
    else:
        raise AssertionError('T placeholder passed the entry point')
    assert read(env.ROOT/'budget.json')==dict(attempted=0,completed=0)
    assert not (env.ROOT/'jobs/unsealed/transaction.json').exists()

    ds=dict(name='DS',kind='DS',case=env.case('train',0,8))
    eval_job=dict(name='frozen',kind='evaluation',case=env.case('verification',4,8))
    # Limit the actual T rollout to two steps, enough to reach its first replay write.
    continuous=Runner.continuous
    def bounded(self,L,cs,name,**kwargs):
        result=continuous(self,L,cs,name,stop_after=2,**kwargs)
        if name=='T.prefix':
            assert result['counts']['T_replay']==1 and result['counts']['T']==0
            return result | {'paused':True}
        return result

    t_job=dict(name='T.prefix',kind='T',case=env.case('train',1,168),calibration_job='DS')
    with patch.object(Runner,'continuous',bounded):
        execute(protocol,plan('calibrated','deterministic',[ds,t_job]))
    source=env.ROOT/'jobs/calibrated'
    identity=env.fp(protocol)
    L,_=load(source/'models/last.pt',identity)
    calibrate_timing_smoke(L,source/'episodes/DS.json',identity)
    before=m.digest(L.state())
    checkpoint=env.ROOT/'deterministic.sealed.pt'
    save(L,checkpoint,identity)
    timing=L.t.__class__.act
    calls=[]
    def observe(agent,obs,epsilon):
        decision=timing(agent,obs,epsilon)
        calls.append(decision[0])
        return decision
    with patch.object(L.t.__class__,'act',observe):
        execute(protocol,plan('deterministic','deterministic',[eval_job],checkpoint))
        execute(protocol,plan('periodic','periodic',[eval_job]))
    timed=read(env.ROOT/'jobs/deterministic/episodes/frozen.json')
    evaluated,_=load(env.ROOT/'jobs/deterministic/models/last.pt',identity)
    fixed=read(env.ROOT/'jobs/periodic/compact/frozen.json')
    assert calls==[r['t_action'] for r in timed['rows'] if r['t_called']]
    assert len(calls)==timed['timing_decisions']['calls']==7
    assert timed['before']==timed['after'] and m.digest(evaluated.state())==before
    assert fixed['before']==fixed['after'] and 'timing_decisions' not in fixed
    assert fixed['metrics']['redeploy']==7 and timed['external_step_hashes']==fixed['external_step_hashes']
    assert timed['timing_decisions']['matrix_changes']==timed['metrics']['changes']
    assert read(env.ROOT/'budget.json')==dict(attempted=26,completed=26)
    write(env.ROOT/'verification.json',dict(source_commit=head(),rejection=rejection,unsealed_GS=0,
        calibrated=read(source/'updates/T.prefix.scales.json'),calibrated_T_replay=1,
        T_gradient_updates=0, timing=timed['timing_decisions'], actual_act_calls=calls,
        fixed_commands=fixed['metrics']['redeploy'],fixed_changes=fixed['metrics']['changes'],
        model_parameters_unchanged=True,timing_learning_state_sha256=before,
        paired_request_steps=len(fixed['external_step_hashes']),budget=read(env.ROOT/'budget.json')))


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('audit','smoke'))
    parser.add_argument('--run-id',default='1',choices=tuple(map(str,range(1,10))))
    args=parser.parse_args()
    audit() if args.mode=='audit' else smoke(args.run_id)
