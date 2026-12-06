"""Reconstruct the sealed EXP129 prefix and perform one fork intervention."""
import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import shutil
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import adaptive_training as at, joint_timing as jt, matched_service as ms
from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_storage import append, run_lock
from edge_joint.placement_state import execution_feedback
from scripts import exp043_run, exp088_run as timing, exp106_physics as snapshots
from scripts import exp128_run as core, exp129_run as previous


ROOT=Path('runs/results/EXP130')
OLD=Path('runs/results/EXP129/registered')
OLD_EXECUTION='d28f61dcdad36e71c5ebed81fc257ddd21fb643b'
OLD_REVIEW='3a8823236e0d3e00393b068465878ff48d66dc2b'
PROTOCOL=Path('research/EXP130/PROTOCOL.md')
FORK=19
END=22
MODELS=('A','B')
SCORE_FIELDS=('requests','completed','censored','drops','e2e_completed','e2e_penalized','p95','p99',
              'delay_cost','reward_raw','score_deadline','completed_delays','penalized_delays')
PHYS_FIELDS=('period','start','end','old_matrix','active_matrix','action','status','t_action','t_q','t_eps',
             't_explored','candidate_matrix','candidate_executed','actual_deployment_change',
             'trace_sha256','exogenous_sha256','events','s_decisions','s_dispatch_counts','s_policy_version',
             'policy_versions','cpu','wired','wireless','conservation_error','capacity_error','feedback_demand',
             'dispatch_counts_by_stage_node','dispatch_CPU_work','switch_cost','holding_cost','backlog_in',
             'backlog_out','dispatched_in','regime','decoder_key','arrival_key','demand_audit','lifecycle_boundary')


def lines(path):
    return [json.loads(v) for v in path.read_text('utf-8').splitlines()]


def recorded(model):
    folder=OLD/f'eval_{model}'
    raw=lines(folder/'raw.jsonl')
    detail=lines(folder/'request_scores.jsonl')
    assert len(raw)==len(detail)==32
    return {r['pilot_GS']:{**r,**d} for r,d in zip(raw,detail,strict=True)}


def protect():
    files=previous.protection()
    archived=core.read(OLD/'report.json')
    assert archived['preflight']['plan']['source_commit']==OLD_EXECUTION
    for name in ('protocol.json','preflight.json','results.json','report.json','protected_sha256.json'):
        path=OLD/name
        files[path.as_posix()]=core.sha(path)
    for model in MODELS:
        for folder in (model,f'eval_{model}'):
            result=archived['arms'][folder]
            expected=dict(result['raw_sha256'],**result['result']['checkpoint_sha256'])
            if result['result']['resume_sha256'] is not None:
                expected['resume.g16.pkl']=result['result']['resume_sha256']
            for name,sha in expected.items():
                path=OLD/folder/name
                if core.sha(path)!=sha:
                    raise ValueError(f'EXP129 archived artifact mismatch: {path}')
                files[path.as_posix()]=sha
        eval_dir=OLD/f'eval_{model}'
        for dirname in ('plans','plan_identities'):
            found=sorted((eval_dir/dirname).glob('*.json'))
            assert len(found)==1
            files[found[0].as_posix()]=core.sha(found[0])
    for path in (Path('research/EXP129/AI_RESEARCH_REVIEW.md'),Path('research/EXP129/evidence/report.json')):
        files[path.as_posix()]=core.sha(path)
    return files


def plan():
    import subprocess
    registered=core.read(OLD/'protocol.json')
    results=core.read(OLD/'results.json')
    assert registered['source_commit']==OLD_EXECUTION
    assert all(results[f'eval_{m}']['frozen_state_unchanged'] for m in MODELS)
    assert all(results[m]['final']==results[f'eval_{m}']['initial'] for m in MODELS)
    return dict(experiment='EXP130',formal_baseline='5dabc081f7ed7a7a67bce2bf984e6b87430451fc',
        old_execution=OLD_EXECUTION,old_review=OLD_REVIEW,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol_sha256=core.sha(PROTOCOL),runner_sha256=core.sha(Path(__file__)),
        case=registered['independent'],candidate=registered['candidate'],train_seed=registered['train_seed'],
        configuration_seed=registered['configuration_seed'],model_sha256={m:results[m]['checkpoint_sha256']['last.pt'] for m in MODELS},
        expected_hashes={m:results[m]['final'] for m in MODELS},physical_limit=52,lp_mip_seconds=10,
        max_seconds_per_GS=30,fork=FORK,horizon=END,original_timing_horizon=32,threads=1)


def preflight(spec):
    inventory={m:sorted(str(p) for p in (OLD/f'eval_{m}').rglob('*.pkl')) for m in MODELS}
    if any(inventory.values()):
        raise ValueError('Frozen snapshot inventory changed; inspect before replay')
    speed={m:dict(prefix=sum(r['pilot_seconds'] for p,r in recorded(m).items() if p<FORK)/(FORK-1),
                  window=sum(r['pilot_seconds'] for p,r in recorded(m).items() if FORK<=p<=END)/(END-FORK+1)) for m in MODELS}
    estimate=math.ceil(sum((FORK-1)*z['prefix']+2*(END-FORK+1)*z['window'] for z in speed.values())+42)
    return dict(plan=spec,found_evaluation_snapshots=inventory,training_snapshots_eligible=False,
        prior_same_machine_seconds_per_GS=speed,physical_GS=52,estimated_wall_seconds=estimate,
        estimated_end=(datetime.now(core.SHANGHAI)+timedelta(seconds=estimate)).isoformat())


class Budget:
    def __init__(self, folder, spec):
        self.path=folder/'attempts.jsonl'
        self.spec=spec
        self.attempts=set()

    def start(self,model,arm,gs):
        trial=(model,arm,gs)
        within=(1<=gs<FORK) if arm=='prefix' else arm in ('KEEP','REDEPLOY') and FORK<=gs<=END
        if trial in self.attempts or len(self.attempts)>=self.spec['physical_limit'] or not within:
            raise RuntimeError('Physical budget violation')
        self.attempts.add(trial)
        append(self.path,[dict(model=model,arm=arm,gs=gs,status='started',tail_seconds=8 if gs==END else 0)])
        return time.perf_counter()

    def finish(self,model,arm,row,clock):
        elapsed=time.perf_counter()-clock
        error=exp043_run.verify_work([row])
        if row['conservation_error']>1e-6 or row['capacity_error']>1e-8 or elapsed>self.spec['max_seconds_per_GS']:
            raise RuntimeError('Physical conservation, capacity or wall-clock check failed')
        append(self.path,[dict(model=model,arm=arm,gs=row['period'],status='completed',
            seconds=elapsed,per_resource_error=error,events=row['events'])])
        row.update(fork_wall_seconds=elapsed,per_resource_error=error)


def exact(row, source, fields):
    mismatches=[k for k in fields if row[k]!=source[k]]
    if mismatches:
        raise ValueError(f'EXP129 mismatch GS{row["period"]}: {mismatches}')


def legal(matrix, env):
    if (matrix.shape!=(28,32) or not np.isin(matrix,[0,1]).all() or not matrix.any(1).all()
            or np.any(matrix.T@env.spec>env.capacity+1e-8)):
        raise ValueError('Illegal frozen candidate')


def models_and_world(model, spec, folder):
    source=OLD/model/'last.pt'
    if core.sha(source)!=spec['model_sha256'][model]:
        raise ValueError('Unexpected frozen checkpoint SHA')
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    if checkpoint['source']!=OLD_EXECUTION or checkpoint['pilot_GS']!=64:
        raise ValueError('Unexpected checkpoint training identity')
    learner=ms.Learners(spec['train_seed'],arm='multi',execution_feedback=True,
                        configuration_seed=spec['configuration_seed'])
    learner.restore(checkpoint['model'])
    if learner.hashes()!=spec['expected_hashes'][model]:
        raise ValueError('Frozen parameter mismatch')
    eval_source=OLD/f'eval_{model}'
    ms.ROOT=folder
    for dirname in ('plans','plan_identities'):
        (folder/dirname).mkdir()
        file,=list((eval_source/dirname).glob('*.json'))
        shutil.copyfile(file,folder/dirname/file.name)
    env=ms._world(spec['case'],spec['candidate'])
    return learner,env


@torch.no_grad()
def prepare(e,sim,l,ctx,p,previous_row,case):
    demand=e.w.node_demand()
    if sim is not None:
        e.old=sim.deployment.copy()
        sim.refresh_pressure()
    features=execution_feedback(e,previous_row,demand,l.s.version)
    mean=l.d.mean_from_features(l.d.features(e),features)
    candidate=at.decode_placement(l.cfg,e,mean.numpy(),case['decoder']).matrix
    legal(candidate,e)
    if sim is None:
        action,q=1,None
    else:
        obs,_=timing.observation_for_candidate(e,sim,ctx,p,l.d,candidate,demand)
        action,q,explored=l.t.act([*obs,(33-p)/167],0.)
        assert not explored
    return dict(demand=demand,candidate=candidate,action=action,q=q,mean=mean.tolist())


def record_fields(row, counts, e, learner, prepared, action, source_greedy):
    versions=dict(D=learner.d_updates,S=learner.s.version,T=learner.t.updates)
    core.row_stats(row,counts,prepared['demand'],e,row['period'],'EXP130',versions)
    active=np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']),dtype=np.uint8)).reshape(28,32)>0
    if np.any(counts[~active]):
        raise ValueError('Original S selected a node outside the physical deployment')
    proposed=prepared.get('candidate')
    if action and proposed is None:
        raise ValueError('No registered candidate to install')
    hex_candidate=at.matrix_hex(proposed) if proposed is not None else None
    desired=hex_candidate if action else row['old_matrix']
    if desired!=row['active_matrix']:
        raise ValueError('Physical deployment differs from assigned action')
    row.update(t_action=action if row['period']>1 else None,t_q=prepared.get('q'),t_eps=0.,t_explored=False,
        original_t_greedy=source_greedy,candidate_matrix=hex_candidate,candidate_executed=bool(action),
        actual_deployment_change=row['active_matrix']!=row['old_matrix'])
    return row


def ensure_frozen(learner, initial_digest, initial_actions):
    actions=learner.s.actions
    try:
        learner.s.actions=initial_actions
        if ms.digest(learner.state())!=initial_digest:
            raise AssertionError('Frozen learning state changed')
    finally:
        learner.s.actions=actions


def prefix(model, folder, spec, budget, reference):
    l,e=models_and_world(model,spec,folder)
    initial_digest=ms.digest(l.state())
    initial_actions=l.s.actions
    sim=None
    ctx=timing.context()
    previous_row=None
    previous_cohort=None
    case=spec['case']
    for p in range(1,FORK):
        clock=budget.start(model,'prefix',p)
        z=prepare(e,sim,l,ctx,p,previous_row,case)
        if (None if p==1 else z['action'])!=reference[p]['t_action']:
            raise ValueError(f'Historic T action differs at GS{p}')
        action=z['action']
        sim,row,cohort,counts=core.physical_window(e,sim,l,case,p,END,z['candidate'] if action else None,p,
            online=False,recorded=0,previous=ctx['previous'])
        record_fields(row,counts,e,l,z,action,action if p>1 else None)
        budget.finish(model,'prefix',row,clock)
        exact(row,reference[p],PHYS_FIELDS)
        if row['actual_deployment_change']:
            ctx.update(anchor=z['demand'].copy(),changed=p)
        if action:ctx['executed']=p
        ctx['previous']=z['demand'].copy()
        if previous_row is not None:
            timing.settle(e,previous_row,previous_cohort)
            exact(previous_row,reference[p-1],SCORE_FIELDS)
            append(folder/'prefix_scored.jsonl',[previous_row])
        previous_row,previous_cohort=row,cohort
    opening=prepare(e,sim,l,ctx,FORK,previous_row,case)
    core.write(folder/'prefix_GS18_opening.json',previous_row)
    old=sim.deployment.copy()
    candidate=opening['candidate']
    assert sim.now==432. and e.w.t==432. and opening['action']==0
    if (at.matrix_hex(old)!=reference[FORK]['old_matrix']
            or at.matrix_hex(candidate)!=reference[FORK]['candidate_matrix']
            or opening['q']!=reference[FORK]['t_q']
            or opening['demand'].tolist()!=reference[FORK]['feedback_demand']):
        raise ValueError('Opening policy, deployment or demand differs from EXP129')
    if np.array_equal(old,candidate):
        raise ValueError('No intervention: archived candidate has no bit difference')
    ensure_frozen(l,initial_digest,initial_actions)
    changed=old!=candidate
    active=[q.id for q in sim.requests if q.finish is None]
    attrs=dict(current=at.matrix_hex(old),candidate=at.matrix_hex(candidate),changed_bits=int(changed.sum()),
        old_holding=sim.holding_cost(),candidate_holding=e.cost['holding_weight']*footprint(e,candidate),
        switching=switch_cost(e,old,candidate),old_stage12=np.flatnonzero(old[12]).tolist(),
        new_stage12=np.flatnonzero(candidate[12]).tolist(),t_greedy=opening['action'],t_q=opening['q'],
        opening_active=len(active),opening_requests=len(sim.requests),opening_event_heap=len(sim.heap),
        opening_CPU_jobs=sum(len(r.jobs) for r in sim.cpu),opening_wired_jobs=sum(len(r.jobs) for r in sim.wired),
        verified_execution_GS=list(range(1,19)),verified_scoring_GS=list(range(1,18)),
        observed_model_hashes=l.hashes(),
        decode_key=case['decoder'],score18_awaits_keep_branch=True,opening_time=sim.now)
    packet=dict(e=e,sim=sim,L=l,ctx=ctx,prepared=opening,next_period=FORK,previous_row=previous_row,
                previous_cohort=previous_cohort,active_at_fork=active,initial_digest=initial_digest,
                initial_actions=initial_actions,opening_attrs=attrs)
    path=folder/'decision.g19.pkl'
    snapshots.save_state(path,packet,spec)
    attrs.update(fingerprint=packet['fingerprint'],snapshot_sha256=core.sha(path))
    core.write(folder/'opening.json',attrs)
    return attrs


def resource_tail(sim):
    return [(r.outstanding(),r.submitted,r.served) for r in sim.resources]


def branch(model,arm,folder,spec,budget,reference,opening):
    path=folder/'decision.g19.pkl'
    if core.sha(path)!=opening['snapshot_sha256']:
        raise ValueError('The physical fork file changed after sealing')
    packet=snapshots.load_state(path,spec)
    if packet['fingerprint']!=opening['fingerprint']:
        raise ValueError('Physical fork fingerprint differs')
    e,sim,l,ctx,z=(packet[k] for k in ('e','sim','L','ctx','prepared'))
    prev,previous_cohort=packet['previous_row'],packet['previous_cohort']
    current_at_fork=sim.deployment.copy()
    added=z['candidate'] & ~current_at_fork
    start_requests=len(sim.requests)
    tail={}
    original=jt.ExecutionFeedbackSimulator.run_until
    def timed(s,end):
        if end!=END*24+e.tail:
            return original(s,end)
        start=time.perf_counter()
        tail.update(start=s.now,end=end,events_before=s.events,dispatch_before=s.dispatch_counts.copy(),
                    resource_before=resource_tail(s))
        original(s,end)
        tail['wall_seconds']=time.perf_counter()-start
    rows=[]
    downstream_cohorts={}
    for p in range(FORK,END+1):
        info=z if p==FORK else dict(demand=e.w.node_demand())
        action=int(p==FORK and arm=='REDEPLOY')
        start=budget.start(model,arm,p)
        with patch.object(jt.ExecutionFeedbackSimulator,'run_until',timed):
            sim,row,cohort,counts=core.physical_window(e,sim,l,spec['case'],p,END,
                z['candidate'] if action else None,p,online=False,recorded=0,previous=ctx['previous'])
        record_fields(row,counts,e,l,info,action,z['action'] if p==FORK else None)
        budget.finish(model,arm,row,start)
        if row['switch_cost']!=(opening['switching'] if action else 0.):
            raise ValueError('Unexpected switching fee')
        intended_holding=opening['candidate_holding'] if arm=='REDEPLOY' else opening['old_holding']
        if row['holding_cost']!=intended_holding:
            raise ValueError('Unexpected holding fee')
        row.update(dispatch_to_added=int(counts[added].sum()),stage12_dispatch=counts[12].tolist())
        timing.settle(e,prev,previous_cohort)
        prev['severe_reward']=prev['reward_raw']<=-20.
        if p==FORK:
            if arm=='KEEP':
                exact(prev,reference[FORK-1],SCORE_FIELDS)
            core.write(folder/f'{arm}.pre_fork_GS18.json',prev)
        else:
            if arm=='KEEP':
                exact(prev,reference[p-1],SCORE_FIELDS)
            append(folder/f'{arm}.raw.jsonl',[prev])
        if arm=='KEEP':
            # From GS20 only the assigned held action is audited; no new D decode.
            fields=PHYS_FIELDS if p==FORK else tuple(k for k in PHYS_FIELDS
                if k not in ('candidate_matrix','t_q') and not (p==END and k=='lifecycle_boundary'))
            exact(row,reference[p],fields)
        if row['actual_deployment_change']:
            ctx.update(anchor=info['demand'].copy(),changed=p)
        if action:ctx['executed']=p
        ctx['previous']=info['demand'].copy()
        prev,previous_cohort=row,cohort
        rows.append(row)
        downstream_cohorts[p]=cohort
    timing.settle(e,prev,previous_cohort)
    prev['severe_reward']=prev['reward_raw']<=-20.
    append(folder/f'{arm}.raw.jsonl',[prev])
    before=tail.pop('resource_before')
    tail_dispatch=sim.dispatch_counts-tail.pop('dispatch_before')
    tail_errors=[abs(a[0]+(b[1]-a[1])-(b[2]-a[2])-b[0]) for a,b in zip(before,resource_tail(sim),strict=True)]
    tail.update(events=sim.events-tail.pop('events_before'),dispatches=int(tail_dispatch.sum()),
                new_position_dispatches=int(tail_dispatch[added].sum()),stage12_dispatch=tail_dispatch[12].tolist(),
                max_conservation=max(tail_errors),new_arrivals=0,active_at_end=sim.active_requests)
    if max(tail_errors)>1e-6 or np.any(tail_dispatch[~sim.deployment]):
        raise AssertionError('Tail work or legality differs from original rules')
    def requests(queries,gs):
        deadline=gs*24+e.tail
        for r in queries:
            done=r.finish is not None and r.finish<=deadline
            yield dict(id=r.id,arrival=r.arrival.time,user=r.arrival.user,service=r.arrival.service,
                access=r.arrival.access,arrival_GS=gs,deadline=deadline,finish=r.finish,completed=done,
                penalized_E2E=r.finish-r.arrival.time if done else deadline-r.arrival.time+e.failure_penalty)
    carry_ids=set(packet['active_at_fork'])
    carried=[r for r in sim.requests[:start_requests] if r.id in carry_ids]
    ledger=[z for r in carried for z in requests([r],int(r.arrival.time//24)+1)]
    ledger.extend(z for p,q in downstream_cohorts.items() for z in requests(q,p))
    write_path=folder/f'{arm}.requests.jsonl'
    append(write_path,ledger)
    core.write(folder/f'{arm}.tail.json',tail)
    ensure_frozen(l,packet['initial_digest'],packet['initial_actions'])
    return dict(physical_GS=4,model_sha256=spec['model_sha256'][model],frozen_unchanged=True,
        restored_fingerprint=packet['fingerprint'],tail=tail,raw_sha256=core.sha(folder/f'{arm}.raw.jsonl'),
        request_sha256=core.sha(write_path),opening_active_requests=len(carried))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('preflight','run'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    spec=plan()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.command=='preflight':
        protect()
        result=preflight(spec)
        core.write(ROOT/'preflight.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='plan'}))
        return
    with run_lock(ROOT):
        assert core.read(ROOT/'preflight.json')['plan']==spec
        before=protect()
        root=ROOT/'registered'
        root.mkdir(exist_ok=False)
        core.write(root/'protocol.json',spec)
        budget=Budget(root,spec)
        results={}
        reference={m:recorded(m) for m in MODELS}
        top=('opening','none')
        clock=time.perf_counter()
        try:
            with previous.bounded_solvers(spec):
                for model in MODELS:
                    top=(model,'prefix')
                    folder=root/model
                    folder.mkdir()
                    results[model]=dict(opening=prefix(model,folder,spec,budget,reference[model]))
                for arm in ('KEEP','REDEPLOY'):
                    for model in MODELS:
                        top=(model,arm)
                        results[model][arm]=branch(model,arm,root/model,spec,budget,reference[model],results[model]['opening'])
                        print(model,arm,'completed',flush=True)
            assert len(budget.attempts)==52
        except Exception as error:
            core.write(root/'failure.json',dict(model=top[0],arm=top[1],error=str(error),trace=traceback.format_exc()))
            raise
        finally:
            core.write(root/'results.json',dict(models=results,attempted=len(budget.attempts),
                       elapsed=time.perf_counter()-clock))
            assert protect()==before
            core.write(root/'protected_sha256.json',before)


if __name__=='__main__':
    main()
