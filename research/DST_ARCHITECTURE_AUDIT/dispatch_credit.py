"""One-action physical interventions to compare request-level and system-level credit."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from edge_s.agent import resource_advantage
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import AUDIT_CASES, fixed_decisions
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import file_hash, load_policy, request_records, save
from scripts.prepare_joint_inputs import prepare

SLOTS = 3
# First qualifying decision in each time interval, specified exclusively by pre-action state.
STRATA = ((3., 9., 'legal'), (9., 15., 'busy'), (15., 22., 'disagreement'))


def physical_trial(learner, case, candidate, reference=None, intervention=None):
    current, recorded, stage_ms, openings = [], {}, {}, {}
    fired = []
    select_native = learner.s.scheduler

    class TrackingSimulator(physics.ForkableMeasuredSimulator):
        def ready(self, request, previous=None):
            current.append((self, request))
            try:
                return super().ready(request, previous)
            finally:
                current.pop()

        def finish_stage(self, request):
            if intervention is None or request.id == intervention['request']:
                stage_ms[request.id, request.index] = 1000.*(self.now-request.ready)
            return super().finish_stage(request)

    def audited_scheduler(rng, epsilon=0.):
        normal = select_native(rng, epsilon)
        def act(obs, mask):
            action = int(normal(obs, mask))
            sim, req = current[-1]
            if intervention is not None:
                if (req.id,req.index) != (intervention['request'],intervention['stage_index']):
                    return action
                if (action != intervention['native'] or abs(sim.now-intervention['time']) > 1e-10
                        or hashlib.sha256(np.asarray(obs).tobytes()).hexdigest() != intervention['obs_sha256']):
                    raise ValueError('The physical state before the single intervention diverged')
                alt = intervention['alternative']
                if not mask[alt] or fired:
                    raise ValueError('Invalid or repeated intervention')
                fired.append((req.id,req.index))
                return alt
            period, within = divmod(sim.now,24.)
            if period >= SLOTS or mask.sum() < 2:
                return action
            for low,high,name in STRATA:
                group = int(period),name
                if not low <= within < high or group in openings:
                    continue
                q = resource_advantage(torch.as_tensor(obs[None]), learner.s.config.latency_ref_seconds)[0].numpy()
                prior = int(np.argmax(np.where(mask,q,-np.inf)))
                other = np.flatnonzero(mask & (np.arange(len(mask)) != action))
                alt = int(other[np.argmax(q[other])])
                busy = bool(sim.cpu[action].jobs or sim.cpu[alt].jobs
                            or sim.inflight_cpu[action] > 1e-9 or sim.inflight_cpu[alt] > 1e-9)
                if (name=='disagreement' and prior==action) or (name=='busy' and not busy):
                    continue
                if (req.id,req.index) in recorded:
                    continue
                row=dict(period=int(period)+1,stratum=name,time=sim.now,request=int(req.id),
                         stage_index=int(req.index),service=int(req.arrival.service),native=action,
                         alternative=alt,prior_best=prior,busy=busy,active_requests=sim.active_requests,
                         legal_nodes=int(mask.sum()),obs_sha256=hashlib.sha256(np.asarray(obs).tobytes()).hexdigest())
                openings[group]=row
                recorded[req.id,req.index]=True
            return action
        return act

    decisions = fixed_decisions(reference,learner) if reference is not None else nullcontext()
    with decisions, patch.object(physics,'ForkableMeasuredSimulator',TrackingSimulator), \
            patch.object(learner.s,'scheduler',audited_scheduler):
        result = physical_evaluation(learner,case,candidate,periods=SLOTS,include_ledger=True)
    if intervention is not None and len(fired)!=1:
        raise ValueError('The intervention was not applied exactly once')
    matrix_keys=('period','action','active_matrix','candidate_matrix','holding_cost','switch_cost')
    trace=[{k:r[k] for k in matrix_keys} for r in result['rows']]
    if reference is not None and trace!=reference:
        raise ValueError('Deployment or fees changed between the two arms')
    ledger=list(request_records(result))
    identities=[(r['id'],r['user'],r['arrival'],r['service'],r['access'],r['period']) for r in ledger]
    if [row[0] for row in identities]!=list(range(len(ledger))):
        raise ValueError('Request IDs were not contiguous')
    delays=1000*np.array([r['penalized_e2e_seconds'] for r in ledger])
    m=result['metrics']
    if any(m[k] for k in ('censored','dropped','terminal')) or not np.isclose(delays.mean(),1000*m['task_penalized']):
        raise ValueError('Full request credit could not be reconstructed')
    return dict(openings=list(openings.values()), trace=trace,ids=identities,delays=delays,stage_ms=stage_ms,
                flows=result['external_step_hashes'],reward=m['reward'],fees=m['total'])


def run(args):
    prepare()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    native.ROOT=args.output/'private'
    native.install('multi')
    exp115_parallel.plan_guard=lambda seed:nullcontext()
    model,identity=load_policy(dict(kind='checkpoint',path=str(args.checkpoint),sha256=file_hash(args.checkpoint)))
    release_training_replay(model,identity)
    case=exp115_train.make_case(AUDIT_CASES[args.case][0],'test',AUDIT_CASES[args.case][1],h=168)
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    baseline=physical_trial(model,case,candidate)
    gamma=model.s.c.gamma_s
    design=dict(identity=identity,case=case,slots=SLOTS,gamma=gamma,openings=baseline['openings'],
                flows=baseline['flows'],factual_layouts=baseline['trace'],strata=STRATA,
                request_count=len(baseline['ids']),factual_reward=baseline['reward'],fees=baseline['fees'])
    save(args.output/'registration.json',design)
    rows=[]
    for opening in baseline['openings']:
        other=physical_trial(model,case,candidate,baseline['trace'],opening)
        if other['ids']!=baseline['ids'] or other['flows']!=baseline['flows']:
            raise ValueError('The external requests changed after intervention')
        req,stage=opening['request'],opening['stage_index']
        chain=[key for key in baseline['stage_ms'] if key[0]==req and key[1]>=stage]
        if not chain or any(key not in other['stage_ms'] for key in chain):
            raise ValueError('Incomplete request stage accounting')
        diff=other['delays']-baseline['delays']
        own=float(diff[req])
        total=float(np.sum(diff))
        private=sum((other['stage_ms'][key]-baseline['stage_ms'][key])*gamma**(key[1]-stage) for key in chain)
        rows.append(dict(**opening,stage_delta_ms=other['stage_ms'][req,stage]-baseline['stage_ms'][req,stage],
                         private_discounted_delta_ms=private,own_e2e_delta_ms=own,
                         others_sum_delta_ms=total-own,system_sum_delta_ms=total,
                         raw_reward_delta=other['reward']-baseline['reward'],
                         other_requests_changed=int((np.abs(diff)>1e-6).sum())-int(abs(own)>1e-6)))
    save(args.output/'outcomes.json',dict(seed=identity['seed'],case=args.case,matched=len(rows),
         requested=SLOTS*len(STRATA),exogenous_requests=len(baseline['ids']),outcomes=rows))
    print(identity['seed'],args.case,len(rows),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint',type=Path,required=True)
    cli.add_argument('--case',choices=AUDIT_CASES,required=True)
    cli.add_argument('--output',type=Path,required=True)
    run(cli.parse_args())
