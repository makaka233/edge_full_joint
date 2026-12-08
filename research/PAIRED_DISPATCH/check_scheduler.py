"""Check certified returns against independent, fully settled native forced-action executions."""
import argparse
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import ExternalCollection
from research.PAIRED_DISPATCH.scheduler import install, REFERENCE_COHORT_SIZE
from scripts import exp088_run as physics
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def new_learner(prefix):
    l=native.Learners(prefix['seed'],scales=prefix['scales'])
    l.restore(prefix['state'])
    return l


def execute(learner, periods, capture=False, intervention=None):
    case=make_case(20261113,'T',0,h=168)
    env=native.world(case,native.read('runs/results/EXP112/protocol.json')['candidate'])
    model=(replace(learner.cfg,freeze_ds=False),learner.d,learner.s,learner.gate)
    sim,ctx,previous=None,physics.context(),None
    collected=0
    windows,audits,requests=[],[],[]
    fired=[]
    with ExitStack() as stack:
        if intervention is not None:
            s=learner.s
            select=s.scheduler
            adapter=s.observe_dispatch
            where=[]
            def observe(sim,r,obs,mask):
                where[:]=[r.id,r.index,sim.now]
                return adapter(sim,r,obs,mask)
            def override(rng,epsilon=0):
                baseline=select(rng,epsilon)
                def act(obs,mask):
                    a=baseline(obs,mask)
                    if where==[intervention[k] for k in ('request','stage','event_time')]:
                        assert a==intervention['reference'] and mask[intervention['alternative']]
                        assert hashlib.sha256(obs.tobytes()+mask.tobytes()).hexdigest()==intervention['matched_features_sha256']
                        fired.append(tuple(where))
                        return intervention['alternative']
                    return a
                return act
            stack.enter_context(patch.object(s,'observe_dispatch',observe))
            stack.enter_context(patch.object(s,'scheduler',override))
        for period in range(1,periods+1):
            opening=physics.observation(env,sim,ctx,period,case,model)
            facts=ExternalCollection(64+period,168,ctx['previous'],collected)
            manager=learner.s.capture(sim,case['id'],period) if capture else nullcontext()
            with manager as audit:
                sim,row,cohort=physics.step(env,sim,ctx,period,case,model,opening,period==1,
                                            external_collection=facts)
            if audit:
                audits.append(audit)
            collected+=len(sim.transitions)
            sim.transitions.clear()
            if previous:
                physics.settle(env,*previous)
                windows.append(previous[0])
            previous=row,cohort
        requests=[(r.id,r.arrival.time,r.index,r.finish) for r in sim.requests]
    assert len(fired)==int(intervention is not None)
    return windows,requests,collected,audits


def run(prefix_path,root):
    prepare()
    configure(root)
    prefix=torch.load(prefix_path,weights_only=False,map_location='cpu')
    # This fixture hashes every newly collected native dispatch. The old stage FIFO
    # is never sampled by the warmed outcome-ranker or by the paired loss.
    prefix['state']['sreplay']={'position':0,'columns':{}}
    first=new_learner(prefix)
    protected=first.hashes()
    scheduler=install(first)
    assert first.hashes()==protected
    factual,requests,fifo,audits=execute(first,13,capture=True)
    baseline,r2,n2,_=execute(new_learner(prefix),13)
    assert requests==r2 and fifo==n2
    assert all(a['reward_raw']==b['reward_raw'] for a,b in zip(factual,baseline,strict=True))
    certified=[a for a in audits if a['certified']]
    assert len(certified)>=8 and scheduler.probes==12
    assert any(a['active_at_fork'] for a in certified)
    assert len({a['native_to_total_seconds'] for a in certified})==1
    assert any(abs(a['other_requests_raw_reward_delta'])>1e-12 for a in certified)
    eligible=[a for a in certified if a['period']<=10]
    # Both choices depend solely on the training fixture, to exercise distinct observed effects.
    positive=max(eligible,key=lambda a:a['alt_minus_reference_raw_reward'])
    negative=min((a for a in eligible if a['pair_id']!=positive['pair_id']),
                 key=lambda a:a['alt_minus_reference_raw_reward'])
    targets=[positive,negative]
    comparisons=[]
    for event in targets:
        physical,_,_,_=execute(new_learner(prefix),event['period']+2,intervention=event)
        delta=sum(p['reward_raw']-q['reward_raw'] for p,q in zip(physical,baseline))
        predicted=event['alt_minus_reference_raw_reward']
        assert np.isclose(delta,predicted,rtol=1e-9,atol=1e-10),(delta,predicted)
        comparisons.append(dict(period=event['period'],certified_raw_delta=predicted,
                                independent_native_raw_delta=delta,absolute_error=abs(delta-predicted)))
    state=deepcopy(scheduler.state_dict())
    changed=install(new_learner(prefix))
    changed.load_state_dict(deepcopy(state))
    # Keep all short-cohort data and sampled identities fixed. Reverse only the measured true advantage.
    for _,(_,targets) in changed.pairs:
        targets[:]*=-1
    drift_before=[p.detach().clone() for p in scheduler.online.parameters()]
    step=scheduler.update_from_interventions()
    changed.update_from_interventions()
    param_difference=sum((a-b).detach().square().sum() for a,b in
                         zip(scheduler.online.parameters(),changed.online.parameters())).sqrt().item()
    drift=sum((a-b).detach().square().sum() for a,b in zip(scheduler.online.parameters(),drift_before)).sqrt().item()
    assert param_difference>0 and drift>0 and step['paired_samples']>0
    eval_learner=new_learner(prefix)
    install(eval_learner).load_state_dict(scheduler.state_dict(include_history=False))
    assert eval_learner.hashes()==first.hashes()
    summary=dict(seed=prefix['seed'],generation='native64',physical_windows=13,pairs=certified,
                 original_stage_fifo_admissions=fifo,unchanged_factual_trajectory=True,
                 checked_requests=len(requests),certificate_checks=comparisons,
                 original_reward_conversion_reference=REFERENCE_COHORT_SIZE,
                 optimizer=step,reversed_pair_label_parameter_difference=param_difference,parameter_drift=drift,
                 restore_inference_equal=True,admitted=scheduler.pairs_measured,draws=scheduler.pair_draws,
                 unique_pairs_in_loss=len(scheduler.used_pairs))
    root.mkdir(parents=True,exist_ok=True)
    (root/'mechanism.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='pairs'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    run(a.prefix.resolve(),a.output.resolve())
