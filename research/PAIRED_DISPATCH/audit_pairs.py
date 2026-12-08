"""Reconcile physical dispatch certificates, their optimizer coverage and sampled action support."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .scheduler import PROTOCOL, REFERENCE_COHORT_SIZE


def quantify(records):
    measured=[r for r in records if 'alternative' in r]
    beneficial=[r for r in records if r.get('alt_minus_reference_raw_reward',0.)>1e-10]
    rewards=[r['alt_minus_reference_raw_reward'] for r in records if r['certified']]
    return dict(rows=len(records), alternative_improved_raw=len(beneficial),
                reward_mean=float(np.mean(rewards)) if rewards else None,
                reward_quantiles_10_50_90=np.quantile(rewards,[.1,.5,.9]).tolist() if rewards else [],
                other_requests_changed_raw=sum(abs(r.get('other_requests_raw_reward_delta',0.))>1e-10 for r in records),
                other_requests_reverse_focal_sign=sum(r['focal_raw_reward_delta']*r['alt_minus_reference_raw_reward']<0
                    for r in records if r['certified'] and abs(r['focal_raw_reward_delta'])>1e-10
                    and abs(r['alt_minus_reference_raw_reward'])>1e-10),
                max_affected_requests=max((r.get('affected_requests',0) for r in records),default=0),
                nonempty_forks=sum(r.get('active_at_fork',0)>0 for r in records),
                fork_active_mean=float(np.mean([r['active_at_fork'] for r in records])) if records else None,
                fork_active_max=max((r['active_at_fork'] for r in records),default=None),
                legal_alternative_slots=sum(r['legal_actions']-1 for r in measured),
                legal_action_coverage_fraction=(len(measured)/sum(r['legal_actions']-1 for r in measured)) if measured else None,
                focal_offset_seconds_quantiles=np.quantile([r['event_time']-(r['period']-1)*24. for r in measured],
                                                           [0.,.5,1.]).tolist() if measured else [],
                runner_up_selected=sum(r['alternative_rank']==2 for r in measured),
                choices=dict(Counter(r['choice'] for r in measured)),
                distinct_alternative_hosts=len({r['alternative'] for r in measured}),
                extra_physical_seconds=sum(r.get('physical_extra_seconds',0.) for r in records),
                extra_branch_dispatches=sum(r.get('branch_dispatches',0) for r in records))


def audit(seed_dir, gs):
    snapshot=torch.load(seed_dir/'snapshots'/f'{gs}.pt',weights_only=False,map_location='cpu')
    assert snapshot['kind']=='paired_dispatch_policy' and snapshot['checkpoint_gs']==gs
    state=snapshot['state']['s']
    assert state['paired_dispatch']==PROTOCOL
    all_rows=[json.loads(line) for line in (seed_dir/'dispatch_pairs.jsonl').read_text().splitlines()]
    rows=[r for r in all_rows if r['training_gs']<=gs]
    attempted=[r for r in rows if 'active_at_fork' in r]
    certified=[r for r in attempted if r['certified']]
    assert len(attempted)==state['probes']
    assert [r['pair_id'] for r in certified]==list(range(1,state['pairs_measured']+1))
    used=set(state['used_pairs'])
    reached=[r for r in certified if r['pair_id'] in used]
    assert len(reached)==len(used)
    assert all(2<=r['alternative_rank']<=r['legal_actions'] and r['reference']!=r['alternative'] for r in certified)
    assert len({r['native_to_total_seconds'] for r in certified})<=1
    for r in certified:
        assert abs(r['alt_minus_reference_raw_reward']-(r['focal_raw_reward_delta']+r['other_requests_raw_reward_delta']))<=1e-12
        assert abs(r['observed_gap_seconds']+r['native_to_total_seconds']*r['alt_minus_reference_raw_reward'])<=1e-10
    missed=[r for r in attempted if not r['certified']]
    return dict(seed=snapshot['seed'],gs=gs,raw_effect_threshold=1e-10,reference_cohort=REFERENCE_COHORT_SIZE,
                native_S_optimizers_total=state['updates'],mixed_steps=state['pair_updates'],
                pair_draws=state['pair_draws'],unique_pairs_in_loss=len(used),attempted=quantify(attempted),
                certified=quantify(certified),actually_in_loss=quantify(reached),unresolved=quantify(missed),
                no_probe_reasons=dict(Counter(r.get('reason') for r in rows if not r['certified'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[20261113,20261117])
    parser.add_argument('--gs',type=int,nargs='+',default=[96,176,368,704])
    a=parser.parse_args()
    out=[audit(a.root/'candidate'/str(seed),gs) for seed in a.seeds for gs in a.gs]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print([(r['seed'],r['gs'],r['attempted']['rows'],r['certified']['rows'],r['unique_pairs_in_loss']) for r in out])
