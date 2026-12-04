"""Independent training-distribution samples; no evaluation-world argument."""
import numpy as np
from edge_joint import runtime as core
from comparison.scenarios.environment import WorldFactory


def training_cases(seed,budget):
    cases=[]
    key=lambda *a:core.stable_seed('static-SAA-training-v1',seed,*a)
    for index,mode in enumerate(budget['training_distribution_modes']):
        cases.append(dict(id=f'static.training.{seed}.{index}',seed=seed,index=index,part='offline_training_samples',
            split='train',slots=budget['distribution_periods'],population=key(index,'population'),scene=key(index,'scene'),
            decoder=key(index,'decoder'),traffic=key(index,'traffic'),
            lifecycle=dict(plan_seed=key(index,'plan'),mode=mode,offset=0)))
    return cases


def distribution(root,cases,candidate,factors):
    total=np.zeros((32,10));records=[]
    for case in cases:
        e=WorldFactory(root/case['id'],factors)(case,candidate);trace=[]
        for period in range(1,case['slots']+1):
            d=e.w.node_demand().copy();total+=d
            trace.append(dict(period=period,active_users=int(e.w.user_counts.sum()),rate=float(d.sum()),
                              demand=d.tolist(),regime=e.w.regime_id))
            if period<case['slots']:e.w.advance()  # demand only; no event simulator or requests
        records.append(dict(case=case,plan_identity=e.w.user_plan.identity,trace=trace))
    assert total.sum()>0
    return total/total.sum(),records
