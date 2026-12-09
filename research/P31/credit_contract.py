"""Deterministic check of P30 D-credit when T rejects a candidate.

This is a code-behavior audit, not a proof that conditional masking is an
unbiased joint-policy gradient when T's choice depends on D's proposal.
"""
import json
import torch
from research.FRAMEWORK_CONTINUITY.joint_credit_clock import DeadlineUpdate

def rollout(mask_unexecuted: bool):
    models = {n:torch.nn.Linear(1,1,bias=False) for n in ('D','S','T')}
    up=DeadlineUpdate(models)
    score={k:[torch.ones_like(p) for p in m.parameters()] for k,m in models.items()}
    actions=(1,0,0,1,0,0)
    d_markers=(1.,7.,-3.,2.,5.,-9.)
    records=[]
    for idx,(action,mark) in enumerate(zip(actions,d_markers),start=1):
        actual_d=[mark*p for p in score['D']]
        provided_d=actual_d if (action or not mask_unexecuted) else None
        up.record(idx,provided_d,None,score['S'],action)
        d_trace=float(up.trace['D'][0].item())
        up.apply_reward({'period':idx,'score_deadline':idx,'reward_raw':-3.+.03*idx,'holding_cost':.01,'switch_cost':.001*action}, idx)
        records.append({'period':idx,'accepted':bool(action),'proposed_score_marker':mark,'d_trace_after_record':d_trace,'d_pending_after_reward':float(up.pending['D'][0].item())})
    return records

if __name__=='__main__':
    old,masked=rollout(False),rollout(True)
    assert abs(old[1]['d_trace_after_record']-7.9)<1e-6
    assert abs(masked[1]['d_trace_after_record']-0.9)<1e-6
    assert abs(masked[2]['d_trace_after_record']-0.81)<1e-6
    assert abs(old[-1]['d_pending_after_reward']-masked[-1]['d_pending_after_reward'])>1
    print(json.dumps({'original':old,'gated_diagnostic':masked,'note':'gated is only an audit estimator, not necessarily unbiased when T sees D proposal'},indent=2))
