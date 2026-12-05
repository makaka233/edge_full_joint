"""Frozen-model, posthoc state and horizon probes. No optimizer or physics.

The state comparisons below are descriptive diagnostics, not a new holdout
score or policy counterfactual. The model is fixed at preregistered C/20320111.
"""
import json
import numpy as np
import torch
from edge_joint.causal_value import CausalRewardHistory
from scripts.exp125r2_value_replay import (ROOT,HISTORY,JOBS,ARMS,make_learner,
    rows_from,transition,prediction,factual_returns,write,write_jsonl,sha)


def moments(values):
    a=np.asarray(values,float)
    return dict(count=len(a),mean=float(a.mean()),std=float(a.std()),min=float(a.min()),max=float(a.max()))


def correlation(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if len(a)<2 or a.std()<1e-12 or b.std()<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])


def main():
    torch.set_num_threads(1);all_summary={}
    # Matching both H and the baseline/history conditions prevents a varying
    # causal mean alone from masquerading as physical-state sensitivity.
    reference=CausalRewardHistory();common_context={}
    for raw in rows_from(HISTORY/'train.C.20320111.jsonl.gz'):
        t=transition(raw);common_context[169-t['period']]=reference.contextualize(t['state'])['value_context']
        reference.observe_reward(t['rho'],t['world'],t['period'])
        if t['terminal']:break
    for arm in ARMS:
        checkpoint=ROOT/f'{arm}.train.C.20320111'/'critic.last.pt'
        learner=make_learner(arm);learner.restore(torch.load(checkpoint,map_location='cpu',weights_only=False))
        original_updates=learner.updates;records=[];probes=[]
        # Fixed actual-period panel; no state is selected by forecast error.
        selected_periods=(1,40,80,128,160,168)
        for job in JOBS:
            source=HISTORY/f'{job}.jsonl.gz';learner.reset_prediction_history();past=[];current=[]
            for raw in rows_from(source):
                t=transition(raw);t['state']=learner.contextualize(t['state'])
                row=prediction(learner,t,past);row.update(job=job,rho=t['rho'])
                matched=dict(t['state']);matched['value_context']=common_context[row['remaining']]
                with torch.no_grad():matched_v,matched_q=learner.online(matched,t['candidate'])
                row.update(matched_history_network_V=float(matched_v),matched_history_network_Q=matched_q.tolist(),
                    matched_history_mean=common_context[row['remaining']]['history_mean'])
                current.append(row)
                if t['period'] in selected_periods:
                    for h in (168,84,32,8,1,0):
                        # Only a synthetic input sensitivity test: physical fields,
                        # candidate, parameters and the available history stay fixed.
                        state=dict(t['state']);state.pop('value_context',None)
                        state['global_features']=state['global_features'].clone()
                        state['global_features'][20]=h/168.
                        state=learner.contextualize(state)
                        result=learner.decompose(state,t['candidate'])
                        # Inspect the actual network, including A/C which have
                        # no structural terminal factor. Do not let a helper's
                        # convenient terminal-zero shortcut certify old models.
                        with torch.no_grad():v,q=learner.online(state,t['candidate'])
                        result.update(value=float(v),q=q.tolist())
                        probes.append(dict(arm=arm,job=job,world=t['world'],period=t['period'],
                            actual_remaining=169-t['period'],probe_remaining=h,
                            synthetic_sensitivity_only=True,**result))
                learner.observe_reward(t['rho'],t['world'],t['period']);past.append(t['rho'])
            truth=factual_returns(source)
            for row in current:row['factual_return']=truth[row['gs']]
            records.extend(current)
        assert learner.updates==original_updates
        groups=[]
        for h in range(1,169):
            rows=[r for r in records if r['remaining']==h]
            residual=np.asarray([r['state_residual'] for r in rows])
            target=np.asarray([r['factual_return']-r['past_reward_mean_baseline'] for r in rows])
            # Demeaning at identical H tests variation beyond a shared scalar.
            groups.append(dict(remaining=h,count=len(rows),residual_std=float(residual.std()),
                true_increment_std=float(target.std()),correlation=correlation(residual,target),
                fixed_history_physical_state_V_std=float(np.std([r['matched_history_network_V'] for r in rows])),
                fixed_history_selected_Q_std=float(np.std([r['matched_history_network_Q'][r['action']] for r in rows])),
                residual_MAE=float(abs(residual-target).mean()),baseline_MAE=float(abs(target).mean()),
                residual_demeaned=residual.tolist(),target_increment=target.tolist(),
                value_prediction=[r['value'] for r in rows]))
        residual=np.asarray([r['state_residual'] for r in records])
        delta=np.asarray([r['factual_return']-r['past_reward_mean_baseline'] for r in records])
        centered_prediction=[];centered_truth=[]
        for g in groups:
            x=np.asarray(g['residual_demeaned']);y=np.asarray(g['target_increment'])
            centered_prediction.extend(x-x.mean());centered_truth.extend(y-y.mean())
        prequential=[]
        for job in JOBS:prequential.extend(rows_from(ROOT/f'{arm}.{job}'/'predictions.jsonl.gz'))
        summary=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),updates=0,new_physical_GS=0,
            limitation='Frozen post-training diagnosis of already-seen histories; not prequential performance, new generalization or physical counterfactual.',
            same_remaining_periods=groups,residual=moments(residual),
            correlation_at_same_remaining=correlation(centered_prediction,centered_truth),
            fixed_history_physical_state_V_std_mean=float(np.mean([g['fixed_history_physical_state_V_std'] for g in groups])),
            frozen_baseline_MAE=float(abs(delta).mean()),frozen_residual_MAE=float(abs(residual-delta).mean()),
            true_prequential_factual_advantage=moments([r['factual_advantage'] for r in prequential]),
            true_prequential_baseline_advantage=moments([r['base_factual_advantage'] for r in prequential]),
            actual_fresh_block_advantage=moments([r['fresh_advantage'] for r in prequential]),
            terminal_probe_max_value=max(abs(p['value']) for p in probes if p['probe_remaining']==0),
            terminal_probe_max_Q=max(abs(q) for p in probes if p['probe_remaining']==0 for q in p['q']))
        output=ROOT/'diagnostics';output.mkdir(parents=True,exist_ok=True)
        write_jsonl(output/f'{arm}.frozen_state_predictions.jsonl.gz',records)
        write_jsonl(output/f'{arm}.horizon_sensitivity.jsonl.gz',probes)
        write(output/f'{arm}.summary.json',summary);all_summary[arm]=summary
    write(ROOT/'diagnostics'/'summary.json',all_summary)
    print(json.dumps(dict(completed='fixed state/horizon diagnostic',physical_GS=0,optimizer_updates=0)),flush=True)


if __name__=='__main__':main()
