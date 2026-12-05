"""Read-only posthoc horizon/state sensitivity audit; no optimization or GS."""
from pathlib import Path
import json
import numpy as np
import torch
from edge_joint.core_value import FoundationValue,ContinuingValue,known_settlement_liability
from scripts.exp125r1_value_replay import ROOT,HISTORY,JOBS,ARMS,SEED,rows_from,tensor_state,write,write_jsonl,sha


def describe(rows):
    if not rows:return {'count':0}
    result={'count':len(rows)}
    for key in ('value','selected_q','factual_return','known_liability','return_mean','return_scale','normalized_V_residual','normalized_target_residual'):
        a=np.array([r[key] for r in rows]);result[key]={'mean':float(a.mean()),'min':float(a.min()),'max':float(a.max())}
    for name in ('value','selected_q'):
        error=np.array([r[name]-r['factual_return'] for r in rows])
        result[name].update(MAE=float(abs(error).mean()),bias=float(error.mean()))
    return result


def main():
    torch.set_num_threads(1);all_details=[];summaries={};probes=[]
    for job in JOBS:
        history={r['global_gs']:r for r in rows_from(HISTORY/f'{job}.jsonl.gz')}
        for arm in ARMS:
            folder=ROOT/f'{arm}.{job}';rows=list(rows_from(folder/'predictions.jsonl.gz'))
            updates={r['gs']:r for r in rows_from(folder/'updates.jsonl.gz')}
            mean=0.;scale=1.;details=[]
            for prediction in rows:
                gs=prediction['gs']
                if gs-1 in updates:
                    mean=updates[gs-1]['metrics']['return_mean'];scale=updates[gs-1]['metrics']['return_scale']
                state=tensor_state(history[gs]['before']);liability=float(known_settlement_liability(state))
                expected=(169-prediction['period'])/168.
                assert abs(float(state['global_features'][20])-expected)<1e-6
                row=dict(prediction,job=job,arm=arm,known_liability=liability,return_mean=mean,return_scale=scale,
                    normalized_V_residual=(prediction['value']-liability-mean)/scale,
                    normalized_target_residual=(prediction['factual_return']-liability-mean)/scale,
                    known_remaining=169-prediction['period'],explicit_input_remaining=float(state['global_features'][20]))
                details.append(row)
            all_details.extend(details)
            summaries[f'{arm}.{job}']={'all':describe(details),'worlds':{}}
            for world in sorted({r['world'] for r in details}):
                worldrows=[r for r in details if r['world']==world]
                item={'last8':describe(worldrows[-8:]),'last80':describe(worldrows[-80:])}
                for low,high in ((1,8),(9,32),(33,80),(81,168)):
                    item[f'remaining_{low}_{high}']=describe([r for r in worldrows if low<=r['known_remaining']<=high])
                summaries[f'{arm}.{job}']['worlds'][world]=item
            learner=ContinuingValue(SEED) if arm=='cross_block' else FoundationValue(SEED)
            learner.restore(torch.load(folder/'critic.last.pt',map_location='cpu',weights_only=False))
            count_before=learner.updates
            # Fixed positions chosen before this probe, not selected by errors.
            for gs,raw in history.items():
                if raw['period'] not in (1,40,80,128,160,168):continue
                state=tensor_state(raw['before']);actual=learner.value(state);values=[]
                for fraction in (1.,.5,1/168.):
                    modified=dict(state);modified['global_features']=state['global_features'].clone()
                    modified['global_features'][20]=fraction
                    values.append(dict(remaining_fraction=fraction,value=learner.value(modified)))
                probes.append(dict(arm=arm,job=job,gs=gs,world=raw['world'],period=raw['period'],
                    actual_remaining_fraction=float(state['global_features'][20]),actual_value=actual,probes=values,
                    range=max(v['value'] for v in values)-min(v['value'] for v in values),
                    slope=(values[0]['value']-values[-1]['value'])/(1.-1/168.)))
            assert learner.updates==count_before
    destination=ROOT/'residual_audit';destination.mkdir(parents=True,exist_ok=True)
    write_jsonl(destination/'all_prequential_residuals.jsonl.gz',all_details)
    write(destination/'remaining_horizon_groups.json',summaries)
    write(destination/'frozen_time_sensitivity.json',dict(new_physical_GS=0,optimizer_updates=0,rows=probes,
        limitation='Only global_features[20] varied while everything else is held fixed. This can be physically inconsistent and is a network-input sensitivity probe, NOT a physical counterfactual or a causal Reward label.'))
    diagnosis={'new_physical_GS':0,'optimizer_updates':0,'known_time_information':{
        'source':'edge_joint/joint_value.py::extract_state','global_feature_index':20,
        'definition':'(168-period+1)/168','verified_on_all_2016_states':True,
        'interpretation':'True remaining world horizon is present. An observed horizon error is not proof that this input is absent.'},
        'per_job':{},'evidence':{str(p):sha(p) for p in (
            destination/'all_prequential_residuals.jsonl.gz',destination/'remaining_horizon_groups.json',destination/'frozen_time_sensitivity.json')}}
    for job in JOBS:
        selected=[r for r in all_details if r['job']==job]
        record={}
        for arm in ARMS:
            data=[r for r in selected if r['arm']==arm]
            probe=[p for p in probes if p['arm']==arm and p['job']==job]
            record[arm]={'remaining_last8_all_worlds':describe([r for r in data if r['known_remaining']<=8]),
                'remaining_last80_all_worlds':describe([r for r in data if r['known_remaining']<=80]),
                'frozen_only_time_feature_sensitivity':{'mean_range':float(np.mean([p['range'] for p in probe])),
                    'min_range':min(p['range'] for p in probe),'max_range':max(p['range'] for p in probe),
                    'mean_slope':float(np.mean([p['slope'] for p in probe])),
                    'negative_slope_fraction':float(np.mean([p['slope']<0 for p in probe]))}}
        diagnosis['per_job'][job]=record
    diagnosis['interpretation_limits']=[
        'No new training was added after looking at outcomes.',
        'Frozen feature probes are not physically consistent state transitions or evidence of true Q ordering.',
        'Correct retrospective target propagation and final MC equality do not imply good prequential V/Q predictions.',
        'Do not reduce a failed value gate to training budget without identifying the measured state/horizon residuals.']
    write(ROOT/'negative_diagnosis.json',diagnosis)
    write(Path('research/EXP125R1/evidence/value_negative_diagnosis.json'),diagnosis)
    print(json.dumps(dict(residual_rows=len(all_details),frozen_probes=len(probes),new_physical_GS=0,optimizer_updates=0)))


if __name__=='__main__':main()
