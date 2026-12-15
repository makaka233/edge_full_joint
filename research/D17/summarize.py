"""Audit D17 raw evidence and frozen held-out predictions, no model fitting."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/results/D17'


def main():
    development=json.loads((OUT/'check01/branches.json').read_bytes())
    fresh=json.loads((OUT/'fresh01/branches.json').read_bytes())
    assert development['complete'] and fresh['complete']
    rows=development['rows']+fresh['rows']
    assert len(rows)==44 and all(r['pending']==0 for r in rows)
    for seed in {r['seed'] for r in rows}:
        assert len({r['future_hash'] for r in rows if r['seed']==seed})==1
    frozen=json.loads((OUT/'paired-freeze01/results.json').read_bytes())
    tested=json.loads((OUT/'paired-eval01/results.json').read_bytes())
    assert tested['value_optimizer_steps']==0
    reports=[]
    truth=np.array([r['target'] for r in fresh['rows']])
    for before,after in zip(frozen['reports'],tested['reports']):
        assert before['seed']==after['seed']
        assert before['checkpoint_sha256']==after['checkpoint_sha256']
        v=after['evaluations']['fresh'];groups=v['groups'];pred=np.array(v['predictions'])
        novel=np.array([r['action']=='global2' for r in fresh['rows']])
        subgroups={}
        for seed in {r['seed'] for r in fresh['rows']}:
            for history in ('healthy','backlog'):
                mask=np.array([r['seed']==seed and r['history']==history for r in fresh['rows']])
                subgroups[f'{seed}-{history}']=dict(rmse=float(np.sqrt(np.mean((pred[mask]-truth[mask])**2))),
                    truth=truth[mask].tolist(),prediction=pred[mask].tolist())
        strata={}
        for low,high in ((0,.05),(.05,1),(1,float('inf'))):
            selected=[c for c in v['contrasts'] if c['kind']=='deployment' and low<=abs(c['actual'])<high]
            strata[f'{low}-{high}']=dict(n=len(selected),correct=sum(c['correct'] for c in selected))
        gate=(groups['healthy']['relative_rmse']<=.1 and groups['backlog']['relative_rmse']<=.1
              and groups['deployment_contrast']['accuracy']>=.9 and groups['backlog_contrast']['accuracy']==1.)
        reports.append(dict(seed=after['seed'],groups=groups,strict_gate_passed=gate,
             novel_layout_rmse=float(np.sqrt(np.mean((pred[novel]-truth[novel])**2))),
             deployment_contrast_by_effect_size=strata,by_state=subgroups))
    result=dict(report_source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        development_source_sha=development['sha'],fresh_source_sha=fresh['sha'],
        evaluation_source_sha=tested['sha'],physical_branches=44,formal_actor_updates=0,
        target_request_instances=sum(r['target_arrivals'] for r in rows),
        request_count_note='Shared seeds/cohorts repeat across counterfactual branches; not independent samples.',
        model_hashes_unchanged=True,frozen_evaluation_optimizer_steps=0,
        all_strict_gates_passed=all(r['strict_gate_passed'] for r in reports),reports=reports)
    final_rows=json.loads((OUT/'bound-fresh01/branches.json').read_bytes())
    final_eval=json.loads((OUT/'bounded-eval01/results.json').read_bytes())
    final_freeze=json.loads((OUT/'bounded-freeze01/results.json').read_bytes())
    assert final_rows['complete'] and len(final_rows['rows'])==12
    assert final_eval['value_optimizer_steps']==0
    workload=[]
    for a,b in zip(final_freeze['reports'],final_eval['reports']):
        assert a['seed']==b['seed'] and a['checkpoint_sha256']==b['checkpoint_sha256']
        v=b['evaluations']['fresh']
        workload.append(dict(seed=b['seed'],coefficients=b['coefficients'],**v))
    all_rows=rows+final_rows['rows']
    assert all(r['pending']==0 for r in all_rows)
    for seed in {r['seed'] for r in all_rows}:
        assert len({r['future_hash'] for r in all_rows if r['seed']==seed})==1
    result.update(total_physical_branches=len(all_rows),workload_reports=workload,
        workload_all_gates_passed=all(r['passed'] for r in workload),
        total_target_request_instances=sum(r['target_arrivals'] for r in all_rows),
        workload_evaluation_source_sha=final_eval['sha'],workload_data_source_sha=final_rows['sha'],
        workload_frozen_source_sha=final_freeze['sha'],
        real_return_actor_mechanism_updates=1)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and not any(q in p.parts for q in ('tmp','cache'))
                 and p.name!='manifest.json')
    manifest={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest()) for p in files}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('reports','workload_reports')},indent=2))
    for r in reports:print(r['seed'],r['strict_gate_passed'],r['groups'],'novel_rmse',r['novel_layout_rmse'])
    for r in workload:print('workload',r['seed'],r['passed'],r['max_relative_error'],r['meaningful_direction_accuracy'])


if __name__=='__main__':main()
