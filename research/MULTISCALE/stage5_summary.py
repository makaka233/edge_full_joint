"""Machine-readable evidence gate: no silent promotion of historical smoke."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def _read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return None


def summarize(root, statuses):
    ds=_read(root/'corrected_ds.json')
    stress=_read(root/'nonempty_stress.json')
    t74=_read(root/'original_74_audit.json')
    ds_ok=bool(ds and len(ds.get('seeds',[]))==2 and all(
        r.get('real_original_D_updates',0)>0 and
        r.get('real_original_S_updates',0)>0 and
        r.get('actual_T_updates')==0 and
        r.get('D_weights_changed') and r.get('S_weights_changed')
        for r in ds['seeds']))
    stress_ok=bool(stress and stress.get('total_native_unfinished',0)>0 and
                   all(r.get('native_unfinished',0)>0 for r in stress.get('trajectories',[])))
    t_ok=bool(t74 and t74.get('complete_original_74_integration'))
    return dict(stages=statuses,
        actual_native_ds_optimizer_smoke_pass=ds_ok,
        exact_nonempty_pressure_reference_executed=stress_ok,
        original_74T_optimizer_integration_pass=t_ok,
        full_EXP114_macro_physical_accuracy_certified=False,
        new_7200s_continuous_DST_joint_training_pass=False,
        independent_frozen_convergence_verified=False,
        promotion_allowed=False,
        blockers=[
           'Aggregate long-horizon E2E/P99/timeout error remains unbounded in nonempty states',
           'Existing 176GS script mixes independent 8GS DS training with continuous 24s T physics',
           'True 7200s surrogate-to-original reward equivalence not established',
           'Independent held-out multi-seed training convergence not established',
        ],
        evidence_origin='Full original GitHub checkout workflow artifacts, not local toy KKT simulation',
        caution='Green workflow jobs do not automatically mean acceptance; inspect these fields.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    for x in ('tests','stress','ds','t74','t74_audit'):
        p.add_argument('--'+x,default='not_run')
    a=p.parse_args()
    statuses={x:getattr(a,x) for x in ('tests','stress','ds','t74','t74_audit')}
    result=summarize(a.root,statuses)
    a.root.mkdir(parents=True,exist_ok=True)
    (a.root/'acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
