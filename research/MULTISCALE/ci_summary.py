"""Fail-closed report: legacy optimizer smoke is not new physics success."""
import argparse
import json
from pathlib import Path


def summary(root,*,tests,calibration,training):
    paths={name:root/name for name in ('native_accuracy.json','native_short_training.json')}
    files={}
    for name,path in paths.items():
        try:files[name]=json.loads(path.read_text())
        except (OSError,ValueError):files[name]=None
    diag=files['native_accuracy.json'];smoke=files['native_short_training.json']
    gate=diag['gate']['accepted_for_mean_diagnostics'] if diag else False
    loads=diag['workload_gate']['accepted_for_workload_diagnostics'] if diag else False
    models=bool(smoke and len(smoke.get('seeds',[]))>=2 and all(
        s.get('d_parameters_changed') and s.get('t_parameters_changed') and
        s.get('s_optimizer_updates',0)>0 for s in smoke['seeds']))
    return dict(checks=dict(tests=tests,calibration_task=calibration,
        short_training_task=training,empirical_mean_within_declared_budget=bool(gate),
        empirical_workload_within_declared_budget=bool(loads),
        actual_legacy_optimizers_moved=models),
        historical_native_reference_executed=bool(diag),
        actual_original_neural_training_executed=bool(smoke),
        native_74_feature_T_training_executed=False,
        certified_7200_second_reward=False,
        native_full_scale_EXP114_validated=False,
        new_three_agent_training_success=False,
        promotion_allowed=False,
        blockers=['No validated nonempty-state E2E/P99 estimates at 7200s',
                  'Full 74-feature TimingAgent not connected to new continuous trainer',
                  'Legacy 8GS optimizer smoke uses independent physical episodes'],
        notes='Green CI steps do not certify new long-horizon or joint RL performance.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    for name in ('tests','calibration','training'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    x=summary(a.root,tests=a.tests,calibration=a.calibration,training=a.training)
    (a.root/'acceptance.json').write_text(json.dumps(x,indent=2)+'\n')
    print(json.dumps(x,indent=2))

if __name__=='__main__':main()
