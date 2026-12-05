"""Zero-GS data/metric boundaries for the sealed four-condition replay."""
from copy import deepcopy
import numpy as np
import torch
from scripts import exp125r2_value_replay as replay
from scripts.exp125r2_value_report import better,mean_reference,tail_better

def state():
    return dict(relation=torch.zeros(28,32,8),link=torch.zeros(104,3),global_features=torch.zeros(30))

def test_pressure_thresholds_are_known_work_units_not_reward_labels():
    s=state();assert not replay.pressure_features(s)['severe_backlog']
    s['relation'][0,1,1]=np.log1p(12.);s['relation'][1,1,3]=np.log1p(13.)
    p=replay.pressure_features(s);assert p['severe_backlog'] and abs(p['cpu_committed_max_seconds']-25.)<1e-5
    s=state();s['link'][10,1]=np.log1p(25.);assert replay.pressure_features(s)['severe_backlog']
    s=state();s['global_features'][29]=np.log1p(33.);assert replay.pressure_features(s)['severe_backlog']

def test_empty_pressure_scope_never_passes_empirical_gate():
    empty=replay.score([])
    assert not better(empty,empty,strict=False)
    assert not better(empty,mean_reference(empty))
    assert not tail_better(empty,empty,empty)

def test_metric_reports_tail_bias_and_same_causal_baseline():
    rows=[dict(value=-4.,selected_q=-3.,past_reward_mean_baseline=-2.,factual_return=-1.)]
    s=replay.score(rows)
    assert s['value']['MAE']==3 and s['value']['bias']==-3
    assert s['selected_q']['RMSE']==2
    assert mean_reference(s)['value']['MAE']==1

def test_four_conditions_have_same_paired_parameter_tensors():
    torch.set_num_threads(1)
    models=[replay.make_learner(a) for a in replay.ARMS]
    assert len({m.online.parameter_count() for m in models})==1
    for m in models[1:]:
        for left,right in zip(models[0].online.parameters(),m.online.parameters()):assert torch.equal(left,right)

def test_prequential_metric_baseline_is_exclusive_of_current_reward():
    # This is arithmetic only; no true future reward/target is exposed.
    history=[-2.,-4.];remaining=8
    before=np.mean(history)*replay.discount_sum(remaining)
    history.append(-100.)
    after=np.mean(history)*replay.discount_sum(remaining)
    assert before!=after and before==-3*replay.discount_sum(remaining)
