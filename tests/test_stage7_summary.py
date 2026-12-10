import json
from pathlib import Path
from research.MULTISCALE.stage7_summary import summarize

def test_default_never_promotes(tmp_path):
    v=summarize(tmp_path)
    assert not v['production_promotion_allowed']
    assert not any(v['exact_native_original_7200s_complete'].values())
    assert not any(v['original_24s_full_three_network_optimizer_smoke'].values())

def test_micro_smoke_not_false_long_acceptance(tmp_path):
    z=dict(complete=True,period_seconds=24.,physics={'no_fluid_reward':True},
       native_network_counts={'D':1,'S':64,'T':2},returns=[{},{}],periods_requested=2)
    (tmp_path/'native_joint_20261113_24s.json').write_text(json.dumps(z))
    v=summarize(tmp_path)
    assert v['original_24s_full_three_network_optimizer_smoke']['20261113']
    assert not v['exact_native_original_7200s_complete']['20261113']
    assert not v['actual_7200s_new_DST_training_verified']

def test_7200_reference_is_not_learning(tmp_path):
    z=dict(completed=True,actual_macro_seconds=7200.,physics_seconds_completed=7208.,
      periods_requested=1,receipts=[{'source':'original_native_event_engine_exact_cohort'}])
    (tmp_path/'preflight_20261113.json').write_text(json.dumps(z))
    v=summarize(tmp_path)
    assert v['exact_native_original_7200s_complete']['20261113']
    assert not v['actual_7200s_new_DST_training_verified']

def test_even_two_genuine_7200_training_runs_cannot_claim_convergence(tmp_path):
    for seed in (20261113,20261117):
        z=dict(complete=True,period_seconds=7200.,periods_requested=8,
           physics={'no_fluid_reward':True},native_network_counts={'D':1,'S':64,'T':2},
           returns=[{'source':'original_native_event_engine_exact_cohort'}]*8)
        (tmp_path/f'native_joint_{seed}_7200s.json').write_text(json.dumps(z))
    value=summarize(tmp_path)
    assert value['actual_7200s_new_DST_training_verified'] is True
    assert value['fully_connected_168Gs_7200s_convergence_verified'] is False
    assert value['production_promotion_allowed'] is False
