from research.MULTISCALE.ci_summary import summary


def test_no_artifacts_fail_closed(tmp_path):
    x=summary(tmp_path,tests='success',calibration='success',training='success')
    assert not x['promotion_allowed']
    assert not x['actual_original_neural_training_executed']
    assert not x['certified_7200_second_reward']


def test_smoke_never_equals_full_t(tmp_path):
    (tmp_path/'native_short_training.json').write_text(
        '{"seeds":[{"d_parameters_changed":true,"t_parameters_changed":true,"s_optimizer_updates":8},'
        '{"d_parameters_changed":true,"t_parameters_changed":true,"s_optimizer_updates":8}]}')
    x=summary(tmp_path,tests='success',calibration='success',training='success')
    assert x['checks']['actual_legacy_optimizers_moved']
    assert not x['new_three_agent_training_success']
