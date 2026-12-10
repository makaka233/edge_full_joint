import pytest
from research.MULTISCALE.short_native_joint import weighted_metrics


def test_weight_by_actual_request_count():
    x=[dict(completed_delays=[.2],penalized_delays=[.2],reward_raw=-.2),
       dict(completed_delays=[.4,.8],penalized_delays=[.4,.8,11.],reward_raw=-.8)]
    r=weighted_metrics(x)
    assert r['count']==4 and r['completed']==3 and r['censored']==1
    assert r['penalized_p99_ms']>10000
    assert r['completed_e2e_ms']==pytest.approx(1000*(.2+.4+.8)/3)


def test_empty_cohort_not_forged():
    r=weighted_metrics([dict(completed_delays=[],penalized_delays=[],reward_raw=-1.)])
    assert r['count']==0 and r['penalized_e2e_ms'] is None
