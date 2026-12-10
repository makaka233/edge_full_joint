import numpy as np
import pytest
from edge_joint.multiscale.workload_risk import ResourceRiskLedger


def test_cross_gs_proxy_preserves_risk_until_drain():
    q=ResourceRiskLedger([10.,20.],horizon=7200.)
    one=q.advance([[8.,17.],[12.,15.]])
    assert one.flagged and one.max_predicted_outstanding_seconds==pytest.approx(1440.)
    assert q.proxy_pending[0]==pytest.approx(14400.)
    two=q.advance([[9.,9.],[9.,9.]])
    assert two.flagged and q.proxy_pending[0]==pytest.approx(7200.)
    three=q.advance([[8.,9.],[8.,9.]])
    assert not three.flagged and q.proxy_pending.sum()==pytest.approx(0.)
    assert q.time==3*7200


def test_cross_gs_rejects_missing_resource_vector_and_nonfinite_values():
    q=ResourceRiskLedger([2.,3.])
    with pytest.raises(ValueError):q.advance([[1.,float('nan')]])
    with pytest.raises(ValueError):q.advance([[1.]])
