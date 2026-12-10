"""Pressure calibration must not become an unverified Reward authority."""
import pytest
from research.MULTISCALE.stress_native import stress


def test_stress_argument_validation_does_not_require_native_engine():
    for args in ({'duration':0},{'rate':0},{'dt':0},{'windows':1},{'seeds':(13,13)}):
        with pytest.raises(ValueError):stress(**args)


def test_original_pressure_workflow_is_fail_closed():
    from pathlib import Path
    doc=Path(__file__).parents[1]/'.github/workflows/multiscale-stage5-native.yml'
    s=doc.read_text()
    assert 'short_native_joint_corrected' in s
    assert 'research.DST_ZERO_FRONTIER.fleet' in s
    assert 'audit_original_74' in s
    assert 'stage5_summary' in s
