from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from edge_joint.multiscale.latency_calibration import (
    MeanAccuracyGate, AccuracySample, score_finished_cold_trajectory)
from edge_joint.multiscale.protocol import ValidationError


def sample(name,*,diff=.001,rel=.01,drained=True):
    return AccuracySample(name,10,10 if drained else 9,0 if drained else 1,
                          .1,.2,.1+diff,diff,rel,.001,0.,drained)


def test_independent_samples_and_fail_closed_gate():
    gate=MeanAccuracyGate(min_independent=3)
    for i in range(2):gate.add(sample(str(i)))
    assert not gate.decision().accepted_for_mean_diagnostics
    gate.add(sample('2'))
    assert gate.decision().accepted_for_mean_diagnostics
    assert not gate.decision().macro_reward_certified
    with pytest.raises(ValidationError):gate.certify_reward()
    with pytest.raises(ValidationError):gate.add(sample('2'))


def test_failure_is_explicit():
    gate=MeanAccuracyGate(min_independent=2)
    gate.add(sample('0',drained=False));gate.add(sample('1'))
    assert not gate.decision().accepted_for_mean_diagnostics
    assert 'drained' in gate.decision().reason
    gate2=MeanAccuracyGate(min_independent=2,max_relative=.05)
    gate2.add(sample('0',diff=.1,rel=.5));gate2.add(sample('1'))
    assert not gate2.decision().accepted_for_mean_diagnostics


def test_strict_pair_source():
    with pytest.raises(ValidationError):
        score_finished_cold_trajectory(SimpleNamespace(windows=[1]))


def test_empty_trajectory_excluded():
    gate=MeanAccuracyGate(min_independent=2)
    gate.add(replace(sample('a'),exact_events=0));gate.add(sample('b'))
    assert not gate.decision().accepted_for_mean_diagnostics
